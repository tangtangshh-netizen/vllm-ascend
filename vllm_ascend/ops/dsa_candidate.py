# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Candidate-block helpers for the DeepSelect DSA indexer.

M1 uses tensor references so the candidate semantics are fixed before the
Triton/AscendC kernels land. The contracts match the reference implementation:
valid tokens bound each block, the newest block is pinned to +inf, and compact
top-k columns restore to sequence-local compressed positions.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

_BLOCK_SCORE_ROW_ALIGNMENT = 512  # bf16 elements == 1024B, matching DeepSelect's input row alignment.
_SENTINEL = -1


def _validate_common(logits: torch.Tensor, valid_lens: torch.Tensor, block_size: int) -> None:
    if logits.dim() != 2 or logits.dtype != torch.bfloat16 or logits.stride(1) != 1:
        raise ValueError("candidate block max expects 2D contiguous-column bf16 logits")
    if valid_lens.dtype != torch.int32 or valid_lens.shape != (logits.shape[0],) or valid_lens.stride(0) != 1:
        raise ValueError("candidate block max expects contiguous int32 valid_lens per row")
    if block_size not in (8, 16):
        raise ValueError(f"candidate block size must be 8 or 16, got {block_size}")


def candidate_block_max(
    logits: torch.Tensor,
    valid_lens: torch.Tensor,
    block_size: int,
    min_blocks: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return padded block scores and per-row valid block counts.

    ``block_scores`` rows are padded to 1024B; only the first ``valid_blocks``
    columns are meaningful and must be passed as DeepSelect's ``end``. The last
    valid block is pinned to +inf so the block containing the current token is
    always a candidate. ``min_blocks`` keeps the score width at least the
    candidate top-k for short batches.
    """
    if logits.device.type == "npu":
        from vllm_ascend.ops.triton.dsa_candidate import candidate_block_max_triton

        return candidate_block_max_triton(logits, valid_lens, block_size, min_blocks)
    return candidate_block_max_torch(logits, valid_lens, block_size, min_blocks)


def candidate_block_max_torch(
    logits: torch.Tensor,
    valid_lens: torch.Tensor,
    block_size: int,
    min_blocks: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Torch reference for ``candidate_block_max`` (CPU tests and fallback)."""
    _validate_common(logits, valid_lens, block_size)
    rows, width = logits.shape
    num_blocks = max((width + block_size - 1) // block_size, min_blocks)
    score_blocks = (num_blocks + _BLOCK_SCORE_ROW_ALIGNMENT - 1) // _BLOCK_SCORE_ROW_ALIGNMENT
    score_stride = score_blocks * _BLOCK_SCORE_ROW_ALIGNMENT
    score_storage = torch.full((rows, score_stride), -torch.inf, dtype=torch.bfloat16, device=logits.device)
    if rows == 0 or num_blocks == 0:
        return score_storage[:, :num_blocks], torch.zeros((rows,), dtype=torch.int32, device=logits.device)

    padded_width = num_blocks * block_size
    work = logits.contiguous()
    if padded_width > width:
        work = F.pad(work, (0, padded_width - width), value=-torch.inf)
    columns = torch.arange(padded_width, device=logits.device)
    valid = columns.unsqueeze(0) < valid_lens.clamp(max=width).unsqueeze(1)
    work = work.masked_fill(~valid, -torch.inf)
    block_scores = work.float().view(rows, num_blocks, block_size).amax(dim=-1)
    block_scores = block_scores.clamp_max(torch.finfo(torch.bfloat16).max)

    valid_blocks = torch.div(valid_lens.clamp(max=width) + block_size - 1, block_size, rounding_mode="floor")
    last = (valid_blocks - 1).clamp_min(0).unsqueeze(1).long()
    last_scores = block_scores.gather(1, last)
    pinned = torch.where(valid_blocks.unsqueeze(1) > 0, torch.full_like(last_scores, torch.inf), last_scores)
    block_scores.scatter_(1, last, pinned)
    score_storage[:, :num_blocks].copy_(block_scores.to(torch.bfloat16))
    return score_storage[:, :num_blocks], valid_blocks.to(torch.int32)


def get_candidate_compact_lens(
    candidate_blocks: torch.Tensor,
    valid_lens: torch.Tensor,
    block_size: int,
) -> torch.Tensor:
    """Count valid candidate tokens per row; used as sparse top-k's ``end``."""
    if candidate_blocks.dim() != 2 or candidate_blocks.dtype != torch.int32 or candidate_blocks.stride(1) != 1:
        raise ValueError("candidate_blocks must be 2D contiguous-column int32")
    if valid_lens.dtype != torch.int32 or valid_lens.shape != (candidate_blocks.shape[0],):
        raise ValueError("valid_lens must be int32 per candidate row")
    if block_size not in (8, 16):
        raise ValueError(f"candidate block size must be 8 or 16, got {block_size}")
    starts = candidate_blocks.to(torch.int64) * block_size
    tokens = (valid_lens.to(torch.int64).unsqueeze(1) - starts).clamp(min=0, max=block_size)
    tokens = tokens.masked_fill(candidate_blocks < 0, 0)
    return tokens.sum(dim=1, dtype=torch.int32)


def restore_candidate_indices_inplace(
    compact_indices: torch.Tensor,
    candidate_blocks: torch.Tensor,
    block_size: int,
    output_idx_offset: torch.Tensor | None = None,
) -> None:
    """Map compact candidate columns back to sequence-local compressed indices."""
    if compact_indices.dim() != 2 or compact_indices.dtype != torch.int32 or compact_indices.stride(1) != 1:
        raise ValueError("compact_indices must be 2D contiguous-column int32")
    if candidate_blocks.dim() != 2 or candidate_blocks.dtype != torch.int32 or candidate_blocks.stride(1) != 1:
        raise ValueError("candidate_blocks must be 2D contiguous-column int32")
    if compact_indices.shape[0] != candidate_blocks.shape[0]:
        raise ValueError("compact_indices and candidate_blocks must share rows")
    if compact_indices.stride(0) % 8 or candidate_blocks.stride(0) % 8:
        raise ValueError("candidate/compact row strides must be 32B aligned")
    if block_size not in (8, 16):
        raise ValueError(f"candidate block size must be 8 or 16, got {block_size}")
    if output_idx_offset is not None:
        if output_idx_offset.dtype != torch.int32 or output_idx_offset.shape != (compact_indices.shape[0],):
            raise ValueError("output_idx_offset must be int32 per row")
        if output_idx_offset.stride(0) != 1:
            raise ValueError("output_idx_offset must be contiguous")

    rows, topk = compact_indices.shape
    capacity = candidate_blocks.shape[1] * block_size
    valid = (compact_indices >= 0) & (compact_indices < capacity)
    safe = compact_indices.clamp(0, capacity - 1)
    slot = torch.div(safe, block_size, rounding_mode="floor")
    block = candidate_blocks.gather(1, slot.to(torch.int64))
    restored = block * block_size + safe.remainder(block_size)
    if output_idx_offset is not None:
        restored = restored + output_idx_offset.unsqueeze(1)
    restored = torch.where(valid & (block >= 0), restored, _SENTINEL)
    compact_indices.copy_(restored.to(torch.int32))
