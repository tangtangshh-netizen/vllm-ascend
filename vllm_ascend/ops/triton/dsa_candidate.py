# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Triton candidate-block max for the DeepSelect DSA indexer."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.dsa_candidate import _BLOCK_SCORE_ROW_ALIGNMENT, _validate_common

_BLOCKS_PER_PROGRAM = 512
_BF16_MAX = tl.constexpr(3.3895313892515355e38)
_NEG_INF = tl.constexpr(float("-inf"))
_POS_INF = tl.constexpr(float("inf"))


@triton.jit(do_not_specialize=["num_blocks", "width", "num_tiles", "logits_stride", "score_stride"])
def _candidate_block_max_kernel(
    logits_ptr,
    valid_lens_ptr,
    scores_ptr,
    valid_blocks_ptr,
    num_blocks,
    width,
    num_tiles,
    logits_stride,
    score_stride,
    BLOCK_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
):
    program = tl.program_id(0)
    row = program // num_tiles
    tile = program % num_tiles

    valid_len = tl.minimum(tl.load(valid_lens_ptr + row), width)
    valid_blocks = (valid_len + BLOCK_SIZE - 1) // BLOCK_SIZE

    block_ids = tile * BLOCKS_PER_PROGRAM + tl.arange(0, BLOCKS_PER_PROGRAM)
    token_offsets = tile * (BLOCKS_PER_PROGRAM * BLOCK_SIZE) + tl.arange(0, BLOCKS_PER_PROGRAM * BLOCK_SIZE)
    values = tl.load(
        logits_ptr + row * logits_stride + token_offsets,
        mask=token_offsets < valid_len,
        other=_NEG_INF,
    )
    values = tl.reshape(values, (BLOCKS_PER_PROGRAM, BLOCK_SIZE))
    scores = tl.max(values, axis=1)
    scores = tl.minimum(scores, _BF16_MAX)
    scores = tl.where(block_ids < num_blocks, scores, _NEG_INF)
    # The block containing the newest visible token is always a candidate.
    scores = tl.where(block_ids == valid_blocks - 1, _POS_INF, scores)
    tl.store(
        scores_ptr + row * score_stride + block_ids,
        scores.to(scores_ptr.dtype.element_ty),
        mask=block_ids < num_blocks,
    )
    if tile == 0:
        tl.store(valid_blocks_ptr + row, valid_blocks)


def candidate_block_max_triton(
    logits: torch.Tensor,
    valid_lens: torch.Tensor,
    block_size: int,
    min_blocks: int = 0,
    blocks_per_program: int = _BLOCKS_PER_PROGRAM,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Triton implementation of ``candidate_block_max`` for NPU inputs."""
    _validate_common(logits, valid_lens, block_size)
    rows, width = logits.shape
    num_blocks = max((width + block_size - 1) // block_size, min_blocks)
    score_blocks = (num_blocks + _BLOCK_SCORE_ROW_ALIGNMENT - 1) // _BLOCK_SCORE_ROW_ALIGNMENT
    score_stride = score_blocks * _BLOCK_SCORE_ROW_ALIGNMENT
    scores = torch.empty((rows, score_stride), dtype=torch.bfloat16, device=logits.device)
    valid_blocks = torch.empty((rows,), dtype=torch.int32, device=logits.device)
    if rows == 0 or num_blocks == 0:
        return scores[:, :num_blocks], valid_blocks

    num_tiles = triton.cdiv(num_blocks, blocks_per_program)
    _candidate_block_max_kernel[(rows * num_tiles,)](
        logits,
        valid_lens,
        scores,
        valid_blocks,
        num_blocks,
        width,
        num_tiles,
        logits.stride(0),
        score_stride,
        BLOCK_SIZE=block_size,
        BLOCKS_PER_PROGRAM=blocks_per_program,
    )
    return scores[:, :num_blocks], valid_blocks
