# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""DeepGEMM MQA-logits contracts for the DeepSeek V4.1 DSA indexer.

The bundled package is the PR20299 pinned DeepGEMM. This module keeps the
indexer-facing argument conventions (A5 FP4 cache views, bf16 weights, exact
row bounds) in one place so the model code does not depend on DeepGEMM's
low-level layout checks.
"""

from __future__ import annotations

from functools import cache

import torch


class DeepGEMMUnavailable(RuntimeError):
    """The bundled DeepGEMM package is missing or failed to load."""


def _load_bundled():
    # Reuse the single bundled-package loader and its JIT cache directory.
    from vllm_ascend.ops.fused_moe.deepgemm_mega_moe import load_deepgemm as load_bundled

    return load_bundled()


@cache
def load_deepgemm():
    """Import the bundled DeepGEMM once, with an indexer-specific error."""
    try:
        return _load_bundled()
    except RuntimeError as exc:
        raise DeepGEMMUnavailable(
            "The DeepSelect DSA indexer needs the bundled DeepGEMM package. "
            "Rebuild vllm-ascend on Ascend 950 with COMPILE_CUSTOM_KERNELS=1."
        ) from exc


def prepare_weights(weights: torch.Tensor) -> torch.Tensor:
    """Return the bf16 [tokens, heads] weights DeepGEMM consumes."""
    if weights.dim() != 2 or weights.dtype != torch.bfloat16 or weights.stride(1) != 1:
        raise ValueError(f"DeepGEMM MQA weights must be contiguous 2D bf16, got {weights.dim()}D {weights.dtype}")
    return weights


def prepare_paged_query(q_data: torch.Tensor, q_scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """View MXFP4 query tensors as the paged DeepGEMM q pair.

    ``q_data`` is uint8 [tokens, heads, 64] packed FP4; ``q_scale`` is uint8
    [tokens, heads, 4] (four E8M0 bytes). DeepGEMM wants int8/int16 tensors
    with an explicit single query row per token and 64B/4B row widths.
    """
    if q_data.dtype != torch.uint8 or q_data.shape[-1] != 64:
        raise ValueError(f"paged query data must be uint8 [..., 64], got {q_data.dtype} {tuple(q_data.shape)}")
    if q_scale.dtype != torch.uint8 or q_scale.shape[-1] != 4:
        raise ValueError(f"paged query scale must be uint8 [..., 4], got {q_scale.dtype} {tuple(q_scale.shape)}")
    data = q_data.view(torch.int8).unsqueeze(1)
    scale = q_scale.view(torch.int16).unsqueeze(1)
    return data, scale


def prepare_sparse_query(q_data: torch.Tensor, q_scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """View MXFP4 query tensors as the token-major sparse DeepGEMM q pair."""
    if q_data.dtype != torch.uint8 or q_data.shape[-1] != 64:
        raise ValueError(f"sparse query data must be uint8 [..., 64], got {q_data.dtype} {tuple(q_data.shape)}")
    if q_scale.dtype != torch.uint8 or q_scale.shape[-1] != 4:
        raise ValueError(f"sparse query scale must be uint8 [..., 4], got {q_scale.dtype} {tuple(q_scale.shape)}")
    return q_data.view(torch.int8), q_scale.view(torch.int16)


def fused_paged_index_cache_view(data_cache: torch.Tensor, scale_cache: torch.Tensor) -> torch.Tensor:
    """Expose the split A5 index cache as DeepGEMM's paged page view.

    The cache page stores all token data first, then all token scales
    (``[page DATA | page SF]``), matching ``use_ascend_kv_layout=False``.
    DeepGEMM only reads ``stride(0)`` and the fixed page-internal offsets; the
    remaining strides describe page capacity and are not token-interleaved.
    """
    if data_cache.dtype != torch.uint8 or scale_cache.dtype != torch.uint8:
        raise ValueError("A5 index cache data and scale must be uint8")
    if data_cache.dim() != 4 or data_cache.shape[2] != 1 or data_cache.shape[3] != 64:
        raise ValueError(f"index data must be [pages, rows, 1, 64], got {tuple(data_cache.shape)}")
    if scale_cache.dim() != 4 or scale_cache.shape[2] != 1 or scale_cache.shape[3] != 4:
        raise ValueError(f"index scale must be [pages, rows, 1, 4], got {tuple(scale_cache.shape)}")
    pages, rows = data_cache.shape[:2]
    if scale_cache.shape[:2] != (pages, rows):
        raise ValueError("index data and scale page/row shapes must match")
    page_stride = data_cache.stride(0)
    expected_scale_offset = data_cache.storage_offset() + rows * data_cache.shape[3]
    if scale_cache.storage_offset() != expected_scale_offset:
        raise ValueError("index scale must directly follow the data section in each page")
    if page_stride < rows * 68 or page_stride % 4 != 0:
        raise ValueError(f"index page stride must be >= {rows * 68} bytes and 4B aligned, got {page_stride}")
    return torch.as_strided(
        data_cache,
        (pages, rows, 1, 68),
        (page_stride, 68, 68, 1),
        data_cache.storage_offset(),
    )


def mqa_logits(
    q_data: torch.Tensor,
    q_scale: torch.Tensor,
    k_data: torch.Tensor,
    k_scale: torch.Tensor,
    weights: torch.Tensor,
    cu_seq_len_k_start: torch.Tensor,
    cu_seq_len_k_end: torch.Tensor,
    max_seqlen_k: int,
) -> torch.Tensor:
    """Dense MQA logits; rows cover ``[cu_seq_len_k_start, cu_seq_len_k_end)``."""
    return load_deepgemm().fp8_fp4_mqa_logits(
        (q_data, q_scale),
        (k_data, k_scale),
        prepare_weights(weights),
        cu_seq_len_k_start,
        cu_seq_len_k_end,
        max_seqlen_k,
    )


def paged_mqa_logits_metadata(context_lens: torch.Tensor, num_heads: int, indices: torch.Tensor) -> torch.Tensor:
    """Schedule metadata for :func:`paged_mqa_logits`."""
    return load_deepgemm().get_paged_mqa_logits_metadata(context_lens, num_heads, indices)


def paged_mqa_logits(
    q_data: torch.Tensor,
    q_scale: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_table: torch.Tensor,
    schedule_meta: torch.Tensor,
    max_context_len: int,
    indices: torch.Tensor,
) -> torch.Tensor:
    """Paged MQA logits on the A5 ``[page DATA | page SF]`` layout."""
    return load_deepgemm().fp8_fp4_paged_mqa_logits(
        (q_data, q_scale),
        kv_cache,
        prepare_weights(weights),
        context_lens,
        block_table,
        schedule_meta,
        max_context_len,
        indices,
        False,
    )


def sparse_mqa_logits_metadata(
    cu_seq_len_k_start: torch.Tensor,
    cu_seq_len_k_end: torch.Tensor,
    num_kv_tokens: int,
    sparse_blocks: torch.Tensor,
    qk_dtype: torch.dtype,
    sparse_block_kv: int,
) -> torch.Tensor:
    """Schedule metadata for :func:`sparse_mqa_logits`."""
    return load_deepgemm().get_sparse_mqa_logits_metadata(
        cu_seq_len_k_start, cu_seq_len_k_end, num_kv_tokens, sparse_blocks, qk_dtype, sparse_block_kv
    )


def sparse_mqa_logits(
    q_data: torch.Tensor,
    q_scale: torch.Tensor,
    k_data: torch.Tensor,
    k_scale: torch.Tensor,
    weights: torch.Tensor,
    schedule_meta: torch.Tensor,
    num_max_sparse_blocks: int,
    sparse_block_kv: int,
) -> torch.Tensor:
    """Token-major sparse MQA logits for prefill."""
    return load_deepgemm().fp8_fp4_sparse_mqa_logits(
        (q_data, q_scale),
        (k_data, k_scale),
        prepare_weights(weights),
        schedule_meta,
        num_max_sparse_blocks,
        sparse_block_kv,
    )


def paged_sparse_mqa_logits_metadata(
    context_lens: torch.Tensor,
    block_table: torch.Tensor,
    indices: torch.Tensor,
    page_kv: int,
    sparse_blocks: torch.Tensor,
    qk_dtype: torch.dtype,
    sparse_block_kv: int,
) -> torch.Tensor:
    """Schedule metadata for :func:`paged_sparse_mqa_logits`.

    ``context_lens`` follows the dense paged convention ``[tokens, 1]`` here;
    the pinned sparse metadata API takes the flattened ``[tokens]`` view.
    """
    if context_lens.dim() == 2 and context_lens.shape[1] == 1:
        context_lens = context_lens.squeeze(1)
    if context_lens.dim() != 1 or context_lens.dtype != torch.int32 or context_lens.stride(0) != 1:
        raise ValueError("paged sparse metadata expects int32 context_lens [tokens] or [tokens, 1]")
    return load_deepgemm().get_paged_sparse_mqa_logits_metadata(
        context_lens, block_table, indices, page_kv, sparse_blocks, qk_dtype, sparse_block_kv
    )


def paged_sparse_mqa_logits(
    q_data: torch.Tensor,
    q_scale: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    schedule_meta: torch.Tensor,
    num_max_sparse_blocks: int,
    sparse_block_kv: int,
) -> torch.Tensor:
    """Paged sparse MQA logits; ``q_data`` must already be ``[T, 1, H, 64]``."""
    return load_deepgemm().fp8_fp4_paged_sparse_mqa_logits(
        (q_data, q_scale),
        kv_cache,
        prepare_weights(weights),
        schedule_meta,
        num_max_sparse_blocks,
        sparse_block_kv,
    )
