#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#


import torch
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

import vllm_ascend.envs as envs
from vllm_ascend.ops.triton.triton_utils import (
    DEFAULT_UB_SIZE_BYTES,
    extract_slice,
    get_ub_size_bytes,
    get_vectorcore_num,
    insert_slice,
)


def _index_payload_width(head_size: int) -> int:
    """Size the PCP row in int32 words: packed BF16 key followed by T/H/W."""
    bf16_per_word = 2
    position_axes = 3
    return head_size // bf16_per_word + position_axes


def _validate_qk_weights(
    q_weight: torch.Tensor, k_weight: torch.Tensor, head_size: int, projection: torch.Tensor
) -> None:
    for weight in (q_weight, k_weight):
        if (
            weight.shape != (head_size,)
            or not weight.is_contiguous()
            or weight.dtype not in (torch.bfloat16, torch.float16, torch.float32)
            or weight.device != projection.device
        ):
            raise ValueError("QSA Q/K weights must match the head width, dtype and device")


def _validate_gate_output(gate: torch.Tensor, projection: torch.Tensor, width: int) -> None:
    if (
        gate.shape != (projection.shape[0], width)
        or not gate.is_contiguous()
        or gate.dtype != projection.dtype
        or gate.device != projection.device
    ):
        raise ValueError("gate_output must match the packed gate shape, dtype and device")


def _validate_rope_positions(
    positions: torch.Tensor,
    cache: torch.Tensor,
    tensor: torch.Tensor,
    rope_dim: int,
) -> None:
    """Check the direct-gather ABI using metadata only (safe during capture)."""
    if positions.ndim not in (1, 2) or (positions.ndim == 2 and positions.shape[0] != 3):
        raise ValueError("QKV RoPE positions must have one or three axes")
    if positions.shape[-1] != tensor.shape[0] or positions.dtype not in (torch.int32, torch.int64):
        raise ValueError("QKV RoPE positions must be integer positions for every token")
    if cache.ndim != 2 or cache.shape[0] == 0 or cache.shape[1] != rope_dim or cache.stride(1) != 1:
        raise ValueError("QKV rotary cache must have nonempty, contiguous rotary rows")
    if tensor.dtype != torch.bfloat16 or cache.dtype != tensor.dtype:
        raise ValueError("QKV direct rotary gathering requires a BF16 cache and input")
    if positions.device != tensor.device or cache.device != tensor.device:
        raise ValueError("QKV RoPE positions, rotary cache and input must share a device")


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "front_core_num",
        "num_tokens_each_front_core",
        "num_tokens_each_tail_core",
        "position_stride_axis",
        "position_stride_token",
        "cache_stride",
        "cache_rows",
    ]
)
def split_qkv_rmsnorm_mrope_kernel(
    in_qkv_ptr: torch.Tensor,
    q_weight_ptr: torch.Tensor,
    q_bias_ptr: torch.Tensor,
    k_weight_ptr: torch.Tensor,
    k_bias_ptr: torch.Tensor,
    cos_sin_ptr: torch.Tensor,
    out_q_ptr: torch.Tensor,
    out_k_ptr: torch.Tensor,
    out_v_ptr: torch.Tensor,
    out_gate_ptr: torch.Tensor,
    index_q_weight_ptr: torch.Tensor,
    out_index_q_ptr: torch.Tensor,
    out_index_k_ptr: torch.Tensor,
    out_index_payload_ptr: torch.Tensor,
    num_tokens,
    front_core_num,
    num_tokens_each_front_core,
    num_tokens_each_tail_core,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    Q_SIZE: tl.constexpr,
    KV_SIZE: tl.constexpr,
    EPS: tl.constexpr,
    mrope_section_t,
    mrope_section_h,
    mrope_section_w,
    HAS_BIAS: tl.constexpr,
    IS_INTERLEAVED: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    HALF_ROPE_DIM: tl.constexpr,
    IS_PARTIAL_ROPE: tl.constexpr,
    GATE_SIZE: tl.constexpr,
    INPUT_ROW_SIZE: tl.constexpr,
    OUT_K_STRIDE_TOKEN: tl.constexpr,
    OUT_V_STRIDE_TOKEN: tl.constexpr,
    NUM_INDEX_Q_HEADS: tl.constexpr,
    INDEX_HEAD_SIZE: tl.constexpr,
    INDEX_Q_SIZE: tl.constexpr,
    INDEX_K_SIZE: tl.constexpr,
    INDEX_PAYLOAD_WIDTH: tl.constexpr,
    INDEX_EPS: tl.constexpr,
    HAS_INDEXER: tl.constexpr,
    WEIGHT_OFFSET: tl.constexpr,
    positions_ptr,
    position_stride_axis,
    position_stride_token,
    cache_stride,
    cache_rows,
    GATHER_CACHE: tl.constexpr,
    index_projection_ptr=None,
    INDEX_INPUT_ROW_SIZE: tl.constexpr = 0,
    SEPARATE_INDEXER_INPUT: tl.constexpr = False,
):
    block_idx = tl.program_id(0)

    loop_num = num_tokens_each_front_core
    if block_idx >= front_core_num:
        loop_num = num_tokens_each_tail_core

    block_offset = num_tokens_each_front_core * block_idx
    if block_idx >= front_core_num:
        block_offset = (
            num_tokens_each_front_core * front_core_num + (block_idx - front_core_num) * num_tokens_each_tail_core
        )

    q_rmsnorm_weight = tl.load(q_weight_ptr + tl.arange(0, HEAD_SIZE))
    k_rmsnorm_weight = tl.load(k_weight_ptr + tl.arange(0, HEAD_SIZE))
    if HAS_INDEXER:
        index_q_rmsnorm_weight = tl.load(index_q_weight_ptr + tl.arange(0, INDEX_HEAD_SIZE)).to(tl.float32) + 1.0

    if WEIGHT_OFFSET != 0.0 or GATHER_CACHE:
        # Match (1 + weight) in the parameter dtype, including BF16 rounding.
        q_rmsnorm_weight = (q_rmsnorm_weight.to(tl.float32) + (WEIGHT_OFFSET if WEIGHT_OFFSET != 0.0 else 1.0)).to(
            q_rmsnorm_weight.dtype
        )
        k_rmsnorm_weight = (k_rmsnorm_weight.to(tl.float32) + (WEIGHT_OFFSET if WEIGHT_OFFSET != 0.0 else 1.0)).to(
            k_rmsnorm_weight.dtype
        )

    if HAS_BIAS:
        q_bias = tl.load(q_bias_ptr + tl.arange(0, HEAD_SIZE))
        k_bias = tl.load(k_bias_ptr + tl.arange(0, HEAD_SIZE))

    for index in range(loop_num):
        # int64 so that token_id * stride does not overflow int32 for large batches.
        token_id = (block_offset + index).to(tl.int64)
        ## load ##
        # q
        in_q_offset = in_qkv_ptr + token_id * INPUT_ROW_SIZE
        if GATE_SIZE > 0:
            in_q_gate_tensor = (
                tl.load(in_q_offset + tl.arange(0, Q_SIZE + GATE_SIZE))
                .to(tl.float32)
                .reshape(NUM_Q_HEADS, HEAD_SIZE * 2)
            )
            in_q_tensor = extract_slice(
                in_q_gate_tensor,
                offsets=(0, 0),
                sizes=(NUM_Q_HEADS, HEAD_SIZE),
                strides=(1, 1),
            )
            in_gate_tensor = extract_slice(
                in_q_gate_tensor,
                offsets=(0, HEAD_SIZE),
                sizes=(NUM_Q_HEADS, HEAD_SIZE),
                strides=(1, 1),
            ).reshape(Q_SIZE)
        else:
            in_q_tensor = tl.load(in_q_offset + tl.arange(0, Q_SIZE)).to(tl.float32).reshape(NUM_Q_HEADS, HEAD_SIZE)

        # k
        in_k_offset = in_q_offset + Q_SIZE + GATE_SIZE
        in_k_tensor = tl.load(in_k_offset + tl.arange(0, KV_SIZE)).to(tl.float32).reshape(NUM_KV_HEADS, HEAD_SIZE)
        # v
        in_v_offset = in_k_offset + KV_SIZE
        in_v_tensor = tl.load(in_v_offset + tl.arange(0, KV_SIZE))

        if HAS_INDEXER:
            if SEPARATE_INDEXER_INPUT:
                index_q_offset = index_projection_ptr + token_id * INDEX_INPUT_ROW_SIZE
            else:
                index_q_offset = in_q_offset + Q_SIZE + GATE_SIZE + 2 * KV_SIZE
            index_q_tensor = (
                tl.load(index_q_offset + tl.arange(0, INDEX_Q_SIZE))
                .to(tl.float32)
                .reshape(NUM_INDEX_Q_HEADS, INDEX_HEAD_SIZE)
            )
            index_k_offset = index_q_offset + INDEX_Q_SIZE
            index_k_tensor = tl.load(index_k_offset + tl.arange(0, INDEX_K_SIZE))

        # cos, sin
        cos_offsets = tl.arange(0, HALF_ROPE_DIM)
        if IS_INTERLEAVED:
            h_mask = ((cos_offsets % 3) == 1) & (cos_offsets <= 3 * mrope_section_h)
            w_mask = ((cos_offsets % 3) == 2) & (cos_offsets <= 3 * mrope_section_w)
            t_mask = ~(h_mask | w_mask)
        else:
            t_mask = cos_offsets < mrope_section_t
            h_mask = (mrope_section_t - 1 < cos_offsets) & (cos_offsets < mrope_section_t + mrope_section_h)
            w_mask = (mrope_section_t + mrope_section_h - 1 < cos_offsets) & (
                cos_offsets < mrope_section_t + mrope_section_h + mrope_section_w
            )

        if GATHER_CACHE:
            position_row = positions_ptr + token_id * position_stride_token
            t_pos = tl.minimum(tl.maximum(tl.load(position_row), 0), cache_rows - 1)
            h_pos = tl.minimum(tl.maximum(tl.load(position_row + position_stride_axis), 0), cache_rows - 1)
            w_pos = tl.minimum(tl.maximum(tl.load(position_row + 2 * position_stride_axis), 0), cache_rows - 1)
            t_cos_offset = cos_sin_ptr + t_pos.to(tl.int64) * cache_stride
            h_cos_offset = cos_sin_ptr + h_pos.to(tl.int64) * cache_stride
            w_cos_offset = cos_sin_ptr + w_pos.to(tl.int64) * cache_stride
        else:
            t_cos_offset = cos_sin_ptr + token_id * ROPE_DIM
            h_cos_offset = t_cos_offset + num_tokens * ROPE_DIM
            w_cos_offset = h_cos_offset + num_tokens * ROPE_DIM
        t_sin_offset = t_cos_offset + HALF_ROPE_DIM
        h_sin_offset = h_cos_offset + HALF_ROPE_DIM
        w_sin_offset = w_cos_offset + HALF_ROPE_DIM

        t_cos_tensor = tl.load(t_cos_offset + cos_offsets, mask=t_mask, other=0)
        h_cos_tensor = tl.load(h_cos_offset + cos_offsets, mask=h_mask, other=0)
        w_cos_tensor = tl.load(w_cos_offset + cos_offsets, mask=w_mask, other=0)
        t_sin_tensor = tl.load(t_sin_offset + cos_offsets, mask=t_mask, other=0)
        h_sin_tensor = tl.load(h_sin_offset + cos_offsets, mask=h_mask, other=0)
        w_sin_tensor = tl.load(w_sin_offset + cos_offsets, mask=w_mask, other=0)

        cos_tensor = (t_cos_tensor + h_cos_tensor + w_cos_tensor).to(tl.float32).reshape(1, HALF_ROPE_DIM)
        cos_tensor = tl.broadcast_to(cos_tensor, (2, HALF_ROPE_DIM)).reshape(1, ROPE_DIM)

        sin_tensor = (t_sin_tensor + h_sin_tensor + w_sin_tensor).to(tl.float32).reshape(1, HALF_ROPE_DIM)
        sin_tensor = tl.broadcast_to(sin_tensor, (2, HALF_ROPE_DIM)).reshape(1, ROPE_DIM)

        ## compute ##
        # q-rmsnorm
        squares = in_q_tensor * in_q_tensor
        variances = tl.sum(squares, axis=1) / HEAD_SIZE
        reciprocal_std = (1 / tl.sqrt(variances + EPS)).reshape(NUM_Q_HEADS, 1)
        q_normalized = in_q_tensor * reciprocal_std
        q_normalized = q_normalized * q_rmsnorm_weight
        if HAS_BIAS:
            q_normalized = q_normalized + q_bias

        # k-rmsnorm
        squares = in_k_tensor * in_k_tensor
        variances = tl.sum(squares, axis=1) / HEAD_SIZE
        reciprocal_std = (1 / tl.sqrt(variances + EPS)).reshape(NUM_KV_HEADS, 1)
        k_normalized = in_k_tensor * reciprocal_std
        k_normalized = k_normalized * k_rmsnorm_weight
        if HAS_BIAS:
            k_normalized = k_normalized + k_bias

        # q-mrope
        x1 = extract_slice(
            q_normalized,
            offsets=(0, 0),
            sizes=(NUM_Q_HEADS, HALF_ROPE_DIM),
            strides=(1, 1),
        )
        x2 = extract_slice(
            q_normalized,
            offsets=(0, HALF_ROPE_DIM),
            sizes=(NUM_Q_HEADS, HALF_ROPE_DIM),
            strides=(1, 1),
        )
        cat_x = tl.zeros((NUM_Q_HEADS, ROPE_DIM), dtype=tl.float32)
        cat_x = insert_slice(
            cat_x,
            -x2,
            offsets=(0, 0),
            sizes=(NUM_Q_HEADS, HALF_ROPE_DIM),
            strides=(1, 1),
        )
        cat_x = insert_slice(
            cat_x,
            x1,
            offsets=(0, HALF_ROPE_DIM),
            sizes=(NUM_Q_HEADS, HALF_ROPE_DIM),
            strides=(1, 1),
        )
        if IS_PARTIAL_ROPE:
            orig_qk = extract_slice(
                q_normalized,
                offsets=(0, 0),
                sizes=(NUM_Q_HEADS, ROPE_DIM),
                strides=(1, 1),
            )
        else:
            orig_qk = q_normalized
        roped_q = cat_x * sin_tensor + orig_qk * cos_tensor

        # k-mrope
        y1 = extract_slice(
            k_normalized,
            offsets=(0, 0),
            sizes=(NUM_KV_HEADS, HALF_ROPE_DIM),
            strides=(1, 1),
        )
        y2 = extract_slice(
            k_normalized,
            offsets=(0, HALF_ROPE_DIM),
            sizes=(NUM_KV_HEADS, HALF_ROPE_DIM),
            strides=(1, 1),
        )
        cat_y = tl.zeros((NUM_KV_HEADS, ROPE_DIM), dtype=tl.float32)
        cat_y = insert_slice(
            cat_y,
            -y2,
            offsets=(0, 0),
            sizes=(NUM_KV_HEADS, HALF_ROPE_DIM),
            strides=(1, 1),
        )
        cat_y = insert_slice(
            cat_y,
            y1,
            offsets=(0, HALF_ROPE_DIM),
            sizes=(NUM_KV_HEADS, HALF_ROPE_DIM),
            strides=(1, 1),
        )
        if IS_PARTIAL_ROPE:
            orig_qk = extract_slice(
                k_normalized,
                offsets=(0, 0),
                sizes=(NUM_KV_HEADS, ROPE_DIM),
                strides=(1, 1),
            )
        else:
            orig_qk = k_normalized
        roped_k = cat_y * sin_tensor + orig_qk * cos_tensor

        if IS_PARTIAL_ROPE:
            q_normalized = insert_slice(
                q_normalized,
                roped_q,
                offsets=(0, 0),
                sizes=(NUM_Q_HEADS, ROPE_DIM),
                strides=(1, 1),
            )
            k_normalized = insert_slice(
                k_normalized,
                roped_k,
                offsets=(0, 0),
                sizes=(NUM_KV_HEADS, ROPE_DIM),
                strides=(1, 1),
            )
        else:
            q_normalized = roped_q
            k_normalized = roped_k

        if HAS_INDEXER:
            index_squares = index_q_tensor * index_q_tensor
            index_variance = tl.sum(index_squares, axis=1) / INDEX_HEAD_SIZE
            index_reciprocal_std = tl.rsqrt(index_variance + INDEX_EPS).reshape(NUM_INDEX_Q_HEADS, 1)
            index_normalized = (index_q_tensor * index_reciprocal_std * index_q_rmsnorm_weight).to(tl.bfloat16)
            index_first = extract_slice(
                index_normalized,
                offsets=(0, 0),
                sizes=(NUM_INDEX_Q_HEADS, HALF_ROPE_DIM),
                strides=(1, 1),
            )
            index_second = extract_slice(
                index_normalized,
                offsets=(0, HALF_ROPE_DIM),
                sizes=(NUM_INDEX_Q_HEADS, HALF_ROPE_DIM),
                strides=(1, 1),
            )
            index_cos = extract_slice(
                cos_tensor,
                offsets=(0, 0),
                sizes=(1, HALF_ROPE_DIM),
                strides=(1, 1),
            )
            index_sin = extract_slice(
                sin_tensor,
                offsets=(0, 0),
                sizes=(1, HALF_ROPE_DIM),
                strides=(1, 1),
            )
            index_first_cos = (index_first * index_cos).to(tl.bfloat16)
            index_second_sin = (index_second * index_sin).to(tl.bfloat16)
            index_second_cos = (index_second * index_cos).to(tl.bfloat16)
            index_first_sin = (index_first * index_sin).to(tl.bfloat16)
            index_rotary = tl.zeros((NUM_INDEX_Q_HEADS, ROPE_DIM), dtype=tl.bfloat16)
            index_rotary = insert_slice(
                index_rotary,
                (index_first_cos - index_second_sin).to(tl.bfloat16),
                offsets=(0, 0),
                sizes=(NUM_INDEX_Q_HEADS, HALF_ROPE_DIM),
                strides=(1, 1),
            )
            index_rotary = insert_slice(
                index_rotary,
                (index_second_cos + index_first_sin).to(tl.bfloat16),
                offsets=(0, HALF_ROPE_DIM),
                sizes=(NUM_INDEX_Q_HEADS, HALF_ROPE_DIM),
                strides=(1, 1),
            )
            index_normalized = insert_slice(
                index_normalized,
                index_rotary,
                offsets=(0, 0),
                sizes=(NUM_INDEX_Q_HEADS, ROPE_DIM),
                strides=(1, 1),
            )

        ## store ##
        # out_q
        out_q_offset = out_q_ptr + token_id * Q_SIZE
        out_q_indices = tl.arange(0, Q_SIZE)
        tl.store(out_q_offset + out_q_indices, q_normalized.reshape(Q_SIZE))

        # out_k
        out_k_offset = out_k_ptr + token_id * OUT_K_STRIDE_TOKEN
        out_k_indices = tl.arange(0, KV_SIZE)
        tl.store(out_k_offset + out_k_indices, k_normalized.reshape(KV_SIZE))

        # out_v
        out_v_offset = out_v_ptr + token_id * OUT_V_STRIDE_TOKEN
        tl.store(out_v_offset + tl.arange(0, KV_SIZE), in_v_tensor)

        # out_gate
        if GATE_SIZE > 0:
            out_gate_offset = out_gate_ptr + token_id * GATE_SIZE
            tl.store(out_gate_offset + tl.arange(0, GATE_SIZE), in_gate_tensor)

        if HAS_INDEXER:
            tl.store(
                out_index_q_ptr + token_id * INDEX_Q_SIZE + tl.arange(0, INDEX_Q_SIZE),
                index_normalized.reshape(INDEX_Q_SIZE),
            )
            tl.store(
                out_index_k_ptr + token_id * INDEX_K_SIZE + tl.arange(0, INDEX_K_SIZE),
                index_k_tensor,
            )
            # Pack adjacent BF16 bit patterns into the low/high halves of an int32.
            BF16_BITS: tl.constexpr = 16
            BF16_MASK: tl.constexpr = (1 << BF16_BITS) - 1
            KEY_WORDS: tl.constexpr = INDEX_K_SIZE // 2
            POSITION_AXES: tl.constexpr = INDEX_PAYLOAD_WIDTH - KEY_WORDS
            key_bits = index_k_tensor.to(tl.uint16, bitcast=True).to(tl.int32)
            even_bits = extract_slice(
                key_bits,
                offsets=(0,),
                sizes=(KEY_WORDS,),
                strides=(2,),
            )
            odd_bits = extract_slice(
                key_bits,
                offsets=(1,),
                sizes=(KEY_WORDS,),
                strides=(2,),
            )
            payload = out_index_payload_ptr + token_id * INDEX_PAYLOAD_WIDTH
            tl.store(
                payload + tl.arange(0, KEY_WORDS),
                (even_bits & BF16_MASK) | ((odd_bits & BF16_MASK) << BF16_BITS),
            )
            tl.store(
                payload + KEY_WORDS + tl.arange(0, POSITION_AXES),
                tl.load(position_row + tl.arange(0, POSITION_AXES) * position_stride_axis).to(tl.int32),
            )




def _get_mrope_ub_budget_bytes() -> int:
    """Return NPU UB size in bytes, falling back safely when Triton properties are uninitialized."""
    try:
        return get_ub_size_bytes()
    except AssertionError:
        return DEFAULT_UB_SIZE_BYTES


def _select_mrope_v2_max_head_tile(
    head_size: int,
    has_gate: bool,
    ub_bytes: int | None = None,
) -> int:
    """Compute the maximum HEAD_TILE that fits safely inside the hardware UB budget."""
    budget = _get_mrope_ub_budget_bytes() if ub_bytes is None else ub_bytes
    usable_bytes = int(budget * 0.75)
    bytes_per_elem = 32 if has_gate else 24
    max_ht = usable_bytes // max(1, head_size * bytes_per_elem)
    return max(1, min(32, max_ht))


def _select_mrope_v2_large_tiles(
    head_size: int,
    has_gate: bool,
    block_m: int | None = None,
    head_tile: int | None = None,
    ub_bytes: int | None = None,
) -> tuple[int, int]:
    """Select (BLOCK_M, HEAD_TILE) for the v2 large kernel respecting the hardware UB budget."""
    bm = 4 if block_m is None else block_m
    ht = 4 if head_tile is None else head_tile
    if block_m is not None and head_tile is not None:
        return bm, ht
    budget = _get_mrope_ub_budget_bytes() if ub_bytes is None else ub_bytes
    usable_bytes = int(budget * 0.75)
    bytes_per_elem = 32 if has_gate else 24
    while bm * ht * head_size * bytes_per_elem > usable_bytes and (bm > 1 or ht > 1):
        if block_m is None and bm >= ht and bm > 1:
            bm = max(1, bm // 2)
        elif head_tile is None and ht > 1:
            ht = max(1, ht // 2)
        elif block_m is None and bm > 1:
            bm = max(1, bm // 2)
        else:
            break
    return bm, ht


@triton.jit(
    do_not_specialize=[
        "stride_qkv_t",
        "stride_cs_p",
        "stride_cs_t",
        "mrope_section_t",
        "mrope_section_h",
        "mrope_section_w",
    ]
)
def split_qkv_rmsnorm_mrope_v2_small_kernel(
    in_qkv_ptr,
    q_weight_ptr,
    q_bias_ptr,
    k_weight_ptr,
    k_bias_ptr,
    cos_sin_ptr,
    out_q_ptr,
    out_k_ptr,
    out_v_ptr,
    out_gate_ptr,
    stride_qkv_t,
    stride_cs_p,
    stride_cs_t,
    mrope_section_t,
    mrope_section_h,
    mrope_section_w,
    num_q_heads: tl.constexpr,
    num_kv_heads: tl.constexpr,
    head_size: tl.constexpr,
    q_size: tl.constexpr,
    kv_size: tl.constexpr,
    eps: tl.constexpr,
    has_q_bias: tl.constexpr,
    has_k_bias: tl.constexpr,
    has_gate: tl.constexpr,
    is_interleaved: tl.constexpr,
    half_rope_dim: tl.constexpr,
    gate_size: tl.constexpr,
    HEAD_TILE: tl.constexpr,
    KV_TILE: tl.constexpr,
    Q_GROUPS: tl.constexpr,
    SINGLE_PLANE_ROPE: tl.constexpr,
):
    tok = tl.program_id(0)
    bid = tl.program_id(1)

    cos_offsets = tl.arange(0, half_rope_dim)
    t_mask = cos_offsets < mrope_section_t
    h_mask = (mrope_section_t - 1 < cos_offsets) & (cos_offsets < mrope_section_t + mrope_section_h)
    w_mask = (mrope_section_t + mrope_section_h - 1 < cos_offsets) & (
        cos_offsets < mrope_section_t + mrope_section_h + mrope_section_w
    )
    if is_interleaved:
        h_mask = ((cos_offsets % 3) == 1) & (cos_offsets <= 3 * mrope_section_h)
        w_mask = ((cos_offsets % 3) == 2) & (cos_offsets <= 3 * mrope_section_w)
        t_mask = ~(h_mask | w_mask)

    if SINGLE_PLANE_ROPE:
        cos_row = tl.load(cos_sin_ptr + tok * stride_cs_t + cos_offsets).to(tl.float32)
        sin_row = tl.load(cos_sin_ptr + tok * stride_cs_t + half_rope_dim + cos_offsets).to(tl.float32)
    else:
        base = cos_sin_ptr + tok * stride_cs_t
        t_cos = tl.load(base + cos_offsets, mask=t_mask, other=0.0)
        h_cos = tl.load(base + stride_cs_p + cos_offsets, mask=h_mask, other=0.0)
        w_cos = tl.load(base + 2 * stride_cs_p + cos_offsets, mask=w_mask, other=0.0)
        cos_row = (t_cos + h_cos + w_cos).to(tl.float32)
        sin_base = base + half_rope_dim
        t_sin = tl.load(sin_base + cos_offsets, mask=t_mask, other=0.0)
        h_sin = tl.load(sin_base + stride_cs_p + cos_offsets, mask=h_mask, other=0.0)
        w_sin = tl.load(sin_base + 2 * stride_cs_p + cos_offsets, mask=w_mask, other=0.0)
        sin_row = (t_sin + h_sin + w_sin).to(tl.float32)

    d_offs = tl.arange(0, head_size)
    q_w = tl.load(q_weight_ptr + d_offs).to(tl.float32)
    k_w = tl.load(k_weight_ptr + d_offs).to(tl.float32)
    if has_q_bias:
        q_b = tl.load(q_bias_ptr + d_offs).to(tl.float32)
    if has_k_bias:
        k_b = tl.load(k_bias_ptr + d_offs).to(tl.float32)

    if has_gate:
        q_head_stride = 2 * head_size
        k_base = 2 * q_size
        qg_offs = tl.arange(0, 2 * head_size)
    else:
        q_head_stride = head_size
        k_base = q_size

    if bid < Q_GROUPS:
        q_head_r = bid * HEAD_TILE + tl.arange(0, HEAD_TILE)
        q_hm = q_head_r < num_q_heads
        if has_gate:
            qg_off = tok * stride_qkv_t + q_head_r[:, None] * q_head_stride + qg_offs[None, :]
            qg_raw = tl.load(in_qkv_ptr + qg_off, mask=q_hm[:, None], other=0.0)
            q_raw = extract_slice(qg_raw, offsets=(0, 0), sizes=(HEAD_TILE, head_size), strides=(1, 1))
            gate_raw = extract_slice(qg_raw, offsets=(0, head_size), sizes=(HEAD_TILE, head_size), strides=(1, 1))
        else:
            q_off = tok * stride_qkv_t + q_head_r[:, None] * q_head_stride + d_offs[None, :]
            q_raw = tl.load(in_qkv_ptr + q_off, mask=q_hm[:, None], other=0.0)
        q = q_raw.to(tl.float32)
        q_var = tl.sum(q * q, axis=1) / head_size
        q_inv = 1.0 / tl.sqrt(q_var + eps)
        qn = q * q_inv[:, None]
        qn = qn * q_w[None, :]
        if has_q_bias:
            qn = qn + q_b[None, :]

        qx1 = extract_slice(qn, offsets=(0, 0), sizes=(HEAD_TILE, half_rope_dim), strides=(1, 1))
        qx2 = extract_slice(qn, offsets=(0, half_rope_dim), sizes=(HEAD_TILE, half_rope_dim), strides=(1, 1))
        qcos_h = tl.broadcast_to(cos_row[None, :], (HEAD_TILE, half_rope_dim))
        qsin_h = tl.broadcast_to(sin_row[None, :], (HEAD_TILE, half_rope_dim))
        qrot1 = qx1 * qcos_h - qx2 * qsin_h
        qrot2 = qx2 * qcos_h + qx1 * qsin_h
        q_out = insert_slice(qn, qrot1, offsets=(0, 0), sizes=(HEAD_TILE, half_rope_dim), strides=(1, 1))
        q_out = insert_slice(
            q_out, qrot2, offsets=(0, half_rope_dim), sizes=(HEAD_TILE, half_rope_dim), strides=(1, 1)
        )
        q_out_base = out_q_ptr + tok * q_size + q_head_r[:, None] * head_size
        tl.store(q_out_base + d_offs[None, :], q_out.to(q_raw.dtype), mask=q_hm[:, None])

        if has_gate:
            tl.store(
                out_gate_ptr + tok * gate_size + q_head_r[:, None] * head_size + d_offs[None, :],
                gate_raw,
                mask=q_hm[:, None],
            )
    else:
        kv_gid = bid - Q_GROUPS
        kv_head_r = kv_gid * KV_TILE + tl.arange(0, KV_TILE)
        kv_hm = kv_head_r < num_kv_heads

        k_off = tok * stride_qkv_t + k_base + kv_head_r[:, None] * head_size + d_offs[None, :]
        k_raw = tl.load(in_qkv_ptr + k_off, mask=kv_hm[:, None], other=0.0)
        k = k_raw.to(tl.float32)
        k_var = tl.sum(k * k, axis=1) / head_size
        k_inv = 1.0 / tl.sqrt(k_var + eps)
        kn = k * k_inv[:, None]
        kn = kn * k_w[None, :]
        if has_k_bias:
            kn = kn + k_b[None, :]

        kx1 = extract_slice(kn, offsets=(0, 0), sizes=(KV_TILE, half_rope_dim), strides=(1, 1))
        kx2 = extract_slice(kn, offsets=(0, half_rope_dim), sizes=(KV_TILE, half_rope_dim), strides=(1, 1))
        kcos_h = tl.broadcast_to(cos_row[None, :], (KV_TILE, half_rope_dim))
        ksin_h = tl.broadcast_to(sin_row[None, :], (KV_TILE, half_rope_dim))
        krot1 = kx1 * kcos_h - kx2 * ksin_h
        krot2 = kx2 * kcos_h + kx1 * ksin_h
        k_out = insert_slice(kn, krot1, offsets=(0, 0), sizes=(KV_TILE, half_rope_dim), strides=(1, 1))
        k_out = insert_slice(
            k_out, krot2, offsets=(0, half_rope_dim), sizes=(KV_TILE, half_rope_dim), strides=(1, 1)
        )
        k_out_base = out_k_ptr + tok * kv_size + kv_head_r[:, None] * head_size
        tl.store(k_out_base + d_offs[None, :], k_out.to(k_raw.dtype), mask=kv_hm[:, None])

        v_off = tok * stride_qkv_t + k_base + kv_size + kv_head_r[:, None] * head_size + d_offs[None, :]
        v_raw = tl.load(in_qkv_ptr + v_off, mask=kv_hm[:, None])
        tl.store(
            out_v_ptr + tok * kv_size + kv_head_r[:, None] * head_size + d_offs[None, :],
            v_raw,
            mask=kv_hm[:, None],
        )


@triton.jit(
    do_not_specialize=[
        "stride_qkv_t",
        "stride_cs_p",
        "stride_cs_t",
        "T",
        "tiles_per_prog",
        "num_tiles",
        "mrope_section_t",
        "mrope_section_h",
        "mrope_section_w",
    ]
)
def split_qkv_rmsnorm_mrope_v2_large_kernel(
    in_qkv_ptr,
    q_weight_ptr,
    q_bias_ptr,
    k_weight_ptr,
    k_bias_ptr,
    cos_sin_ptr,
    out_q_ptr,
    out_k_ptr,
    out_v_ptr,
    out_gate_ptr,
    T,
    tiles_per_prog,
    num_tiles,
    stride_qkv_t,
    stride_cs_p,
    stride_cs_t,
    mrope_section_t,
    mrope_section_h,
    mrope_section_w,
    num_q_heads: tl.constexpr,
    num_kv_heads: tl.constexpr,
    head_size: tl.constexpr,
    q_size: tl.constexpr,
    kv_size: tl.constexpr,
    eps: tl.constexpr,
    has_q_bias: tl.constexpr,
    has_k_bias: tl.constexpr,
    has_gate: tl.constexpr,
    is_interleaved: tl.constexpr,
    half_rope_dim: tl.constexpr,
    BLOCK_M: tl.constexpr,
    HEAD_TILE: tl.constexpr,
    KV_TILE: tl.constexpr,
    Q_BLOCKS: tl.constexpr,
    KV_BLOCKS: tl.constexpr,
    SINGLE_PLANE_ROPE: tl.constexpr,
):
    pid = tl.program_id(0)

    cos_offsets = tl.arange(0, half_rope_dim)
    t_mask = cos_offsets < mrope_section_t
    h_mask = (mrope_section_t - 1 < cos_offsets) & (cos_offsets < mrope_section_t + mrope_section_h)
    w_mask = (mrope_section_t + mrope_section_h - 1 < cos_offsets) & (
        cos_offsets < mrope_section_t + mrope_section_h + mrope_section_w
    )
    if is_interleaved:
        h_mask = ((cos_offsets % 3) == 1) & (cos_offsets <= 3 * mrope_section_h)
        w_mask = ((cos_offsets % 3) == 2) & (cos_offsets <= 3 * mrope_section_w)
        t_mask = ~(h_mask | w_mask)

    d_offs = tl.arange(0, head_size)
    q_w = tl.load(q_weight_ptr + d_offs).to(tl.float32)
    k_w = tl.load(k_weight_ptr + d_offs).to(tl.float32)
    if has_q_bias:
        q_b = tl.load(q_bias_ptr + d_offs).to(tl.float32)
    if has_k_bias:
        k_b = tl.load(k_bias_ptr + d_offs).to(tl.float32)

    if has_gate:
        q_head_stride = 2 * head_size
        k_base = 2 * q_size
    else:
        q_head_stride = head_size
        k_base = q_size

    start_tile = pid * tiles_per_prog
    end_tile = tl.minimum(start_tile + tiles_per_prog, num_tiles)
    for tile in range(start_tile, end_tile):
        t0 = tile * BLOCK_M
        t_vec = t0 + tl.arange(0, BLOCK_M)
        row_mask = t_vec < T

        if SINGLE_PLANE_ROPE:
            cos_tile = tl.load(
                cos_sin_ptr + t_vec[:, None] * stride_cs_t + cos_offsets[None, :],
                mask=row_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            sin_tile = tl.load(
                cos_sin_ptr + t_vec[:, None] * stride_cs_t + half_rope_dim + cos_offsets[None, :],
                mask=row_mask[:, None],
                other=0.0,
            ).to(tl.float32)
        else:
            base = cos_sin_ptr + t_vec[:, None] * stride_cs_t + cos_offsets[None, :]
            t_cos = tl.load(base, mask=row_mask[:, None] & t_mask[None, :], other=0.0)
            h_cos = tl.load(base + stride_cs_p, mask=row_mask[:, None] & h_mask[None, :], other=0.0)
            w_cos = tl.load(base + 2 * stride_cs_p, mask=row_mask[:, None] & w_mask[None, :], other=0.0)
            cos_tile = (t_cos + h_cos + w_cos).to(tl.float32)
            sin_base = base + half_rope_dim
            t_sin = tl.load(sin_base, mask=row_mask[:, None] & t_mask[None, :], other=0.0)
            h_sin = tl.load(sin_base + stride_cs_p, mask=row_mask[:, None] & h_mask[None, :], other=0.0)
            w_sin = tl.load(sin_base + 2 * stride_cs_p, mask=row_mask[:, None] & w_mask[None, :], other=0.0)
            sin_tile = (t_sin + h_sin + w_sin).to(tl.float32)

        cos_rows_q = tl.reshape(
            tl.broadcast_to(cos_tile[:, None, :], (BLOCK_M, HEAD_TILE, half_rope_dim)),
            (BLOCK_M * HEAD_TILE, half_rope_dim),
        )
        sin_rows_q = tl.reshape(
            tl.broadcast_to(sin_tile[:, None, :], (BLOCK_M, HEAD_TILE, half_rope_dim)),
            (BLOCK_M * HEAD_TILE, half_rope_dim),
        )

        # Q (and gate) head tiles
        for qt in range(Q_BLOCKS):
            qh0 = qt * HEAD_TILE
            qr = tl.arange(0, BLOCK_M * HEAD_TILE)
            qtok_r = t0 + qr // HEAD_TILE
            qhead_r = qh0 + qr % HEAD_TILE
            qrm = (qtok_r < T) & (qhead_r < num_q_heads)
            q_out_base = qtok_r[:, None] * q_size + qhead_r[:, None] * head_size

            q_off = qtok_r[:, None] * stride_qkv_t + qhead_r[:, None] * q_head_stride + d_offs[None, :]
            q_raw = tl.load(in_qkv_ptr + q_off, mask=qrm[:, None], other=0.0)
            if has_gate:
                gate_raw = tl.load(in_qkv_ptr + q_off + head_size, mask=qrm[:, None])

            q = q_raw.to(tl.float32)
            q_var = tl.sum(q * q, axis=1) / head_size
            q_inv = 1.0 / tl.sqrt(q_var + eps)
            qn = q * q_inv[:, None]
            qn = qn * q_w[None, :]
            if has_q_bias:
                qn = qn + q_b[None, :]

            qx1 = extract_slice(qn, offsets=(0, 0), sizes=(BLOCK_M * HEAD_TILE, half_rope_dim), strides=(1, 1))
            qx2 = extract_slice(
                qn, offsets=(0, half_rope_dim), sizes=(BLOCK_M * HEAD_TILE, half_rope_dim), strides=(1, 1)
            )
            qrot1 = qx1 * cos_rows_q - qx2 * sin_rows_q
            qrot2 = qx2 * cos_rows_q + qx1 * sin_rows_q
            q_out = insert_slice(qn, qrot1, offsets=(0, 0), sizes=(BLOCK_M * HEAD_TILE, half_rope_dim), strides=(1, 1))
            q_out = insert_slice(
                q_out,
                qrot2,
                offsets=(0, half_rope_dim),
                sizes=(BLOCK_M * HEAD_TILE, half_rope_dim),
                strides=(1, 1),
            )
            tl.store(out_q_ptr + q_out_base + d_offs[None, :], q_out.to(q_raw.dtype), mask=qrm[:, None])
            if has_gate:
                tl.store(out_gate_ptr + q_out_base + d_offs[None, :], gate_raw, mask=qrm[:, None])

        if KV_TILE == HEAD_TILE:
            cos_rows_k = cos_rows_q
            sin_rows_k = sin_rows_q
        else:
            cos_rows_k = tl.reshape(
                tl.broadcast_to(cos_tile[:, None, :], (BLOCK_M, KV_TILE, half_rope_dim)),
                (BLOCK_M * KV_TILE, half_rope_dim),
            )
            sin_rows_k = tl.reshape(
                tl.broadcast_to(sin_tile[:, None, :], (BLOCK_M, KV_TILE, half_rope_dim)),
                (BLOCK_M * KV_TILE, half_rope_dim),
            )

        # K and V head tiles
        for kt in range(KV_BLOCKS):
            kh0 = kt * KV_TILE
            kr = tl.arange(0, BLOCK_M * KV_TILE)
            ktok_r = t0 + kr // KV_TILE
            khead_r = kh0 + kr % KV_TILE
            krm = (ktok_r < T) & (khead_r < num_kv_heads)

            k_off = ktok_r[:, None] * stride_qkv_t + k_base + khead_r[:, None] * head_size + d_offs[None, :]
            k_raw = tl.load(in_qkv_ptr + k_off, mask=krm[:, None], other=0.0)
            k = k_raw.to(tl.float32)
            k_var = tl.sum(k * k, axis=1) / head_size
            k_inv = 1.0 / tl.sqrt(k_var + eps)
            kn = k * k_inv[:, None]
            kn = kn * k_w[None, :]
            if has_k_bias:
                kn = kn + k_b[None, :]

            kx1 = extract_slice(kn, offsets=(0, 0), sizes=(BLOCK_M * KV_TILE, half_rope_dim), strides=(1, 1))
            kx2 = extract_slice(
                kn, offsets=(0, half_rope_dim), sizes=(BLOCK_M * KV_TILE, half_rope_dim), strides=(1, 1)
            )
            krot1 = kx1 * cos_rows_k - kx2 * sin_rows_k
            krot2 = kx2 * cos_rows_k + kx1 * sin_rows_k
            k_out = insert_slice(kn, krot1, offsets=(0, 0), sizes=(BLOCK_M * KV_TILE, half_rope_dim), strides=(1, 1))
            k_out = insert_slice(
                k_out,
                krot2,
                offsets=(0, half_rope_dim),
                sizes=(BLOCK_M * KV_TILE, half_rope_dim),
                strides=(1, 1),
            )
            k_out_base = ktok_r[:, None] * kv_size + khead_r[:, None] * head_size
            tl.store(out_k_ptr + k_out_base + d_offs[None, :], k_out.to(k_raw.dtype), mask=krm[:, None])

            v_off = ktok_r[:, None] * stride_qkv_t + k_base + kv_size + khead_r[:, None] * head_size + d_offs[None, :]
            v_raw = tl.load(in_qkv_ptr + v_off, mask=krm[:, None])
            tl.store(out_v_ptr + k_out_base + d_offs[None, :], v_raw, mask=krm[:, None])


def _run_split_qkv_rmsnorm_mrope_v2(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_size: int,
    eps: float,
    mrope_section: list[int],
    is_interleaved: bool,
    rope_dim: int | None = None,
    q_bias: torch.Tensor | None = None,
    k_bias: torch.Tensor | None = None,
    has_gate: bool = False,
    gate_output: torch.Tensor | None = None,
    *,
    block_m: int | None = None,
    head_tile: int | None = None,
    small_head_tile: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    if qkv.ndim != 2 or cos_sin.ndim != 3 or cos_sin.shape[0] != 3 or cos_sin.stride(-1) != 1:
        return None
    if qkv.stride(-1) != 1:
        qkv = qkv.contiguous()

    num_tokens = qkv.shape[0]
    q_size = num_q_heads * head_size
    kv_size = num_kv_heads * head_size
    gate_size = q_size if has_gate else 0
    if rope_dim is None:
        rope_dim = head_size
    half_rope_dim = rope_dim // 2

    q_output = torch.empty(num_tokens, q_size, device=qkv.device, dtype=qkv.dtype)
    k_output = torch.empty(num_tokens, kv_size, device=qkv.device, dtype=qkv.dtype)
    v_output = torch.empty(num_tokens, kv_size, device=qkv.device, dtype=qkv.dtype)
    if gate_output is None:
        gate_output = torch.empty(num_tokens, gate_size, device=qkv.device, dtype=qkv.dtype)
    else:
        _validate_gate_output(gate_output, qkv, gate_size)
    if num_tokens == 0:
        return q_output, k_output, v_output, gate_output

    single_plane = bool(cos_sin.stride(0) == 0 and cos_sin.stride(2) == 1)
    stride_qkv_t = int(qkv.stride(0))
    stride_cs_p = int(cos_sin.stride(0))
    stride_cs_t = int(cos_sin.stride(1))
    has_q_bias = q_bias is not None
    has_k_bias = k_bias is not None
    q_bias_arg = q_bias if has_q_bias else q_weight
    k_bias_arg = k_bias if has_k_bias else k_weight
    core_num = get_vectorcore_num()

    if num_tokens < core_num and block_m is None and head_tile is None:
        max_ht = _select_mrope_v2_max_head_tile(head_size, has_gate)
        max_kt = _select_mrope_v2_max_head_tile(head_size, False)
        kt = min(8, max_kt, triton.next_power_of_2(max(1, num_kv_heads)))
        kv_blocks = triton.cdiv(num_kv_heads, kt)
        if small_head_tile is not None:
            ht = small_head_tile
        else:
            fine_ht = min(8, max_ht, triton.next_power_of_2(max(1, num_q_heads)))
            if num_tokens * (triton.cdiv(num_q_heads, fine_ht) + kv_blocks) <= core_num:
                ht = fine_ht
            elif num_q_heads <= max_ht:
                ht = num_q_heads
            else:
                q_groups_hint = triton.cdiv(num_q_heads, max_ht)
                ht = triton.cdiv(num_q_heads, q_groups_hint)
        q_groups = triton.cdiv(num_q_heads, ht)
        grid = (num_tokens, q_groups + kv_blocks)
        split_qkv_rmsnorm_mrope_v2_small_kernel[grid](
            qkv,
            q_weight,
            q_bias_arg,
            k_weight,
            k_bias_arg,
            cos_sin,
            q_output,
            k_output,
            v_output,
            gate_output,
            stride_qkv_t,
            stride_cs_p,
            stride_cs_t,
            mrope_section[0],
            mrope_section[1],
            mrope_section[2],
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            q_size=q_size,
            kv_size=kv_size,
            eps=eps,
            has_q_bias=has_q_bias,
            has_k_bias=has_k_bias,
            has_gate=has_gate,
            is_interleaved=is_interleaved,
            half_rope_dim=half_rope_dim,
            gate_size=gate_size,
            HEAD_TILE=ht,
            KV_TILE=kt,
            Q_GROUPS=q_groups,
            SINGLE_PLANE_ROPE=single_plane,
        )
    else:
        bm, ht = _select_mrope_v2_large_tiles(
            head_size,
            has_gate,
            block_m=block_m,
            head_tile=head_tile,
        )
        kt = min(ht, triton.next_power_of_2(max(1, num_kv_heads)))
        q_blocks = triton.cdiv(num_q_heads, ht)
        kv_blocks = triton.cdiv(num_kv_heads, kt)
        num_tiles = triton.cdiv(num_tokens, bm)
        max_programs = min(core_num * 2, num_tiles)
        tiles_per_prog = triton.cdiv(num_tiles, max_programs)
        num_programs = triton.cdiv(num_tiles, tiles_per_prog)
        split_qkv_rmsnorm_mrope_v2_large_kernel[(num_programs,)](
            qkv,
            q_weight,
            q_bias_arg,
            k_weight,
            k_bias_arg,
            cos_sin,
            q_output,
            k_output,
            v_output,
            gate_output,
            num_tokens,
            tiles_per_prog,
            num_tiles,
            stride_qkv_t,
            stride_cs_p,
            stride_cs_t,
            mrope_section[0],
            mrope_section[1],
            mrope_section[2],
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            q_size=q_size,
            kv_size=kv_size,
            eps=eps,
            has_q_bias=has_q_bias,
            has_k_bias=has_k_bias,
            has_gate=has_gate,
            is_interleaved=is_interleaved,
            half_rope_dim=half_rope_dim,
            BLOCK_M=bm,
            HEAD_TILE=ht,
            KV_TILE=kt,
            Q_BLOCKS=q_blocks,
            KV_BLOCKS=kv_blocks,
            SINGLE_PLANE_ROPE=single_plane,
        )
    return q_output, k_output, v_output, gate_output


def _triton_split_qkv_rmsnorm_mrope(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_size: int,
    eps: float,
    mrope_section: list[int],
    is_interleaved: bool,
    rope_dim: int | None = None,
    q_bias: torch.Tensor | None = None,
    k_bias: torch.Tensor | None = None,
    has_gate: bool = False,
    positions: torch.Tensor | None = None,
    weight_offset: float = 0.0,
    gate_output: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split, normalize and rotate QKV, optionally gathering positions inline.

    With ``positions=None``, preserve the original ABI: cos_sin contains
    gathered rows and Q/K weights already include the unit offset. With
    positions, cos_sin is the full rotary table and Q/K weights are the raw
    zero-centered parameters; unit offsets are added in their dtype in-kernel.
    """
    if envs.VLLM_ASCEND_MROPE_FUSED_V2 and positions is None and weight_offset == 0.0:
        v2_res = _run_split_qkv_rmsnorm_mrope_v2(
            qkv=qkv,
            q_weight=q_weight,
            k_weight=k_weight,
            cos_sin=cos_sin,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            eps=eps,
            mrope_section=mrope_section,
            is_interleaved=is_interleaved,
            rope_dim=rope_dim,
            q_bias=q_bias,
            k_bias=k_bias,
            has_gate=has_gate,
            gate_output=gate_output,
        )
        if v2_res is not None:
            return v2_res

    core_num = get_vectorcore_num()

    q_size = num_q_heads * head_size
    kv_size = num_kv_heads * head_size
    num_tokens = qkv.shape[0]

    gate_size = q_size if has_gate else 0

    if rope_dim is None:
        rope_dim = head_size
    if positions is not None:
        _validate_rope_positions(positions, cos_sin, qkv, rope_dim)
        if not qkv.is_contiguous() or qkv.shape[1] != q_size + gate_size + 2 * kv_size:
            raise ValueError("QSA QKV projection must be packed and contiguous")
        _validate_qk_weights(q_weight, k_weight, head_size, qkv)
    IS_PARTIAL_ROPE = rope_dim != head_size

    front_core_num = core_num
    if num_tokens % core_num != 0:
        front_core_num = num_tokens % core_num

    num_tokens_each_front_core = (num_tokens + core_num - 1) // core_num

    tail_core_num = 0
    if num_tokens > core_num:
        tail_core_num = core_num - front_core_num

    num_tokens_each_tail_core = num_tokens // core_num

    q_output = torch.empty(num_tokens, q_size, device=qkv.device, dtype=qkv.dtype)
    k_output = torch.empty(num_tokens, kv_size, device=qkv.device, dtype=qkv.dtype)
    v_output = torch.empty(num_tokens, kv_size, device=qkv.device, dtype=qkv.dtype)
    if gate_output is None:
        gate_output = torch.empty(num_tokens, gate_size, device=qkv.device, dtype=qkv.dtype)
    else:
        _validate_gate_output(gate_output, qkv, gate_size)

    if not num_tokens:
        return q_output, k_output, v_output, gate_output

    total_core = front_core_num + tail_core_num
    block_dim = core_num
    if total_core < core_num:
        block_dim = total_core

    has_bias = q_bias is not None

    gather_cache = positions is not None
    split_qkv_rmsnorm_mrope_kernel[(block_dim,)](
        qkv,
        q_weight,
        q_bias,
        k_weight,
        k_bias,
        cos_sin,
        q_output,
        k_output,
        v_output,
        gate_output,
        q_weight,
        q_output,
        k_output,
        q_output,
        num_tokens,
        front_core_num,
        num_tokens_each_front_core,
        num_tokens_each_tail_core,
        num_q_heads,
        num_kv_heads,
        head_size,
        q_size,
        kv_size,
        eps,
        mrope_section[0],
        mrope_section[1],
        mrope_section[2],
        has_bias,
        is_interleaved,
        rope_dim,
        rope_dim // 2,
        IS_PARTIAL_ROPE,
        gate_size,
        INPUT_ROW_SIZE=qkv.shape[1],
        OUT_K_STRIDE_TOKEN=k_output.stride(0),
        OUT_V_STRIDE_TOKEN=v_output.stride(0),
        NUM_INDEX_Q_HEADS=0,
        INDEX_HEAD_SIZE=0,
        INDEX_Q_SIZE=0,
        INDEX_K_SIZE=0,
        INDEX_PAYLOAD_WIDTH=0,
        INDEX_EPS=0.0,
        HAS_INDEXER=False,
        WEIGHT_OFFSET=weight_offset,
        positions_ptr=positions,
        position_stride_axis=(positions.stride(0) if positions.ndim == 2 else 0) if gather_cache else None,
        position_stride_token=positions.stride(-1) if gather_cache else None,
        cache_stride=cos_sin.stride(0) if gather_cache else None,
        cache_rows=cos_sin.shape[0] if gather_cache else None,
        GATHER_CACHE=gather_cache,
    )

    return q_output, k_output, v_output, gate_output


def triton_split_qkv_rmsnorm_mrope(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_size: int,
    eps: float,
    mrope_section: list[int],
    is_interleaved: bool,
    rope_dim: int | None = None,
    q_bias: torch.Tensor | None = None,
    k_bias: torch.Tensor | None = None,
    has_gate: bool = False,
    positions: torch.Tensor | None = None,
    weight_offset: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _triton_split_qkv_rmsnorm_mrope(
        qkv=qkv,
        q_weight=q_weight,
        k_weight=k_weight,
        cos_sin=cos_sin,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        eps=eps,
        mrope_section=mrope_section,
        is_interleaved=is_interleaved,
        rope_dim=rope_dim,
        q_bias=q_bias,
        k_bias=k_bias,
        has_gate=has_gate,
        positions=positions,
        weight_offset=weight_offset,
    )


def triton_split_qkv_rmsnorm_mrope_with_gate_out(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin: torch.Tensor,
    gate_output: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_size: int,
    eps: float,
    mrope_section: list[int],
    is_interleaved: bool,
    rope_dim: int | None = None,
    q_bias: torch.Tensor | None = None,
    k_bias: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
    weight_offset: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q_output, k_output, v_output, _ = _triton_split_qkv_rmsnorm_mrope(
        qkv=qkv,
        q_weight=q_weight,
        k_weight=k_weight,
        cos_sin=cos_sin,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        eps=eps,
        mrope_section=mrope_section,
        is_interleaved=is_interleaved,
        rope_dim=rope_dim,
        q_bias=q_bias,
        k_bias=k_bias,
        has_gate=True,
        positions=positions,
        weight_offset=weight_offset,
        gate_output=gate_output,
    )
    return q_output, k_output, v_output


def triton_split_qkv_indexer_qk_rmsnorm_mrope_with_gate_out(
    projection: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    index_q_weight: torch.Tensor,
    cos_sin: torch.Tensor,
    positions: torch.Tensor,
    gate_output: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_size: int,
    index_num_q_heads: int,
    index_head_size: int,
    eps: float,
    index_eps: float,
    mrope_section: list[int],
    rope_dim: int,
    index_projection: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prepare QKV, Indexer QK and PCP payloads from packed or separate projections.

    Separate BF16 projection outputs let MXFP callers retain their original
    weight/scaling ABI without concatenating activations before this launch.
    The caller-provided gate buffer is written in place.
    """
    q_size = num_q_heads * head_size
    kv_size = num_kv_heads * head_size
    index_q_size = index_num_q_heads * index_head_size
    index_k_size = index_head_size
    main_width = 2 * q_size + 2 * kv_size
    expected_width = main_width if index_projection is not None else main_width + index_q_size + index_k_size
    if projection.ndim != 2 or not projection.is_contiguous() or projection.shape[1] != expected_width:
        raise ValueError("Fused QSA projection has an invalid packed width")
    if index_projection is not None and (
        index_projection.shape != (projection.shape[0], index_q_size + index_k_size)
        or index_projection.dtype != projection.dtype
        or index_projection.device != projection.device
        or not index_projection.is_contiguous()
    ):
        raise ValueError("Separate QSA Indexer projection has an incompatible shape, dtype or layout")
    if index_head_size <= 0 or index_head_size % 2 or rope_dim > index_head_size:
        raise ValueError("Fused QSA Indexer head and rotary widths are incompatible")
    _validate_qk_weights(q_weight, k_weight, head_size, projection)
    if (
        index_q_weight.shape != (index_head_size,)
        or index_q_weight.dtype != projection.dtype
        or index_q_weight.device != projection.device
        or not index_q_weight.is_contiguous()
    ):
        raise ValueError("Fused QSA Indexer norm weight is incompatible")
    _validate_rope_positions(positions, cos_sin, projection, rope_dim)
    _validate_gate_output(gate_output, projection, q_size)

    num_tokens = projection.shape[0]
    q_output = torch.empty((num_tokens, q_size), dtype=projection.dtype, device=projection.device)
    kv_output = torch.empty((num_tokens, 2, kv_size), dtype=projection.dtype, device=projection.device)
    index_q_output = torch.empty(
        (num_tokens, index_num_q_heads, index_head_size),
        dtype=projection.dtype,
        device=projection.device,
    )
    index_k_output = torch.empty((num_tokens, 1, index_head_size), dtype=projection.dtype, device=projection.device)
    payload_width = _index_payload_width(index_head_size)
    index_payload = torch.empty((num_tokens, payload_width), dtype=torch.int32, device=projection.device)
    if not num_tokens:
        return q_output, kv_output, index_q_output, index_k_output, index_payload

    core_num = get_vectorcore_num()
    front_core_num = num_tokens % core_num or core_num
    num_tokens_each_front_core = (num_tokens + core_num - 1) // core_num
    tail_core_num = core_num - front_core_num if num_tokens > core_num else 0
    num_tokens_each_tail_core = num_tokens // core_num
    block_dim = min(core_num, front_core_num + tail_core_num)
    k_output = kv_output[:, 0]
    v_output = kv_output[:, 1]
    split_qkv_rmsnorm_mrope_kernel[(block_dim,)](
        projection,
        q_weight,
        q_weight,
        k_weight,
        k_weight,
        cos_sin,
        q_output,
        k_output,
        v_output,
        gate_output,
        index_q_weight,
        index_q_output,
        index_k_output,
        index_payload,
        num_tokens,
        front_core_num,
        num_tokens_each_front_core,
        num_tokens_each_tail_core,
        num_q_heads,
        num_kv_heads,
        head_size,
        q_size,
        kv_size,
        eps,
        mrope_section[0],
        mrope_section[1],
        mrope_section[2],
        False,
        True,
        rope_dim,
        rope_dim // 2,
        rope_dim != head_size,
        q_size,
        INPUT_ROW_SIZE=projection.shape[1],
        OUT_K_STRIDE_TOKEN=k_output.stride(0),
        OUT_V_STRIDE_TOKEN=v_output.stride(0),
        NUM_INDEX_Q_HEADS=index_num_q_heads,
        INDEX_HEAD_SIZE=index_head_size,
        INDEX_Q_SIZE=index_q_size,
        INDEX_K_SIZE=index_k_size,
        INDEX_PAYLOAD_WIDTH=payload_width,
        INDEX_EPS=index_eps,
        HAS_INDEXER=True,
        WEIGHT_OFFSET=1.0,
        positions_ptr=positions,
        position_stride_axis=positions.stride(0) if positions.ndim == 2 else 0,
        position_stride_token=positions.stride(-1),
        cache_stride=cos_sin.stride(0),
        cache_rows=cos_sin.shape[0],
        GATHER_CACHE=True,
        index_projection_ptr=index_projection if index_projection is not None else projection,
        INDEX_INPUT_ROW_SIZE=index_projection.shape[1] if index_projection is not None else 0,
        SEPARATE_INDEXER_INPUT=index_projection is not None,
    )
    return q_output, kv_output, index_q_output, index_k_output, index_payload


def triton_split_qkv_indexer_qk_rmsnorm_mrope_with_gate_out_fake(
    projection: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    index_q_weight: torch.Tensor,
    cos_sin: torch.Tensor,
    positions: torch.Tensor,
    gate_output: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_size: int,
    index_num_q_heads: int,
    index_head_size: int,
    eps: float,
    index_eps: float,
    mrope_section: list[int],
    rope_dim: int,
    index_projection: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del (
        q_weight,
        k_weight,
        index_q_weight,
        cos_sin,
        positions,
        eps,
        index_eps,
        mrope_section,
        rope_dim,
        index_projection,
    )
    rows = projection.shape[0]
    q = projection.new_empty((rows, num_q_heads * head_size))
    kv = projection.new_empty((rows, 2, num_kv_heads * head_size))
    index_q = projection.new_empty((rows, index_num_q_heads, index_head_size))
    index_k = projection.new_empty((rows, 1, index_head_size))
    payload = torch.empty((rows, _index_payload_width(index_head_size)), dtype=torch.int32, device=projection.device)
    if gate_output.shape != q.shape:
        raise ValueError("Fused QSA fake gate output has an invalid layout")
    return q, kv, index_q, index_k, payload


def triton_split_qkv_rmsnorm_mrope_fake(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_size: int,
    eps: float,
    mrope_section: list[int],
    is_interleaved: bool,
    rope_dim: int | None = None,
    q_bias: torch.Tensor | None = None,
    k_bias: torch.Tensor | None = None,
    has_gate: bool = False,
    positions: torch.Tensor | None = None,
    weight_offset: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    num_tokens = qkv.shape[0]
    q_size = num_q_heads * head_size
    kv_size = num_kv_heads * head_size
    gate_size = q_size if has_gate else 0

    q_output = torch.empty(
        num_tokens,
        q_size,
        device=qkv.device,
        dtype=qkv.dtype,
    )

    k_output = torch.empty(
        num_tokens,
        kv_size,
        device=qkv.device,
        dtype=qkv.dtype,
    )

    v_output = torch.empty(
        num_tokens,
        kv_size,
        device=qkv.device,
        dtype=qkv.dtype,
    )

    gate_output = torch.empty(
        num_tokens,
        gate_size,
        device=qkv.device,
        dtype=qkv.dtype,
    )

    return q_output, k_output, v_output, gate_output


def triton_split_qkv_rmsnorm_mrope_with_gate_out_fake(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin: torch.Tensor,
    gate_output: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_size: int,
    eps: float,
    mrope_section: list[int],
    is_interleaved: bool,
    rope_dim: int | None = None,
    q_bias: torch.Tensor | None = None,
    k_bias: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
    weight_offset: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    num_tokens = qkv.shape[0]
    q_output = torch.empty(num_tokens, num_q_heads * head_size, device=qkv.device, dtype=qkv.dtype)
    k_output = torch.empty(num_tokens, num_kv_heads * head_size, device=qkv.device, dtype=qkv.dtype)
    v_output = torch.empty_like(k_output)
    return q_output, k_output, v_output


direct_register_custom_op(
    op_name="triton_split_qkv_rmsnorm_mrope",
    op_func=triton_split_qkv_rmsnorm_mrope,
    fake_impl=triton_split_qkv_rmsnorm_mrope_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)


direct_register_custom_op(
    op_name="triton_split_qkv_indexer_qk_rmsnorm_mrope_with_gate_out",
    op_func=triton_split_qkv_indexer_qk_rmsnorm_mrope_with_gate_out,
    fake_impl=triton_split_qkv_indexer_qk_rmsnorm_mrope_with_gate_out_fake,
    mutates_args=["gate_output"],
    dispatch_key="PrivateUse1",
)


direct_register_custom_op(
    op_name="triton_split_qkv_rmsnorm_mrope_with_gate_out",
    op_func=triton_split_qkv_rmsnorm_mrope_with_gate_out,
    fake_impl=triton_split_qkv_rmsnorm_mrope_with_gate_out_fake,
    mutates_args=["gate_output"],
    dispatch_key="PrivateUse1",
)
