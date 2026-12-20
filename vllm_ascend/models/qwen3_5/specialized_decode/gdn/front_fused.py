# SPDX-License-Identifier: Apache-2.0
"""P1-PR-4 fused split+l2norm decode kernel.

Replaces the decode-path sequence
    mixed_qkv.split -> q/k/v.contiguous() -> l2norm_fwd(q) -> l2norm_fwd(k)
with one Triton kernel for q/k (strided read, L2 norm in FP32, contiguous
write) and one narrow copy kernel for v.
"""

from __future__ import annotations

import torch
import torch_npu  # noqa: F401
from vllm.triton_utils import tl, triton

from vllm_ascend.models.qwen3_5.specialized_decode.switches import (
    GDN_FUSED_SPLIT_L2,
    switch_enabled,
)


@triton.jit(do_not_specialize=["M", "stride_m", "eps"])
def _split_l2norm_qk_kernel(
    mixed_ptr,
    q_ptr,
    k_ptr,
    M,
    stride_m,
    eps,
    NK: tl.constexpr,
    D: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    tok = tl.program_id(0)
    sec = tl.program_id(1)  # 0 = q, 1 = k
    h = tl.arange(0, BLOCK_H)
    cols = tl.arange(0, D)
    hm = h < NK
    in_off = (
        tok * stride_m
        + (sec * NK + h[:, None]) * D
        + cols[None, :]
    )
    x = tl.load(mixed_ptr + in_off, mask=hm[:, None], other=0.0).to(tl.float32)
    sq = tl.sum(x * x, axis=1)
    inv = tl.rsqrt(sq + eps)
    y = (x * inv[:, None]).to(tl.bfloat16)
    out_off = tok * NK * D + h[:, None] * D + cols[None, :]
    if sec == 0:
        tl.store(q_ptr + out_off, y, mask=hm[:, None])
    else:
        tl.store(k_ptr + out_off, y, mask=hm[:, None])


@triton.jit(do_not_specialize=["M", "stride_m"])
def _split_copy_v_kernel(
    mixed_ptr,
    v_ptr,
    M,
    stride_m,
    NK: tl.constexpr,
    NV: tl.constexpr,
    D: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    tok = tl.program_id(0)
    h = tl.arange(0, BLOCK_H)
    cols = tl.arange(0, D)
    hm = h < NV
    in_off = (
        tok * stride_m
        + (2 * NK + h[:, None]) * D
        + cols[None, :]
    )
    v = tl.load(mixed_ptr + in_off, mask=hm[:, None])
    out_off = tok * NV * D + h[:, None] * D + cols[None, :]
    tl.store(v_ptr + out_off, v, mask=hm[:, None])


def split_l2norm_decode_qkv(
    mixed_qkv: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_dim: int,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split ``[M, (2*NK+NV)*D]`` mixed_qkv into normalized q, k and copied v.

    Returns ``q, k`` shaped ``[1, M, NK, D]`` and ``v`` shaped
    ``[1, M, NV, D]``, all contiguous and ready for
    ``recurrent_gated_delta_rule``.
    """
    assert mixed_qkv.dim() == 2
    assert mixed_qkv.stride(-1) == 1
    assert head_dim & (head_dim - 1) == 0, "head_dim must be power of two"
    m = mixed_qkv.shape[0]
    nk, nv, d = int(num_k_heads), int(num_v_heads), int(head_dim)
    q = torch.empty((m, nk, d), dtype=mixed_qkv.dtype, device=mixed_qkv.device)
    k = torch.empty((m, nk, d), dtype=mixed_qkv.dtype, device=mixed_qkv.device)
    v = torch.empty((m, nv, d), dtype=mixed_qkv.dtype, device=mixed_qkv.device)
    if m == 0:
        return q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0)
    stride_m = int(mixed_qkv.stride(0))
    _split_l2norm_qk_kernel[(m, 2)](
        mixed_qkv,
        q,
        k,
        m,
        stride_m,
        float(eps),
        NK=nk,
        D=d,
        BLOCK_H=triton.next_power_of_2(nk),
    )
    _split_copy_v_kernel[(m,)](
        mixed_qkv,
        v,
        m,
        stride_m,
        NK=nk,
        NV=nv,
        D=d,
        BLOCK_H=triton.next_power_of_2(nv),
    )
    return q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0)


def gdn_fused_split_l2_enabled() -> bool:
    return switch_enabled(GDN_FUSED_SPLIT_L2)
