# Adapt from https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen3_next.py
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num

UNIFIED_BUFFER_SIZE = 1572864


@triton.jit(do_not_specialize=["NUM_HEADS", "NUM_BATCHES", "stride_a_m", "stride_b_m", "beta", "threshold"])
def fused_gdn_gating_fast_kernel(
    g,
    beta_output,
    A_log,
    a,
    b,
    dt_bias,
    stride_a_m,
    stride_b_m,
    NUM_HEADS,
    NUM_BATCHES,
    beta,
    threshold,
    BLK_HEADS: tl.constexpr,
    BLK_BATCHES: tl.constexpr,
):
    """PR-3B fast gating kernel.

    Supports strided ``a``/``b`` views (avoiding ``b/a.contiguous()`` copies),
    loads A_log/dt_bias/-exp(A_log) once per program (outside any row loop),
    and covers all heads in one BLK_HEADS block (Qwen3.8: 48 heads -> 64).
    """
    i_b = tl.program_id(0)
    head_off = tl.arange(0, BLK_HEADS)
    head_mask = head_off < NUM_HEADS
    blk_A_log = tl.load(A_log + head_off, mask=head_mask, other=0.0).to(tl.float32)
    neg_exp_A = -tl.exp(blk_A_log)
    blk_bias = tl.load(dt_bias + head_off, mask=head_mask, other=0.0).to(tl.float32)

    batch_off = i_b * BLK_BATCHES + tl.arange(0, BLK_BATCHES)
    row_mask = batch_off < NUM_BATCHES
    mask = row_mask[:, None] & head_mask[None, :]

    a_off = batch_off[:, None] * stride_a_m + head_off[None, :]
    b_off = batch_off[:, None] * stride_b_m + head_off[None, :]
    out_off = batch_off[:, None] * NUM_HEADS + head_off[None, :]

    blk_a = tl.load(a + a_off, mask=mask, other=0.0).to(tl.float32)
    blk_b = tl.load(b + b_off, mask=mask, other=0.0).to(tl.float32)
    x = blk_a + blk_bias[None, :]
    softplus_x = tl.where(beta * x <= threshold, (1.0 / beta) * tl.log(1.0 + tl.exp(beta * x)), x)
    tl.store(g + out_off, (neg_exp_A[None, :] * softplus_x).to(g.dtype.element_ty), mask=mask)
    tl.store(
        beta_output + out_off,
        tl.sigmoid(blk_b).to(beta_output.dtype.element_ty),
        mask=mask,
    )


@triton.jit(do_not_specialize=["seq_len", "NUM_HEADS", "NUM_BATCHES", "beta", "threshold", "ROW_ITER"])
def fused_gdn_gating_kernel(
    g,
    beta_output,
    A_log,
    a,
    b,
    dt_bias,
    seq_len,
    NUM_HEADS,
    NUM_BATCHES,
    beta,
    threshold,
    BLK_HEADS: tl.constexpr,
    BLK_BATCHES: tl.constexpr,
    ROW_ITER,
):
    i_b, i_s = tl.program_id(0), tl.program_id(1)
    COL_ITER = tl.cdiv(NUM_HEADS, BLK_HEADS)

    for row_idx in range(0, ROW_ITER):
        batch_off = i_b * ROW_ITER * BLK_BATCHES + row_idx * BLK_BATCHES + tl.arange(0, BLK_BATCHES)

        for col_idx in range(0, COL_ITER):
            head_off = col_idx * BLK_HEADS + tl.arange(0, BLK_HEADS)

            off = batch_off[:, None] * seq_len * NUM_HEADS + i_s * NUM_HEADS + head_off[None, :]
            head_mask = head_off < NUM_HEADS
            mask = head_mask[None, :] & (batch_off[:, None] < NUM_BATCHES)

            blk_A_log = tl.load(A_log + head_off, mask=head_mask)
            blk_a = tl.load(a + off, mask=mask)
            blk_b = tl.load(b + off, mask=mask)
            blk_bias = tl.load(dt_bias + head_off, mask=head_mask)

            x = blk_a.to(tl.float32) + blk_bias.to(tl.float32)[None, :]
            softplus_x = tl.where(beta * x <= threshold, (1 / beta) * tl.log(1 + tl.exp(beta * x)), x)

            blk_g = -tl.exp(blk_A_log.to(tl.float32)) * softplus_x
            tl.store(g + off, blk_g.to(g.dtype.element_ty), mask=mask)

            # compute beta_output = sigmoid(b)
            blk_beta_output = tl.sigmoid(blk_b.to(tl.float32))
            tl.store(beta_output + off, blk_beta_output.to(beta_output.dtype.element_ty), mask=mask)


def _gdn_fast_front_enabled() -> bool:
    return os.environ.get("VLLM_ASCEND_GDN_FAST_FRONT", "0") == "1"


def fused_gdn_gating_patch(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    beta: float = 1.0,
    threshold: float = 20.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, num_heads = a.shape

    g = torch.empty(1, batch, num_heads, dtype=torch.float32, device=a.device)
    beta_output = torch.empty(1, batch, num_heads, dtype=b.dtype, device=b.device)

    if (
        _gdn_fast_front_enabled()
        and a.dim() == 2
        and b.shape == a.shape
        and num_heads <= 64
        and a.stride(-1) == 1
        and b.stride(-1) == 1
    ):
        BLK_HEADS = max(1, triton.next_power_of_2(num_heads))
        if batch <= 64:
            BLK_BATCHES = max(1, triton.next_power_of_2(batch))
            grid = (1, 1)
        else:
            BLK_BATCHES = 64
            grid = (triton.cdiv(batch, BLK_BATCHES), 1)
        fused_gdn_gating_fast_kernel[grid](
            g,
            beta_output,
            A_log,
            a,
            b,
            dt_bias,
            a.stride(0),
            b.stride(0),
            num_heads,
            batch,
            beta,
            threshold,
            BLK_HEADS=BLK_HEADS,
            BLK_BATCHES=BLK_BATCHES,
        )
        return g, beta_output

    seq_len = 1

    num_cores = get_vectorcore_num()

    BLK_HEADS = 8

    progs = num_cores
    row_per_core = triton.cdiv(batch, progs)
    BLK_BATCHES = 64
    ROW_ITER = triton.cdiv(row_per_core, BLK_BATCHES)

    grid = (progs, seq_len)
    fused_gdn_gating_kernel[grid](
        g,
        beta_output,
        A_log,
        a,
        b,
        dt_bias,
        seq_len,
        num_heads,
        batch,
        beta,
        threshold,
        BLK_HEADS=BLK_HEADS,
        BLK_BATCHES=BLK_BATCHES,
        ROW_ITER=ROW_ITER,
    )
    return g, beta_output
