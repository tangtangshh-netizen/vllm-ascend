"""Fused SwiGLU + MXFP8 dynamic activation quantization helpers."""

from __future__ import annotations

import os

import torch
import torch_npu
from torch.nn import functional as F
from vllm.model_executor.layers.activation import SiluAndMul, SiluAndMulWithClamp
from vllm.model_executor.layers.linear import RowParallelLinear


def swiglu_mx_quant_fusion_enabled() -> bool:
    return os.environ.get("VLLM_ASCEND_FUSE_SWIGLU_MX_QUANT", "0") == "1"


def _down_proj_supports_fused_swiglu(mlp: torch.nn.Module) -> bool:
    if not swiglu_mx_quant_fusion_enabled():
        return False
    act_fn = getattr(mlp, "act_fn", None)
    if act_fn is None or not isinstance(act_fn, SiluAndMul) or isinstance(act_fn, SiluAndMulWithClamp):
        return False
    if type(act_fn).__name__ not in ("SiluAndMul", "AscendSiluAndMul"):
        return False
    down_proj = getattr(mlp, "down_proj", None)
    if down_proj is None or not isinstance(down_proj, RowParallelLinear):
        return False
    if getattr(down_proj, "custom_op", None) is not None:
        return False
    if getattr(down_proj, "input_is_parallel", True) is not True:
        return False
    try:
        from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicLinearMethod
    except Exception:
        return False
    quant_method = getattr(down_proj, "quant_method", None)
    scheme = getattr(quant_method, "quant_method", quant_method)
    if type(scheme) is not AscendW8A8MXFP8DynamicLinearMethod:
        return False
    if getattr(scheme, "group_size", 32) != 32:
        return False
    if getattr(scheme, "dynamic_mx_quant_scale_alg", 0) != 0:
        return False
    prefix_padding, suffix_padding = vars(down_proj).get("mxfp8_tp_padding", (0, 0))
    if prefix_padding or suffix_padding:
        return False
    # process_weights_after_loading assigns mxfp8_tp_padding later for RowParallel
    # layers; precompute the same padding condition now so the fused tuple path
    # never bypasses an activation pad.
    group_size = getattr(scheme, "group_size", 32)
    input_size_per_partition = getattr(down_proj, "input_size_per_partition", None)
    if input_size_per_partition is not None:
        tp_rank = getattr(down_proj, "tp_rank", 0) or 0
        prefix = (tp_rank * input_size_per_partition) % group_size
        suffix = -(prefix + input_size_per_partition) % group_size
        if prefix or suffix:
            return False
    return True


def act_and_down_proj(mlp: torch.nn.Module, gate_up: torch.Tensor):
    """Apply act_fn+down_proj, fusing SwiGLU and MXFP8 activation quant.

    The fused vendor kernel is bit-exact with npu_swiglu followed by
    npu_dynamic_mx_quant(dst_type=float8_e4m3fn, scale_alg=0), and feeds the
    pre-quantized (data, scale) pair directly into the downstream RowParallel
    linear method. Falls back to the original activation path whenever the
    layer/input does not satisfy the MXFP8 contract.
    """
    fused = getattr(mlp, "_swiglu_mx_quant_fused", False)
    if fused and gate_up.dim() == 2 and gate_up.dtype == torch.bfloat16:
        quantized, scale = torch_npu.npu_swiglu_mx_quant(
            gate_up,
            activate_left=True,
            dst_type=torch.float8_e4m3fn,
            scale_alg=0,
        )
        return mlp.down_proj((quantized, scale))
    return mlp.down_proj(mlp.act_fn(gate_up))


def qwen2_moe_mlp_forward(self: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    gate_up, _ = self.gate_up_proj(x)
    out, _ = act_and_down_proj(self, gate_up)
    if self.expert_gate is not None:
        out = F.sigmoid(self.expert_gate(x)[0]) * out
    return out


def patch_qwen2_moe_mlp() -> None:
    if not swiglu_mx_quant_fusion_enabled():
        return
    try:
        from vllm.model_executor.models.qwen2_moe import Qwen2MoeMLP
    except Exception:
        return
    if getattr(Qwen2MoeMLP, "_ascend_swiglu_mx_quant_patched", False):
        return
    original_init = Qwen2MoeMLP.__init__

    def _patched_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self._swiglu_mx_quant_fused = _down_proj_supports_fused_swiglu(self)
        if not getattr(Qwen2MoeMLP, "_ascend_swiglu_mx_quant_compat_logged", False):
            act_type = type(getattr(self, "act_fn", None)).__name__
            down = getattr(self, "down_proj", None)
            qm = getattr(down, "quant_method", None)
            scheme = getattr(qm, "quant_method", qm)
            print(
                "[SWIGLU-MX-QUANT] first MLP init "
                f"fused={self._swiglu_mx_quant_fused} act={act_type} "
                f"down={type(down).__name__} custom_op={getattr(down, 'custom_op', None) is not None} "
                f"scheme={type(scheme).__name__}",
                flush=True,
            )
            Qwen2MoeMLP._ascend_swiglu_mx_quant_compat_logged = True

    Qwen2MoeMLP.__init__ = _patched_init
    print("[SWIGLU-MX-QUANT] patched Qwen2MoeMLP forward/init", flush=True)
    Qwen2MoeMLP.forward = qwen2_moe_mlp_forward
    Qwen2MoeMLP._ascend_swiglu_mx_quant_patched = True
