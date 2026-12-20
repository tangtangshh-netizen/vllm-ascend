"""Worker-side operator fusion patches gated by environment switches."""

from vllm_ascend.ops.swiglu_mx_quant import patch_qwen2_moe_mlp

patch_qwen2_moe_mlp()
