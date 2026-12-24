#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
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
#
"""Unit tests for PR-1 optimizations:
- Opt-A: AscendGemmaRMSNorm (1.0 + weight) caching & in-place reload stability
- Opt-B: SwiGLU + MXFP8 fusion via vLLM maybe_fused_act_quant registry
- Opt-6: Non-tied ParallelLMHead FRACTAL_NZ conversion & RL reload safety
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.config import VllmConfig, set_current_vllm_config


@pytest.fixture(autouse=True)
def _vllm_config_ctx():
    with set_current_vllm_config(VllmConfig()):
        yield
import torch.nn.functional as F
from vllm.model_executor.layers.activation import SiluAndMul, SiluAndMulWithClamp
from vllm.model_executor.layers.fusion.fused_act_quant import maybe_fused_act_quant
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation, expose_input_quant_key
from vllm.model_executor.layers.linear import RowParallelLinear
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding

from vllm_ascend import envs
from vllm_ascend.ops.activation import AscendSiluAndMul
from vllm_ascend.ops.layernorm import AscendGemmaRMSNorm, gemma_weight_plus_one
from vllm_ascend.ops.swiglu_mx_quant import (
    _silu_and_mul_mxfp8_supported,
    register_swiglu_mx_quant_fusion,
    unregister_swiglu_mx_quant_fusion,
)
from vllm_ascend.ops.vocab_parallel_embedding import (
    AscendUnquantizedEmbeddingMethod,
    _should_trans_lm_head_nz,
)
from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicLinearMethod

HAS_NPU = hasattr(torch, "npu") and torch.npu.is_available()


# ---------------------------------------------------------------------------
# Env var registration tests
# ---------------------------------------------------------------------------
def test_pr1_envs_defaults_and_strict_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "VLLM_ASCEND_GEMMA_NORM_WEIGHT_CACHE",
        "VLLM_ASCEND_FUSE_SWIGLU_MX_QUANT",
        "VLLM_ASCEND_LM_HEAD_NZ",
    ):
        monkeypatch.delenv(var, raising=False)
        assert getattr(envs, var) is False
        monkeypatch.setenv(var, "1")
        assert getattr(envs, var) is True
        monkeypatch.setenv(var, "0")
        assert getattr(envs, var) is False
        monkeypatch.setenv(var, "invalid")
        with pytest.raises(ValueError, match=var):
            _ = getattr(envs, var)


# ---------------------------------------------------------------------------
# Opt-A: AscendGemmaRMSNorm weight cache tests
# ---------------------------------------------------------------------------
def test_gemma_norm_cache_disabled_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VLLM_ASCEND_GEMMA_NORM_WEIGHT_CACHE", raising=False)
    norm = AscendGemmaRMSNorm(16)
    assert norm._use_gemma_weight_cache is False
    w_plus_1 = gemma_weight_plus_one(norm)
    assert torch.equal(w_plus_1, 1.0 + norm.weight)
    assert norm._gemma_weight_plus_one_cache is None


def test_gemma_norm_cache_loader_wrap_and_inplace_reload(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_ASCEND_GEMMA_NORM_WEIGHT_CACHE", "1")
    norm = AscendGemmaRMSNorm(16)
    assert norm._use_gemma_weight_cache is True

    # Load initial weight via weight_loader
    w1 = torch.full((16,), 0.5, dtype=torch.bfloat16)
    norm.to(dtype=torch.bfloat16)
    norm.weight.weight_loader(norm.weight, w1)
    cached1 = gemma_weight_plus_one(norm)
    ptr1 = cached1.data_ptr()
    assert torch.equal(cached1, 1.0 + w1)

    # Reload via weight_loader -> must update IN PLACE preserving data_ptr
    w2 = torch.full((16,), -0.25, dtype=torch.bfloat16)
    norm.weight.weight_loader(norm.weight, w2)
    cached2 = gemma_weight_plus_one(norm)
    assert cached2.data_ptr() == ptr1
    assert torch.equal(cached2, 1.0 + w2)

    # Direct in-place mutation on weight -> version bump triggers in-place refresh
    with torch.no_grad():
        norm.weight.add_(1.0)
    cached3 = gemma_weight_plus_one(norm)
    assert cached3.data_ptr() == ptr1
    assert torch.equal(cached3, 1.0 + norm.weight)

    # Dtype move via .to() -> invalidates and re-materializes with new dtype
    norm.to(dtype=torch.float32)
    assert norm._gemma_weight_plus_one_cache is None
    cached4 = gemma_weight_plus_one(norm)
    assert cached4.dtype == torch.float32
    assert torch.allclose(cached4, 1.0 + norm.weight)


def test_gemma_norm_forward_oot_uses_device_operator_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_ASCEND_GEMMA_NORM_WEIGHT_CACHE", "1")
    norm = AscendGemmaRMSNorm(8)
    x = torch.randn(2, 8)
    expected_w = gemma_weight_plus_one(norm)

    fake_rms = MagicMock(return_value=(x * 2, None))
    fake_device_op = MagicMock()
    fake_device_op.gemma_rms_norm_uses_weight_plus_one = True
    fake_device_op.npu_gemma_rms_norm = MagicMock(return_value=x * 3)

    with (
        patch("vllm_ascend.ops.layernorm.DeviceOperator", fake_device_op),
        patch("torch_npu.npu_rms_norm", fake_rms, create=True),
    ):
        out = norm.forward_oot(x)
    assert torch.equal(out, x * 2)
    fake_rms.assert_called_once()
    assert fake_rms.call_args[0][1].data_ptr() == expected_w.data_ptr()
    fake_device_op.npu_gemma_rms_norm.assert_not_called()

    # When device adaptor uses dedicated custom kernel (A2/A3), keep DeviceOperator path
    fake_rms.reset_mock()
    fake_device_op.gemma_rms_norm_uses_weight_plus_one = False
    with (
        patch("vllm_ascend.ops.layernorm.DeviceOperator", fake_device_op),
        patch("torch_npu.npu_rms_norm", fake_rms, create=True),
    ):
        out2 = norm.forward_oot(x)
    assert torch.equal(out2, x * 3)
    fake_rms.assert_not_called()
    fake_device_op.npu_gemma_rms_norm.assert_called_once()


@pytest.mark.skipif(not HAS_NPU, reason="Requires NPU")
def test_gemma_norm_cache_npu_bitwise_equivalence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_ASCEND_GEMMA_NORM_WEIGHT_CACHE", "0")
    ref = AscendGemmaRMSNorm(5120).to(device="npu", dtype=torch.bfloat16)
    monkeypatch.setenv("VLLM_ASCEND_GEMMA_NORM_WEIGHT_CACHE", "1")
    opt = AscendGemmaRMSNorm(5120).to(device="npu", dtype=torch.bfloat16)

    torch.manual_seed(0)
    w = torch.randn(5120, device="npu", dtype=torch.bfloat16) * 0.1
    with torch.no_grad():
        ref.weight.copy_(w)
        opt.weight.weight_loader(opt.weight, w)

    x = torch.randn(16, 5120, device="npu", dtype=torch.bfloat16)
    res = torch.randn(16, 5120, device="npu", dtype=torch.bfloat16)

    y_ref, r_ref = ref.forward_oot(x.clone(), res.clone())
    y_opt, r_opt = opt.forward_oot(x.clone(), res.clone())
    assert torch.equal(y_ref, y_opt)
    assert torch.equal(r_ref, r_opt)

    y_ref2 = ref.forward_oot(x.clone())
    y_opt2 = opt.forward_oot(x.clone())
    assert torch.equal(y_ref2, y_opt2)


# ---------------------------------------------------------------------------
# Opt-B: SwiGLU + MXFP8 maybe_fused_act_quant registry tests
# ---------------------------------------------------------------------------
def _make_fake_mxfp8_row_linear(
    *,
    group_size: int = 32,
    scale_alg: int = 0,
    tp_padding: tuple[int, int] = (0, 0),
    input_size_per_partition: int = 128,
    input_is_parallel: bool = True,
    custom_op=None,
) -> RowParallelLinear:
    linear = object.__new__(RowParallelLinear)
    torch.nn.Module.__init__(linear)
    scheme = object.__new__(AscendW8A8MXFP8DynamicLinearMethod)
    scheme.group_size = group_size
    scheme.dynamic_mx_quant_scale_alg = scale_alg
    scheme.quant_type = MagicMock()
    linear.quant_method = SimpleNamespace(quant_method=scheme)
    linear.mxfp8_tp_padding = tp_padding
    linear.input_size_per_partition = input_size_per_partition
    linear.input_is_parallel = input_is_parallel
    linear.custom_op = custom_op
    return linear


def test_swiglu_mx_quant_predicate_guards() -> None:
    act_fn = SiluAndMul()
    linear = _make_fake_mxfp8_row_linear()
    x_cpu = torch.randn(4, 128, dtype=torch.bfloat16)
    # CPU tensor rejected
    assert _silu_and_mul_mxfp8_supported(act_fn, x_cpu, linear) is False
    # Clamped activation rejected
    assert _silu_and_mul_mxfp8_supported(SiluAndMulWithClamp(swiglu_limit=7.0), x_cpu, linear) is False
    # Missing npu_swiglu_mx_quant rejected safely
    import torch_npu as _tnpu

    with patch.object(_tnpu, "npu_swiglu_mx_quant", None):
        # delattr simulation
        pass
    with patch("vllm_ascend.ops.swiglu_mx_quant.hasattr", return_value=False):
        assert _silu_and_mul_mxfp8_supported(act_fn, x_cpu, linear) is False


@pytest.mark.skipif(not HAS_NPU, reason="Requires NPU")
def test_swiglu_mx_quant_npu_predicate_and_bitwise_match(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch_npu

    if not hasattr(torch_npu, "npu_swiglu_mx_quant"):
        pytest.skip("npu_swiglu_mx_quant not available on this CANN build")

    act_fn = AscendSiluAndMul()
    linear = _make_fake_mxfp8_row_linear(input_size_per_partition=128)
    expose_input_quant_key(linear, SimpleNamespace(input_quant_key=lambda: kMxfp8Dynamic))

    x_ok = torch.randn(16, 256, device="npu", dtype=torch.bfloat16)
    assert _silu_and_mul_mxfp8_supported(act_fn, x_ok, linear) is True

    # Negative guards on NPU
    assert _silu_and_mul_mxfp8_supported(act_fn, x_ok.to(torch.float16), linear) is False
    assert _silu_and_mul_mxfp8_supported(act_fn, x_ok.unsqueeze(0), linear) is False
    assert _silu_and_mul_mxfp8_supported(act_fn, torch.randn(4, 96, device="npu", dtype=torch.bfloat16), linear) is False
    assert _silu_and_mul_mxfp8_supported(
        act_fn, x_ok, _make_fake_mxfp8_row_linear(tp_padding=(16, 0))
    ) is False
    assert _silu_and_mul_mxfp8_supported(
        act_fn, x_ok, _make_fake_mxfp8_row_linear(scale_alg=1)
    ) is False
    assert _silu_and_mul_mxfp8_supported(
        act_fn, x_ok, _make_fake_mxfp8_row_linear(input_is_parallel=False)
    ) is False

    try:
        # Disabled -> returns plain Tensor
        unregister_swiglu_mx_quant_fusion()
        monkeypatch.setenv("VLLM_ASCEND_FUSE_SWIGLU_MX_QUANT", "0")
        assert register_swiglu_mx_quant_fusion() is False
        plain = maybe_fused_act_quant(act_fn, x_ok, linear)
        assert isinstance(plain, torch.Tensor)

        # Enabled -> returns QuantizedActivation bit-exact with unfused SwiGLU + dynamic_mx_quant
        monkeypatch.setenv("VLLM_ASCEND_FUSE_SWIGLU_MX_QUANT", "1")
        assert register_swiglu_mx_quant_fusion() is True
        qa = maybe_fused_act_quant(act_fn, x_ok, linear)
        assert isinstance(qa, QuantizedActivation)
        assert qa.quant_key == kMxfp8Dynamic
        assert qa.orig_shape == torch.Size((16, 128))
        assert qa.orig_dtype == torch.bfloat16

        ref_act = act_fn(x_ok)
        ref_q, ref_s = torch_npu.npu_dynamic_mx_quant(ref_act, dst_type=torch.float8_e4m3fn, scale_alg=0)
        assert torch.equal(qa.data.view(torch.uint8), ref_q.view(torch.uint8))
        assert torch.equal(qa.scale, ref_s)
    finally:
        unregister_swiglu_mx_quant_fusion()


# ---------------------------------------------------------------------------
# Opt-6: Non-tied ParallelLMHead FRACTAL_NZ tests
# ---------------------------------------------------------------------------
def _make_fake_lm_head(
    shape: tuple[int, int] = (64, 64),
    dtype: torch.dtype = torch.bfloat16,
    device: str = "cpu",
    *,
    is_tied: bool = False,
    skip_nz: bool = False,
) -> ParallelLMHead:
    layer = object.__new__(ParallelLMHead)
    torch.nn.Module.__init__(layer)
    layer.weight = torch.nn.Parameter(torch.randn(*shape, dtype=dtype, device=device))
    layer._is_tied_weight = is_tied
    layer.skip_weight_nz_conversion = skip_nz
    return layer


def test_should_trans_lm_head_nz_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_ASCEND_LM_HEAD_NZ", "0")
    layer = _make_fake_lm_head((64, 64))
    with patch("vllm_ascend.ops.vocab_parallel_embedding._config_has_tied_word_embeddings", return_value=False):
        assert _should_trans_lm_head_nz(layer) is False

        monkeypatch.setenv("VLLM_ASCEND_LM_HEAD_NZ", "1")
        assert _should_trans_lm_head_nz(layer) is True
        # Non-16 aligned dims rejected
        assert _should_trans_lm_head_nz(_make_fake_lm_head((20, 64))) is False
        assert _should_trans_lm_head_nz(_make_fake_lm_head((64, 20))) is False
        # Too small rejected
        assert _should_trans_lm_head_nz(_make_fake_lm_head((8, 64))) is False
        # FP32 rejected
        assert _should_trans_lm_head_nz(_make_fake_lm_head((64, 64), dtype=torch.float32)) is False
        # Tied rejected
        assert _should_trans_lm_head_nz(_make_fake_lm_head((64, 64), is_tied=True)) is False
        # Skip flag rejected
        assert _should_trans_lm_head_nz(_make_fake_lm_head((64, 64), skip_nz=True)) is False
        # Plain VocabParallelEmbedding rejected
        emb = object.__new__(VocabParallelEmbedding)
        torch.nn.Module.__init__(emb)
        emb.weight = torch.nn.Parameter(torch.randn(64, 64, dtype=torch.bfloat16))
        assert _should_trans_lm_head_nz(emb) is False

    # Config tied embeddings rejected
    with patch("vllm_ascend.ops.vocab_parallel_embedding._config_has_tied_word_embeddings", return_value=True):
        assert _should_trans_lm_head_nz(layer) is False


@pytest.mark.skipif(not HAS_NPU, reason="Requires NPU")
def test_lm_head_nz_conversion_idempotency_and_rl_reload(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch_npu
    from vllm_ascend.utils import ACL_FORMAT_FRACTAL_ND, ACL_FORMAT_FRACTAL_NZ

    monkeypatch.setenv("VLLM_ASCEND_LM_HEAD_NZ", "1")
    torch.manual_seed(0)
    layer = _make_fake_lm_head((256, 128), dtype=torch.bfloat16, device="npu")
    x = torch.randn(8, 128, dtype=torch.bfloat16, device="npu")
    expected_logits = F.linear(x, layer.weight)

    method = AscendUnquantizedEmbeddingMethod()
    fake_cfg = SimpleNamespace(weight_nz_mode=2)
    with (
        patch("vllm_ascend.ops.vocab_parallel_embedding._config_has_tied_word_embeddings", return_value=False),
        patch("vllm_ascend.utils.get_ascend_config", return_value=fake_cfg),
    ):
        method.process_weights_after_loading(layer)
        assert int(torch_npu.get_npu_format(layer.weight.data)) == ACL_FORMAT_FRACTAL_NZ
        nz_ptr = layer.weight.data.data_ptr()
        nz_logits = F.linear(x, layer.weight)
        assert (nz_logits.float() - expected_logits.float()).abs().max().item() == 0.0

        # Idempotent second call
        method.process_weights_after_loading(layer)
        assert layer.weight.data.data_ptr() == nz_ptr

        # RL reload cycle: restore ND -> update weights -> re-process preserves NZ buffer data_ptr
        method.restore_weights_for_rl_loading(layer)
        assert int(torch_npu.get_npu_format(layer.weight.data)) == ACL_FORMAT_FRACTAL_ND
        new_w = torch.randn(256, 128, dtype=torch.bfloat16, device="npu")
        with torch.no_grad():
            layer.weight.data.copy_(new_w)
        expected_logits2 = F.linear(x, new_w)
        method.process_weights_after_loading(layer)
        assert int(torch_npu.get_npu_format(layer.weight.data)) == ACL_FORMAT_FRACTAL_NZ
        assert layer.weight.data.data_ptr() == nz_ptr
        nz_logits2 = F.linear(x, layer.weight)
        assert (nz_logits2.float() - expected_logits2.float()).abs().max().item() == 0.0
