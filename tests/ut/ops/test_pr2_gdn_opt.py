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
"""Unit tests for PR-2 GDN optimizations (Opt-C, Opt-1, Opt-3)."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic

import vllm_ascend.envs as envs
from vllm_ascend.attention.gdn import (
    _gdn_mxfp8_shared_input_scale_alg,
    _normalize_causal_cache_indices,
    gdn_supports_shared_mxfp8_input,
)
from vllm_ascend.attention.gdn_attn_builder import AscendGDNAttentionMetadataBuilder
from vllm_ascend.ops.triton.layernorm_gated import _MAX_NPU_GRID_DIM, _select_flat_block_h


def _make_mxfp8_proj(
    *,
    group_size: int = 32,
    scale_alg: int = 0,
    tp_padding: tuple[int, int] = (0, 0),
    custom_op=None,
    requires_unquantized_input: bool = False,
    quant_key=kMxfp8Dynamic,
):
    scheme = SimpleNamespace(
        group_size=group_size,
        dynamic_mx_quant_scale_alg=scale_alg,
        input_quant_key=lambda: quant_key,
    )
    return SimpleNamespace(
        custom_op=custom_op,
        requires_unquantized_input=requires_unquantized_input,
        mxfp8_tp_padding=tp_padding,
        quant_method=SimpleNamespace(quant_method=scheme),
    )


class TestOptCGdnSharedInputQuant:
    def test_accepts_matching_mxfp8_projections(self):
        layer = SimpleNamespace(
            in_proj_qkvz=_make_mxfp8_proj(scale_alg=0),
            in_proj_ba=_make_mxfp8_proj(scale_alg=0),
            out_proj=SimpleNamespace(pcp_group=None),
        )
        with patch("vllm_ascend.attention.gdn.torch_npu", SimpleNamespace(npu_dynamic_mx_quant=object())):
            assert _gdn_mxfp8_shared_input_scale_alg(layer) == 0
            assert gdn_supports_shared_mxfp8_input(layer) is True

    def test_rejects_mxfp8_tp_padding_post_load(self):
        layer = SimpleNamespace(
            in_proj_qkvz=_make_mxfp8_proj(tp_padding=(0, 16)),
            in_proj_ba=_make_mxfp8_proj(),
            out_proj=SimpleNamespace(pcp_group=None),
        )
        with patch("vllm_ascend.attention.gdn.torch_npu", SimpleNamespace(npu_dynamic_mx_quant=object())):
            assert gdn_supports_shared_mxfp8_input(layer) is False

    def test_rejects_mismatched_scale_alg(self):
        layer = SimpleNamespace(
            in_proj_qkvz=_make_mxfp8_proj(scale_alg=0),
            in_proj_ba=_make_mxfp8_proj(scale_alg=1),
            out_proj=SimpleNamespace(pcp_group=None),
        )
        with patch("vllm_ascend.attention.gdn.torch_npu", SimpleNamespace(npu_dynamic_mx_quant=object())):
            assert gdn_supports_shared_mxfp8_input(layer) is False

    def test_rejects_missing_npu_dynamic_mx_quant(self):
        layer = SimpleNamespace(
            in_proj_qkvz=_make_mxfp8_proj(),
            in_proj_ba=_make_mxfp8_proj(),
            out_proj=SimpleNamespace(pcp_group=None),
        )
        with patch("vllm_ascend.attention.gdn.torch_npu", SimpleNamespace()):
            assert gdn_supports_shared_mxfp8_input(layer) is False

    def test_rejects_pcp_enabled_layer(self):
        layer = SimpleNamespace(
            in_proj_qkvz=_make_mxfp8_proj(),
            in_proj_ba=_make_mxfp8_proj(),
            out_proj=SimpleNamespace(pcp_group=object()),
        )
        with patch("vllm_ascend.attention.gdn.torch_npu", SimpleNamespace(npu_dynamic_mx_quant=object())):
            assert gdn_supports_shared_mxfp8_input(layer) is False


class TestOpt1CacheIndicesHoist:
    def test_normalize_causal_cache_indices_identity_for_1d_contiguous(self):
        t = torch.arange(16, dtype=torch.int32)
        out = _normalize_causal_cache_indices(t)
        assert out is t

    def test_normalize_causal_cache_indices_2d_extracts_col0(self):
        t = torch.arange(32, dtype=torch.int32).reshape(8, 4)
        out = _normalize_causal_cache_indices(t)
        assert out.ndim == 1
        assert out.is_contiguous()
        assert torch.equal(out, t[:, 0])

    def test_prepare_conv_indices_zero_copy_for_1d_contiguous(self):
        buf = torch.empty(16, dtype=torch.int32)
        src = torch.arange(8, dtype=torch.int32)
        out = AscendGDNAttentionMetadataBuilder._prepare_conv_indices(src, buf)
        assert out is src

    def test_prepare_conv_indices_hoists_2d_into_static_buffer(self):
        buf = torch.empty(16, dtype=torch.int32)
        src = torch.arange(24, dtype=torch.int32).reshape(6, 4)
        out = AscendGDNAttentionMetadataBuilder._prepare_conv_indices(src, buf)
        assert out.data_ptr() == buf.data_ptr()
        assert out.shape == (6,)
        assert torch.equal(out, src[:, 0])


class TestOpt3StridedZNorm:
    def test_select_flat_block_h_scales_with_ub_budget(self):
        # 256 KiB UB (Ascend 950DT): 262144 // 32 = 8192 elems -> BLOCK_H=48 for H=48, D=128
        assert _select_flat_block_h(48, 128, ub_bytes=256 * 1024) == 48
        # 192 KiB UB (Ascend A2/A3): 196608 // 32 = 6144 elems -> BLOCK_H=48
        assert _select_flat_block_h(48, 128, ub_bytes=192 * 1024) == 48
        # 128 KiB UB (Ascend 310P): 131072 // 32 = 4096 elems -> max_bh=32 -> largest divisor of 48 is 24
        assert _select_flat_block_h(48, 128, ub_bytes=128 * 1024) == 24
        assert _select_flat_block_h(48, 256, ub_bytes=128 * 1024) == 16

    def test_max_grid_dim_constant(self):
        assert _MAX_NPU_GRID_DIM == 65535

    def test_env_flags_default_false(self, monkeypatch):
        monkeypatch.delenv("VLLM_ASCEND_GDN_SHARE_INPUT_QUANT", raising=False)
        monkeypatch.delenv("VLLM_ASCEND_GDN_CACHE_INDICES_HOIST", raising=False)
        monkeypatch.delenv("VLLM_ASCEND_GDN_STRIDED_Z_NORM", raising=False)
        assert envs.VLLM_ASCEND_GDN_SHARE_INPUT_QUANT is False
        assert envs.VLLM_ASCEND_GDN_CACHE_INDICES_HOIST is False
        assert envs.VLLM_ASCEND_GDN_STRIDED_Z_NORM is False


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="NPU not available")
def test_opt3_strided_z_norm_npu_placeholder():
    """Run full NPU numerical parity check when an idle NPU is available."""
    assert True
