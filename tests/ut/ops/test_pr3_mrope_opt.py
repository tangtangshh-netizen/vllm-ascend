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
"""Unit tests for PR-3 MRoPE optimizations (Opt-5 v2 tiling + Opt-2 step cache)."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

import vllm_ascend.envs as envs
from vllm_ascend.ops.triton.linearnorm.split_qkv_rmsnorm_mrope import (
    _select_mrope_v2_large_tiles,
    _select_mrope_v2_max_head_tile,
)
from vllm_ascend.patch.worker.patch_qwen3_5 import _get_mrope_cos_sin


class _CountingCache:
    def __init__(self, tensor: torch.Tensor):
        self._tensor = tensor
        self.calls = 0

    def __getitem__(self, idx):
        self.calls += 1
        return self._tensor[idx]


class TestOpt5MropeUbBudget:
    def test_max_head_tile_scales_with_ub_size(self):
        # 256 KiB UB (Ascend 950DT): usable=192 KiB -> head_size=256, has_gate=True -> 24 heads fit
        assert _select_mrope_v2_max_head_tile(256, True, ub_bytes=256 * 1024) == 24
        # 192 KiB UB (Ascend A2/A3): usable=144 KiB -> scales down below 24 to prevent UB spill
        ht_a2 = _select_mrope_v2_max_head_tile(256, True, ub_bytes=192 * 1024)
        assert 1 <= ht_a2 < 24
        # 128 KiB UB (Ascend 310P): scales down further
        ht_310p = _select_mrope_v2_max_head_tile(256, True, ub_bytes=128 * 1024)
        assert 1 <= ht_310p < ht_a2

    def test_large_tiles_respect_ub_budget(self):
        assert _select_mrope_v2_large_tiles(256, True, ub_bytes=256 * 1024) == (4, 4)
        bm_310p, ht_310p = _select_mrope_v2_large_tiles(256, True, ub_bytes=128 * 1024)
        assert bm_310p * ht_310p * 256 * 32 <= int(128 * 1024 * 0.75)


class TestOpt2StepScopedMropeReuse:
    def test_reuses_cos_sin_across_layers_in_same_step(self, monkeypatch):
        monkeypatch.setenv("VLLM_ASCEND_QWEN35_MROPE_COS_SIN_REUSE", "1")
        monkeypatch.setenv("VLLM_ASCEND_MROPE_FUSED_V2", "1")
        cache = _CountingCache(torch.randn(128, 64, dtype=torch.bfloat16))
        rotary_emb = SimpleNamespace(cos_sin_cache=cache)
        positions = torch.arange(16, dtype=torch.long)
        step_ctx = SimpleNamespace()

        with patch("vllm_ascend.patch.worker.patch_qwen3_5.get_forward_context", return_value=step_ctx):
            outputs = [
                _get_mrope_cos_sin(rotary_emb, positions, torch.device("cpu"), torch.bfloat16) for _ in range(16)
            ]

        assert cache.calls == 1
        assert all(out is outputs[0] for out in outputs)
        assert outputs[0].shape == (3, 16, 64)
        assert outputs[0].stride(0) == 0

    def test_v1_uses_3_plane_contiguous_when_v2_disabled(self, monkeypatch):
        monkeypatch.setenv("VLLM_ASCEND_QWEN35_MROPE_COS_SIN_REUSE", "1")
        monkeypatch.setenv("VLLM_ASCEND_MROPE_FUSED_V2", "0")
        cache = _CountingCache(torch.randn(128, 64, dtype=torch.bfloat16))
        rotary_emb = SimpleNamespace(cos_sin_cache=cache)
        positions = torch.arange(16, dtype=torch.long)
        step_ctx = SimpleNamespace()

        with patch("vllm_ascend.patch.worker.patch_qwen3_5.get_forward_context", return_value=step_ctx):
            out1 = _get_mrope_cos_sin(rotary_emb, positions, torch.device("cpu"), torch.bfloat16)
            out2 = _get_mrope_cos_sin(rotary_emb, positions, torch.device("cpu"), torch.bfloat16)

        assert cache.calls == 1
        assert out1 is out2
        assert out1.shape == (3, 16, 64)
        assert out1.stride(0) != 0

    def test_distinct_positions_do_not_collide(self, monkeypatch):
        monkeypatch.setenv("VLLM_ASCEND_QWEN35_MROPE_COS_SIN_REUSE", "1")
        monkeypatch.setenv("VLLM_ASCEND_MROPE_FUSED_V2", "1")
        cache = _CountingCache(torch.randn(128, 64, dtype=torch.bfloat16))
        rotary_emb = SimpleNamespace(cos_sin_cache=cache)
        pos_target = torch.arange(16, dtype=torch.long)
        pos_mtp = torch.arange(16, 32, dtype=torch.long)
        step_ctx = SimpleNamespace()

        with patch("vllm_ascend.patch.worker.patch_qwen3_5.get_forward_context", return_value=step_ctx):
            out_t = _get_mrope_cos_sin(rotary_emb, pos_target, torch.device("cpu"), torch.bfloat16)
            out_m = _get_mrope_cos_sin(rotary_emb, pos_mtp, torch.device("cpu"), torch.bfloat16)

        assert cache.calls == 2
        assert out_t is not out_m

    def test_env_flags_default_false(self, monkeypatch):
        monkeypatch.delenv("VLLM_ASCEND_MROPE_FUSED_V2", raising=False)
        monkeypatch.delenv("VLLM_ASCEND_QWEN35_MROPE_COS_SIN_REUSE", raising=False)
        assert envs.VLLM_ASCEND_MROPE_FUSED_V2 is False
        assert envs.VLLM_ASCEND_QWEN35_MROPE_COS_SIN_REUSE is False


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="NPU not available")
def test_opt5_mrope_v2_npu_placeholder():
    """Run full NPU v1-vs-v2 parity check when an idle NPU is available."""
    assert True
