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
"""Unit tests for PR-4 C8-MXFP Cascade Attention (V2 dual FULL ACLGraph)."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

import vllm_ascend.envs as envs
from vllm_ascend.attention.attention_c8_mxfp import (
    AscendC8MXFPMetadataBuilder,
    c8_cascade_capture_context,
    c8_cascade_capture_forced,
)
from vllm_ascend.worker.v2.aclgraph_utils import ModelAclGraphManager


def _make_stub_builder(*, enable_prefix_caching: bool = True, block_size: int = 512, decode_threshold: int = 4):
    builder = object.__new__(AscendC8MXFPMetadataBuilder)
    builder.vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(enable_prefix_caching=enable_prefix_caching, block_size=block_size)
    )
    builder.kv_cache_spec = SimpleNamespace(block_size=block_size)
    builder.decode_threshold = decode_threshold
    builder.device = torch.device("cpu")
    builder._cascade_prefix_len = torch.zeros(1, dtype=torch.int32)
    builder._cascade_prefix_cu_cache = {}
    builder._in_draft_build = False
    builder._cascade_logged = False
    return builder


class TestC8CascadeEligibility:
    def test_env_defaults(self, monkeypatch):
        monkeypatch.delenv("VLLM_ASCEND_C8_CASCADE_ATTN", raising=False)
        monkeypatch.delenv("VLLM_ASCEND_C8_CASCADE_MIN_PREFIX_TOKENS", raising=False)
        assert envs.VLLM_ASCEND_C8_CASCADE_ATTN is False
        assert envs.VLLM_ASCEND_C8_CASCADE_MIN_PREFIX_TOKENS == 8192

    def test_rejects_unaligned_common_prefix_len(self, monkeypatch):
        monkeypatch.setenv("VLLM_ASCEND_C8_CASCADE_ATTN", "1")
        monkeypatch.setenv("VLLM_ASCEND_C8_CASCADE_MIN_PREFIX_TOKENS", "8192")
        builder = _make_stub_builder(block_size=512, decode_threshold=4)
        common = SimpleNamespace(causal=True, attn_state=None, num_reqs=4, max_query_len=4)

        # Exact multiple of block_size=512 is accepted
        assert builder._cascade_common_metadata_eligible(8192, common) is True
        # Non-multiple of block_size=512 must be rejected (prevents suffix block-table shift misalignment)
        assert builder._cascade_common_metadata_eligible(8200, common) is False
        assert (
            builder.use_cascade_attention(
                common_prefix_len=8200,
                query_lens=np.array([4, 4, 4, 4]),
                num_query_heads=24,
                num_kv_heads=4,
                use_alibi=False,
                use_sliding_window=False,
                use_local_attention=False,
                num_sms=None,
                dcp_world_size=1,
            )
            is False
        )

    def test_rejects_alibi_and_single_req_and_prefill(self, monkeypatch):
        monkeypatch.setenv("VLLM_ASCEND_C8_CASCADE_ATTN", "1")
        builder = _make_stub_builder(block_size=512, decode_threshold=4)
        assert (
            builder.use_cascade_attention(
                common_prefix_len=8192,
                query_lens=np.array([4, 4]),
                num_query_heads=24,
                num_kv_heads=4,
                use_alibi=True,
                use_sliding_window=False,
                use_local_attention=False,
                num_sms=None,
                dcp_world_size=1,
            )
            is False
        )
        assert (
            builder._cascade_common_metadata_eligible(
                8192, SimpleNamespace(causal=True, attn_state=None, num_reqs=1, max_query_len=4)
            )
            is False
        )
        assert (
            builder._cascade_common_metadata_eligible(
                8192, SimpleNamespace(causal=True, attn_state=None, num_reqs=4, max_query_len=8)
            )
            is False
        )

    def test_capture_context_resets_on_exception(self):
        assert c8_cascade_capture_forced() is False
        with pytest.raises(RuntimeError):
            with c8_cascade_capture_context():
                assert c8_cascade_capture_forced() is True
                raise RuntimeError("boom")
        assert c8_cascade_capture_forced() is False


class TestV2AclGraphManagerCascadeSelection:
    def test_filter_cascade_capture_descs(self):
        descs = [
            SimpleNamespace(num_reqs=1, num_tokens=4),
            SimpleNamespace(num_reqs=2, num_tokens=8),
            SimpleNamespace(num_reqs=4, num_tokens=32),  # max_query_len=8 > 4
            SimpleNamespace(num_reqs=8, num_tokens=32),
        ]
        filtered = ModelAclGraphManager._filter_cascade_capture_descs(descs, decode_threshold=4)  # type: ignore[arg-type]
        assert len(filtered) == 2
        assert [d.num_reqs for d in filtered] == [2, 8]

    def test_select_full_graph_explicit_and_fallback(self):
        mgr = object.__new__(ModelAclGraphManager)
        d1 = ("desc", 4, 16)
        d2 = ("desc", 2, 8)
        normal_g1, cascade_g1, normal_g2 = object(), object(), object()
        mgr.graphs = {d1: normal_g1, d2: normal_g2}  # type: ignore[assignment]
        mgr._cascade_graphs = {d1: cascade_g1}  # type: ignore[assignment]
        mgr._cascade_missing_graph_warned = False
        mgr._cascade_graph_selected_logged = False

        assert mgr._select_full_graph(d1, cascade_active=False) is normal_g1  # type: ignore[arg-type]
        assert mgr._select_full_graph(d1, cascade_active=True) is cascade_g1  # type: ignore[arg-type]
        # Missing cascade entry falls back cleanly to normal graph and warns once
        assert mgr._select_full_graph(d2, cascade_active=True) is normal_g2  # type: ignore[arg-type]
        assert mgr._cascade_missing_graph_warned is True
