# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm_ascend.models.deepseek_v41.dsa_runtime import DeepseekV41DSARuntime
from vllm_ascend.models.deepseek_v41.model import DeepseekV41SharedAttentionState


def _tensor(rows: int = 2, width: int = 3) -> torch.Tensor:
    return torch.zeros((rows, width), dtype=torch.bfloat16)


def test_reset_clears_every_cache():
    runtime = DeepseekV41DSARuntime()
    runtime.set_dense_schedule(2, _tensor())
    runtime.set_sparse_schedule(("decode", "2", 16, 512, torch.bfloat16), _tensor())
    runtime.begin_candidate_group(torch.zeros((2, 4), dtype=torch.int32))
    runtime.set_candidate_compact_lens(torch.zeros((2,), dtype=torch.int32))
    runtime.set_loaded_prefill_index_kv((_tensor(), _tensor()))

    runtime.reset()

    assert runtime.dense_schedules == {}
    assert runtime.sparse_schedules == {}
    assert runtime.get_candidate_blocks() is None
    assert runtime.get_candidate_compact_lens() is None
    assert runtime.get_loaded_prefill_index_kv() is None


def test_dense_schedule_keys_use_ratio_text():
    runtime = DeepseekV41DSARuntime()
    schedule = _tensor()
    runtime.set_dense_schedule(2, schedule)
    runtime.set_dense_schedule("4", _tensor())

    assert runtime.get_dense_schedule("2") is schedule
    assert set(runtime.dense_schedules) == {"2", "4"}


def test_new_candidate_group_drops_only_candidate_dependent_caches():
    runtime = DeepseekV41DSARuntime()
    dense = _tensor()
    sparse_key = ("decode", "2", 16, 512, torch.bfloat16)
    sparse = _tensor()
    kv = (_tensor(), _tensor())
    old_blocks = torch.zeros((2, 4), dtype=torch.int32)
    new_blocks = torch.ones((2, 4), dtype=torch.int32)

    runtime.set_dense_schedule(2, dense)
    runtime.set_sparse_schedule(sparse_key, sparse)
    runtime.begin_candidate_group(old_blocks)
    runtime.set_candidate_compact_lens(torch.zeros((2,), dtype=torch.int32))
    runtime.set_loaded_prefill_index_kv(kv)

    runtime.begin_candidate_group(new_blocks)

    assert runtime.get_candidate_blocks() is new_blocks
    assert runtime.get_candidate_compact_lens() is None
    assert runtime.get_sparse_schedule(sparse_key) is None
    # Dense schedules are independent of the candidate set, and the gathered
    # prefill index KV belongs to the index-K segment, not the candidate group.
    assert runtime.get_dense_schedule(2) is dense
    assert runtime.get_loaded_prefill_index_kv() is kv


def test_shared_state_reset_clears_dsa_runtime():
    topk_indices = torch.zeros((4, 1, 512), dtype=torch.int32)
    candidates = torch.zeros((4, 1, 16), dtype=torch.int32)
    state = DeepseekV41SharedAttentionState(topk_indices, candidates)
    state.dsa_runtime.set_dense_schedule(2, _tensor())

    state.reset()

    assert state.topk_indices is topk_indices
    assert state.candidates is candidates
    assert state.dsa_runtime.get_dense_schedule(2) is None


def test_shared_state_reconstructs_with_runtime_from_vars():
    state = DeepseekV41SharedAttentionState(
        torch.zeros((4, 1, 512), dtype=torch.int32),
        torch.zeros((4, 1, 16), dtype=torch.int32),
    )

    clone = DeepseekV41SharedAttentionState(**vars(state))

    assert clone.dsa_runtime is state.dsa_runtime
    assert clone.topk_indices is state.topk_indices
    assert clone.candidates is state.candidates


def test_uses_deep_select_reads_kernel_config():
    from types import SimpleNamespace

    from vllm_ascend.models.deepseek_v41.cache_config import uses_deep_select

    assert uses_deep_select(SimpleNamespace(kernel_config=SimpleNamespace(sparse_indexer_topk_backend="deep_select")))
    assert not uses_deep_select(SimpleNamespace(kernel_config=SimpleNamespace(sparse_indexer_topk_backend="auto")))
    assert not uses_deep_select(SimpleNamespace())
