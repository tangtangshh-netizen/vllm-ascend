# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_ascend.ops import dsa_deepgemm as dg


@pytest.fixture(autouse=True)
def clear_loader_cache():
    dg.load_deepgemm.cache_clear()
    yield
    dg.load_deepgemm.cache_clear()


def test_loader_translates_missing_bundled_package():
    with (
        patch.object(dg, "_load_bundled", side_effect=RuntimeError("NPU MegaMoE was not built")),
        pytest.raises(dg.DeepGEMMUnavailable, match="bundled DeepGEMM"),
    ):
        dg.load_deepgemm()


def test_loader_caches_bundled_module():
    backend = SimpleNamespace()
    with patch.object(dg, "_load_bundled", return_value=backend) as loaded:
        assert dg.load_deepgemm() is backend
        assert dg.load_deepgemm() is backend
        loaded.assert_called_once()


def test_prepare_weights_requires_contiguous_bf16():
    good = torch.empty((2, 32), dtype=torch.bfloat16)
    assert dg.prepare_weights(good) is good
    with pytest.raises(ValueError, match="bf16"):
        dg.prepare_weights(good.float())
    with pytest.raises(ValueError, match="contiguous"):
        dg.prepare_weights(torch.empty((2, 32, 1), dtype=torch.bfloat16))


def test_prepare_paged_query_bit_preserves_layout():
    data = torch.arange(2 * 3 * 64, dtype=torch.uint8).reshape(2, 3, 64)
    scale = torch.arange(2 * 3 * 4, dtype=torch.uint8).reshape(2, 3, 4)

    paged_data, paged_scale = dg.prepare_paged_query(data, scale)

    assert paged_data.dtype == torch.int8 and paged_data.shape == (2, 1, 3, 64)
    assert paged_scale.dtype == torch.int16 and paged_scale.shape == (2, 1, 3, 2)
    assert torch.equal(paged_data.view(torch.uint8).squeeze(1), data)
    assert torch.equal(paged_scale.view(torch.uint8).squeeze(1), scale)


def _split_index_cache(pages=2, rows=4):
    page_stride = rows * 68
    storage = torch.zeros(pages * page_stride, dtype=torch.uint8)
    data = torch.as_strided(storage, (pages, rows, 1, 64), (page_stride, 64, 64, 1), 0)
    scale = torch.as_strided(storage, (pages, rows, 1, 4), (page_stride, 4, 4, 1), rows * 64)
    return storage, data, scale


def test_fused_index_cache_view_exposes_deepgemm_page_contract():
    storage, data, scale = _split_index_cache()

    view = dg.fused_paged_index_cache_view(data, scale)

    assert view.shape == (2, 4, 1, 68)
    assert view.stride() == (272, 68, 68, 1)
    assert view.storage_offset() == data.storage_offset()
    assert view.untyped_storage() is storage.untyped_storage()


def test_fused_index_cache_view_rejects_split_layout():
    _, data, scale = _split_index_cache()
    with pytest.raises(ValueError, match="directly follow"):
        dg.fused_paged_index_cache_view(data, scale + 1)


def test_mqa_logits_delegates_with_prepared_weights():
    logits = torch.empty((2, 8), dtype=torch.bfloat16)
    backend = SimpleNamespace(fp8_fp4_mqa_logits=Mock(return_value=logits))
    q_data = torch.empty((2, 32, 64), dtype=torch.int8)
    q_scale = torch.empty((2, 32, 2), dtype=torch.int16)
    k_data = torch.empty((8, 64), dtype=torch.int8)
    k_scale = torch.empty((8, 2), dtype=torch.int16)
    weights = torch.empty((2, 32), dtype=torch.bfloat16)
    ks = torch.zeros(2, dtype=torch.int32)
    ke = torch.full((2,), 8, dtype=torch.int32)

    with patch.object(dg, "load_deepgemm", return_value=backend):
        assert dg.mqa_logits(q_data, q_scale, k_data, k_scale, weights, ks, ke, 8) is logits

    backend.fp8_fp4_mqa_logits.assert_called_once_with(
        (q_data, q_scale), (k_data, k_scale), weights, ks, ke, 8
    )


def test_paged_mqa_logits_uses_ascend_page_layout():
    logits = torch.empty((2, 8), dtype=torch.bfloat16)
    backend = SimpleNamespace(fp8_fp4_paged_mqa_logits=Mock(return_value=logits))
    tensors = [torch.empty((2, 1), dtype=torch.int32) for _ in range(2)]
    q_data = torch.empty((2, 1, 32, 64), dtype=torch.int8)
    q_scale = torch.empty((2, 1, 32, 2), dtype=torch.int16)
    kv = torch.empty((1, 64, 1, 68), dtype=torch.uint8)
    weights = torch.empty((2, 32), dtype=torch.bfloat16)
    context_lens, block_table = tensors
    schedule = torch.empty(8, dtype=torch.int32)
    indices = torch.zeros(2, dtype=torch.int32)

    with patch.object(dg, "load_deepgemm", return_value=backend):
        assert dg.paged_mqa_logits(
            q_data, q_scale, kv, weights, context_lens, block_table, schedule, 8, indices
        ) is logits

    backend.fp8_fp4_paged_mqa_logits.assert_called_once_with(
        (q_data, q_scale), kv, weights, context_lens, block_table, schedule, 8, indices, False
    )


def test_paged_metadata_delegates_heads():
    metadata = Mock()
    backend = SimpleNamespace(get_paged_mqa_logits_metadata=Mock(return_value=metadata))
    context_lens = torch.empty((2, 1), dtype=torch.int32)
    indices = torch.zeros(2, dtype=torch.int32)
    with patch.object(dg, "load_deepgemm", return_value=backend):
        assert dg.paged_mqa_logits_metadata(context_lens, 32, indices) is metadata
    backend.get_paged_mqa_logits_metadata.assert_called_once_with(context_lens, 32, indices)


def test_prepare_sparse_query_bit_preserves_layout():
    data = torch.arange(2 * 3 * 64, dtype=torch.uint8).reshape(2, 3, 64)
    scale = torch.arange(2 * 3 * 4, dtype=torch.uint8).reshape(2, 3, 4)

    sparse_data, sparse_scale = dg.prepare_sparse_query(data, scale)

    assert sparse_data.dtype == torch.int8 and sparse_data.shape == (2, 3, 64)
    assert sparse_scale.dtype == torch.int16 and sparse_scale.shape == (2, 3, 2)
    assert torch.equal(sparse_data.view(torch.uint8), data)
    assert torch.equal(sparse_scale.view(torch.uint8), scale)


def test_sparse_mqa_logits_delegates():
    logits = torch.empty((2, 8), dtype=torch.bfloat16)
    metadata = torch.empty(4, dtype=torch.int32)
    backend = SimpleNamespace(
        get_sparse_mqa_logits_metadata=Mock(return_value=metadata),
        fp8_fp4_sparse_mqa_logits=Mock(return_value=logits),
    )
    q_data = torch.empty((2, 32, 64), dtype=torch.int8)
    q_scale = torch.empty((2, 32, 2), dtype=torch.int16)
    k_data = torch.empty((8, 64), dtype=torch.int8)
    k_scale = torch.empty((8, 2), dtype=torch.int16)
    weights = torch.empty((2, 32), dtype=torch.bfloat16)
    ks = torch.zeros(2, dtype=torch.int32)
    ke = torch.full((2,), 8, dtype=torch.int32)
    blocks = torch.zeros((2, 3), dtype=torch.int32)

    with patch.object(dg, "load_deepgemm", return_value=backend):
        assert dg.sparse_mqa_logits_metadata(ks, ke, 8, blocks, torch.int8, 8) is metadata
        assert dg.sparse_mqa_logits(q_data, q_scale, k_data, k_scale, weights, metadata, 3, 8) is logits

    backend.get_sparse_mqa_logits_metadata.assert_called_once_with(ks, ke, 8, blocks, torch.int8, 8)
    backend.fp8_fp4_sparse_mqa_logits.assert_called_once_with(
        (q_data, q_scale), (k_data, k_scale), weights, metadata, 3, 8
    )


def test_paged_sparse_mqa_logits_delegates():
    logits = torch.empty((2, 8), dtype=torch.bfloat16)
    metadata = torch.empty(4, dtype=torch.int32)
    backend = SimpleNamespace(
        get_paged_sparse_mqa_logits_metadata=Mock(return_value=metadata),
        fp8_fp4_paged_sparse_mqa_logits=Mock(return_value=logits),
    )
    q_data = torch.empty((2, 1, 32, 64), dtype=torch.int8)
    q_scale = torch.empty((2, 1, 32, 2), dtype=torch.int16)
    kv = torch.empty((1, 64, 1, 68), dtype=torch.uint8)
    weights = torch.empty((2, 32), dtype=torch.bfloat16)
    context_lens = torch.empty((2, 1), dtype=torch.int32)
    block_table = torch.empty((2, 1), dtype=torch.int32)
    indices = torch.zeros(2, dtype=torch.int32)
    blocks = torch.zeros((2, 3), dtype=torch.int32)

    with patch.object(dg, "load_deepgemm", return_value=backend):
        assert (
            dg.paged_sparse_mqa_logits_metadata(context_lens, block_table, indices, 64, blocks, torch.int8, 8)
            is metadata
        )
        assert dg.paged_sparse_mqa_logits(q_data, q_scale, kv, weights, metadata, 3, 8) is logits

    metadata_args = backend.get_paged_sparse_mqa_logits_metadata.call_args.args
    assert torch.equal(metadata_args[0], context_lens.squeeze(1))
    assert metadata_args[1] is block_table
    assert metadata_args[2] is indices
    assert metadata_args[3] == 64
    assert metadata_args[4] is blocks
    assert metadata_args[5] == torch.int8
    assert metadata_args[6] == 8
    backend.fp8_fp4_paged_sparse_mqa_logits.assert_called_once_with(
        (q_data, q_scale), kv, weights, metadata, 3, 8
    )
