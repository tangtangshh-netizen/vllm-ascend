# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from vllm_ascend.models.deepseek_v41.dsa_runtime import DeepseekV41DSARuntime
from vllm_ascend.models.deepseek_v41.indexer import DeepseekV41Indexer


def _metadata(num_reqs=2, query_start_loc=(0, 2, 4), block_table=None, max_seq_len=8):
    return SimpleNamespace(
        num_reqs=num_reqs,
        query_start_loc=torch.tensor(query_start_loc, dtype=torch.int32),
        block_table=torch.tensor(block_table or [[0, 1], [2, 3]], dtype=torch.int32),
        max_seq_len=max_seq_len,
        max_cache_seq_len=max_seq_len // 2,
    )


def test_paged_inputs_prefill_maps_positions_and_requests():
    metadata = _metadata()
    positions = torch.tensor([0, 1, 2, 3], dtype=torch.int64)

    context_lens, query_indices, block_table, max_context_len = DeepseekV41Indexer._deep_select_paged_inputs(
        metadata, positions, 4, 2
    )

    assert context_lens.flatten().tolist() == [0, 1, 1, 2]
    assert query_indices.tolist() == [0, 0, 1, 1]
    assert block_table.tolist() == [[0, 1], [0, 1], [2, 3], [2, 3]]
    assert max_context_len == 4


def test_paged_inputs_decode_uses_visible_length():
    metadata = _metadata(
        num_reqs=1,
        query_start_loc=(0, 1),
        block_table=[[0, 1, 2]],
        max_seq_len=6,
    )
    positions = torch.tensor([5], dtype=torch.int64)

    context_lens, query_indices, block_table, max_context_len = DeepseekV41Indexer._deep_select_paged_inputs(
        metadata, positions, 1, 2
    )

    assert context_lens.flatten().tolist() == [3]
    assert query_indices.tolist() == [0]
    assert block_table.tolist() == [[0, 1, 2]]
    assert max_context_len == 3


def _dense_indexer():
    indexer = object.__new__(DeepseekV41Indexer)
    indexer.compress_ratio = 2
    indexer.n_heads = 32
    indexer.index_topk = 8
    indexer.deep_select = True
    return indexer


def test_deep_select_path_builds_inputs_and_caches_schedule():
    indexer = _dense_indexer()
    runtime = DeepseekV41DSARuntime()
    query = torch.zeros((2, 32, 128), dtype=torch.bfloat16)
    weights = torch.zeros((2, 32), dtype=torch.float32)
    positions = torch.tensor([0, 1], dtype=torch.int64)
    q_data = torch.zeros((2, 32, 64), dtype=torch.uint8)
    q_scale = torch.zeros((2, 32, 4), dtype=torch.uint8)
    source_cache = (
        torch.zeros((1, 4, 1, 64), dtype=torch.uint8),
        torch.zeros((1, 4, 1, 4), dtype=torch.uint8),
    )
    source_metadata = _metadata(num_reqs=1, query_start_loc=(0, 2), block_table=[[0, 1]], max_seq_len=16)
    candidates = torch.full((2, 1, 8), -1, dtype=torch.int32)
    indices_output = torch.zeros((2, 8), dtype=torch.int32)
    topk_lengths = torch.zeros((2, 1), dtype=torch.int32)
    schedule = torch.zeros(4, dtype=torch.int32)
    kv_cache = object()
    logits = torch.zeros((2, 8), dtype=torch.bfloat16)
    selected = torch.zeros((2, 8), dtype=torch.int32)

    with (
        patch(
            "vllm_ascend.models.deepseek_v41.indexer.dsa_deepgemm.paged_mqa_logits_metadata",
            return_value=schedule,
        ) as metadata_op,
        patch(
            "vllm_ascend.models.deepseek_v41.indexer.dsa_deepgemm.fused_paged_index_cache_view",
            return_value=kv_cache,
        ),
        patch(
            "vllm_ascend.models.deepseek_v41.indexer.dsa_deepgemm.prepare_paged_query",
            return_value=(q_data, q_scale),
        ),
        patch(
            "vllm_ascend.models.deepseek_v41.indexer.dsa_deepgemm.paged_mqa_logits",
            return_value=logits,
        ) as logits_op,
        patch("vllm_ascend.models.deepseek_v41.indexer.dsa_topk", return_value=selected) as topk_op,
    ):
        result = indexer._select_projected_deep_select(
            query,
            weights,
            positions,
            source_cache,
            source_metadata,
            is_candidate_source=False,
            uses_candidate_filter=False,
            candidate_topk_blocks=8,
            candidate_block_size=8,
            candidates=candidates,
            candidate_lengths=None,
            topk_lengths=topk_lengths,
            indices_output=indices_output,
            quantized_query=q_data,
            query_scale=q_scale,
            runtime=runtime,
        )

    assert result == (selected, candidates)
    metadata_op.assert_called_once()
    assert runtime.get_dense_schedule(2) is schedule
    topk_args, topk_kwargs = topk_op.call_args
    assert topk_args[0] is logits
    assert topk_args[1] == 8
    assert torch.equal(topk_args[2], torch.tensor([0, 1], dtype=torch.int32))
    assert topk_kwargs == {"output_idx": indices_output}
    assert topk_lengths.flatten().tolist() == [0, 1]
    args = logits_op.call_args.args
    assert args[3].dtype == torch.bfloat16
    assert args[4].flatten().tolist() == [0, 1]
    assert args[5].tolist() == [[0, 1], [0, 1]]
    assert args[6] is schedule
    assert args[7] == 8
    assert args[8].tolist() == [0, 0]

    # A second layer with the same ratio reuses the schedule.
    with (
        patch(
            "vllm_ascend.models.deepseek_v41.indexer.dsa_deepgemm.paged_mqa_logits_metadata",
        ) as metadata_op,
        patch(
            "vllm_ascend.models.deepseek_v41.indexer.dsa_deepgemm.fused_paged_index_cache_view",
            return_value=kv_cache,
        ),
        patch(
            "vllm_ascend.models.deepseek_v41.indexer.dsa_deepgemm.prepare_paged_query",
            return_value=(q_data, q_scale),
        ),
        patch(
            "vllm_ascend.models.deepseek_v41.indexer.dsa_deepgemm.paged_mqa_logits",
            return_value=logits,
        ),
        patch("vllm_ascend.models.deepseek_v41.indexer.dsa_topk", return_value=selected),
    ):
        indexer._select_projected_deep_select(
            query,
            weights,
            positions,
            source_cache,
            source_metadata,
            is_candidate_source=False,
            uses_candidate_filter=False,
            candidate_topk_blocks=8,
            candidate_block_size=8,
            candidates=candidates,
            candidate_lengths=None,
            topk_lengths=topk_lengths,
            indices_output=indices_output,
            quantized_query=q_data,
            query_scale=q_scale,
            runtime=runtime,
        )
    metadata_op.assert_not_called()


def test_deep_select_dense_short_context_pads_logits():
    indexer = _dense_indexer()
    runtime = DeepseekV41DSARuntime()
    query = torch.zeros((2, 32, 128), dtype=torch.bfloat16)
    weights = torch.zeros((2, 32), dtype=torch.float32)
    positions = torch.tensor([0, 1], dtype=torch.int64)
    q_data = torch.zeros((2, 32, 64), dtype=torch.uint8)
    q_scale = torch.zeros((2, 32, 4), dtype=torch.uint8)
    source_cache = (
        torch.zeros((1, 4, 1, 64), dtype=torch.uint8),
        torch.zeros((1, 4, 1, 4), dtype=torch.uint8),
    )
    source_metadata = _metadata(num_reqs=1, query_start_loc=(0, 2), block_table=[[0, 1]], max_seq_len=4)
    candidates = torch.full((2, 1, 8), -1, dtype=torch.int32)
    indices_output = torch.zeros((2, 8), dtype=torch.int32)
    topk_lengths = torch.zeros((2, 1), dtype=torch.int32)
    schedule = torch.zeros(4, dtype=torch.int32)
    logits = torch.zeros((2, 2), dtype=torch.bfloat16)
    padded_logits = torch.zeros((2, 16), dtype=torch.bfloat16)
    selected = torch.zeros((2, 8), dtype=torch.int32)

    with (
        patch(
            "vllm_ascend.models.deepseek_v41.indexer.dsa_deepgemm.paged_mqa_logits_metadata",
            return_value=schedule,
        ),
        patch(
            "vllm_ascend.models.deepseek_v41.indexer.dsa_deepgemm.fused_paged_index_cache_view",
            return_value=object(),
        ),
        patch(
            "vllm_ascend.models.deepseek_v41.indexer.dsa_deepgemm.prepare_paged_query",
            return_value=(q_data, q_scale),
        ),
        patch(
            "vllm_ascend.models.deepseek_v41.indexer.dsa_deepgemm.paged_mqa_logits",
            return_value=logits,
        ),
        patch(
            "vllm_ascend.models.deepseek_v41.indexer.pad_logits_for_topk",
            return_value=padded_logits,
        ) as pad_op,
        patch("vllm_ascend.models.deepseek_v41.indexer.dsa_topk", return_value=selected) as topk_op,
    ):
        result = indexer._select_projected_deep_select(
            query,
            weights,
            positions,
            source_cache,
            source_metadata,
            is_candidate_source=False,
            uses_candidate_filter=False,
            candidate_topk_blocks=8,
            candidate_block_size=8,
            candidates=candidates,
            candidate_lengths=None,
            topk_lengths=topk_lengths,
            indices_output=indices_output,
            quantized_query=q_data,
            query_scale=q_scale,
            runtime=runtime,
        )

    pad_args, pad_kwargs = pad_op.call_args
    assert pad_args == (logits, 8)
    assert pad_kwargs == {}
    topk_args, topk_kwargs = topk_op.call_args
    assert topk_args[0] is padded_logits
    assert topk_args[1] == 8
    assert torch.equal(topk_args[2], torch.tensor([0, 1], dtype=torch.int32))
    assert topk_kwargs == {"output_idx": indices_output}
    assert topk_lengths.flatten().tolist() == [0, 1]
    assert result == (selected, candidates)


def test_select_projected_dispatches_dense_layer_to_deep_select():
    indexer = _dense_indexer()
    selected = torch.zeros((2, 8), dtype=torch.int32)
    candidates = torch.full((2, 1, 8), -1, dtype=torch.int32)
    runtime = DeepseekV41DSARuntime()
    indexer._select_projected_deep_select = Mock(return_value=(selected, candidates))
    source_metadata = SimpleNamespace(max_cache_seq_len=1)

    result = indexer.select_projected(
        torch.zeros((2, 32, 128)),
        torch.zeros((2, 32)),
        torch.tensor([0, 1]),
        (object(), object()),
        source_metadata,
        is_candidate_source=False,
        uses_candidate_filter=False,
        candidate_topk_blocks=8,
        candidate_block_size=8,
        candidates=candidates,
        runtime=runtime,
    )

    assert result == (selected, candidates)
    indexer._select_projected_deep_select.assert_called_once()


def _common_dense_inputs():
    query = torch.zeros((2, 32, 128), dtype=torch.bfloat16)
    weights = torch.zeros((2, 32), dtype=torch.float32)
    positions = torch.tensor([0, 1], dtype=torch.int64)
    q_data = torch.zeros((2, 32, 64), dtype=torch.uint8)
    q_scale = torch.zeros((2, 32, 4), dtype=torch.uint8)
    source_cache = (
        torch.zeros((1, 4, 1, 64), dtype=torch.uint8),
        torch.zeros((1, 4, 1, 4), dtype=torch.uint8),
    )
    metadata = _metadata(num_reqs=1, query_start_loc=(0, 2), block_table=[[0, 1]], max_seq_len=16)
    candidates = torch.full((2, 1, 8), -1, dtype=torch.int32)
    indices_output = torch.zeros((2, 8), dtype=torch.int32)
    topk_lengths = torch.zeros((2, 1), dtype=torch.int32)
    return {
        "query": query,
        "weights": weights,
        "positions": positions,
        "q_data": q_data,
        "q_scale": q_scale,
        "source_cache": source_cache,
        "metadata": metadata,
        "candidates": candidates,
        "indices_output": indices_output,
        "topk_lengths": topk_lengths,
    }


def test_deep_select_candidate_source_publishes_blocks_and_lengths():
    indexer = _dense_indexer()
    runtime = DeepseekV41DSARuntime()
    inputs = _common_dense_inputs()
    schedule = torch.zeros(4, dtype=torch.int32)
    logits = torch.zeros((2, 2), dtype=torch.bfloat16)
    block_scores = torch.zeros((2, 8), dtype=torch.bfloat16)
    valid_blocks = torch.tensor([2, 2], dtype=torch.int32)
    selected = torch.zeros((2, 8), dtype=torch.int32)
    weights_bf16 = inputs["weights"].to(torch.bfloat16)
    candidate_view = inputs["candidates"][:, 0]

    with (
        patch(
            "vllm_ascend.models.deepseek_v41.indexer.dsa_deepgemm.paged_mqa_logits_metadata",
            return_value=schedule,
        ),
        patch(
            "vllm_ascend.models.deepseek_v41.indexer.dsa_deepgemm.fused_paged_index_cache_view",
            return_value=object(),
        ),
        patch(
            "vllm_ascend.models.deepseek_v41.indexer.dsa_deepgemm.prepare_paged_query",
            return_value=(inputs["q_data"], inputs["q_scale"]),
        ),
        patch(
            "vllm_ascend.models.deepseek_v41.indexer.dsa_deepgemm.paged_mqa_logits",
            return_value=logits,
        ),
        patch(
            "vllm_ascend.models.deepseek_v41.indexer.dsa_candidate.candidate_block_max",
            return_value=(block_scores, valid_blocks),
        ) as block_op,
        patch(
            "vllm_ascend.models.deepseek_v41.indexer.dsa_topk",
            side_effect=[candidate_view, selected],
        ) as topk_op,
    ):
        result = indexer._select_projected_deep_select(
            inputs["query"],
            weights_bf16.float(),
            inputs["positions"],
            inputs["source_cache"],
            inputs["metadata"],
            is_candidate_source=True,
            uses_candidate_filter=False,
            candidate_topk_blocks=8,
            candidate_block_size=8,
            candidates=inputs["candidates"],
            candidate_lengths=torch.zeros((2, 1), dtype=torch.int32),
            topk_lengths=inputs["topk_lengths"],
            indices_output=inputs["indices_output"],
            quantized_query=inputs["q_data"],
            query_scale=inputs["q_scale"],
            runtime=runtime,
        )

    assert result[0] is selected
    block_args, block_kwargs = block_op.call_args
    assert block_args[0] is logits
    assert torch.equal(block_args[1], torch.tensor([0, 1], dtype=torch.int32))
    assert block_args[2] == 8
    assert block_kwargs == {"min_blocks": 8}
    first_args, first_kwargs = topk_op.call_args_list[0]
    assert first_args[0] is block_scores
    assert first_args[1] == 8
    assert torch.equal(first_args[2], valid_blocks)
    assert torch.equal(first_kwargs["output_idx"], candidate_view)
    second_args, second_kwargs = topk_op.call_args_list[1]
    assert second_args[0] is logits
    assert second_args[1] == 8
    assert torch.equal(second_args[2], torch.tensor([0, 1], dtype=torch.int32))
    assert second_kwargs["output_idx"] is inputs["indices_output"]
    assert inputs["topk_lengths"].flatten().tolist() == [0, 1]
    assert torch.equal(runtime.get_candidate_blocks(), candidate_view)


def test_deep_select_candidate_consumer_uses_cached_metadata_and_lens():
    indexer = _dense_indexer()
    runtime = DeepseekV41DSARuntime()
    inputs = _common_dense_inputs()
    candidate_blocks = torch.arange(16, dtype=torch.int32).reshape(2, 8)
    runtime.begin_candidate_group(candidate_blocks)
    compact_lens = torch.tensor([16, 16], dtype=torch.int32)
    schedule = torch.zeros(4, dtype=torch.int32)
    sparse_logits = torch.zeros((2, 64), dtype=torch.bfloat16)
    selected = torch.zeros((2, 8), dtype=torch.int32)
    source_cache = (
        torch.zeros((1, 64, 1, 64), dtype=torch.uint8),
        torch.zeros((1, 64, 1, 4), dtype=torch.uint8),
        object(),
    )
    q_data = torch.zeros((2, 1, 32, 64), dtype=torch.int8)
    q_scale = torch.zeros((2, 1, 32, 2), dtype=torch.int16)

    with (
        patch(
            "vllm_ascend.models.deepseek_v41.indexer.dsa_deepgemm.fused_paged_index_cache_view",
            return_value=object(),
        ),
        patch(
            "vllm_ascend.models.deepseek_v41.indexer.dsa_deepgemm.prepare_paged_query",
            return_value=(q_data, q_scale),
        ),
        patch(
            "vllm_ascend.models.deepseek_v41.indexer.dsa_deepgemm.paged_sparse_mqa_logits_metadata",
            return_value=schedule,
        ) as metadata_op,
        patch(
            "vllm_ascend.models.deepseek_v41.indexer.dsa_deepgemm.paged_sparse_mqa_logits",
            return_value=sparse_logits,
        ) as logits_op,
        patch(
            "vllm_ascend.models.deepseek_v41.indexer.dsa_candidate.get_candidate_compact_lens",
            return_value=compact_lens,
        ) as lens_op,
        patch(
            "vllm_ascend.models.deepseek_v41.indexer.dsa_candidate.restore_candidate_indices_inplace",
        ) as restore_op,
        patch(
            "vllm_ascend.models.deepseek_v41.indexer.dsa_topk",
            return_value=selected,
        ) as topk_op,
    ):
        result = indexer._select_projected_deep_select(
            inputs["query"],
            inputs["weights"],
            inputs["positions"],
            source_cache,
            inputs["metadata"],
            is_candidate_source=False,
            uses_candidate_filter=True,
            candidate_topk_blocks=8,
            candidate_block_size=8,
            candidates=inputs["candidates"],
            candidate_lengths=None,
            topk_lengths=inputs["topk_lengths"],
            indices_output=inputs["indices_output"],
            quantized_query=inputs["q_data"],
            query_scale=inputs["q_scale"],
            runtime=runtime,
        )

    assert result[0] is selected
    assert metadata_op.called
    metadata_args = metadata_op.call_args.args
    assert metadata_args[3] == 64
    assert torch.equal(metadata_args[4], candidate_blocks)
    assert metadata_args[5] == torch.int8
    assert metadata_args[6] == 8
    assert lens_op.called
    logits_args, logits_kwargs = logits_op.call_args
    assert logits_args[0] is q_data
    assert logits_args[1] is q_scale
    assert logits_args[4] is schedule
    assert logits_args[5] == 8
    assert logits_args[6] == 8
    topk_args, topk_kwargs = topk_op.call_args
    assert topk_args[0] is sparse_logits
    assert topk_args[1] == 8
    assert torch.equal(topk_args[2], compact_lens)
    assert topk_kwargs["output_idx"] is inputs["indices_output"]
    restore_args, restore_kwargs = restore_op.call_args
    assert restore_args[0] is selected
    assert torch.equal(restore_args[1], candidate_blocks)
    assert restore_args[2] == 8
    assert inputs["topk_lengths"].flatten().tolist() == [8, 8]

    with (
        patch(
            "vllm_ascend.models.deepseek_v41.indexer.dsa_deepgemm.paged_sparse_mqa_logits_metadata",
        ) as second_metadata,
        patch(
            "vllm_ascend.models.deepseek_v41.indexer.dsa_candidate.get_candidate_compact_lens",
        ) as second_lens,
        patch(
            "vllm_ascend.models.deepseek_v41.indexer.dsa_deepgemm.fused_paged_index_cache_view",
            return_value=object(),
        ),
        patch(
            "vllm_ascend.models.deepseek_v41.indexer.dsa_deepgemm.prepare_paged_query",
            return_value=(q_data, q_scale),
        ),
        patch(
            "vllm_ascend.models.deepseek_v41.indexer.dsa_deepgemm.paged_sparse_mqa_logits",
            return_value=sparse_logits,
        ),
        patch(
            "vllm_ascend.models.deepseek_v41.indexer.dsa_candidate.restore_candidate_indices_inplace",
        ),
        patch(
            "vllm_ascend.models.deepseek_v41.indexer.dsa_topk",
            return_value=selected,
        ),
    ):
        indexer._select_projected_deep_select(
            inputs["query"],
            inputs["weights"],
            inputs["positions"],
            source_cache,
            inputs["metadata"],
            is_candidate_source=False,
            uses_candidate_filter=True,
            candidate_topk_blocks=8,
            candidate_block_size=8,
            candidates=inputs["candidates"],
            candidate_lengths=None,
            topk_lengths=inputs["topk_lengths"],
            indices_output=inputs["indices_output"],
            quantized_query=inputs["q_data"],
            query_scale=inputs["q_scale"],
            runtime=runtime,
        )
    second_metadata.assert_not_called()
    second_lens.assert_not_called()


def test_paged_inputs_ratio2_maps_visible_compressed_length():
    metadata = _metadata(
        num_reqs=1,
        query_start_loc=(0, 4),
        block_table=[[0, 1]],
        max_seq_len=52,
    )
    positions = torch.tensor([48, 49, 50, 51], dtype=torch.int64)

    context_lens, query_indices, block_table, max_context_len = DeepseekV41Indexer._deep_select_paged_inputs(
        metadata, positions, 4, 2
    )

    assert context_lens.flatten().tolist() == [24, 25, 25, 26]
    assert query_indices.tolist() == [0, 0, 0, 0]
    assert block_table.tolist() == [[0, 1], [0, 1], [0, 1], [0, 1]]
    assert max_context_len == 26


def test_project_weights_deep_select_skips_scale_and_fp32_cast():
    indexer = object.__new__(DeepseekV41Indexer)
    indexer.weights_scale = 0.125
    raw = torch.full((2, 4), 8.0, dtype=torch.bfloat16)
    indexer.weights_proj = lambda hidden: (raw,)

    indexer.deep_select = True
    weights = indexer.project_weights(torch.zeros((2, 8)))
    assert weights.dtype == torch.bfloat16
    assert torch.equal(weights, raw)

    indexer.deep_select = False
    weights = indexer.project_weights(torch.zeros((2, 8)))
    assert weights.dtype == torch.float32
    assert torch.equal(weights, torch.full((2, 4), 1.0))
