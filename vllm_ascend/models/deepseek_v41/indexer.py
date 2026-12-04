# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""V4.1 index projections, quantized QLI and cross-layer candidate selection."""

from collections.abc import Callable
from typing import cast

import torch
import torch_npu
from torch import nn
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear

from vllm_ascend.attention.dsa_v41 import (
    DeepseekV41CacheLayer,
    scatter_cache_sk,
)
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.models.deepseek_v41.cache_config import (
    make_folded_index_cache_spec,
    make_index_cache_spec,
    uses_a5_packed_cache,
    uses_deep_select,
)
from vllm_ascend.ops import dsa_candidate, dsa_deepgemm
from vllm_ascend.ops.deep_select import dsa_topk, pad_logits_for_topk
from vllm_ascend.ops.triton.fold_indexer_cache import fold_indexer_cache_rows
from vllm_ascend.ops.triton.prepare_indexer_indices import (
    prepare_indexer_indices,
    register_indexer_warmup,
)
from vllm_ascend.ops.triton.quantize_indexer_query import (
    _QUANTIZE_INDEXER_QUERY_KERNEL,
    quantize_indexer_query,
)
from vllm_ascend.ops.triton.quantize_mxfp4_indexer import quantize_mxfp4_indexer
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ
from vllm_ascend.worker.device_metadata import (
    DeviceMetadataStage,
    wait_for_device_metadata,
)

_QW_FLASH_SHAPE = (5120, 1280, 32, 128, 64)


class DeepseekV41Indexer(nn.Module):
    """Small side attention that selects compressed KV positions.

    All index heads are replicated on each TP rank for the correctness path,
    so every rank produces identical sparse indices without an all-reduce.
    """

    def __init__(
        self,
        config,
        owns_k,
        vllm_config,
        prefix,
        compress_ratio,
        quant_config=None,
        is_candidate_source=False,
        *,
        main_q_projection,
    ):
        super().__init__()
        self.owns_k = owns_k
        self.packed_cache_ops = DeviceOperator.get_dsv41_packed_cache_ops()
        self.deep_select = uses_deep_select(vllm_config)
        self.compress_ratio = compress_ratio
        self.n_heads = int(config.index_n_heads)
        self.width = int(config.index_head_dim)
        self.rope_width = int(config.qk_rope_head_dim)
        self.index_topk = int(config.index_topk)
        # Declarative JIT warmup for both indexer kernels; the model runner
        # holds the registry window open during model construction.
        register_indexer_warmup(self.index_topk, compress_ratio, vllm_config)
        _QUANTIZE_INDEXER_QUERY_KERNEL.register_warmup(vllm_config)
        self.softmax_scale = self.width**-0.5
        self.weights_scale = self.softmax_scale * self.n_heads**-0.5
        self.wq_b = ReplicatedLinear(
            config.q_lora_rank,
            self.n_heads * self.width,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.wq_b",
            return_bias=False,
        )
        self.weights_proj = ReplicatedLinear(
            config.hidden_size,
            self.n_heads,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.weights_proj",
            return_bias=False,
        )
        self.fused_prologue_qw = None
        shape = (config.hidden_size, config.q_lora_rank, self.n_heads, self.width, self.rope_width)
        # The QW kernel is specialized for this Flash shape. Other shapes use the standard indexer projections.
        if (
            self.packed_cache_ops is not None
            and shape == _QW_FLASH_SHAPE
            and self.weights_proj.weight.dtype == torch.bfloat16
            and main_q_projection.can_share_mxfp8_input(self.wq_b, group_size=32)
        ):
            from ops.indexer_prologue_qw_vllm import indexer_prologue_qw  # type: ignore[import-not-found]

            self.fused_prologue_qw = indexer_prologue_qw
        if owns_k:
            self.wk = nn.Linear(
                config.head_dim,
                self.width,
                bias=False,
                dtype=torch.bfloat16,
            )
            self.k_norm = RMSNorm(self.width, eps=config.rms_norm_eps, dtype=torch.bfloat16)
            self.k_cache = DeepseekV41CacheLayer(
                vllm_config,
                f"{prefix}.k_cache",
                make_index_cache_spec(
                    block_size=vllm_config.cache_config.block_size,
                    head_size=self.width,
                    compress_ratio=compress_ratio,
                ),
            )
            self.k_cache_folded = (
                DeepseekV41CacheLayer(
                    vllm_config,
                    f"{prefix}.k_cache_folded",
                    make_folded_index_cache_spec(block_size=vllm_config.cache_config.block_size),
                )
                if is_candidate_source and uses_a5_packed_cache() and not self.deep_select
                else None
            )

    def process_weights_after_loading(self):
        if self.fused_prologue_qw is None:
            return
        weight = self.wq_b.weight
        scale = self.wq_b.weight_scale
        # The MXFP8 linear method puts K first. QW needs output channels first
        # for both tensors, including when finalization runs again after a reload.
        if scale.shape[0] != self.n_heads * self.width:
            weight.data = torch_npu.npu_format_cast(weight.data.T, ACL_FORMAT_FRACTAL_NZ)
            scale.data = scale.data.transpose(0, 1)
        head_weight = self.weights_proj.weight
        head_weight.data = torch_npu.npu_format_cast(head_weight.data, ACL_FORMAT_FRACTAL_NZ)

    @staticmethod
    def _output(linear, value):
        output = linear(value)
        return output[0] if isinstance(output, tuple) else output

    def update_keys(self, latent, slots, cos, sin):
        """Publish source-owned index K before latent is RoPE'd as long KV."""
        if not self.owns_k or latent.shape[0] == 0:
            return
        key = self.k_norm(self.wk(latent)).view(-1, 1, self.width)
        DeviceOperator.apply_partial_rotary_inplace(key, cos, sin, start=self.width - self.rope_width, end=self.width)
        key = key.squeeze(1)
        k_cache, scale_cache = self.k_cache.kv_cache
        if self.packed_cache_ops is not None:
            self.packed_cache_ops.write_index_cache((k_cache, scale_cache), slots, key)
            if self.k_cache_folded is not None:
                fold_indexer_cache_rows((k_cache, scale_cache), self.k_cache_folded.kv_cache, slots)
            return
        quantized, scale = torch_npu.npu_dynamic_quant(key, dst_type=torch.int8)
        scatter_cache_sk(k_cache, slots, quantized)
        scatter_cache_sk(
            scale_cache,
            slots,
            scale.unsqueeze(-1).to(torch.float16),
        )

    def select(
        self,
        hidden_states,
        qr,
        positions,
        cos,
        sin,
        source_cache,
        source_metadata,
        *,
        is_candidate_source,
        uses_candidate_filter,
        candidate_topk_blocks,
        candidate_block_size,
        candidates,
        candidate_lengths=None,
        topk_lengths=None,
        indices_output=None,
    ):
        """Score index K, optionally filter blocks, then return position TopK."""
        query = self.project_query(qr)
        self.apply_query_rope(query, cos, sin)
        weights = self.project_weights(hidden_states)

        return self.select_projected(
            query,
            weights,
            positions,
            source_cache,
            source_metadata,
            is_candidate_source=is_candidate_source,
            uses_candidate_filter=uses_candidate_filter,
            candidate_topk_blocks=candidate_topk_blocks,
            candidate_block_size=candidate_block_size,
            candidates=candidates,
            candidate_lengths=candidate_lengths,
            topk_lengths=topk_lengths,
            indices_output=indices_output,
        )

    def project_query(self, qr):
        return self._output(self.wq_b, qr).unflatten(-1, (self.n_heads, self.width))

    def project_fused(self, hidden_states, quantized_qr, qr_scale, cos, sin):
        """Reuse the main Q projection's MXFP8 inputs, with no second quantize."""
        prologue = cast(Callable[..., tuple[torch.Tensor, ...]], self.fused_prologue_qw)
        return prologue(
            hidden_states,
            quantized_qr,
            self.wq_b.weight.data,
            self.weights_proj.weight.data,
            qr_scale,
            self.wq_b.weight_scale.data,
            sin.view(-1, self.rope_width),
            cos.view(-1, self.rope_width),
            softmax_scale=self.weights_scale,
        )

    def apply_query_rope(self, query, cos, sin):
        DeviceOperator.apply_partial_rotary_inplace(query, cos, sin, start=self.width - self.rope_width, end=self.width)

    def project_weights(self, hidden_states):
        weights = self._output(self.weights_proj, hidden_states)
        if self.deep_select:
            # Top-k only needs the ordering; a positive constant scale would not
            # change it, so skip the fp32 cast and multiply.
            return weights.to(torch.bfloat16)
        return weights.float() * self.weights_scale

    def quantize_query(self, query):
        if self.packed_cache_ops is not None:
            return quantize_mxfp4_indexer(query)
        return quantize_indexer_query(query)

    @staticmethod
    def _deep_select_paged_inputs(source_metadata, positions, rows, compress_ratio):
        """Build per-token paged-MQA bounds, request ids and block tables."""
        num_reqs = int(source_metadata.num_reqs)
        query_start_loc = source_metadata.query_start_loc[: num_reqs + 1]
        counts = (query_start_loc[1:] - query_start_loc[:-1]).to(torch.int64)
        query_indices = torch.repeat_interleave(
            torch.arange(num_reqs, dtype=torch.int32, device=positions.device),
            counts,
            output_size=rows,
        )
        block_table = source_metadata.block_table[:num_reqs][query_indices.long()]
        context_lens = ((positions[:rows].to(torch.int32) + 1) // compress_ratio).unsqueeze(1)
        max_context_len = max(1, (int(source_metadata.max_seq_len) + compress_ratio - 1) // compress_ratio)
        return context_lens, query_indices, block_table, max_context_len

    def _deep_select_candidate_consumer(
        self,
        positions,
        rows,
        source_cache,
        context_lens,
        query_indices,
        block_table,
        q_data,
        q_scale,
        weights,
        candidates,
        candidate_topk_blocks,
        candidate_block_size,
        topk_lengths,
        indices_output,
        runtime,
    ):
        """Sparse top-k inside the candidate group published by the source."""
        candidate_blocks = runtime.get_candidate_blocks()
        if candidate_blocks is None:
            # A consumer-only PP stage receives the group through the shared
            # candidate buffer instead of a local source layer.
            candidate_blocks = candidates[:, 0]
        candidate_blocks = candidate_blocks[:rows]
        if candidate_blocks.shape[1] != candidate_topk_blocks:
            raise ValueError(
                f"candidate width mismatch: expected {candidate_topk_blocks}, got {candidate_blocks.shape[1]}"
            )
        page_kv = source_cache[0].shape[1]
        if page_kv % candidate_block_size:
            raise ValueError("candidate blocks must not cross index cache pages")
        schedule_key = (
            "paged",
            self.compress_ratio,
            page_kv,
            candidate_block_size,
            candidate_topk_blocks,
            q_data.dtype,
        )
        schedule = runtime.get_sparse_schedule(schedule_key)
        if schedule is None:
            schedule = dsa_deepgemm.paged_sparse_mqa_logits_metadata(
                context_lens,
                block_table,
                query_indices,
                page_kv,
                candidate_blocks,
                q_data.dtype,
                candidate_block_size,
            )
            runtime.set_sparse_schedule(schedule_key, schedule)
        compact_lens = runtime.get_candidate_compact_lens()
        if compact_lens is None:
            compact_lens = dsa_candidate.get_candidate_compact_lens(
                candidate_blocks, context_lens.squeeze(1), candidate_block_size
            )
            runtime.set_candidate_compact_lens(compact_lens)
        compact_lens = compact_lens[:rows]
        kv_cache = dsa_deepgemm.fused_paged_index_cache_view(source_cache[0], source_cache[1])
        logits = dsa_deepgemm.paged_sparse_mqa_logits(
            q_data,
            q_scale,
            kv_cache,
            weights,
            schedule,
            candidate_topk_blocks,
            candidate_block_size,
        )
        selected = dsa_topk(logits, self.index_topk, compact_lens, output_idx=indices_output)
        dsa_candidate.restore_candidate_indices_inplace(selected, candidate_blocks, candidate_block_size)
        # DeepSelect returns ascending indices inside the exact compact prefix and
        # fills the rest with -1, so filtering/sorting in prepare is redundant.
        if topk_lengths is not None:
            topk_lengths.copy_(compact_lens.clamp_max(self.index_topk).unsqueeze(1))
        return selected, candidates

    def _select_projected_deep_select(
        self,
        query,
        weights,
        positions,
        source_cache,
        source_metadata,
        *,
        is_candidate_source,
        uses_candidate_filter,
        candidate_topk_blocks,
        candidate_block_size,
        candidates,
        candidate_lengths,
        topk_lengths,
        indices_output,
        quantized_query,
        query_scale,
        runtime,
    ):
        """DeepGEMM MQA logits + DeepSelect for dense and candidate layers."""
        rows = query.shape[0]
        if quantized_query is None:
            quantized_query, query_scale = self.quantize_query(query)

        context_lens, query_indices, block_table, max_context_len = self._deep_select_paged_inputs(
            source_metadata, positions, rows, self.compress_ratio
        )
        q_data, q_scale = dsa_deepgemm.prepare_paged_query(quantized_query, query_scale)
        weights_bf16 = weights.to(torch.bfloat16).contiguous()
        if uses_candidate_filter:
            return self._deep_select_candidate_consumer(
                positions,
                rows,
                source_cache,
                context_lens,
                query_indices,
                block_table,
                q_data,
                q_scale,
                weights_bf16,
                candidates,
                candidate_topk_blocks,
                candidate_block_size,
                topk_lengths,
                indices_output,
                runtime,
            )

        kv_cache = dsa_deepgemm.fused_paged_index_cache_view(source_cache[0], source_cache[1])
        schedule = runtime.get_dense_schedule(self.compress_ratio)
        if schedule is None:
            schedule = dsa_deepgemm.paged_mqa_logits_metadata(context_lens, self.n_heads, query_indices)
            runtime.set_dense_schedule(self.compress_ratio, schedule)
        logits = dsa_deepgemm.paged_mqa_logits(
            q_data,
            q_scale,
            kv_cache,
            weights_bf16,
            context_lens,
            block_table,
            schedule,
            max_context_len,
            query_indices,
        )
        candidate_out = candidates
        if is_candidate_source:
            block_scores, valid_blocks = dsa_candidate.candidate_block_max(
                logits,
                context_lens.squeeze(1),
                candidate_block_size,
                min_blocks=candidate_topk_blocks,
            )
            candidate_view = candidates[:, 0]
            dsa_topk(block_scores, candidate_topk_blocks, valid_blocks, output_idx=candidate_view)
            if candidate_lengths is not None:
                candidate_lengths.copy_(valid_blocks.clamp_max(candidate_topk_blocks).unsqueeze(1))
            runtime.begin_candidate_group(candidate_view)
        token_logits = logits
        if max_context_len < self.index_topk:
            token_logits = pad_logits_for_topk(logits, self.index_topk)
        selected = dsa_topk(token_logits, self.index_topk, context_lens.squeeze(1), output_idx=indices_output)
        # end is the exact visible compressed length and sorted_index=True keeps
        # the output ascending, so no extra filter/sort pass is needed.
        if topk_lengths is not None:
            topk_lengths.copy_(context_lens.clamp_max(self.index_topk))
        return selected, candidate_out

    def select_projected(
        self,
        query,
        weights,
        positions,
        source_cache,
        source_metadata,
        *,
        is_candidate_source,
        uses_candidate_filter,
        candidate_topk_blocks,
        candidate_block_size,
        candidates,
        candidate_lengths=None,
        topk_lengths=None,
        indices_output=None,
        quantized_query=None,
        query_scale=None,
        runtime=None,
    ):
        """Run QLI V2 on paged INT8 K; candidates are block IDs, not positions.

        Source and consumer share [tokens, 1, candidate_topk_blocks] INT32
        block IDs only within this forward. Query quantization and position
        ordering stay outside the native QLI/candidate operator.
        """
        candidate_shape = (query.shape[0], 1, candidate_topk_blocks)
        topk = self.index_topk
        if query.shape[0] == 0:
            selected = (
                torch.full((0, topk), -1, dtype=torch.int32, device=query.device)
                if indices_output is None
                else indices_output
            )
            if is_candidate_source:
                candidates = torch.full(candidate_shape, -1, dtype=torch.int32, device=query.device)
            return selected, candidates
        if source_metadata.max_cache_seq_len == 0:
            if indices_output is not None:
                indices_output.fill_(-1)
            if topk_lengths is not None:
                topk_lengths.zero_()
            if is_candidate_source and candidate_lengths is not None:
                candidate_lengths.zero_()
            selected = (
                torch.full((query.shape[0], 0), -1, dtype=torch.int32, device=query.device)
                if indices_output is None
                else indices_output
            )
            if is_candidate_source:
                candidates = torch.full(candidate_shape, -1, dtype=torch.int32, device=query.device)
            return selected, candidates

        if self.deep_select:
            if runtime is None:
                raise RuntimeError("DeepSelect DSA path requires the shared DSA runtime cache")
            return self._select_projected_deep_select(
                query,
                weights,
                positions,
                source_cache,
                source_metadata,
                is_candidate_source=is_candidate_source,
                uses_candidate_filter=uses_candidate_filter,
                candidate_topk_blocks=candidate_topk_blocks,
                candidate_block_size=candidate_block_size,
                candidates=candidates,
                candidate_lengths=candidate_lengths,
                topk_lengths=topk_lengths,
                indices_output=indices_output,
                quantized_query=quantized_query,
                query_scale=query_scale,
                runtime=runtime,
            )

        if self.packed_cache_ops is not None:
            return self.packed_cache_ops.run_a5_indexer(
                query,
                weights,
                positions,
                source_cache,
                source_metadata,
                topk=topk,
                compress_ratio=self.compress_ratio,
                is_candidate_source=is_candidate_source,
                uses_candidate_filter=uses_candidate_filter,
                candidate_topk_blocks=candidate_topk_blocks,
                candidate_block_size=candidate_block_size,
                candidates=candidates,
                candidate_lengths=candidate_lengths,
                topk_lengths=topk_lengths,
                indices_output=indices_output,
                quantized_query=quantized_query,
                query_scale=query_scale,
            )

        if quantized_query is None:
            quantized_query, query_scale = self.quantize_query(query)
        weights = weights.to(torch.float16)
        key, key_scale = source_cache
        key_scale = key_scale.squeeze(-1)  # Preserve the Hybrid cache page stride.
        cu_seqlens_q = source_metadata.query_start_loc
        seqused_k = source_metadata.cache_seq_lens
        residual = source_metadata.cmp_residual
        common = dict(
            cu_seqlens_q=cu_seqlens_q,
            seqused_k=seqused_k,
            cmp_residual_k=residual,
            max_seqlen_q=source_metadata.max_query_len,
            layout_q="TND",
            layout_k="PA_BBND",
            mask_mode=3,
            cmp_ratio=self.compress_ratio,
        )
        # Sequence metadata may be staged on another stream. Candidate lengths
        # are produced by the source in this forward and must be consumed on the
        # current stream, including during ACL graph capture/replay.
        op_metadata = source_metadata.qli_metadata
        wait_for_device_metadata(DeviceMetadataStage.INDEXER, id(op_metadata))
        mode = 1 if is_candidate_source else 2 if uses_candidate_filter else 3
        candidate_block_length = candidate_lengths if uses_candidate_filter else None
        if uses_candidate_filter:
            if candidate_block_length is None:
                raise ValueError("A3 QSLI consumer requires source candidate lengths")
            op_metadata = torch.ops._C_ascend.npu_quant_sparse_lightning_indexer_metadata(
                quantized_query.shape[1],
                key.shape[2],
                quantized_query.shape[2],
                topk,
                2,
                candidate_block_length=candidate_block_length,
                batch_size=seqused_k.numel(),
                max_seqlen_k=source_metadata.max_cache_seq_len,
                **common,
            )
        selected, _, candidate_out, candidate_len = torch.ops._C_ascend.npu_quant_lightning_indexer_v3(
            quantized_query,
            key,
            weights,
            query_scale,
            key_scale,
            topk,
            2,
            block_table=source_metadata.block_table,
            metadata=op_metadata,
            candidate_topk_index=candidates if uses_candidate_filter else None,
            candidate_block_length=candidate_block_length,
            candidate_mode=mode,
            candidate_topk_blocks=candidate_topk_blocks,
            candidate_block_size=candidate_block_size,
            **common,
        )
        if is_candidate_source and candidate_lengths is not None:
            candidate_lengths.copy_(candidate_len)
        selected = prepare_indexer_indices(
            selected.squeeze(1),
            positions,
            self.compress_ratio,
            indices_output=indices_output,
            lengths_output=topk_lengths,
        )
        return selected, candidate_out if is_candidate_source else candidates
