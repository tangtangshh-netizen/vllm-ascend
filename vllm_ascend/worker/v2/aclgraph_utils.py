# Adapt from https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/aclgraph_utils.py
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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
# This file is a part of the vllm-ascend project.
#
from collections.abc import Callable
from contextlib import contextmanager
from functools import partial
from typing import Any

import torch
import torch.nn as nn
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context, set_forward_context
from vllm.logger import logger
from vllm.sequence import IntermediateTensors
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu import cudagraph_utils
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.cp_utils import maybe_prepare_dcp_local_seq_lens
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor, ModelCudaGraphManager
from vllm.v1.worker.gpu.input_batch import InputBuffers
from vllm.v1.worker.gpu.model_states.interface import ModelState
from vllm.v1.worker.gpu.ubatch_utils import UBatchRunner
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.attention.attention_c8_mxfp import (
    c8_cascade_attn_enabled,
    c8_cascade_capture_context,
)
from vllm_ascend.compilation.acl_graph import (
    set_graph_params,
    update_full_graph_params,
)
from vllm_ascend.compilation.breakable_aclgraph import BreakableACLGraphWrapper
from vllm_ascend.compilation.updatable_graph import (
    ContextSource,
    UpdatableGraph,
)
from vllm_ascend.utils import use_updatable_graph
from vllm_ascend.worker.v2.input_batch import AscendInputBatch
from vllm_ascend.worker.v2.utils import communicator_switch


def _prepare_pcp_inputs_to_capture(
    num_reqs: int,
    num_tokens: int,
    model_state: ModelState,
    input_buffers: InputBuffers,
    _block_tables: BlockTables,
    attn_groups: list[list[AttentionGroup]],
    kv_cache_config: KVCacheConfig,
    full_cudagraph: bool,
    max_query_len: int | None = None,
    *,
    pcp_manager: Any,
) -> cudagraph_utils.AttentionState:
    """Build graph inputs with the same PCP-local layout used on replay."""
    # vLLM #53515 passes PCP-local input buffers into graph capture, so the
    # dummy batch must not be partitioned a second time. vLLM #53869
    # supplies capture-only PCP metadata instead. The block tables must
    # retain the same PCP-local backing that runtime prepare_attn updates,
    # because the SFA full graph cannot rebind their captured pointer.
    # The Ascend dummy carries the seq_lens_np/attn_state views consumed
    # by Ascend metadata builders and doubles as the capture-time PCP
    # global batch (is_dummy=True).
    input_batch = AscendInputBatch.make_dummy(  # type: ignore[call-arg]
        num_reqs, num_tokens, input_buffers, max_query_len=max_query_len
    )
    input_block_tables = pcp_manager.get_dummy_block_tables(num_reqs)
    slot_mappings = pcp_manager.get_dummy_slot_mappings(num_tokens)
    slot_mappings_by_layer = cudagraph_utils.build_slot_mappings_by_layer(slot_mappings, kv_cache_config)

    input_batch.dcp_local_seq_lens = maybe_prepare_dcp_local_seq_lens(
        input_buffers.dcp_local_seq_lens,
        input_batch.seq_lens,
        input_batch.num_reqs,
        _block_tables.cp_size,
        _block_tables.cp_rank,
        _block_tables.cp_interleave,
        num_reqs_padded=input_batch.num_reqs_after_padding,
    )

    attn_metadata = model_state.prepare_attn(
        input_batch,
        CUDAGraphMode.NONE,
        input_block_tables,
        slot_mappings,
        attn_groups,
        kv_cache_config,
        for_capture=full_cudagraph,
    )
    return cudagraph_utils.AttentionState(attn_metadata, slot_mappings_by_layer)


def collect_sorted_captured_token_sizes(capture_descs: dict) -> list[int]:
    """Collect the actual per-graph token counts that will be captured.

    With speculative decoding under FULL_DECODE_ONLY, each raw
    ``cudagraph_capture_size`` is rounded up to a multiple of
    ``decode_query_len`` (see ``CudaGraphManager._init_candidates``), so the
    real graph sizes differ from ``compilation_config.cudagraph_capture_sizes``.
    The attention backend keys its per-size graph params (events/handles/...)
    by these rounded token counts, so they must be derived from the actual
    capture descriptors, not the raw config sizes.
    """
    return sorted({desc.num_tokens for descs in capture_descs.values() for desc in descs})


def _get_graph_update_backend(
    attn_groups: list[list[AttentionGroup]],
) -> type[AttentionBackend]:
    for groups in attn_groups:
        for group in groups:
            backend = group.backend
            try:
                impl_cls = backend.get_impl_cls()
            except NotImplementedError:
                # Metadata-only backends such as GDN have no attention impl.
                continue
            if impl_cls is not None:
                return backend
    raise RuntimeError("No executable attention backend is available for full-graph parameter updates.")


class ModelAclGraphManager(ModelCudaGraphManager):
    """ACL Model Cuda Graph Manager for Ascend NPUs."""

    def __init__(  # type: ignore[misc]
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        cudagraph_mode: CUDAGraphMode,
        decode_query_len: int,
        model_runner: Any,
        lora_capture_cases: list[int] | None = None,
        varlen_decode: bool = False,
        ubatch_runner: UBatchRunner | None = None,
    ):
        # vLLM main (#51700) passes the microbatch runner into the graph
        # manager.
        super().__init__(
            vllm_config,
            device,
            cudagraph_mode,
            decode_query_len,
            lora_capture_cases=lora_capture_cases,
            varlen_decode=varlen_decode,
            ubatch_runner=ubatch_runner,
        )
        self.breakable_cg_runner: BreakableACLGraphWrapper | None = None
        self.model_runner = model_runner
        self.update_stream = self.model_runner.update_stream
        self.capture_sizes = collect_sorted_captured_token_sizes(self._capture_descs)
        # Cascade FULL graphs (captured only when C8 cascade attention is
        # enabled) are stored separately and selected per step from the
        # active attention metadata. ``self.graphs`` keeps only normal graphs.
        self._cascade_graphs: dict[Any, Any] = {}
        self._cascade_graph_active = False
        self._cascade_missing_graph_warned = False
        self._cascade_graph_selected_logged = False
        if super().needs_capture():
            set_graph_params(self.capture_sizes)

    def init_breakable_cg_runner(self, model: nn.Module) -> None:
        if self.breakable_cg_runner is None:
            self.breakable_cg_runner = BreakableACLGraphWrapper(model, self.vllm_config)

    def _select_full_graph(self, desc: BatchExecutionDescriptor):
        """Return the cascade or normal FULL graph for this step."""
        if self._cascade_graph_active:
            graph = self._cascade_graphs.get(desc)
            if graph is not None:
                if not self._cascade_graph_selected_logged:
                    self._cascade_graph_selected_logged = True
                    logger.info(
                        "C8 cascade attention: replaying cascade FULL graph for %s",
                        desc,
                    )
                return graph
            if not self._cascade_missing_graph_warned:
                self._cascade_missing_graph_warned = True
                logger.warning(
                    "C8 cascade attention requested for %s but no cascade FULL graph was captured; "
                    "falling back to the normal FULL graph.",
                    desc,
                )
        return self.graphs[desc]

    def _fullgraph_output(self, desc: BatchExecutionDescriptor):
        if not self.is_last_pp_rank:
            assert self.intermediate_tensors is not None
            return self.intermediate_tensors[: desc.num_tokens]
        assert self.hidden_states is not None
        hidden_states = self.hidden_states[: desc.num_tokens]
        if not self.use_aux_hidden_state_outputs:
            return hidden_states
        return hidden_states, [x[: desc.num_tokens] for x in self.aux_hidden_states]

    def _replay_full_graph(self, desc: BatchExecutionDescriptor, graph=None) -> None:
        assert desc.cg_mode == CUDAGraphMode.FULL, (
            f"Expected FULL mode, got {desc.cg_mode}"
        )
        if graph is None:
            graph = self._select_full_graph(desc)
        # Sync offloader before replay - needed when transitioning from
        # eager/piecewise to full cudagraph (e.g., prefill -> decode).
        from vllm.model_executor.offloader.base import get_offloader

        get_offloader().sync_prev_onload()
        graph.replay()

    def run_fullgraph(self, desc: BatchExecutionDescriptor) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """Override run_fullgraph to update full graph params in run_fullgraph."""
        num_tokens = desc.num_tokens
        assert self.update_stream is not None
        with set_current_vllm_config(self.vllm_config):
            attn_backend = _get_graph_update_backend(self.model_runner.attn_groups)
        attn_metadata = self.model_runner.model_state.attn_metadata
        self._cascade_graph_active = bool(
            isinstance(attn_metadata, dict)
            and any(getattr(md, "use_cascade", False) for md in attn_metadata.values())
        )

        metadata = getattr(self.model_runner.model_state, "device_metadata", None)
        try:
            prepare_engram = getattr(self.model_runner.model_state, "prepare_engram", None)
            if prepare_engram is not None:
                # Match FULL replay's DP padding before lookup consumes it.
                with (
                    set_current_vllm_config(self.vllm_config),
                    set_forward_context(
                        attn_metadata,
                        self.vllm_config,
                        num_tokens=num_tokens,
                        cudagraph_runtime_mode=desc.cg_mode,
                        num_tokens_across_dp=torch.full([self.model_runner.dp_size], num_tokens),
                        batch_descriptor=None,
                        slot_mapping=None,
                    ),
                ):
                    prepare_engram()
            if use_updatable_graph(attn_backend):
                return self._updatable_graph_replay(desc, attn_metadata)
            else:
                # This will be removed once the refactoring is fully complete.
                return self._graph_relay(attn_backend, desc, num_tokens, attn_metadata)
        finally:
            if metadata is not None:
                metadata.finish_replay()

    def _graph_relay(self, attn_backend, desc, num_tokens, attn_metadata):
        self.update_stream.wait_stream(torch.npu.current_stream())
        self._replay_full_graph(desc)

        # refer to vllm.v1.worker.gpu.dp_utils.sync_cudagraph_and_dp_padding to
        # calculate num_tokens_across_dp.
        num_tokens_across_dp = torch.full([self.model_runner.dp_size], num_tokens)
        # sfa_v1.py:AscendSFABackend.get_impl_cls reaches
        # sfa_cp.py:resolve_sfa_impl, whose SFA CP selector reads the current
        # ModelConfig. Publish the target config because set_forward_context()
        # does not update it.
        # TODO: Remove this explicit current-config scope once ACL graph replay
        # passes VllmConfig directly through the graph-update interfaces.
        with (
            set_current_vllm_config(self.vllm_config),
            set_forward_context(
                attn_metadata,
                self.vllm_config,
                num_tokens=num_tokens,
                cudagraph_runtime_mode=desc.cg_mode,
                num_tokens_across_dp=num_tokens_across_dp,
                batch_descriptor=None,  # Full graph model don't need batch_descriptor
                slot_mapping=None,
            ),
        ):
            forward_context = get_forward_context()
            update_full_graph_params(
                # FIXME(Ronald1995): support hybrid attn backend
                attn_backend,
                self.update_stream,
                forward_context,
                num_tokens,
                self.vllm_config,
                self.model_runner.speculative_config,
            )
        logger.info_once("ACL graph replay is active for the V2 target model (logged once).")
        return self._fullgraph_output(desc)

    def _updatable_graph_replay(self, desc, attn_metadata):
        graph = self._select_full_graph(desc)
        assert isinstance(graph, UpdatableGraph)
        resolved_tasks = graph.resolve_tasks(ContextSource(attn_metadata))
        self.update_stream.wait_stream(torch.npu.current_stream())
        self._replay_full_graph(desc, graph)
        graph.update(self.update_stream, resolved_tasks)
        return self._fullgraph_output(desc)

    def _cascade_capture_threshold(self, attn_groups: list[list[AttentionGroup]]) -> int | None:
        if not c8_cascade_attn_enabled():
            return None
        if not getattr(self.vllm_config.cache_config, "enable_prefix_caching", False):
            return None
        thresholds: list[int] = []
        for groups in attn_groups:
            for group in groups:
                try:
                    builder = group.get_metadata_builder(0)
                except Exception:
                    continue
                if getattr(builder, "supports_cascade_full_graph", False):
                    threshold = getattr(builder, "decode_threshold", None)
                    if isinstance(threshold, int) and threshold > 0:
                        thresholds.append(threshold)
        return min(thresholds) if thresholds else None

    @staticmethod
    def _filter_cascade_capture_descs(
        descs: list[BatchExecutionDescriptor],
        decode_threshold: int,
    ) -> list[BatchExecutionDescriptor]:
        """Keep only FULL descriptors that can actually select a cascade graph.

        Capture-time metadata has one query token per dummy request unless the
        descriptor rounds tokens across requests; its max query length is
        therefore ceil(desc.num_tokens / desc.num_reqs). Skipping ineligible
        descriptors avoids storing duplicate normal-structure graphs.
        """
        eligible: list[BatchExecutionDescriptor] = []
        for desc in descs:
            num_reqs = desc.num_reqs
            if num_reqs is None or int(num_reqs) < 2:
                continue
            max_query_len = (int(desc.num_tokens) + int(num_reqs) - 1) // int(num_reqs)
            if max_query_len <= decode_threshold:
                eligible.append(desc)
        return eligible

    def capture(
        self,
        model: nn.Module,
        model_state: ModelState,
        input_buffers: InputBuffers,
        intermediate_tensors: IntermediateTensors | None,
        block_tables: BlockTables,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        has_lora: bool = False,
        use_aux_hidden_state_outputs: bool = False,
        lora_capture_hook: Callable[[int, int, int], None] | None = None,
        progress_bar_desc: str = "Capturing CUDA graphs",
        # vLLM #53869 supplies PCP slot mappings during graph capture.
        pcp_manager: Any = None,
    ) -> None:
        """Capture CUDA graphs for model forward pass."""
        metadata = getattr(model_state, "device_metadata", None)
        model = ModelWithContext(model, device_metadata=metadata)
        pcp_manager = getattr(self.model_runner, "pcp_manager", None)
        if pcp_manager is not None:
            cudagraph_utils.prepare_inputs_to_capture = partial(
                _prepare_pcp_inputs_to_capture,
                pcp_manager=pcp_manager,
            )
        try:
            with communicator_switch():
                result = super().capture(
                    model,
                    model_state,
                    input_buffers,
                    intermediate_tensors,
                    block_tables,
                    attn_groups,
                    kv_cache_config,
                    pcp_manager=pcp_manager,
                    has_lora=has_lora,
                    use_aux_hidden_state_outputs=use_aux_hidden_state_outputs,
                    lora_capture_hook=lora_capture_hook,
                    progress_bar_desc=progress_bar_desc,
                )
                # Capture one cascade-structured FULL graph per decode
                # descriptor. Runtime selects it whenever the step metadata
                # has use_cascade=True; non-cascade steps use the normal
                # graph above. The cascade graph starts with prefix_len=0
                # (suffix-only masked fallback) and reads the builder's
                # persistent shared-prefix length refreshed every step.
                decode_threshold = self._cascade_capture_threshold(attn_groups)
                if decode_threshold is not None:
                    full_descs = list(self._capture_descs.get(CUDAGraphMode.FULL, ()))
                    if self._max_full_descs_to_capture is not None:
                        full_descs = full_descs[: self._max_full_descs_to_capture]
                    full_descs = self._filter_cascade_capture_descs(full_descs, decode_threshold)
                    if full_descs:
                        saved_graphs = self.graphs
                        saved_capture_descs = self._capture_descs
                        self.graphs = {}
                        self._capture_descs = {CUDAGraphMode.FULL: full_descs}
                        cascade_result: dict[Any, Any] = {}
                        try:
                            with c8_cascade_capture_context():
                                super().capture(
                                    model,
                                    model_state,
                                    input_buffers,
                                    intermediate_tensors,
                                    block_tables,
                                    attn_groups,
                                    kv_cache_config,
                                    pcp_manager=pcp_manager,
                                    has_lora=has_lora,
                                    use_aux_hidden_state_outputs=use_aux_hidden_state_outputs,
                                    lora_capture_hook=lora_capture_hook,
                                    progress_bar_desc=f"{progress_bar_desc} (cascade)",
                                )
                            cascade_result = self.graphs
                        finally:
                            self._capture_descs = saved_capture_descs
                            self.graphs = saved_graphs
                        if cascade_result:
                            self._cascade_graphs = cascade_result
                            logger.info_once(
                                "C8 cascade attention: captured %d cascade FULL graphs",
                                len(cascade_result),
                            )
                return result
        finally:
            # Input preparation can fail before ModelWithContext.forward runs.
            if metadata is not None:
                metadata.finish()


class ModelWithContext(nn.Module):
    """Define a wrapper model to inject forward context.
    so we can inherit vllm's CudaGraphManager._capture_full_graph.
    """

    def __init__(self, original_model, is_draft_model=False, is_draft_model_prefill=False, device_metadata=None):
        super().__init__()
        self.original_model = original_model
        self.is_draft_model = is_draft_model
        self.is_draft_model_prefill = is_draft_model_prefill
        self.device_metadata = device_metadata

    def forward(self, *args, **kwargs):
        forward_context = get_forward_context()
        # In warmup phase, capturing=False by default.
        # when capturing, we need to set capturing=True in forward context.
        _EXTRA_CTX.capturing = (
            torch.npu.is_current_stream_capturing()
            and forward_context.cudagraph_runtime_mode != CUDAGraphMode.PIECEWISE
        )
        if self.is_draft_model:
            _EXTRA_CTX.is_draft_model = True
        if self.is_draft_model_prefill:
            _EXTRA_CTX.is_draft_model_prefill = True

        try:
            if self.device_metadata is not None:
                self.device_metadata.begin_forward()
            return self.original_model(*args, **kwargs)
        finally:
            # Warmup and actual capture receive separate prepare_attn calls.
            # Retire each submission, including unused producers, after its
            # consumers; do not wait for metadata at graph entry.
            if self.device_metadata is not None:
                self.device_metadata.finish()

    def get_original_model(self):
        return self.original_model

    def compute_logits(self, hidden_states: torch.Tensor):
        # draft model has `compute_logits`, which is not in ModelWithContext
        return self.original_model.compute_logits(hidden_states)

    def compute_draft_logits(self, hidden_states: torch.Tensor):
        return self.original_model.compute_draft_logits(hidden_states)

    def markov_embed(self, token_ids: torch.Tensor):
        return self.original_model.markov_embed(token_ids)

    def markov_bias(self, markov_embed: torch.Tensor):
        return self.original_model.markov_bias(markov_embed)

    def map_draft_to_target(self, draft_ids: torch.Tensor):
        return self.original_model.map_draft_to_target(draft_ids)

    def embed_input_ids(self, *args, **kwargs):
        return self.original_model.embed_input_ids(*args, **kwargs)

    def compute_confidence(self, head_hidden: torch.Tensor, markov_embed: torch.Tensor):
        return self.original_model.compute_confidence(head_hidden, markov_embed)


@contextmanager
def model_capture_wrapper(speculator, is_draft_model_prefill):
    """Context manager to override speculator's model for speculator capturing."""
    try:
        speculator.model = ModelWithContext(speculator.model, True, is_draft_model_prefill)
        yield
    finally:
        speculator.model = speculator.model.get_original_model()
