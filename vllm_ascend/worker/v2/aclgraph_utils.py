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
from collections.abc import Callable, Hashable, Mapping
from contextlib import contextmanager
from typing import Any

import torch
import torch.nn as nn
from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context, set_forward_context
from vllm.logger import logger
from vllm.sequence import IntermediateTensors
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor, ModelCudaGraphManager
from vllm.v1.worker.gpu.input_batch import InputBuffers
from vllm.v1.worker.gpu.model_states.interface import ModelState
from vllm.v1.worker.gpu.pp_utils import PPHandler
from vllm.v1.worker.gpu.ubatch_utils import UBatchRunner
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.attention.attention_c8_mxfp import (
    c8_cascade_attn_enabled,
    c8_cascade_capture_context,
)
from vllm_ascend.compilation.breakable_aclgraph import BreakableACLGraphWrapper
from vllm_ascend.compilation.static_kernel import prepare_static_kernels
from vllm_ascend.compilation.updatable_graph import (
    ContextSource,
    UpdatableGraph,
)
from vllm_ascend.distributed.expert_transfer import expert_offload_utils as expert_offload
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.v2.utils import communicator_switch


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


class AscendGraphManagerMixin:
    vllm_config: VllmConfig
    breakable_cg_runner: BreakableACLGraphWrapper | None

    def _warmup_for_capture(self, forward_fn: Callable[[CUDAGraphMode], None]) -> None:
        if self.vllm_config.attention_config.hisparse_config is not None:
            from vllm_ascend.hisparse.backend import ensure_hisparse_prefetch_streams

            ensure_hisparse_prefetch_streams(self.vllm_config.compilation_config.static_forward_context)
        config = get_ascend_config().ascend_compilation_config
        if not config.enable_static_kernel or config.enable_npugraph_ex:
            forward_fn(CUDAGraphMode.NONE)
            return

        prepare_static_kernels(forward_fn, config)

    def init_breakable_cg_runner(self, model: nn.Module, key_fn: Callable[..., Hashable] | None = None) -> None:
        if self.breakable_cg_runner is None:
            self.breakable_cg_runner = BreakableACLGraphWrapper(model, self.vllm_config, key_fn=key_fn)


class ModelAclGraphManager(AscendGraphManagerMixin, ModelCudaGraphManager):
    """ACL Model Cuda Graph Manager for Ascend NPUs."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        cudagraph_mode: CUDAGraphMode,
        decode_query_lens: Mapping[int, int],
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
            decode_query_lens,
            lora_capture_cases=lora_capture_cases,
            varlen_decode=varlen_decode,
            ubatch_runner=ubatch_runner,
        )
        self.breakable_cg_runner: BreakableACLGraphWrapper | None = None
        self.model_runner = model_runner
        self.update_stream = self.model_runner.update_stream
        expert_offload.prepare_graph_capture(self, super().needs_capture)
        self.recovery_replayed_graphs: set[BatchExecutionDescriptor] | None = None
        self.graphs: dict[BatchExecutionDescriptor, Any]
        self._capture_descs: dict[CUDAGraphMode, list[BatchExecutionDescriptor]]
        # Dedicated C8-MXFP cascade FULL graphs, selected per step via explicit
        # cascade_active flag (self.graphs keeps normal FULL graphs).
        self._cascade_graphs: dict[BatchExecutionDescriptor, Any] = {}
        self._cascade_missing_graph_warned = False
        self._cascade_graph_selected_logged = False

    def run_pw_graph(self, model: nn.Module, model_inputs: dict[str, Any]) -> Any:
        try:
            return super().run_pw_graph(model, model_inputs)
        finally:
            if self.use_breakable_cg:
                metadata = getattr(self.model_runner.model_state, "device_metadata", None)
                if metadata is not None:
                    metadata.finish()

    def _select_full_graph(self, desc: BatchExecutionDescriptor, *, cascade_active: bool) -> Any:
        """Return the cascade or normal FULL graph for this step."""
        if cascade_active:
            graph = self._cascade_graphs.get(desc)
            if graph is not None:
                if not self._cascade_graph_selected_logged:
                    self._cascade_graph_selected_logged = True
                    logger.info("C8 cascade attention: replaying cascade FULL graph for %s", desc)
                return graph
            if not self._cascade_missing_graph_warned:
                self._cascade_missing_graph_warned = True
                logger.warning(
                    "C8 cascade attention requested for %s but no cascade FULL graph was captured; "
                    "falling back to the normal FULL graph.",
                    desc,
                )
        return self.graphs[desc]

    def _fullgraph_output(
        self, desc: BatchExecutionDescriptor
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        if not self.is_last_pp_rank:
            assert self.intermediate_tensors is not None
            return self.intermediate_tensors[: desc.num_tokens]
        assert self.hidden_states is not None
        hidden_states = self.hidden_states[: desc.num_tokens]
        if not self.use_aux_hidden_state_outputs:
            return hidden_states
        return hidden_states, [x[: desc.num_tokens] for x in self.aux_hidden_states]

    def _replay_selected_graph(self, desc: BatchExecutionDescriptor, graph: Any) -> None:
        assert desc.cg_mode == CUDAGraphMode.FULL, f"Expected FULL mode, got {desc.cg_mode}"
        from vllm.model_executor.offloader.base import get_offloader

        get_offloader().sync_prev_onload()
        graph.replay()

    def run_fullgraph(self, desc: BatchExecutionDescriptor) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """Override run_fullgraph to update full graph params in run_fullgraph."""
        num_tokens = desc.num_tokens
        assert self.update_stream is not None
        attn_metadata = self.model_runner.model_state.attn_metadata
        cascade_active = bool(
            isinstance(attn_metadata, dict)
            and any(getattr(md, "use_cascade", False) for md in attn_metadata.values())
        )
        metadata = getattr(self.model_runner.model_state, "device_metadata", None)
        try:
            prepare_engram = getattr(self.model_runner.model_state, "prepare_engram", None)
            has_pending_engram = getattr(self.model_runner.model_state, "has_pending_engram", True)
            if prepare_engram is not None and has_pending_engram:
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
            graph = self._select_full_graph(desc, cascade_active=cascade_active)
            if getattr(graph, "tasks", None):
                result = self._updatable_graph_replay(desc, attn_metadata, graph)
            elif graph is self.graphs.get(desc):
                result = super().run_fullgraph(desc)
            else:
                self._replay_selected_graph(desc, graph)
                result = self._fullgraph_output(desc)
            if self.recovery_replayed_graphs is not None:
                self.recovery_replayed_graphs.add(desc)
            logger.info_once("ACL graph replay is active for the V2 target model (logged once).")
            return result
        finally:
            if metadata is not None:
                metadata.finish_replay()

    def _updatable_graph_replay(
        self,
        desc: BatchExecutionDescriptor,
        attn_metadata: Any,
        graph: Any | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        if graph is None:
            graph = self.graphs[desc]
        assert isinstance(graph, UpdatableGraph)
        resolved_tasks = graph.resolve_tasks(ContextSource(attn_metadata))
        self.update_stream.wait_stream(torch.npu.current_stream())
        if graph is self.graphs.get(desc):
            ret = super().run_fullgraph(desc)
        else:
            self._replay_selected_graph(desc, graph)
            ret = self._fullgraph_output(desc)
        graph.update(self.update_stream, resolved_tasks)
        return ret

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
        """Keep only FULL descriptors that can actually select a cascade graph."""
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
        use_aux_hidden_state_outputs: bool = False,
        lora_capture_hook: Callable[[int, int, int], None] | None = None,
        progress_bar_desc: str = "Capturing CUDA graphs",
        # vLLM #53869 supplies PCP slot mappings during graph capture.
        pcp_manager: Any = None,
        pp_handler: PPHandler | None = None,
    ) -> None:
        """Capture CUDA graphs for model forward pass."""
        metadata = getattr(model_state, "device_metadata", None)
        model = ModelWithContext(model, device_metadata=metadata)
        # vLLM main supplies a handler for layout-aware PP capture.
        capture_kwargs: dict[str, Any] = {} if vllm_version_is("0.35.0") else {"pp_handler": pp_handler}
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
                    use_aux_hidden_state_outputs=use_aux_hidden_state_outputs,
                    lora_capture_hook=lora_capture_hook,
                    progress_bar_desc=progress_bar_desc,
                    **capture_kwargs,
                )
                # Skip secondary cascade capture during bounded profiling sweeps.
                decode_threshold = self._cascade_capture_threshold(attn_groups)
                if decode_threshold is not None and getattr(self, "_max_full_descs_to_capture", None) is None:
                    full_descs = list(self._capture_descs.get(CUDAGraphMode.FULL, ()))
                    full_descs = self._filter_cascade_capture_descs(full_descs, decode_threshold)
                    if full_descs:
                        saved_graphs: dict[BatchExecutionDescriptor, Any] = self.graphs
                        saved_capture_descs = self._capture_descs
                        self.graphs = {}
                        self._capture_descs = {CUDAGraphMode.FULL: full_descs}
                        cascade_result: dict[BatchExecutionDescriptor, Any] = {}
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
                                    use_aux_hidden_state_outputs=use_aux_hidden_state_outputs,
                                    lora_capture_hook=lora_capture_hook,
                                    progress_bar_desc=f"{progress_bar_desc} (cascade)",
                                    **capture_kwargs,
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
            # Breakable PIECEWISE records metadata events before capture.
            # run_pw_graph retires unused producers after the last segment closes.
            if self.device_metadata is not None and (
                forward_context.cudagraph_runtime_mode != CUDAGraphMode.PIECEWISE
                or not BreakableCUDAGraphCapture.is_active()
            ):
                self.device_metadata.finish()

    def get_original_model(self):
        return self.original_model

    def __getattr__(self, name: str):
        # vLLM #57632 moved the draft context-K/V precompute into the
        # capture path, which reaches model methods through this wrapper.
        try:
            return super().__getattr__(name)
        except AttributeError:
            original_model = self._modules.get("original_model")
            if original_model is None:
                raise
            return getattr(original_model, name)


@contextmanager
def model_capture_wrapper(speculator, is_draft_model_prefill):
    """Context manager to override speculator's model for speculator capturing."""
    try:
        speculator.model = ModelWithContext(speculator.model, True, is_draft_model_prefill)
        yield
    finally:
        speculator.model = speculator.model.get_original_model()
