# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-forward runtime cache for the optional DeepSelect DSA indexer.

The fused QLI path does not use this cache. The DeepGEMM + DeepSelect path
builds several values on the first index-source layer of a forward and reuses
them on the remaining layers and candidate consumers: DeepGEMM schedule
metadata, candidate compact lengths, and the gathered prefill index KV.
Keeping them here mirrors the cross-layer runtime of the reference
implementation and keeps repeated metadata construction out of the hot path.

All entries are per-forward: :meth:`reset` runs at the start of every model
forward. The cache stores host-side references only; it never owns or mutates
tensor storage, so clearing it does not invalidate ACL Graph buffers.
"""

from __future__ import annotations

from collections.abc import Hashable

import torch


class DeepseekV41DSARuntime:
    """Host-side, per-forward cache shared by V4.1 indexer layers.

    Not thread-safe: one model forward runs on one worker thread.
    """

    def __init__(self) -> None:
        self.dense_schedules: dict[str, torch.Tensor] = {}
        self.sparse_schedules: dict[tuple[Hashable, ...], torch.Tensor] = {}
        self.candidate_blocks: torch.Tensor | None = None
        self.candidate_compact_lens: torch.Tensor | None = None
        self.loaded_prefill_index_kv: tuple[torch.Tensor, torch.Tensor] | None = None

    def reset(self) -> None:
        """Drop every per-forward entry without touching tensor storage."""
        self.dense_schedules.clear()
        self.sparse_schedules.clear()
        self.candidate_blocks = None
        self.candidate_compact_lens = None
        self.loaded_prefill_index_kv = None

    def get_dense_schedule(self, ratio: str | int) -> torch.Tensor | None:
        """Return the dense paged-MQA schedule cached for one compress ratio."""
        return self.dense_schedules.get(str(ratio))

    def set_dense_schedule(self, ratio: str | int, schedule: torch.Tensor) -> None:
        """Cache a dense paged-MQA schedule for one compress ratio."""
        self.dense_schedules[str(ratio)] = schedule

    def get_sparse_schedule(self, key: tuple[Hashable, ...]) -> torch.Tensor | None:
        """Return a sparse MQA schedule keyed by its batch/layout signature."""
        return self.sparse_schedules.get(key)

    def set_sparse_schedule(self, key: tuple[Hashable, ...], schedule: torch.Tensor) -> None:
        """Cache a sparse MQA schedule keyed by its batch/layout signature."""
        self.sparse_schedules[key] = schedule

    def begin_candidate_group(self, blocks: torch.Tensor) -> None:
        """Publish new candidate blocks and drop candidate-dependent caches.

        Called by the configured candidate-source layer after its block top-k.
        Dense schedules depend only on the batch and compress ratio, so they
        survive the transition.
        """
        self.candidate_blocks = blocks
        self.candidate_compact_lens = None
        self.sparse_schedules.clear()

    def get_candidate_blocks(self) -> torch.Tensor | None:
        """Return the candidate blocks published by the current source layer."""
        return self.candidate_blocks

    def set_candidate_compact_lens(self, lens: torch.Tensor) -> None:
        """Cache the compact candidate-token count used as the top-k ``end``."""
        self.candidate_compact_lens = lens

    def get_candidate_compact_lens(self) -> torch.Tensor | None:
        """Return the compact candidate-token count for the current group."""
        return self.candidate_compact_lens

    def set_loaded_prefill_index_kv(self, kv: tuple[torch.Tensor, torch.Tensor] | None) -> None:
        """Cache the gathered prefill index KV of the current index-K segment."""
        self.loaded_prefill_index_kv = kv

    def get_loaded_prefill_index_kv(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Return the gathered prefill index KV of the current index-K segment."""
        return self.loaded_prefill_index_kv
