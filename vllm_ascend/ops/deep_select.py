# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Lazy loader and layout checks for the bundled DeepSelect top-k kernels.

DeepSelect is built as part of vllm-ascend on Ascend 950 and staged under
``vllm_ascend.third_party.deep_select``. Only that absolute import is allowed:
a top-level ``deep_select`` package would be a second, independently built
extension with its own runtime state.
"""

import importlib
import sys
from functools import cache

import torch

_BUNDLED_PACKAGE = "vllm_ascend.third_party.deep_select"

# DeepSelect Ascend kernel limits (csrc/structs.h, csrc/ascend_kernels/*).
_MAX_TOPK = 4096
_MAX_VOCAB_SIZE = 2 * 1024 * 1024


class DeepSelectError(RuntimeError):
    """Base class for adapter-level DeepSelect failures."""


class DeepSelectUnavailable(DeepSelectError):
    """The bundled package cannot be used; the caller may fall back."""


class DeepSelectConflict(DeepSelectError):
    """Another DeepSelect build is already loaded; refuse to mix builds."""


class DeepSelectLoadError(DeepSelectError):
    """The bundled extension exists but failed to load."""


@cache
def load_deep_select():
    """Import the bundled extension once and keep import failures actionable."""
    if "deep_select" in sys.modules:
        raise DeepSelectConflict(
            "A top-level `deep_select` package is already imported; refusing to "
            "mix two DeepSelect builds in one process. Remove the standalone "
            "installation and rebuild vllm-ascend."
        )
    try:
        import torch_npu  # noqa: F401 -- load NPU shared libraries first

        return importlib.import_module(_BUNDLED_PACKAGE)
    except ModuleNotFoundError as exc:
        if exc.name is None or not _BUNDLED_PACKAGE.startswith(exc.name):
            raise
        raise DeepSelectUnavailable(
            "The bundled DeepSelect package was not built. Rebuild "
            "vllm-ascend on Ascend 950 with COMPILE_CUSTOM_KERNELS=1 "
            "(pip install -e . --no-build-isolation)."
        ) from exc
    except ImportError as exc:
        raise DeepSelectLoadError(
            "The bundled DeepSelect extension failed to load. Check the "
            "CANN/torch_npu environment and rebuild vllm-ascend on Ascend 950."
        ) from exc


@cache
def get_stride_requirement() -> tuple[int, int]:
    """Input/output row-stride alignment in bytes required by DeepSelect."""
    return load_deep_select().get_stride_requirement()


def is_sampler_topk_backend_deep_select() -> bool:
    """Whether the user selected DeepSelect for the sampler logprob top-k."""
    from vllm_ascend.ascend_config import get_ascend_config

    try:
        config = get_ascend_config()
    except RuntimeError:
        # Config not initialized (e.g. a CPU unit test exercising the sampler):
        # keep the default torch.topk path.
        return False
    return config.sampler_topk_backend == "deep_select"


def is_supported(logits: torch.Tensor, topk: int) -> bool:
    """Whether the Ascend kernel accepts this call; cheap pre-checks only."""
    if logits.dim() != 2 or logits.dtype != torch.float32:
        return False
    if topk <= 0 or topk > _MAX_TOPK:
        return False
    rows, vocab_size = logits.shape
    if rows == 0 or vocab_size >= _MAX_VOCAB_SIZE:
        return False
    if logits.device.type != "npu" or logits.stride(1) != 1:
        return False
    try:
        input_align, _ = get_stride_requirement()
    except DeepSelectUnavailable:
        return False
    return logits.stride(0) * logits.element_size() % input_align == 0


def deep_select_topk(logits: torch.Tensor, topk: int) -> torch.Tensor:
    """Return the top-k token ids per row, ordered by value descending."""
    # sorted=True requires return_value=True (DeepSelect API); the kernel then
    # sorts values and indices together, matching torch.topk(sorted=True).
    # abort_when_nan_found=False keeps dummy/capture passes from trapping.
    _, indices = load_deep_select().topk(
        logits,
        topk,
        sorted=True,
        sorted_index=False,
        indices_type=torch.int64,
        return_value=True,
        abort_when_nan_found=False,
    )
    return indices


def dsa_topk(
    logits: torch.Tensor,
    topk: int,
    end: torch.Tensor,
    *,
    output_idx: torch.Tensor | None = None,
    abort_when_nan_found: bool = True,
) -> torch.Tensor:
    """DSA indexer top-k over DeepGEMM bf16 logits.

    ``end`` is mandatory: DeepGEMM only writes the valid ``[0, end)`` prefix of
    each row, so columns beyond it contain uninitialized data. ``sorted_index``
    keeps the output ascending and makes candidate-block columns a valid prefix.
    """
    if logits.dim() != 2 or logits.dtype != torch.bfloat16:
        raise ValueError(f"DSA top-k expects 2D bf16 logits, got {logits.dim()}D {logits.dtype}")
    if topk <= 0 or topk > _MAX_TOPK or topk > logits.shape[1]:
        raise ValueError(f"DSA top-k expects 1 <= topk <= min(width, {_MAX_TOPK}), got {topk}")
    if logits.shape[1] >= _MAX_VOCAB_SIZE:
        raise ValueError(f"DSA top-k width must be < {_MAX_VOCAB_SIZE}, got {logits.shape[1]}")
    if logits.device.type != "npu" or logits.stride(1) != 1:
        raise ValueError("DSA top-k expects contiguous NPU logits with stride(1) == 1")
    input_align, output_align = get_stride_requirement()
    if logits.stride(0) * logits.element_size() % input_align != 0:
        raise ValueError(f"DSA top-k logits row stride must be {input_align}B aligned")
    rows = logits.shape[0]
    if end.dtype != torch.int32 or end.shape != (rows,) or end.stride(0) != 1:
        raise ValueError(f"DSA top-k expects contiguous int32 end[{rows}], got {end.dtype} {tuple(end.shape)}")
    if output_idx is not None:
        if output_idx.dtype != torch.int32 or output_idx.shape[0] < rows or output_idx.shape[1] < topk:
            raise ValueError(f"DSA top-k output_idx must be int32 [>= {rows}, >= {topk}]")
        if output_idx.stride(1) != 1 or output_idx.stride(0) * output_idx.element_size() % output_align != 0:
            raise ValueError(f"DSA top-k output_idx row stride must be contiguous and {output_align}B aligned")

    _, indices = load_deep_select().topk(
        logits,
        topk,
        sorted=False,
        end=end,
        indices_type=torch.int32,
        sorted_index=True,
        output_idx=output_idx,
        idx_oob_fill_value=-1,
        return_value=False,
        abort_when_nan_found=abort_when_nan_found,
    )
    return indices


def pad_logits_for_topk(logits: torch.Tensor, topk: int) -> torch.Tensor:
    """Pad bf16 logits to a DeepSelect-compatible top-k width.

    DeepSelect requires ``topk <= logits.shape[1]``. Short decode prefixes can
    be narrower than ``index_topk``; pad them with ``-inf`` instead of sorting a
    separate reference, so the kernel keeps its NaN fail-fast and graph capture
    stays free of scalar synchronizations. Padding also rounds the row to the
    32B input alignment. When the input already satisfies both constraints the
    original tensor is returned unchanged.
    """
    if logits.dim() != 2 or logits.dtype != torch.bfloat16 or logits.stride(1) != 1:
        raise ValueError("logits padding expects 2D contiguous-column bf16 logits")
    if topk <= 0 or topk > _MAX_TOPK:
        raise ValueError(f"logits padding expects 1 <= topk <= {_MAX_TOPK}, got {topk}")
    rows, width = logits.shape
    input_align, _ = get_stride_requirement()
    row_bytes = logits.stride(0) * logits.element_size()
    if width >= topk and row_bytes % input_align == 0:
        return logits
    element_align = input_align // logits.element_size()
    padded_width = max(width, topk)
    padded_width = (padded_width + element_align - 1) // element_align * element_align
    padded = torch.full((rows, padded_width), -torch.inf, dtype=torch.bfloat16, device=logits.device)
    padded[:, :width] = logits
    return padded
