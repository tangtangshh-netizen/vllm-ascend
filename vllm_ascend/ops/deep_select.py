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
