# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU coverage for the DeepSelect loader, layout checks and sampler branch."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_ascend.ops import deep_select as ds


class FakeLogits:
    """Minimal tensor-like object so the checks run without an NPU."""

    def __init__(
        self,
        shape=(2, 129280),
        dtype=torch.float32,
        device_type="npu",
        row_stride=None,
        col_stride=1,
        itemsize=None,
    ):
        self.shape = shape
        self.dtype = dtype
        self.device = SimpleNamespace(type=device_type)
        self._row_stride = shape[1] if row_stride is None else row_stride
        self._col_stride = col_stride
        self._itemsize = torch.tensor([], dtype=dtype).element_size() if itemsize is None else itemsize

    def dim(self):
        return len(self.shape)

    def stride(self, dim):
        return (self._row_stride, self._col_stride)[dim]

    def element_size(self):
        return self._itemsize


@pytest.fixture(autouse=True)
def clear_caches():
    ds.load_deep_select.cache_clear()
    ds.get_stride_requirement.cache_clear()
    yield
    ds.load_deep_select.cache_clear()
    ds.get_stride_requirement.cache_clear()


def test_loader_rejects_top_level_package(monkeypatch):
    monkeypatch.setitem(sys.modules, "deep_select", SimpleNamespace())
    with pytest.raises(ds.DeepSelectConflict, match="top-level"):
        ds.load_deep_select()


def test_loader_reports_unbuilt_bundled_package(monkeypatch):
    def raise_missing(name):
        raise ModuleNotFoundError(name=name)

    monkeypatch.setattr(ds.importlib, "import_module", raise_missing)
    with pytest.raises(ds.DeepSelectUnavailable, match="was not built"):
        ds.load_deep_select()


def test_loader_keeps_transitive_import_errors(monkeypatch):
    def raise_missing(name):
        raise ModuleNotFoundError(name="missing_dependency")

    monkeypatch.setattr(ds.importlib, "import_module", raise_missing)
    with pytest.raises(ModuleNotFoundError):
        ds.load_deep_select()


def test_loader_caches_bundled_package(monkeypatch):
    package = SimpleNamespace(get_stride_requirement=lambda: (32, 32))
    with patch.object(ds.importlib, "import_module", return_value=package) as imported:
        assert ds.load_deep_select() is package
        assert ds.load_deep_select() is package
        imported.assert_called_once_with(ds._BUNDLED_PACKAGE)


@pytest.mark.parametrize(
    "logits,topk,expected",
    [
        (FakeLogits(), 64, True),
        (FakeLogits(), 0, False),
        (FakeLogits(), 4097, False),
        (FakeLogits(dtype=torch.bfloat16), 64, False),
        (FakeLogits(shape=(2, 2 * 1024 * 1024)), 64, False),
        (FakeLogits(shape=(0, 129280)), 64, False),
        (FakeLogits(device_type="cpu"), 64, False),
        (FakeLogits(col_stride=2), 64, False),
        (FakeLogits(row_stride=129279), 64, False),
    ],
)
def test_is_supported(logits, topk, expected):
    with patch.object(ds, "get_stride_requirement", return_value=(32, 32)):
        assert ds.is_supported(logits, topk) is expected


def test_is_supported_falls_back_when_package_missing():
    with patch.object(ds, "get_stride_requirement", side_effect=ds.DeepSelectUnavailable("not built")):
        assert ds.is_supported(FakeLogits(), 64) is False


def test_loader_reports_broken_extension(monkeypatch):
    def raise_import_error(name):
        raise ImportError("libascendcl.so: cannot open shared object file")

    monkeypatch.setattr(ds.importlib, "import_module", raise_import_error)
    with pytest.raises(ds.DeepSelectLoadError, match="failed to load"):
        ds.load_deep_select()


def test_is_supported_propagates_unexpected_runtime_errors():
    with patch.object(ds, "get_stride_requirement", side_effect=RuntimeError("boom")):
        with pytest.raises(RuntimeError, match="boom"):
            ds.is_supported(FakeLogits(), 64)


def test_sampler_branch_propagates_conflict(monkeypatch):
    from vllm_ascend.worker.v2.sample import logprob

    monkeypatch.setitem(sys.modules, "deep_select", SimpleNamespace())
    with patch.object(ds, "is_sampler_topk_backend_deep_select", return_value=True):
        with pytest.raises(ds.DeepSelectConflict, match="top-level"):
            logprob._select_topk_indices(FakeLogits(), 64)


def test_deep_select_topk_arguments():
    indices = torch.zeros((2, 64), dtype=torch.int64)
    backend = SimpleNamespace(topk=Mock(return_value=(None, indices)))
    with patch.object(ds, "load_deep_select", return_value=backend):
        assert ds.deep_select_topk(FakeLogits(), 64) is indices
    backend.topk.assert_called_once()
    args, kwargs = backend.topk.call_args
    assert args[1] == 64
    assert kwargs == {
        "sorted": True,
        "sorted_index": False,
        "indices_type": torch.int64,
        "return_value": True,
        "abort_when_nan_found": False,
    }


def test_sampler_branch_disabled_uses_torch_topk():
    from vllm_ascend.worker.v2.sample import logprob

    logits = torch.randn(2, 32)
    with patch.object(ds, "is_sampler_topk_backend_deep_select", return_value=False):
        result = logprob._select_topk_indices(logits, 4)
    assert torch.equal(result, torch.topk(logits, 4, dim=-1).indices)


def test_sampler_branch_enabled_uses_deep_select():
    from vllm_ascend.worker.v2.sample import logprob

    logits = torch.randn(2, 32)
    expected = torch.arange(4).expand(2, 4)
    with (
        patch.object(ds, "is_sampler_topk_backend_deep_select", return_value=True),
        patch.object(ds, "is_supported", return_value=True),
        patch.object(ds, "deep_select_topk", return_value=expected),
    ):
        assert logprob._select_topk_indices(logits, 4) is expected


def test_sampler_branch_unsupported_falls_back_with_warning():
    from vllm_ascend.worker.v2.sample import logprob

    logits = torch.randn(2, 32)
    with (
        patch.object(ds, "is_sampler_topk_backend_deep_select", return_value=True),
        patch.object(ds, "is_supported", return_value=False),
        patch.object(logprob, "logger") as logger,
    ):
        result = logprob._select_topk_indices(logits, 4)
    assert torch.equal(result, torch.topk(logits, 4, dim=-1).indices)
    logger.warning_once.assert_called_once()


def test_sampler_branch_zero_topk_is_noop():
    from vllm_ascend.worker.v2.sample import logprob

    assert logprob._select_topk_indices(torch.randn(2, 32), 0) is None
