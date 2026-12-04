# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Verify the bundled DeepSelect extension after installation."""

from pathlib import Path


def main() -> None:
    import torch_npu  # noqa: F401 -- initialize the extension dependencies

    import vllm_ascend
    from vllm_ascend.third_party import deep_select as package

    package_dir = Path(package.__file__).resolve().parent
    expected_dir = Path(vllm_ascend.__file__).resolve().parent / "third_party" / "deep_select"
    backend = next(package_dir.glob("deep_select_npu*.so"), None)
    if (
        package_dir != expected_dir
        or backend is None
        or not callable(package.topk)
        or not callable(package.get_stride_requirement)
    ):
        raise RuntimeError(f"Invalid bundled DeepSelect package: {package_dir}")
    if package.__version__ != "1.1.0":
        raise RuntimeError(f"Unexpected DeepSelect version: {package.__version__!r}")
    print(f"Verified bundled DeepSelect at {backend}")


if __name__ == "__main__":
    main()
