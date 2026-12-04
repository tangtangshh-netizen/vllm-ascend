# Bundled DeepSelect

`vllm-ascend` builds DeepSelect (`deepseek-ai/DeepSelect`, pinned to v1.1.0) as a
vendored Ascend extension on Ascend 950. The package is staged under
`vllm_ascend/third_party/deep_select` and imported only through that absolute
path; the loader refuses a top-level `deep_select` package so two independently
built extensions cannot be mixed in one process.

The runtime entry points are `vllm_ascend.ops.deep_select.is_supported()`,
`deep_select_topk()` and `get_stride_requirement()`. No model or serving path
selects DeepSelect automatically; callers opt in explicitly.

## Build

The normal editable build fetches and builds DeepSelect automatically:

```bash
COMPILE_CUSTOM_KERNELS=1 SOC_VERSION=ascend950 \
  pip install -e . --no-build-isolation
```

- `DEEP_SELECT_SRC_DIR` (CMake variable or environment variable) builds from a
  local checkout instead of `FetchContent`.
- `tools/deep_select/build.py` copies the source into the CMake build directory
  and applies `0001-portability.patch` there, so the checkout stays clean. The
  patch makes the CANN paths follow `platform.machine()` (x86_64 and aarch64)
  and replaces `std::format` with `<sstream>` for toolchains whose libstdc++
  predates C++20 `<format>` support.
- `ASCEND_NPU_ARCH` defaults to `dav-3510` (Ascend 950) and can be overridden.
- Build with `--no-build-isolation`: DeepSelect's `setup.py` imports `torch`,
  `torch_npu` and `tests.kernelkit` (triton) at build time.

## Verify

```bash
python tools/deep_select/verify_install.py
python tools/deep_select/check_kernel.py --dtype fp32 --dtype bf16
```

`verify_install.py` checks the package path, the compiled extension and the
public callables. `check_kernel.py` compares the Ascend kernels with
`torch.topk` on synthetic data and reports the latency ratio; it must run on an
Ascend 950 device.
