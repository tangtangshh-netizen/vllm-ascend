# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Build the bundled DeepSelect Ascend extension for CMake.

DeepSelect ships its own setuptools build. To keep the user's source checkout
clean and to make the x86_64/aarch64 CANN path layout portable, this script
copies the source tree to the CMake build directory, applies the local patch
there, and runs DeepSelect's ``setup.py build`` with the Ascend toolchain.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

_PATCH = Path(__file__).with_name("0001-portability.patch")
_COPY_IGNORE = shutil.ignore_patterns(".git", "__pycache__", "*.pyc")


def _copy_source(source: Path, destination: Path) -> None:
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(source, destination, ignore=_COPY_IGNORE, symlinks=True)


def _apply_patch(source_copy: Path) -> None:
    setup_py = source_copy / "setup.py"
    if "aarch64-linux" not in setup_py.read_text(encoding="utf-8"):
        return  # Already portable or a future DeepSelect revision.
    subprocess.run(
        ["git", "apply", "--verbose", str(_PATCH)],
        cwd=source_copy,
        check=True,
    )


def _build_env() -> dict[str, str]:
    env = os.environ.copy()
    env["DEEP_SELECT_BUILD_TARGET_PLATFORM"] = "ASCEND"
    env.setdefault("ASCEND_NPU_ARCH", "dav-3510")
    env.setdefault("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest")
    return env


def build(source: Path, build_dir: Path) -> None:
    source_copy = build_dir / "source"
    python_dir = build_dir / "python"
    _copy_source(source, source_copy)
    _apply_patch(source_copy)
    subprocess.run(
        [
            sys.executable,
            "setup.py",
            "build",
            "--build-base",
            str(build_dir / "build"),
            "--build-lib",
            str(python_dir),
        ],
        cwd=source_copy,
        env=_build_env(),
        check=True,
    )
    shutil.copy2(source / "LICENSE", python_dir / "deep_select" / "LICENSE")


if __name__ == "__main__":
    build(*(Path(arg).resolve() for arg in sys.argv[1:]))
