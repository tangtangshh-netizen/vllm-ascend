# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU coverage for the DeepSelect build helper and portability patch."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def load_build_module():
    path = ROOT / "tools/deep_select/build.py"
    spec = importlib.util.spec_from_file_location("deep_select_build", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_build_env_defaults(monkeypatch):
    module = load_build_module()
    monkeypatch.delenv("DEEP_SELECT_BUILD_TARGET_PLATFORM", raising=False)
    monkeypatch.delenv("ASCEND_NPU_ARCH", raising=False)
    monkeypatch.delenv("ASCEND_HOME_PATH", raising=False)
    env = module._build_env()
    assert env["DEEP_SELECT_BUILD_TARGET_PLATFORM"] == "ASCEND"
    assert env["ASCEND_NPU_ARCH"] == "dav-3510"
    assert env["ASCEND_HOME_PATH"] == "/usr/local/Ascend/ascend-toolkit/latest"


def test_copy_source_skips_git(tmp_path):
    module = load_build_module()
    source = tmp_path / "source"
    (source / ".git").mkdir(parents=True)
    (source / ".git" / "HEAD").write_text("ref")
    (source / "setup.py").write_text("pass\n")
    destination = tmp_path / "copy"
    module._copy_source(source, destination)
    assert (destination / "setup.py").is_file()
    assert not (destination / ".git").exists()


def test_apply_patch_skips_portable_source(tmp_path):
    module = load_build_module()
    setup_py = tmp_path / "setup.py"
    setup_py.write_text('path = "x86_64-linux"\n')
    module._apply_patch(tmp_path)
    assert setup_py.read_text() == 'path = "x86_64-linux"\n'


def test_apply_patch_applies_to_copy(tmp_path, monkeypatch):
    module = load_build_module()
    source = tmp_path / "source"
    source.mkdir()
    setup_py = source / "setup.py"
    setup_py.write_text('import os\nx = "aarch64-linux"\n')
    patch_file = tmp_path / "fixture.patch"
    patch_file.write_text(
        "diff --git a/setup.py b/setup.py\n"
        "--- a/setup.py\n"
        "+++ b/setup.py\n"
        "@@ -1,2 +1,3 @@\n"
        " import os\n"
        "+patched = True\n"
        ' x = "aarch64-linux"\n'
    )
    monkeypatch.setattr(module, "_PATCH", patch_file)
    module._apply_patch(source)
    assert "patched = True" in setup_py.read_text()


def test_portability_patch_targets_both_files():
    text = (ROOT / "tools/deep_select/0001-portability.patch").read_text()
    assert "setup.py" in text
    assert "csrc/api.cpp" in text
    assert "std::format" in text
