# SPDX-License-Identifier: Apache-2.0
"""Environment switches for effective P1' Qwen3.5 decode optimizations."""

from __future__ import annotations

import os

# GDN fast front: empty core_attn_out allocation + strided fast gating.
GDN_FAST_FRONT = "VLLM_ASCEND_GDN_FAST_FRONT"
# Fused decode split + Q/K L2 norm.
GDN_FUSED_SPLIT_L2 = "VLLM_ASCEND_GDN_FUSED_SPLIT_L2"


def switch_enabled(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")
