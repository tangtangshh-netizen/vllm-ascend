# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import pytest
import torch

from vllm_ascend.ops import dsa_candidate as dc


def test_candidate_block_max_matches_reference_semantics():
    logits = torch.randn((3, 20), dtype=torch.bfloat16)
    valid_lens = torch.tensor([20, 13, 0], dtype=torch.int32)

    scores, valid_blocks = dc.candidate_block_max(logits, valid_lens, 8)

    assert scores.shape == (3, 3)
    assert scores.stride(0) == 512
    assert valid_blocks.tolist() == [3, 2, 0]

    row0 = logits[0].float()
    assert scores[0, 0] == row0[:8].max()
    assert scores[0, 1] == row0[8:16].max()
    assert scores[0, 2] == torch.inf  # newest block is pinned

    row1 = logits[1].float()
    assert scores[1, 0] == row1[:8].max()
    assert scores[1, 1] == torch.inf  # last valid block is pinned
    assert scores[1, 2] == -torch.inf

    assert torch.isneginf(scores[2]).all()


def test_candidate_block_max_zero_rows_and_padding():
    logits = torch.randn((0, 20), dtype=torch.bfloat16)
    scores, valid_blocks = dc.candidate_block_max(logits, torch.empty(0, dtype=torch.int32), 8)
    assert scores.shape == (0, 3)
    assert valid_blocks.shape == (0,)

    logits = torch.randn((1, 20), dtype=torch.bfloat16)
    scores, valid_blocks = dc.candidate_block_max(logits, torch.tensor([20], dtype=torch.int32), 8)
    assert valid_blocks.tolist() == [3]
    assert scores[0, 2] == torch.inf


def test_candidate_compact_lens_counts_only_valid_tokens():
    blocks = torch.tensor([[0, 2, -1], [1, 3, 5]], dtype=torch.int32)
    valid_lens = torch.tensor([20, 12], dtype=torch.int32)

    assert dc.get_candidate_compact_lens(blocks, valid_lens, 8).tolist() == [12, 4]


def test_restore_candidate_indices_inplace_with_offset():
    compact = torch.tensor([[0, 1, 8, 9, -1, 15, -1, -1]], dtype=torch.int32)
    blocks = torch.tensor([[3, 5, -1, -1, -1, -1, -1, -1]], dtype=torch.int32)
    offset = torch.tensor([10], dtype=torch.int32)

    dc.restore_candidate_indices_inplace(compact, blocks, 8, offset)

    assert compact.tolist() == [[34, 35, 50, 51, -1, 57, -1, -1]]


def test_restore_candidate_indices_inplace_without_offset():
    compact = torch.tensor([[0, 8, 17, -1, -1, -1, -1, -1]], dtype=torch.int32)
    blocks = torch.tensor([[3, 5, -1, -1, -1, -1, -1, -1]], dtype=torch.int32)

    dc.restore_candidate_indices_inplace(compact, blocks, 8)

    assert compact.tolist() == [[24, 40, -1, -1, -1, -1, -1, -1]]


@pytest.mark.parametrize("block_size", [4, 32])
def test_candidate_helpers_reject_unknown_block_size(block_size):
    logits = torch.zeros((1, 8), dtype=torch.bfloat16)
    valid = torch.zeros(1, dtype=torch.int32)
    with pytest.raises(ValueError, match="8 or 16"):
        dc.candidate_block_max(logits, valid, block_size)


def test_restore_rejects_unaligned_rows():
    compact = torch.zeros((1, 9), dtype=torch.int32)[:, :8]
    blocks = torch.zeros((1, 9), dtype=torch.int32)[:, :8]
    with pytest.raises(ValueError, match="32B aligned"):
        dc.restore_candidate_indices_inplace(compact, blocks, 8)


def test_candidate_block_max_pads_to_candidate_topk_width():
    logits = torch.randn((1, 8), dtype=torch.bfloat16)
    valid_lens = torch.tensor([8], dtype=torch.int32)

    scores, valid_blocks = dc.candidate_block_max(logits, valid_lens, 8, min_blocks=8)

    assert scores.shape == (1, 8)
    assert valid_blocks.tolist() == [1]
    assert scores[0, 0] == torch.inf
    assert torch.isneginf(scores[0, 1:]).all()
