"""Tie-break greedy helpers (DESIGN F.4 ``test_greedy.py``).

The oracle contract is per-position argmax with the lowest token ID winning a
tie.  ``torch.argmax`` is not used, so these tests pin the explicit
lowest-index rule and the margin used by the guard.
"""

from __future__ import annotations

import torch

from two_clocks.greedy import argmax_lowest, greedy_from_rows, top1_margin


def test_lowest_id_wins_a_tie() -> None:
    logits = torch.tensor([[1.0, 5.0, 5.0, 2.0]])
    assert int(argmax_lowest(logits).item()) == 1


def test_margin_is_zero_on_a_tie() -> None:
    ids, margin = top1_margin(torch.tensor([[1.0, 5.0, 5.0, 2.0]]))
    assert int(ids.item()) == 1
    assert float(margin.item()) == 0.0


def test_nan_row_gives_negative_inf_margin() -> None:
    _, margin = top1_margin(torch.tensor([[float("nan"), 1.0, 2.0, 3.0]]))
    assert float(margin.item()) == float("-inf")


def test_fp16_input_works() -> None:
    logits = torch.tensor([[1.0, 3.0, 3.0, 0.0]], dtype=torch.float16)
    ids, margin = top1_margin(logits)
    assert int(ids.item()) == 1
    assert float(margin.item()) == 0.0
    assert argmax_lowest(logits).dtype == torch.int64


def test_argmax_lowest_handles_1d_and_2d_input() -> None:
    one_d = torch.tensor([0.0, 2.0, 2.0])
    assert argmax_lowest(one_d).shape == torch.Size([])
    assert int(argmax_lowest(one_d).item()) == 1

    two_d = torch.tensor([[0.0, 2.0, 2.0], [4.0, 0.0, 4.0]])
    assert argmax_lowest(two_d).shape == torch.Size([2])
    assert argmax_lowest(two_d).tolist() == [1, 0]


def test_greedy_from_rows_picks_the_lowest_index_on_a_tie() -> None:
    assert greedy_from_rows([[1.0, 3.0, 3.0, 0.0], [2.0, 2.0]]) == [1, 0]
