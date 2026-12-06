"""Adapter canary checks (DESIGN F.4 ``test_canary.py``).

``adapter-canary.json`` is the hand-checkable fixture: the baseline engine must
reproduce its four expected token ids exactly, resolve the row-1 tie to the
lower id, and not stop when EOS (id 0) is emitted mid-stream.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from two_clocks.baseline import BaselineEngine
from two_clocks.greedy import argmax_lowest, greedy_from_rows

ROOT = Path(__file__).resolve().parents[1]


def _load_canary() -> dict:
    return json.loads((ROOT / "adapter-canary.json").read_text(encoding="utf-8"))


def test_greedy_from_rows_reproduces_canary_rows() -> None:
    data = _load_canary()
    assert greedy_from_rows(data["next_token_logits"]) == data["expected_token_ids"]
    assert data["expected_token_ids"] == [5, 2, 0, 7]


def test_baseline_engine_emits_canary_tokens(canary_model) -> None:
    data = _load_canary()
    request = dict(data["request"])
    engine = BaselineEngine(canary_model, "cpu", int(data["eos_id"]))

    emitted: list[tuple[str, object]] = []

    def emit(request_id: str, token: object) -> None:
        emitted.append((request_id, token))

    engine.step([request], emit)
    steps = 1
    while len(emitted) < request["output_tokens"]:
        engine.step([], emit)
        steps += 1
        assert steps < 100, f"engine stalled after {len(emitted)} tokens"

    request_ids = {request_id for request_id, _ in emitted}
    assert request_ids == {request["request_id"]}
    tokens = [token for _, token in emitted]
    assert tokens == data["expected_token_ids"]
    assert all(type(token) is int for token in tokens)


def test_row_one_tie_selects_two_over_six(canary_model) -> None:
    data = _load_canary()
    row = data["next_token_logits"][1]
    assert row[2] == row[6] == 4
    assert greedy_from_rows([row]) == [2]
    assert int(argmax_lowest(torch.tensor([row])).item()) == 2


def test_eos_at_row_two_does_not_stop_generation(canary_model) -> None:
    data = _load_canary()
    engine = BaselineEngine(canary_model, "cpu", int(data["eos_id"]))
    emitted: list[int] = []

    def emit(_request_id: str, token: int) -> None:
        emitted.append(token)

    engine.step([dict(data["request"])], emit)
    while len(emitted) < data["request"]["output_tokens"]:
        engine.step([], emit)

    # Token index 2 is EOS (0); the engine still emits row 3's token 7.
    assert emitted[2] == 0
    assert emitted == [5, 2, 0, 7]
    assert len(emitted) == data["request"]["output_tokens"]
