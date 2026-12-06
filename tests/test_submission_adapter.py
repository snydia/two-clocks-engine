"""Thin adapter contract (DESIGN F.1, AGENTS.md adapter contract)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import submission
from two_clocks.engine import TwoClocksEngine

ROOT = Path(__file__).resolve().parents[1]


def _context(model):
    return SimpleNamespace(target=model, device="cpu", eos_id=0, max_active=8)


def _drive_canary(engine, request: dict) -> list[int]:
    emitted: list[object] = []

    def emit(request_id: str, token: int) -> None:
        assert request_id == request["request_id"]
        emitted.append(token)

    engine.step([dict(request)], emit)
    steps = 1
    while len(emitted) < request["output_tokens"]:
        engine.step([], emit)
        steps += 1
        assert steps < 100, "engine stalled"
    return emitted


def test_make_engine_returns_distinct_fresh_engines(tiny_model) -> None:
    context = _context(tiny_model)

    first = submission.make_engine(context, "optimized")
    second = submission.make_engine(context, "optimized")

    assert isinstance(first, TwoClocksEngine)
    assert isinstance(second, TwoClocksEngine)
    assert first is not second
    assert first.pool is not second.pool
    assert first.pool.tensor.data_ptr() != second.pool.tensor.data_ptr()
    for engine in (first, second):
        assert engine.model is tiny_model
        assert engine.device == "cpu"
        assert engine.eos_id == 0
        assert engine.max_active == 8
        assert list(engine.queue) == []
        assert all(slot is None for slot in engine.slots)
        assert engine.trie.stats()["nodes"] == 0


def test_make_engine_returns_the_two_variants(tiny_model) -> None:
    context = _context(tiny_model)
    optimized = submission.make_engine(context, "optimized")
    ablation = submission.make_engine(context, "ablation")

    assert optimized is not ablation
    assert optimized.cfg.batched_decode is True
    assert ablation.cfg.batched_decode is False
    assert optimized.cfg.variant == "optimized"
    assert ablation.cfg.variant == "ablation"


def test_make_engine_rejects_an_unknown_variant(tiny_model) -> None:
    with pytest.raises(ValueError, match="unknown variant"):
        submission.make_engine(_context(tiny_model), "baseline")


def test_every_emitted_token_is_a_plain_int(canary_model) -> None:
    data = json.loads((ROOT / "adapter-canary.json").read_text(encoding="utf-8"))
    engine = submission.make_engine(_context(canary_model), "optimized")

    tokens = _drive_canary(engine, data["request"])

    assert tokens == data["expected_token_ids"] == [5, 2, 0, 7]
    for token in tokens:
        assert type(token) is int, f"emit delivered {type(token).__name__}"
        assert not isinstance(token, bool)


def test_submission_imports_without_cuda() -> None:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env.pop("TWO_CLOCKS_ABLATE", None)
    script = (
        "import torch\n"
        "assert not torch.cuda.is_available(), 'CUDA unexpectedly available'\n"
        "import submission\n"
        "assert callable(submission.make_engine)\n"
        "print('import-ok')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stderr
    assert "import-ok" in result.stdout
