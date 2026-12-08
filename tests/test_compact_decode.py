"""Compact active decode batch (DESIGN C.1, Milestone 5).

``compact_decode=True`` runs the batched forward over ``len(live_rows)`` rows
instead of the fixed width of eight.  It must not change a single emitted
token, guard decision or emission order; only the forward shape changes.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers import Qwen2Config

from tests.helpers.scripted_lm import ScriptedCausalLM
from two_clocks.config import EngineConfig
from two_clocks.engine import TwoClocksEngine
from two_clocks.oracle import oracle_generate

VOCAB = 8


def _model() -> ScriptedCausalLM:
    """Next token ``last + 1`` with a margin that always misses ``eps1``."""
    config = Qwen2Config(
        vocab_size=VOCAB,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=512,
        tie_word_embeddings=False,
    )

    def rule(prefixes: list[list[int]]) -> torch.Tensor:
        rows = []
        for prefix in prefixes:
            row = [0.5] * VOCAB
            row[(prefix[-1] + 1) % VOCAB] = 1.0
            rows.append(row)
        return torch.tensor(rows, dtype=torch.float32)

    return ScriptedCausalLM(config, rule)


class _WidthRecorder:
    """Delegate to the model, recording every forward's batch width."""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.widths: list[int] = []

    @property
    def config(self):
        return self.inner.config

    def eval(self):
        return self

    def to(self, *_args, **_kwargs):
        return self

    def __call__(self, **kwargs):
        input_ids = kwargs.get("input_ids")
        if input_ids is not None:
            self.widths.append(int(input_ids.shape[0]))
        return self.inner(**kwargs)


@dataclass
class Run:
    model: ScriptedCausalLM
    tokens: dict[str, list[int]]
    order: list[tuple[str, int]]
    decode_rows: list[int]
    fallbacks: list[tuple[str, int, int]]
    max_width: int


def _requests() -> list[dict]:
    return [
        {"request_id": "a", "arrival_ms": 0, "prompt_ids": [2], "output_tokens": 8},
        {"request_id": "b", "arrival_ms": 0, "prompt_ids": [3], "output_tokens": 8},
        {"request_id": "c", "arrival_ms": 0, "prompt_ids": [4], "output_tokens": 8},
    ]


def _run(requests: list[dict], *, compact: bool) -> Run:
    model = _model()
    recorder = _WidthRecorder(model)
    engine = TwoClocksEngine(
        recorder,
        "cpu",
        0,
        8,
        EngineConfig("optimized", compact_decode=compact),
    )
    budgets = {request["request_id"]: request["output_tokens"] for request in requests}
    tokens: dict[str, list[int]] = {rid: [] for rid in budgets}
    order: list[tuple[str, int]] = []

    def emit(rid: str, token: int) -> None:
        assert type(token) is int
        tokens[rid].append(token)
        order.append((rid, token))

    engine.step([dict(request) for request in requests], emit)
    steps = 1
    while any(len(tokens[rid]) < budgets[rid] for rid in budgets):
        engine.step([], emit)
        steps += 1
        assert steps < 500, "engine stalled"

    records = engine.telemetry._trace_records
    return Run(
        model=model,
        tokens=tokens,
        order=order,
        decode_rows=[int(record["decode_rows"]) for record in records],
        fallbacks=[
            (str(record["rid"]), int(record["tier"]), int(record["d"]))
            for step_record in records
            for record in step_record["fallbacks"]
        ],
        max_width=max(recorder.widths, default=0),
    )


def _assert_oracle(run: Run, requests: list[dict]) -> None:
    for request in requests:
        expected = oracle_generate(
            run.model, request["prompt_ids"], request["output_tokens"], device="cpu"
        ).token_ids
        assert run.tokens[request["request_id"]] == expected


def test_compact_and_fixed_decode_are_identical() -> None:
    requests = _requests()
    compact = _run(requests, compact=True)
    fixed = _run(requests, compact=False)

    assert compact.tokens == fixed.tokens
    assert compact.order == fixed.order
    assert compact.fallbacks == fixed.fallbacks
    assert compact.decode_rows == fixed.decode_rows
    _assert_oracle(compact, requests)
    _assert_oracle(fixed, requests)


def test_compact_path_uses_the_live_row_count() -> None:
    compact = _run(_requests(), compact=True)
    fixed = _run(_requests(), compact=False)

    # Three requests decode together at some point in both runs.
    assert 3 in compact.decode_rows
    assert 3 in fixed.decode_rows
    # The compact forward runs three rows; the fixed path always runs eight.
    assert compact.max_width == 3
    assert fixed.max_width == 8


def test_single_live_row_stays_exact() -> None:
    requests = [
        {"request_id": "solo", "arrival_ms": 0, "prompt_ids": [2], "output_tokens": 4}
    ]
    compact = _run(requests, compact=True)

    assert max(compact.decode_rows) == 1
    assert compact.max_width == 1
    _assert_oracle(compact, requests)
