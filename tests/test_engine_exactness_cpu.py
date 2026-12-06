"""Optimized and ablation engines are token-exact against the single-request oracle.

Covers the adapter canary, the public-shaped traces, synthetic seeds 0..2, the
non-aligned prompt lengths and mixed budgets of the official envelope, a
24-request queueing trace, prefix reuse, and the Pressure fourth-token trigger.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmark.replay import run_replay
from benchmark.synthetic import make_public_shaped, make_trace
from tests.helpers.tiny_qwen import make_tiny_qwen
from two_clocks.baseline import BaselineEngine
from two_clocks.config import EngineConfig
from two_clocks.engine import TwoClocksEngine
from two_clocks.oracle import oracle_generate

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("optimized", "ablation", "baseline")
_ORACLE: dict[tuple[tuple[int, ...], int], list[int]] = {}


@pytest.fixture(scope="module")
def tiny():
    return make_tiny_qwen()


def _reference(model, prompt: list[int], output_tokens: int) -> list[int]:
    key = (tuple(prompt), int(output_tokens))
    if key not in _ORACLE:
        _ORACLE[key] = oracle_generate(
            model, prompt, output_tokens, device="cpu"
        ).token_ids
    return _ORACLE[key]


def _make(model, variant: str):
    if variant == "baseline":
        return BaselineEngine(model, "cpu", 0)
    return TwoClocksEngine(
        model, "cpu", 0, 8, EngineConfig.from_variant(variant, env={})
    )


class _Recorder:
    """Emit callback that enforces the adapter contract while recording."""

    def __init__(self, requests: list[dict]) -> None:
        self.budgets = {
            request["request_id"]: int(request["output_tokens"])
            for request in requests
        }
        self.tokens: dict[str, list[int]] = {rid: [] for rid in self.budgets}
        self.order: list[str] = []
        self.steps = 0
        self.step_commits: dict[str, int] = {}
        self.max_step_commits = 0

    def begin_step(self) -> None:
        self.steps += 1
        self.step_commits = {}

    def emit(self, rid: str, token: object) -> None:
        assert type(token) is int, f"emit for {rid!r} used {type(token).__name__}"
        assert rid in self.budgets, f"emit for unknown request {rid!r}"
        assert len(self.tokens[rid]) < self.budgets[rid], (
            f"emit after completion for {rid!r}"
        )
        self.step_commits[rid] = self.step_commits.get(rid, 0) + 1
        self.max_step_commits = max(self.max_step_commits, self.step_commits[rid])
        assert self.step_commits[rid] <= 8, f"{rid!r} committed 9 times in one step"
        self.tokens[rid].append(token)
        self.order.append(rid)


def _drive(engine, batches: list[list[dict]], *, max_steps: int = 20000) -> _Recorder:
    requests = [request for batch in batches for request in batch]
    recorder = _Recorder(requests)
    for batch in batches:
        recorder.begin_step()
        engine.step([dict(request) for request in batch], recorder.emit)
    while any(
        len(recorder.tokens[rid]) < budget for rid, budget in recorder.budgets.items()
    ):
        recorder.begin_step()
        engine.step([], recorder.emit)
        assert recorder.steps < max_steps, "engine stalled"
    return recorder


def _assert_exact(model, requests: list[dict], recorder: _Recorder) -> None:
    for request in requests:
        rid = request["request_id"]
        expected = _reference(model, request["prompt_ids"], request["output_tokens"])
        assert recorder.tokens[rid] == expected, (
            f"{rid}: engine {recorder.tokens[rid][:8]} != oracle {expected[:8]}"
        )
        assert len(recorder.tokens[rid]) == request["output_tokens"]


def test_adapter_canary_matches_expected_ids(canary_model) -> None:
    data = json.loads((ROOT / "adapter-canary.json").read_text(encoding="utf-8"))
    assert data["expected_token_ids"] == [5, 2, 0, 7]
    request = dict(data["request"])

    for variant in ("optimized", "ablation"):
        engine = _make(canary_model, variant)
        recorder = _drive(engine, [[request]])
        tokens = recorder.tokens[request["request_id"]]
        assert tokens == data["expected_token_ids"]
        # Row 1 is a tie between ids 2 and 6: lowest id wins.
        assert tokens[1] == 2
        # EOS (0) is an ordinary token mid-stream and generation continues.
        assert tokens[2] == int(data["eos_id"]) == 0
        assert len(tokens) == 4


@pytest.mark.parametrize("family", ["burst", "pressure"])
def test_public_shaped_traces_match_oracle(tiny, family: str) -> None:
    requests = make_public_shaped(int(tiny.config.vocab_size))[family]
    for variant in VARIANTS:
        engine = _make(tiny, variant)
        recorder = _drive(engine, [requests])
        _assert_exact(tiny, requests, recorder)
        assert recorder.max_step_commits <= 8
        if variant != "baseline":
            snapshot = engine.telemetry_snapshot()
            assert snapshot["active_max"] <= 8
            assert snapshot["max_commits_per_request_per_step"] <= 8
            assert snapshot["commits_total"] == sum(
                request["output_tokens"] for request in requests
            )
        if variant == "optimized" and family == "burst":
            # DESIGN C.3 target: repeated prompts hit every chunk boundary,
            # including four full hits served by interior/final chunk nodes.
            snapshot = engine.telemetry_snapshot()
            assert snapshot["prefix_hit_chunks"] == 8
            assert snapshot["prefix_saved_tokens"] == 1024
            assert snapshot["prefix_full_hits"] == 4


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("family", ["burst", "pressure"])
def test_synthetic_seeded_traces_match_oracle(tiny, seed: int, family: str) -> None:
    requests = make_trace(seed, family, int(tiny.config.vocab_size))
    for variant in VARIANTS:
        engine = _make(tiny, variant)
        recorder = _drive(engine, [requests])
        _assert_exact(tiny, requests, recorder)
        assert recorder.max_step_commits <= 8


def test_non_aligned_prompt_lengths_and_mixed_budgets(tiny) -> None:
    vocab = int(tiny.config.vocab_size)
    lengths = [1, 127, 128, 129, 255, 256, 300, 767, 768]
    budgets = [1, 2, 17, 64, 1, 2, 17, 64, 1]
    requests = []
    for index, (length, budget) in enumerate(zip(lengths, budgets)):
        prompt = [(index * 13 + position * 5 + 1) % vocab for position in range(length)]
        requests.append(
            {
                "request_id": f"n{index}",
                "arrival_ms": 0,
                "prompt_ids": prompt,
                "output_tokens": budget,
            }
        )
    assert {request["output_tokens"] for request in requests} == {1, 2, 17, 64}
    assert max(len(request["prompt_ids"]) for request in requests) == 768
    assert min(len(request["prompt_ids"]) for request in requests) == 1

    for variant in VARIANTS:
        engine = _make(tiny, variant)
        recorder = _drive(engine, [requests])
        _assert_exact(tiny, requests, recorder)
        assert recorder.max_step_commits <= 8


def _queueing_trace(vocab: int) -> list[dict]:
    requests = []
    for index in range(24):
        length = 5 + (index * 7) % 36
        prompt = [(index * 17 + position * 3 + 1) % vocab for position in range(length)]
        requests.append(
            {
                "request_id": f"q{index}",
                "arrival_ms": 0,
                "prompt_ids": prompt,
                "output_tokens": 2 + index % 5,
            }
        )
    # The last request repeats the first request's prompt exactly.
    requests[23]["prompt_ids"] = list(requests[0]["prompt_ids"])
    return requests


def test_twenty_four_request_trace_queues_and_respects_the_caps(tiny) -> None:
    requests = _queueing_trace(int(tiny.config.vocab_size))
    assert len(requests) == 24

    recorder = None
    for variant in VARIANTS:
        engine = _make(tiny, variant)
        recorder = _drive(engine, [requests])
        _assert_exact(tiny, requests, recorder)

        assert recorder.max_step_commits <= 8
        assert len(recorder.tokens) == 24
        for request in requests:
            assert len(recorder.tokens[request["request_id"]]) == request["output_tokens"]

        if variant != "baseline":
            snapshot = engine.telemetry_snapshot()
            assert snapshot["active_max"] == 8
            assert snapshot["max_queue_len"] == 16
            assert snapshot["max_commits_per_request_per_step"] <= 8
            assert snapshot["commits_total"] == sum(
                request["output_tokens"] for request in requests
            )
            if variant == "optimized":
                # q23 repeats q0's prompt and is admitted after it completes.
                assert snapshot["prefix_full_hits"] >= 1
    assert recorder is not None


def test_repeated_prompt_gets_a_prefix_full_hit_and_matches_oracle(tiny) -> None:
    vocab = int(tiny.config.vocab_size)
    prompt = [(index * 11 + 3) % vocab for index in range(128)]
    first = {
        "request_id": "first",
        "arrival_ms": 0,
        "prompt_ids": prompt,
        "output_tokens": 3,
    }
    second = {
        "request_id": "second",
        "arrival_ms": 0,
        "prompt_ids": list(prompt),
        "output_tokens": 4,
    }

    engine = _make(tiny, "optimized")
    recorder = _drive(engine, [[first], [second]])
    _assert_exact(tiny, [first, second], recorder)

    snapshot = engine.telemetry_snapshot()
    assert snapshot["prefix_full_hits"] == 1
    assert snapshot["prefix_hit_chunks"] == 1
    assert snapshot["prefix_saved_tokens"] == 128
    assert recorder.order[0] == "first"
    assert recorder.order.count("second") == 4


def test_pressure_fourth_token_trigger_semantics(tiny) -> None:
    trace = make_public_shaped(int(tiny.config.vocab_size))["pressure"]
    steady = {request["request_id"] for request in trace if request.get("steady")}
    assert steady == {"s0", "s1", "s2", "s3"}

    engine = _make(tiny, "optimized")
    record = run_replay(engine, trace, "pressure")

    assert record.trigger_ms is not None
    fourth = {rid: record.commit_ms[rid][3] for rid in steady}
    assert record.trigger_ms == min(fourth.values())

    for request in trace:
        rid = request["request_id"]
        assert len(record.token_ids[rid]) == request["output_tokens"]
        assert record.token_ids[rid] == _reference(
            tiny, request["prompt_ids"], request["output_tokens"]
        )
        if rid not in steady:
            # Delayed requests release at trigger + offset.
            assert record.scheduled_arrival_ms[rid] == pytest.approx(
                record.trigger_ms + request["arrival_ms"], abs=1e-9
            )
            assert record.commit_ms[rid][0] >= record.trigger_ms


BOUNDARY_LENGTHS = [
    2, 3, 4, 5, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100,
    126, 127, 128, 129, 130, 191, 255, 256, 257, 300, 383, 384, 511, 512, 513, 767, 768,
]
BOUNDARY_BUDGETS = [
    64, 1, 63, 2, 17, 64, 1, 33, 2, 64, 1, 17, 64, 1, 7,
    64, 1, 64, 2, 1, 17, 64, 1, 33, 2, 64, 1, 17, 64, 1, 63, 64,
]


def test_boundary_lengths_with_extreme_budgets_match_single_request_oracle(tiny) -> None:
    vocab = int(tiny.config.vocab_size)
    assert len(BOUNDARY_LENGTHS) == len(BOUNDARY_BUDGETS)
    assert min(BOUNDARY_LENGTHS) >= 2 and max(BOUNDARY_LENGTHS) == 768
    assert min(BOUNDARY_BUDGETS) == 1 and max(BOUNDARY_BUDGETS) == 64

    for length, budget in zip(BOUNDARY_LENGTHS, BOUNDARY_BUDGETS):
        prompt = [(length * 11 + position * 37 + 3) % vocab for position in range(length)]
        request = {
            "request_id": f"b{length}",
            "arrival_ms": 0,
            "prompt_ids": prompt,
            "output_tokens": budget,
        }
        for variant in VARIANTS:
            engine = _make(tiny, variant)
            recorder = _drive(engine, [[request]])
            _assert_exact(tiny, [request], recorder)
            assert recorder.max_step_commits <= 8


def test_every_prompt_length_from_one_to_768_is_exact(tiny) -> None:
    vocab = int(tiny.config.vocab_size)
    for length in range(1, 769):
        prompt = [(length * 3 + position * 29) % vocab for position in range(length)]
        request = {
            "request_id": f"L{length}",
            "arrival_ms": 0,
            "prompt_ids": prompt,
            "output_tokens": 1,
        }
        for variant in ("optimized", "ablation"):
            engine = _make(tiny, variant)
            recorder = _drive(engine, [[request]])
            _assert_exact(tiny, [request], recorder)
