"""Stress tests for the Milestone 2 baseline (marked ``slow``).

Two long replays:

1. a sweep of 25 random synthetic traces (seeds 100..124, mixed families, up
   to 24 requests each) checking exactness, the commit cap, the active cap,
   the 90 s replay deadline and termination;
2. one worst-case-envelope trace: 24 requests, every prompt 768 tokens, every
   output 64 tokens, all released simultaneously.

Timing uses a hybrid clock: real time while the engine works, virtual jumps
while the driver waits for a release.  Release waits are therefore charged to
the 90 s deadline (as the judged deadline requires) without slowing the wall
clock.
"""

from __future__ import annotations

import time

import pytest

from benchmark.replay import run_replay
from benchmark.synthetic import make_trace
from two_clocks.baseline import BaselineEngine
from two_clocks.oracle import oracle_generate
from two_clocks.request import Phase

TINY_VOCAB = 256
WORST_PROMPT = 768
WORST_OUTPUT = 64
SWEEP_SEEDS = range(100, 125)


class HybridClock:
    """Real time while the engine works; virtual jumps while the driver sleeps."""

    def __init__(self) -> None:
        self._virtual = 0.0
        self._last = time.perf_counter()

    def __call__(self) -> float:
        now = time.perf_counter()
        self._virtual += now - self._last
        self._last = now
        return self._virtual

    def sleep(self, seconds: float) -> None:
        self._virtual += max(0.0, seconds)
        self._last = time.perf_counter()


class InstrumentedEngine:
    """Wrap an engine to observe the callback and admission contract.

    ``max_active`` is measured by inspecting the wrapped engine's slot table
    at every emit and at every step boundary; a request is active while it
    occupies a slot and is not yet DONE.  ``max_commits_per_step`` counts
    emits per (step, request) around the driver's own callback.
    """

    def __init__(self, engine, step_limit: int = 100000) -> None:
        self.engine = engine
        self.step_limit = step_limit
        self.steps = 0
        self.max_active = 0
        self.max_commits_per_step = 0
        self.emitted: dict[str, list[int]] = {}

    def _observe_active(self) -> int:
        slots = getattr(self.engine, "slots", None)
        if slots is None:
            return 0
        active = sum(
            1
            for slot in slots
            if slot is not None and getattr(slot, "phase", None) is not Phase.DONE
        )
        if active > self.max_active:
            self.max_active = active
        return active

    def step(self, arrivals: list[dict], emit) -> None:
        self.steps += 1
        if self.steps > self.step_limit:
            raise AssertionError(
                f"engine exceeded {self.step_limit} steps without completing "
                "every request (possible deadlock or lost completion)"
            )
        self._observe_active()
        counts: dict[str, int] = {}

        def wrapped(request_id: str, token: int) -> None:
            counts[request_id] = counts.get(request_id, 0) + 1
            self.emitted.setdefault(request_id, []).append(int(token))
            self._observe_active()
            emit(request_id, token)

        self.engine.step(arrivals, wrapped)
        if counts:
            self.max_commits_per_step = max(
                self.max_commits_per_step, max(counts.values())
            )
        self._observe_active()


def _oracle(model, cache: dict, prompt: list[int], output_tokens: int) -> list[int]:
    key = (tuple(prompt), output_tokens)
    if key not in cache:
        cache[key] = oracle_generate(
            model, prompt, output_tokens, device="cpu"
        ).token_ids
    return cache[key]


def _step_limit_for(requests: list[dict]) -> int:
    """Generous multiple of the work one replay can possibly need."""
    chunks = sum((len(request["prompt_ids"]) + 127) // 128 for request in requests)
    tokens = sum(int(request["output_tokens"]) for request in requests)
    return 4 * (chunks + tokens + len(requests)) + 100


def _run_replay(model, requests: list[dict], family: str) -> tuple:
    clock = HybridClock()
    engine = InstrumentedEngine(
        BaselineEngine(model, "cpu", 0), step_limit=_step_limit_for(requests)
    )
    start = time.perf_counter()
    record = run_replay(engine, requests, family, clock=clock, sleep=clock.sleep)
    wall_s = time.perf_counter() - start
    return record, engine, clock, wall_s


def _assert_trace_exact(model, cache, requests, family) -> tuple:
    """Full contract check for one trace; returns (record, engine, clock)."""
    record, engine, clock, wall_s = _run_replay(model, requests, family)
    for request in requests:
        rid = request["request_id"]
        budget = int(request["output_tokens"])
        got = record.token_ids.get(rid)
        assert got is not None, f"{rid} never completed (missing completion)"
        assert len(got) == budget, (
            f"{rid} emitted {len(got)} tokens, budget is {budget}"
        )
        assert len(record.commit_ms[rid]) == budget
        expected = _oracle(model, cache, request["prompt_ids"], budget)
        if got != expected:
            first = next(
                (i for i, (a, b) in enumerate(zip(got, expected)) if a != b), None
            )
            pytest.fail(
                f"{rid} differs from the oracle at position {first}: "
                f"got {got[: first + 1]} expected {expected[: first + 1]}"
            )
    assert engine.emitted == dict(record.token_ids), (
        "engine emission log disagrees with the driver record"
    )
    assert engine.max_active <= 8, (
        f"engine held {engine.max_active} active requests at once"
    )
    assert engine.max_commits_per_step <= 8, (
        f"a request committed {engine.max_commits_per_step} tokens in one step"
    )
    assert clock() * 1000.0 < 90_000.0, (
        f"replay exceeded the 90 s deadline (clock elapsed {clock() * 1000.0:.0f} ms)"
    )
    print(
        f"MEASURED family={family} n={len(requests)} "
        f"max_active={engine.max_active} "
        f"max_commits_per_step={engine.max_commits_per_step} "
        f"replay_ms={clock() * 1000.0:.0f} wall_s={wall_s:.2f}"
    )
    return record, engine, clock


@pytest.fixture(scope="module")
def oracle_cache() -> dict:
    """Per-module oracle memo (the tiny model is seeded, hence deterministic)."""
    return {}


@pytest.mark.slow
def test_sweep_of_random_traces(tiny_model, oracle_cache):
    max_active_seen = 0
    max_commits_seen = 0
    for seed in SWEEP_SEEDS:
        family = "burst" if seed % 2 == 0 else "pressure"
        n_requests = 12 + (seed % 13)  # seeds 100..124 give 21..24 requests
        requests = make_trace(seed, family, TINY_VOCAB, n_requests=n_requests)
        assert len(requests) == max(5, n_requests)
        record, engine, _clock = _assert_trace_exact(
            tiny_model, oracle_cache, requests, family
        )
        max_active_seen = max(max_active_seen, engine.max_active)
        max_commits_seen = max(max_commits_seen, engine.max_commits_per_step)
        if family == "pressure":
            steady_ids = [
                request["request_id"] for request in requests if request.get("steady")
            ]
            assert record.trigger_ms is not None
            assert all(record.token_ids[rid] for rid in steady_ids)
    assert max_active_seen <= 8
    assert max_commits_seen <= 8
    print(
        f"MEASURED sweep max_active={max_active_seen} "
        f"max_commits_per_step={max_commits_seen}"
    )


@pytest.mark.slow
def test_worst_case_envelope_trace(tiny_model, oracle_cache):
    base = [index % TINY_VOCAB for index in range(WORST_PROMPT)]
    requests = []
    for index in range(24):
        prompt = list(base)
        # Distinct prompts with a shared 764-token prefix: same envelope
        # maximum, and the shared prefix must not leak state between requests.
        prompt[index] = (prompt[index] + 1) % TINY_VOCAB
        requests.append(
            {
                "request_id": f"w{index}",
                "arrival_ms": 0,
                "prompt_ids": prompt,
                "output_tokens": WORST_OUTPUT,
            }
        )

    record, engine, _clock = _assert_trace_exact(
        tiny_model, oracle_cache, requests, "burst"
    )
    assert len(record.token_ids) == 24
    assert all(
        len(tokens) == WORST_OUTPUT for tokens in record.token_ids.values()
    ), "every request must stream its full 64-token budget"
    assert engine.max_active <= 8
    assert engine.max_commits_per_step <= 8
