"""Random-trace stress sweep for the Milestone 3 engine (marked ``slow``).

Three checks:

1. A sweep of 120 deterministic random traces (seeds 1..120, alternating burst
   and pressure families, 12 to 24 requests each) through the optimized and
   the ablation engine.  Every emitted token list must equal the
   single-request oracle, the commit cap (8 per request per step), the
   eight-active cap, completion for every request and the driver's replay
   deadline are all enforced.
2. One envelope-shaped trace: 24 requests, every prompt 768 tokens, every
   output 64 tokens, all released at time zero, on the tiny model, with the
   real wall clock so the measured cost is reported.
3. A negative check that the driver's 90 s deadline wiring actually raises
   ``ReplayTimeout``.

Timing uses a hybrid clock for the sweep: real time while the engine works,
virtual jumps while the driver waits for a release.  Release waits are
therefore charged to the 90 s deadline (as the judged deadline requires)
without burning wall time.
"""

from __future__ import annotations

import time

import pytest

from benchmark.replay import ReplayTimeout, run_replay
from benchmark.synthetic import make_trace
from tests.helpers.drift_lm import HybridClock
from tests.helpers.tiny_qwen import make_tiny_qwen
from two_clocks.engine import make_engine
from two_clocks.oracle import oracle_generate

TINY_VOCAB = 256
SWEEP_SEEDS = range(1, 121)
COMMIT_CAP = 8
MAX_ACTIVE = 8
ENVELOPE_PROMPT = 768
ENVELOPE_OUTPUT = 64
ENVELOPE_REQUESTS = 24

_ORACLE_MEMO: dict = {}


def _oracle_for(model, request) -> list[int]:
    key = (tuple(request["prompt_ids"]), request["output_tokens"])
    if key not in _ORACLE_MEMO:
        _ORACLE_MEMO[key] = oracle_generate(
            model, request["prompt_ids"], request["output_tokens"], device="cpu"
        ).token_ids
    return _ORACLE_MEMO[key]


def _context(model):
    return type(
        "Context", (), {"target": model, "device": "cpu", "eos_id": 0,
                        "max_active": MAX_ACTIVE}
    )()


@pytest.fixture(scope="module")
def tiny():
    return make_tiny_qwen()


def _assert_replay_exact(model, requests, family, variant) -> dict:
    """Run one trace on a fresh engine and assert the full contract.

    Returns the replay record and the telemetry snapshot for callers that
    want to keep measured counter evidence.  Exactness itself is asserted by
    the caller against the memoized oracle tokens.
    """
    clock = HybridClock()
    engine = make_engine(_context(model), variant)
    record = run_replay(engine, requests, family, clock=clock, sleep=clock.sleep)
    snapshot = engine.telemetry_snapshot()
    for request in requests:
        rid = request["request_id"]
        assert len(record.token_ids[rid]) == request["output_tokens"], (
            f"{variant}/{rid}: {len(record.token_ids[rid])} of "
            f"{request['output_tokens']} tokens emitted"
        )
    assert snapshot["max_commits_per_request_per_step"] <= COMMIT_CAP, snapshot[
        "max_commits_per_request_per_step"
    ]
    assert snapshot["active_max"] <= MAX_ACTIVE, snapshot["active_max"]
    assert snapshot["commits_total"] == sum(
        request["output_tokens"] for request in requests
    )
    return {"record": record, "snapshot": snapshot}


@pytest.mark.slow
def test_replay_deadline_is_wired(tiny):
    """A zero deadline must raise ReplayTimeout, not hang or pass."""
    requests = [
        {"request_id": "d0", "arrival_ms": 0, "prompt_ids": [1] * 40,
         "output_tokens": 2},
        {"request_id": "d1", "arrival_ms": 0, "prompt_ids": [2] * 40,
         "output_tokens": 2},
    ]
    engine = make_engine(_context(tiny), "optimized")
    with pytest.raises(ReplayTimeout):
        run_replay(engine, requests, "burst", deadline_s=0.0)


@pytest.mark.slow
def test_random_trace_sweep_exact_and_capped(tiny):
    observed_commits = 0
    observed_active = 0
    observed_triggers = 0
    for seed in SWEEP_SEEDS:
        family = "burst" if seed % 2 == 0 else "pressure"
        n_requests = 12 + (seed % 13)  # 12..24 requests
        requests = make_trace(seed, family, TINY_VOCAB, n_requests=n_requests)
        if family == "pressure":
            assert len(requests) == max(5, n_requests)
        else:
            assert len(requests) == n_requests

        for variant in ("optimized", "ablation"):
            result = _assert_replay_exact(tiny, requests, family, variant)
            record = result["record"]
            snapshot = result["snapshot"]
            for request in requests:
                rid = request["request_id"]
                expected = _oracle_for(tiny, request)
                assert record.token_ids[rid] == expected, (
                    f"seed {seed} {variant}/{rid} mismatch: "
                    f"engine={record.token_ids[rid]} oracle={expected}"
                )
            observed_commits = max(
                observed_commits, snapshot["max_commits_per_request_per_step"]
            )
            observed_active = max(observed_active, snapshot["active_max"])
            if family == "pressure":
                assert record.trigger_ms is not None, (
                    f"seed {seed}: pressure trigger never fired"
                )
                observed_triggers += 1
                for request in requests:
                    if not request.get("steady"):
                        # Delayed requests were released after the trigger and
                        # still delivered every token.
                        assert record.token_ids[request["request_id"]]
    print(
        f"MEASURED sweep max_commits_per_request_per_step={observed_commits} "
        f"active_max={observed_active} "
        f"pressure_triggers_fired={observed_triggers}"
    )


@pytest.mark.slow
def test_envelope_shaped_trace_wall_time(tiny):
    """24 requests x (prompt 768, output 64), all at time zero, real clock."""
    requests = [
        {
            "request_id": f"env{index}",
            "arrival_ms": 0,
            "prompt_ids": [(index * 11 + position * 7) % TINY_VOCAB
                           for position in range(ENVELOPE_PROMPT)],
            "output_tokens": ENVELOPE_OUTPUT,
        }
        for index in range(ENVELOPE_REQUESTS)
    ]
    walls = {}
    for variant in ("optimized", "ablation"):
        engine = make_engine(_context(tiny), variant)
        start = time.perf_counter()
        record = run_replay(engine, requests, "burst")  # real clock, 90 s cap
        walls[variant] = time.perf_counter() - start
        snapshot = engine.telemetry_snapshot()
        for request in requests:
            rid = request["request_id"]
            expected = _oracle_for(tiny, request)
            assert record.token_ids[rid] == expected, (
                f"envelope {variant}/{rid} diverged from the oracle"
            )
        assert snapshot["max_commits_per_request_per_step"] <= COMMIT_CAP
        assert snapshot["active_max"] <= MAX_ACTIVE
        print(
            f"MEASURED full-envelope wall time ({variant}): "
            f"{walls[variant]:.2f} s for {ENVELOPE_REQUESTS} x "
            f"({ENVELOPE_PROMPT}, {ENVELOPE_OUTPUT})"
        )
    assert walls["optimized"] < 90.0
    assert walls["ablation"] < 90.0
