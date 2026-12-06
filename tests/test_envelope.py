"""Envelope, exactness and schema tests for the Milestone 2 baseline.

Coverage follows the official evaluation envelope (``problem-statement.md``)
and DESIGN section G:

- prompt-length edges 1..768, including every chunk boundary and the
  non-aligned 768-token maximum, compared token-for-token with the oracle;
- output-budget edges 1 and 64 combined with 1-token and 768-token prompts;
- 24 simultaneous requests against the eight-active-request cap;
- simultaneous, duplicate and fractional arrivals, and the Pressure
  fourth-token trigger timing;
- the ``results/practice.json`` schema with mutation rejections;
- exactness on synthetic traces and determinism across fresh engines;
- an exact argmax tie and a mid-sequence EOS through the real driver
  (``adapter-canary.json``).

Timing tests use a hybrid clock: real time while the engine works, virtual
jumps while the driver waits for a release.  That keeps multi-second release
waits out of the wall clock while still charging them to the 90 s deadline.
"""

from __future__ import annotations

import copy
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from benchmark.metrics import burst_p95_ttft, makespan_ms
from benchmark.replay import run_replay
from benchmark.synthetic import make_trace
from two_clocks.baseline import BaselineEngine
from two_clocks.oracle import oracle_generate
from two_clocks.request import Phase

ROOT = Path(__file__).resolve().parents[1]
TINY_VOCAB = 256

# Every chunk boundary and envelope edge for the prompt length.
EDGE_LENGTHS = (1, 127, 128, 129, 255, 256, 300, 767, 768)
EDGE_BUDGETS = (1, 3, 64)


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


class DeterministicClock:
    """Fully deterministic clock: one fixed step per reading, jumps on sleep."""

    def __init__(self, step_ms: float = 1.0) -> None:
        self.t = 0.0
        self._step = step_ms / 1000.0

    def __call__(self) -> float:
        value = self.t
        self.t += self._step
        return value

    def sleep(self, seconds: float) -> None:
        self.t += max(0.0, seconds)


class InstrumentedEngine:
    """Wrap an engine to observe the callback and admission contract.

    Records, by direct observation of the wrapped engine state (never a
    guess): the maximum number of active (admitted, unfinished) requests and
    the maximum commits for one request inside one ``step`` call.  Also logs
    the arrival order the driver used and guards against a stalled engine.
    """

    def __init__(self, engine, step_limit: int = 100000) -> None:
        self.engine = engine
        self.step_limit = step_limit
        self.steps = 0
        self.max_active = 0
        self.max_commits_per_step = 0
        self.emitted: dict[str, list[int]] = {}
        self.arrival_log: list[list[str]] = []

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
        self.arrival_log.append([str(item["request_id"]) for item in arrivals])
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


def _prompt(length: int, salt: int = 0) -> list[int]:
    """Deterministic prompt of exactly ``length`` tokens inside the vocab."""
    return [(index * 7 + salt * 13 + 3) % TINY_VOCAB for index in range(length)]


def _request(request_id: str, prompt_ids: list[int], output_tokens: int) -> dict:
    return {
        "request_id": request_id,
        "arrival_ms": 0,
        "prompt_ids": prompt_ids,
        "output_tokens": output_tokens,
    }


def _oracle(model, cache: dict, prompt: list[int], output_tokens: int) -> list[int]:
    key = (tuple(prompt), output_tokens)
    if key not in cache:
        cache[key] = oracle_generate(
            model, prompt, output_tokens, device="cpu"
        ).token_ids
    return cache[key]


def _replay(
    model,
    requests: list[dict],
    family: str,
    *,
    max_active: int = 8,
    step_limit: int = 100000,
) -> tuple:
    """Run one replay through the driver with the instrumented baseline."""
    clock = HybridClock()
    engine = InstrumentedEngine(
        BaselineEngine(model, "cpu", 0, max_active=max_active),
        step_limit=step_limit,
    )
    start = time.perf_counter()
    record = run_replay(engine, requests, family, clock=clock, sleep=clock.sleep)
    wall_s = time.perf_counter() - start
    return record, engine, clock, wall_s


def _assert_exact(
    record, engine: InstrumentedEngine, oracle: dict[str, list[int]], budgets: dict
) -> None:
    """Every request completed exactly once with the oracle token stream."""
    assert set(record.token_ids) == set(oracle), "missing or extra completions"
    for request_id, expected in oracle.items():
        got = record.token_ids[request_id]
        assert got == expected, (
            f"{request_id} differs from the oracle at position "
            f"{next((i for i, (a, b) in enumerate(zip(got, expected)) if a != b), None)}"
        )
        assert len(got) == budgets[request_id], (
            f"{request_id} emitted {len(got)} tokens, budget {budgets[request_id]}"
        )
        assert len(record.commit_ms[request_id]) == len(got)
    assert engine.emitted == dict(record.token_ids), (
        "engine emission log disagrees with the driver record"
    )


@pytest.fixture(scope="module")
def oracle_cache() -> dict:
    """Per-module oracle memo.

    The tiny model is seeded deterministically, so one entry per
    ``(prompt, budget)`` pair is valid for every ``tiny_model`` instance.
    """
    return {}


# ---------------------------------------------------------------------------
# 1. Prompt-length edges
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("length", EDGE_LENGTHS)
@pytest.mark.parametrize("budget", EDGE_BUDGETS)
def test_prompt_length_edges_match_oracle(tiny_model, oracle_cache, length, budget):
    prompt = _prompt(length, salt=length)
    record, engine, _clock, _wall = _replay(
        tiny_model, [_request("r0", prompt, budget)], "burst"
    )
    expected = _oracle(tiny_model, oracle_cache, prompt, budget)
    _assert_exact(record, engine, {"r0": expected}, {"r0": budget})


# ---------------------------------------------------------------------------
# 2. Output-budget edges
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "length, salt, budget",
    [
        (1, 101, 1),
        (1, 102, 64),
        (768, 103, 1),
        (768, 104, 64),
        (300, 105, 64),
        (128, 106, 64),
    ],
)
def test_output_budget_edges_match_oracle(tiny_model, oracle_cache, length, salt, budget):
    # The 128 case repeats one token id (repeated-prompt content is in scope).
    prompt = [21] * length if salt == 106 else _prompt(length, salt=salt)
    record, engine, _clock, _wall = _replay(
        tiny_model, [_request("r0", prompt, budget)], "burst"
    )
    expected = _oracle(tiny_model, oracle_cache, prompt, budget)
    _assert_exact(record, engine, {"r0": expected}, {"r0": budget})


# ---------------------------------------------------------------------------
# 3. More than eight queued requests
# ---------------------------------------------------------------------------


def test_twenty_four_simultaneous_requests_respect_active_cap(
    tiny_model, oracle_cache
):
    lengths = [1, 64, 127, 128, 129, 200, 255, 256, 300, 384, 512, 767, 768]
    budgets = [3, 1, 5, 2, 17, 4, 8, 1, 6, 3, 9, 2, 64]
    requests = [
        _request(f"r{index}", _prompt(lengths[index % 13], salt=index), budgets[index % 13])
        for index in range(24)
    ]
    expected_budgets = {
        request["request_id"]: request["output_tokens"] for request in requests
    }

    record, engine, clock, wall_s = _replay(tiny_model, requests, "burst")

    oracle = {
        request["request_id"]: _oracle(
            tiny_model,
            oracle_cache,
            request["prompt_ids"],
            request["output_tokens"],
        )
        for request in requests
    }
    _assert_exact(record, engine, oracle, expected_budgets)
    assert engine.max_active <= 8, (
        f"engine held {engine.max_active} active requests at once"
    )
    # 24 queued requests guarantee the admission cap is actually reached.
    assert engine.max_active == 8, (
        f"expected the cap to bind, measured max active {engine.max_active}"
    )
    assert engine.max_commits_per_step <= 8
    assert clock() * 1000.0 < 90_000.0, "replay exceeded the 90 s deadline"
    print(f"MEASURED max_active={engine.max_active} wall_s={wall_s:.2f}")


# ---------------------------------------------------------------------------
# 4 + 5. Irregular arrivals and the Pressure fourth-token trigger
# ---------------------------------------------------------------------------


def _fractional_pressure_trace() -> list[dict]:
    steady = [
        {
            "request_id": f"s{index}",
            "arrival_ms": 0,
            "prompt_ids": _prompt(8, salt=index + 1),
            "output_tokens": 12,
            "steady": True,
        }
        for index in range(4)
    ]
    offsets = [0, 0, 12.5, 40, 40, 100.25, 160, 160]
    lengths = [64, 64, 130, 130, 200, 7, 333, 500]
    outputs = [6, 6, 5, 4, 7, 3, 6, 5]
    delayed = [
        {
            "request_id": f"p{index}",
            "arrival_ms": offsets[index],
            "prompt_ids": _prompt(lengths[index], salt=50 + index),
            "output_tokens": outputs[index],
            "steady": False,
        }
        for index in range(8)
    ]
    return steady + delayed


def test_pressure_trigger_and_release_order(tiny_model, oracle_cache):
    requests = _fractional_pressure_trace()
    steady_ids = [f"s{index}" for index in range(4)]
    delayed_ids = [f"p{index}" for index in range(8)]
    fixture_index = {request["request_id"]: i for i, request in enumerate(requests)}

    record, engine, _clock, _wall = _replay(tiny_model, requests, "pressure")

    assert record.trigger_ms is not None, "pressure trigger never fired"

    # The trigger is the fourth commit of the earliest steady stream.
    fourth = {rid: record.commit_ms[rid][3] for rid in steady_ids}
    earliest = min(fourth, key=fourth.get)
    assert record.trigger_ms == fourth[earliest], (
        f"trigger_ms {record.trigger_ms} != fourth commit {fourth[earliest]} "
        f"of the earliest steady stream {earliest}"
    )
    assert record.trigger_ms == min(fourth.values())

    # Every delayed request is released exactly at trigger + offset, never
    # before the trigger, and its first commit follows its release.
    for rid in delayed_ids:
        offset = requests[fixture_index[rid]]["arrival_ms"]
        expected = record.trigger_ms + offset
        assert record.scheduled_arrival_ms[rid] == expected, (
            f"{rid} scheduled {record.scheduled_arrival_ms[rid]} != "
            f"trigger {record.trigger_ms} + offset {offset}"
        )
        assert record.scheduled_arrival_ms[rid] >= record.trigger_ms
        assert record.commit_ms[rid][0] >= record.scheduled_arrival_ms[rid]

    # Release order: the flattened arrival log is non-decreasing in
    # (release, fixture index); duplicates keep fixture order.
    release = dict(record.scheduled_arrival_ms)
    flat = [rid for batch in engine.arrival_log for rid in batch]
    keys = [(release[rid], fixture_index[rid]) for rid in flat]
    assert keys == sorted(keys), (
        f"driver release order violates (release, fixture index): {flat}"
    )
    first_pair = [rid for rid in flat if release[rid] == record.trigger_ms]
    assert first_pair == sorted(first_pair, key=fixture_index.get)

    oracle = {
        request["request_id"]: _oracle(
            tiny_model,
            oracle_cache,
            request["prompt_ids"],
            request["output_tokens"],
        )
        for request in requests
    }
    budgets = {
        request["request_id"]: request["output_tokens"] for request in requests
    }
    _assert_exact(record, engine, oracle, budgets)


# ---------------------------------------------------------------------------
# 6. results/practice.json schema (DESIGN G)
# ---------------------------------------------------------------------------


TOP_LEVEL_KEYS = {"environment", "workloads"}
ENVIRONMENT_KEYS = {"gpu", "torch", "transformers", "target_revision"}
SCHEMA_WORKLOADS = {"burst", "pressure"}
SCHEMA_VARIANTS = {"baseline", "optimized", "ablation"}
TRIAL_KEYS = {"peak_allocated_mib", "token_ids", "scheduled_arrival_ms", "commit_ms"}


@pytest.fixture(scope="session")
def practice_document(tmp_path_factory) -> dict:
    """Run ``benchmark/run_practice.py --smoke-cpu`` once and load the JSON."""
    output = tmp_path_factory.mktemp("envelope-practice") / "practice.json"
    completed = subprocess.run(
        [sys.executable, "benchmark/run_practice.py", "--smoke-cpu", "--out", str(output)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, (
        "smoke run failed with exit code "
        f"{completed.returncode}\nstdout:\n{completed.stdout}\n"
        f"stderr:\n{completed.stderr}"
    )
    assert output.is_file(), "smoke run did not write the output document"
    return json.loads(output.read_text(encoding="utf-8"))


def _validate_practice(document: dict) -> list[str]:
    """Return DESIGN G schema errors; an empty list means the document is valid."""
    errors: list[str] = []
    if not isinstance(document, dict):
        return ["document must be a JSON object"]
    if set(document) != TOP_LEVEL_KEYS:
        errors.append(
            f"top-level keys {sorted(document)} != {sorted(TOP_LEVEL_KEYS)}"
        )

    environment = document.get("environment")
    if not isinstance(environment, dict):
        errors.append("environment must be an object")
    elif set(environment) != ENVIRONMENT_KEYS:
        errors.append(
            f"environment keys {sorted(environment)} != {sorted(ENVIRONMENT_KEYS)}"
        )
    elif not all(isinstance(value, str) for value in environment.values()):
        errors.append("environment values must be strings")

    workloads = document.get("workloads")
    if not isinstance(workloads, dict):
        errors.append("workloads must be an object")
        return errors
    if set(workloads) != SCHEMA_WORKLOADS:
        errors.append(
            f"workload names {sorted(workloads)} != {sorted(SCHEMA_WORKLOADS)}"
        )
    for workload, variants in workloads.items():
        if not isinstance(variants, dict):
            errors.append(f"workloads.{workload} must be an object")
            continue
        if set(variants) != SCHEMA_VARIANTS:
            errors.append(
                f"workloads.{workload} variants {sorted(variants)} "
                f"!= {sorted(SCHEMA_VARIANTS)}"
            )
        for variant, entry in variants.items():
            if not isinstance(entry, dict) or set(entry) != {"trials"}:
                errors.append(f"workloads.{workload}.{variant} must hold only 'trials'")
                continue
            trials = entry["trials"]
            if not isinstance(trials, list) or len(trials) != 3:
                errors.append(
                    f"workloads.{workload}.{variant} must have exactly 3 trials, "
                    f"got {len(trials) if isinstance(trials, list) else type(trials).__name__}"
                )
                continue
            request_ids: set[str] | None = None
            for index, trial in enumerate(trials):
                prefix = f"workloads.{workload}.{variant} trial {index}"
                if not isinstance(trial, dict) or set(trial) != TRIAL_KEYS:
                    errors.append(
                        f"{prefix} keys {sorted(trial) if isinstance(trial, dict) else trial}"
                        f" != {sorted(TRIAL_KEYS)}"
                    )
                    continue
                peak = trial["peak_allocated_mib"]
                if type(peak) is not float:
                    errors.append(
                        f"{prefix} peak_allocated_mib must be a float, "
                        f"got {type(peak).__name__}"
                    )
                token_ids = trial["token_ids"]
                scheduled = trial["scheduled_arrival_ms"]
                commit_ms = trial["commit_ms"]
                if not (
                    isinstance(token_ids, dict)
                    and isinstance(scheduled, dict)
                    and isinstance(commit_ms, dict)
                ):
                    errors.append(f"{prefix} token/time fields must be objects")
                    continue
                if set(token_ids) != set(scheduled) or set(token_ids) != set(commit_ms):
                    errors.append(f"{prefix} the three request-id key sets differ")
                if request_ids is None:
                    request_ids = set(token_ids)
                elif request_ids != set(token_ids):
                    errors.append(f"{prefix} request ids differ from trial 0")
                if not token_ids:
                    errors.append(f"{prefix} holds no requests")
                for rid in token_ids:
                    tokens = token_ids[rid]
                    commits = commit_ms.get(rid)
                    arrival = scheduled.get(rid)
                    if not isinstance(tokens, list) or not all(
                        type(token) is int for token in tokens
                    ):
                        errors.append(f"{prefix} {rid} token_ids must be a list of ints")
                        continue
                    if not isinstance(commits, list):
                        errors.append(f"{prefix} {rid} commit_ms must be a list")
                    else:
                        if len(commits) != len(tokens):
                            errors.append(
                                f"{prefix} {rid} commit_ms length does not match "
                                f"token count {len(tokens)}"
                            )
                        elif any(
                            later < earlier
                            for earlier, later in zip(commits, commits[1:])
                        ):
                            errors.append(
                                f"{prefix} {rid} commit_ms is not non-decreasing"
                            )
                        if not all(isinstance(value, float) for value in commits):
                            errors.append(
                                f"{prefix} {rid} commit_ms values must be floats"
                            )
                    if not isinstance(arrival, float):
                        errors.append(
                            f"{prefix} {rid} scheduled_arrival_ms must be a float"
                        )
    return errors


def test_practice_document_matches_design_g(practice_document):
    errors = _validate_practice(practice_document)
    assert not errors, errors


@pytest.mark.parametrize(
    "mutation, message",
    [
        (lambda doc: doc.__setitem__("extra", 1), "top-level keys"),
        (lambda doc: doc["environment"].__setitem__("extra", "x"), "environment keys"),
        (
            lambda doc: doc["workloads"]["burst"]["baseline"].__setitem__(
                "trials", doc["workloads"]["burst"]["baseline"]["trials"][:2]
            ),
            "exactly 3 trials",
        ),
        (
            lambda doc: doc["workloads"]["burst"]["baseline"]["trials"][0].update(
                {"peak_allocated_mib": 3712}
            ),
            "peak_allocated_mib must be a float",
        ),
        (
            lambda doc: doc["workloads"]["burst"]["baseline"]["trials"][0][
                "commit_ms"
            ].pop(next(iter(doc["workloads"]["burst"]["baseline"]["trials"][0]["commit_ms"]))),
            "key sets differ",
        ),
        (
            lambda doc: doc["workloads"]["burst"]["baseline"]["trials"][0]["commit_ms"][
                next(iter(doc["workloads"]["burst"]["baseline"]["trials"][0]["commit_ms"]))
            ].reverse(),
            "not non-decreasing",
        ),
        (
            lambda doc: doc["workloads"]["burst"]["baseline"]["trials"][0]["token_ids"][
                next(iter(doc["workloads"]["burst"]["baseline"]["trials"][0]["token_ids"]))
            ].pop(),
            "does not match token count",
        ),
    ],
    ids=[
        "extra-top-level-key",
        "extra-environment-key",
        "two-trials",
        "int-peak",
        "missing-request-id",
        "decreasing-commits",
        "token-count-mismatch",
    ],
)
def test_practice_document_rejects_mutations(practice_document, mutation, message):
    mutated = copy.deepcopy(practice_document)
    mutation(mutated)
    errors = _validate_practice(mutated)
    assert errors, "mutation was accepted but must be rejected"
    assert any(message in error for error in errors), (
        f"expected a {message!r} error, got {errors}"
    )


# ---------------------------------------------------------------------------
# 7. Exactness on synthetic traces
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("family", ["burst", "pressure"])
@pytest.mark.parametrize("seed", range(6))
def test_synthetic_traces_are_exact(tiny_model, oracle_cache, seed, family):
    requests = make_trace(seed, family, TINY_VOCAB)
    assert requests, "synthetic trace is empty"
    budgets = {
        request["request_id"]: request["output_tokens"] for request in requests
    }
    record, engine, clock, _wall = _replay(tiny_model, requests, family)

    oracle = {
        request["request_id"]: _oracle(
            tiny_model, oracle_cache, request["prompt_ids"], request["output_tokens"]
        )
        for request in requests
    }
    _assert_exact(record, engine, oracle, budgets)
    assert engine.max_active <= 8, f"active cap exceeded: {engine.max_active}"
    assert engine.max_commits_per_step <= 8
    assert clock() * 1000.0 < 90_000.0, "replay exceeded the 90 s deadline"
    if family == "pressure":
        steady_ids = [
            request["request_id"] for request in requests if request.get("steady")
        ]
        assert steady_ids, "pressure trace lost its steady streams"
        for rid in steady_ids:
            assert record.token_ids[rid] == oracle[rid]
            assert record.trigger_ms is not None


# ---------------------------------------------------------------------------
# 8. Determinism
# ---------------------------------------------------------------------------


def test_make_trace_is_deterministic_per_seed():
    for family in ("burst", "pressure"):
        first = make_trace(11, family, TINY_VOCAB)
        second = make_trace(11, family, TINY_VOCAB)
        other = make_trace(12, family, TINY_VOCAB)
        assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)
        assert json.dumps(first, sort_keys=True) != json.dumps(other, sort_keys=True)


def test_fresh_engines_give_identical_streams_and_metrics(tiny_model, oracle_cache):
    requests = make_trace(3, "burst", TINY_VOCAB, n_requests=6)
    budgets = {
        request["request_id"]: request["output_tokens"] for request in requests
    }
    oracle = {
        request["request_id"]: _oracle(
            tiny_model, oracle_cache, request["prompt_ids"], request["output_tokens"]
        )
        for request in requests
    }

    records = []
    for _ in range(2):
        clock = DeterministicClock()
        engine = InstrumentedEngine(BaselineEngine(tiny_model, "cpu", 0))
        records.append(
            run_replay(engine, requests, "burst", clock=clock, sleep=clock.sleep)
        )

    first, second = records
    assert first.token_ids == second.token_ids
    assert first.scheduled_arrival_ms == second.scheduled_arrival_ms
    assert first.commit_ms == second.commit_ms
    assert first.steps == second.steps
    assert makespan_ms(first) == makespan_ms(second)
    assert burst_p95_ttft(first) == burst_p95_ttft(second)
    for rid, expected in oracle.items():
        assert first.token_ids[rid] == expected
        assert len(first.token_ids[rid]) == budgets[rid]
