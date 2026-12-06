"""Replay driver contract (DESIGN F.4 ``test_replay_driver.py``).

Every test injects a ``clock``/``sleep`` pair and a scripted engine, so the
timing assertions are deterministic and no wall clock is involved.
"""

from __future__ import annotations

import numpy as np
import pytest

from benchmark.replay import CallbackViolation, ReplayTimeout, run_replay


class FakeClock:
    """Monotonic clock in seconds advanced only by ``sleep`` or the engine."""

    def __init__(self) -> None:
        self.t = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.t += seconds


class JumpClock:
    """Advances one second on every reading (used to trip the deadline)."""

    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        value = self.t
        self.t += 1.0
        return value


class StepEngine:
    """Emit one token per active request per step; optionally advance time."""

    def __init__(self, clock: FakeClock, ms_per_step: float = 1.0) -> None:
        self.clock = clock
        self.ms_per_step = ms_per_step
        self.state: dict[str, list[int]] = {}
        self.steps = 0
        self.step_log: list[dict] = []

    def step(self, arrivals: list[dict], emit) -> None:
        self.steps += 1
        self.step_log.append(
            {
                "t_ms": self.clock.t * 1000.0,
                "arrivals": [dict(arrival) for arrival in arrivals],
            }
        )
        if self.ms_per_step:
            self.clock.t += self.ms_per_step / 1000.0
        for arrival in arrivals:
            self.state[arrival["request_id"]] = [0, int(arrival["output_tokens"])]
        for request_id, (count, budget) in list(self.state.items()):
            if count < budget:
                emit(request_id, 0)
                self.state[request_id][0] += 1


class WeightedStepEngine(StepEngine):
    """Like ``StepEngine`` but emits ``weights[rid]`` tokens per step."""

    def __init__(
        self, clock: FakeClock, weights: dict[str, int], ms_per_step: float = 1.0
    ) -> None:
        super().__init__(clock, ms_per_step=ms_per_step)
        self.weights = weights

    def step(self, arrivals: list[dict], emit) -> None:
        self.steps += 1
        self.step_log.append(
            {
                "t_ms": self.clock.t * 1000.0,
                "arrivals": [dict(arrival) for arrival in arrivals],
            }
        )
        if self.ms_per_step:
            self.clock.t += self.ms_per_step / 1000.0
        for arrival in arrivals:
            self.state[arrival["request_id"]] = [0, int(arrival["output_tokens"])]
        for request_id, (count, budget) in list(self.state.items()):
            for _ in range(self.weights.get(request_id, 1)):
                if count < budget:
                    emit(request_id, 0)
                    count += 1
            self.state[request_id][0] = count


class ActionEngine:
    """Run a scripted action inside each step."""

    def __init__(self, action) -> None:
        self.action = action
        self.steps = 0

    def step(self, arrivals: list[dict], emit) -> None:
        self.steps += 1
        self.action(self.steps, arrivals, emit)


def _request(
    request_id: str, arrival_ms: float, output_tokens: int, steady: bool | None = None
) -> dict:
    request = {
        "request_id": request_id,
        "arrival_ms": arrival_ms,
        "prompt_ids": [1, 2],
        "output_tokens": output_tokens,
    }
    if steady is not None:
        request["steady"] = steady
    return request


def test_release_order_is_scheduled_time_then_fixture_index() -> None:
    requests = [
        _request("e0", 5.0, 1, steady=True),
        _request("e1", 0.0, 1),
        _request("e2", 5.0, 1),
        _request("e3", 0.0, 1),
    ]
    clock = FakeClock()
    engine = StepEngine(clock, ms_per_step=1.0)

    record = run_replay(
        engine, requests, "burst", clock=clock, sleep=clock.sleep
    )

    released = [
        [arrival["request_id"] for arrival in step["arrivals"]]
        for step in engine.step_log
    ]
    assert released == [["e1", "e3"], ["e0", "e2"]]
    # The driver never forwards the fixture-only cohort label.
    assert all(
        "steady" not in arrival
        for step in engine.step_log
        for arrival in step["arrivals"]
    )
    assert record.scheduled_arrival_ms == {
        "e0": 5.0,
        "e1": 0.0,
        "e2": 5.0,
        "e3": 0.0,
    }


def test_driver_sleeps_when_idle_and_stops_after_last_budget() -> None:
    requests = [_request("a", 0.0, 1), _request("b", 5.0, 1)]
    clock = FakeClock()
    engine = StepEngine(clock, ms_per_step=1.0)

    record = run_replay(
        engine, requests, "burst", clock=clock, sleep=clock.sleep
    )

    # One step at t=0, then idle until the next release at 5 ms.
    assert clock.sleeps == [pytest.approx(0.004)]
    assert [step["t_ms"] for step in engine.step_log] == [0.0, pytest.approx(5.0)]
    # Exactly one step per budget; the driver must not run an extra step.
    assert record.steps == engine.steps == 2


def test_pressure_trigger_and_delayed_releases() -> None:
    requests = [
        _request(f"s{index}", 0.0, 12, steady=True) for index in range(4)
    ]
    requests.extend(
        [
            _request("p0", 0.0, 2, steady=False),
            _request("p1", 2.5, 2, steady=False),
        ]
    )
    clock = FakeClock()
    # s0 commits two tokens per step, so it reaches 4 at t=2 ms while the other
    # steady streams reach 4 only at t=4 ms.  The trigger must be the *first*
    # steady 4th commit (s0's), not a later one.
    engine = WeightedStepEngine(
        clock, weights={"s0": 2}, ms_per_step=1.0
    )

    record = run_replay(
        engine, requests, "pressure", clock=clock, sleep=clock.sleep
    )

    assert record.trigger_ms == pytest.approx(2.0)
    assert record.commit_ms["s0"][3] == pytest.approx(record.trigger_ms)
    fourth_commits = [record.commit_ms[f"s{index}"][3] for index in range(4)]
    assert min(fourth_commits) == pytest.approx(record.trigger_ms)
    assert record.commit_ms["s1"][3] > record.trigger_ms

    # Delayed release = trigger_ms + fractional offset.
    assert record.scheduled_arrival_ms["p0"] == pytest.approx(2.0)
    assert record.scheduled_arrival_ms["p1"] == pytest.approx(4.5)
    assert isinstance(record.scheduled_arrival_ms["p1"], float)
    assert record.scheduled_arrival_ms["p1"] != int(record.scheduled_arrival_ms["p1"])

    # Every request receives its full budget.
    assert {rid: len(tokens) for rid, tokens in record.token_ids.items()} == {
        "s0": 12,
        "s1": 12,
        "s2": 12,
        "s3": 12,
        "p0": 2,
        "p1": 2,
    }
    # Before the trigger, the engine saw only the steady streams.
    assert [arrival["request_id"] for arrival in engine.step_log[0]["arrivals"]] == [
        "s0",
        "s1",
        "s2",
        "s3",
    ]


def test_replay_timeout_when_deadline_passes() -> None:
    requests = [_request("a", 0.0, 1)]
    engine = ActionEngine(lambda _step, _arrivals, _emit: None)

    with pytest.raises(ReplayTimeout, match="deadline"):
        run_replay(
            engine,
            requests,
            "burst",
            clock=JumpClock(),
            sleep=lambda _seconds: None,
            deadline_s=0.5,
        )


def _violation_case(name: str):
    if name == "unknown_id":
        requests = [_request("a", 0.0, 1)]

        def action(step_number, _arrivals, emit):
            if step_number == 1:
                emit("nope", 0)

        return "burst", requests, "unknown request", action

    if name == "unreleased_id":
        requests = [
            _request("s0", 0.0, 12, steady=True),
            _request("p0", 0.0, 1, steady=False),
        ]

        def action(step_number, _arrivals, emit):
            if step_number == 1:
                emit("p0", 0)

        return "pressure", requests, "unreleased request", action

    if name == "bool_token":
        requests = [_request("a", 0.0, 1)]

        def action(step_number, _arrivals, emit):
            if step_number == 1:
                emit("a", True)

        return "burst", requests, "non-int token", action

    if name == "numpy_token":
        requests = [_request("a", 0.0, 1)]

        def action(step_number, _arrivals, emit):
            if step_number == 1:
                emit("a", np.int64(3))

        return "burst", requests, "non-int token", action

    if name == "commit_cap":
        requests = [_request("a", 0.0, 64)]

        def action(step_number, _arrivals, emit):
            if step_number == 1:
                for _ in range(9):
                    emit("a", 0)

        return "burst", requests, "more than 8 commits", action

    if name == "past_output_tokens":
        requests = [_request("a", 0.0, 1)]

        def action(step_number, _arrivals, emit):
            if step_number == 1:
                emit("a", 0)
                emit("a", 0)

        return "burst", requests, "completed request", action

    if name == "after_completion":
        requests = [_request("a", 0.0, 1), _request("b", 0.0, 3)]

        def action(step_number, _arrivals, emit):
            if step_number == 1:
                emit("a", 0)
                emit("b", 0)
            elif step_number == 2:
                emit("a", 0)

        return "burst", requests, "completed request", action

    raise AssertionError(f"unknown case {name}")


@pytest.mark.parametrize(
    "case",
    [
        "unknown_id",
        "unreleased_id",
        "bool_token",
        "numpy_token",
        "commit_cap",
        "past_output_tokens",
        "after_completion",
    ],
)
def test_callback_violations(case: str) -> None:
    family, requests, needle, action = _violation_case(case)
    clock = FakeClock()
    engine = ActionEngine(action)

    with pytest.raises(CallbackViolation, match=needle):
        run_replay(
            engine, requests, family, clock=clock, sleep=clock.sleep
        )
