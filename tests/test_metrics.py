"""Latency and exactness metrics (DESIGN F.4 ``test_metrics.py``)."""

from __future__ import annotations

import pytest

from benchmark.metrics import (
    burst_p95_ttft,
    exact_fraction,
    makespan_ms,
    median,
    p95_nearest_rank,
    pressure_p95_ttft,
    pressure_p95_worst_gap,
    ttfts_ms,
)
from benchmark.replay import TrialRecord


def _trial(
    token_ids: dict[str, list[int]],
    commit_ms: dict[str, list[float]],
    scheduled_arrival_ms: dict[str, float],
) -> TrialRecord:
    return TrialRecord(
        token_ids=token_ids,
        scheduled_arrival_ms=scheduled_arrival_ms,
        commit_ms=commit_ms,
    )


def test_p95_nearest_rank_indices() -> None:
    # n=12 => ceil(11.4) = 12th value.
    assert p95_nearest_rank([float(value) for value in range(1, 13)]) == 12.0
    # n=4 => ceil(3.8) = 4th value.
    assert p95_nearest_rank([1.0, 2.0, 3.0, 4.0]) == 4.0
    # n=20 => ceil(19.0) = 19th value, not the maximum.
    assert p95_nearest_rank([float(value) for value in range(1, 21)]) == 19.0


def test_p95_nearest_rank_sorts_first() -> None:
    assert p95_nearest_rank([9.0, 1.0, 5.0, 3.0]) == 9.0


def test_p95_nearest_rank_empty_raises() -> None:
    with pytest.raises(ValueError, match="at least one"):
        p95_nearest_rank([])


def test_makespan_uses_last_commit_and_earliest_arrival() -> None:
    trial = _trial(
        token_ids={"a": [1, 2], "b": [3]},
        commit_ms={"a": [150.0, 500.0], "b": [200.0]},
        scheduled_arrival_ms={"a": 100.0, "b": 50.0},
    )
    assert makespan_ms(trial) == pytest.approx(450.0)


def test_ttfts_subtracts_the_scheduled_arrival() -> None:
    trial = _trial(
        token_ids={"a": [1], "b": [2]},
        commit_ms={"a": [130.0], "b": [260.0]},
        scheduled_arrival_ms={"a": 100.0, "b": 60.0},
    )
    ttfts = ttfts_ms(trial)
    assert ttfts["a"] == pytest.approx(30.0)
    assert ttfts["b"] == pytest.approx(200.0)
    assert burst_p95_ttft(trial) == pytest.approx(200.0)
    assert pressure_p95_ttft(trial) == pytest.approx(200.0)


def test_pressure_worst_gap_uses_only_steady_streams() -> None:
    trial = _trial(
        token_ids={
            "s0": [0] * 3,
            "s1": [0] * 2,
            "s2": [0] * 3,
            "s3": [0] * 3,
            "long": [0] * 2,
        },
        commit_ms={
            # per-stream maxima: 10, 100, 5, 7
            "s0": [0.0, 10.0, 20.0],
            "s1": [0.0, 100.0],
            "s2": [0.0, 5.0, 10.0],
            "s3": [0.0, 7.0, 14.0],
            # A 1000 ms gap on a long request must not enter the metric.
            "long": [0.0, 1000.0],
        },
        scheduled_arrival_ms={"s0": 0.0, "s1": 0.0, "s2": 0.0, "s3": 0.0, "long": 0.0},
    )
    # sorted maxima [5, 7, 10, 100] -> nearest-rank 4th = 100.
    assert pressure_p95_worst_gap(trial, ["s0", "s1", "s2", "s3"]) == pytest.approx(100.0)


def test_exact_fraction_on_a_partial_match() -> None:
    trial = _trial(
        token_ids={"a": [1, 2], "b": [9]},
        commit_ms={"a": [1.0, 2.0], "b": [1.0]},
        scheduled_arrival_ms={"a": 0.0, "b": 0.0},
    )
    assert exact_fraction(trial, {"a": [1, 2], "b": [3]}) == pytest.approx(0.5)


def test_median_odd_and_even_counts() -> None:
    assert median([3.0, 1.0, 2.0]) == 2.0
    assert median([4.0, 1.0, 3.0, 2.0]) == pytest.approx(2.5)
