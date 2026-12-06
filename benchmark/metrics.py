"""Latency and exactness metrics for trial records."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from benchmark.replay import TrialRecord


def p95_nearest_rank(values: Sequence[float]) -> float:
    """Nearest-rank 95th percentile.

    Sort ascending and take the one-based index ``ceil(0.95 * n)``: n=12 is
    the 12th value, n=4 the 4th, n=20 the 19th.
    """
    n = len(values)
    if n == 0:
        raise ValueError("p95_nearest_rank needs at least one value")
    rank = math.ceil(0.95 * n)
    ordered = sorted(float(value) for value in values)
    return ordered[rank - 1]


def _first(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("request has no commits")
    return float(values[0])


def ttfts_ms(trial: TrialRecord) -> dict[str, float]:
    """Time to first token per request, measured from its scheduled release."""
    result: dict[str, float] = {}
    for rid, commits in trial.commit_ms.items():
        result[rid] = _first(commits) - float(trial.scheduled_arrival_ms[rid])
    return result


def burst_p95_ttft(trial: TrialRecord) -> float:
    return p95_nearest_rank(list(ttfts_ms(trial).values()))


def pressure_p95_worst_gap(
    trial: TrialRecord, steady_ids: Sequence[str]
) -> float:
    """Nearest-rank p95 of each steady stream's largest consecutive gap."""
    maxima: list[float] = []
    for rid in steady_ids:
        commits = trial.commit_ms.get(rid, [])
        if len(commits) < 2:
            maxima.append(0.0)
            continue
        largest = max(
            float(commits[index + 1]) - float(commits[index])
            for index in range(len(commits) - 1)
        )
        maxima.append(largest)
    return p95_nearest_rank(maxima)


def pressure_p95_ttft(trial: TrialRecord) -> float:
    return p95_nearest_rank(list(ttfts_ms(trial).values()))


def makespan_ms(trial: TrialRecord) -> float:
    """Last commit over all requests minus the earliest scheduled arrival."""
    last = None
    for commits in trial.commit_ms.values():
        if not commits:
            continue
        value = float(commits[-1])
        if last is None or value > last:
            last = value
    if last is None:
        raise ValueError("trial has no commits")
    earliest = min(float(value) for value in trial.scheduled_arrival_ms.values())
    return last - earliest


def exact_fraction(
    trial: TrialRecord, reference: Mapping[str, Sequence[int]]
) -> float:
    """Fraction of reference requests whose committed list matches exactly."""
    if not reference:
        raise ValueError("exact_fraction needs a non-empty reference")
    matches = 0
    for rid, expected in reference.items():
        got = trial.token_ids.get(rid)
        if got is not None and list(got) == list(expected):
            matches += 1
    return matches / len(reference)


def median(values: Sequence[float]) -> float:
    n = len(values)
    if n == 0:
        raise ValueError("median needs at least one value")
    ordered = sorted(float(value) for value in values)
    middle = n // 2
    if n % 2 == 1:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0
