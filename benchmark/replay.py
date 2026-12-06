"""Shared, model-agnostic replay driver.

The driver owns release scheduling and the callback contract.  It never
imports an engine module: ``run_replay`` accepts any object with
``step(arrivals, emit)``.  Only the immutable commit cap is imported.
"""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass, field

from two_clocks.constants import COMMIT_CAP, REPLAY_DEADLINE_S

WARMUP_REQUESTS: list[dict] = [
    {
        "request_id": "warmup-0",
        "arrival_ms": 0,
        "prompt_ids": [17] * 32,
        "output_tokens": 3,
    },
    {
        "request_id": "warmup-1",
        "arrival_ms": 0,
        "prompt_ids": [21] * 160,
        "output_tokens": 3,
    },
]


class CallbackViolation(RuntimeError):
    """The engine broke the emit contract."""


class ReplayTimeout(RuntimeError):
    """The replay exceeded its wall-clock deadline."""


@dataclass(init=False)
class TrialRecord:
    """One timed replay.

    ``peak_allocated_mib`` is the first field so serialising the record keeps
    the documented key order.  The constructor accepts the field order used by
    ``doc/DESIGN.md`` (token dicts first) and keywords for every field.
    """

    peak_allocated_mib: float = 0.0
    token_ids: dict[str, list[int]] = field(default_factory=dict)
    scheduled_arrival_ms: dict[str, float] = field(default_factory=dict)
    commit_ms: dict[str, list[float]] = field(default_factory=dict)
    trigger_ms: float | None = None
    steps: int = 0

    def __init__(
        self,
        token_ids: dict[str, list[int]] | None = None,
        scheduled_arrival_ms: dict[str, float] | None = None,
        commit_ms: dict[str, list[float]] | None = None,
        peak_allocated_mib: float = 0.0,
        trigger_ms: float | None = None,
        steps: int = 0,
    ) -> None:
        self.peak_allocated_mib = peak_allocated_mib
        self.token_ids = {} if token_ids is None else token_ids
        self.scheduled_arrival_ms = (
            {} if scheduled_arrival_ms is None else scheduled_arrival_ms
        )
        self.commit_ms = {} if commit_ms is None else commit_ms
        self.trigger_ms = trigger_ms
        self.steps = steps


def run_replay(
    engine,
    requests: list[dict],
    family: str,
    *,
    deadline_s: float = REPLAY_DEADLINE_S,
    clock=time.perf_counter,
    sleep=time.sleep,
) -> TrialRecord:
    """Replay ``requests`` through ``engine`` and record every commit."""
    if family not in ("burst", "pressure"):
        raise ValueError(f"unknown family {family!r}")

    entries = [dict(request) for request in requests]
    if not entries:
        return TrialRecord(steps=0)

    steady = [bool(entry.get("steady", False)) for entry in entries]
    n_out = [int(entry["output_tokens"]) for entry in entries]
    offsets = [float(entry["arrival_ms"]) for entry in entries]
    ids = [str(entry["request_id"]) for entry in entries]
    position = {rid: index for index, rid in enumerate(ids)}

    release_ms: dict[str, float | None] = {}
    for index, rid in enumerate(ids):
        if family == "burst":
            release_ms[rid] = offsets[index]
        elif steady[index]:
            release_ms[rid] = offsets[index]
        else:
            release_ms[rid] = None

    counts: dict[str, int] = {rid: 0 for rid in ids}
    token_ids: dict[str, list[int]] = {rid: [] for rid in ids}
    commit_ms: dict[str, list[float]] = {rid: [] for rid in ids}
    sent: set[str] = set()
    trigger_ms: float | None = None
    steps = 0
    t0 = clock()

    def release_of(rid: str) -> float | None:
        release = release_ms[rid]
        if release is None and trigger_ms is not None:
            release = trigger_ms + offsets[position[rid]]
            release_ms[rid] = release
        return release

    def make_emit(step_commits: dict[str, int]):
        def emit(rid: str, token: object) -> None:
            nonlocal trigger_ms
            if rid not in counts:
                raise CallbackViolation(f"emit for unknown request {rid!r}")
            if rid not in sent:
                raise CallbackViolation(f"emit for unreleased request {rid!r}")
            if type(token) is not int:
                raise CallbackViolation(
                    f"emit for {rid!r} used non-int token {type(token).__name__}"
                )
            if counts[rid] >= n_out[position[rid]]:
                raise CallbackViolation(f"emit for completed request {rid!r}")
            if step_commits.get(rid, 0) >= COMMIT_CAP:
                raise CallbackViolation(
                    f"more than {COMMIT_CAP} commits for {rid!r} in one step"
                )
            step_commits[rid] = step_commits.get(rid, 0) + 1
            counts[rid] += 1
            token_ids[rid].append(int(token))
            stamp = (clock() - t0) * 1000.0
            commit_ms[rid].append(stamp)
            index = position[rid]
            if steady[index] and counts[rid] == 4 and trigger_ms is None:
                trigger_ms = stamp

        return emit

    def all_complete() -> bool:
        return all(counts[rid] == n_out[position[rid]] for rid in ids)

    def check_deadline(at_ms: float) -> None:
        if at_ms > deadline_s * 1000.0:
            raise ReplayTimeout(
                f"replay exceeded {deadline_s:.1f} s deadline "
                f"(elapsed {at_ms:.3f} ms)"
            )

    while True:
        now_ms = (clock() - t0) * 1000.0
        check_deadline(now_ms)

        due: list[tuple[float, int]] = []
        for index, rid in enumerate(ids):
            if rid in sent:
                continue
            release = release_of(rid)
            if release is not None and release <= now_ms:
                due.append((release, index))
        due.sort(key=lambda item: (item[0], item[1]))

        if due:
            arrivals = []
            for _, index in due:
                rid = ids[index]
                sent.add(rid)
                arrivals.append(
                    {
                        key: value
                        for key, value in entries[index].items()
                        if key != "steady"
                    }
                )
        else:
            arrivals = None

        active = any(
            rid in sent and counts[rid] < n_out[position[rid]] for rid in ids
        )

        if arrivals is not None:
            engine.step(arrivals, make_emit({}))
            steps += 1
            check_deadline((clock() - t0) * 1000.0)
            if all_complete():
                break
            continue

        if active:
            engine.step([], make_emit({}))
            steps += 1
            check_deadline((clock() - t0) * 1000.0)
            if all_complete():
                break
            continue

        # Nothing released still owes tokens.
        if len(sent) == len(entries):
            break

        next_release: float | None = None
        for rid in ids:
            if rid in sent:
                continue
            release = release_of(rid)
            if release is not None and (
                next_release is None or release < next_release
            ):
                next_release = release

        if next_release is None:
            raise RuntimeError("pressure trigger never fired")

        # Never sleep past the deadline: wake at the deadline so the next
        # iteration's check raises ``ReplayTimeout``.
        idle_s = max(0.0, next_release - now_ms) / 1000.0
        remaining_s = max(0.0, deadline_s - now_ms / 1000.0)
        sleep(min(idle_s, remaining_s))

    ordered = {rid: token_ids[rid] for rid in ids}
    scheduled = {rid: float(release_ms[rid]) for rid in ids}
    commits = {rid: commit_ms[rid] for rid in ids}
    return TrialRecord(
        token_ids=ordered,
        scheduled_arrival_ms=scheduled,
        commit_ms=commits,
        trigger_ms=trigger_ms,
        steps=steps,
    )


def run_variant(
    make,
    requests: list[dict],
    family: str,
    *,
    trials: int = 3,
    cuda: bool,
) -> list[TrialRecord]:
    """Warm up once, then run ``trials`` timed replays on fresh engines."""
    if cuda:
        import torch

    warm = make()
    run_replay(warm, WARMUP_REQUESTS, "burst")
    del warm
    gc.collect()
    if cuda:
        torch.cuda.empty_cache()

    records: list[TrialRecord] = []
    for _ in range(trials):
        engine = make()
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        record = run_replay(engine, requests, family)
        if cuda:
            torch.cuda.synchronize()
            record.peak_allocated_mib = float(
                torch.cuda.max_memory_allocated() / 2**20
            )
        records.append(record)
        del engine
        gc.collect()
        if cuda:
            torch.cuda.empty_cache()
    return records
