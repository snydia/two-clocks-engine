"""SRPF selection with aging and the per-step prefill budget (DESIGN C.2, A.3)."""

from __future__ import annotations

import pytest

from two_clocks.config import EngineConfig
from two_clocks.request import Phase, ReqState
from two_clocks.scheduler import PrefillScheduler, prefill_budget


def _prefill(
    rid: str,
    *,
    n_chunks: int,
    next_chunk: int,
    t_seen_ms: float,
    seq: int,
    phase: Phase = Phase.PREFILL,
) -> ReqState:
    req = ReqState(
        rid=rid,
        prompt=tuple(range(1, 40)),
        P=39,
        n_out=4,
        t_seen_ms=t_seen_ms,
        seq=seq,
    )
    req.phase = phase
    req.n_chunks = n_chunks
    req.next_chunk = next_chunk
    return req


def test_srpf_picks_the_fewest_remaining_chunks() -> None:
    scheduler = PrefillScheduler("srpf", 300.0)
    long = _prefill("long", n_chunks=6, next_chunk=0, t_seen_ms=0.0, seq=0)
    short = _prefill("short", n_chunks=2, next_chunk=1, t_seen_ms=0.0, seq=1)
    middle = _prefill("middle", n_chunks=3, next_chunk=0, t_seen_ms=0.0, seq=2)

    assert scheduler.pick([long, short, middle], 0.0) is short
    assert scheduler.pick([long, middle], 0.0) is middle


def test_aging_lets_an_old_long_request_overtake_a_fresh_short_one() -> None:
    scheduler = PrefillScheduler("srpf", 300.0)
    old_long = _prefill("old", n_chunks=6, next_chunk=0, t_seen_ms=0.0, seq=0)
    fresh_short = _prefill("fresh", n_chunks=1, next_chunk=0, t_seen_ms=1800.0, seq=1)

    # remaining 1 vs 6: the fresh short prompt wins while the long one is young.
    assert scheduler.pick([old_long, fresh_short], 0.0) is fresh_short

    # 6 - 1800/300 == 0, which beats the fresh priority of 1.
    assert scheduler.pick([old_long, fresh_short], 1800.0) is old_long


def test_aging_crossover_for_a_six_chunk_request() -> None:
    scheduler = PrefillScheduler("srpf", 300.0)
    old_long = _prefill("old", n_chunks=6, next_chunk=0, t_seen_ms=0.0, seq=0)
    fresh_short = _prefill("fresh", n_chunks=1, next_chunk=0, t_seen_ms=1501.0, seq=1)

    # 1499 ms old age: 6 - 1499/300 > 1, so the short request still wins.
    assert scheduler.pick([old_long, fresh_short], 1499.0) is fresh_short
    # 1501 ms: 6 - 1501/300 < 1, so aging has overtaken.
    assert scheduler.pick([old_long, fresh_short], 1501.0) is old_long
    # The 1,800 ms starvation bound holds with room to spare.
    fresh_at_1800 = _prefill("fresh2", n_chunks=1, next_chunk=0, t_seen_ms=1800.0, seq=2)
    assert scheduler.pick([old_long, fresh_at_1800], 1800.0) is old_long


def test_fifo_picks_the_oldest_request_regardless_of_length() -> None:
    scheduler = PrefillScheduler("fifo", 300.0)
    oldest_long = _prefill("old", n_chunks=6, next_chunk=0, t_seen_ms=10.0, seq=5)
    newer_short = _prefill("new", n_chunks=1, next_chunk=0, t_seen_ms=20.0, seq=1)

    assert scheduler.pick([newer_short, oldest_long], 5000.0) is oldest_long


def test_ties_break_by_seen_time_then_sequence() -> None:
    scheduler = PrefillScheduler("srpf", 300.0)
    same_time_early = _prefill("a", n_chunks=3, next_chunk=0, t_seen_ms=10.0, seq=0)
    same_time_late = _prefill("b", n_chunks=3, next_chunk=0, t_seen_ms=10.0, seq=1)
    earlier = _prefill("c", n_chunks=3, next_chunk=0, t_seen_ms=5.0, seq=7)

    assert scheduler.pick([same_time_late, same_time_early], 10.0) is same_time_early
    assert scheduler.pick([same_time_late, earlier], 10.0) is earlier


def test_only_prefill_phase_candidates_are_considered() -> None:
    scheduler = PrefillScheduler("srpf", 300.0)
    decoding = _prefill(
        "decode", n_chunks=1, next_chunk=1, t_seen_ms=0.0, seq=0, phase=Phase.DECODE
    )
    prefill = _prefill("prefill", n_chunks=4, next_chunk=0, t_seen_ms=1.0, seq=1)

    assert scheduler.pick([decoding, prefill], 0.0) is prefill
    assert scheduler.pick([decoding], 0.0) is None
    assert scheduler.pick([], 0.0) is None


def test_unknown_policy_is_rejected() -> None:
    with pytest.raises(ValueError, match="prefill policy"):
        PrefillScheduler("random", 300.0)


def test_prefill_budget_matches_every_design_a3_branch() -> None:
    optimized = EngineConfig.from_variant("optimized", env={})
    assert optimized.k_busy == 1
    assert optimized.k_idle == 2

    # Decoders exist, no fallback: one chunk.
    assert prefill_budget(3, False, False, optimized) == 1
    # A guard fallback replaces the chunk, once.
    assert prefill_budget(3, True, False, optimized) == 0
    # The next step must run at least one chunk again.
    assert prefill_budget(3, True, True, optimized) == 1
    assert prefill_budget(3, False, True, optimized) == 1
    # No decoders: the idle budget (two chunks) regardless of fallback history.
    assert prefill_budget(0, False, False, optimized) == 2
    assert prefill_budget(0, True, True, optimized) == 2


def test_prefill_isolation_keyword_rules() -> None:
    optimized = EngineConfig.from_variant("optimized", env={})

    # A tier-3 rebuild consumes the step; no chunk runs.
    assert prefill_budget(3, False, False, optimized, tier3_ran=True) == 0
    assert prefill_budget(3, True, True, optimized, tier3_ran=True) == 0
    # Two or more tier-2 forwards also fill the step.
    assert prefill_budget(3, False, False, optimized, tier2_count=2) == 0
    assert prefill_budget(3, False, False, optimized, tier2_count=5) == 0
    # One tier-2 forward keeps the pre-existing one-skip rule.
    assert prefill_budget(3, True, False, optimized, tier2_count=1) == 0
    assert prefill_budget(3, True, True, optimized, tier2_count=1) == 1
    # No decoders: the isolation rules do not apply.
    assert prefill_budget(0, False, False, optimized, tier3_ran=True) == 2
    assert prefill_budget(0, False, False, optimized, tier2_count=9) == 2


def test_prefill_budget_positional_calls_are_unchanged() -> None:
    optimized = EngineConfig.from_variant("optimized", env={})
    assert prefill_budget(3, False, False, optimized) == 1
    assert prefill_budget(3, True, False, optimized) == 0
    assert prefill_budget(3, True, True, optimized) == 1
    assert prefill_budget(0, True, True, optimized) == 2


def test_prefill_policy_ablation_lowers_the_idle_budget() -> None:
    ablation = EngineConfig.from_variant(
        "ablation", env={"TWO_CLOCKS_ABLATE": "prefill_policy"}
    )
    assert ablation.k_idle == 1
    assert prefill_budget(0, False, False, ablation) == 1
    assert prefill_budget(2, False, False, ablation) == 1
