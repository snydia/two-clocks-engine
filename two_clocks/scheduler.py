"""Prefill selection (SRPF with aging) and the per-step prefill budget.

Both pieces are pure: :class:`PrefillScheduler` holds only its policy and the
aging constant, and :func:`prefill_budget` is a function of its arguments.
DESIGN A.3 fixes the budget; DESIGN C.2 fixes the ordering rule.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from two_clocks.config import EngineConfig
from two_clocks.request import Phase, ReqState


class PrefillScheduler:
    """Pick the next prefill chunk (DESIGN C.2)."""

    def __init__(
        self, policy: Literal["srpf", "fifo"], aging_ms_per_chunk: float
    ) -> None:
        if policy not in ("srpf", "fifo"):
            raise ValueError(f"unknown prefill policy {policy!r}")
        if aging_ms_per_chunk <= 0:
            raise ValueError("aging_ms_per_chunk must be positive")
        self.policy = policy
        self.aging_ms_per_chunk = float(aging_ms_per_chunk)

    def _priority(self, req: ReqState, now_ms: float) -> float:
        remaining = max(0, int(req.n_chunks) - int(req.next_chunk))
        age_ms = max(0.0, float(now_ms) - float(req.t_seen_ms))
        return remaining - age_ms / self.aging_ms_per_chunk

    def pick(
        self, candidates: Sequence[ReqState], now_ms: float
    ) -> ReqState | None:
        """Return the request that should run the next chunk, or ``None``."""
        live = [req for req in candidates if req.phase is Phase.PREFILL]
        if not live:
            return None
        if self.policy == "fifo":
            return min(live, key=lambda req: (req.t_seen_ms, req.seq))
        return min(
            live,
            key=lambda req: (
                self._priority(req, now_ms),
                req.t_seen_ms,
                req.seq,
            ),
        )


def prefill_budget(
    n_decoders: int,
    fallback_ran: bool,
    skipped_last: bool,
    cfg: EngineConfig,
    *,
    tier3_ran: bool = False,
    tier2_count: int = 0,
) -> int:
    """Number of prefill chunks this step may run (DESIGN A.3).

    With decoders the budget is ``k_busy``; a B=1 fallback in the same step
    replaces the chunk, but only one step in a row, so the next step must run
    at least one chunk.  A tier-3 rebuild stalls the step, and two or more
    tier-2 forwards already consume its forward budget, so both force zero.
    With no decoders it is ``k_idle``.
    """
    if n_decoders > 0:
        if tier3_ran:
            return 0
        if int(tier2_count) >= 2:
            return 0
        if fallback_ran and not skipped_last:
            return 0
        return int(cfg.k_busy)
    return int(cfg.k_idle)
