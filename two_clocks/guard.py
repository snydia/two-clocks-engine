"""Three-tier margin guard (DESIGN B.3, F.1).

Tier 1 trusts the batched argmax when its margin clears ``eps1(d)``.  Tier 2
runs one oracle-shaped B=1 forward on the current pooled KV and commits when
``d == 0`` (exact) or when ``eps2(d)`` holds.  Tier 3 rebuilds the drifted
positions with teacher-forced B=1 forwards, writes them back and commits the
exact argmax.  After ``sticky_after`` rebuilds the request switches to sticky
exact mode, which the engine reads from ``req.exact_mode``.

The guard never mutates ``req.committed``.  The batched candidate token is read
from the request as ``pending_token`` (also accepted: ``candidate_token`` or
``batched_token``); paranoid logging optionally reads ``pending_logits``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import torch

from two_clocks.constants import D_BUCKETS
from two_clocks.exact_call import oracle_forward
from two_clocks.greedy import argmax_lowest, top1_margin
from two_clocks.kv_pool import KVPool
from two_clocks.telemetry import Telemetry

_BUCKET_LABELS = tuple(
    "0" if low == 0 else f"{low}-{high}" for low, high in D_BUCKETS
)


def _bucket_label(d: int) -> str:
    value = max(0, int(d))
    for index, (low, high) in enumerate(D_BUCKETS):
        if low <= value <= high:
            return _BUCKET_LABELS[index]
    return _BUCKET_LABELS[-1]


@dataclass(frozen=True)
class MarginTable:
    """The epsilon table from ``two_clocks/margin_table.json``."""

    eps1: dict[str, float]
    eps2: dict[str, float]
    calibrated: bool

    @classmethod
    def load(cls, path: str) -> "MarginTable":
        with open(path, "r", encoding="utf-8") as handle:
            document: dict[str, Any] = json.load(handle)
        try:
            eps1 = {str(key): float(value) for key, value in document["eps1"].items()}
            eps2 = {str(key): float(value) for key, value in document["eps2"].items()}
        except (KeyError, AttributeError) as exc:  # pragma: no cover - bad data
            raise ValueError(f"margin table {path!r} is missing epsilon maps") from exc
        return cls(
            eps1=eps1,
            eps2=eps2,
            calibrated=bool(document.get("calibrated", False)),
        )

    def bucket(self, d: int) -> str:
        return _bucket_label(d)

    def eps_tier1(self, d: int) -> float:
        return float(self.eps1.get(self.bucket(d), 1.0))

    def eps_tier2(self, d: int) -> float:
        return float(self.eps2.get(self.bucket(d), 1.0))


def _candidate_token(req) -> int:
    for name in ("pending_token", "candidate_token", "batched_token"):
        value = getattr(req, name, None)
        if value is not None:
            return int(value)
    raise ValueError("request carries no batched candidate token")


class Guard:
    """Tier 1/2/3 resolution for one batched decode row."""

    def __init__(
        self,
        model,
        pool: KVPool,
        table: MarginTable,
        telemetry: Telemetry,
        paranoid: bool,
        sticky_after: int = 1,
    ) -> None:
        self.model = model
        self.pool = pool
        self.table = table
        self.telemetry = telemetry
        self.paranoid = bool(paranoid)
        self.sticky_after = int(sticky_after)

    # -- exact forwards -----------------------------------------------------

    def _exact_row(self, token: int, cache) -> torch.Tensor:
        input_ids = torch.tensor(
            [[int(token)]], dtype=torch.int64, device=self.pool.device
        )
        row = oracle_forward(self.model, input_ids, cache)[0]
        if bool(torch.isnan(row).any().item()):
            raise FloatingPointError("NaN in exact logits")
        return row

    def _tier2(self, req, lc: int) -> tuple[int, float, torch.Tensor]:
        cache = self.pool.to_dynamic_cache(self.model, req.slot, lc)
        row = self._exact_row(req.last_token, cache)
        token = int(argmax_lowest(row).item())
        margin = float(top1_margin(row)[1].item())
        self.pool.store_column_from_cache(req.slot, lc, cache)
        return token, margin, row

    def _tier3(self, req, lc: int) -> tuple[int, int]:
        start = int(req.exact_len)
        cache = self.pool.to_dynamic_cache(self.model, req.slot, start)
        last_row: torch.Tensor | None = None
        for position in range(start, lc + 1):
            token = int(req.committed[position - req.P])
            last_row = self._exact_row(token, cache)
            self.pool.store_column_from_cache(req.slot, position, cache)
        assert last_row is not None
        token = int(argmax_lowest(last_row).item())
        req.exact_len = lc + 1
        req.tier3_count = int(req.tier3_count) + 1
        if int(req.tier3_count) >= self.sticky_after:
            req.exact_mode = True
            req.exact_cache = cache
            self.telemetry.exact_sticky_requests += 1
        return token, lc - start + 1

    # -- paranoid -----------------------------------------------------------

    def _log_paranoid(
        self,
        req,
        d: int,
        m1: float,
        candidate: int,
        exact_token: int,
        exact_row: torch.Tensor,
    ) -> None:
        delta1 = 0.0
        logits = None
        for name in ("pending_logits", "batched_logits", "logits_row"):
            logits = getattr(req, name, None)
            if logits is not None:
                break
        if logits is not None:
            batched = logits.float()
            if batched.dim() > 1:
                batched = batched.reshape(-1)
            delta1 = float((batched - exact_row.float()).abs().max().item())
        label = _bucket_label(d)
        previous = self.telemetry.paranoid_delta1_max_by_d.get(label)
        if previous is None or delta1 > previous:
            self.telemetry.paranoid_delta1_max_by_d[label] = delta1
        if int(candidate) != int(exact_token) and m1 >= self.table.eps_tier1(d):
            self.telemetry.flips_outside_band += 1

    # -- entry points -------------------------------------------------------

    def resolve_tier2(self, req, m1: float) -> tuple[int, bool]:
        """Resolve one guarded row through tier 2.

        Returns ``(token, accepted)``.  ``accepted`` is true when ``d == 0``
        (the call is oracle-shaped) or ``m2 >= eps2(d)``; a fallback is counted
        only then.  A rejected result leaves the request for
        :meth:`resolve_tier3`.
        """
        lc = int(req.P) + len(req.committed) - 1
        d = lc - int(req.exact_len)
        m1 = float(m1)
        candidate = _candidate_token(req)
        self.telemetry.record_margin(d, m1)
        # ``resolve_tier3`` gets no margin argument, so remember it for the
        # tier-3 telemetry call.
        req._tier2_margin = m1

        token2, m2, row2 = self._tier2(req, lc)
        if self.paranoid:
            self._log_paranoid(req, d, m1, candidate, token2, row2)

        if d == 0:
            req.exact_len = lc + 1
            self.telemetry.on_fallback(req.rid, 2, m1, d, 1)
            return token2, True

        if m2 >= self.table.eps_tier2(d):
            self.telemetry.on_fallback(req.rid, 2, m1, d, 1)
            return token2, True

        return token2, False

    def resolve_tier3(self, req) -> int:
        """Rebuild the drifted positions for one rejected row and return it."""
        lc = int(req.P) + len(req.committed) - 1
        d = lc - int(req.exact_len)
        m1 = float(getattr(req, "_tier2_margin", 0.0))
        token3, forwards = self._tier3(req, lc)
        self.telemetry.on_fallback(req.rid, 3, m1, d, forwards)
        return token3

    def resolve(self, req, m1: float) -> tuple[int, int]:
        """Return ``(token, tier)`` for one decode row.

        Direct callers may hand in any row, so this keeps the tier-1 shortcut
        the guard has always applied.  The engine runs its own tier-1 pass and
        then calls :meth:`resolve_tier2` / :meth:`resolve_tier3` directly.
        """
        lc = int(req.P) + len(req.committed) - 1
        d = lc - int(req.exact_len)
        m1 = float(m1)
        if (
            not self.paranoid
            and not req.exact_mode
            and m1 >= self.table.eps_tier1(d)
        ):
            self.telemetry.record_margin(d, m1)
            return _candidate_token(req), 1
        token2, accepted = self.resolve_tier2(req, m1)
        if accepted:
            return token2, 2
        return self.resolve_tier3(req), 3
