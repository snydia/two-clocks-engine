"""Immutable engine configuration and the variant environment switches.

``EngineConfig`` is frozen: an engine object holds exactly one instance and no
module-level mutable state exists.  ``from_variant`` reads the environment
switches once (DESIGN C.4), so later environment changes cannot leak into a
running engine.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

_VARIANTS = ("optimized", "ablation")
_ABLATE_VALUES = ("batched_decode", "prefix_cache", "prefill_policy")


@dataclass(frozen=True)
class EngineConfig:
    """Knobs for one engine instance (DESIGN F.1)."""

    variant: str
    batched_decode: bool = True
    prefix_cache: bool = True
    first_token_reuse: bool = True
    prefill_policy: Literal["srpf", "fifo"] = "srpf"
    k_busy: int = 1
    k_idle: int = 2
    idle_quantum_ms: float = 120.0
    aging_ms_per_chunk: float = 300.0
    # A rebuild replays one exact forward per drifted position, about 55 ms
    # per position on a T4.  A request that has drifted once keeps drifting,
    # so a second rebuild only costs another stall.  Demote it after the
    # first rebuild and never rebuild it again.
    tier3_sticky_after: int = 1
    # Force the exact replay before a row drifts further than this many
    # positions, which bounds the cost of one stall.  0 disables the cap.
    tier3_replay_cap: int = 0
    # Long generations almost certainly drift and trigger a Tier-3 rebuild;
    # route them straight to exact_mode at admission. 0 disables.
    exact_mode_min_output_tokens: int = 33
    compact_decode: bool = True
    prefix_budget_bytes: int = 1 << 30
    paranoid: bool = False
    trace_path: str | None = None
    margin_table_path: str = str(Path(__file__).with_name("margin_table.json"))

    @classmethod
    def from_variant(
        cls, variant: str, env: Mapping[str, str] | None = None
    ) -> "EngineConfig":
        """Build a config for ``variant`` from an environment mapping.

        Only the ``ablation`` variant reads ``TWO_CLOCKS_ABLATE``; the judged
        ``optimized`` variant ignores it.  ``TWO_CLOCKS_PARANOID=1`` turns on
        paranoid logging and ``TWO_CLOCKS_TRACE`` selects the JSONL trace path
        for either variant.
        """
        if variant not in _VARIANTS:
            raise ValueError(f"unknown variant {variant!r}")
        source: Mapping[str, str] = os.environ if env is None else env

        options: dict[str, object] = {"variant": variant}
        if variant == "ablation":
            ablate = source.get("TWO_CLOCKS_ABLATE") or "batched_decode"
            if ablate not in _ABLATE_VALUES:
                raise ValueError(f"unknown TWO_CLOCKS_ABLATE value {ablate!r}")
            if ablate == "batched_decode":
                options["batched_decode"] = False
            elif ablate == "prefix_cache":
                options["batched_decode"] = True
                options["prefix_cache"] = False
            else:  # "prefill_policy"
                options["batched_decode"] = True
                options["prefill_policy"] = "fifo"
                options["k_idle"] = 1

        if source.get("TWO_CLOCKS_PARANOID") == "1":
            options["paranoid"] = True

        trace_path = source.get("TWO_CLOCKS_TRACE")
        if trace_path:
            options["trace_path"] = str(trace_path)

        return cls(**options)  # type: ignore[arg-type]
