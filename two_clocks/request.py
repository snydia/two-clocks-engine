"""Request validation and the per-request engine state."""

from __future__ import annotations

import enum
import math
import numbers
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from two_clocks.constants import MAX_OUTPUT, MAX_PROMPT


class Phase(enum.Enum):
    QUEUED = 0
    PREFILL = 1
    DECODE = 2
    DONE = 3


@dataclass
class ReqState:
    """State owned by one engine object for one request.

    Only ``rid``/``prompt``/``P``/``n_out``/``seq`` are needed for admission;
    the remaining fields start neutral and are filled in by later milestones.
    The baseline keeps one HF ``DynamicCache`` per request in ``prefill_cache``
    and uses that same cache for decode as well.
    """

    rid: str
    prompt: tuple[int, ...]
    P: int
    n_out: int
    t_seen_ms: float = 0.0
    phase: Phase = Phase.QUEUED
    slot: int | None = None
    prefill_cache: Any = None
    next_chunk: int = 0
    n_chunks: int = 0
    trie_node: Any = None
    committed: list[int] = field(default_factory=list)
    last_token: int | None = None
    exact_len: int = 0
    tier3_count: int = 0
    exact_mode: bool = False
    exact_cache: Any = None
    seq: int = 0
    # The batched candidate token and its logits row, handed to the guard by
    # the engine.  Both stay ``None`` until a batched decode row needs a
    # fallback; the guard reads them instead of recomputing the candidate.
    pending_token: int | None = None
    pending_logits: Any = None
    # The tier-1 margin of a row that a later pass re-checks at tier 2.  The
    # guard stores it when tier 2 accepts nothing, so the tier-3 rebuild can
    # reuse the same measurement.
    _tier2_margin: float = 0.0
    # Trie nodes this request pinned during prefill (DESIGN C.3 eviction).
    pinned: list[Any] = field(default_factory=list)


def _is_plain_int(value: object) -> bool:
    return type(value) is int


def validate_request(
    req: Mapping[str, object], vocab_size: int, seen: set[str]
) -> None:
    """Validate one arrival.

    Raises ``ValueError`` with a field-specific message.  Never mutates the
    request or ``seen``; the caller records the id after validation succeeds.
    """
    for key in ("request_id", "arrival_ms", "prompt_ids", "output_tokens"):
        if key not in req:
            raise ValueError(f"request is missing {key!r}")

    rid = req["request_id"]
    if not isinstance(rid, str):
        raise ValueError(f"request_id must be a str, got {type(rid).__name__}")
    if rid in seen:
        raise ValueError(f"duplicate request_id {rid!r}")

    arrival = req["arrival_ms"]
    if isinstance(arrival, bool) or not isinstance(arrival, numbers.Real):
        raise ValueError(
            f"arrival_ms must be a real number, got {type(arrival).__name__}"
        )
    arrival_value = float(arrival)
    if not math.isfinite(arrival_value):
        raise ValueError(f"arrival_ms must be finite, got {arrival_value!r}")
    if arrival_value < 0.0:
        raise ValueError(f"arrival_ms must be non-negative, got {arrival_value!r}")

    prompt = req["prompt_ids"]
    if not isinstance(prompt, (list, tuple)):
        raise ValueError(
            f"prompt_ids must be a list or tuple, got {type(prompt).__name__}"
        )
    if not 1 <= len(prompt) <= MAX_PROMPT:
        raise ValueError(
            f"prompt_ids must hold 1..{MAX_PROMPT} tokens, got {len(prompt)}"
        )
    for token in prompt:
        if not _is_plain_int(token):
            raise ValueError(
                f"prompt_ids must hold plain ints, got {type(token).__name__}"
            )
        if not 0 <= token < vocab_size:
            raise ValueError(
                f"prompt_ids token {token!r} is outside [0, {vocab_size})"
            )

    n_out = req["output_tokens"]
    if not _is_plain_int(n_out):
        raise ValueError(
            f"output_tokens must be a plain int, got {type(n_out).__name__}"
        )
    if not 1 <= n_out <= MAX_OUTPUT:
        raise ValueError(
            f"output_tokens must be in 1..{MAX_OUTPUT}, got {n_out}"
        )
