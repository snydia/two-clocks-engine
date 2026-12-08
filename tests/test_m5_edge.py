"""Milestone 5 adversarial exactness and stress tests.

Attacks the new M5 behaviour from the working tree:

- compact decode batches (``compact_decode``) at every active width 1..8,
  with gapped slots and mixed per-row KV lengths (1- and 768-token prompts
  in one batch);
- tier-2 and tier-3 fallbacks mixed inside one batched decode step, with a
  scripted model keyed on the row's own tokens so any cross-row KV/logit
  read diverges from the oracle;
- emission order under adversarial tier mixes across every slot permutation
  (all tier-1 and tier-2 commits precede the first tier-3 forward);
- the sticky threshold (demotion only at the third rebuild);
- the prefill-isolation budget rules (tier-3 step and 2+ tier-2 steps run
  zero prefill chunks, one tier-2 fallback keeps the documented budget);
- the ``prefill_budget`` pure-function table including negative/zero args;
- the calibration safety-ladder edge cases;
- a 24-request maximum-envelope pressure trace run twice through fresh
  engines, bit-identical to the oracle and to each other.

Everything is CPU-only, offline and deterministic.  Failures here are
reported, never fixed in source.
"""

from __future__ import annotations

import itertools
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from transformers import Qwen2Config

from benchmark.calibrate_margin import (
    EPS_FLOOR,
    SAFETY_LADDER,
    _calibrate_ladder,
    _evaluate,
    _ladder_rungs,
)
from benchmark.replay import run_replay
from tests.helpers.drift_lm import DriftLM, HybridClock, margin_rule, tie_rule
from tests.helpers.tiny_qwen import make_tiny_qwen
from two_clocks.config import EngineConfig
from two_clocks.engine import TwoClocksEngine, make_engine
from two_clocks.oracle import oracle_generate
from two_clocks.scheduler import prefill_budget

VOCAB = 64
COMMIT_CAP = 8
STEP_LIMIT = 3000


# --------------------------------------------------------------------------
# Models and harness
# --------------------------------------------------------------------------


def _drift_config() -> Qwen2Config:
    return Qwen2Config(
        vocab_size=VOCAB,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        max_position_embeddings=4096,
        tie_word_embeddings=False,
    )


def _last_plus_one_rule(margin: float = 0.5, vocab: int = VOCAB):
    """Next token is ``last + 1`` with a spare margin that misses ``eps1``."""

    def rule(rows: list[dict]) -> torch.Tensor:
        out = []
        for row in rows:
            logits = torch.full((vocab,), margin, dtype=torch.float32)
            logits[(row["tokens"][-1] + 1) % vocab] = 1.0
            out.append(logits)
        return torch.stack(out)

    return rule


class ForwardWidthRecorder:
    """Delegate to a model, recording every decode-call batch width.

    A call is a batched decode call when it carries an ``attention_mask``;
    oracle-shaped B=1 forwards (prefill, tier 2/3, oracle) never do.
    """

    def __init__(self, inner) -> None:
        self.inner = inner
        self.decode_widths: list[int] = []

    @property
    def config(self):
        return self.inner.config

    def eval(self):
        return self

    def to(self, *args, **kwargs):
        return self

    def __call__(self, **kwargs):
        if kwargs.get("attention_mask") is not None:
            input_ids = kwargs.get("input_ids")
            if input_ids is not None:
                self.decode_widths.append(int(input_ids.shape[0]))
        return self.inner(**kwargs)


class GuardSpy:
    """Wrap the guard, recording every tier-2/tier-3 call in event order."""

    def __init__(self, engine: TwoClocksEngine) -> None:
        self.engine = engine
        self.inner = engine.guard
        self.events: list[tuple[int, str, str]] = []

    def resolve_tier2(self, req, m1: float):
        self.events.append((self.engine._step_index, "t2-call", req.rid))
        token, accepted = self.inner.resolve_tier2(req, m1)
        self.events.append(
            (self.engine._step_index, "t2-acc" if accepted else "t2-rej", req.rid)
        )
        return token, accepted

    def resolve_tier3(self, req) -> int:
        self.events.append((self.engine._step_index, "t3-call", req.rid))
        return self.inner.resolve_tier3(req)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)


def _run(
    model,
    requests: list[dict],
    config: EngineConfig | None = None,
    max_active: int = 8,
    *,
    spy: bool = True,
    engine: TwoClocksEngine | None = None,
):
    """Drive one trace through a fresh engine and collect everything.

    Returns a namespace with ``engine``, ``tokens`` (per rid), ``order``
    (global emission order), ``records`` (JSONL step records), ``guard``
    events, ``commit_log`` (per-step commit order) and the width recorder.
    """
    recorder = ForwardWidthRecorder(model)
    if engine is None:
        engine = TwoClocksEngine(
            recorder, "cpu", 0, max_active, config or EngineConfig("optimized")
        )
    guard = GuardSpy(engine)
    if spy:
        engine.guard = guard
        original_commit = engine._commit

        def _spying_commit(req, token, step_commits, emit, emits):
            kind = "commit-exact" if req.exact_mode else "commit"
            guard.events.append((engine._step_index, kind, req.rid))
            original_commit(req, token, step_commits, emit, emits)

        engine._commit = _spying_commit

    budgets = {str(r["request_id"]): int(r["output_tokens"]) for r in requests}
    tokens: dict[str, list[int]] = {rid: [] for rid in budgets}
    order: list[tuple[str, int]] = []

    def emit(rid: str, token: int) -> None:
        assert type(token) is int, f"non-int token for {rid}: {type(token)}"
        tokens[rid].append(int(token))
        order.append((rid, int(token)))

    engine.step([dict(r) for r in requests], emit)
    steps = 1
    while any(len(tokens[rid]) < budgets[rid] for rid in budgets):
        engine.step([], emit)
        steps += 1
        assert steps < STEP_LIMIT, "engine stalled before every request finished"
    return SimpleNamespace(
        engine=engine,
        tokens=tokens,
        order=order,
        records=list(engine.telemetry._trace_records),
        events=guard.events,
        widths=recorder.decode_widths,
        snapshot=engine.telemetry_snapshot(),
    )


def _assert_exact(result, requests, model) -> None:
    for request in requests:
        rid = str(request["request_id"])
        expected = oracle_generate(
            model, request["prompt_ids"], int(request["output_tokens"]), device="cpu"
        ).token_ids
        assert result.tokens[rid] == expected, (
            f"{rid} diverged: engine={result.tokens[rid]} oracle={expected}"
        )


def _fallback_tiers(result, rid: str) -> list[int]:
    return [
        int(fallback["tier"])
        for record in result.records
        for fallback in record["fallbacks"]
        if fallback["rid"] == rid
    ]


def _requests_from_spec(spec: list[tuple[int, int, int]]) -> list[dict]:
    """``(prompt_length, output_tokens, token_stride)`` per request."""
    return [
        {
            "request_id": f"r{index}",
            "arrival_ms": 0,
            "prompt_ids": [(index * 5 + position * stride) % VOCAB
                           for position in range(length)],
            "output_tokens": out,
        }
        for index, (length, out, stride) in enumerate(spec)
    ]


# --------------------------------------------------------------------------
# 1. Compact-batch exactness at every active width, gapped slots
# --------------------------------------------------------------------------

TINY_VOCAB = 256


@pytest.fixture(scope="module")
def tiny():
    return make_tiny_qwen()


def _gapped_requests() -> list[dict]:
    """Eight requests; slots 1, 3, 4, 6 drain first, leaving 0, 2, 5, 7."""
    spec = [
        (1, 40, 3),      # slot 0: one-token prompt, long output
        (5, 2, 7),       # slot 1: filler
        (768, 40, 11),   # slot 2: 768-token prompt in the same batch
        (5, 2, 13),      # slot 3: filler
        (5, 3, 17),      # slot 4: filler
        (257, 40, 19),   # slot 5
        (5, 2, 23),      # slot 6: filler
        (101, 40, 29),   # slot 7
    ]
    return _requests_from_spec(spec)


def _slot_snapshots(engine) -> list[dict[str, dict]]:
    snapshots = []

    class Spy:
        def step(self, arrivals, emit):  # noqa: ANN001
            engine.step(arrivals, emit)
            snapshots.append(
                {
                    str(req.rid): {
                        "slot": int(req.slot),
                        "phase": req.phase.name,
                        "P": int(req.P),
                        "committed": len(req.committed),
                    }
                    for req in engine.slots
                    if req is not None
                }
            )

    return snapshots, Spy()


def _assert_same_run(left, right, requests) -> None:
    assert left.tokens == right.tokens
    assert left.order == right.order
    assert [
        (fallback["rid"], int(fallback["tier"]), int(fallback["d"]))
        for record in left.records
        for fallback in record["fallbacks"]
    ] == [
        (fallback["rid"], int(fallback["tier"]), int(fallback["d"]))
        for record in right.records
        for fallback in record["fallbacks"]
    ]
    assert [int(record["decode_rows"]) for record in left.records] == [
        int(record["decode_rows"]) for record in right.records
    ]


def test_gapped_slots_compact_matches_fixed_and_oracle(tiny) -> None:
    requests = _gapped_requests()
    compact = _run(tiny, requests, EngineConfig("optimized", compact_decode=True))
    fixed = _run(tiny, requests, EngineConfig("optimized", compact_decode=False))
    _assert_same_run(compact, fixed, requests)
    _assert_exact(compact, requests, tiny)
    _assert_exact(fixed, requests, tiny)
    # The compact decode widths follow the live row count; fixed is always 8.
    live_rows = [
        int(record["decode_rows"])
        for record in compact.records
        if int(record["decode_rows"]) > 0
    ]
    assert compact.widths == live_rows
    assert set(fixed.widths) == {8}
    # The gapped live set is exactly four rows: the compact forward follows.
    assert max(compact.widths) == 4


def test_gapped_slots_live_set_is_0_2_5_7_with_distinct_kv_lengths(tiny) -> None:
    requests = _gapped_requests()
    engine = TwoClocksEngine(
        tiny, "cpu", 0, 8, EngineConfig("optimized", compact_decode=True)
    )
    snapshots, spy = _slot_snapshots(engine)
    tokens = {str(r["request_id"]): [] for r in requests}

    def emit(rid, token):  # noqa: ANN001
        tokens[str(rid)].append(int(token))

    spy.step([dict(r) for r in requests], emit)
    steps = 1
    long_rids = ("r0", "r2", "r5", "r7")
    while any(len(tokens[rid]) < 40 for rid in long_rids):
        spy.step([], emit)
        steps += 1
        assert steps < STEP_LIMIT
    gapped = [
        (index, snap)
        for index, snap in enumerate(snapshots, 1)
        if sorted(
            entry["slot"] for entry in snap.values() if entry["phase"] == "DECODE"
        )
        == [0, 2, 5, 7]
    ]
    assert gapped, "no step decoded exactly slots 0, 2, 5, 7"
    # The snapshot after step S shows the rows that batch-decode in step
    # S + 1, so the matching trace record is the one after the snapshot step.
    step_no, snap = next(
        (index, snap)
        for index, snap in gapped
        if index < len(engine.telemetry._trace_records)
        and int(engine.telemetry._trace_records[index]["decode_rows"]) == 4
    )
    record = engine.telemetry._trace_records[step_no]
    assert int(record["decode_rows"]) == 4
    lengths = {
        entry["P"] + entry["committed"] - 1
        for entry in snap.values()
        if entry["phase"] == "DECODE"
    }
    assert len(lengths) == 4, f"per-row KV lengths must differ, got {lengths}"
    for request in requests:
        expected = oracle_generate(
            tiny, request["prompt_ids"], int(request["output_tokens"]), device="cpu"
        ).token_ids
        assert tokens[request["request_id"]] == expected


@pytest.mark.parametrize("n_requests", [1, 2, 3, 4, 5, 6, 7, 8])
def test_compact_exact_at_every_active_width(tiny, n_requests: int) -> None:
    """N simultaneously-live rows decode exactly for every N in 1..8."""
    requests = [
        {
            "request_id": f"w{index}",
            "arrival_ms": 0,
            "prompt_ids": [(index * 31 + 9) % TINY_VOCAB] * 4,
            "output_tokens": 20,
        }
        for index in range(n_requests)
    ]
    result = _run(tiny, requests, EngineConfig("optimized", compact_decode=True))
    _assert_exact(result, requests, tiny)
    live = [
        int(record["decode_rows"])
        for record in result.records
        if int(record["decode_rows"]) > 0
    ]
    assert live, "no decode steps ran"
    assert result.widths == live
    assert max(live) == n_requests


def test_width_sweep_hits_every_width_1_to_8(tiny) -> None:
    """Staggered outputs make the live width pass through 8, 7, ..., 1."""
    requests = [
        {
            "request_id": f"s{index}",
            "arrival_ms": 0,
            "prompt_ids": [(index * 37 + 5) % TINY_VOCAB] * 4,
            "output_tokens": 24 - index,
        }
        for index in range(8)
    ]
    result = _run(tiny, requests, EngineConfig("optimized", compact_decode=True))
    _assert_exact(result, requests, tiny)
    live = [
        int(record["decode_rows"])
        for record in result.records
        if int(record["decode_rows"]) > 0
    ]
    assert set(live) == set(range(1, 9)), sorted(set(live))
    assert result.widths == live
    assert result.snapshot["max_commits_per_request_per_step"] <= COMMIT_CAP


# --------------------------------------------------------------------------
# 2. Compact batch with tier-2 and tier-3 fallbacks mixed in one step
# --------------------------------------------------------------------------


def _row_isolation_rule(base_rule, state_holder: dict):
    """Assert every model row read only its own request's token sequence."""

    def rule(rows: list[dict]) -> torch.Tensor:
        engine = state_holder["engine"]
        states = [
            (req.prompt, req.committed)
            for req in list(engine.slots) + list(engine.queue)
            if req is not None
        ]
        if not states:
            # The run already finished; exactness against the oracle is
            # asserted separately by _assert_exact.
            return base_rule(rows)
        for row in rows:
            tokens = list(row["tokens"])
            if len(rows) > 1 and len(tokens) < 2:
                continue  # an idle fixed-width row reads one stale column
            matches = 0
            for prompt, committed in states:
                prompt = list(prompt)
                if len(tokens) <= len(prompt):
                    ok = prompt[: len(tokens)] == tokens
                else:
                    ok = prompt == tokens[: len(prompt)] and (
                        list(committed)[: len(tokens) - len(prompt)]
                        == tokens[len(prompt):]
                    )
                matches += int(ok)
            assert matches >= 1, (
                f"row read a token sequence owned by no request: {tokens}"
            )
        return base_rule(rows)

    return rule


def test_compact_mixed_fallbacks_exact_and_row_isolated() -> None:
    spec = [(2, 16, 3), (131, 16, 5), (259, 16, 7)]
    requests = _requests_from_spec(spec)
    state_holder: dict = {}

    def build(compact: bool):
        base = margin_rule(VOCAB, big_margin=6.0, small_margin=0.2, big_parity=1)
        model = DriftLM(
            _drift_config(),
            _row_isolation_rule(base, state_holder),
            batch_delta=0.1,
            kv_drift=0.2,
        )
        config = EngineConfig("optimized", compact_decode=compact)
        engine = TwoClocksEngine(model, "cpu", 0, 8, config)
        state_holder["engine"] = engine
        return _run(model, requests, config, engine=engine)

    compact = build(True)
    fixed = build(False)
    for result in (compact, fixed):
        _assert_exact(result, requests, result.engine.model)
        assert result.snapshot["max_commits_per_request_per_step"] <= COMMIT_CAP
    _assert_same_run(compact, fixed, requests)
    # The scenario really mixes tiers inside single steps.
    mixed = [
        record
        for record in compact.records
        if int(record["tier3_total"]) > 0 and int(record["tier2_total"]) > 0
    ]
    assert mixed, "scenario never mixed tier-2 and tier-3 in one step"


def test_ties_break_to_lowest_id_and_eos_continues_mid_sequence() -> None:
    # Full tie: every logit equal, so the lowest token id must win everywhere.
    tie_model = DriftLM(_drift_config(), tie_rule(VOCAB), kv_drift=0.2)
    tie_requests = _requests_from_spec([(3, 5, 3), (4, 5, 5)])
    result = _run(tie_model, tie_requests, EngineConfig("optimized"))
    for request in tie_requests:
        assert result.tokens[request["request_id"]] == [0] * 5
        _assert_exact(result, [request], tie_model)

    # EOS mid-sequence is an ordinary token; the request must continue.
    prompt_len = 4
    eos_at_len = prompt_len + 1  # first decoded token is EOS
    model = DriftLM(
        _drift_config(),
        margin_rule(
            VOCAB,
            big_margin=6.0,
            small_margin=0.2,
            big_parity=(prompt_len + 1) % 2,
            eos_token=VOCAB - 1,
            eos_at_len=eos_at_len,
        ),
        batch_delta=0.1,
        kv_drift=0.2,
    )
    requests = _requests_from_spec([(prompt_len, 6, 3)])
    result = _run(model, requests, EngineConfig("optimized"))
    emitted = result.tokens["r0"]
    assert len(emitted) == 6
    assert emitted[1] == VOCAB - 1, f"expected EOS mid-sequence, got {emitted}"
    _assert_exact(result, requests, model)
    assert result.snapshot["max_commits_per_request_per_step"] <= COMMIT_CAP


# --------------------------------------------------------------------------
# 3. Emission order under adversarial tier mixes, every slot permutation
# --------------------------------------------------------------------------


def _classify_steps(result) -> dict[int, dict]:
    """Reconstruct per-step tier participation from the spy event log."""
    steps: dict[int, dict] = {}
    committed_ever: set[str] = set()
    for step_no, kind, rid in result.events:
        entry = steps.setdefault(
            step_no,
            {"t2_acc": set(), "t3": set(), "guard_rids": set(), "commits": [],
             "exact_commits": set()},
        )
        if kind == "commit-exact":
            entry["exact_commits"].add(rid)
        if kind in ("commit", "commit-exact"):
            entry["commits"].append(rid)
        else:
            entry["guard_rids"].add(rid)
            if kind == "t2-acc":
                entry["t2_acc"].add(rid)
            elif kind == "t3-call":
                entry["t3"].add(rid)
    # Second pass: tier-1 rows committed without any guard call this step.
    seen_first_token = set()
    for step_no in sorted(steps):
        entry = steps[step_no]
        tier1 = []
        plain = [
            rid for rid in entry["commits"]
            if rid not in entry["exact_commits"]
        ]
        for rid in plain:
            if rid in entry["guard_rids"]:
                continue
            if rid in committed_ever:
                tier1.append(rid)  # a decode commit, not a first token
            seen_first_token.add(rid)
        entry["tier1"] = tier1
        committed_ever.update(entry["commits"])
    return steps


def _mixed_steps(result) -> list[int]:
    steps = _classify_steps(result)
    return sorted(
        step_no
        for step_no, entry in steps.items()
        if entry["tier1"] and entry["t2_acc"] and entry["t3"]
    )


def _assert_step_ordering(result) -> None:
    """All tier-1/tier-2 commits precede the first tier-3 forward, every step."""
    steps = _classify_steps(result)
    for step_no, entry in steps.items():
        if not entry["t3"]:
            continue
        indices = [
            (index, kind, rid)
            for index, (step, kind, rid) in enumerate(result.events)
            if step == step_no
        ]
        first_t3 = min(
            index for index, kind, rid in indices if kind == "t3-call"
        )
        last_non_t3_commit = max(
            (index for index, kind, rid in indices
             if kind == "commit" and rid not in entry["t3"]),
            default=-1,
        )
        assert last_non_t3_commit < first_t3, (
            f"step {step_no}: a tier-1/tier-2 commit waited behind a tier-3 "
            f"forward (events around the boundary: "
            f"{[e for e in result.events[max(0, first_t3 - 3):first_t3 + 3]]})"
        )
        # Tier-3 rows commit only after the rebuild call.
        for index, kind, rid in indices:
            if kind == "commit" and rid in entry["t3"]:
                t3_call = min(
                    idx for idx, kd, rr in indices
                    if kd == "t3-call" and rr == rid
                )
                assert index > t3_call


def _trace_totals_match_spy(result) -> None:
    steps = _classify_steps(result)
    for step_no, record in enumerate(result.records, 1):
        entry = steps.get(step_no, {})
        step_events = [event for event in result.events if event[0] == step_no]
        assert int(record["tier2_total"]) == sum(
            1 for _, kind, _ in step_events if kind == "t2-call"
        ), f"step {step_no}: tier2_total mismatch"
        assert int(record["tier3_total"]) == sum(
            1 for _, kind, _ in step_events if kind == "t3-call"
        ), f"step {step_no}: tier3_total mismatch"
        trace_t3 = [f["rid"] for f in record["fallbacks"] if f["tier"] == 3]
        assert sorted(trace_t3) == sorted(entry.get("t3", set()))
        trace_t2 = [f["rid"] for f in record["fallbacks"] if f["tier"] == 2]
        assert sorted(trace_t2) == sorted(entry.get("t2_acc", set()))


def test_emission_order_mix_survives_every_slot_permutation() -> None:
    # Distinct chunk counts (1, 2, 3) so no SRPF ties make the tier timeline
    # arrival-order dependent, and margins that let one step genuinely mix a
    # tier-1 commit, an accepted tier-2 token and a tier-3 rebuild.
    spec = [(6, 18, 3), (131, 18, 5), (259, 18, 7)]
    base_requests = _requests_from_spec(spec)
    model = DriftLM(
        _drift_config(),
        margin_rule(VOCAB, big_margin=6.0, small_margin=1.3, big_parity=1),
        batch_delta=0.25,
        kv_drift=0.2,
    )
    reference = None
    mix_seen = False
    for permutation in itertools.permutations(range(3)):
        requests = [dict(base_requests[index]) for index in permutation]
        result = _run(
            model,
            requests,
            EngineConfig("optimized", tier3_sticky_after=3, tier3_replay_cap=0),
        )
        _assert_exact(result, requests, model)
        _assert_step_ordering(result)
        _trace_totals_match_spy(result)
        assert result.snapshot["max_commits_per_request_per_step"] <= COMMIT_CAP
        mixes = _mixed_steps(result)
        assert mixes, f"permutation {permutation}: no mixed-tier step"
        mix_seen = True
        tiers_by_rid = {
            rid: _fallback_tiers(result, rid) for rid in result.tokens
        }
        if reference is None:
            reference = (result.tokens, tiers_by_rid)
        else:
            assert result.tokens == reference[0]
            assert tiers_by_rid == reference[1]
    assert mix_seen


# --------------------------------------------------------------------------
# 4. Sticky threshold boundaries
# --------------------------------------------------------------------------


def _sticky_case(tmp_path, name, output_tokens, sticky_after=None):
    prompt_len = 130
    model = DriftLM(
        _drift_config(),
        margin_rule(VOCAB, big_parity=(prompt_len + 1) % 2),
        batch_delta=0.1,
        kv_drift=0.2,
    )
    overrides = {"trace_path": str(tmp_path / f"{name}.jsonl")}
    if sticky_after is not None:
        overrides["tier3_sticky_after"] = sticky_after
    config = EngineConfig("optimized", **overrides)
    requests = _requests_from_spec([(prompt_len, output_tokens, 7)])
    result = _run(model, requests, config)
    _assert_exact(result, requests, model)
    return result


def test_exactly_two_rebuilds_never_enter_sticky(tmp_path) -> None:
    result = _sticky_case(tmp_path, "two", 6, sticky_after=3)
    assert _fallback_tiers(result, "r0") == [3, 3]
    assert result.snapshot["exact_sticky_requests"] == 0
    # The commit spy marks every commit made by a demoted request, so an empty
    # set proves the request never entered sticky exact mode.
    demoted = [event for event in result.events if event[1] == "commit-exact"]
    assert demoted == [], demoted
    assert result.snapshot["guard_tier3_total"] == 2


def test_exactly_three_rebuilds_enter_sticky_and_stay_exact(tmp_path) -> None:
    result = _sticky_case(tmp_path, "three", 8, sticky_after=3)
    assert _fallback_tiers(result, "r0") == [3, 3, 3]
    assert result.snapshot["exact_sticky_requests"] == 1
    assert result.snapshot["guard_tier3_forwards"] == 6
    # The spy must see the demoted commits, otherwise the sibling test above
    # would pass for the wrong reason.
    assert [event for event in result.events if event[1] == "commit-exact"]
    # Every token after the demotion still matches the oracle (checked above)
    # and no further fallback happens once sticky exact mode took over.
    assert len(_fallback_tiers(result, "r0")) == 3


def test_default_config_demotes_after_one_rebuild(tmp_path) -> None:
    """The optimized default stops rebuilding a request that already drifted."""
    result = _sticky_case(tmp_path, "default_one", 6)
    assert _fallback_tiers(result, "r0") == [3]
    assert result.snapshot["exact_sticky_requests"] == 1
    assert [event for event in result.events if event[1] == "commit-exact"]


def test_replay_cap_forces_an_early_rebuild_and_bounds_it(tmp_path) -> None:
    # Every step has a wide margin, so only the replay cap can force a
    # rebuild here.
    model = DriftLM(
        _drift_config(),
        margin_rule(VOCAB, big_margin=6.0, small_margin=6.0, big_parity=1),
        batch_delta=0.1,
        kv_drift=0.0,
    )
    requests = _requests_from_spec([(130, 6, 3)])

    control = _run(
        model,
        requests,
        EngineConfig("optimized", tier3_replay_cap=0,
                     trace_path=str(tmp_path / "cap_off.jsonl")),
    )
    _assert_exact(control, requests, model)
    assert _fallback_tiers(control, "r0") == []

    capped = _run(
        model,
        requests,
        EngineConfig("optimized", tier3_replay_cap=2, tier3_sticky_after=4,
                     trace_path=str(tmp_path / "cap_on.jsonl")),
    )
    _assert_exact(capped, requests, model)
    records = [
        record
        for step_record in capped.records
        for record in step_record["fallbacks"]
        if record["rid"] == "r0"
    ]
    assert records, "the replay cap never forced a rebuild"
    assert {int(record["d"]) for record in records} == {2}, records
    assert capped.snapshot["exact_sticky_requests"] == 0


def test_sticky_threshold_comes_from_the_config(tmp_path) -> None:
    early = _sticky_case(tmp_path, "early", 8, sticky_after=2)
    assert _fallback_tiers(early, "r0") == [3, 3]
    assert early.snapshot["exact_sticky_requests"] == 1
    assert [event for event in early.events if event[1] == "commit-exact"]

    late = _sticky_case(tmp_path, "late", 8, sticky_after=4)
    assert _fallback_tiers(late, "r0") == [3, 3, 3]
    assert late.snapshot["exact_sticky_requests"] == 0
    assert not [event for event in late.events if event[1] == "commit-exact"]


def test_three_rebuilds_inside_a_24_request_trace_harmless(tmp_path) -> None:
    model = DriftLM(
        _drift_config(),
        margin_rule(VOCAB, big_margin=6.0, small_margin=0.2, big_parity=1),
        batch_delta=0.1,
        kv_drift=0.2,
    )
    requests = [
        {
            "request_id": f"q{index}",
            "arrival_ms": 0,
            "prompt_ids": [(index * 3 + position * 11) % VOCAB
                           for position in range((index * 17 % 130) + 1)],
            "output_tokens": (index % 6) + 1,
        }
        for index in range(24)
    ]
    # q7 is the designated three-rebuild request (prompt 130, output 8).
    requests[7] = {
        "request_id": "q7",
        "arrival_ms": 0,
        "prompt_ids": [(position * 7) % VOCAB for position in range(130)],
        "output_tokens": 8,
    }
    result = _run(model, requests, EngineConfig(
        "optimized", trace_path=str(tmp_path / "trace.jsonl"),
        tier3_sticky_after=3))
    _assert_exact(result, requests, model)
    assert result.snapshot["max_commits_per_request_per_step"] <= COMMIT_CAP
    assert result.snapshot["active_max"] <= 8
    assert result.snapshot["max_queue_len"] >= 16
    assert _fallback_tiers(result, "q7") == [3, 3, 3]
    assert result.snapshot["exact_sticky_requests"] >= 1


# --------------------------------------------------------------------------
# 5. Prefill isolation
# --------------------------------------------------------------------------


def _find_steps(result, predicate) -> list[int]:
    return [
        step_no
        for step_no, record in enumerate(result.records, 1)
        if predicate(record)
    ]


def _pending_prefill_rid(result, rid: str, step_no: int) -> bool:
    """True while ``rid`` had not emitted anything by ``step_no``."""
    for record in result.records[:step_no - 1]:
        if any(emitted_rid == rid for emitted_rid, _ in record["emits"]):
            return False
    return True


def _still_decoding(result, rid: str, step_no: int, budget: int) -> bool:
    """True while ``rid`` still owed tokens after the step ``step_no``.

    A row that emitted its last token inside this step leaves the decode
    passes with no live decoder, so a k_idle prefill budget is legitimate;
    only steps where the row is still mid-output exercise the fallback
    budget rules.
    """
    emitted = 0
    for record in result.records[:step_no + 1]:
        emitted += sum(
            1 for emitted_rid, _ in record["emits"] if emitted_rid == rid
        )
    return emitted < budget


def test_tier3_step_runs_zero_prefill_chunks(tmp_path) -> None:
    model = DriftLM(
        _drift_config(),
        margin_rule(VOCAB, big_margin=6.0, small_margin=0.2, big_parity=1),
        batch_delta=0.1,
        kv_drift=0.2,
    )
    requests = _requests_from_spec([(2, 16, 3), (131, 16, 5), (768, 5, 7)])
    result = _run(model, requests, EngineConfig("optimized", trace_path=str(
        tmp_path / "t3.jsonl")))
    _assert_exact(result, requests, model)
    stalled = [
        step_no
        for step_no, record in enumerate(result.records, 1)
        if int(record["tier3_total"]) > 0
        and _pending_prefill_rid(result, "r2", step_no)
    ]
    assert stalled, "no tier-3 step ran while a long prompt was prefilling"
    for step_no in stalled:
        record = result.records[step_no - 1]
        assert record["prefill"] == [], (
            f"step {step_no}: tier-3 rebuild ran alongside prefill chunks"
        )


def test_two_tier2_fallbacks_run_zero_chunks_one_keeps_documented_budget(
    tmp_path,
) -> None:
    # Both margins sit below eps1, so every decode row leaves the batched
    # path at tier 2 and d stays 0: no tier-3 rebuild can occur in this run.
    model = DriftLM(
        _drift_config(),
        margin_rule(VOCAB, big_margin=0.5, small_margin=0.2, big_parity=1),
        batch_delta=0.1,
        kv_drift=0.0,
    )
    requests = _requests_from_spec([(3, 12, 3), (3, 12, 7), (768, 5, 11)])
    result = _run(model, requests, EngineConfig("optimized", trace_path=str(
        tmp_path / "t2.jsonl")))
    _assert_exact(result, requests, model)

    doubles = [
        step_no
        for step_no, record in enumerate(result.records, 1)
        if int(record["tier2_total"]) >= 2
        and int(record["tier3_total"]) == 0
        and _pending_prefill_rid(result, "r2", step_no)
        and _still_decoding(result, "r0", step_no, 12)
        and _still_decoding(result, "r1", step_no, 12)
    ]
    assert doubles, "no step with two tier-2 fallbacks while r2 prefilled"
    # A double tier-2 step must run zero chunks (tier2_count >= 2 -> 0),
    # except when the DESIGN A.3 anti-starvation rescue fires: the step right
    # after a skip runs one chunk even if the fallbacks recurred.
    for step_no in doubles:
        record = result.records[step_no - 1]
        if record["prefill"]:
            assert result.records[step_no - 2]["prefill"] == [], (
                f"step {step_no}: prefill ran at a two-tier-2 step without a "
                "preceding skip (budget was not stalled)"
            )

    singles = [
        step_no
        for step_no, record in enumerate(result.records, 1)
        if int(record["tier2_total"]) == 1
        and int(record["tier3_total"]) == 0
        and _pending_prefill_rid(result, "r2", step_no)
        and (
            _still_decoding(result, "r0", step_no, 12)
            or _still_decoding(result, "r1", step_no, 12)
        )
    ]
    assert singles, "no single-tier-2 fallback step while r2 prefilled"
    for step_no in singles:
        record = result.records[step_no - 1]
        if record["prefill"]:
            # Only the A.3 rescue (previous step skipped) may run a chunk.
            assert result.records[step_no - 2]["prefill"] == [], (
                f"step {step_no}: one tier-2 fallback must replace the chunk"
            )
    # DESIGN A.3: a skip may happen at most one step in a row while decoders
    # are live, so prefill is never starved for two consecutive steps.
    skips = [
        step_no
        for step_no, record in enumerate(result.records, 1)
        if _pending_prefill_rid(result, "r2", step_no)
        and int(record["decode_rows"]) > 0
        and record["prefill"] == []
    ]
    assert skips, "no skip step was ever observed"
    for first, second in zip(skips, skips[1:]):
        assert second != first + 1, (
            f"steps {first} and {second} both skipped prefill (A.3 bound)"
        )
    # No starvation, no deadlock: the 768-token request still completed.
    assert len(result.tokens["r2"]) == 5


# --------------------------------------------------------------------------
# 6. prefill_budget pure-function table
# --------------------------------------------------------------------------


def test_prefill_budget_legacy_positional_calls_unchanged() -> None:
    cfg = EngineConfig("optimized")
    assert prefill_budget(0, False, False, cfg) == cfg.k_idle
    assert prefill_budget(0, True, True, cfg) == cfg.k_idle
    assert prefill_budget(1, False, False, cfg) == cfg.k_busy
    assert prefill_budget(1, True, False, cfg) == 0
    assert prefill_budget(1, True, True, cfg) == cfg.k_busy
    assert prefill_budget(1, False, True, cfg) == cfg.k_busy


def test_prefill_budget_new_keyword_rules() -> None:
    cfg = EngineConfig("optimized")
    # A tier-3 rebuild stalls the step unconditionally.
    assert prefill_budget(1, False, False, cfg, tier3_ran=True) == 0
    assert prefill_budget(1, True, True, cfg, tier3_ran=True) == 0
    # Two or more tier-2 forwards consume the step's forward budget.
    assert prefill_budget(1, True, False, cfg, tier2_count=2) == 0
    assert prefill_budget(1, True, True, cfg, tier2_count=3) == 0
    assert prefill_budget(1, False, False, cfg, tier2_count=2) == 0
    # One tier-2 fallback keeps the documented replace-the-chunk rule.
    assert prefill_budget(1, True, False, cfg, tier2_count=1) == 0
    assert prefill_budget(1, True, True, cfg, tier2_count=1) == cfg.k_busy
    assert prefill_budget(1, False, False, cfg, tier2_count=1) == cfg.k_busy
    # tier2_count=0 behaves exactly like the legacy call.
    assert prefill_budget(
        1, True, False, cfg, tier3_ran=False, tier2_count=0
    ) == prefill_budget(1, True, False, cfg)


def test_prefill_budget_degenerate_and_negative_arguments() -> None:
    cfg = EngineConfig("optimized", k_busy=3, k_idle=5)
    assert prefill_budget(0, True, False, cfg, tier3_ran=True,
                          tier2_count=9) == cfg.k_idle
    assert prefill_budget(-1, False, False, cfg) == cfg.k_idle
    assert prefill_budget(-4, True, False, cfg, tier3_ran=True) == cfg.k_idle
    assert prefill_budget(2, False, False, cfg) == cfg.k_busy
    # A non-positive tier2_count never triggers the >= 2 rule on its own.
    assert prefill_budget(1, False, False, cfg, tier2_count=0) == cfg.k_busy
    assert prefill_budget(1, False, False, cfg, tier2_count=-7) == cfg.k_busy
    assert prefill_budget(1, True, False, cfg, tier2_count=-7) == 0


# --------------------------------------------------------------------------
# 7. Calibration ladder edge cases
# --------------------------------------------------------------------------


def _rid_of(half: str, used: set[str]) -> str:
    from benchmark.calibrate_margin import _half

    index = 0
    while True:
        candidate = f"r{index}"
        if candidate not in used and _half(candidate) == half:
            return candidate
        index += 1


def _ladder_record(half: str, used: set[str], *, delta1: float, m1: float = 1.0,
                   flip: int = 0, d: int = 0, delta2: float = 0.01) -> dict:
    return {
        "rid": _rid_of(half, used),
        "d": d,
        "m1": m1,
        "delta1": delta1,
        "delta2": delta2,
        "flip": flip,
    }


def test_ladder_flips_at_every_rung_keep_the_top_safety() -> None:
    used: set[str] = set()
    records = [
        _ladder_record("A", used, delta1=0.5),
        _ladder_record("B", used, delta1=0.5, m1=100.0, flip=1),
    ]
    safety, eps, report, ladder = _calibrate_ladder(records)
    assert safety == 4.0
    assert [entry["safety"] for entry in ladder] == list(SAFETY_LADDER)
    assert all(entry["flips"] >= 1 for entry in ladder)
    assert all(entry["retry"] is False for entry in ladder)
    assert report["checks"]["flips_outside_band_B"] == 1


def test_flip_resolved_at_rung_1_5_climbs_exactly_once() -> None:
    used: set[str] = set()
    # Bucket "0": eps1(s) = 2 * s * 0.5 = s.  A margin of 1.3 sits inside the
    # band at 1.5 but outside it at 1.15, and the B tail is not heavy.
    records = [
        _ladder_record("A", used, delta1=0.5),
        _ladder_record("B", used, delta1=0.7, m1=1.3, flip=1),
    ]
    safety, eps, report, ladder = _calibrate_ladder(records)
    assert safety == 1.5
    assert [entry["safety"] for entry in ladder] == [1.15, 1.5]
    assert ladder[0]["flips"] == 1 and ladder[0]["retry"] is False
    assert ladder[1]["flips"] == 0 and ladder[1]["retry"] is False


def test_retry_and_flips_together_climb_once_per_rung() -> None:
    used: set[str] = set()
    # Heavy B tail (1.0 > 1.5 * 0.5) AND a flip outside every rung's band.
    records = [
        _ladder_record("A", used, delta1=0.5),
        _ladder_record("B", used, delta1=1.0, m1=100.0, flip=1),
    ]
    safety, eps, report, ladder = _calibrate_ladder(records)
    assert safety == 4.0
    assert [entry["safety"] for entry in ladder] == list(SAFETY_LADDER)
    assert all(entry["retry"] is True for entry in ladder)
    assert all(entry["flips"] >= 1 for entry in ladder)


def test_explicit_safety_factor_1_15_still_climbs() -> None:
    assert _ladder_rungs(1.15) == list(SAFETY_LADDER)
    assert _ladder_rungs(2.0) == [2.0, 4.0]
    used: set[str] = set()
    records = [
        _ladder_record("A", used, delta1=0.5),
        _ladder_record("B", used, delta1=0.5, m1=3.0, flip=1),
    ]
    safety, eps, report, ladder = _calibrate_ladder(records, start=1.15)
    assert safety == 4.0
    assert ladder[0]["safety"] == 1.15 and ladder[0]["flips"] >= 1


def test_eps1_never_falls_below_the_floor() -> None:
    used: set[str] = set()
    records = [
        _ladder_record("A", used, delta1=0.0),
        _ladder_record("B", used, delta1=0.0, m1=0.5, flip=1, d=3),
    ]
    safety, eps, report, ladder = _calibrate_ladder(records)
    for entry in ladder:
        assert entry["eps1"] >= EPS_FLOOR
    for label, value in eps["eps1"].items():
        assert value >= EPS_FLOOR, f"bucket {label}: eps1 {value} < floor"
    # eps == max(EPS_FLOOR, 2 * safety * 0) collapses onto the floor itself.
    evaluated_eps, _report = _evaluate(records, 4.0)
    assert evaluated_eps["eps1"]["0"] == EPS_FLOOR


# --------------------------------------------------------------------------
# 8. Maximum-envelope pressure trace, fresh engines, bit-identical
# --------------------------------------------------------------------------


_PRESSURE_BASE = list(range(128))


def _pressure_requests() -> list[dict]:
    requests: list[dict] = [
        {"request_id": "steady-0", "arrival_ms": 0, "steady": True,
         "prompt_ids": [(position * 7 + 1) % TINY_VOCAB
                        for position in range(768)],
         "output_tokens": 24},
        {"request_id": "steady-1", "arrival_ms": 0, "steady": True,
         "prompt_ids": [(position * 5 + 2) % TINY_VOCAB
                        for position in range(512)],
         "output_tokens": 48},
        {"request_id": "steady-2", "arrival_ms": 0, "steady": True,
         "prompt_ids": [(position * 3 + 3) % TINY_VOCAB
                        for position in range(384)],
         "output_tokens": 32},
        {"request_id": "steady-3", "arrival_ms": 0, "steady": True,
         "prompt_ids": [(position * 11 + 4) % TINY_VOCAB
                        for position in range(129)],
         "output_tokens": 12},
    ]
    lengths = [130, 131, 129, 1, 768, 64]
    offsets = [0, 25, 100, 250, 500]
    outputs = [1, 64, 12, 8, 5, 3]
    for index in range(20):
        length = lengths[index % len(lengths)]
        if index < 3 and length >= 128:
            # Shared and near-matching 128-token prefixes.
            body = list(_PRESSURE_BASE)
            if index == 1:
                body[-1] = (body[-1] + 1) % TINY_VOCAB  # near match
            prompt = body + [((index + 7) * 13) % TINY_VOCAB] * (length - 128)
        else:
            prompt = [((index * 17 + position * 29 + 5) % TINY_VOCAB)
                      for position in range(length)]
        requests.append(
            {
                "request_id": f"late-{index}",
                "arrival_ms": offsets[index % len(offsets)],
                "steady": False,
                "prompt_ids": prompt,
                "output_tokens": outputs[index % len(outputs)],
            }
        )
    return requests


_ORACLE_MEMO: dict = {}


def _oracle_for(model, request) -> list[int]:
    key = (tuple(request["prompt_ids"]), int(request["output_tokens"]))
    if key not in _ORACLE_MEMO:
        _ORACLE_MEMO[key] = oracle_generate(
            model, request["prompt_ids"], int(request["output_tokens"]),
            device="cpu",
        ).token_ids
    return _ORACLE_MEMO[key]


def test_pressure_envelope_24_requests_bit_identical_twice(tiny) -> None:
    requests = _pressure_requests()
    assert len(requests) == 24
    runs = []
    for _ in range(2):
        context = type(
            "Context", (), {"target": tiny, "device": "cpu", "eos_id": 0,
                            "max_active": 8}
        )()
        engine = make_engine(context, "optimized")
        clock = HybridClock()
        record = run_replay(
            engine, requests, "pressure", clock=clock, sleep=clock.sleep
        )
        runs.append((record, engine.telemetry_snapshot()))

    first, second = runs
    for request in requests:
        rid = request["request_id"]
        expected = _oracle_for(tiny, request)
        assert first[0].token_ids[rid] == expected, f"{rid} off oracle"
        assert second[0].token_ids[rid] == expected, f"{rid} off oracle (run 2)"
        assert first[0].token_ids[rid] == second[0].token_ids[rid]
    for _record, snapshot in runs:
        assert snapshot["max_commits_per_request_per_step"] <= COMMIT_CAP
        assert snapshot["active_max"] <= 8
        assert snapshot["commits_total"] == sum(
            int(r["output_tokens"]) for r in requests
        )

    # Pressure trigger timing: the first fourth-token commit of a steady
    # stream fires the trigger, and offset-zero delayed requests release then.
    steady = [r["request_id"] for r in requests if r.get("steady")]
    fourth = min(
        first[0].commit_ms[rid][3] for rid in steady
        if len(first[0].commit_ms[rid]) > 3
    )
    assert first[0].trigger_ms == fourth
    zero_offset = [
        r["request_id"] for r in requests
        if not r.get("steady") and r["arrival_ms"] == 0
    ]
    assert zero_offset
    for rid in zero_offset:
        assert abs(first[0].scheduled_arrival_ms[rid] - first[0].trigger_ms) < 1e-6
