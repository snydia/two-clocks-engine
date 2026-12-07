"""Adversarial edge-case and stress tests for the Milestone 4 tools.

Covers ``benchmark/validate_results.py`` (guard/deadline/exactness boundaries,
a deterministic structural fuzz, request and token boundaries and the maximum
envelope), ``benchmark/run_colab_all.py`` (``build_steps`` purity, flag
propagation, dry-run import hygiene) and ``benchmark/live_check.py`` (config
selection with empty/missing parts and the ``_rows`` exactness contract).

Everything here is CPU only and offline.  Documents come from two sources:

* the real ``--smoke-cpu`` practice output (module fixture), used as the base
  for the structural fuzz, and
* a small hand-built document whose numbers sit exactly on rule boundaries,
  so a one-tick change flips the outcome.

Known accepted (non-error) variations are asserted explicitly and labelled
``documented accepted``.  No test sleeps; the only timing assertion is an
upper bound on tool runtime.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

import pytest

from benchmark.live_check import _rows
from benchmark.metrics import (
    p95_nearest_rank,
    pressure_p95_worst_gap,
)
from benchmark.replay import TrialRecord
from benchmark.run_colab_all import _resolve_out_dir, build_steps
from benchmark.synthetic import make_public_shaped
from benchmark.validate_results import (
    TRIALS_PER_VARIANT,
    VARIANTS,
    WORKLOADS,
    _first_mismatch,
    summarize,
    validate,
    workload_metrics,
)
from two_clocks.constants import MAX_OUTPUT, REPLAY_DEADLINE_S, TARGET_REVISION

ROOT = Path(__file__).resolve().parents[1]
SMOKE_VOCAB = 128
DEADLINE_MS = REPLAY_DEADLINE_S * 1000.0
GPU_T4 = "Tesla T4"
PINNED_ENV = {
    "gpu": GPU_T4,
    "torch": "2.12.0+cu126",
    "transformers": "5.15.1",
    "target_revision": TARGET_REVISION,
}


# ---------------------------------------------------------------------------
# Document builders
# ---------------------------------------------------------------------------


def _tokens(rid: str, count: int, salt: int = 0) -> list[int]:
    base = (sum(map(ord, rid)) * 3 + salt) % 997
    return [(base + 7 * k + 1) % 997 for k in range(count)]


def make_trial(
    specs: list[tuple[str, int, float]],
    *,
    ttft: float = 5.0,
    spacing: float = 2.0,
    ttft_by_rid: dict[str, float] | None = None,
    spacing_by_rid: dict[str, float] | None = None,
    last_by_rid: dict[str, float] | None = None,
    token_salt: int = 0,
    peak: float = 100.0,
) -> dict[str, Any]:
    """Build one schema trial: ``(rid, token count, scheduled arrival)`` specs."""
    ttft_by_rid = ttft_by_rid or {}
    spacing_by_rid = spacing_by_rid or {}
    last_by_rid = last_by_rid or {}
    token_ids: dict[str, list[int]] = {}
    scheduled: dict[str, float] = {}
    commits: dict[str, list[float]] = {}
    for rid, count, arrival in specs:
        token_ids[rid] = _tokens(rid, count, token_salt)
        scheduled[rid] = float(arrival)
        first = float(arrival) + float(ttft_by_rid.get(rid, ttft))
        step = float(spacing_by_rid.get(rid, spacing))
        values = [first + k * step for k in range(count)]
        override = last_by_rid.get(rid)
        if override is not None:
            if count > 1:
                assert float(override) >= values[-2], (
                    f"last_by_rid[{rid}] breaks monotonicity"
                )
            values[-1] = float(override)
        commits[rid] = values
    return {
        "peak_allocated_mib": peak,
        "token_ids": token_ids,
        "scheduled_arrival_ms": scheduled,
        "commit_ms": commits,
    }


BURST_SPECS: list[tuple[str, int, float]] = [
    ("b0", 2, 0.0),
    ("b1", 3, 10.0),
]
PRESSURE_SPECS: list[tuple[str, int, float]] = [
    ("s0", 12, 0.0),
    ("s1", 12, 0.0),
    ("s2", 12, 0.0),
    ("s3", 12, 0.0),
    ("p0", 8, 1000.0),
]


def mini_inputs() -> dict[str, list[dict]]:
    """Tokenized-input stand-in matching the default specs of this module."""
    burst = [
        {"request_id": "b0", "arrival_ms": 0.0, "output_tokens": 2},
        {"request_id": "b1", "arrival_ms": 10.0, "output_tokens": 3},
    ]
    pressure = [
        {
            "request_id": f"s{index}",
            "arrival_ms": 0.0,
            "output_tokens": 12,
            "steady": True,
        }
        for index in range(4)
    ]
    pressure.append(
        {"request_id": "p0", "arrival_ms": 1000.0, "output_tokens": 8}
    )
    return {"burst": burst, "pressure": pressure}


def make_document(
    burst_specs: list[tuple[str, int, float]] | None = None,
    pressure_specs: list[tuple[str, int, float]] | None = None,
    *,
    gpu: str = "cpu",
    variant_kwargs: Callable[[str, int], dict] | None = None,
) -> dict[str, Any]:
    """Full schema-valid document; ``variant_kwargs`` tunes trials per variant."""
    burst_specs = BURST_SPECS if burst_specs is None else burst_specs
    pressure_specs = PRESSURE_SPECS if pressure_specs is None else pressure_specs
    if variant_kwargs is None:
        variant_kwargs = lambda variant, index: {}  # noqa: E731
    workloads: dict[str, Any] = {}
    for name, specs in (("burst", burst_specs), ("pressure", pressure_specs)):
        workloads[name] = {
            variant: {
                "trials": [
                    make_trial(specs, **variant_kwargs(variant, index))
                    for index in range(TRIALS_PER_VARIANT)
                ]
            }
            for variant in VARIANTS
        }
    return {
        "environment": dict(PINNED_ENV, gpu=gpu),
        "workloads": workloads,
    }


def _each_trial(doc: dict, fn: Callable[[dict], None], workload: str = "burst") -> None:
    for variant in VARIANTS:
        for trial in doc["workloads"][workload][variant]["trials"]:
            fn(trial)


def _set_token_everywhere(doc: dict, rid: str, values: list[int]) -> None:
    for workload in WORKLOADS:
        for variant in VARIANTS:
            for trial in doc["workloads"][workload][variant]["trials"]:
                if rid in trial["token_ids"]:
                    trial["token_ids"][rid] = list(values)


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def inputs() -> dict[str, list[dict]]:
    return make_public_shaped(SMOKE_VOCAB)


@pytest.fixture(scope="module")
def smoke_document(tmp_path_factory) -> dict:
    output = tmp_path_factory.mktemp("m4-edge") / "practice.json"
    completed = subprocess.run(
        [
            sys.executable,
            "benchmark/run_practice.py",
            "--smoke-cpu",
            "--out",
            str(output),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, (
        "smoke run failed with exit code "
        f"{completed.returncode}\nstdout:\n{completed.stdout}\n"
        f"stderr:\n{completed.stderr}"
    )
    return json.loads(output.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 1. Guard boundaries
# ---------------------------------------------------------------------------


def _burst_makespan_kwargs(last_opt: float) -> Callable[[str, int], dict]:
    def fn(variant: str, index: int) -> dict:
        if variant == "baseline":
            return {"last_by_rid": {"b0": 100.0, "b1": 90.0}}
        return {
            "last_by_rid": {"b0": last_opt, "b1": max(19.0, last_opt - 10.0)}
        }

    return fn


@pytest.mark.parametrize(
    ("last_opt", "valid"), [(125.0, True), (125.1, False)]
)
def test_burst_makespan_guard_boundary(last_opt: float, valid: bool) -> None:
    doc = make_document(gpu=GPU_T4, variant_kwargs=_burst_makespan_kwargs(last_opt))
    metrics = workload_metrics(doc, "burst")
    assert metrics["variants"]["baseline"]["makespan"] == pytest.approx(100.0)
    assert metrics["variants"]["optimized"]["makespan"] == pytest.approx(last_opt)
    errors = validate(doc)
    assert (errors == []) is valid, errors
    if not valid:
        assert any("1.25x baseline" in error for error in errors), errors
        assert any("burst/optimized" in error for error in errors), errors


def _pressure_ttft_kwargs(ttft_opt: float) -> Callable[[str, int], dict]:
    steady_last = {rid: 4000.0 for rid, _, _ in PRESSURE_SPECS}

    def fn(variant: str, index: int) -> dict:
        if variant == "baseline":
            return {"ttft": 100.0, "last_by_rid": dict(steady_last)}
        return {"ttft": ttft_opt}

    return fn


@pytest.mark.parametrize(
    ("ttft_opt", "valid"), [(125.0, True), (125.1, False)]
)
def test_pressure_ttft_guard_boundary(ttft_opt: float, valid: bool) -> None:
    doc = make_document(
        gpu=GPU_T4, variant_kwargs=_pressure_ttft_kwargs(ttft_opt)
    )
    metrics = workload_metrics(doc, "pressure")
    assert metrics["variants"]["baseline"]["ttft"] == pytest.approx(100.0)
    assert metrics["variants"]["optimized"]["ttft"] == pytest.approx(ttft_opt)
    errors = validate(doc)
    assert (errors == []) is valid, errors
    if not valid:
        assert any("p95 TTFT" in error for error in errors), errors
        assert any("pressure/optimized" in error for error in errors), errors


def test_guard_enforced_only_when_gpu_is_not_cpu() -> None:
    def fn(variant: str, index: int) -> dict:
        if variant == "baseline":
            return {"last_by_rid": {"b0": 100.0, "b1": 90.0}}
        return {"last_by_rid": {"b0": 125.1, "b1": 115.1}}

    cpu_doc = make_document(gpu="cpu", variant_kwargs=fn)
    assert validate(cpu_doc) == []
    assert "not scored (CPU smoke)" in summarize(cpu_doc)

    t4_doc = make_document(gpu=GPU_T4, variant_kwargs=fn)
    errors = validate(t4_doc)
    assert any("1.25x baseline" in error for error in errors), errors

    # The CPU exemption does not extend to --require-t4.
    t4_errors = validate(cpu_doc, require_t4=True)
    assert any("T4" in error for error in t4_errors), t4_errors


def test_t4_labelled_valid_document_passes_require_t4() -> None:
    doc = make_document(gpu=GPU_T4)
    assert validate(doc) == []
    assert validate(doc, require_t4=True) == []


def test_t4_labelled_wrong_versions_fail_require_t4() -> None:
    doc = make_document(gpu=GPU_T4)
    doc["environment"]["torch"] = "2.11.0+cu126"
    doc["environment"]["transformers"] = "5.16.0"
    doc["environment"]["target_revision"] = "0" * 40
    errors = validate(doc, require_t4=True)
    assert any("torch" in error for error in errors), errors
    assert any("transformers" in error for error in errors), errors
    assert any("target_revision" in error for error in errors), errors
    # Without --require-t4 the same document is only checked structurally.
    assert validate(doc) == []


# ---------------------------------------------------------------------------
# 2. Deadline boundaries
# ---------------------------------------------------------------------------


def test_commit_exactly_at_deadline_passes() -> None:
    doc = make_document(
        variant_kwargs=lambda variant, index: {"last_by_rid": {"b0": DEADLINE_MS}}
    )
    assert validate(doc) == []


def test_commit_half_ms_past_deadline_fails() -> None:
    doc = make_document(
        variant_kwargs=lambda variant, index: {
            "last_by_rid": {"b0": DEADLINE_MS + 0.5}
        }
    )
    # The per-commit cap check fires first and short-circuits validation, so
    # the error is the schema one, not the makespan one.
    errors = validate(doc)
    assert any("replay deadline" in error for error in errors), errors


def test_commit_before_scheduled_arrival_fails() -> None:
    doc = make_document()

    def shift(trial: dict) -> None:
        trial["commit_ms"]["b1"][0] = 9.5  # b1 is scheduled at 10.0 ms

    _each_trial(doc, shift)
    errors = validate(doc)
    assert any(
        "first commit precedes scheduled arrival" in error for error in errors
    ), errors


def test_non_monotonic_commit_fails() -> None:
    doc = make_document()

    def swap(trial: dict) -> None:
        commits = trial["commit_ms"]["b0"]
        commits[0], commits[1] = commits[1], commits[0]

    _each_trial(doc, swap)
    errors = validate(doc)
    assert any("not non-decreasing" in error for error in errors), errors


def test_commit_list_length_mismatch_fails() -> None:
    doc = make_document()

    def drop_last(trial: dict) -> None:
        trial["commit_ms"]["b1"].pop()

    _each_trial(doc, drop_last)
    errors = validate(doc)
    assert any(
        "commit_ms length 2 != token count 3" in error for error in errors
    ), errors


def test_makespan_deadline_boundary_at_deadline_minus_arrival() -> None:
    # makespan = last commit - earliest arrival: 90000.0 - 0.0 passes,
    # 90000.5 - 0.0 fails even when every single commit is under the cap.
    def kwargs(last: float) -> Callable[[str, int], dict]:
        def fn(variant: str, index: int) -> dict:
            if variant == "baseline":
                return {"last_by_rid": {"b0": 100.0, "b1": 90.0}}
            return {
                "ttft": 1.0,
                "spacing": 0.5,
                "last_by_rid": {"b0": last, "b1": max(15.0, last - 10.0)},
            }

        return fn

    # cpu: guards are skipped, so only the deadline rule is under test here.
    ok = make_document(gpu="cpu", variant_kwargs=kwargs(DEADLINE_MS))
    assert validate(ok) == []
    late = make_document(gpu="cpu", variant_kwargs=kwargs(DEADLINE_MS + 0.5))
    errors = validate(late)
    assert any("replay deadline" in error for error in errors), errors


# ---------------------------------------------------------------------------
# 3. Nearest-rank p95 for the official sizes
# ---------------------------------------------------------------------------


def test_p95_nearest_rank_official_sizes() -> None:
    assert p95_nearest_rank(range(1, 13)) == 12.0  # 12 values -> 12th
    assert p95_nearest_rank(range(1, 5)) == 4.0  # 4 maxima -> 4th
    assert p95_nearest_rank(range(1, 21)) == 19.0  # 20 values -> 19th
    assert p95_nearest_rank([9, 1, 5, 7, 3, 11, 2, 6, 8, 4, 12, 10]) == 12.0
    assert p95_nearest_rank([3.0, 1.0, 4.0, 2.0]) == 4.0


def _delayed_pressure_specs(count: int) -> list[tuple[str, int, float]]:
    return PRESSURE_SPECS[:4] + [
        (f"p{index}", 8, 500.0 + 50.0 * index) for index in range(count)
    ]


def test_pressure_ttft_p95_takes_the_twelfth_of_twelve_values() -> None:
    specs = _delayed_pressure_specs(8)  # 4 steady + 8 delayed = 12 TTFT values
    big_last = {rid: 4000.0 for rid, _, _ in specs}

    def fn(variant: str, index: int) -> dict:
        if variant == "baseline":
            return {"ttft": 10.0, "last_by_rid": dict(big_last)}
        return {"ttft": 10.0, "ttft_by_rid": {"p7": 1000.0}}

    doc = make_document(specs, specs, gpu=GPU_T4, variant_kwargs=fn)
    metrics = workload_metrics(doc, "pressure")
    # Nearest rank ceil(0.95 * 12) = 12: the maximum TTFT is the p95, so the
    # single 1000 ms outlier fails the guard.  A rule that trimmed the maximum
    # (or interpolated below rank 12) would report 10.0 ms and accept the
    # document, so this guard outcome discriminates the two rules.
    assert metrics["variants"]["optimized"]["ttft"] == pytest.approx(1000.0)
    errors = validate(doc)
    guard_errors = [error for error in errors if "p95 TTFT" in error]
    # Only the optimized variant is guard-checked in validate(); the ablation
    # guard flag is computed for the summary table but not enforced there.
    assert len(guard_errors) == 1, errors  # optimized
    assert errors == guard_errors, errors


def test_pressure_ttft_p95_takes_the_nineteenth_of_twenty_values() -> None:
    specs = _delayed_pressure_specs(16)  # 20 TTFT values
    big_last = {rid: 4000.0 for rid, _, _ in specs}

    def fn(variant: str, index: int) -> dict:
        if variant == "baseline":
            return {"ttft": 10.0, "last_by_rid": dict(big_last)}
        return {"ttft": 10.0, "ttft_by_rid": {"p15": 1000.0}}

    doc = make_document(specs, specs, gpu=GPU_T4, variant_kwargs=fn)
    metrics = workload_metrics(doc, "pressure")
    # Nearest rank ceil(0.95 * 20) = 19, not 20: the single 1000 ms outlier is
    # rank 20 and must NOT raise the p95.  A max-based rule would wrongly fail.
    assert metrics["variants"]["optimized"]["ttft"] == pytest.approx(10.0)
    assert validate(doc) == []


def test_pressure_gap_p95_is_the_fourth_of_four_maxima() -> None:
    def fn(variant: str, index: int) -> dict:
        return {
            "ttft": 5.0,
            "spacing_by_rid": {"s0": 4.0, "s1": 6.0, "s2": 8.0, "s3": 100.0},
        }

    doc = make_document(variant_kwargs=fn)
    metrics = workload_metrics(doc, "pressure", mini_inputs())
    for variant in VARIANTS:
        # The largest gap of s3 (100.0) is the 4th sorted maximum: it is the
        # p95.  A mean (29.5) or median rule would report a different number.
        assert metrics["variants"][variant]["gap"] == pytest.approx(100.0), variant

    record = TrialRecord(
        token_ids={rid: [1] for rid in ("s0", "s1", "s2", "s3")},
        scheduled_arrival_ms={rid: 0.0 for rid in ("s0", "s1", "s2", "s3")},
        commit_ms={
            "s0": [0.0, 4.0],
            "s1": [0.0, 6.0],
            "s2": [0.0, 8.0],
            "s3": [0.0, 100.0],
        },
    )
    assert pressure_p95_worst_gap(record, ["s0", "s1", "s2", "s3"]) == 100.0


# ---------------------------------------------------------------------------
# 4. Exactness
# ---------------------------------------------------------------------------


def test_one_differing_token_is_rejected_in_both_variants() -> None:
    doc = make_document()
    doc["workloads"]["burst"]["optimized"]["trials"][0]["token_ids"]["b0"][1] += 1
    errors = validate(doc)
    assert any(
        "burst/optimized trial 0" in error and "differs from baseline" in error
        for error in errors
    ), errors

    doc2 = make_document()
    doc2["workloads"]["pressure"]["ablation"]["trials"][1]["token_ids"]["s2"][0] += 1
    errors2 = validate(doc2)
    assert any(
        "pressure/ablation trial 1" in error and "differs from baseline" in error
        for error in errors2
    ), errors2


def test_shorter_and_longer_lists_with_identical_prefix_are_rejected() -> None:
    doc = make_document()
    base = doc["workloads"]["burst"]["baseline"]["trials"][0]["token_ids"]["b0"]
    for trial in doc["workloads"]["burst"]["optimized"]["trials"]:
        trial["token_ids"]["b0"] = list(base[:-1])  # identical prefix, shorter
        trial["commit_ms"]["b0"] = trial["commit_ms"]["b0"][:-1]
    errors = validate(doc)
    assert any("differs from baseline" in error for error in errors), errors

    doc2 = make_document()
    base2 = doc2["workloads"]["burst"]["baseline"]["trials"][0]["token_ids"]["b1"]
    for trial in doc2["workloads"]["burst"]["ablation"]["trials"]:
        trial["token_ids"]["b1"] = list(base2) + [7]  # identical prefix, longer
        trial["commit_ms"]["b1"] = trial["commit_ms"]["b1"] + [99.0]
    errors2 = validate(doc2)
    assert any("differs from baseline" in error for error in errors2), errors2


def test_mismatch_in_trial_two_only_is_caught() -> None:
    doc = make_document()
    doc["workloads"]["burst"]["optimized"]["trials"][2]["token_ids"]["b0"][0] += 1
    errors = validate(doc)
    burst_errors = [error for error in errors if error.startswith("burst/")]
    assert len(burst_errors) == 1, errors
    assert "trial 2" in burst_errors[0] and "differs from baseline" in burst_errors[0]


def test_identical_variants_pass_and_baseline_equals_itself() -> None:
    doc = make_document()
    assert validate(doc) == []
    baseline = doc["workloads"]["burst"]["baseline"]["trials"][0]["token_ids"]
    assert _first_mismatch(baseline, dict(baseline)) is None
    metrics = workload_metrics(doc, "burst")
    for variant in VARIANTS:
        assert metrics["variants"][variant]["exact"] == 1.0
        assert metrics["variants"][variant]["exact_min"] == 1.0


def test_oracle_catches_a_single_token_change() -> None:
    doc = make_document()
    oracle = {
        workload: copy.deepcopy(
            doc["workloads"][workload]["baseline"]["trials"][0]["token_ids"]
        )
        for workload in WORKLOADS
    }
    assert validate(doc, oracle=oracle) == []
    oracle["burst"]["b0"][0] += 1
    errors = validate(doc, oracle=oracle)
    assert any("differs from oracle" in error for error in errors), errors


# ---------------------------------------------------------------------------
# 5. Structural fuzz (deterministic mutation table, no hypothesis dependency)
# ---------------------------------------------------------------------------


def _rename_key(obj: dict, old: str, new: str) -> None:
    obj[new] = obj.pop(old)


def _mutation_table() -> dict[str, tuple[Callable[[dict], None], str | None]]:
    """Fixed mutation table: name -> (mutator, required error substring).

    ``None`` means the mutation must be rejected but the message is not
    pinned.  Every entry starts from the valid smoke document.
    """
    table: dict[str, tuple[Callable[[dict], None], str | None]] = {}

    def add(
        name: str,
        fn: Callable[[dict], None],
        needle: str | None = None,
    ) -> None:
        table[name] = (fn, needle)

    # Environment and top level.
    add("delete_env_key", lambda d: d["environment"].pop("torch"),
        "environment missing keys")
    add("rename_env_key",
        lambda d: _rename_key(d["environment"], "gpu", "gpus"), "environment missing keys")
    add("env_gpu_empty", lambda d: d["environment"].__setitem__("gpu", ""),
        "non-empty string")
    add("env_gpu_whitespace", lambda d: d["environment"].__setitem__("gpu", "   "),
        "non-empty string")
    add("env_gpu_null", lambda d: d["environment"].__setitem__("gpu", None),
        "non-empty string")
    add("env_gpu_int", lambda d: d["environment"].__setitem__("gpu", 5),
        "non-empty string")
    add("extra_top_level_key", lambda d: d.__setitem__("extra", 1),
        "unexpected top-level keys")
    add("delete_workloads", lambda d: d.pop("workloads"), "missing top-level keys")
    add("workloads_not_object", lambda d: d.__setitem__("workloads", []),
        "workloads must be an object")
    add("rename_workload", lambda d: _rename_key(d["workloads"], "burst", "bursts"),
        "missing workload names")

    # Variants and trials.
    add("missing_variant", lambda d: d["workloads"]["burst"].pop("optimized"),
        "missing variants ['optimized']")
    add("extra_variant",
        lambda d: d["workloads"]["burst"].__setitem__(
            "extra", copy.deepcopy(d["workloads"]["burst"]["baseline"])),
        "unexpected variants")
    add("variant_missing_trials_key",
        lambda d: d["workloads"]["burst"]["baseline"].pop("trials"),
        "must contain exactly ['trials']")
    add("variant_extra_key",
        lambda d: d["workloads"]["burst"]["baseline"].__setitem__("note", "x"),
        "must contain exactly ['trials']")
    add("trials_null", lambda d: d["workloads"]["burst"]["baseline"].__setitem__("trials", None),
        "must be a list")
    add("trials_dict", lambda d: d["workloads"]["burst"]["baseline"].__setitem__("trials", {}),
        "must be a list")
    add("two_trials", lambda d: d["workloads"]["burst"]["baseline"]["trials"].__setitem__(
        slice(None, 2), []), "must have 3 trials")
    add("four_trials",
        lambda d: d["workloads"]["burst"]["baseline"]["trials"].append(
            copy.deepcopy(d["workloads"]["burst"]["baseline"]["trials"][0])),
        "must have 3 trials")
    add("empty_trials", lambda d: d["workloads"]["burst"]["baseline"]["trials"].__setitem__(
        slice(None), []), "must have 3 trials")
    add("trial_null", lambda d: d["workloads"]["burst"]["baseline"]["trials"].__setitem__(1, None),
        "must be an object")
    add("trial_missing_key", lambda d: d["workloads"]["burst"]["baseline"]["trials"][0].pop("commit_ms"),
        "!= ['commit_ms'")
    add("trial_extra_key",
        lambda d: d["workloads"]["burst"]["baseline"]["trials"][0].__setitem__("extra", 1),
        "!= ['commit_ms'")

    # Peak memory field.
    add("peak_negative", lambda d: d["workloads"]["burst"]["baseline"]["trials"][0]
        .__setitem__("peak_allocated_mib", -1.0), "non-negative")
    add("peak_string", lambda d: d["workloads"]["burst"]["baseline"]["trials"][0]
        .__setitem__("peak_allocated_mib", "3.0"), "finite non-negative")
    add("peak_bool", lambda d: d["workloads"]["burst"]["baseline"]["trials"][0]
        .__setitem__("peak_allocated_mib", True), "finite non-negative")
    add("peak_null", lambda d: d["workloads"]["burst"]["baseline"]["trials"][0]
        .__setitem__("peak_allocated_mib", None), "finite non-negative")
    add("peak_nan", lambda d: d["workloads"]["burst"]["baseline"]["trials"][0]
        .__setitem__("peak_allocated_mib", float("nan")), "finite non-negative")
    add("peak_inf", lambda d: d["workloads"]["burst"]["baseline"]["trials"][0]
        .__setitem__("peak_allocated_mib", float("inf")), "finite non-negative")

    # Per-request field containers.
    add("token_ids_not_object",
        lambda d: d["workloads"]["burst"]["baseline"]["trials"][0].__setitem__("token_ids", []),
        "token/time fields must be objects")
    add("commit_ms_not_object",
        lambda d: d["workloads"]["burst"]["baseline"]["trials"][0].__setitem__("commit_ms", 5),
        "token/time fields must be objects")
    add("scheduled_not_object",
        lambda d: d["workloads"]["burst"]["baseline"]["trials"][0]
        .__setitem__("scheduled_arrival_ms", "x"), "token/time fields must be objects")
    add("missing_id_in_token_ids",
        lambda d: d["workloads"]["burst"]["baseline"]["trials"][0]["token_ids"].pop("b0"),
        "request-id key sets differ")
    add("missing_id_in_commit_ms",
        lambda d: d["workloads"]["burst"]["baseline"]["trials"][0]["commit_ms"].pop("b0"),
        "request-id key sets differ")
    add("missing_id_in_scheduled",
        lambda d: d["workloads"]["burst"]["baseline"]["trials"][0]
        ["scheduled_arrival_ms"].pop("b0"), "request-id key sets differ")
    add("duplicate_id_across_variants",
        lambda d: d["workloads"]["burst"]["optimized"]["trials"][1]["token_ids"]
        .__setitem__("zz", [1, 2]), "differs from earlier")

    # Token values.
    def _b0(doc: dict) -> dict:
        return doc["workloads"]["burst"]["baseline"]["trials"][0]

    add("token_entry_not_list", lambda d: _b0(d)["token_ids"].__setitem__("b0", 5),
        "token_ids must be a list")
    add("token_list_empty", lambda d: _b0(d)["token_ids"].__setitem__("b0", []),
        "has 0 tokens, expected 1..64")
    add("token_list_65",
        lambda d: _b0(d)["token_ids"].__setitem__("b0", [1] * (MAX_OUTPUT + 1)),
        "has 65 tokens")
    add("token_string", lambda d: _b0(d)["token_ids"]["b0"].__setitem__(0, "5"),
        "plain ints")
    add("token_float", lambda d: _b0(d)["token_ids"]["b0"].__setitem__(0, 5.0),
        "plain ints")
    add("token_bool", lambda d: _b0(d)["token_ids"]["b0"].__setitem__(0, True),
        "plain ints")
    add("token_nested_list", lambda d: _b0(d)["token_ids"]["b0"].__setitem__(0, [5]),
        "plain ints")
    add("token_nan", lambda d: _b0(d)["token_ids"]["b0"].__setitem__(0, float("nan")),
        "plain ints")
    add("token_negative", lambda d: _b0(d)["token_ids"]["b0"].__setitem__(0, -1),
        "0..2147483647")
    add("token_too_large", lambda d: _b0(d)["token_ids"]["b0"].__setitem__(0, 2**31),
        "0..2147483647")

    # Commit timestamps.
    add("commit_string", lambda d: _b0(d)["commit_ms"]["b0"].__setitem__(0, "1.0"),
        "commit_ms values must be numbers")
    add("commit_bool", lambda d: _b0(d)["commit_ms"]["b0"].__setitem__(0, True),
        "commit_ms values must be numbers")
    add("commit_nan", lambda d: _b0(d)["commit_ms"]["b0"].__setitem__(0, float("nan")),
        "commit_ms values must be finite")
    add("commit_inf", lambda d: _b0(d)["commit_ms"]["b0"].__setitem__(0, float("inf")),
        "commit_ms values must be finite")
    add("commit_non_monotonic",
        lambda d: _b0(d)["commit_ms"]["b0"].__setitem__(0, 1e9)
        or _b0(d)["commit_ms"]["b0"].__setitem__(1, 0.5), "not non-decreasing")
    add("commit_before_arrival", lambda d: _b0(d)["commit_ms"]["b0"].__setitem__(0, -1.0),
        "first commit precedes scheduled arrival")
    add("commit_over_deadline", lambda d: _b0(d)["commit_ms"]["b0"].__setitem__(-1, 90001.0),
        "replay deadline")

    # Scheduled arrivals.
    add("arrival_negative", lambda d: _b0(d)["scheduled_arrival_ms"].__setitem__("b0", -5.0),
        "is negative")
    add("arrival_nan", lambda d: _b0(d)["scheduled_arrival_ms"].__setitem__("b0", float("nan")),
        "must be finite")
    add("arrival_string", lambda d: _b0(d)["scheduled_arrival_ms"].__setitem__("b0", "5"),
        "must be a number")
    add("arrival_bool", lambda d: _b0(d)["scheduled_arrival_ms"].__setitem__("b0", True),
        "must be a number")

    # Extra workload.
    add("extra_workload",
        lambda d: d["workloads"].__setitem__(
            "extra", copy.deepcopy(d["workloads"]["burst"])),
        "unexpected workload names")

    return table


MUTATIONS = _mutation_table()


@pytest.mark.parametrize("name", sorted(MUTATIONS))
def test_structural_fuzz_mutation_is_rejected(
    name: str, smoke_document: dict, inputs: dict
) -> None:
    mutate, needle = MUTATIONS[name]
    doc = copy.deepcopy(smoke_document)
    mutate(doc)  # mutators change the copy in place and return None
    try:
        errors = validate(doc, inputs)
    except Exception as exc:  # pragma: no cover - the fuzz contract
        pytest.fail(f"validate raised on mutation {name!r}: {exc!r}")
    assert errors, f"validator accepted the {name!r} mutation"
    if needle is not None:
        assert any(needle in error for error in errors), (name, errors)


def test_fuzz_documented_accepted_variations(
    smoke_document: dict, inputs: dict
) -> None:
    # documented accepted: integer-valued times and peak.
    doc = copy.deepcopy(smoke_document)

    def to_int(value: float) -> int:
        return int(round(value))

    for workload in WORKLOADS:
        for variant in VARIANTS:
            for trial in doc["workloads"][workload][variant]["trials"]:
                trial["peak_allocated_mib"] = to_int(trial["peak_allocated_mib"])
                trial["commit_ms"] = {
                    rid: [to_int(value) for value in values]
                    for rid, values in trial["commit_ms"].items()
                }
                trial["scheduled_arrival_ms"] = {
                    rid: to_int(value)
                    for rid, value in trial["scheduled_arrival_ms"].items()
                }
    assert validate(doc, inputs) == []

    # documented accepted: trial order is not significant.
    doc2 = copy.deepcopy(smoke_document)
    for workload in WORKLOADS:
        for variant in VARIANTS:
            doc2["workloads"][workload][variant]["trials"].reverse()
    assert validate(doc2, inputs) == []

    # documented accepted: a token change applied identically to every variant
    # stays exact (the oracle is not part of this document).
    doc3 = copy.deepcopy(smoke_document)
    original = doc3["workloads"]["burst"]["baseline"]["trials"][0]["token_ids"]["b0"]
    _set_token_everywhere(doc3, "b0", [(token + 1) % SMOKE_VOCAB for token in original])
    assert validate(doc3, inputs) == []


# ---------------------------------------------------------------------------
# 6. Request and token boundaries
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("count", "valid"),
    [(1, True), (MAX_OUTPUT, True), (0, False), (MAX_OUTPUT + 1, False)],
)
def test_output_token_count_boundaries(count: int, valid: bool) -> None:
    doc = make_document(burst_specs=[("b0", count, 0.0), ("b1", 3, 10.0)])
    errors = validate(doc)
    assert (errors == []) is valid, errors
    if not valid:
        assert any(
            f"expected 1..{MAX_OUTPUT}" in error for error in errors
        ), errors


def test_output_count_boundaries_against_the_inputs_budget() -> None:
    # With inputs, a token list shorter or longer than the budget is rejected
    # even when it sits inside the global 1..64 range.
    doc = make_document()
    for trial in doc["workloads"]["burst"]["optimized"]["trials"]:
        trial["token_ids"]["b1"] = trial["token_ids"]["b1"][:2]
    errors = validate(doc, mini_inputs())
    assert any("budget is" in error for error in errors), errors


@pytest.mark.parametrize(
    ("token", "valid"),
    [(0, True), (2**31 - 1, True), (-1, False), (2**31, False)],
)
def test_token_id_boundaries(token: int, valid: bool) -> None:
    doc = make_document()
    _set_token_everywhere(doc, "b0", [token, token])
    errors = validate(doc)
    assert (errors == []) is valid, errors
    if not valid:
        assert any("0..2147483647" in error for error in errors), errors


@pytest.mark.parametrize(("delta", "valid"), [(1e-6, True), (1e-3, False)])
def test_scheduled_arrival_must_match_inputs(delta: float, valid: bool) -> None:
    doc = make_document()
    # b0 is scheduled at 0.0 in the inputs, so the comparison is exactly
    # |delta| against the 1e-6 tolerance with no rounding noise.
    for variant in VARIANTS:
        for trial in doc["workloads"]["burst"][variant]["trials"]:
            trial["scheduled_arrival_ms"]["b0"] = delta
    errors = validate(doc, mini_inputs())
    assert (errors == []) is valid, errors
    if not valid:
        assert any("scheduled_arrival_ms" in error for error in errors), errors


# ---------------------------------------------------------------------------
# 7. Scale and stress: the maximum official envelope
# ---------------------------------------------------------------------------


def _envelope_specs() -> tuple[list, list]:
    burst = [(f"r{index}", MAX_OUTPUT, float((index * 208) % 5000)) for index in range(24)]
    pressure = [(f"s{index}", MAX_OUTPUT, 0.0) for index in range(4)] + [
        (f"p{index}", MAX_OUTPUT, float((index * 303) % 5000)) for index in range(20)
    ]
    return burst, pressure


def test_maximum_envelope_document_validates_quickly() -> None:
    burst, pressure = _envelope_specs()
    doc = make_document(burst, pressure)  # 24 requests, 64 outputs, 3x3 trials
    tokens = sum(
        len(trial["token_ids"][rid])
        for workload in WORKLOADS
        for variant in VARIANTS
        for trial in doc["workloads"][workload][variant]["trials"]
        for rid in trial["token_ids"]
    )
    assert tokens == 2 * 3 * 3 * 24 * MAX_OUTPUT

    start = time.perf_counter()
    errors = validate(doc)
    validate_s = time.perf_counter() - start
    assert errors == [], errors[:5]
    assert validate_s < 5.0, f"validate took {validate_s:.2f}s"

    start = time.perf_counter()
    table = summarize(doc)
    summarize_s = time.perf_counter() - start
    assert "burst" in table and "pressure" in table
    assert summarize_s < 5.0, f"summarize took {summarize_s:.2f}s"


# ---------------------------------------------------------------------------
# 8. benchmark/run_colab_all.py
# ---------------------------------------------------------------------------


EXPECTED_STEP_ORDER = [
    "environment",
    "prepare_inputs",
    "probe",
    "calibrate",
    "practice",
    "validate",
    "ablate_prefix_cache",
    "ablate_prefill_policy",
    "live_check",
    "live_check_ablation",
    "aggregate_extra_ablations",
    "summary",
]


def _runner_args(**overrides: Any) -> argparse.Namespace:
    options = {
        "all": True,
        "out_dir": "results",
        "trials": 3,
        "skip_calibration": False,
        "skip_probe": False,
        "install": False,
        "dry_run": True,
        "calibration_min_positions": 20000,
        "calibration_max_seconds": 1800.0,
    }
    options.update(overrides)
    return argparse.Namespace(**options)


def _fingerprint(steps: list) -> list:
    return [
        (
            step.name,
            list(step.argv) if step.argv is not None else None,
            dict(step.env),
            step.note,
        )
        for step in steps
    ]


def test_build_steps_is_deterministic_and_pure() -> None:
    first = build_steps(_runner_args())
    second = build_steps(_runner_args())
    assert _fingerprint(first) == _fingerprint(second)
    assert [step.name for step in first] == EXPECTED_STEP_ORDER


def test_build_steps_trials_flag_propagates() -> None:
    steps = build_steps(_runner_args(trials=1))
    with_trials = {
        step.name
        for step in steps
        if step.argv is not None and "--trials" in step.argv
    }
    assert {"practice", "ablate_prefix_cache", "ablate_prefill_policy"} <= with_trials
    for step in steps:
        if step.argv is not None and "--trials" in step.argv:
            assert step.argv[step.argv.index("--trials") + 1] == "1", step.name


def test_build_steps_skips_flags_remove_steps() -> None:
    steps = build_steps(_runner_args(skip_probe=True, skip_calibration=True))
    names = [step.name for step in steps]
    assert "probe" not in names and "calibrate" not in names
    assert len(names) == len(EXPECTED_STEP_ORDER) - 2


def test_build_steps_resolves_relative_and_absolute_out_dirs() -> None:
    assert _resolve_out_dir("results") == ROOT / "results"
    absolute = _resolve_out_dir("/var/tmp/x")
    assert absolute.is_absolute()
    assert absolute == Path("/var/tmp/x")

    steps = build_steps(_runner_args(out_dir="/var/tmp/x"))
    practice = next(step for step in steps if step.name == "practice")
    check = next(step for step in steps if step.name == "validate")
    ablate = next(step for step in steps if step.name == "ablate_prefix_cache")
    assert "/var/tmp/x/practice.json" in practice.argv
    assert "/var/tmp/x/practice.json" in check.argv
    assert "/var/tmp/x/extra_ablations_prefix_cache.json" in ablate.argv
    assert str(ROOT / "public-inputs.json") in check.argv


def test_dry_run_never_imports_torch_or_transformers(tmp_path: Path) -> None:
    shadow = tmp_path / "shadow"
    shadow.mkdir()
    (shadow / "torch.py").write_text(
        "raise ImportError('dry-run must not import torch')\n", encoding="utf-8"
    )
    (shadow / "transformers.py").write_text(
        "raise ImportError('dry-run must not import transformers')\n",
        encoding="utf-8",
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(shadow), env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    completed = subprocess.run(
        [sys.executable, "benchmark/run_colab_all.py", "--dry-run"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, (
        f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
    )
    assert "[dry-run] 1. environment:" in completed.stdout
    for name in EXPECTED_STEP_ORDER:
        assert f". {name}:" in completed.stdout


# ---------------------------------------------------------------------------
# 9. benchmark/live_check.py
# ---------------------------------------------------------------------------


def _run_live_check(config: dict, tmp_path: Path, name: str) -> subprocess.CompletedProcess:
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return subprocess.run(
        [
            sys.executable,
            "benchmark/live_check.py",
            "--smoke-cpu",
            "--config",
            str(path),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def test_live_check_two_burst_requests_and_no_pressure_part(tmp_path: Path) -> None:
    completed = _run_live_check(
        {"burst": {"request_ids": ["b0", "b4"]}}, tmp_path, "no_pressure"
    )
    assert completed.returncode == 0, (
        f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
    )
    assert "all requests exact: yes" in completed.stdout
    # A missing pressure part falls back to the default selection instead of
    # crashing: the pressure block is still printed and stays exact.
    assert "== pressure ==" in completed.stdout
    assert "s0" in completed.stdout


def test_live_check_empty_and_subset_parts(tmp_path: Path) -> None:
    completed = _run_live_check(
        {
            "burst": {"request_ids": ["b0", "b4"]},
            "pressure": {"request_ids": ["s0", "p0"]},
        },
        tmp_path,
        "subset",
    )
    assert completed.returncode == 0, (
        f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
    )
    assert "all requests exact: yes" in completed.stdout
    assert "b0" in completed.stdout and "b4" in completed.stdout
    assert "b8" not in completed.stdout  # the burst subset really filtered

    # An empty request_ids list is also handled (documented accepted case:
    # it selects an empty part rather than falling back to a default).
    completed = _run_live_check(
        {"burst": {"request_ids": []}, "pressure": {"request_ids": []}},
        tmp_path,
        "empty",
    )
    assert completed.returncode == 0, (
        f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
    )
    assert "all requests exact: yes" in completed.stdout


def test_rows_marks_inexact_when_a_token_changes() -> None:
    record = TrialRecord(
        token_ids={"r0": [10, 20], "r1": [5]},
        scheduled_arrival_ms={"r0": 0.0, "r1": 4.0},
        commit_ms={"r0": [1.0, 3.5], "r1": [7.0]},
    )
    expected = {"r0": [10, 20], "r1": [5]}
    rows = _rows(record, expected)
    assert [row["exact"] for row in rows] == [True, True]
    assert rows[0]["ttft_ms"] == pytest.approx(1.0)
    assert rows[0]["max_gap_ms"] == pytest.approx(2.5)

    # One changed token -> exact false; the run cannot fake exactness.
    rows = _rows(record, {"r0": [10, 21], "r1": [5]})
    assert rows[0]["exact"] is False and rows[1]["exact"] is True

    # Shorter list with an identical prefix -> exact false.
    rows = _rows(record, {"r0": [10], "r1": [5]})
    assert rows[0]["exact"] is False

    # A request with no commits at all -> tokens 0 and exact false.
    empty = TrialRecord(
        token_ids={"r2": []}, scheduled_arrival_ms={"r2": 0.0}, commit_ms={"r2": []}
    )
    rows = _rows(empty, {"r2": [1]})
    assert rows[0]["tokens"] == 0 and rows[0]["exact"] is False
    assert rows[0]["first_commit_ms"] is None and rows[0]["ttft_ms"] is None
