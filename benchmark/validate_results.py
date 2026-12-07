"""Strict validator for ``results/practice.json`` (DESIGN F.2 and G).

The validator is deliberately independent of the practice runner: it reads a
JSON document plus, optionally, the tokenized inputs and an independent oracle
file.  ``validate`` returns a list of human-readable error strings; an empty
list means the document satisfies the schema and the exactness, deadline and
guard rules.  ``summarize`` renders the DESIGN G metrics table and an estimate
of the numerical score out of 70, computed only from the numbers in the file.

The CPU smoke file is a real schema document but it is *not* a measured T4 run:
``run_practice.py --smoke-cpu`` runs the tiny model on CPU, where the optimized
engine is slower than the reference by design.  Guard ratios are therefore not
enforced for a document whose ``environment.gpu`` is ``"cpu"``; every other
rule (schema, exactness, deadline) still applies.  ``--require-t4`` turns the
T4 environment check on explicitly.

CLI::

    python benchmark/validate_results.py PATH [--inputs public-inputs.json]
        [--oracle results/oracle_public.json] [--require-t4] [--summary]

Exit status is 0 when the document is valid and 1 with one line per error
otherwise.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark.metrics import (  # noqa: E402
    burst_p95_ttft,
    exact_fraction,
    makespan_ms,
    median,
    pressure_p95_ttft,
    pressure_p95_worst_gap,
)
from benchmark.replay import TrialRecord  # noqa: E402
from two_clocks.constants import (  # noqa: E402
    MAX_OUTPUT,
    REPLAY_DEADLINE_S,
    TARGET_REVISION,
)

WORKLOADS: tuple[str, ...] = ("burst", "pressure")
VARIANTS: tuple[str, ...] = ("baseline", "optimized", "ablation")
TRIALS_PER_VARIANT = 3
DEADLINE_MS = REPLAY_DEADLINE_S * 1000.0
GUARD_FACTOR = 1.25

TOP_LEVEL_KEYS = {"environment", "workloads"}
ENVIRONMENT_KEYS = {"gpu", "torch", "transformers", "target_revision"}
VARIANT_KEYS = {"trials"}
TRIAL_KEYS = {
    "peak_allocated_mib",
    "token_ids",
    "scheduled_arrival_ms",
    "commit_ms",
}
EXPECTED_TORCH_PREFIX = "2.12.0"
EXPECTED_TRANSFORMERS = "5.15.1"


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _is_number(value: Any) -> bool:
    """True for int/float but not bool (a JSON boolean is not a number)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


MAX_TOKEN_ID = 2**31 - 1


def _is_finite_number(value: Any) -> bool:
    """True for a finite int/float (NaN and +/-inf are rejected)."""
    if not _is_number(value):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, ValueError):
        return False


def _is_cpu_smoke(document: dict) -> bool:
    environment = document.get("environment")
    if not isinstance(environment, dict):
        return False
    gpu = environment.get("gpu")
    return isinstance(gpu, str) and gpu.strip().lower() == "cpu"


def build_trial(trial: dict) -> TrialRecord:
    """Turn one JSON trial into the :class:`TrialRecord` the metrics expect."""
    return TrialRecord(
        token_ids={
            str(rid): [int(token) for token in tokens]
            for rid, tokens in trial["token_ids"].items()
        },
        scheduled_arrival_ms={
            str(rid): float(value)
            for rid, value in trial["scheduled_arrival_ms"].items()
        },
        commit_ms={
            str(rid): [float(value) for value in commits]
            for rid, commits in trial["commit_ms"].items()
        },
        peak_allocated_mib=float(trial["peak_allocated_mib"]),
    )


def _workload_requests(inputs: Any, workload: str) -> list[dict]:
    """The request dicts of one workload; never raises on malformed inputs."""
    if not isinstance(inputs, dict):
        return []
    requests = inputs.get(workload)
    if not isinstance(requests, list):
        return []
    return [request for request in requests if isinstance(request, dict)]


def _check_inputs(inputs: Any) -> list[str]:
    """Structural checks for the optional tokenized inputs document.

    Every workload must be a list of request objects with a string
    ``request_id``, an int ``output_tokens``, a numeric ``arrival_ms`` and an
    optional boolean ``steady``.  Returned errors start with ``inputs`` so the
    CLI reports ``error: inputs ...`` instead of crashing.
    """
    if not isinstance(inputs, dict):
        return ["inputs must be a JSON object"]
    errors: list[str] = []
    for workload in WORKLOADS:
        if workload not in inputs:
            continue
        requests = inputs[workload]
        if not isinstance(requests, list):
            errors.append(f"inputs.{workload} must be a list of requests")
            continue
        for index, request in enumerate(requests):
            prefix = f"inputs.{workload}[{index}]"
            if not isinstance(request, dict):
                errors.append(f"{prefix} must be an object")
                continue
            if not isinstance(request.get("request_id"), str):
                errors.append(f"{prefix}.request_id must be a string")
            if type(request.get("output_tokens")) is not int:
                errors.append(f"{prefix}.output_tokens must be an int")
            if not _is_finite_number(request.get("arrival_ms")):
                errors.append(f"{prefix}.arrival_ms must be a finite number")
            if "steady" in request and not isinstance(
                request["steady"], bool
            ):
                errors.append(f"{prefix}.steady must be a boolean")
    return errors


def _budgets(inputs: dict | None, workload: str) -> dict[str, int]:
    budgets: dict[str, int] = {}
    for request in _workload_requests(inputs, workload):
        request_id = request.get("request_id")
        output_tokens = request.get("output_tokens")
        if isinstance(request_id, str) and type(output_tokens) is int:
            budgets[request_id] = output_tokens
    return budgets


def _arrivals(inputs: dict | None, workload: str) -> dict[str, float]:
    arrivals: dict[str, float] = {}
    for request in _workload_requests(inputs, workload):
        request_id = request.get("request_id")
        arrival_ms = request.get("arrival_ms")
        if isinstance(request_id, str) and _is_finite_number(arrival_ms):
            arrivals[request_id] = float(arrival_ms)
    return arrivals


def _steady_ids(inputs: dict | None, workload: str) -> list[str]:
    steady: list[str] = []
    for request in _workload_requests(inputs, workload):
        request_id = request.get("request_id")
        if isinstance(request_id, str) and request.get("steady") is True:
            steady.append(request_id)
    return steady


def _first_mismatch(
    expected: dict[str, Any], got: dict[str, Any]
) -> str | None:
    """Return the first request id whose token list differs, in sorted order."""
    for rid in sorted(expected):
        if rid not in got or list(got[rid]) != list(expected[rid]):
            return rid
    return None


# ---------------------------------------------------------------------------
# Schema validation
# ---------------------------------------------------------------------------


def _check_shape(document: dict, inputs: dict | None) -> list[str]:
    errors: list[str] = []

    if set(document) != TOP_LEVEL_KEYS:
        missing = TOP_LEVEL_KEYS - set(document)
        extra = set(document) - TOP_LEVEL_KEYS
        if missing:
            errors.append(f"missing top-level keys {sorted(missing)}")
        if extra:
            errors.append(f"unexpected top-level keys {sorted(extra)}")

    environment = document.get("environment")
    if not isinstance(environment, dict):
        errors.append("environment must be an object")
    else:
        missing = ENVIRONMENT_KEYS - set(environment)
        extra = set(environment) - ENVIRONMENT_KEYS
        if missing:
            errors.append(f"environment missing keys {sorted(missing)}")
        if extra:
            errors.append(f"unexpected environment keys {sorted(extra)}")
        for key in sorted(ENVIRONMENT_KEYS & set(environment)):
            value = environment[key]
            if not isinstance(value, str) or not value.strip():
                errors.append(f"environment.{key} must be a non-empty string")

    workloads = document.get("workloads")
    if not isinstance(workloads, dict):
        errors.append("workloads must be an object")
        return errors

    missing = set(WORKLOADS) - set(workloads)
    extra = set(workloads) - set(WORKLOADS)
    if missing:
        errors.append(f"missing workload names {sorted(missing)}")
    if extra:
        errors.append(f"unexpected workload names {sorted(extra)}")

    for workload in WORKLOADS:
        if workload not in workloads:
            continue
        variants = workloads[workload]
        if not isinstance(variants, dict):
            errors.append(f"workloads.{workload} must be an object")
            continue

        missing = set(VARIANTS) - set(variants)
        extra = set(variants) - set(VARIANTS)
        if missing:
            errors.append(
                f"workloads.{workload} missing variants {sorted(missing)}"
            )
        if extra:
            errors.append(
                f"workloads.{workload} has unexpected variants {sorted(extra)}"
            )

        canonical_ids: set[str] | None = None
        budgets = _budgets(inputs, workload)
        arrivals = _arrivals(inputs, workload)
        steady = set(_steady_ids(inputs, workload))

        for variant in VARIANTS:
            if variant not in variants:
                continue
            entry = variants[variant]
            if not isinstance(entry, dict) or set(entry) != VARIANT_KEYS:
                errors.append(
                    f"workloads.{workload}.{variant} must contain exactly "
                    f"{sorted(VARIANT_KEYS)}"
                )
                continue
            trials = entry.get("trials")
            if not isinstance(trials, list):
                errors.append(
                    f"workloads.{workload}.{variant}.trials must be a list"
                )
                continue
            if len(trials) != TRIALS_PER_VARIANT:
                errors.append(
                    f"workloads.{workload}.{variant} must have "
                    f"{TRIALS_PER_VARIANT} trials, got {len(trials)}"
                )
                continue

            for index, trial in enumerate(trials):
                prefix = f"{workload}/{variant} trial {index}"
                if not isinstance(trial, dict):
                    errors.append(f"{prefix} must be an object")
                    continue
                if set(trial) != TRIAL_KEYS:
                    errors.append(
                        f"{prefix} keys {sorted(trial)} != {sorted(TRIAL_KEYS)}"
                    )
                    continue

                peak = trial["peak_allocated_mib"]
                if not _is_finite_number(peak) or float(peak) < 0.0:
                    errors.append(
                        f"{prefix} peak_allocated_mib must be a finite "
                        f"non-negative number"
                    )

                token_ids = trial["token_ids"]
                scheduled = trial["scheduled_arrival_ms"]
                commit_ms = trial["commit_ms"]
                if not (
                    isinstance(token_ids, dict)
                    and isinstance(scheduled, dict)
                    and isinstance(commit_ms, dict)
                ):
                    errors.append(f"{prefix} token/time fields must be objects")
                    continue

                if not (set(token_ids) == set(scheduled) == set(commit_ms)):
                    errors.append(f"{prefix} request-id key sets differ")
                ids = set(token_ids)
                if canonical_ids is None:
                    canonical_ids = ids
                elif ids != canonical_ids:
                    errors.append(
                        f"{prefix} request-id key set differs from earlier "
                        f"trials/variants"
                    )
                if budgets and ids != set(budgets):
                    errors.append(
                        f"{prefix} request ids {sorted(ids)} != workload ids "
                        f"{sorted(budgets)}"
                    )

                for rid in sorted(ids):
                    tokens = token_ids.get(rid)
                    commits = commit_ms.get(rid)
                    arrival = scheduled.get(rid)
                    if not isinstance(tokens, list):
                        errors.append(f"{prefix} {rid} token_ids must be a list")
                        continue
                    if not 1 <= len(tokens) <= MAX_OUTPUT:
                        errors.append(
                            f"{prefix} {rid} has {len(tokens)} tokens, "
                            f"expected 1..{MAX_OUTPUT}"
                        )
                    if any(type(token) is not int for token in tokens):
                        errors.append(
                            f"{prefix} {rid} tokens must be plain ints "
                            f"(no bool, float, string or nested list)"
                        )
                    elif any(
                        not 0 <= token <= MAX_TOKEN_ID for token in tokens
                    ):
                        errors.append(
                            f"{prefix} {rid} token ids must be in "
                            f"0..{MAX_TOKEN_ID}"
                        )
                    if budgets and rid in budgets and len(tokens) != budgets[rid]:
                        errors.append(
                            f"{prefix} {rid} has {len(tokens)} tokens, "
                            f"budget is {budgets[rid]}"
                        )

                    if not _is_number(arrival):
                        errors.append(
                            f"{prefix} {rid} scheduled_arrival_ms must be a number"
                        )
                    elif not _is_finite_number(arrival):
                        errors.append(
                            f"{prefix} {rid} scheduled_arrival_ms must be finite"
                        )
                    else:
                        arrival_value = float(arrival)
                        if arrival_value < 0.0:
                            errors.append(
                                f"{prefix} {rid} scheduled_arrival_ms is negative"
                            )
                        # Pressure delayed requests are released at
                        # trigger + offset, so only burst arrivals and the
                        # steady streams are directly comparable to the
                        # fixture offsets.
                        if rid in arrivals and (
                            workload == "burst" or rid in steady
                        ):
                            if abs(arrival_value - arrivals[rid]) > 1e-6:
                                errors.append(
                                    f"{prefix} {rid} scheduled_arrival_ms "
                                    f"{arrival_value} != input {arrivals[rid]}"
                                )

                    if not isinstance(commits, list):
                        errors.append(f"{prefix} {rid} commit_ms must be a list")
                        continue
                    if len(commits) != len(tokens):
                        errors.append(
                            f"{prefix} {rid} commit_ms length {len(commits)} != "
                            f"token count {len(tokens)}"
                        )
                    if any(not _is_number(value) for value in commits):
                        errors.append(
                            f"{prefix} {rid} commit_ms values must be numbers"
                        )
                        continue
                    try:
                        numeric = [float(value) for value in commits]
                    except (OverflowError, ValueError):
                        errors.append(
                            f"{prefix} {rid} commit_ms values must be finite"
                        )
                        continue
                    if any(not math.isfinite(value) for value in numeric):
                        errors.append(
                            f"{prefix} {rid} commit_ms values must be finite"
                        )
                        continue
                    if any(
                        later < earlier
                        for earlier, later in zip(numeric, numeric[1:])
                    ):
                        errors.append(
                            f"{prefix} {rid} commit_ms is not non-decreasing"
                        )
                    if numeric and _is_finite_number(arrival):
                        if numeric[0] + 1e-9 < float(arrival):
                            errors.append(
                                f"{prefix} {rid} first commit precedes "
                                f"scheduled arrival"
                            )
                    if any(value > DEADLINE_MS + 1e-9 for value in numeric):
                        errors.append(
                            f"{prefix} {rid} commit_ms exceeds the "
                            f"{DEADLINE_MS:.0f} ms replay deadline"
                        )

    return errors


# ---------------------------------------------------------------------------
# Exactness, deadline and guard checks
# ---------------------------------------------------------------------------


def _check_t4_environment(environment: dict) -> list[str]:
    errors: list[str] = []
    gpu = environment.get("gpu", "")
    if "T4" not in str(gpu):
        errors.append(
            f"environment.gpu must contain 'T4' with --require-t4, got {gpu!r}"
        )
    torch_version = str(environment.get("torch", ""))
    if not torch_version.startswith(EXPECTED_TORCH_PREFIX):
        errors.append(
            f"environment.torch must start with {EXPECTED_TORCH_PREFIX!r}, "
            f"got {torch_version!r}"
        )
    transformers_version = str(environment.get("transformers", ""))
    if transformers_version != EXPECTED_TRANSFORMERS:
        errors.append(
            f"environment.transformers must be {EXPECTED_TRANSFORMERS!r}, "
            f"got {transformers_version!r}"
        )
    revision = str(environment.get("target_revision", ""))
    if revision != TARGET_REVISION:
        errors.append(
            f"environment.target_revision must be {TARGET_REVISION!r}, "
            f"got {revision!r}"
        )
    return errors


def _check_deadline(document: dict) -> list[str]:
    errors: list[str] = []
    for workload in WORKLOADS:
        variants = document["workloads"][workload]
        for variant in VARIANTS:
            for index, trial in enumerate(variants[variant]["trials"]):
                record = build_trial(trial)
                value = makespan_ms(record)
                if value > DEADLINE_MS + 1e-9:
                    errors.append(
                        f"{workload}/{variant} trial {index} makespan "
                        f"{value:.1f} ms exceeds the {DEADLINE_MS:.0f} ms deadline"
                    )
    return errors


def _check_exactness(document: dict) -> list[str]:
    errors: list[str] = []
    for workload in WORKLOADS:
        variants = document["workloads"][workload]
        baseline = variants["baseline"]["trials"]
        for variant in ("optimized", "ablation"):
            trials = variants[variant]["trials"]
            for index in range(TRIALS_PER_VARIANT):
                mismatch = _first_mismatch(
                    baseline[index]["token_ids"], trials[index]["token_ids"]
                )
                if mismatch is not None:
                    errors.append(
                        f"{workload}/{variant} trial {index} request "
                        f"{mismatch!r} differs from baseline"
                    )
                    break
    return errors


def _check_oracle(document: dict, oracle: dict) -> list[str]:
    errors: list[str] = []
    for workload in WORKLOADS:
        reference = oracle.get(workload)
        if not isinstance(reference, dict):
            errors.append(f"oracle missing workload {workload!r}")
            continue
        reference_ids = set(reference)
        variants = document["workloads"][workload]
        for variant in VARIANTS:
            trials = variants[variant]["trials"]
            for index in range(TRIALS_PER_VARIANT):
                token_ids = trials[index]["token_ids"]
                trial_ids = set(token_ids)
                missing = sorted(trial_ids - reference_ids)
                unknown = sorted(reference_ids - trial_ids)
                if missing or unknown:
                    if missing:
                        errors.append(
                            f"{workload}/{variant} trial {index} "
                            f"oracle missing request ids {missing}"
                        )
                    if unknown:
                        errors.append(
                            f"{workload}/{variant} trial {index} "
                            f"oracle has unknown request ids {unknown}"
                        )
                    break
                mismatch = _first_mismatch(reference, token_ids)
                if mismatch is not None:
                    errors.append(
                        f"{workload}/{variant} trial {index} request "
                        f"{mismatch!r} differs from oracle"
                    )
                    break
    return errors


def _check_guards(document: dict) -> list[str]:
    if _is_cpu_smoke(document):
        # The CPU smoke is a schema exercise, not a T4 latency measurement.
        return []
    errors: list[str] = []
    for workload in WORKLOADS:
        metrics = workload_metrics(document, workload)
        baseline = metrics["variants"]["baseline"]
        optimized = metrics["variants"]["optimized"]
        if optimized["makespan"] > GUARD_FACTOR * baseline["makespan"] + 1e-9:
            errors.append(
                f"{workload}/optimized median makespan {optimized['makespan']:.1f} ms "
                f"exceeds {GUARD_FACTOR:g}x baseline {baseline['makespan']:.1f} ms"
            )
        if workload == "pressure" and optimized["ttft"] > (
            GUARD_FACTOR * baseline["ttft"] + 1e-9
        ):
            errors.append(
                f"pressure/optimized median p95 TTFT {optimized['ttft']:.1f} ms "
                f"exceeds {GUARD_FACTOR:g}x baseline {baseline['ttft']:.1f} ms"
            )
    return errors


def validate(
    doc: dict,
    inputs: dict | None = None,
    *,
    require_t4: bool = False,
    oracle: dict | None = None,
) -> list[str]:
    """Return a list of human-readable errors; empty means valid."""
    if not isinstance(doc, dict):
        return ["document must be a JSON object"]

    input_errors = [] if inputs is None else _check_inputs(inputs)
    # A malformed inputs file must not mask document errors: keep checking the
    # document's shape, just without the unusable input cross-references.
    errors = _check_shape(doc, None if input_errors else inputs)
    if input_errors or errors:
        return input_errors + errors

    environment = doc["environment"]
    if require_t4:
        errors.extend(_check_t4_environment(environment))
    if oracle is not None:
        if not isinstance(oracle, dict):
            errors.append("oracle must be a JSON object")
        else:
            errors.extend(_check_oracle(doc, oracle))
    errors.extend(_check_deadline(doc))
    errors.extend(_check_exactness(doc))
    errors.extend(_check_guards(doc))
    return errors


# ---------------------------------------------------------------------------
# Metrics and summary
# ---------------------------------------------------------------------------


def _records(variants: dict, variant: str) -> list[TrialRecord]:
    return [build_trial(trial) for trial in variants[variant]["trials"]]


def workload_metrics(
    document: dict, workload: str, inputs: dict | None = None
) -> dict[str, Any]:
    """Medians of the three trials per variant plus guard status."""
    variants = document["workloads"][workload]
    records = {variant: _records(variants, variant) for variant in VARIANTS}
    reference = [trial.token_ids for trial in records["baseline"]]
    steady = _steady_ids(inputs, workload)

    result: dict[str, Any] = {"steady_ids": steady, "variants": {}}
    for variant in VARIANTS:
        trials = records[variant]
        fractions = [
            exact_fraction(trial, reference[index])
            for index, trial in enumerate(trials)
        ]
        entry = {
            "exact": median(fractions),
            "exact_min": min(fractions),
            "makespan": median([makespan_ms(trial) for trial in trials]),
            "peak": median([trial.peak_allocated_mib for trial in trials]),
            "ttft": None,
            "gap": None,
        }
        if workload == "burst":
            entry["ttft"] = median(
                [burst_p95_ttft(trial) for trial in trials]
            )
        else:
            entry["ttft"] = median(
                [pressure_p95_ttft(trial) for trial in trials]
            )
            if steady:
                entry["gap"] = median(
                    [
                        pressure_p95_worst_gap(trial, steady)
                        for trial in trials
                    ]
                )
        result["variants"][variant] = entry

    baseline = result["variants"]["baseline"]
    for variant in ("optimized", "ablation"):
        entry = result["variants"][variant]
        guard = entry["makespan"] <= GUARD_FACTOR * baseline["makespan"] + 1e-9
        if workload == "pressure" and entry["ttft"] is not None:
            guard = guard and entry["ttft"] <= (
                GUARD_FACTOR * baseline["ttft"] + 1e-9
            )
        entry["guard"] = guard
    result["variants"]["baseline"]["guard"] = None
    return result


def ratio(baseline: Any, value: Any) -> float | None:
    if baseline is None or value is None:
        return None
    return float(baseline) / max(0.001, float(value))


def estimate_score(
    document: dict, inputs: dict | None = None
) -> dict[str, float]:
    """Numerical subtotal out of 70 from the file's own numbers.

    Exact output is 30 points times the mean of the two workloads' lowest
    optimized exact fraction across the three runs (the evaluation averages
    trace fractions equally).  Each latency family contributes
    ``20 * min(1, B / (2 * max(0.001, T)))`` where ``B`` and ``T`` are the
    baseline and optimized median primary metrics.
    """
    metrics = {
        workload: workload_metrics(document, workload, inputs)
        for workload in WORKLOADS
    }
    cpu = _is_cpu_smoke(document)

    exact = (
        metrics["burst"]["variants"]["optimized"]["exact_min"]
        + metrics["pressure"]["variants"]["optimized"]["exact_min"]
    ) / 2.0
    exact_points = 30.0 * exact

    burst = metrics["burst"]["variants"]
    burst_points = 0.0
    if burst["optimized"]["exact_min"] == 1.0 and (
        cpu or burst["optimized"]["guard"]
    ):
        factor = ratio(burst["baseline"]["ttft"], burst["optimized"]["ttft"])
        if factor is not None:
            burst_points = 20.0 * min(1.0, factor / 2.0)

    pressure = metrics["pressure"]["variants"]
    pressure_points = 0.0
    if (
        pressure["optimized"]["exact_min"] == 1.0
        and (cpu or pressure["optimized"]["guard"])
        and pressure["optimized"]["gap"] is not None
    ):
        factor = ratio(
            pressure["baseline"]["gap"], pressure["optimized"]["gap"]
        )
        if factor is not None:
            pressure_points = 20.0 * min(1.0, factor / 2.0)

    return {
        "exact_fraction": exact,
        "exact_points": exact_points,
        "burst_points": burst_points,
        "pressure_points": pressure_points,
        "total": exact_points + burst_points + pressure_points,
    }


def _fmt(value: float | None, digits: int = 1) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def summarize(doc: dict, inputs: dict | None = None) -> str:
    """Render the DESIGN G metrics table and the score estimate."""
    if not isinstance(doc, dict):
        return "invalid document: not a JSON object"
    cpu = _is_cpu_smoke(doc)

    header = (
        "| Workload | Variant | Exact fraction | Makespan (ms) | "
        "Burst p95 TTFT (ms) | Pressure p95 TTFT (ms) | "
        "Pressure p95 worst gap (ms) | Peak MiB | Ratio vs baseline | Guards |"
    )
    separator = "| " + " | ".join(["---"] * 10) + " |"
    lines = [header, separator]

    for workload in WORKLOADS:
        metrics = workload_metrics(doc, workload, inputs)
        baseline = metrics["variants"]["baseline"]
        for variant in VARIANTS:
            entry = metrics["variants"][variant]
            if workload == "burst":
                burst_ttft = _fmt(entry["ttft"])
                pressure_ttft = "n/a"
                pressure_gap = "n/a"
                factor = ratio(baseline["ttft"], entry["ttft"])
            else:
                burst_ttft = "n/a"
                pressure_ttft = _fmt(entry["ttft"])
                pressure_gap = _fmt(entry["gap"])
                factor = ratio(baseline["gap"], entry["gap"])
            if variant == "baseline":
                guards = "n/a"
            elif cpu:
                guards = "n/a (CPU smoke)"
            else:
                guards = "PASS" if entry["guard"] else "FAIL"
            lines.append(
                "| {wl} | {variant} | {exact:.3f} | {makespan} | {burst} | "
                "{pttft} | {pgap} | {peak} | {ratio} | {guards} |".format(
                    wl=workload,
                    variant=variant,
                    exact=entry["exact"],
                    makespan=_fmt(entry["makespan"]),
                    burst=burst_ttft,
                    pttft=pressure_ttft,
                    pgap=pressure_gap,
                    peak=_fmt(entry["peak"]),
                    ratio=(
                        "n/a" if factor is None else f"{factor:.2f}x"
                    ),
                    guards=guards,
                )
            )

    score = estimate_score(doc, inputs)
    lines.append("")
    if cpu:
        lines.append("Score: not scored (CPU smoke).")
    else:
        lines.append(
            "Estimated numerical score from the public traces: "
            f"**{score['total']:.2f}/70** "
            f"(exact {score['exact_points']:.2f}/30, "
            f"burst {score['burst_points']:.2f}/20, "
            f"pressure {score['pressure_points']:.2f}/20)."
        )
        if inputs is None:
            lines.append(
                "_Pass `--inputs public-inputs.json` to compute the "
                "steady-stream Pressure gap and its points._"
            )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="results/practice.json to check")
    parser.add_argument(
        "--inputs",
        default=None,
        help="tokenized public inputs; defaults to public-inputs.json when present",
    )
    parser.add_argument("--oracle", default=None, help="oracle token file")
    parser.add_argument(
        "--require-t4", action="store_true", help="require the pinned T4 environment"
    )
    parser.add_argument(
        "--summary", action="store_true", help="print the DESIGN G metrics table"
    )
    args = parser.parse_args(argv)

    try:
        document = _load_json(args.path)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"error: cannot read {args.path}: {exc}", file=sys.stderr)
        return 1

    inputs = None
    if args.inputs:
        try:
            inputs = _load_json(Path(args.inputs))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"error: cannot read {args.inputs}: {exc}", file=sys.stderr)
            return 1
    else:
        default_inputs = ROOT / "public-inputs.json"
        if default_inputs.is_file():
            try:
                inputs = _load_json(default_inputs)
            except (OSError, json.JSONDecodeError) as exc:
                print(
                    f"error: cannot read {default_inputs}: {exc}",
                    file=sys.stderr,
                )
                return 1

    oracle = None
    if args.oracle:
        try:
            oracle = _load_json(Path(args.oracle))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"error: cannot read {args.oracle}: {exc}", file=sys.stderr)
            return 1

    errors = validate(
        document, inputs, require_t4=args.require_t4, oracle=oracle
    )
    if errors:
        for error in errors:
            print(f"error: {error}", file=sys.stderr)
        return 1

    if args.summary:
        print(summarize(document, inputs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
