"""``results/practice.json`` schema contract (DESIGN section G).

Runs ``benchmark/run_practice.py --smoke-cpu`` once per session and checks the
document against DESIGN G, then proves a small in-module validator rejects each
documented mutation.  Milestone 4 replaces ``validate_practice`` with
``benchmark/validate_results.py``.
"""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from benchmark.synthetic import make_public_shaped

ROOT = Path(__file__).resolve().parents[1]

# ``benchmark.load_target.load_tiny`` builds the smoke model with vocab 128 and
# ``run_practice --smoke-cpu`` feeds it ``make_public_shaped(vocab_size)``.
SMOKE_VOCAB = 128

TOP_LEVEL_KEYS = {"environment", "workloads"}
ENVIRONMENT_KEYS = {"gpu", "torch", "transformers", "target_revision"}
WORKLOADS = ("burst", "pressure")
VARIANTS = ("baseline", "optimized", "ablation")
TRIAL_KEYS = {
    "peak_allocated_mib",
    "token_ids",
    "scheduled_arrival_ms",
    "commit_ms",
}
TRIALS_PER_VARIANT = 3


def validate_practice(
    document: dict, inputs: dict[str, list[dict]]
) -> list[str]:
    """Return human-readable schema errors; an empty list means valid."""
    errors: list[str] = []
    if not isinstance(document, dict):
        return ["document must be a JSON object"]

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
        missing_env = ENVIRONMENT_KEYS - set(environment)
        extra_env = set(environment) - ENVIRONMENT_KEYS
        if missing_env:
            errors.append(f"environment missing keys {sorted(missing_env)}")
        if extra_env:
            errors.append(f"unexpected environment keys {sorted(extra_env)}")
        for key in ENVIRONMENT_KEYS & set(environment):
            if not isinstance(environment[key], str):
                errors.append(f"environment.{key} must be a string")

    workloads = document.get("workloads")
    if not isinstance(workloads, dict):
        errors.append("workloads must be an object")
        return errors

    missing_workloads = set(WORKLOADS) - set(workloads)
    extra_workloads = set(workloads) - set(WORKLOADS)
    if missing_workloads:
        errors.append(f"missing workload names {sorted(missing_workloads)}")
    if extra_workloads:
        errors.append(f"unexpected workload names {sorted(extra_workloads)}")

    for workload in WORKLOADS:
        if workload not in workloads:
            continue
        budgets = {
            str(request["request_id"]): int(request["output_tokens"])
            for request in inputs[workload]
        }
        expected_ids = set(budgets)
        variants = workloads[workload]
        if not isinstance(variants, dict):
            errors.append(f"workloads.{workload} must be an object")
            continue

        for variant in VARIANTS:
            if variant not in variants:
                errors.append(f"workloads.{workload} missing variant {variant!r}")
                continue
            entry = variants[variant]
            if not isinstance(entry, dict) or "trials" not in entry:
                errors.append(
                    f"workloads.{workload}.{variant} must hold a 'trials' list"
                )
                continue
            trials = entry["trials"]
            if not isinstance(trials, list):
                errors.append(f"workloads.{workload}.{variant}.trials must be a list")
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
                if not isinstance(peak, float):
                    errors.append(f"{prefix} peak_allocated_mib must be a float")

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

                if not (
                    set(token_ids) == set(scheduled) == set(commit_ms)
                ):
                    errors.append(f"{prefix} request-id key sets differ")
                if set(token_ids) != expected_ids:
                    errors.append(
                        f"{prefix} request ids {sorted(token_ids)} != "
                        f"workload ids {sorted(expected_ids)}"
                    )

                for request_id in sorted(set(token_ids) & expected_ids):
                    tokens = token_ids[request_id]
                    commits = commit_ms[request_id]
                    arrival = scheduled[request_id]
                    if not isinstance(tokens, list):
                        errors.append(f"{prefix} {request_id} token_ids must be a list")
                        continue
                    if len(tokens) != budgets[request_id]:
                        errors.append(
                            f"{prefix} {request_id} has {len(tokens)} tokens, "
                            f"budget is {budgets[request_id]}"
                        )
                    if not all(type(token) is int for token in tokens):
                        errors.append(f"{prefix} {request_id} tokens must be ints")
                    if not isinstance(commits, list):
                        errors.append(f"{prefix} {request_id} commit_ms must be a list")
                    else:
                        if len(commits) != len(tokens):
                            errors.append(
                                f"{prefix} {request_id} commit_ms length "
                                f"{len(commits)} != token count {len(tokens)}"
                            )
                        if not all(isinstance(value, float) for value in commits):
                            errors.append(
                                f"{prefix} {request_id} commit_ms values must be floats"
                            )
                        elif any(
                            later < earlier
                            for earlier, later in zip(commits, commits[1:])
                        ):
                            errors.append(
                                f"{prefix} {request_id} commit_ms is not non-decreasing"
                            )
                    if not isinstance(arrival, float):
                        errors.append(
                            f"{prefix} {request_id} scheduled_arrival_ms must be a float"
                        )


    return errors


@pytest.fixture(scope="session")
def workload_inputs() -> dict[str, list[dict]]:
    return make_public_shaped(SMOKE_VOCAB)


@pytest.fixture(scope="session")
def smoke_document(tmp_path_factory) -> dict:
    output = tmp_path_factory.mktemp("practice") / "practice.json"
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
    assert output.is_file(), "smoke run did not write the output document"
    return json.loads(output.read_text(encoding="utf-8"))


def test_document_matches_design_g(smoke_document, workload_inputs) -> None:
    document = smoke_document
    assert set(document) == TOP_LEVEL_KEYS

    environment = document["environment"]
    assert set(environment) == ENVIRONMENT_KEYS
    assert all(isinstance(value, str) and value for value in environment.values())

    assert set(document["workloads"]) == set(WORKLOADS)
    for workload in WORKLOADS:
        budgets = {
            str(request["request_id"]): int(request["output_tokens"])
            for request in workload_inputs[workload]
        }
        assert set(document["workloads"][workload]) == set(VARIANTS)

        for variant in VARIANTS:
            trials = document["workloads"][workload][variant]["trials"]
            assert len(trials) == TRIALS_PER_VARIANT
            for trial in trials:
                assert set(trial) == TRIAL_KEYS
                assert isinstance(trial["peak_allocated_mib"], float)

                token_ids = trial["token_ids"]
                scheduled = trial["scheduled_arrival_ms"]
                commit_ms = trial["commit_ms"]
                assert set(token_ids) == set(scheduled) == set(commit_ms)
                assert set(token_ids) == set(budgets)

                for request_id, budget in budgets.items():
                    tokens = token_ids[request_id]
                    commits = commit_ms[request_id]
                    assert len(tokens) == budget
                    assert len(commits) == budget
                    assert all(type(token) is int for token in tokens)
                    assert all(isinstance(value, float) for value in commits)
                    assert commits == sorted(commits)
                    assert isinstance(scheduled[request_id], float)


def test_validator_accepts_the_smoke_document(smoke_document, workload_inputs) -> None:
    assert validate_practice(smoke_document, workload_inputs) == []


def _mutate(document: dict, mutation: str) -> dict:
    mutated = copy.deepcopy(document)
    burst_baseline = mutated["workloads"]["burst"]["baseline"]
    trial = burst_baseline["trials"][0]

    if mutation == "missing_environment_key":
        del mutated["environment"]["torch"]
    elif mutation == "extra_top_level_key":
        mutated["notes"] = "unexpected"
    elif mutation == "two_trials":
        burst_baseline["trials"] = burst_baseline["trials"][:2]
    elif mutation == "mismatched_id_sets":
        trial["token_ids"].pop("b0")
    elif mutation == "short_token_list":
        trial["token_ids"]["b0"] = trial["token_ids"]["b0"][:-1]
    elif mutation == "unsorted_commit_ms":
        commits = trial["commit_ms"]["b0"]
        commits[0], commits[1] = commits[1], commits[0]
    elif mutation == "non_float_peak":
        trial["peak_allocated_mib"] = 3712
    elif mutation == "unknown_workload":
        mutated["workloads"]["mystery"] = copy.deepcopy(
            mutated["workloads"]["burst"]
        )
    else:  # pragma: no cover - guards the parametrization
        raise AssertionError(f"unknown mutation {mutation!r}")
    return mutated


@pytest.mark.parametrize(
    ("mutation", "needle"),
    [
        ("missing_environment_key", "environment missing keys"),
        ("extra_top_level_key", "unexpected top-level keys"),
        ("two_trials", "must have 3 trials"),
        ("mismatched_id_sets", "request-id key sets differ"),
        ("short_token_list", "budget is"),
        ("unsorted_commit_ms", "not non-decreasing"),
        ("non_float_peak", "must be a float"),
        ("unknown_workload", "unexpected workload names"),
    ],
)
def test_validator_rejects_document_mutations(
    smoke_document, workload_inputs, mutation: str, needle: str
) -> None:
    errors = validate_practice(_mutate(smoke_document, mutation), workload_inputs)
    assert errors, f"validator accepted the {mutation!r} mutation"
    assert any(needle in error for error in errors), errors
