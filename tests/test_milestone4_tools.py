"""Milestone 4 tool tests: validator, live check and the Colab runner.

The smoke fixtures run each tool once per module to keep the suite fast.  Every
test here is CPU-only and independent of CUDA; the runner test exercises
``--dry-run`` and ``build_steps`` only, never a real pipeline step.
"""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from benchmark.live_check import _select_requests
from benchmark.run_colab_all import (
    Step,
    _print_summary,
    build_steps,
    run_steps,
)
from benchmark.synthetic import make_public_shaped
from benchmark.validate_results import summarize, validate

ROOT = Path(__file__).resolve().parents[1]
SMOKE_VOCAB = 128
PINNED_TORCH = "2.12.0+cu126"
PINNED_TRANSFORMERS = "5.15.1"

COLAB_STEPS = [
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


def _run(argv: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, *argv],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


# ---------------------------------------------------------------------------
# Shared smoke fixtures (module scoped: each tool runs once)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def inputs() -> dict[str, list[dict]]:
    return make_public_shaped(SMOKE_VOCAB)


@pytest.fixture(scope="module")
def smoke_path(tmp_path_factory) -> Path:
    output = tmp_path_factory.mktemp("m4") / "practice.json"
    completed = _run(
        [
            "benchmark/run_practice.py",
            "--smoke-cpu",
            "--out",
            str(output),
        ]
    )
    assert completed.returncode == 0, (
        "smoke run failed with exit code "
        f"{completed.returncode}\nstdout:\n{completed.stdout}\n"
        f"stderr:\n{completed.stderr}"
    )
    return output


@pytest.fixture(scope="module")
def smoke_document(smoke_path: Path) -> dict:
    return json.loads(smoke_path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def live_run(tmp_path_factory) -> tuple[str, dict]:
    """One ``live_check --smoke-cpu --out`` run: its stdout and JSON."""
    output = tmp_path_factory.mktemp("m4-live") / "mini_trace.json"
    completed = _run(
        [
            "benchmark/live_check.py",
            "--smoke-cpu",
            "--out",
            str(output),
        ]
    )
    assert completed.returncode == 0, (
        "live_check --smoke-cpu failed with exit code "
        f"{completed.returncode}\nstdout:\n{completed.stdout}\n"
        f"stderr:\n{completed.stderr}"
    )
    return completed.stdout, json.loads(output.read_text(encoding="utf-8"))


SMALL_CONFIG = {
    "burst": {"request_ids": ["b0"]},
    "pressure": {"request_ids": ["s0", "p0"]},
}


@pytest.fixture(scope="module")
def small_live_run(tmp_path_factory) -> tuple[str, dict]:
    """A custom ``--config`` that selects a smaller burst/pressure subset."""
    directory = tmp_path_factory.mktemp("m4-small")
    config = directory / "small_trace.json"
    config.write_text(json.dumps(SMALL_CONFIG), encoding="utf-8")
    output = directory / "small_trace_out.json"
    completed = _run(
        [
            "benchmark/live_check.py",
            "--smoke-cpu",
            "--config",
            str(config),
            "--out",
            str(output),
        ]
    )
    assert completed.returncode == 0, (
        "live_check with a custom config failed with exit code "
        f"{completed.returncode}\nstdout:\n{completed.stdout}\n"
        f"stderr:\n{completed.stderr}"
    )
    return completed.stdout, json.loads(output.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Mutations and derived documents
# ---------------------------------------------------------------------------


def _write_json(path: Path, document: object) -> Path:
    path.write_text(json.dumps(document, indent=2), encoding="utf-8")
    return path


def _t4_document(document: dict) -> dict:
    """A T4-labelled copy whose optimized timings clear the 1.25x guards.

    The CPU smoke runs the optimized engine slower than the reference on
    purpose.  Scaling each optimized commit offset from its scheduled arrival
    keeps arrival ordering, exactness and the deadline while making the
    latency guards pass, so the environment check is what the test observes.
    """
    t4 = copy.deepcopy(document)
    t4["environment"].update(
        gpu="Tesla T4",
        torch=PINNED_TORCH,
        transformers=PINNED_TRANSFORMERS,
    )
    for workload in ("burst", "pressure"):
        for trial in t4["workloads"][workload]["optimized"]["trials"]:
            for rid, commits in trial["commit_ms"].items():
                arrival = trial["scheduled_arrival_ms"][rid]
                trial["commit_ms"][rid] = [
                    arrival + 0.1 * (value - arrival) for value in commits
                ]
    return t4


def _oracle(document: dict) -> dict[str, dict[str, list[int]]]:
    """The independent oracle: the baseline's first trial token lists."""
    return {
        workload: copy.deepcopy(
            document["workloads"][workload]["baseline"]["trials"][0]["token_ids"]
        )
        for workload in ("burst", "pressure")
    }


def _mutate(document: dict, mutation: str) -> dict:
    mutated = copy.deepcopy(document)
    burst = mutated["workloads"]["burst"]
    baseline = burst["baseline"]["trials"][0]
    optimized = burst["optimized"]["trials"]

    if mutation == "missing_environment_key":
        del mutated["environment"]["torch"]
    elif mutation == "two_trials":
        burst["baseline"]["trials"] = burst["baseline"]["trials"][:2]
    elif mutation == "token_length":
        baseline["token_ids"]["b0"] = baseline["token_ids"]["b0"][:-1]
    elif mutation == "non_monotonic_commit":
        commits = baseline["commit_ms"]["b0"]
        commits[0], commits[1] = commits[1], commits[0]
    elif mutation == "optimized_differs":
        optimized[0]["token_ids"]["b0"][0] = (
            optimized[0]["token_ids"]["b0"][0] + 1
        ) % SMOKE_VOCAB
    elif mutation == "guard_failure":
        mutated["environment"]["gpu"] = "Tesla T4"
        for trial in optimized:
            for rid, commits in trial["commit_ms"].items():
                trial["commit_ms"][rid] = [value + 5000.0 for value in commits]
    elif mutation == "commit_over_90s":
        baseline["commit_ms"]["b0"][-1] = 90001.0
    elif mutation == "non_finite_peak":
        baseline["peak_allocated_mib"] = float("nan")
    elif mutation == "non_finite_scheduled":
        baseline["scheduled_arrival_ms"]["b0"] = float("inf")
    elif mutation == "non_finite_commit":
        baseline["commit_ms"]["b0"][0] = float("nan")
    elif mutation == "token_out_of_range":
        baseline["token_ids"]["b0"][0] = 2**31
    else:  # pragma: no cover - guards the parametrization
        raise AssertionError(f"unknown mutation {mutation!r}")
    return mutated


# ---------------------------------------------------------------------------
# validate_results.py: CLI
# ---------------------------------------------------------------------------


def test_validator_cli_accepts_the_smoke_document(smoke_path: Path) -> None:
    completed = _run(["benchmark/validate_results.py", str(smoke_path)])
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout == ""


def test_validator_cli_summary_prints_design_g_table(smoke_path: Path) -> None:
    completed = _run(
        ["benchmark/validate_results.py", str(smoke_path), "--summary"]
    )
    assert completed.returncode == 0, completed.stderr
    lines = completed.stdout.splitlines()
    assert (
        "| Workload | Variant | Exact fraction | Makespan (ms) | "
        "Burst p95 TTFT (ms) | Pressure p95 TTFT (ms) | "
        "Pressure p95 worst gap (ms) | Peak MiB | Ratio vs baseline | "
        "Guards |"
    ) in lines
    rows = [line for line in lines if line.startswith("| burst |")]
    rows += [line for line in lines if line.startswith("| pressure |")]
    assert len(rows) == 6, completed.stdout
    for workload in ("burst", "pressure"):
        for variant in ("baseline", "optimized", "ablation"):
            assert any(
                line.startswith(f"| {workload} | {variant} |")
                for line in rows
            ), completed.stdout
    assert "Score: not scored (CPU smoke)." in completed.stdout


def test_validator_cli_reports_malformed_json(tmp_path: Path) -> None:
    broken = tmp_path / "broken.json"
    broken.write_text('{"environment": ', encoding="utf-8")
    completed = _run(["benchmark/validate_results.py", str(broken)])
    assert completed.returncode == 1
    assert "error: cannot read" in completed.stderr
    assert str(broken) in completed.stderr


def test_validator_cli_reports_missing_file(tmp_path: Path) -> None:
    missing = tmp_path / "does-not-exist.json"
    completed = _run(["benchmark/validate_results.py", str(missing)])
    assert completed.returncode == 1
    assert "error: cannot read" in completed.stderr
    assert str(missing) in completed.stderr


def test_validator_cli_require_t4_rejects_cpu_and_accepts_t4(
    smoke_document: dict, smoke_path: Path, tmp_path: Path
) -> None:
    rejected = _run(
        ["benchmark/validate_results.py", str(smoke_path), "--require-t4"]
    )
    assert rejected.returncode == 1
    assert "environment.gpu must contain 'T4'" in rejected.stderr

    t4_path = _write_json(
        tmp_path / "practice_t4.json", _t4_document(smoke_document)
    )
    accepted = _run(
        ["benchmark/validate_results.py", str(t4_path), "--require-t4"]
    )
    assert accepted.returncode == 0, accepted.stderr


def test_validator_cli_oracle_catches_token_mismatch(
    smoke_document: dict, smoke_path: Path, tmp_path: Path
) -> None:
    oracle_path = _write_json(tmp_path / "oracle.json", _oracle(smoke_document))
    clean = _run(
        [
            "benchmark/validate_results.py",
            str(smoke_path),
            "--oracle",
            str(oracle_path),
        ]
    )
    assert clean.returncode == 0, clean.stderr

    # Change every variant and trial the same way: baseline parity holds, so
    # only the independent oracle can catch this.
    corrupted = copy.deepcopy(smoke_document)
    burst = corrupted["workloads"]["burst"]
    for variant in ("baseline", "optimized", "ablation"):
        for trial in burst[variant]["trials"]:
            first = trial["token_ids"]["b0"][0]
            trial["token_ids"]["b0"][0] = (first + 1) % SMOKE_VOCAB
    corrupted_path = _write_json(tmp_path / "practice_corrupted.json", corrupted)
    failed = _run(
        [
            "benchmark/validate_results.py",
            str(corrupted_path),
            "--oracle",
            str(oracle_path),
        ]
    )
    assert failed.returncode == 1
    assert "differs from oracle" in failed.stderr
    assert "'b0'" in failed.stderr


def test_validator_oracle_missing_workload_is_rejected(
    smoke_document: dict,
) -> None:
    oracle = _oracle(smoke_document)
    del oracle["burst"]
    errors = validate(smoke_document, oracle=oracle)
    assert "oracle missing workload 'burst'" in errors
    assert not any("differs from oracle" in error for error in errors)


def test_validator_oracle_missing_request_id_is_rejected(
    smoke_document: dict,
) -> None:
    oracle = _oracle(smoke_document)
    removed = sorted(oracle["burst"])[0]
    del oracle["burst"][removed]
    errors = validate(smoke_document, oracle=oracle)
    assert any(
        "oracle missing request ids" in error and removed in error
        for error in errors
    )
    assert not any("differs from oracle" in error for error in errors)


def test_validator_valid_oracle_passes(smoke_document: dict) -> None:
    assert validate(smoke_document, oracle=_oracle(smoke_document)) == []


def test_validator_cli_rejects_optimized_tokens_that_differ_from_baseline(
    smoke_document: dict, tmp_path: Path
) -> None:
    mutated = _mutate(smoke_document, "optimized_differs")
    path = _write_json(tmp_path / "practice_mutated.json", mutated)
    completed = _run(["benchmark/validate_results.py", str(path)])
    assert completed.returncode == 1
    assert "burst/optimized trial 0" in completed.stderr
    assert "differs from baseline" in completed.stderr


# ---------------------------------------------------------------------------
# validate_results.py: API
# ---------------------------------------------------------------------------

BROKEN_DOCUMENTS = [
    pytest.param(None, id="null"),
    pytest.param([], id="list"),
    pytest.param("not-an-object", id="string"),
    pytest.param({}, id="empty-dict"),
    pytest.param({"environment": None}, id="null-environment"),
    pytest.param({"workloads": None}, id="null-workloads"),
    pytest.param(
        {"environment": {}, "workloads": {}}, id="empty-environment-and-workloads"
    ),
    pytest.param({"environment": "x", "workloads": "y"}, id="wrong-types"),
    pytest.param(
        {
            "environment": {
                "gpu": None,
                "torch": 1,
                "transformers": [],
                "target_revision": {},
            },
            "workloads": {},
        },
        id="environment-values-wrong-types",
    ),
    pytest.param(
        {"environment": {}, "workloads": {"burst": [], "pressure": "x"}},
        id="workloads-wrong-types",
    ),
    pytest.param(
        {
            "environment": {},
            "workloads": {
                "burst": {"baseline": None, "optimized": 1, "ablation": []},
                "pressure": {},
            },
        },
        id="variants-wrong-types",
    ),
    pytest.param(
        {
            "environment": {},
            "workloads": {
                "burst": {
                    "baseline": {"trials": [None, 3, "x"]},
                    "optimized": {"trials": []},
                    "ablation": {"trials": "x"},
                },
                "pressure": {},
            },
        },
        id="trials-wrong-types",
    ),
    pytest.param(
        {
            "environment": {},
            "workloads": {
                "burst": {
                    "baseline": {"trials": [{}, {}, {}]},
                    "optimized": {"trials": [{"trials": []}]},
                    "ablation": {"trials": None},
                },
                "pressure": {"baseline": {"trials": 0}},
            },
        },
        id="nested-empty-and-null",
    ),
]


@pytest.mark.parametrize("document", BROKEN_DOCUMENTS)
def test_validate_never_raises_on_structurally_broken_documents(
    document: object,
) -> None:
    errors = validate(document)
    assert isinstance(errors, list)
    assert errors, f"validator accepted broken document {document!r}"
    assert all(isinstance(error, str) and error for error in errors)


BAD_TRIAL_FIELDS = [
    pytest.param(field, value, id=f"{field}-{label}")
    for field in (
        "token_ids",
        "commit_ms",
        "scheduled_arrival_ms",
        "peak_allocated_mib",
    )
    for label, value in (
        ("null", None),
        ("string", "x"),
        ("int", 1),
        ("bool", True),
        ("list", []),
        ("empty-dict", {}),
        ("list-with-null", [None]),
        ("null-request-field", {"b0": None}),
        ("string-request-field", {"b0": "x"}),
        ("null-token", {"b0": [None]}),
        ("bool-token", {"b0": [True]}),
        ("float-token", {"b0": [1.5]}),
    )
    # A finite non-negative number is the only value a peak accepts.
    if not (field == "peak_allocated_mib" and label == "int")
]


@pytest.mark.parametrize(("field", "bad_value"), BAD_TRIAL_FIELDS)
def test_validate_never_raises_on_broken_trial_fields(
    smoke_document: dict, field: str, bad_value: object
) -> None:
    mutated = copy.deepcopy(smoke_document)
    trial = mutated["workloads"]["burst"]["baseline"]["trials"][0]
    trial[field] = copy.deepcopy(bad_value)
    errors = validate(mutated)
    assert isinstance(errors, list)
    assert errors, f"validator accepted {field}={bad_value!r}"


BAD_INPUTS = [
    pytest.param(
        {"burst": [{"request_id": "b0"}], "pressure": []}, id="missing-fields"
    ),
    pytest.param({"burst": "x"}, id="workload-not-a-list"),
    pytest.param({"burst": [None]}, id="request-not-an-object"),
    pytest.param(
        {
            "burst": [
                {"request_id": "b0", "output_tokens": "24", "arrival_ms": 0}
            ],
            "pressure": [],
        },
        id="string-budget",
    ),
    pytest.param(
        {
            "burst": [
                {"request_id": "b0", "output_tokens": True, "arrival_ms": 0}
            ],
            "pressure": [],
        },
        id="bool-budget",
    ),
    pytest.param(
        {
            "burst": [
                {"request_id": "b0", "output_tokens": 24, "arrival_ms": "0"}
            ],
            "pressure": [],
        },
        id="string-arrival",
    ),
    pytest.param(
        {
            "burst": [
                {"request_id": 0, "output_tokens": 24, "arrival_ms": 0}
            ],
            "pressure": [],
        },
        id="int-request-id",
    ),
    pytest.param(
        {
            "burst": [
                {
                    "request_id": "b0",
                    "output_tokens": 24,
                    "arrival_ms": 0,
                    "steady": "yes",
                }
            ],
            "pressure": [],
        },
        id="string-steady",
    ),
    pytest.param([], id="list"),
    pytest.param("x", id="string"),
]


@pytest.mark.parametrize("bad_inputs", BAD_INPUTS)
def test_validate_reports_malformed_inputs_without_raising(
    smoke_document: dict, bad_inputs: object
) -> None:
    errors = validate(smoke_document, copy.deepcopy(bad_inputs))
    assert isinstance(errors, list)
    assert errors, f"validator accepted malformed inputs {bad_inputs!r}"
    assert all(error.startswith("inputs") for error in errors), errors


def test_validator_cli_reports_malformed_inputs(
    smoke_path: Path, tmp_path: Path
) -> None:
    bad = _write_json(
        tmp_path / "bad_inputs.json",
        {"burst": [{"request_id": "b0"}], "pressure": []},
    )
    completed = _run(
        ["benchmark/validate_results.py", str(smoke_path), "--inputs", str(bad)]
    )
    assert completed.returncode == 1
    assert "Traceback" not in completed.stderr, completed.stderr
    assert completed.stdout == ""
    lines = completed.stderr.splitlines()
    assert lines, "no error line was printed"
    assert all(line.startswith("error: inputs") for line in lines), lines


def test_bad_inputs_never_mask_document_errors(
    smoke_document: dict, tmp_path: Path
) -> None:
    mutated = _write_json(
        tmp_path / "practice_mutated.json",
        _mutate(smoke_document, "two_trials"),
    )
    bad = _write_json(
        tmp_path / "bad_inputs.json", {"burst": [None], "pressure": []}
    )
    completed = _run(
        [
            "benchmark/validate_results.py",
            str(mutated),
            "--inputs",
            str(bad),
        ]
    )
    assert completed.returncode == 1
    assert "Traceback" not in completed.stderr, completed.stderr
    assert "error: inputs.burst[0] must be an object" in completed.stderr
    assert "must have 3 trials, got 2" in completed.stderr


def test_summarize_names_both_workloads(
    smoke_document: dict, inputs: dict[str, list[dict]]
) -> None:
    assert validate(smoke_document, inputs) == []
    table = summarize(smoke_document, inputs)
    assert "| Workload | Variant |" in table
    assert "| burst | baseline |" in table
    assert "| burst | optimized |" in table
    assert "| burst | ablation |" in table
    assert "| pressure | baseline |" in table
    assert "| pressure | optimized |" in table
    assert "| pressure | ablation |" in table
    assert "Score: not scored (CPU smoke)." in table


# ---------------------------------------------------------------------------
# live_check.py / mini_trace.py
# ---------------------------------------------------------------------------


def test_live_check_smoke_prints_table_timeline_and_counters(
    live_run: tuple[str, dict],
) -> None:
    stdout, document = live_run
    assert "CPU smoke live check" in stdout
    assert "== burst ==" in stdout
    assert "== pressure ==" in stdout
    header = (
        f"{'request':<10}{'scheduled_ms':>14}{'first_commit':>14}"
        f"{'ttft_ms':>10}{'max_gap_ms':>12}{'tokens':>8}{'exact':>8}"
    )
    assert header in stdout
    for rid in ("b0", "b4", "b8", "b11", "s0", "s1", "s2", "s3", "p0", "p1"):
        assert rid in stdout
    assert "-- burst commit timeline (ms) --" in stdout
    assert "-- pressure commit timeline (ms) --" in stdout
    assert "all requests exact: yes" in stdout
    assert "wall:" in stdout

    from benchmark.live_check import COUNTER_KEYS

    counters = {part["name"]: part["counters"] for part in document["parts"]}
    for name in ("burst", "pressure"):
        assert counters[name], f"{name} telemetry snapshot was empty"
        for key in COUNTER_KEYS:
            assert f"{key}: " in stdout, f"{name} did not print {key}"
            assert key in counters[name], f"{name} snapshot lacks {key}"
        assert counters[name]["steps_total"] > 0
        assert counters[name]["commits_total"] > 0
        assert counters[name]["max_commits_per_request_per_step"] <= 8


def test_live_check_smoke_out_document(live_run: tuple[str, dict]) -> None:
    _, document = live_run
    assert document["exact"] is True
    assert document["variant"] == "optimized"
    assert document["environment"]["gpu"] == "cpu"
    assert [part["name"] for part in document["parts"]] == ["burst", "pressure"]
    for part in document["parts"]:
        assert part["requests"], f"{part['name']} has no rows"
        for row in part["requests"]:
            assert isinstance(row["request_id"], str)
            assert row["tokens"] >= 1
            assert row["exact"] is True
            assert row["ttft_ms"] is not None and row["ttft_ms"] >= 0.0
            assert row["max_gap_ms"] >= 0.0
        assert isinstance(part["wall_ms"], float)
    burst_ids = {row["request_id"] for row in document["parts"][0]["requests"]}
    pressure_ids = {row["request_id"] for row in document["parts"][1]["requests"]}
    assert burst_ids == {"b0", "b4", "b8", "b11"}
    assert pressure_ids == {"s0", "s1", "s2", "s3", "p0", "p1"}


def test_live_check_custom_config_selects_a_smaller_subset(
    small_live_run: tuple[str, dict],
) -> None:
    stdout, document = small_live_run
    rows = [
        row["request_id"]
        for part in document["parts"]
        for row in part["requests"]
    ]
    assert rows == ["b0", "s0", "p0"]
    assert document["exact"] is True
    for rid in rows:
        assert rid in stdout
    assert "b4" not in stdout
    assert "s1" not in stdout


def test_select_requests_honours_an_explicit_empty_list(
    inputs: dict[str, list[dict]],
) -> None:
    # An explicit empty list means an empty part, for either workload.
    assert _select_requests({"request_ids": []}, inputs["burst"], "burst") == []
    assert (
        _select_requests({"request_ids": []}, inputs["pressure"], "pressure")
        == []
    )

    # A missing or null request_ids keeps the default selection.
    burst_default = _select_requests({}, inputs["burst"], "burst")
    assert [row["request_id"] for row in burst_default] == [
        row["request_id"] for row in inputs["burst"]
    ]
    pressure = inputs["pressure"]
    expected = [
        row["request_id"]
        for row in [r for r in pressure if r.get("steady")]
        + [r for r in pressure if not r.get("steady")][:2]
    ]
    for part in ({}, {"request_ids": None}):
        chosen = _select_requests(part, pressure, "pressure")
        assert [row["request_id"] for row in chosen] == expected


def test_live_check_explicit_empty_part_runs_no_rows(tmp_path: Path) -> None:
    config = tmp_path / "empty_burst.json"
    config.write_text(
        json.dumps({"burst": {"request_ids": []}}), encoding="utf-8"
    )
    output = tmp_path / "empty_burst_out.json"
    completed = _run(
        [
            "benchmark/live_check.py",
            "--smoke-cpu",
            "--config",
            str(config),
            "--out",
            str(output),
        ]
    )
    assert completed.returncode == 0, (
        f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
    )
    assert "== burst ==" in completed.stdout
    assert "== pressure ==" in completed.stdout
    assert "b0" not in completed.stdout, "the empty burst part ran rows"
    assert "all requests exact: yes" in completed.stdout

    document = json.loads(output.read_text(encoding="utf-8"))
    burst, pressure = document["parts"]
    assert burst["name"] == "burst"
    assert burst["requests"] == []
    assert burst["wall_ms"] >= 0.0
    assert pressure["requests"], "the default pressure part stopped running"
    assert document["exact"] is True


def test_mini_trace_alias_runs_the_smoke_check() -> None:
    completed = _run(["benchmark/mini_trace.py", "--smoke-cpu"])
    assert completed.returncode == 0, completed.stderr
    assert "CPU smoke live check" in completed.stdout
    assert "all requests exact: yes" in completed.stdout


# ---------------------------------------------------------------------------
# run_colab_all.py
# ---------------------------------------------------------------------------


def _dry_run_names(stdout: str) -> list[str]:
    return [
        line.split(". ", 1)[1].split(":", 1)[0]
        for line in stdout.splitlines()
        if line.startswith("[dry-run]")
    ]


def test_colab_runner_dry_run_order() -> None:
    completed = _run(["benchmark/run_colab_all.py", "--dry-run"])
    assert completed.returncode == 0, completed.stderr
    assert _dry_run_names(completed.stdout) == COLAB_STEPS
    assert "TWO_CLOCKS_ABLATE=prefix_cache" in completed.stdout
    assert "TWO_CLOCKS_ABLATE=prefill_policy" in completed.stdout
    assert "--require-t4 --summary" in completed.stdout
    assert "--min-positions 20000" in completed.stdout
    assert "--max-seconds 1800" in completed.stdout


def test_colab_runner_skip_flags_remove_exactly_those_steps() -> None:
    completed = _run(
        [
            "benchmark/run_colab_all.py",
            "--dry-run",
            "--skip-probe",
            "--skip-calibration",
        ]
    )
    assert completed.returncode == 0, completed.stderr
    assert _dry_run_names(completed.stdout) == [
        name for name in COLAB_STEPS if name not in ("probe", "calibrate")
    ]


def test_colab_runner_requires_all_or_dry_run() -> None:
    completed = _run(["benchmark/run_colab_all.py"])
    assert completed.returncode == 2
    assert "usage:" in completed.stderr
    assert "pass --all to run the pipeline or --dry-run to print it" in (
        completed.stderr
    )


def _args(**overrides: object) -> argparse.Namespace:
    values: dict[str, object] = {
        "out_dir": "results",
        "trials": 3,
        "skip_probe": False,
        "skip_calibration": False,
        "install": False,
        "calibration_min_positions": 20000,
        "calibration_max_seconds": 1800.0,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def test_build_steps_ordering_and_install() -> None:
    steps = build_steps(_args())
    assert [step.name for step in steps] == COLAB_STEPS

    installed = build_steps(_args(install=True))
    assert [step.name for step in installed] == ["setup_t4", *COLAB_STEPS]

    by_name = {step.name: step for step in steps}
    for ablation in ("prefix_cache", "prefill_policy"):
        step = by_name[f"ablate_{ablation}"]
        assert step.env == {"TWO_CLOCKS_ABLATE": ablation}
        assert "ablation" in step.argv
        assert step.preview().startswith(f"TWO_CLOCKS_ABLATE={ablation} ")

    validate_step = by_name["validate"]
    assert "--require-t4" in validate_step.argv
    assert "--summary" in validate_step.argv
    assert "practice.json" in " ".join(validate_step.argv)
    assert "oracle_public.json" in " ".join(validate_step.argv)

    practice_step = by_name["practice"]
    assert practice_step.argv[practice_step.argv.index("--trials") + 1] == "3"
    assert "run_practice.py" in " ".join(practice_step.argv)
    assert by_name["live_check"].argv[-2:] == ["--variant", "optimized"]
    ablation_step = by_name["live_check_ablation"]
    assert ablation_step.argv[-2:] == ["--variant", "ablation"]
    assert "mini_trace_ablation.json" in " ".join(ablation_step.argv)

    assert by_name["aggregate_extra_ablations"].action is not None
    assert by_name["summary"].action is not None


def test_build_steps_skip_flags_affect_only_their_steps() -> None:
    skipped = [step.name for step in build_steps(_args(skip_probe=True))]
    assert skipped == [name for name in COLAB_STEPS if name != "probe"]

    skipped = [step.name for step in build_steps(_args(skip_calibration=True))]
    assert skipped == [name for name in COLAB_STEPS if name != "calibrate"]


def test_build_steps_propagates_calibration_bounds() -> None:
    default_step = {
        step.name: step for step in build_steps(_args())
    }["calibrate"]
    argv = default_step.argv
    assert argv[argv.index("--min-positions") + 1] == "20000"
    assert argv[argv.index("--max-seconds") + 1] == "1800"

    custom_step = {
        step.name: step
        for step in build_steps(
            _args(calibration_min_positions=50, calibration_max_seconds=5.0)
        )
    }["calibrate"]
    custom_argv = custom_step.argv
    assert custom_argv[custom_argv.index("--min-positions") + 1] == "50"
    assert custom_argv[custom_argv.index("--max-seconds") + 1] == "5"
    assert custom_step.banner == (
        "calibration: target 50 positions, hard cap 5 s"
    )


def test_run_steps_stops_at_first_failure(capsys) -> None:
    ran: list[str] = []
    steps = [
        Step("ok", [sys.executable, "-c", "pass"]),
        Step("boom", [sys.executable, "-c", "raise SystemExit(3)"]),
        Step("after", action=lambda: ran.append("after")),
    ]
    assert run_steps(steps, dry_run=False) == 3
    assert ran == []
    assert "step 'boom' failed with exit code 3" in capsys.readouterr().err


def test_run_steps_dry_run_never_executes(capsys) -> None:
    def never() -> None:  # pragma: no cover - must not run
        raise AssertionError("dry-run executed an action")

    steps = [
        Step("one", [sys.executable, "-c", "raise SystemExit(1)"]),
        Step("two", action=never),
    ]
    assert run_steps(steps, dry_run=True) == 0
    captured = capsys.readouterr()
    assert captured.out.count("[dry-run]") == 2
    assert "[dry-run] 1. one:" in captured.out
    assert "[dry-run] 2. two:" in captured.out


def _mini_trace_document(counters: dict) -> dict:
    """A synthetic ``live_check.py --out`` document with the given counters."""
    return {
        "variant": "ablation",
        "environment": {"gpu": "Tesla T4"},
        "exact": True,
        "parts": [
            {
                "name": name,
                "requests": [],
                "counters": dict(counters),
                "wall_ms": 1.0,
            }
            for name in ("burst", "pressure")
        ],
    }


def _table_rows(stdout: str, workload: str) -> list[list[str]]:
    return [
        [cell.strip() for cell in line.strip("|").split("|")]
        for line in stdout.splitlines()
        if line.startswith(f"| {workload} |")
    ]


def test_summary_prints_per_variant_telemetry(
    smoke_document: dict, tmp_path: Path, capsys
) -> None:
    _write_json(tmp_path / "practice.json", smoke_document)
    _write_json(
        tmp_path / "mini_trace_ablation.json",
        _mini_trace_document(
            {
                "fallback_rate": 0.5,
                "guard_tier2_total": 1,
                "guard_tier3_total": 2,
                "prefix_saved_tokens": 30,
                "max_commits_per_request_per_step": 3,
            }
        ),
    )

    _print_summary(tmp_path)
    stdout = capsys.readouterr().out

    header = next(
        line for line in stdout.splitlines() if line.startswith("| Workload |")
    )
    assert "Fallback" not in header
    assert header.endswith("| Peak MiB | Guards |")

    rows = _table_rows(stdout, "burst")
    assert len(rows) == len(("baseline", "optimized", "ablation"))
    assert all(len(row) == 12 for row in rows), rows

    assert "Telemetry (live check):" in stdout
    assert "- baseline: n/a" in stdout
    assert (
        "- optimized: fallback_rate=n/a, guard_tier2_total=n/a, "
        "guard_tier3_total=n/a, prefix_saved_tokens=n/a, "
        "max_commits_per_request_per_step=n/a"
    ) in stdout
    assert (
        "- ablation: fallback_rate=burst=0.500, pressure=0.500, "
        "guard_tier2_total=2, guard_tier3_total=4, prefix_saved_tokens=60, "
        "max_commits_per_request_per_step=3"
    ) in stdout
    assert "Telemetry from results/mini_trace.json:" not in stdout
    assert "Score: not scored (CPU smoke)." in stdout


# ---------------------------------------------------------------------------
# calibrate_margin.py / probe_row_invariance.py progress output
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def calibrate_run(tmp_path_factory) -> tuple[str, dict]:
    output = tmp_path_factory.mktemp("m4-calibrate") / "calibration.json"
    completed = _run(
        [
            "benchmark/calibrate_margin.py",
            "--smoke-cpu",
            "--out",
            str(output),
            "--min-positions",
            "50",
            "--progress-every",
            "25",
            "--max-seconds",
            "5",
        ]
    )
    assert completed.returncode == 0, (
        "calibrate --smoke-cpu failed with exit code "
        f"{completed.returncode}\nstdout:\n{completed.stdout}\n"
        f"stderr:\n{completed.stderr}"
    )
    return completed.stdout, json.loads(output.read_text(encoding="utf-8"))


def test_calibrate_smoke_prints_banner_progress_and_summary(
    calibrate_run: tuple[str, dict],
) -> None:
    stdout, document = calibrate_run
    params = document["params"]

    assert any(
        line.startswith("[calibrate] start") for line in stdout.splitlines()
    ), stdout
    assert params["positions"] >= 1
    assert params["truncated"] is False
    assert isinstance(params["elapsed_s"], float)

    progress = [
        line for line in stdout.splitlines()
        if line.startswith("[calibrate] positions=")
    ]
    assert progress, stdout
    assert "elapsed=" in progress[0]
    assert "rate=" in progress[0]
    assert "eta=" in progress[0]

    assert any(
        line.startswith("[calibrate] done ") for line in stdout.splitlines()
    ), stdout


def test_calibrate_smoke_max_seconds_zero_still_writes_document(
    tmp_path: Path,
) -> None:
    output = tmp_path / "calibration_zero.json"
    completed = _run(
        [
            "benchmark/calibrate_margin.py",
            "--smoke-cpu",
            "--out",
            str(output),
            "--max-seconds",
            "0",
        ]
    )
    assert completed.returncode == 0, completed.stderr
    document = json.loads(output.read_text(encoding="utf-8"))
    assert document["params"]["truncated"] is True
    assert document["params"]["positions"] >= 1
    assert document["eps1"]


def test_probe_smoke_prints_written_line(tmp_path: Path) -> None:
    output = tmp_path / "probe.json"
    completed = _run(
        [
            "benchmark/probe_row_invariance.py",
            "--smoke-cpu",
            "--out",
            str(output),
        ]
    )
    assert completed.returncode == 0, completed.stderr
    lines = completed.stdout.splitlines()
    assert any(line.startswith("[probe] start") for line in lines), completed.stdout
    wrote = [line for line in lines if line.startswith("[probe] wrote ")]
    assert wrote, completed.stdout
    assert str(output) in wrote[0]
    assert "logits_to_keep_bitwise_equal=" in wrote[0]
    assert "max_abs_diff=" in wrote[0]
