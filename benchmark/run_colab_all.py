"""End-to-end Colab T4 runner for the official practice pipeline.

One command runs the same sequence the roadmap documents, stopping on the first
failure with a message that names the failing step:

1. ``environment``: check torch/transformers import, CUDA, T4 name, pinned versions
2. ``prepare_inputs``: ``prepare_inputs.py --out public-inputs.json``
3. ``probe``: ``probe_row_invariance.py --out results/probe_t4.json``
4. ``calibrate``: ``calibrate_margin.py --out results/calibration_t4.json --write-table ...``
5. ``practice``: ``run_practice.py --out results/practice.json --oracle-out ...``
6. ``validate``: ``validate_results.py ... --require-t4 --summary``
7. ``ablate_prefix_cache``: ``run_practice.py --variants ablation`` with
   ``TWO_CLOCKS_ABLATE=prefix_cache``
8. ``ablate_prefill_policy``: ``run_practice.py --variants ablation`` with
   ``TWO_CLOCKS_ABLATE=prefill_policy``
9. ``live_check``: ``live_check.py --out results/mini_trace.json``
10. ``live_check_ablation``: ``live_check.py --variant ablation
    --out results/mini_trace_ablation.json``
11. ``aggregate_extra_ablations``: combine the extra ablations with the default
    ``batched_decode`` ablation from ``practice.json`` into
    ``results/extra_ablations.json``
12. ``summary``: print the Markdown summary table with per-variant live-check
    telemetry and the estimated numerical score out of 70

``--dry-run`` prints every command in order without touching CUDA, the GPU or
the network, so it is safe on the CPU-only development machine.

CLI::

    python -m benchmark.run_colab_all --all [--out-dir results] [--trials 3]
        [--calibration-min-positions 20000] [--calibration-max-seconds 1800]
        [--skip-calibration] [--skip-probe] [--install] [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark.validate_results import (  # noqa: E402
    VARIANTS,
    WORKLOADS,
    ratio,
    estimate_score,
    workload_metrics,
)

ENV_CHECK_SCRIPT = r"""
import torch
import transformers

assert torch.cuda.is_available(), (
    "CUDA is not available; select a Colab T4 GPU under Runtime -> Change runtime type"
)
name = torch.cuda.get_device_name(0)
assert "T4" in name, f"requires a CUDA T4, found {name}"
assert torch.__version__.startswith("2.12.0"), (
    f"torch {torch.__version__} is not the pinned 2.12.0 line"
)
assert transformers.__version__ == "5.15.1", (
    f"transformers {transformers.__version__} is not the pinned 5.15.1"
)
print(
    f"environment ok: {name}, torch {torch.__version__}, "
    f"transformers {transformers.__version__}"
)
""".strip()


@dataclass
class Step:
    """One ordered pipeline step: a subprocess or an in-process action."""

    name: str
    argv: list[str] | None = None
    env: dict[str, str] = field(default_factory=dict)
    note: str = ""
    banner: str = ""
    action: Callable[[], None] | None = None

    def preview(self) -> str:
        if self.name == "environment":
            return f"{sys.executable} -c <environment check>"
        if self.argv is not None:
            display = [_display_arg(argument) for argument in self.argv]
            prefix = "".join(
                f"{key}={value} " for key, value in self.env.items()
            )
            return prefix + shlex.join(display)
        return self.note


def _display_arg(argument: str) -> str:
    """Show paths relative to the repository root in dry-run output."""
    prefix = str(ROOT) + os.sep
    if argument.startswith(prefix):
        return os.path.relpath(argument, ROOT)
    return argument


def _resolve_out_dir(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _script(name: str) -> str:
    return str(ROOT / "benchmark" / name)


def build_steps(args: argparse.Namespace) -> list[Step]:
    """Build the ordered step list (pure; safe for ``--dry-run``)."""
    out_dir = _resolve_out_dir(args.out_dir)
    public_inputs = str(ROOT / "public-inputs.json")
    practice = str(out_dir / "practice.json")
    oracle = str(out_dir / "oracle_public.json")

    steps: list[Step] = []
    if args.install:
        steps.append(Step("setup_t4", [sys.executable, _script("setup_t4.py")]))
    steps.append(
        Step("environment", [sys.executable, "-c", ENV_CHECK_SCRIPT])
    )
    steps.append(
        Step(
            "prepare_inputs",
            [
                sys.executable,
                _script("prepare_inputs.py"),
                "--out",
                public_inputs,
            ],
        )
    )
    if not args.skip_probe:
        steps.append(
            Step(
                "probe",
                [
                    sys.executable,
                    _script("probe_row_invariance.py"),
                    "--out",
                    str(out_dir / "probe_t4.json"),
                ],
            )
        )
    if not args.skip_calibration:
        min_positions = getattr(args, "calibration_min_positions", 20000)
        max_seconds = getattr(args, "calibration_max_seconds", 1800.0)
        steps.append(
            Step(
                "calibrate",
                [
                    sys.executable,
                    _script("calibrate_margin.py"),
                    "--out",
                    str(out_dir / "calibration_t4.json"),
                    "--write-table",
                    str(ROOT / "two_clocks" / "margin_table.json"),
                    "--min-positions",
                    str(min_positions),
                    "--max-seconds",
                    f"{max_seconds:g}",
                ],
                banner=(
                    f"calibration: target {min_positions} "
                    f"positions, hard cap {max_seconds:g} s"
                ),
            )
        )
    steps.append(
        Step(
            "practice",
            [
                sys.executable,
                _script("run_practice.py"),
                "--out",
                practice,
                "--oracle-out",
                oracle,
                "--trials",
                str(args.trials),
            ],
        )
    )
    steps.append(
        Step(
            "validate",
            [
                sys.executable,
                _script("validate_results.py"),
                practice,
                "--inputs",
                public_inputs,
                "--oracle",
                oracle,
                "--require-t4",
                "--summary",
            ],
        )
    )
    for ablation in ("prefix_cache", "prefill_policy"):
        steps.append(
            Step(
                f"ablate_{ablation}",
                [
                    sys.executable,
                    _script("run_practice.py"),
                    "--variants",
                    "ablation",
                    "--out",
                    str(out_dir / f"extra_ablations_{ablation}.json"),
                    "--trials",
                    str(args.trials),
                ],
                env={"TWO_CLOCKS_ABLATE": ablation},
            )
        )
    steps.append(
        Step(
            "live_check",
            [
                sys.executable,
                _script("live_check.py"),
                "--out",
                str(out_dir / "mini_trace.json"),
                "--variant",
                "optimized",
            ],
        )
    )
    steps.append(
        Step(
            "live_check_ablation",
            [
                sys.executable,
                _script("live_check.py"),
                "--out",
                str(out_dir / "mini_trace_ablation.json"),
                "--variant",
                "ablation",
            ],
        )
    )
    steps.append(
        Step(
            "aggregate_extra_ablations",
            note=f"write {out_dir / 'extra_ablations.json'}",
            action=lambda: _aggregate_ablations(out_dir),
        )
    )
    steps.append(
        Step(
            "summary",
            note="print the Markdown summary table",
            action=lambda: _print_summary(out_dir),
        )
    )
    return steps


def run_steps(steps: list[Step], *, dry_run: bool) -> int:
    for index, step in enumerate(steps, start=1):
        if step.banner:
            print(step.banner, flush=True)
        if dry_run:
            print(f"[dry-run] {index}. {step.name}: {step.preview()}")
            continue
        if step.argv is not None:
            env = None
            if step.env:
                env = {**os.environ, **step.env}
            completed = subprocess.run(
                step.argv, cwd=str(ROOT), env=env, check=False
            )
            if completed.returncode != 0:
                print(
                    f"error: step '{step.name}' failed with exit code "
                    f"{completed.returncode}",
                    file=sys.stderr,
                )
                return completed.returncode if completed.returncode > 0 else 1
        elif step.action is not None:
            try:
                step.action()
            except Exception as exc:  # noqa: BLE001 - report and stop cleanly
                print(
                    f"error: step '{step.name}' failed: {exc}", file=sys.stderr
                )
                return 1
    return 0


# ---------------------------------------------------------------------------
# Extra ablations and summary
# ---------------------------------------------------------------------------


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _first_token_mismatch(
    baseline_document: dict, ablation_document: dict
) -> dict[str, Any] | None:
    """First request whose ablation tokens differ from the baseline tokens."""
    for workload in WORKLOADS:
        base_trials = baseline_document["workloads"][workload]["baseline"][
            "trials"
        ]
        ablation_trials = ablation_document["workloads"][workload]["ablation"][
            "trials"
        ]
        for index in range(min(len(base_trials), len(ablation_trials))):
            expected = base_trials[index]["token_ids"]
            got = ablation_trials[index]["token_ids"]
            for rid in expected:
                if list(got.get(rid, [])) != list(expected[rid]):
                    return {
                        "workload": workload,
                        "trial": index,
                        "request_id": rid,
                    }
    return None


def _aggregate_ablations(out_dir: Path) -> None:
    """Combine the default and extra ablation runs into one manifest.

    Each ablation is also checked against the baseline trials of
    ``results/practice.json``.  A mismatch is recorded and warned about, but it
    does not fail the pipeline.
    """
    practice = _load_json(out_dir / "practice.json")
    manifest: dict[str, Any] = {
        "environment": practice.get("environment", {}),
        "ablations": {},
    }

    def add(name: str, source: Path, document: dict) -> None:
        entry: dict[str, Any] = {
            "source": str(source),
            "workloads": {
                workload: {
                    "trials": document["workloads"][workload]["ablation"][
                        "trials"
                    ]
                }
                for workload in WORKLOADS
            },
            "exact_vs_baseline": True,
            "first_mismatch": None,
        }
        mismatch = _first_token_mismatch(practice, document)
        if mismatch is not None:
            entry["exact_vs_baseline"] = False
            entry["first_mismatch"] = mismatch
            print(
                "WARNING: ablation "
                f"'{name}' differs from baseline at "
                f"{mismatch['workload']}/trial {mismatch['trial']} "
                f"(first mismatching request {mismatch['request_id']})",
                file=sys.stderr,
            )
        manifest["ablations"][name] = entry

    add("batched_decode", out_dir / "practice.json", practice)
    for name in ("prefix_cache", "prefill_policy"):
        source = out_dir / f"extra_ablations_{name}.json"
        add(name, source, _load_json(source))

    target = out_dir / "extra_ablations.json"
    target.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {target}")


TELEMETRY_KEYS = (
    "fallback_rate",
    "guard_tier2_total",
    "guard_tier3_total",
    "prefix_full_hits",
    "prefix_saved_tokens",
    "max_commits_per_request_per_step",
)

# The per-variant summary lines print this subset of the counters.
SUMMARY_TELEMETRY_KEYS = (
    "fallback_rate",
    "guard_tier2_total",
    "guard_tier3_total",
    "prefix_saved_tokens",
    "max_commits_per_request_per_step",
)


def _mini_trace_telemetry(path: Path) -> dict[str, str]:
    """Read the summary counters from a ``live_check.py`` JSON document.

    Returns ``n/a`` for every key when the file or a counter is missing.
    Counters are summed across the burst and pressure parts; ``fallback_rate``
    is shown per part and the commit cap takes the maximum.
    """
    empty = {key: "n/a" for key in TELEMETRY_KEYS}
    if not path.is_file():
        return empty
    try:
        document = _load_json(path)
    except (OSError, json.JSONDecodeError):
        return empty

    parts = [
        part for part in document.get("parts", []) if isinstance(part, dict)
    ]
    if not parts:
        return empty

    result: dict[str, str] = {}
    for key in TELEMETRY_KEYS:
        pairs = [
            (str(part.get("name", "?")), (part.get("counters") or {}).get(key))
            for part in parts
        ]
        numeric = [
            (name, value)
            for name, value in pairs
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        ]
        if not numeric:
            result[key] = "n/a"
        elif key == "fallback_rate":
            result[key] = ", ".join(
                f"{name}={float(value):.3f}" for name, value in numeric
            )
        elif key == "max_commits_per_request_per_step":
            result[key] = str(int(max(value for _, value in numeric)))
        else:
            result[key] = str(int(sum(value for _, value in numeric)))
    return result


def _fmt(value: float | None, digits: int = 1) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _telemetry_line(variant: str, counters: dict[str, str]) -> str:
    parts = ", ".join(
        f"{key}={counters.get(key, 'n/a')}" for key in SUMMARY_TELEMETRY_KEYS
    )
    return f"- {variant}: {parts}"


def _print_summary(out_dir: Path) -> None:
    document = _load_json(out_dir / "practice.json")
    public_inputs = ROOT / "public-inputs.json"
    inputs = _load_json(public_inputs) if public_inputs.is_file() else None

    header = (
        "| Workload | Variant | Exact | Burst p95 TTFT (ms) | ratio | "
        "Pressure p95 gap (ms) | ratio | Pressure p95 TTFT (ms) | "
        "Makespan (ms) | % baseline | Peak MiB | Guards |"
    )
    print(header)
    print("| " + " | ".join(["---"] * 12) + " |")

    for workload in WORKLOADS:
        metrics = workload_metrics(document, workload, inputs)
        base = metrics["variants"]["baseline"]
        for variant in VARIANTS:
            entry = metrics["variants"][variant]
            if workload == "burst":
                burst_ttft = _fmt(entry["ttft"])
                burst_ratio = ratio(base["ttft"], entry["ttft"])
                pressure_gap = "n/a"
                pressure_ratio = None
                pressure_ttft = "n/a"
            else:
                burst_ttft = "n/a"
                burst_ratio = None
                pressure_gap = _fmt(entry["gap"])
                pressure_ratio = ratio(base["gap"], entry["gap"])
                pressure_ttft = _fmt(entry["ttft"])
            pct = (
                100.0 * entry["makespan"] / base["makespan"]
                if base["makespan"]
                else None
            )
            if variant == "baseline":
                guards = "n/a"
            else:
                guards = "PASS" if entry["guard"] else "FAIL"
            print(
                "| {wl} | {variant} | {exact:.3f} | {burst} | {br} | {gap} | "
                "{pr} | {pttft} | {makespan} | {pct} | {peak} | "
                "{guards} |".format(
                    wl=workload,
                    variant=variant,
                    exact=entry["exact"],
                    burst=burst_ttft,
                    br="n/a" if burst_ratio is None else f"{burst_ratio:.2f}x",
                    gap=pressure_gap,
                    pr=(
                        "n/a"
                        if pressure_ratio is None
                        else f"{pressure_ratio:.2f}x"
                    ),
                    pttft=pressure_ttft,
                    makespan=_fmt(entry["makespan"]),
                    pct="n/a" if pct is None else f"{pct:.1f}%",
                    peak=_fmt(entry["peak"]),
                    guards=guards,
                )
            )

    print("\nTelemetry (live check):")
    print("- baseline: n/a")
    for variant, filename in (
        ("optimized", "mini_trace.json"),
        ("ablation", "mini_trace_ablation.json"),
    ):
        print(_telemetry_line(variant, _mini_trace_telemetry(out_dir / filename)))

    environment = document.get("environment", {})
    gpu = str(environment.get("gpu", "")).strip().lower()
    if gpu == "cpu":
        print("\nScore: not scored (CPU smoke).")
    else:
        score = estimate_score(document, inputs)
        print(
            "\nEstimated numerical score from the public traces: "
            f"**{score['total']:.2f}/70** "
            f"(exact {score['exact_points']:.2f}/30, "
            f"burst {score['burst_points']:.2f}/20, "
            f"pressure {score['pressure_points']:.2f}/20)."
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--all", action="store_true", help="run every pipeline step"
    )
    parser.add_argument("--out-dir", default="results", help="results directory")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--skip-calibration", action="store_true")
    parser.add_argument("--skip-probe", action="store_true")
    parser.add_argument(
        "--calibration-min-positions",
        type=int,
        default=20000,
        help="target decode positions for margin calibration",
    )
    parser.add_argument(
        "--calibration-max-seconds",
        type=float,
        default=1800.0,
        help="hard time bound for margin calibration, in seconds",
    )
    parser.add_argument(
        "--install", action="store_true", help="run benchmark/setup_t4.py first"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print every command in order without executing anything",
    )
    args = parser.parse_args(argv)

    if not args.all and not args.dry_run:
        parser.error("pass --all to run the pipeline or --dry-run to print it")

    out_dir = _resolve_out_dir(args.out_dir)
    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)

    steps = build_steps(args)
    return run_steps(steps, dry_run=args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
