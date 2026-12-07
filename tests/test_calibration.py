"""Margin calibration safety ladder (M5): unit and CPU smoke tests.

The ladder starts at the smallest safety factor (``1.15``) and climbs
``SAFETY_LADDER`` only while a B-side flip falls outside the band or the B tail
is heavy.  Everything here is CPU-only and offline: the synthetic records below
make the flip and retry branches deterministic, and one subprocess runs the real
``--smoke-cpu`` path on the TinyQwen fixture.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from benchmark.calibrate_margin import (
    SAFETY_LADDER,
    _bucket_stats,
    _calibrate_ladder,
    _evaluate,
    _half,
    _table_document,
)

ROOT = Path(__file__).resolve().parents[1]


def _rid(half: str, start: int = 0) -> str:
    """A request id whose stable hash lands in ``half`` (``"A"`` or ``"B"``)."""
    for index in range(start, start + 200):
        candidate = f"r{index}"
        if _half(candidate) == half:
            return candidate
    raise AssertionError(f"no request id hashes to half {half!r}")


def _record(
    half: str,
    *,
    delta1: float,
    m1: float = 1.0,
    flip: int = 0,
    d: int = 0,
    delta2: float = 0.01,
) -> dict:
    return {
        "rid": _rid(half),
        "d": d,
        "m1": m1,
        "delta1": delta1,
        "delta2": delta2,
        "flip": flip,
    }


def test_evaluate_zero_flips_keeps_the_smallest_safety() -> None:
    records = [
        _record("A", delta1=0.01),
        _record("B", delta1=0.01),
    ]
    eps, report = _evaluate(records, SAFETY_LADDER[0])
    assert report["checks"]["flips_outside_band_B"] == 0
    assert report["retry"] is False
    assert eps["eps1"]["0"] >= 0.03125

    safety, _eps, _report, ladder = _calibrate_ladder(records)
    assert safety == 1.15
    assert [entry["safety"] for entry in ladder] == [1.15]
    assert ladder[0]["flips"] == 0
    assert ladder[0]["retry"] is False


def test_flip_outside_the_band_climbs_to_the_first_clean_rung() -> None:
    # Bucket "0" eps is 2 * safety * 0.5 = safety, so a margin of 1.8 clears
    # the bound at 1.15 and 1.5 but not at 2.0.
    records = [
        _record("A", delta1=0.5),
        _record("B", delta1=0.5, m1=1.8, flip=1),
    ]
    assert _evaluate(records, 1.15)[1]["checks"]["flips_outside_band_B"] == 1
    assert _evaluate(records, 1.5)[1]["checks"]["flips_outside_band_B"] == 1
    assert _evaluate(records, 2.0)[1]["checks"]["flips_outside_band_B"] == 0

    safety, _eps, report, ladder = _calibrate_ladder(records)
    assert safety == 2.0
    assert [entry["safety"] for entry in ladder] == [1.15, 1.5, 2.0]
    assert [entry["flips"] for entry in ladder] == [1, 1, 0]
    assert report["checks"]["flips_outside_band_B"] == 0


def test_heavy_b_tail_retry_forces_the_next_rung() -> None:
    # B delta1 (0.2) exceeds 1.5x the A delta1 (0.1), so every rung retries.
    records = [
        _record("A", delta1=0.1),
        _record("B", delta1=0.2),
    ]
    assert _evaluate(records, 1.15)[1]["retry"] is True

    safety, _eps, _report, ladder = _calibrate_ladder(records)
    assert [entry["safety"] for entry in ladder] == list(SAFETY_LADDER)
    assert [entry["retry"] for entry in ladder] == [True] * len(SAFETY_LADDER)
    assert safety == 4.0


def test_ladder_starts_at_an_explicit_override_and_bumps_upward() -> None:
    records = [
        _record("A", delta1=0.5),
        _record("B", delta1=0.5, m1=1.8, flip=1),
    ]
    safety, _eps, _report, ladder = _calibrate_ladder(records, 1.5)
    assert [entry["safety"] for entry in ladder] == [1.5, 2.0]
    assert safety == 2.0


def test_table_document_records_the_chosen_safety() -> None:
    records = [
        _record("A", delta1=0.5),
        _record("B", delta1=0.5, m1=1.8, flip=1),
    ]
    safety, eps, _report, _ladder = _calibrate_ladder(records)
    stats_a = _bucket_stats(records, "A")
    table = _table_document(
        eps["eps1"],
        eps["eps2"],
        stats_a,
        len(records),
        safety,
        {"gpu": None, "torch": "x", "transformers": "y"},
    )
    assert table["calibrated"] is True
    assert table["safety_factor"] == 2.0
    assert table["eps1"]["0"] == 2.0
    assert table["n_positions"] == 2


def test_calibrate_smoke_cpu_prints_the_chosen_safety(tmp_path: Path) -> None:
    output = tmp_path / "calibration.json"
    table = tmp_path / "table.json"
    completed = subprocess.run(
        [
            sys.executable,
            "benchmark/calibrate_margin.py",
            "--smoke-cpu",
            "--out",
            str(output),
            "--write-table",
            str(table),
            "--min-positions",
            "50",
            "--progress-every",
            "25",
            "--max-seconds",
            "5",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, (
        f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
    )

    done = [
        line
        for line in completed.stdout.splitlines()
        if line.startswith("[calibrate] done ")
    ]
    assert done, completed.stdout
    assert "safety=1.15" in done[0]
    assert "flips=0" in done[0]

    document = json.loads(output.read_text(encoding="utf-8"))
    params = document["params"]
    assert params["safety_factor"] == 1.15
    assert params["safety_ladder"][0]["safety"] == 1.15
    assert document["checks"]["flips_outside_band_B"] == 0

    written = json.loads(table.read_text(encoding="utf-8"))
    assert written["calibrated"] is True
    assert written["safety_factor"] == 1.15
