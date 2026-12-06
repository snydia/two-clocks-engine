"""Milestone 1 layout checks.

These tests guard the repository rules in AGENTS.md. They run on CPU only and
do not import torch.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DOC_FILES = (
    "doc/roadmap.md",
    "doc/DESIGN.md",
    "doc/interview_prep.md",
)


def test_doc_files_exist() -> None:
    for rel in DOC_FILES:
        path = ROOT / rel
        assert path.is_file(), f"missing {rel}"
        assert path.stat().st_size > 0, f"empty {rel}"


def test_roadmap_has_four_milestones() -> None:
    text = (ROOT / "doc/roadmap.md").read_text(encoding="utf-8")
    assert len(re.findall(r"^## Milestone [1-4]:", text, flags=re.MULTILINE)) == 4


def test_submission_exports_make_engine() -> None:
    text = (ROOT / "submission.py").read_text(encoding="utf-8")
    assert re.search(r"^def make_engine\(", text, flags=re.MULTILINE), (
        "submission.py must define make_engine"
    )


def test_no_agent_authored_report_pdf() -> None:
    """report.pdf is hand-typed by the participant. No agent commit may touch it."""
    try:
        result = subprocess.run(
            ["git", "log", "--format=%an", "--", "report.pdf"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return
    if result.returncode != 0:
        return
    authors = {line.strip() for line in result.stdout.splitlines() if line.strip()}
    assert "Vorflux" not in authors, "an agent commit touched report.pdf"
