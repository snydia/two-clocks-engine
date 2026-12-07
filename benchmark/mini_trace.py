"""Roadmap-compatible alias for :mod:`benchmark.live_check`.

The roadmap documents ``python benchmark/mini_trace.py --smoke-cpu`` (and the
T4 command ``python benchmark/mini_trace.py --out results/mini_trace.json``).
The real implementation lives in ``benchmark/live_check.py``; this module only
forwards ``main`` so both spellings work unchanged.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark.live_check import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
