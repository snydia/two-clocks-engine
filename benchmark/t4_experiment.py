"""Roadmap-compatible alias for :mod:`benchmark.run_colab_all`.

The roadmap documents ``python benchmark/t4_experiment.py --all``.  The real
implementation lives in ``benchmark/run_colab_all.py``; this module only
forwards ``main`` so both spellings run the same ordered pipeline.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark.run_colab_all import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
