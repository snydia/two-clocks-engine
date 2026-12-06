"""Shared constants for the Two Clocks engine.

Every value here is immutable. ``two_clocks`` keeps no module-level mutable
state, so a fresh engine starts from identical values on every construction.
"""

from __future__ import annotations

CHUNK = 128
COMMIT_CAP = 8
MAX_PROMPT = 768
MAX_OUTPUT = 64
DECODE_WIDTH = 8
POOL_COLS = MAX_PROMPT + MAX_OUTPUT + 1  # 833; column 832 is the scratch column
SCRATCH_COL = POOL_COLS - 1
ORACLE_LOGITS_TO_KEEP = 0
TARGET_ID = "Qwen/Qwen2.5-1.5B"
TARGET_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"
D_BUCKETS = ((0, 0), (1, 8), (9, 16), (17, 32), (33, 64))
MAX_ACTIVE = 8
REPLAY_DEADLINE_S = 90.0
