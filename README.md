# two-clocks-engine

Submission for the **“Drafts on Two Clocks”** AI Inference Systems Challenge: a local PyTorch FP16 inference engine for **`Qwen/Qwen2.5-1.5B`** (pinned revision `8faed761d45a263340a0528343f099c05c9a4323`) targeting a single **Google Colab NVIDIA T4** (`torch==2.12.0+cu126`, `transformers==5.15.1`).

The engine improves the two-clock latency trade-off—**Burst p95 TTFT** for newly arriving requests and **Streaming Pressure p95 worst inter-token gap** for already-running streams—while preserving **exact greedy token output** against the single-request target oracle (lowest token ID wins ties; EOS is treated as an ordinary token).

## Recorded Results

Measured on a Colab Tesla T4 from [`results/practice.json`](results/practice.json) (3 trials per variant; median per metric).

- **Numerical total: 62.92 / 70** (all guards **PASS**)
  - **Exactness:** `30.00 / 30` (12/12 exact across both workloads)
  - **Burst:** `20.00 / 20` — p95 TTFT `3758.4 ms` vs. baseline `8635.4 ms` (**2.30x**); makespan `6899.2 ms` vs. `12000.7 ms`; ablation `6490.2 ms` (**1.33x**)
  - **Streaming Pressure:** `12.92 / 20` — p95 worst gap `341.5 ms` vs. baseline `441.1 ms` (**1.29x**); makespan `11685.1 ms` vs. `14054.6 ms`; ablation `433.0 ms` (**1.02x**)
- **Official Qwen canary** (`public-oracle.json`, expected `[16, 13, 220, 16]`): **PASS** on Colab T4 for both `optimized` and `ablation`.

| Workload | Variant | p95 TTFT (ms) | p95 Worst Gap (ms) | Makespan (ms) | Peak GPU (MiB) | Speedup vs. Baseline |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Burst | `baseline` | 8635.4 | — | 12000.7 | 3074.3 | 1.00x |
| Burst | `optimized` | **3758.4** | — | **6899.2** | 3274.3 | **2.30x** |
| Burst | `ablation` | 6490.2 | — | 11716.7 | 3334.1 | 1.33x |
| Pressure | `baseline` | 12620.5 | 441.1 | 14054.6 | 3084.7 | 1.00x |
| Pressure | `optimized` | **10351.4** | **341.5** | **11685.1** | 3386.0 | **1.29x** |
| Pressure | `ablation` | 12188.5 | 433.0 | 13799.8 | 3435.0 | 1.02x |

> **Scoring scope:** The 62.92 / 70 figure covers the numerical rubric only. Of the remaining 30 points in the 100-point rubric, 20 points are for the separate written report and 10 points are for the live technical check.

## How It Works

The judge adapter in [`submission.py`](submission.py) exports `make_engine(context, variant)` (accepting only `"optimized"` and `"ablation"`). Each call returns a fresh engine instance with isolated KV and prefix-cache state.

Core mechanisms in `two_clocks/`:

- **Compact batched decode** ([`two_clocks/kv_pool.py`](two_clocks/kv_pool.py), [`two_clocks/engine.py`](two_clocks/engine.py)): pools decode KV across active slots and compacts the forward width to the live row count (`compact_decode = True`).
- **Exactness margin guard** ([`two_clocks/guard.py`](two_clocks/guard.py), [`two_clocks/margin_table.json`](two_clocks/margin_table.json)): checks top-1 logits margin against a T4-calibrated drift table (18,480 positions) to accept safe batched commits (Tier 1), verify borderline rows (Tier 2), or replay drifted rows exactly (Tier 3) with sticky demotion (`tier3_sticky_after = 1`).
- **Early exact-mode routing** ([`two_clocks/config.py`](two_clocks/config.py)): `exact_mode_min_output_tokens = 33` routes long generations (such as Pressure `output_tokens=48`) directly to `exact_mode` at admission to avoid mid-stream Tier-3 rebuild stalls, while leaving shorter Burst requests (`output_tokens=24`) on the batched decode path.
- **Exact-before-rebuild ordering & bounded Pass 2b** ([`two_clocks/engine.py`](two_clocks/engine.py)): exact-mode decoders execute *before* Pass 2b Tier-3 rebuilds so already-exact streams never stall behind another row's rebuild, and Pass 2b rebuilds at most **1** rejected row per step.
- **Chunked prefill & prefix reuse** ([`two_clocks/scheduler.py`](two_clocks/scheduler.py), [`two_clocks/prefix_cache.py`](two_clocks/prefix_cache.py)): SRPF prefill scheduling with aging (`aging_ms_per_chunk = 300.0`, `k_busy = 1`, `k_idle = 2`, `idle_quantum_ms = 120.0`) and a per-replay `PrefixTrie` (1 GiB budget).
- **Ablation switch** ([`two_clocks/config.py`](two_clocks/config.py)): `TWO_CLOCKS_ABLATE` selects `batched_decode` (default), `prefix_cache`, or `prefill_policy` for `"ablation"` only; `"optimized"` ignores it.

### Iteration Progression (Colab T4 Numerical Score)

| Stage | Key Change | Score |
| --- | --- | ---: |
| 1 | Initial calibrated batched-decode engine | `53.56 / 70` |
| 2 | `tier3_replay_cap = 4` (forced early rebuilds; regression, reverted) | `45.89 / 70` |
| 3 | `tier3_replay_cap = 0` (disable replay cap) | `54.62 / 70` |
| 4 | `exact_mode_min_output_tokens = 33` + exact rows before Pass 2b (max 1 rebuild/step) | **`62.92 / 70`** |

## Repository Layout

| Path | Description |
| --- | --- |
| [`submission.py`](submission.py) | Judge adapter exporting `make_engine(context, variant)` |
| [`two_clocks/`](two_clocks) | Engine core (`engine.py`, `config.py`, `guard.py`, `kv_pool.py`, `prefix_cache.py`, `scheduler.py`, `baseline.py`, `oracle.py`, `exact_call.py`, `greedy.py`, `request.py`, `constants.py`, `telemetry.py`, `margin_table.json`) |
| [`benchmark/`](benchmark) | Replay driver, metrics, T4 setup, row-invariance probe, margin calibration, `run_practice.py`, `run_colab_all.py`, `validate_results.py`, and `live_check.py` |
| [`results/practice.json`](results/practice.json) | Raw T4 practice measurement output (3 trials × 3 variants on Burst and Pressure) |
| [`tests/`](tests) | CPU-only pytest suite (TinyQwen / scripted & drift mocks) plus CUDA-gated tests |
| [`doc/`](doc) | Design record (`DESIGN.md`), milestone plan (`roadmap.md`), and prep notes (`interview_prep.md`) |
| [`colab.ipynb`](colab.ipynb) | Colab notebook for T4 setup and input preparation |
| [`public-workloads.json`](public-workloads.json) | Public Burst and Streaming Pressure prompt definitions |
| [`adapter-canary.json`](adapter-canary.json) | Worked synthetic token canary (ordering, argmax ties, EOS handling) |
| [`problem-statement.md`](problem-statement.md) / [`.pdf`](problem-statement.pdf) | Challenge brief |
| [`evaluation.md`](evaluation.md) / [`.pdf`](evaluation.pdf) | Scoring rules and rubric |
| [`requirements.txt`](requirements.txt) | Extra runtime dependencies (empty; judge environment is sufficient) |
| [`requirements-dev-cpu.txt`](requirements-dev-cpu.txt) | CPU-only dev/test dependencies (`torch==2.12.0`, `transformers==5.15.1`, `pytest==8.4.2`) |
| [`benchmark/requirements-t4.txt`](benchmark/requirements-t4.txt) | Pinned Colab T4 dependencies (`torch==2.12.0+cu126`, `torchvision==0.27.0+cu126`, `transformers==5.15.1`) |
| [`benchmark/requirements.txt`](benchmark/requirements.txt) | Tokenizer-only dependency (`transformers==5.15.1`) |

## How to Reproduce / Run

### 1. Install dependencies

**Colab T4 (scored environment):**

Use `setup_t4.py` rather than installing `benchmark/requirements-t4.txt` directly—it removes Colab's preinstalled TorchAudio (unneeded for text inference), installs `benchmark/requirements-t4.txt`, and verifies the pinned versions and CUDA T4 capability:

```bash
python benchmark/setup_t4.py
```

**CPU-only (input preparation, tests, and smoke checks):**

```bash
python -m pip install -r requirements-dev-cpu.txt
```

To prepare tokenized public inputs on CPU only:

```bash
python -m pip install -r benchmark/requirements.txt
python benchmark/prepare_inputs.py --out public-inputs.json
```

### 2. Run the practice benchmark

Measured practice command (generates `results/practice.json`):

```bash
python benchmark/run_practice.py --out results/practice.json
```

Full ordered T4 pipeline (environment check, input prep, row-invariance probe, margin calibration, practice run, strict validation, extra ablations, and live check):

```bash
python -m benchmark.run_colab_all --all
```

### 3. Validate `results/practice.json`

Checks schema, exactness against baseline and oracle, the 90 s replay deadline, latency guards, and prints the metrics table and numerical score out of 70:

```bash
python benchmark/validate_results.py results/practice.json --require-t4 --summary
```

### 4. Canary & live check

Run the fixed public-derived mini-trace on T4, or the CPU TinyQwen smoke path:

```bash
python benchmark/live_check.py
python benchmark/live_check.py --smoke-cpu
```

Note that `submission.make_engine(context, variant)` only accepts `"optimized"` and `"ablation"`.

### 5. Run unit tests

```bash
pytest -q
```

The suite is CPU-only; CUDA-marked tests are skipped when no T4 is available.

## References

- [Pinned Qwen2.5-1.5B target](https://huggingface.co/Qwen/Qwen2.5-1.5B/tree/8faed761d45a263340a0528343f099c05c9a4323)
- [Pinned Qwen2.5-0.5B optional draft](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987)
- [Google Colab FAQ](https://research.google.com/colaboratory/faq.html)
