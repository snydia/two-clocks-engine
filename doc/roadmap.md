# Roadmap: five milestones

The submission is built one milestone at a time. Each milestone ends with a
passing check and a pull request. Do not start a milestone before the previous
milestone passes its check.

Milestone 1 adds documentation only. No engine code lands in Milestone 1.

## Sequence

## Milestone 1: Unpack, repo rules, architecture design

Status: complete. The unpack and `AGENTS.md` are in commit `054013d`. The three design documents and the pytest scaffold are in the Milestone 1 pull request.

1. **[done] Unpack the starter kit and add `AGENTS.md`.**
   - Acceptance: kit files live at the repo root; `AGENTS.md` holds the Track 2 rules.
   - Verify: `git show --stat 054013d | head -40`.
   - Judged paths touched: `README.md`, `submission.py` (unpacked, unchanged).

2. **[parallel] Write `doc/roadmap.md`.**
   - Content: the four milestones of the original plan, their tasks, acceptance criteria, verifying commands and judged paths. Copy section 1 of that plan and keep its order.
   - Acceptance: 4 milestone headings; each task has "Acceptance", "Verify" and "Judged paths" lines.
   - Verify: `grep -c '^## Milestone' doc/roadmap.md` prints `4`.
   - Judged paths touched: none.

3. **[parallel] Write `doc/DESIGN.md`.**
   - Content: sections A to I of this plan, the trade-off tables (at least 2 rejected alternatives per choice), the file-by-file interfaces, the telemetry list, the risk register and the open decisions.
   - Acceptance: it contains these headings: "One full step", "Step quantum", "Cache ownership", "Exactness", "Margin guard", "Batched decode", "Chunked prefill and SRPF", "Prefix reuse", "Ablation", "Speculative decoding", "Telemetry", "Trade-offs", "Interfaces", "Measurement plan", "Risks", "Expected numbers", "Open decisions".
   - Verify: `for h in "One full step" "Step quantum" "Cache ownership" "Margin guard" "Prefix reuse" "Ablation" "Telemetry" "Trade-offs" "Interfaces" "Measurement plan" "Risks" "Expected numbers" "Open decisions"; do grep -q "$h" doc/DESIGN.md || echo "MISSING $h"; done` prints nothing.
   - Judged paths touched: none.

4. **[after 3] Write `doc/interview_prep.md`.**
   - Owner: the "ADR & Interview Coach" agent of the main session.
   - Content: short architecture decision records (one per trade-off table) and likely judge questions with answers that point to code and counters. It must not contain report prose for `report.pdf`.
   - Acceptance: one ADR per trade-off table; at least 10 questions; each answer names a file and a counter.
   - Verify: `grep -c '^### ADR' doc/interview_prep.md` is at least 6.
   - Judged paths touched: none.

5. **[parallel] Add the pytest scaffold.**
   - Files: `pyproject.toml` (pytest config only) and `tests/test_repo_layout.py`.
   - `pyproject.toml` content: `[tool.pytest.ini_options]` with `testpaths = ["tests"]`, `pythonpath = ["."]`, `filterwarnings = ["error"]`, `markers = ["cuda: needs a CUDA T4", "slow: long CPU test"]`.
   - `tests/test_repo_layout.py` proves: the 3 `doc/` files exist; `submission.py` defines `make_engine`; no `report.pdf` is tracked by an agent commit (check `git log --format=%an -- report.pdf` is empty, skip when git is missing).
   - Reason: with no tests, `pytest` exits 5, and `AGENTS.md` needs exit 0.
   - Verify: `pytest -q` exits 0.
   - Judged paths touched: none.

M1 exit check: `pytest -q && ls doc/` shows the 3 files. Open the PR and pause for approval.

## Milestone 2: Baseline, oracle, replay driver, CPU tests

1. **[parallel] Core helpers.** Create `two_clocks/__init__.py`, `constants.py`, `greedy.py`, `exact_call.py`.
   - Acceptance: `greedy.argmax_lowest` returns `[5,2,0,7]` on the canary rows; `exact_call.oracle_forward` returns `[c, V]` logits for a TinyQwen model.
   - Verify: `pytest -q tests/test_greedy.py tests/test_canary.py`.
   - Judged paths touched: none.

2. **[after 1] Oracle and baseline.** Create `two_clocks/oracle.py` and `two_clocks/baseline.py`.
   - Acceptance: the baseline output equals the oracle output for every request of a TinyQwen synthetic trace with more than 8 queued requests, non-aligned prompt lengths (1, 127, 128, 129, 300, 768) and mixed output budgets (1, 2, 17, 64).
   - Verify: `pytest -q tests/test_oracle.py tests/test_baseline.py`.
   - Judged paths touched: none.

3. **[after 1] Replay driver and metrics.** Create `benchmark/replay.py`, `benchmark/metrics.py`, `benchmark/synthetic.py`, `benchmark/load_target.py`.
   - Acceptance: the driver releases arrivals in (scheduled time, fixture index) order; it strips `steady`; it fires the Pressure trigger at the first steady 4th commit; it waits when idle; it stops after completion; it enforces the 90 s deadline and the callback rules.
   - Verify: `pytest -q tests/test_replay_driver.py tests/test_metrics.py`.
   - Judged paths touched: none.

4. **[after 2, 3] Practice runner.** Create `benchmark/run_practice.py` and the root `requirements.txt` (empty except one comment line). Create `requirements-dev-cpu.txt`.
   - Acceptance: `python benchmark/run_practice.py --smoke-cpu --out /var/tmp/practice-smoke.json` writes a file with the exact `results/practice.json` shape (section G); the baseline variant runs; `optimized` and `ablation` run the baseline engine with a "not implemented yet" flag in stdout until M3.
   - Verify: `python benchmark/run_practice.py --smoke-cpu --out /var/tmp/practice-smoke.json && pytest -q tests/test_results_schema.py`.
   - Judged paths touched: `requirements.txt`.

5. **[after 2, 3] CPU synthetic and canary tests.** Files listed in section F (M2 rows).
   - Required cases: `adapter-canary.json`, tie-break (lowest id), EOS as an ordinary token, more than 8 queued requests, non-aligned prompt lengths, Pressure 4th-token trigger.
   - Verify: `pytest -q` exits 0 with zero warnings.
   - Judged paths touched: none.

M2 exit check: `pip install -r requirements-dev-cpu.txt && pytest -q && python benchmark/run_practice.py --smoke-cpu --out /var/tmp/practice-smoke.json`.

## Milestone 3: Optimized and ablation engine, telemetry, CPU tests

Status: complete on CPU. The engine, guard, KV pool, prefix trie, scheduler and
telemetry are in commit `87dc7af`, with the review fixes and exactness, stress
and ordering tests in `bc93b57`, and the as-built notes in `doc/DESIGN.md`.
Full suite: 230 passed, 5 CUDA tests skipped. The T4 gate results below remain
"not verified" until the participant runs the probe and calibration on Colab.

1. **[parallel] Config, telemetry and margin table.** Create `two_clocks/config.py`, `two_clocks/telemetry.py`, `two_clocks/margin_table.json`.
   - Acceptance: `EngineConfig.from_variant("ablation")` differs from `"optimized"` only in `batched_decode`; the margin table loads and has the initial conservative values.
   - Verify: `pytest -q tests/test_config.py tests/test_telemetry.py`.
   - Judged paths touched: none.

2. **[parallel] KV pool and prefix trie.** Create `two_clocks/kv_pool.py` and `two_clocks/prefix_cache.py`.
   - Acceptance: `SlotBatchCache` decode logits equal per-row B=1 logits within tolerance on TinyQwen fp32 (and bitwise for row-invariant ScriptedCausalLM); the trie never returns a false hit; eviction keeps pinned nodes.
   - Verify: `pytest -q tests/test_kv_pool.py tests/test_prefix_cache.py`.
   - Judged paths touched: none.

3. **[after 1, 2] Scheduler and guard.** Create `two_clocks/scheduler.py` and `two_clocks/guard.py`.
   - Acceptance: SRPF order with aging is correct; the starvation bound holds; the guard sends rows below epsilon to tier 2 and tier 3 as section B specifies.
   - Verify: `pytest -q tests/test_scheduler.py tests/test_guard.py`.
   - Judged paths touched: none.

4. **[after 3] Engine and adapter.** Create `two_clocks/engine.py`. Replace the body of `submission.py` with a thin adapter (section F).
   - Acceptance: optimized and ablation outputs equal oracle outputs on all CPU synthetic traces, including injected batched perturbation and KV drift; fresh state on each `make_engine`; at most 8 commits per request per step.
   - Verify: `pytest -q` exits 0 with zero warnings.
   - Judged paths touched: `submission.py`.

5. **[after 4] T4 probe scripts (code only on CPU; run by the participant on Colab).** Create `benchmark/probe_row_invariance.py` and `benchmark/calibrate_margin.py`.
   - Acceptance on CPU: both scripts run in `--smoke-cpu` mode on TinyQwen and write JSON.
   - Acceptance on T4 (gate G1, section B.6): probe JSON and calibration JSON exist; the margin table is updated from calibration; E3 ≤ 0.5.
   - Verify (CPU): `python benchmark/probe_row_invariance.py --smoke-cpu --out /var/tmp/probe.json && python benchmark/calibrate_margin.py --smoke-cpu --out /var/tmp/calib.json`.
   - Verify (T4, participant): `python benchmark/probe_row_invariance.py --out results/probe_t4.json && python benchmark/calibrate_margin.py --out results/calibration_t4.json --write-table two_clocks/margin_table.json`.
   - Judged paths touched: none.

M3 exit check: `pytest -q` exits 0. T4 gate results are "not verified" until the participant runs them.

## Milestone 4: T4 runner, validator, mini-trace, README, audit

Status: implementation complete; participant T4 run and final audit outstanding.
The full CPU suite is `430 passed, 5 skipped`, zero warnings, about 401 s.
Probe, calibration, T4 practice results, T4 live check and the under-5-minute
live-check runtime are not verified until run on a real Colab T4.

1. **[parallel] Schema validator.** Create `benchmark/validate_results.py`.
   - Acceptance: it accepts a valid file, rejects each field error with a clear message, and prints the metrics table with `--summary`.
   - Verify: `pytest -q tests/test_results_schema.py && python benchmark/validate_results.py /var/tmp/practice-smoke.json --summary`.
   - Judged paths touched: none.

2. **[parallel] Live mini-trace.** Create `benchmark/mini_trace.py` and `benchmark/mini_trace.json`.
   - Acceptance: one command runs load, warmup, the burst part and the pressure part with the optimized variant, checks exactness against the oracle and prints the timestamp table and the counters, in less than 5 minutes on a T4.
   - Verify (CPU): `python benchmark/mini_trace.py --smoke-cpu`. Verify (T4): `time python benchmark/mini_trace.py --out results/mini_trace.json`.
   - Judged paths touched: none.

3. **[parallel] T4 experiment runner.** Create `benchmark/t4_experiment.py`.
   - Steps: environment check, input preparation, `run_practice`, validation, extra ablations (`TWO_CLOCKS_ABLATE=prefix_cache` and `prefill_policy`), paranoid run, telemetry export.
   - Acceptance: one command produces `results/practice.json`, `results/extra_ablations.json`, `results/telemetry/*.jsonl` and `results/paranoid.json`.
   - Verify (T4): `python benchmark/t4_experiment.py --all`.
   - Judged paths touched: `results/practice.json`.

4. **[after 1, 2, 3] README.** Add a "Reproduce" section to `README.md` with the single command `python benchmark/run_practice.py --out results/practice.json`. Add install, test, mini-trace and design entry points (link `doc/DESIGN.md`). Keep the kit text.
   - Verify: `grep -n "python benchmark/run_practice.py --out results/practice.json" README.md`.
   - Judged paths touched: `README.md`.

5. **[after 4] Participant T4 run and final audit.**
   - The participant runs `python benchmark/setup_t4.py`, then `python benchmark/run_practice.py --out results/practice.json`, then `python benchmark/validate_results.py results/practice.json --require-t4 --summary`.
   - Audit checklist: all 5 judged paths exist (`report.pdf` is human-made); `requirements.txt` is installable; `pytest -q` exits 0; validator passes with `--require-t4`; all optimized and ablation tokens equal baseline tokens; guards pass on both public traces; `results/practice.json` came from a T4; no module-level mutable state in `two_clocks/` (test `test_fresh_state.py`); no agent commit touched `report.pdf`.
   - Verify: `python benchmark/validate_results.py results/practice.json --require-t4 --summary && pytest -q && git log --format='%h %an' -- report.pdf`.
   - Judged paths touched: `results/practice.json` (measured by the participant), `README.md`.

## Milestone 5: Pressure-stall mitigation and interview evidence

Status: implementation complete; the M5 handoff recorded `489 passed, 5 skipped`,
zero warnings, about 387 s). A participant T4 calibration sample and
regression run are documented in `doc/DESIGN.md`; the M5 12-step rerun remains
pending, so the expected Pressure-gap reduction is not measured.

1. **[done] Calibrated safety ladder.** Start at 1.15 and climb through 1.5,
   2.0 and 4.0 when held-out split B requires it; record ladder and flip
   evidence. The first epsilon is 2.3 × delta max, above the 2 × delta flip
   bound. Keep exactness fallback checks.
2. **[done] Guard scheduling and stickiness (M5 behavior; superseded by M6).**
   The prior implementation used a three-rebuild sticky threshold. Commit tier
   1, accepted tier 2, then tier 3; isolate prefill on rebuild and 2+ tier-2
   steps, with the one-skip anti-starvation rescue only when no rebuild ran.
3. **[done] Compact active decode.** Use `B = live rows` and an explicit
   row-to-pool-slot map; keep exact guard paths and trace row/tier counters.
4. **[done] Document measured T4 diagnosis and live-check evidence.** Record
   the exactness, Burst and Pressure metrics and counters without claiming
   M5's effect before its rerun.
   - Verify docs: `python -m pytest -q tests/test_repo_layout.py`,
     `grep -c '^### ADR' doc/interview_prep.md` (at least 17),
     `grep -n '491 passed, 5 skipped' doc/*.md`, and confirm
     `report.pdf` is absent.
   - Verify M5 effect on T4: requested 12-step rerun is pending; compare
     Pressure p95 worst gap alongside `guard_tier3_total`,
     `exact_sticky_requests`, `fallback_rate`, `tier2_total`/`tier3_total`,
     and rebuild-step prefill records before treating gap reduction as a result.

M5 exit status: documentation and CPU verification complete; the participant
T4 rerun and remaining T4 acceptance gates stay **not verified**.

## Milestone 6: Bound pressure-stall replay work

Status: implementation complete; collection finds 496 tests (491 CPU tests and
5 CUDA-gated skips). The full CPU run reports `491 passed, 5 skipped in
404.15s`, zero warnings. M6 has not been measured on T4. The participant rerun
is required before treating the predicted Pressure p95 worst gap of roughly
`330–500 ms` as an outcome.

1. **[done] Demote after the first rebuild by default.** Set
   `tier3_sticky_after=1` in `EngineConfig` and `Guard.__init__`, so a request
   with a rebuild moves to exact sticky decode instead of paying for a second
   stall-prone rebuild. This trades earlier B=1 operation for fewer repeated
   tier-3 stalls.
2. **[done] Cap drift before replay.** Add `tier3_replay_cap=4` (`0` disables).
   At `d >= 4`, pass 1 skips the tier-1 shortcut and pass 2a still counts the
   tier-2 check but then replays the row exactly, so the stalled row cannot
   grow to a much longer replay distance.
3. **[done] Add edge coverage.** Tests cover the one-rebuild default, forced
   early rebuild and per-stall replay bound; existing ladder cases pin the old
   threshold explicitly where they test that policy.
4. **[done] Record evidence and hypothesis.** The measured T4 M5 run had exact
   fraction `1.000` on every workload/variant, but Pressure p95 worst gap rose
   `375.5 -> 1053.8 ms`; a trace attributed `3260.4 ms` guard time to nine
   tier-3 steps. M6 is expected to reduce repeated/long rebuilds; predicted
   worst gap is roughly `330–500 ms`, unverified until participant rerun on T4.
   - Verify locally: `python -m pytest -q tests/test_repo_layout.py` passes;
     `python -m pytest -q --collect-only | tail -1` reports 496 tests collected,
     and the full suite reports `491 passed, 5 skipped`.
   - T4 verification: rerun `python -m benchmark.run_colab_all --all` on T4;
     compare exactness, Pressure p95 worst gap, `guard_tier3_forwards`,
     `guard_tier3_total`, `exact_sticky_requests`, per-step `d`, and
     `step_wall_ms`. Every T4 gate not measured in that rerun remains **not
     verified**.

M6 exit status: implementation and documentation complete; the participant T4
rerun and all unmeasured T4 acceptance gates remain **not verified**.

---
