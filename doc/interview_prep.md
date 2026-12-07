# Live walkthrough

Use the seven beats in order. Each beat takes about 40 seconds, for 4:40 total;
leave 20 seconds for a final question. Milestone 3 is implemented and verified
on CPU, and the M4 tools are implemented. T4 calibration and performance gates
are not verified. Do not present the TinyQwen smoke as a T4 latency result.

## Beat 1 — Problem and the two clocks (0:00–0:40) — Show today

Open `two_clocks/baseline.py`, `BaselineEngine.step`, and
`benchmark/replay.py`, `run_replay`. The reference engine admits FIFO up to
eight active requests, decodes existing streams, and then runs one 128-token
prefill chunk. `benchmark/metrics.py` calculates TTFT and inter-token gaps.
These are the two clocks: time to first token and the gap between tokens in an
active stream. In telemetry, quote `req_ttft_engine_ms` and
`req_max_gap_engine_ms`; the public metric remains the replay driver's commit
timestamps.

## Beat 2 — Exactness constraint (0:40–1:20) — Show today

Open `two_clocks/exact_call.py`, `oracle_forward`, and `two_clocks/greedy.py`,
`argmax_lowest`. Oracle-shaped B=1 calls and prefill preserve the 128-token
chunk grid; the lowest ID wins ties and EOS is an ordinary token.
`tests/test_oracle.py` and `tests/test_engine_exactness_cpu.py` cover this
contract. On TinyQwen fp32, batched-vs-B=1 `oracle_forward` measured max abs
logit difference `1.49e-07`; the full CPU smoke reports `exact = 1.000` on all
six workload/variant rows. These CPU numbers do not verify T4 behavior.

## Beat 3 — Batched-decode path (1:20–2:00) — Show today

Open `two_clocks/kv_pool.py`, `build_decode_inputs` and `SlotBatchCache`, then
`two_clocks/engine.py`, `TwoClocksEngine.step`. A live row writes column
`P + c - 1`, has valid length `P + c`, and masks every column at or beyond that
length. Idle rows write scratch column 832 and attend column 0. Each step uses
one fixed-width-eight decode forward; the engine commits safe rows in a first
pass, then handles guard rows in a second pass. Quote `decode_forwards_per_step`
and `decode_batch_rows_hist`. `tests/test_kv_pool.py` compares the batch to B=1;
TinyQwen's measured max abs difference was `1.49e-07`.

## Beat 4 — Margin guard and KV drift (2:00–2:40) — Show today

Open `two_clocks/guard.py`, `Guard.resolve`, and `two_clocks/margin_table.json`.
Tier 1 accepts a row when `m1 >= eps1(d)`. Tier 2 rebuilds B=1 from current
pool KV. At `d == 0` that KV is oracle-exact, so identical token, prefix and
B=1 call shape make the tier-2 argmax exact; at `d > 0`, it needs `eps2(d)` or
an exact tier-3 rebuild. Two rebuilds make a request sticky exact. The current
table is uncalibrated (`eps1 = 1.0`); quote `fallback_rate` and
`guard_tier3_total`, not a T4 safety claim. A paranoid drifting trace measured
`flips_outside_band = 0` and five tier-2 rows. T4 calibration remains to be
run.

## Beat 5 — Prefill scheduling (2:40–3:20) — Show today

Open `two_clocks/scheduler.py`, `PrefillScheduler.pick` and `prefill_budget`,
plus `two_clocks/engine.py`. SRPF uses
`remaining_chunks - age_ms / 300`; the budget is computed from the number of
requests still in `Phase.DECODE` after decode, whether fallback ran, and whether
the prior budget was skipped. A busy step generally admits one chunk; a
fallback can suppress it, with the skip streak bounded. Idle steps may process
two chunks. Quote `prefill_chunks_per_step_hist`, `prefill_chunk_tokens_hist`,
and the measured `max_queue_len = 16` on the designed trace.

## Beat 6 — Prefix reuse (3:20–4:00) — Show today

Open `two_clocks/prefix_cache.py`, `TrieNode` and `PrefixTrie.match`, then the
admission path in `two_clocks/engine.py`. Keys are exact chunk tuples, and each
chunk node stores the argmax after that chunk as `first_token`; a matching
interior boundary can therefore supply a full-hit first token without
recomputing the final chunk. Only prompt KV is shared. On the public-shaped
burst workload, `prefix_hit_chunks = 8`, `prefix_saved_tokens = 1024`, and
`prefix_full_hits = 4`; all 288 emitted tokens matched the single-request
oracle. On a separate designed 24-request trace, full hits were 2. Read
`prefix_saved_tokens` and `prefix_full_hits` from `two_clocks/telemetry.py`'s
snapshot.

## Beat 7 — Results and ablation (4:00–4:40) — CPU smoke today; T4 not verified

Open `benchmark/run_practice.py` and `two_clocks/config.py`. CPU smoke gives
`exact = 1.000` for all six burst/pressure × baseline/optimized/ablation rows.
On TinyQwen, `fallback_rate = 1.0` because margins around 0.35–0.40 are below
the uncalibrated `eps1 = 1.0`; optimized is consequently slower than baseline.
That is an intentionally conservative tiny-model artifact, not a T4 latency
claim. The 24-request, 768-token-prompt, 64-output smoke took 3.76 s optimized
and 2.22 s ablation on CPU. T4 row-invariance, calibrated epsilons, latency,
TTFT and guard gates are not verified. Run the documented probes on Colab T4
before making GPU claims.

# Architecture decision records

These ADRs record implemented choices. The exactness, scheduling and
measurement evidence is CPU evidence unless marked otherwise. The current
margin table is not calibrated for the judged T4.

### ADR 1 — Batch decode, not prefill

- **Context:** Decode can share weight reads; prefill call shape must match the oracle.
- **Decision:** One fixed-width-eight batch for decode, one request per prefill forward.
- **Alternatives rejected:** Mix prefill with decode; compact to only live rows.
- **Consequence:** A fixed shape simplifies the batch; the margin guard handles numerical differences.
- **Proof:** `two_clocks/kv_pool.py`, `SlotBatchCache.update`; `decode_forwards_per_step`, `decode_batch_rows_hist`; batch-vs-B=1 max abs difference `1.49e-07` on TinyQwen.

### ADR 2 — Guard the batch in three tiers

- **Context:** A B=1 retry can still read KV drift written by earlier batched steps.
- **Decision:** Tier 1 margin accept, tier 2 B=1 on current KV, tier 3 exact rebuild; sticky exact after two rebuilds.
- **Alternatives rejected:** A single B=1 retry; always decode every request B=1.
- **Consequence:** Tier 2 is provably exact at `d == 0`; at `d > 0` use epsilon or rebuild.
- **Proof:** `two_clocks/guard.py`, `Guard.resolve`; `guard_rows_checked`, `fallback_rate`, `guard_tier3_total`, `guard_tier3_forwards`, `flips_outside_band`. Margin table remains uncalibrated.

### ADR 3 — Schedule exact prefill with SRPF and aging

- **Context:** Long prompts can delay short prompts, but more work in a busy step can widen stream gaps.
- **Decision:** `remaining_chunks - age_ms / 300`, with budget from `prefill_budget(n_decoders, fallback_ran, skipped_last)`.
- **Alternatives rejected:** FIFO-only prefill selection; two chunks on every busy step.
- **Consequence:** Decode passes run before the prefill budget; a fallback can suppress a chunk and a skipped budget cannot recur indefinitely.
- **Proof:** `two_clocks/scheduler.py`; `prefill_chunks_per_step_hist`, `prefill_chunk_tokens_hist`, `max_queue_len`, `test_scheduler.py`.

### ADR 4 — Key prefix cache by exact chunk tuples

- **Context:** Reused KV is exact only when prior chunks, tokens, offset and chunk shape agree.
- **Decision:** A chunk-aligned trie uses full token tuples and stores `first_token` at every chunk node.
- **Alternatives rejected:** Token-level partial-prefix reuse; hash-only keys.
- **Consequence:** Equal interior boundaries can yield a full hit and its next token; decode KV is never shared.
- **Proof:** `two_clocks/prefix_cache.py`; `prefix_hit_chunks = 8`, `prefix_saved_tokens = 1024`, `prefix_full_hits = 4` on public-shaped burst; `test_prefix_cache.py`.

### ADR 5 — Do not speculate in the judged path

- **Context:** Draft weights consume memory and multi-token verification changes call shape.
- **Decision:** Target-only greedy decoding; keep speculation out of the judged path.
- **Alternatives rejected:** Load Qwen2.5-0.5B as a draft; prompt-lookup verification.
- **Consequence:** No extra model load or verification shape; no speculative speedup claim.
- **Proof:** `two_clocks/engine.py`; `decode_forwards_per_step`, `exact_fraction = 1.000` on CPU smoke.

### ADR 6 — Bound each step

- **Context:** Arrivals that become due during a long step wait until its return.
- **Decision:** One decode iteration and a bounded prefill budget; idle prefill respects the configured quantum and completion conditions.
- **Alternatives rejected:** Drain all work until idle; perform only one total forward per step.
- **Consequence:** The driver receives calls between bounded scheduler iterations; active model work can exceed the idle time target.
- **Proof:** `two_clocks/engine.py`; `step_wall_ms`, `prefill_chunks_per_step_hist`, 90-second replay deadline check.

### ADR 7 — Ablate batched decode

- **Context:** The experiment needs a controlled comparison of the main mechanism and exactness risk.
- **Decision:** `batched_decode = False` for judged ablation; keep other policies fixed.
- **Alternatives rejected:** Disable prefix reuse; replace SRPF with FIFO as the judged ablation.
- **Consequence:** The comparison isolates decode batching; it does not isolate prefix or scheduler gains.
- **Proof:** `two_clocks/config.py`; `exact_fraction = 1.000` on all six CPU-smoke rows.

### ADR 8 — Keep the oracle's 128-token prefill chunk

- **Context:** Changing chunk shape can change exact outputs.
- **Decision:** Keep the fixed 128-token grid and adapt scheduling, not model-call shape.
- **Alternatives rejected:** Change chunk size to improve TTFT; batch prompt chunks across requests.
- **Consequence:** Prefill stays oracle-shaped.
- **Proof:** `two_clocks/exact_call.py`; `prefill_chunk_tokens_hist`, `test_engine_exactness_cpu.py`.

### ADR 9 — Use one oracle-shaped forward for exact paths

- **Context:** Baseline, oracle and exact fallback need the same cache and call contract.
- **Decision:** Share `oracle_forward` and use explicit lowest-ID argmax tie-breaking.
- **Alternatives rejected:** Separate baseline forward code; untied `torch.argmax`.
- **Consequence:** Cache handling and tie behavior have one implementation.
- **Proof:** `two_clocks/exact_call.py`, `two_clocks/greedy.py`; `exact_fraction = 1.000`, `tests/test_oracle.py`, `tests/test_greedy.py`.

### ADR 10 — Two-pass decode commits

- **Context:** Guard fallbacks can require extra B=1 work; safe batch rows should commit first.
- **Decision:** First pass commits every tier-1 row in slot order; second pass resolves the remaining rows in slot order.
- **Alternatives rejected:** Resolve each row fully before considering the next; run guard rows before safe batch commits.
- **Consequence:** Commit ordering is explicit and matches the design's batch-then-fallback phases.
- **Proof:** `two_clocks/engine.py`, decode commit passes; `max_commits_per_request_per_step = 2` on the designed trace; `tests/test_engine_ordering.py`.

### ADR 11 — Flush trace only at replay completion

- **Context:** Writing JSONL during a timed step adds I/O; a replay may pause at a mid-run idle boundary.
- **Decision:** Buffer step rows, flush after the last admitted request finishes and the queue is empty, or on explicit `telemetry_snapshot()`.
- **Alternatives rejected:** Flush every step; flush at any idle boundary.
- **Consequence:** No mid-replay idle flush and no trace write in the timed loop.
- **Proof:** `two_clocks/telemetry.py`, `flush_trace`; `steps_total`, buffered trace records, and `tests/test_telemetry.py`.

### ADR 12 — One end-to-end Colab runner

- **Context:** The T4 procedure has environment, input, probe, calibration, practice, validation, ablation and live-check steps whose order matters.
- **Decision:** Use `benchmark/run_colab_all.py` (alias `benchmark/t4_experiment.py`) as one Python pipeline with named steps, fail-fast errors and a `--dry-run` preview.
- **Alternatives rejected:** Manually run notebook cells/commands, which are easy to skip or reorder; use a shell script, which duplicates Python path, argument and result-summary logic.
- **Consequence:** `python -m benchmark.run_colab_all --all` follows one inspectable order; `--dry-run` previews it without touching CUDA or the network.
- **Proof:** `benchmark/run_colab_all.py`, `build_steps` and `run_steps`; the 11 named pipeline steps and each step's exit status identify the performed or failed work. T4 execution remains unverified.

### ADR 13 — Independently validate JSON results

- **Context:** A runner's own printout is not independent evidence that the serialized output is complete, exact or within the evaluation guards.
- **Decision:** `benchmark/validate_results.py` re-derives schema, metrics, parity and guard status from JSON, including optional parity against a separate `--oracle` file; use explicit Python checks rather than a schema-library dependency.
- **Alternatives rejected:** Trust `run_practice.py`'s printed summary, which couples checker and producer; add a schema library, which adds a dependency and still does not implement baseline/oracle parity, replay deadline or 125% latency guards.
- **Consequence:** The validator is a separate post-run gate, and its summary is computed from stored trials. The CPU smoke reports no score and no guard verdict; it remains useful for schema and exactness checks.
- **Proof:** `benchmark/validate_results.py`; `exact_fraction`, 90 s deadline, 125% makespan/TTFT guards, and `--require-t4` environment checks. A real T4 JSON has not yet been validated.

# 5-minute live technical check walkthrough

This is a screen-share script, not a result claim. Run it with the judges from
the repository root and a ready Colab T4 runtime. The T4 runtime and the
under-5-minute completion gate have not yet been verified. If CUDA/T4 is
unavailable, use the CPU-only fallback and explicitly label its evidence as a
TinyQwen smoke rather than a T4 measurement.

| Time | Participant action and words | What judges should see |
| --- | --- | --- |
| 0:00–0:20 | Start `python benchmark/live_check.py --out results/mini_trace.json`. If no T4 is available, instead run `python benchmark/live_check.py --smoke-cpu --out /var/tmp/mini_trace_cpu.json` and state that it is not T4 evidence. | The fixed mini-trace command; the fallback runs synthetic TinyQwen inputs and does not use CUDA/tokenizer/network. |
| 0:20–1:50 | When the run prints, show the burst and pressure per-request table. Point to `scheduled_ms`, `first_commit`, `ttft_ms`, `max_gap_ms`, token count and `exact`. | One row per request, with `exact: yes` for every selected request. Do not call the mini-trace a hidden-suite latency score. |
| 1:50–2:35 | Show the commit timeline for each request and identify the first fourth-token commit of a steady stream as the Pressure trigger; point out the long prompts scheduled at trigger + 0 ms. | Timestamped commits and release behavior in the trace; `benchmark/replay.py` defines the trigger rule. |
| 2:35–3:35 | Open `two_clocks/engine.py` at the batched decode path. Explain that active rows share one width-8 decode forward, then safe rows commit before guarded rows. | Open `results/mini_trace.json`'s `counters` object for `decode_batch_rows_hist` and `prefill_chunk_tokens_hist` (the terminal telemetry list is a subset); `decode_forwards_per_step` records forward count. |
| 3:35–4:35 | Open `two_clocks/guard.py` at `Guard.resolve`, then `two_clocks/margin_table.json`. Explain the `m1 >= eps1(d)` decision, the tier-2 fallback and tier-3 rebuild; state whether the checked-in table is calibrated. | `fallback_rate` and `guard_tier3_total` quantify guarded work/rebuilds; `prefix_saved_tokens` (or `prefix_full_hits`) can show the repeated-prompt cache effect. The current T4 calibration is not verified. |
| 4:35–5:00 | Close on the final exactness line and say what the evidence establishes: selected requests match the independent oracle; measured latency only applies to this trace and runtime. | `all requests exact: yes`, saved `exact: true`, and wall time. On CPU fallback, explicitly say the score is not reported and T4 gates remain unverified. |

The two code decisions to walk through are batched decode in
`two_clocks/engine.py` and margin-based fallback in `two_clocks/guard.py` with
the table in `two_clocks/margin_table.json`. The counters for the first are
`decode_batch_rows_hist` and `decode_forwards_per_step`; for the second they
are `fallback_rate` and `guard_tier3_total`. `prefix_saved_tokens`/
`prefix_full_hits` and `prefill_chunk_tokens_hist` are useful additional
evidence if a judge asks about prefix reuse or prefill scheduling.

# Likely judge questions

### 1. Why is a batched forward not bit-exact?

Batch rows, mask shape and kernel reduction order can change last-bit logits.
Open `two_clocks/kv_pool.py`, `SlotBatchCache.update`; TinyQwen's measured
batch-vs-B=1 max abs difference is `1.49e-07`, and
`decode_batch_rows_hist` records live rows. This CPU figure does not establish
T4 invariance.

### 2. Why is tier 2 exact at `d == 0`, but not necessarily when `d > 0`?

At zero drift, the reconstructed cache contains exactly the oracle prefix and
B=1 receives the same token and call shape. At positive drift it reads a
possibly different cache. Open `two_clocks/guard.py`, `Guard.resolve`; quote
`guard_tier2_total` and `guard_tier3_total`.

### 3. Why not use one B=1 retry for every uncertain batch row?

A B=1 retry does not repair old KV drift; tier 3 rebuilds exact history from
`exact_len`. Open `two_clocks/guard.py`; `guard_tier3_forwards` counts the cost,
and `exact_sticky_requests` counts requests that stop rebuilding.

### 4. Why is `fallback_rate` 1.0 on TinyQwen?

The current uncalibrated table uses `eps1 = 1.0`, while TinyQwen margins are
about 0.35–0.40, so every checked row falls back. Open
`two_clocks/margin_table.json` and `two_clocks/telemetry.py`; quote
`fallback_rate = guard_tier2_total / guard_rows_checked` and `margin_hist_by_d`.

### 5. Why is optimized slower than baseline in CPU smoke?

With fallback rate 1.0, the optimized path pays batch plus B=1 guard work, and
the tiny CPU model does not model T4 weight-read savings. Open
`benchmark/run_practice.py` and `two_clocks/engine.py`; quote
`fallback_rate = 1.0` and `exact = 1.000`, and explicitly label it CPU-only.

### 6. What if `eps1` is calibrated too low?

A too-low threshold may accept a row whose batched argmax flipped, violating
exactness. The remedy is not to claim safety: validate held-out calibration
and paranoid flips, or choose exact decode. Open `two_clocks/guard.py` and
`benchmark/calibrate_margin.py`; quote `flips_outside_band` and
`fallback_rate`. T4 calibration and the T4 paranoid gate are not yet verified.

### 7. How does tier 3 preserve oracle tokens?

It starts from an exact prefix and teacher-forces already committed oracle
outputs through each drifted position; the last call provides exact logits.
Open `two_clocks/guard.py`; `guard_tier3_forwards` counts replay work and
`exact_sticky_requests` records sticky transitions.

### 8. How does prefix reuse stay exact, including first-token reuse?

The trie requires equal earlier full chunk tuples at the same offsets, and
stores each node's post-chunk argmax. Open `two_clocks/prefix_cache.py`;
public-shaped burst measured `prefix_hit_chunks = 8`, `prefix_saved_tokens =
1024`, `prefix_full_hits = 4`, and all 288 emitted tokens matched the oracle.

### 9. Why does an interior prefix boundary support a full hit?

Each chunk node has its own `first_token`, so when the requested prompt ends at
that matching node its saved argmax is precisely the first output token. Open
`two_clocks/prefix_cache.py` and `two_clocks/engine.py`; quote
`prefix_full_hits = 4` on public-shaped burst.

### 10. What does the prefill budget depend on?

It uses decoders still in `Phase.DECODE` after decode passes, whether a
fallback ran, and whether the previous budget was skipped. Open
`two_clocks/scheduler.py`; quote `prefill_chunks_per_step_hist` and
`prefill_chunk_tokens_hist`.

### 11. How is the eight-commit cap respected?

A request can receive at most an admission/prefill token and one decode token
in a step; the engine asserts the maximum. Open `two_clocks/engine.py` and
`benchmark/replay.py`; the designed trace measured
`max_commits_per_request_per_step = 2`, below cap 8.

### 12. Why are the public prefix counters sometimes different from the designed trace?

They are different workloads: public-shaped burst has four full hits, while
the designed 24-request trace measured two. Open `two_clocks/telemetry.py` and
`benchmark/synthetic.py`; compare `prefix_full_hits` and
`max_queue_len = 16` for the designed trace.

### 13. What does the 3.76-second smoke prove, and what does it not prove?

It proves the specified envelope completed under the 90-second replay limit on
TinyQwen CPU, not a T4 latency or guard claim. Open `benchmark/run_practice.py`;
quote 3.76 s optimized, 2.22 s ablation and `exact = 1.000`. T4 probes and gates
are not verified.

### 14. Why aren't the five CUDA tests a passing result?

They were skipped because this machine has no GPU; a skip is not GPU evidence.
Open `tests/test_cuda_gated.py` and `tests/conftest.py`; the M3 local result
was `230 passed, 5 skipped` and the current M4 full suite is `430 passed,
5 skipped`, so T4 row invariance and T4 gates remain unverified.

### 15. What is measured for prefix reuse and exactness overall?

On public-shaped burst, 8 chunks and 1,024 tokens were reused with four full
hits; the run emitted 288 oracle-matching tokens. Open
`two_clocks/telemetry.py` and `tests/test_engine_exactness_cpu.py`; quote
`prefix_hit_chunks`, `prefix_saved_tokens`, `prefix_full_hits`, and CPU
`exact = 1.000`.

### 16. Why does the validator skip latency guards for CPU smoke?

CPU TinyQwen does not model T4 GPU timing, so a CPU ratio is not evidence for
the T4 125% latency guards. Schema, deadline and exact-token checks still run;
the summary marks guards not applicable and prints no score. Open
`benchmark/validate_results.py`; look for guard `n/a (CPU smoke)` and the
`environment.gpu == "cpu"` branch.

### 17. How do you prove the ablation changes one mechanism?

The judged `ablation` changes only `batched_decode`; it keeps the workload,
prefill policy and prefix cache fixed. Open `two_clocks/config.py` and
`two_clocks/engine.py`; compare `decode_forwards_per_step` and
`decode_batch_rows_hist` between optimized and ablation, while checking both
`exact_fraction` values.

### 18. How does the runner prove oracle parity?

`run_practice.py --oracle-out` writes oracle-generated token IDs separately,
then the runner passes that file to the independent validator, which compares
full emitted sequences with both the baseline and oracle. Open
`benchmark/run_colab_all.py` and `benchmark/validate_results.py`; the metric is
`exact_fraction = 1.000` with no first-token mismatch.

### 19. What happens if a T4 run fails a guard?

The validator prints a specific 125% makespan or Pressure p95-TTFT error and
returns non-zero; `run_colab_all.py` stops at that named validation step rather
than continuing to extra ablations/summary. Open both files; show the
`optimized.guard` result and the reported baseline-to-optimized metric ratio.

### 20. Why is the live-check trace valid evidence of correctness?

It executes a fresh engine for each selected part and computes expected tokens
independently with the single-request oracle; every full output list is
compared, and an inexact request makes the command fail. Open
`benchmark/live_check.py`; cite the per-request `exact: yes` rows and the final
`all requests exact: yes` metric. It is mini-trace correctness evidence, not a
private-suite or latency-score substitute.

# Questions to ask yourself

- Does T4 calibration support the chosen epsilon across the judged shapes?
  Not yet verified. Run `benchmark/probe_row_invariance.py` and
  `benchmark/calibrate_margin.py`; report `flips_outside_band`, `fallback_rate`
  and the calibrated table only after the Colab T4 run.
- Could tier-3 rebuilds hurt stream gaps? Yes. Open `two_clocks/telemetry.py`;
  compare `guard_tier3_forwards` with `step_wall_ms`.
- Does SRPF guarantee prompt admission? No: slots remain occupied until output
  completion. Open `two_clocks/scheduler.py`; inspect `max_queue_len` and
  `req_ttft_engine_ms`.
- Is the 90-second deadline proven for every valid trace? No. Open
  `benchmark/replay.py`; the timeout is enforced and stress tests exercise
  traces, but this is not a formal runtime bound.
- Are the speedups established on a T4? No. Open `doc/DESIGN.md`, Milestone 3
  verification; the local evidence is CPU-only, and the T4 gates are not
  verified.
