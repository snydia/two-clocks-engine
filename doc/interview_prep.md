# Live walkthrough

Use the seven beats in order. Each beat takes about 40 seconds, for 4:40 total;
leave 20 seconds for a final question. M6 is implemented; 496 tests collect
(491 CPU tests and 5 CUDA-gated skips) and the full CPU run reports 491 passed,
5 skipped, zero warnings. The supplied participant T4 run measures M5, not M6,
so M6's expected effect and all unmeasured T4 gates remain unverified. Do not
present the TinyQwen smoke as a T4 latency result.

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
`two_clocks/engine.py`, `TwoClocksEngine.step`. The default batch width `B` is
the number of live decode rows, and `slot_rows` maps compact batch rows to pool
slots. A live row writes column
`P + c - 1`, has valid length `P + c`, and masks every column at or beyond that
length. Fixed-width idle rows write scratch column 832 and attend column 0.
Compare trace `decode_rows` with the padded width 8, then inspect the per-step
`tier2_total`, `tier3_total`, and `prefill` fields. `tests/test_compact_decode.py`
covers the row-to-slot scatter/gather mapping; the existing TinyQwen batch vs
B=1 max absolute difference was `1.49e-07`.

## Beat 4 — Margin guard and KV drift (2:00–2:40) — Show today

Open `two_clocks/guard.py`, `Guard.resolve_tier2`, and
`two_clocks/margin_table.json`. The calibration ladder starts at 1.15, then
tries 1.5, 2.0 and 4.0 if split B requires it; the first epsilon is 2.3 times
the measured delta maximum, above the 2-times flip bound. Tier 1 accepts a row
when `m1 >= eps1(d)`. Tier 2 runs B=1 from current pool KV. At `d == 0` that
KV is oracle-exact, so identical token, prefix and B=1 call shape make the
tier-2 argmax exact; at `d > 0`, it needs `eps2(d)` or an exact tier-3 rebuild.
By default, one rebuild makes a request sticky exact. The M5 participant T4
sample had
`flips_outside_band_B = 0`; live-check counters were `fallback_rate = 0.219`
(Pressure) / `0.304` (Burst), `guard_tier3_total = 8`, and
`exact_sticky_requests = 4`. The checked-in table is still uncalibrated
(`eps1 = 1.0`); distinguish it from the participant's measured table.

## Beat 5 — Prefill scheduling (2:40–3:20) — Show today

Open `two_clocks/scheduler.py`, `prefill_budget`, plus the three-pass path in
`two_clocks/engine.py`. SRPF uses `remaining_chunks - age_ms / 300`. A tier-3
rebuild or two-or-more tier-2 forwards isolates prefill; the one-skip rescue
prevents recurring tier-2-only skips from starving prefill, but never adds a
chunk to a rebuild step. Show a rebuild step where `prefill == []`, then point
to `tier2_total`/`tier3_total`. The measured T4 Pressure wall was `10.03 s`
over `53` steps, while the gap regression was `885.8 ms` vs `400.0 ms`; the
pending M5 rerun tests whether isolation improves this tail.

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
TTFT and full guard gates are not verified for M6. The supplied participant
T4 run of merged M5 was exact (`1.000` across variants); Burst p95 TTFT was
`7995.9 -> 3393.5 ms`. Pressure p95 TTFT was `11607.9 -> 9669.1 ms` and
makespan `13076.5 -> 10836.6 ms`, but worst gap regressed `375.5 -> 1053.8 ms`
(`3.56/20`, total estimate `53.56`). One trace attributed `3260.4 ms` guard
time to nine tier-3 steps. M6 is intended to reduce that tail; its predicted
Pressure worst gap of roughly `330–500 ms` is **not verified until a participant
reruns on T4**.

# Architecture decision records

These ADRs record implemented choices. The exactness, scheduling and
measurement evidence is CPU evidence unless marked otherwise. The current
margin table is not calibrated for the judged T4.

### ADR 1 — Compact batch decode, not prefill

- **Context:** Decode can share weight reads; prefill call shape must match the oracle.
- **Decision:** Compact the batch to live decode rows (`B = live rows`), map rows to pool slots, and keep one request per prefill forward.
- **Alternatives rejected:** Keep width 8 with idle rows; mix prefill with decode.
- **Consequence:** Compact gathering/scattering avoids idle-row model work; the margin guard handles numerical differences from the active batch shape.
- **Proof:** `two_clocks/kv_pool.py`, `SlotBatchCache.update`; `decode_rows`, `decode_batch_rows_hist`; batch-vs-B=1 max abs difference `1.49e-07` on TinyQwen. The motivating T4 symptom was Pressure p95 gap `885.8 ms` vs `400.0 ms`; counters localize the primary cause to rebuilds, so the compact-width benefit remains a hypothesis.

### ADR 2 — Guard the batch in three tiers

- **Context:** A B=1 retry can still read KV drift written by earlier batched steps.
- **Decision:** Tier 1 margin accept, tier 2 B=1 on current KV, tier 3 exact rebuild; M6 defaults to sticky exact after one rebuild.
- **Alternatives rejected:** A single B=1 retry; always decode every request B=1.
- **Consequence:** Tier 2 is provably exact at `d == 0`; at `d > 0` use epsilon or rebuild.
- **Proof:** `two_clocks/guard.py`, `Guard.resolve_tier2`/`resolve_tier3`; `guard_rows_checked`, `fallback_rate`, `guard_tier3_total`, `guard_tier3_forwards`, `flips_outside_band`. The participant T4 sample reported `guard_tier3_total = 8`; full T4 gates remain unverified.

### ADR 3 — Schedule exact prefill with SRPF and aging

- **Context:** Long prompts can delay short prompts, but more work in a busy step can widen stream gaps.
- **Decision:** `remaining_chunks - age_ms / 300`, with prefill isolated on tier-3 rebuilds and two-or-more tier-2 rows; one-skip rescue prevents starvation.
- **Alternatives rejected:** FIFO-only prefill selection; two chunks on every busy step.
- **Consequence:** Three commit passes finish tier-1/tier-2 rows before rebuilds; a rebuild step has `prefill == []`, and the skip rescue never overrides it.
- **Proof:** `two_clocks/scheduler.py`, `prefill_budget`; step trace `tier2_total`, `tier3_total`, `prefill`; participant T4 Pressure wall `10.03 s` across `53` steps and p95 gap `885.8 ms` vs `400.0 ms` motivated the change.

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

### ADR 10 — Three-pass decode commits

- **Context:** Guard fallbacks can require extra B=1 work; safe batch rows should commit first.
- **Decision:** Commit tier-1 rows, then resolve and commit accepted tier-2 rows, then rebuild tier-3 rows.
- **Alternatives rejected:** Resolve each row fully before considering the next; run guard rows before safe batch commits.
- **Consequence:** Ready tokens do not wait behind tier-3 rebuild work.
- **Proof:** `two_clocks/engine.py`, decode commit passes; `tier2_total`, `tier3_total`, and `prefill == []` on rebuild steps. The measured T4 Pressure symptom was `885.8 ms` p95 worst gap vs `400.0 ms`, with 8 tier-3 rebuilds.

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

### ADR 14 — Start at 1.15 and climb only on held-out evidence

- **Context:** The participant's T4 calibration at safety `2.0` yielded `eps1 = 0.25–0.406` and the live check still showed `fallback_rate = 0.219` in Pressure and `0.304` in Burst.
- **Decision:** Start at safety `1.15` (`2.3 × delta_max`, above the theoretical `2 × delta_max` flip bound), then climb `1.5 -> 2.0 -> 4.0` only while split B shows an out-of-band flip or a heavy tail. Keep the guard and B-side zero-flip requirement.
- **Alternatives rejected:** Keep `2.0` as the unconditional start, which preserves the higher fallback burden; drop the guard, which would permit unverified batched flips to commit.
- **Consequence:** Lower epsilon is only accepted with held-out evidence; this does not make a calibration sample a guarantee for hidden shapes. The M5 latency effect has not been measured.
- **Proof:** `benchmark/calibrate_margin.py`, `_calibrate_ladder`; `safety_ladder`, `flips_outside_band_B`, and `fallback_rate`. The measured sample covered `20,227` positions with zero B flips.

### ADR 15 — M5 sticky threshold (superseded by M6)

- **Context:** T4 Pressure had `guard_tier3_total = 8`, `exact_sticky_requests = 4`, and a p95 worst gap of `885.8 ms` versus `400.0 ms` baseline.
- **Decision:** M5 allowed two rebuilds before sticky exact. M6 supersedes this with a default transition after the first rebuild.
- **Alternatives rejected:** Keep the M5 threshold, which permits another expensive rebuild; make requests sticky at admission, which sacrifices batching without evidence.
- **Consequence:** M6 trades earlier B=1 decoding for fewer repeat rebuild stalls; sticky mode remains exact and persistent.
- **Proof:** `two_clocks/guard.py`, `_tier3`; `tier3_count`, `exact_sticky_requests`, and `guard_tier3_total`. The M5 measurements motivate this; the M6 T4 gap is not measured.

### ADR 16 — Three-pass commits and prefill isolation

- **Context:** The T4 live check spent `10.03 s` over `53` Pressure steps and recorded 8 tier-3 rebuilds; the workload's p95 worst gap regressed to `885.8 ms` from `400.0 ms`.
- **Decision:** Commit tier-1 rows, then all accepted tier-2 rows, then run tier-3 rebuilds. Isolate prefill on a rebuild step and whenever at least two tier-2 forwards ran; retain the one-skip anti-starvation rescue only on a non-rebuild step.
- **Alternatives rejected:** Resolve each row fully before moving to the next, allowing early rebuilds to delay later ready rows; always run prefill, allowing chunk work to extend rebuild steps.
- **Consequence:** Ready tier-1/tier-2 tokens are emitted before rebuilds, and any rebuild step records `prefill == []`; repeated tier-2 skips cannot starve prefill.
- **Proof:** `two_clocks/engine.py`, commit passes and prefill budget; `two_clocks/scheduler.py`, `prefill_budget`; step fields `tier2_total`, `tier3_total`, `prefill`, and `step_wall_ms`.

### ADR 17 — Compact active batching with explicit slot ownership

- **Context:** T4 Pressure p95 worst gap was `885.8 ms` versus `400.0 ms` baseline, while makespan was `91.3%` of baseline; the diagnosis localized the main tail cost to tier-3/sticky work, not throughput.
- **Decision:** Use batch width `B = live rows` and map each batch row to its `KVPool` slot. Treat reduced idle-row work as a secondary efficiency hypothesis, not as the proven cause of the gap.
- **Alternatives rejected:** Keep width 8 and do model work for idle rows; decode every request at B=1 and give up shared weight reads.
- **Consequence:** KV writes scatter to the correct slot and reads gather in batch order; margins still guard every batched candidate, and the compact path does not claim a measured T4 speedup.
- **Proof:** `two_clocks/kv_pool.py`, `SlotDecodeLayer.update`; `decode_rows` versus padded width 8, `decode_batch_rows_hist`, and exact-token parity in `tests/test_compact_decode.py`.

### ADR 18 — Demote to sticky exact after one rebuild

- **Context:** In the 2026-12-08 participant T4 run on merged M5, nine tier-3 steps used `3260.4 ms` of guard time; one request rebuilt at `d=6` and again at `d=17` under the prior threshold. The six slowest steps blocked every row in their step.
- **Decision:** Default `tier3_sticky_after=1` in both `EngineConfig` and `Guard`, so the first rebuild transitions the request to persistent exact decoding.
- **Alternatives rejected:** Keep the old multi-rebuild threshold, which permits another expensive rebuild; make all requests sticky at admission, which loses batching without evidence.
- **Consequence:** Fewer repeat rebuilds are expected, at the cost of less batching after a single drift event. Exactness is unchanged. The latency/gap effect is a hypothesis.
- **Proof:** `two_clocks/config.py`, `two_clocks/guard.py`; `tier3_count`, `exact_sticky_requests`, `guard_tier3_total`, `guard_tier3_forwards`, and per-step `step_wall_ms`. M6 T4 effect is unverified.

### ADR 19 — Force exact replay at the drift cap

- **Context:** The same trace showed replay cost rising with drift: about `55 ms` per position; `d=4` cost `290.1 ms`, `d=8` cost `351.6 ms`, and `d=17` cost `923.9 ms`.
- **Decision:** Default `tier3_replay_cap=4`; at `d >= 4`, skip both tier 1 and tier 2 and route directly to exact tier 3. `0` disables the cap.
- **Alternatives rejected:** Leave replay distance unbounded, which allows stalls to grow; choose a smaller cap, which risks replacing ordinary tier-2 work with more full rebuilds.
- **Consequence:** One stall is expected to stop growing past the configured threshold before exact repair; exact replay remains the authority. The cap's latency effect is a hypothesis.
- **Proof:** `two_clocks/engine.py`, pass 1 and pass 2a; per-step `d`, `tier2_total`, `tier3_total`, `guard_tier3_forwards`, and `step_wall_ms`. The participant must rerun on T4 to verify the effect.

## Milestone 6 — 60-second walkthrough and live-check prompts

Walkthrough: “The M5 T4 trace was exact, but Pressure p95 worst gap rose from
`375.5` to `1053.8 ms`. Nine tier-3 rebuild steps consumed `3260.4 ms` of guard
time, and one request rebuilt at `d=6` and `d=17`. M6 makes two targeted
changes: it demotes a request to sticky exact after one rebuild, and routes
`d >= 4` past tier 1 and tier 2 directly to exact replay. The cache and
oracle-exact rebuild authority do not change. This should reduce repeat and
long replay stalls; the predicted Pressure p95 worst gap is roughly
`330–500 ms`, but that is a hypothesis, not a measurement. It is unverified
until the participant reruns on T4. I would show the exact per-step timestamps
and counters from that fresh run before claiming an effect.”

Live-check code walkthrough questions (use a fresh participant T4 trace; do not
invent an M6 outcome):

1. **Sticky transition:** Show `Guard._tier3` and the `tier3_sticky_after=1`
   config path. Which request's first tier-3 rebuild timestamp is followed by
   its `exact_sticky_requests` increment, and what later `tier3_total` proves
   it did not rebuild again?
2. **Replay cap:** Show `engine.py` pass 1 and pass 2a. Which step first has
   `d >= 4`, and do that step's `tier2_total`, `tier3_total`, and
   `guard_tier3_forwards` prove the row went directly to tier 3? Quote its
   timestamp and `step_wall_ms` from the trace.
3. **Tail effect:** Show a pressure stream's commit timestamps alongside the
   rebuild step's `step_wall_ms` and `guard_tier3_forwards`. What exact
   timestamp and `req_max_gap_engine_ms` establish the gap, and how do
   `exact_sticky_requests` and `tier3_total` explain the scheduler/cache
   decision's effect without confusing M5 measurements with M6 results?

# 5-minute live technical check walkthrough

This is a screen-share script, not an official-suite result claim. Run it with
the judges from the repository root and a ready Colab T4 runtime. The full
under-5-minute gate remains unverified. If CUDA/T4 is
unavailable, use the CPU-only fallback and explicitly label its evidence as a
TinyQwen smoke rather than a T4 measurement.

| Time | Participant action and words | What judges should see |
| --- | --- | --- |
| 0:00–0:20 | Start `python benchmark/live_check.py --out results/mini_trace.json`. If no T4 is available, instead run `python benchmark/live_check.py --smoke-cpu --out /var/tmp/mini_trace_cpu.json` and state that it is not T4 evidence. | The fixed mini-trace command; the fallback runs synthetic TinyQwen inputs and does not use CUDA/tokenizer/network. |
| 0:20–1:50 | When the run prints, show the burst and pressure per-request table. Point to `scheduled_ms`, `first_commit`, `ttft_ms`, `max_gap_ms`, token count and `exact`. | One row per request, with `exact: yes` for every selected request. Do not call the mini-trace a hidden-suite latency score. |
| 1:50–2:35 | Show the commit timeline for each request and identify the first fourth-token commit of a steady stream as the Pressure trigger; point out the long prompts scheduled at trigger + 0 ms. | Timestamped commits and release behavior in the trace; `benchmark/replay.py` defines the trigger rule. |
| 2:35–3:35 | Open `two_clocks/engine.py` at compact decode. Explain `B = live rows`, how `slot_rows` maps batch rows to pool slots, and how the engine commits tier 1, then tier 2, then tier 3. | Compare per-step `decode_rows` with padded width 8. Point to `tier2_total` and `tier3_total`; `decode_batch_rows_hist` and `decode_forwards_per_step` summarize row/forward counts. |
| 3:35–4:35 | Open `two_clocks/guard.py` and `two_clocks/scheduler.py`. Show a step with a tier-3 rebuild and verify its `prefill == []`; explain the one-skip rescue does not override rebuild isolation. | Show trace `tier2_total`, `tier3_total`, `prefill`; then show `fallback_rate`, `guard_tier3_total`, and `exact_sticky_requests` in the counters. The measured T4 sample had fallback rates 0.219/0.304, 8 tier-3 rebuilds and 4 sticky requests. |
| 4:35–5:00 | Close on the final exactness line and say what the evidence establishes: selected requests match the independent oracle; measured latency only applies to this trace and runtime. | `all requests exact: yes`, saved `exact: true`, and wall time. On CPU fallback, explicitly say the score is not reported and T4 gates remain unverified. |

The code decisions to walk through are compact decode in
`two_clocks/engine.py` and guard/scheduler ordering in `two_clocks/guard.py`
and `two_clocks/scheduler.py`. Show `decode_rows` vs width 8, the
`tier2_total`/`tier3_total` and `prefill == []` per-step trace fields, and the
aggregate `exact_sticky_requests`, `guard_tier3_total`, and `fallback_rate`.
`prefix_saved_tokens`/`prefix_full_hits` remain useful if asked about prefix
reuse.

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
Open `tests/test_cuda_gated.py` and `tests/conftest.py`; the suite collects 496
tests (`491` CPU tests and `5` CUDA-gated skips). The full run reports 491
passes and zero failures; the two tier-ordering fixtures set
`tier3_replay_cap=0` because they measure the plain tier-1/tier-2/tier-3
timeline, and the cap has its own test. Collection and CPU passes do not verify
T4 row invariance or the M6 T4 rerun.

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

### 21. Why is 1.15 safe when the theoretical bound is `2 × delta_max`?

The threshold is `2 × 1.15 × delta_max = 2.3 × delta_max`, still above the
`2 × delta_max` flip bound if the measured delta maximum covers the run. The
factor is an empirical calibration choice, not a distribution-free guarantee;
the held-out B split must have zero flips outside the band, otherwise the
ladder climbs. Open `benchmark/calibrate_margin.py`; show
`flips_outside_band_B = 0` on the measured 20,227-position sample and the
recorded `safety_ladder`.

### 22. What stops a rebuild from blocking other streams?

The engine commits all tier-1 rows, then all accepted tier-2 rows, before it
starts any tier-3 rebuild, and suppresses prefill on a tier-3 step. Open
`two_clocks/engine.py` and `two_clocks/scheduler.py`; show a trace step with
`tier3_total > 0` and `prefill == []`, plus `tier2_total`/`tier3_total` and
`step_wall_ms`. The observed T4 symptom was 8 tier-3 rebuilds and an
885.8 ms Pressure p95 gap, versus 400.0 ms baseline.

### 23. Why does compact batching not break exactness?

Each compact row maps to its original pool slot through `slot_rows`; `write_cols`
and the logits-to-request reference use batch order, while KV scatters/gathers
through that map. Every batched candidate still needs the margin guard; tier 2
and tier 3 remain oracle-shaped. Open `two_clocks/kv_pool.py` and
`two_clocks/engine.py`; point to `decode_rows`, the per-step exact emits, and
`exact_fraction = 1.000` in the participant T4 sample. M6 has not been run on
T4; its rerun and all unmeasured T4 gates remain not verified.

### 24. What would make you revert the 1.15 margin?

Any B-side flip outside the band, heavy held-out tail, exact-token mismatch,
or failed T4 guard would make the 1.15 rung unacceptable: climb to the next
safe rung, or restore the conservative `2.0` start / exact-decode Plan B if
the ladder fails. Open `benchmark/calibrate_margin.py` and
`two_clocks/guard.py`; inspect `flips_outside_band_B`, `safety_ladder`,
`flips_outside_band`, `fallback_rate`, and `exact_fraction`. The calibrated
sample's zero flips alone do not prevent a revert if new evidence fails.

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
