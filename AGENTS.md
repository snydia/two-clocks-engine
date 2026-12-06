# Repository instructions

This repository is the `snydia/two-clocks-engine` submission for the AI Inference
Systems Challenge, Track 2: **"Drafts on Two Clocks"**.

## Non-negotiable rules

- **Never create, edit, draft, or rewrite `report.pdf`.** The participant must
  hand-type the report. Do not generate report prose that is meant to be pasted
  into the PDF.
- Keep every agent-generated document inside `doc/`:
  `doc/DESIGN.md`, `doc/roadmap.md`, and `doc/interview_prep.md`. Do not add
  other prose documents at the repository root.
- Do not edit or delete files that the starter kit supplies (`README.md`,
  `submission.py`, `adapter-canary.json`, `public-workloads.json`,
  `problem-statement.*`, `evaluation.*`, `colab.ipynb`, `benchmark/`) unless the
  current milestone explicitly requires the change.
- Work one milestone at a time from `doc/roadmap.md`. Stop after each milestone
  and open a pull request.

## Target runtime

- One Google Colab NVIDIA T4 GPU. The judge rejects other GPU models.
- `torch==2.12.0+cu126`, `torchvision==0.27.0+cu126`,
  `transformers==5.15.1`.
- Target model: `Qwen/Qwen2.5-1.5B`, FP16, revision
  `8faed761d45a263340a0528343f099c05c9a4323`. The weights are fixed.
- Optional draft model: `Qwen/Qwen2.5-0.5B`, revision
  `060db6499f32faf8b98477b0a26969ef7d8b9987`, on the same GPU.
- Use PyTorch scaled dot-product attention. Do not change the checkpoint or the
  precision between practice code and the judged adapter.

## Adapter contract

`submission.py` must export:

```python
def make_engine(context, variant: Literal["optimized", "ablation"]) -> Engine
```

Requirements:

- `make_engine` returns a fresh object with `step(arrivals, emit) -> None`.
  `arrivals` may be empty.
- Support both the `"optimized"` and the `"ablation"` variant.
- Call `emit(str_request_id, int_token_id)` synchronously inside `step`, as soon
  as a committed token is host-ready. Use a Python `int` for the token ID.
- Emit at most 8 commits per request per `step` call.
- Each request emits exactly `output_tokens` tokens, in the range 1 to 64. EOS
  is an ordinary token: it does not end the request.
- The full output must equal the single-request oracle output. Equal per-position
  target argmax, and the **lowest token ID wins a tie**.
- Verify each draft proposal before you emit the token.
- Start every `make_engine()` call with fresh KV state and a fresh prefix cache.
  Prefix reuse is allowed only for inputs already seen in the current replay.
- Never infer cohort membership, future inputs, or fixture identity from
  `request_id` or from arrival patterns. Scheduling from the arrived request
  length, observed queue state, and cache state is allowed.
- Never buffer ready output to manipulate timing.

## Official evaluation envelope

| Property | Bound |
| --- | --- |
| Requests per trace | Burst 1-24; Pressure 5-24, including four designated steady streams |
| Prompt length | 1-768 target-tokenizer IDs |
| Output budget | 1-64 tokens; steady streams 12-64 |
| Release offsets | Integer 0-5000 ms; simultaneous and irregular arrivals |
| Active requests | At most 8; queue the excess |
| Replay deadline | 90 s from replay start, including release waits |
| Pressure trigger | Four steady streams at time zero; the first fourth-token commit triggers the delayed requests, with at least one at offset zero |
| Prompt content | Valid token IDs, repeated prompts, shared prefixes, near matches, non-aligned lengths |

Guards:

- Burst: median makespan at most 125% of the baseline median makespan.
- Pressure: median p95 TTFT and median makespan each at most 125% of the baseline
  values.
- A trace is latency-eligible only when all requests are exact in all three
  optimized runs.

## Judged repository paths

Keep these paths in the judged commit:

```text
README.md               install, run and design entry points; one reproduction command
submission.py           benchmark adapter that exports make_engine
requirements.txt        additional installable dependencies
report.pdf              hand-typed project report (human-written, never agent-written)
results/practice.json   raw output from the public practice command, measured on a Colab T4
```

## Quality gates

- Run `pytest` before each commit. The run must exit 0 with zero warnings.
- Keep CPU tests independent of GPU hardware. Gate every CUDA-only test.
- Report measurements only from a Colab T4. Mark CPU-only or unverified results
  as not verified.
