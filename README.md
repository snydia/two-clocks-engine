# Drafts on Two Clocks · Participant kit

Start with the [participant problem statement](problem-statement.pdf) and the [scoring rules](evaluation.pdf). The [public workload](public-workloads.json) defines the prompts and arrivals. The [Colab notebook](colab.ipynb) prepares tokenized inputs and checks the T4 setup. Start your adapter from [submission.py](submission.py) and check the worked [synthetic token example](adapter-canary.json).

## Prepare the public inputs

Tokenization needs only a CPU. Run these commands from the extracted kit, or use the notebook.

```bash
python -m pip install -r benchmark/requirements.txt
python benchmark/prepare_inputs.py --out public-inputs.json
```

For GPU experiments, select one hosted Colab NVIDIA T4 and run:

```bash
python benchmark/setup_t4.py
```

This script removes Colab’s potentially incompatible TorchAudio package (not required for text inference), installs the pinned requirements including TorchVision, and verifies the Qwen2 import and a CUDA tensor operation. The Colab notebook runs the same setup script. If the check fails, stop before collecting GPU timings. Implement your own target-only baseline and practice replay around the published driver contract. Choose the internal layout and tools for your engine.

## Install

Colab T4 (the only scored environment):

```bash
python benchmark/setup_t4.py
```

CPU (input preparation, tests and the smoke paths):

```bash
python -m pip install -r requirements-dev-cpu.txt
```

## Reproduce results/practice.json

One command runs the whole T4 pipeline: environment check, input preparation,
row-invariance probe, margin calibration, the practice experiment, strict
validation and the extra ablations.

```bash
python -m benchmark.run_colab_all --all
```

The measured practice command on its own is:

```bash
python benchmark/run_practice.py --out results/practice.json
```

## Validate

```bash
python benchmark/validate_results.py results/practice.json --require-t4 --summary
```

This checks the schema, exactness against the baseline and oracle, the 90 s
deadline and both latency guards, then prints the metrics table and an estimate
of the numerical score out of 70.

## Live technical check

```bash
python benchmark/live_check.py
python benchmark/live_check.py --smoke-cpu
```

The first command runs the fixed public-derived mini-trace on the T4; the second
runs the same composition on TinyQwen without CUDA, network or the tokenizer.

## Tests

```bash
pytest -q
```

The suite is CPU-only; CUDA-marked tests are skipped when no T4 is present.

## Design entry points

- [`submission.py`](submission.py) — the judge adapter; exports `make_engine(context, variant)`.
- [`two_clocks/`](two_clocks) — engine, guard, KV pool, prefix trie, scheduler and telemetry.
- [`benchmark/`](benchmark) — replay driver, metrics, practice runner, validator and T4 runners.
- [`doc/DESIGN.md`](doc/DESIGN.md) — architecture, exactness argument, trade-offs and measurement plan.

## Evaluation scope

The supplied pair is for practice. Official judging uses four private traces per benchmark family, with varied valid inputs and arrivals, with a scoring split of 70 numerical / 20 report / 10 live points. Read the evaluation envelope in the problem statement and aggregation rules in the scoring document. You do not need private fixtures to prepare a valid submission.

## Submit

Make your repository public before the submission deadline. Provide the GitHub URL and commit SHA as described in the event announcement. Include the hand-typed `report.pdf`, your raw `results/practice.json` measured on a Colab T4, and a documented command to rerun the experiment.

## References

- [Google Colab availability and usage limits](https://research.google.com/colaboratory/faq.html)
- [Pinned Qwen2.5-1.5B target](https://huggingface.co/Qwen/Qwen2.5-1.5B/tree/8faed761d45a263340a0528343f099c05c9a4323)
- [Pinned Qwen2.5-0.5B optional draft](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987)
