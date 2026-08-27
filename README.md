# AudioProfile — one encoder pass, many answers

A laptop-scale research prototype for **structured audio profiling in real-time voice
agents**: the moment a caller stops speaking, a voice agent needs to know the language,
whether the voice is synthetic, how clean the channel is, and — hardest of all — whether
the caller actually finished or just paused. Running a separate model for each answer
costs a chain of forward passes per turn.

This project tests the alternative: **one frozen speech encoder (WavLM Base+), one shared
forward pass, four lightweight task heads**, returning a single versioned `AudioProfile`
JSON with a confidence and an explicit abstain state per field.

```text
                        ┌─ Language (en/de/fr/it)   ← layer 9
                        ├─ Spoof (bonafide/synth)   ← layer 12
Audio ──► WavLM ────────┼─ Quality (multi-label)    ← layer 3
        ONE FORWARD     └─ Endpoint (finished/…)    ← layer 9
           PASS                    │
                                   ▼
                         AudioProfile JSON ──► FastAPI
```

> **Status: Stage 1 (smoke scale).** The full pipeline — caching, layer probing,
> single-task baselines, multi-task training, negative-transfer analysis, ONNX export
> with equivalence tests, CPU benchmarks, serving — runs end to end. Current metrics
> come from a small synthetic development set built to exercise every code path with
> zero downloads; real-data adapters (FLEURS, ASVspoof 2019 LA) are implemented in
> `scripts/prepare_real_data.py` and full-scale numbers are Stage 2.

## Research questions

- **RQ1** Can one frozen speech encoder support several AudioProfile tasks at once?
- **RQ2** Which encoder layers are most useful for which task? (layer probing)
- **RQ3/RQ4** Do tasks reinforce each other or conflict? (negative transfer)
- **RQ5** How much quality is lost vs independently trained heads?
- **RQ6** How much CPU latency does sharing the encoder save vs N specialist passes?
- **RQ7/RQ8** Does ONNX / INT8 improve CPU latency without unacceptable quality loss?
- **RQ9** Can confidence-based abstention make predictions safer?

## Results (smoke scale — synthetic dev set)

<!-- RESULTS:BEGIN -->
_Populated by the scripts below; see `reports/`._
<!-- RESULTS:END -->

## Reproduce

```powershell
python -m venv venv
venv\Scripts\python -m pip install -e .[dev] --extra-index-url https://download.pytorch.org/whl/cpu

venv\Scripts\python scripts\generate_dev_data.py       # tiny synthetic dev set
venv\Scripts\python scripts\cache_embeddings.py        # frozen encoder runs ONCE
venv\Scripts\python scripts\train_baselines.py         # single-task references
venv\Scripts\python scripts\probe_layers.py            # RQ2: layers 3/6/9/12 per task
venv\Scripts\python scripts\train_multitask.py         # joint training + negative transfer
venv\Scripts\python scripts\export_and_benchmark.py    # ONNX + shared-vs-specialists bench
venv\Scripts\python -m pytest                          # full test suite

venv\Scripts\python -m uvicorn api.main:app            # then POST a wav to /audio-profile
```

## Design decisions (short version)

- **Frozen encoder, cached pooled embeddings.** The encoder runs once per clip at cache
  time; heads then train in seconds on CPU. Caching is a *development* optimization —
  production inference is always `audio → encoder → heads` and is what gets benchmarked.
- **Per-task encoder layers.** Different depths hold different information; layer
  probing (same head, same seed, layers 3/6/9/12) picks each task's layer, configured in
  `configs/base.yaml` — nothing is hard-coded.
- **Partial labels from day one.** Manifests may label any subset of tasks; multi-task
  training draws task-specific batches with configurable sampling probabilities, so no
  dataset needs all four annotations.
- **Endpointing never sees the future.** CONTINUE examples are truncated streams, and
  the false-cutoff rate (agent interrupting a caller) is tracked separately because it is
  the worst failure mode for a voice agent.
- **Honest optimization.** ONNX outputs are asserted ≈ PyTorch before any benchmark;
  INT8 (Stage 2) will be reported as measured, faster or not.

## Repository map

```text
configs/base.yaml      every research choice (backbone, layers, thresholds, weights)
src/audioprofile/      schema, preprocessing, backbone, pooling, heads, multitask,
                       training, inference, ONNX export, benchmark harness
scripts/               data generation/prep, caching, training, probing, benchmarking
api/main.py            FastAPI serving (model loads once at startup)
tests/                 preprocessing, shapes, frozen-ness, one-pass guarantee,
                       missing labels, schema, ONNX≈PyTorch, API
reports/               machine-readable metrics and benchmark JSON/CSV
```

## Stage 2 (planned; scaffolding already in place)

Full-scale training on FLEURS / ASVspoof 2019 LA / MUSAN-corrupted quality data /
aligned-speech endpoint prefixes · calibration (ECE) + validation-derived abstention
thresholds · INT8 dynamic quantization experiment · zero-shot micro speech-LLM
comparison (accuracy, latency, JSON-validity vs the heads) · full report.
