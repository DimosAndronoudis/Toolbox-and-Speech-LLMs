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

## Documents

- **[`docs/full_report.pdf`](docs/full_report.pdf)** — the complete technical report:
  every design decision and why, the data (what is used now and what real corpora are
  wired up), the pitfalls addressed, all results with interpretation, honest limitations,
  and a prioritized roadmap of what remains to be done.
- [`docs/report.pdf`](docs/report.pdf) — short version (motivation, architecture, method,
  results) for a first read.
- [`TODO.md`](TODO.md) — the running decision log for the build itself.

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
All numbers below were produced by the commands in the next section on a CPU-only
Windows laptop, from the synthetic development set. They demonstrate that the
measurement machinery is correct and the architecture behaves as predicted; they are
**not** speech-level accuracy claims. Raw JSON/CSV in `reports/`.

**RQ6 — what sharing the encoder buys (the headline result).** Same four heads, same
3-second input, same machine:

| Architecture | Encoder passes | p50 latency | p95 latency |
|---|---:|---:|---:|
| Four specialists (one pass each) | 4 | 5062 ms | 5335 ms |
| **Shared AudioProfile (one pass)** | **1** | **990 ms** | **1093 ms** |

**5.11× lower latency** for identical outputs. The encoder is ~94 M parameters against
~0.4 M per head, so nearly all the cost is the pass being shared — exactly the argument
for a single-pass AudioProfile over a chain of specialists.

**RQ2 — layer probing** (macro-F1, identical head and seed per cell):

| Task | L3 | L6 | L9 | L12 | Best |
|---|---:|---:|---:|---:|---|
| Language | 0.726 | 0.779 | 0.779 | **0.847** | L12 |
| Spoof | **0.900** | 0.900 | 0.850 | 0.642 | L3 |
| Quality | **0.727** | 0.650 | 0.631 | 0.567 | L3 |
| Endpoint | 1.000 | 1.000 | 1.000 | 1.000 | tied |

The pattern matches the layer-wise literature: the acoustic/channel tasks (quality,
and here spoof) peak early, the linguistic task peaks late, and the gap is large —
language gains +12 F1 points from L3→L12 while quality loses 16 going the other way.
Picking one layer for all heads would cost real accuracy. Endpoint saturates because the
synthetic cue is too easy; it is the task most in need of real data.

**RQ3–RQ5 — negative transfer** (single-task heads vs joint training, equal task sampling):

| Task | Single-task | Multi-task | Δ |
|---|---:|---:|---:|
| Language | 0.847 | 0.744 | **−0.103** |
| Spoof | 0.900 | 0.850 | −0.050 |
| Quality | 0.727 | 0.708 | −0.019 |
| Endpoint | 1.000 | 1.000 | ±0.000 |

Joint training cost accuracy on every non-saturated task here, most on language. Reported
as measured rather than tuned away: with heads reading different layers and no shared
trainable trunk, the interference comes from the shared optimizer step and equal task
sampling, and loss weights and sampling ratios (both config-driven) are the levers to
investigate at real scale.

**RQ7 — runtime.** ONNX Runtime matched PyTorch to **5.96e-06** max absolute difference
(asserted before benchmarking), and was faster at every duration:

| Audio | PyTorch FP32 p50 | ONNX FP32 p50 | Speedup |
|---|---:|---:|---:|
| 1 s | 512 ms | 298 ms | 1.72× |
| 3 s | 1114 ms | 834 ms | 1.34× |
| 5 s | 1814 ms | 1551 ms | 1.17× |

ONNX model size 381 MB. Note the real-time factor is above 1.0 on this laptop: this
machine is far below the H200-class hardware the architecture targets, so the *ratios*
between architectures transfer while the absolute milliseconds do not. One measurement
worth recording: wrapping head inference in `torch.inference_mode()` cut shared-path p50
from 2137 ms to 990 ms — over half the original latency was autograd bookkeeping in a
path that never needs gradients.

**What is deliberately not measured here.** Full-scale accuracy on real corpora, INT8
quantization, calibrated abstention thresholds, and the micro speech-LLM comparison are
absent by scoping decision. This stage establishes that the architecture and the
measurement methodology are correct and complete using only data and hardware available
immediately, so every table above is reproducible in one sitting with no downloads,
registrations, or GPU. The deferred items are bounded by access and wall-clock time, not
by design, and none requires changing the code here — the dataset adapters write into the
manifest format the pipeline already consumes, so the next stage is a set of runs rather
than a rewrite. Section 12 of the full report gives the prioritized plan.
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
