# AudioProfile: One Encoder Pass, Many Answers
## Complete technical report — design, data, results, and roadmap

**Author:** Dimos Andronoudis
**Repository:** https://github.com/DimosAndronoudis/Toolbox-and-Speech-LLMs
**Status:** Stage 1 complete — full pipeline implemented, tested, and measured at development scale
**Date:** August 2026

---

## 0. Executive summary

This project is a working prototype of the architecture at the centre of AGIGO's
structured-audioprofiling research direction: instead of running a chain of specialist
models after every conversational turn, run **one frozen speech encoder once** and feed
many lightweight task heads from it, emitting a single versioned **AudioProfile** JSON.

Everything is implemented end to end and runs on a CPU-only laptop: manifests → embedding
cache → single-task baselines → layer probing → multi-task training → negative-transfer
analysis → end-to-end inference → ONNX export with equivalence assertions → CPU benchmark
harness → FastAPI serving, with 28 passing tests.

The four measured findings:

| Finding | Result |
|---|---|
| Sharing the encoder (RQ6) | **5.11×** lower p50 latency vs four specialist passes |
| Layer specialization (RQ2) | Language best at L12, spoof and quality best at L3 |
| Negative transfer (RQ3–5) | Joint training cost every non-saturated task (−0.02 to −0.10 F1) |
| Runtime (RQ7) | ONNX 1.17–1.72× faster than PyTorch, matching to 5.96e-06 |

The honest caveat stated throughout: current numbers come from a **synthetic development
set** designed to exercise every code path without downloads. They validate the method
and the measurement machinery, not speech-level accuracy. Section 6 specifies exactly
what data is used now and what real corpora are wired up for full-scale training;
Section 12 states precisely what remains to be done.

---

## 1. Motivation

When a caller stops speaking, a voice agent must resolve several properties of the
utterance simultaneously: language and accent, channel condition, whether two speakers
overlapped, whether the voice is synthetic, and whether the turn has genuinely ended. In a
conventional stack each property is produced by its own specialist model, so a single turn
incurs a chain of forward passes and a corresponding number of deployments to maintain.
Accuracy on any individual task is not the difficulty — capable open models exist for most
of them. The difficulty is answering all of them, on every turn, within the latency budget
of a live call.

## 2. Hypothesis and scope

Self-supervised speech encoders such as WavLM encode much of the relevant information
already, and encode different categories of it at different depths. If that holds, a
single encoder pass can serve many heads at once, reducing the marginal cost of each
additional field from the cost of a model to the cost of a small classifier.

This project evaluates that claim and quantifies both what it provides (latency) and what
it costs (per-task accuracy under joint training). The objective is explicitly not to
reproduce a production system or a large-scale training run, but to build the smallest
credible implementation of the architecture and to measure each trade-off rather than
assert it. The CPU-only constraint is treated as a design discipline: it requires a frozen
encoder, cached representations, small heads, and honest benchmarking.

## 3. The AudioProfile contract

The output schema is defined **before** the model, in Pydantic, and versioned:

```json
{
  "schema_version": "1.0",
  "language":      {"label": "de", "confidence": 0.94, "abstain": false},
  "spoof":         {"label": "bonafide", "confidence": 0.91, "abstain": false},
  "endpoint":      {"label": "continue", "confidence": 0.83, "abstain": false},
  "audio_quality": {"noise": 0.72, "clipping": 0.04, "music": 0.02, "silence": 0.01},
  "duration_s": 2.7,
  "processing_ms": 210.4
}
```

Four decisions are embedded in this contract:

**Confidence and an explicit abstain state on every classification.** A consumer of this
profile has to know when the model does not know. Softmax mass is *not* treated as
calibrated probability — per-task thresholds live in configuration, and below threshold
the label becomes `unknown` with `abstain: true` rather than a confident guess.

**Audio quality is multi-label, not multi-class.** Audio can be noisy *and* clipped
simultaneously. Forcing a single winner would discard information the downstream stack
needs. Trained with `BCEWithLogitsLoss`, which also supports positive-class weighting for
the imbalance these conditions naturally have.

**A version field.** Adding a speaker embedding or overlap spans later must not break
consumers. `schema_version` makes the contract evolvable, which is what "versioned
AudioProfile schema" means in deployment terms.

**Processing time is part of the payload.** For a real-time system, latency is a
first-class output, not a thing you measure separately.

## 4. Architecture

```
                          ┌─ Language head (en/de/fr/it)  ← encoder layer 12
                          ├─ Spoof head (bonafide/synth)  ← encoder layer 3
Audio 16 kHz ──► WavLM ───┼─ Quality head (multi-label)   ← encoder layer 3
   mono          Base+    └─ Endpoint head (finish/cont.) ← encoder layer 9
                ONE PASS               │
                (frozen)               ▼
                              AudioProfile JSON ──► FastAPI
```

**Backbone.** `microsoft/wavlm-base-plus` — 12 transformer layers, hidden size 768,
~94 M parameters. Fully frozen: `requires_grad=False`, `eval()` mode, and all extraction
under `inference_mode`. The encoder is a feature extractor. The research question is
representation *reuse*, not fine-tuning, and freezing is what makes the whole project fit
on a laptop. The backbone is swappable through configuration.

**Per-task layer routing.** Encoders hold different information at different depths.
Rather than assume the last layer is best for everything, each head reads its own layer,
chosen by the probing experiment in Section 9. Layer 0 is the CNN
feature-projection output; 1–12 are transformer layers.

**Heads.** One shared architecture reused by every task — `Linear(768→256) → GELU →
Dropout → Linear(256→classes)`, roughly 0.4 M parameters each. This ratio is the entire
economic argument: ~94 M in the shared encoder against ~0.4 M per head means the marginal
cost of an additional AudioProfile field is negligible once the pass is shared.

**Pooling.** Implemented independently of the heads so it can be swapped per experiment:
mean pooling by default, mean+std available through config. Attention and learned
layer-mixture pooling are deliberately deferred (Section 12).

**One pass, enforced by a test.** `tests/test_multitask.py` monkeypatches the encoder and
asserts it is called **exactly once** per forward. The central architectural claim is
therefore guarded by CI, not by convention.

## 5. Preprocessing

Every dataset goes through one identical path, because silently mixing preprocessing
rules between corpora is a classic source of results that do not reproduce:

```
file/bytes → decode → mono → resample 16 kHz → float32 → optional truncation
```

Implemented with `soundfile` plus `scipy.resample_poly` (deliberately avoiding a
torchaudio dependency for a lighter install). The function accepts a path *or* raw bytes,
so the FastAPI upload path and the training path are provably the same code. Maximum
duration is configurable, because transformer cost scales with sequence length and the
target domain is short conversational turns.

---

## 6. Data

This section is deliberately explicit, since data choices decide whether results mean
anything.

### 6.1 What is used right now: the synthetic development set

**What it is.** 360 clips of procedurally generated pseudo-speech — harmonic signals with
a fundamental frequency, four harmonics, and a syllable-rate amplitude envelope —
generated by `scripts/generate_dev_data.py`. Roughly 2–3 seconds each, 16 kHz mono.

**Why it exists.** It lets the *entire* pipeline run end to end with zero downloads, on
any machine, in minutes. Every code path — caching, probing, joint training, ONNX export,
serving, tests — is exercised and measured before a single gigabyte is fetched. It also
means a reviewer can clone the repository and reproduce every number in one sitting.

**How each task's signal is constructed:**

| Task | Signal design | Labels |
|---|---|---|
| Language | Four "pseudo-languages" differing in F0 register (130/160/190/220 Hz) and syllable rate (3.2–6.2 Hz), with **overlapping** random ranges | en, de, fr, it |
| Spoof | Bonafide carries natural jitter (0.008–0.03) and shimmer; synthetic is near-perfectly periodic (jitter ≤0.002, no shimmer) | bonafide, synthetic |
| Quality | Independent random corruptions applied to the same clean sources: additive noise (SNR 3–15 dB), digital clipping (×1.6–4.0), music mixing, near-silence | multi-label |
| Endpoint | FINISHED = falling F0 contour plus trailing silence; CONTINUE = **truncated** mid-syllable at a high-energy point | finished, continue |

**A design correction worth recording.** The first version of this generator used
well-separated parameters per class, and every task scored a perfect 1.000. That is
useless — it measures nothing and, in a portfolio, reads as fabricated. The generator was
rewritten with overlapping class parameters and added channel noise so that scores land
in a range that actually discriminates between layers and between training strategies.
The tables in Section 9 are the result.

**What it is not.** It is not speech. No claim about real language identification, real
spoofing detection, or real semantic endpointing is made or implied anywhere in this
repository. Every table is labelled development-scale in the text next to it.

### 6.2 What real data is wired up

Adapters write into the *same* manifest format the pipeline already consumes, so nothing
downstream changes when real data replaces synthetic data.

**Language — FLEURS** (`google/fleurs`, CC-BY-4.0). Read-aloud parallel speech across 102
languages; the en/de/fr/it configurations are used to match AGIGO's Swiss deployment
reality plus English. Consumed through Hugging Face **streaming**, so only the clips
actually taken are written to disk — a few hundred MB rather than the full corpus.
Implemented in `scripts/prepare_real_data.py`.

**Spoof — ASVspoof 2019 Logical Access** (free, registration; Edinburgh DataShare). The
standard benchmark for synthetic-speech detection, and the reason EER is the reported
metric. The indexer follows the **official protocol files** for the train/dev split,
which matters for a specific reason given in Section 6.3. Requires a one-time manual
download (~8 GB) because the source is not a Hugging Face dataset.

**Quality — MUSAN noise and music** (CC-BY-4.0) mixed over clean speech drawn from the
same source pool. Labels are known by construction, so no annotation is needed.

**Endpointing — LibriSpeech with forced alignments** (CC-BY-4.0). Prefixes are cut at
word boundaries: truncation at a non-final word yields CONTINUE, truncation at utterance
end yields FINISHED.

Total realistic footprint at the planned subset sizes: comfortably inside a 10 GB budget,
which was an explicit project constraint.

### 6.3 Data pitfalls this design addresses

These are the failure modes that make speech results look good and mean nothing.

**Endpointing leakage — the most serious one.** If you hand the model a complete
utterance and ask "is this complete?", it can simply hear the ending, and the benchmark is
invalid. Here CONTINUE examples are **genuinely truncated waveforms** — the audio stops at
the decision point and the future does not exist in the tensor. This is enforced in the
data generator, not patched at evaluation time.

**Shortcut learning in the quality head.** If all noisy audio came from corpus A and all
clean audio from corpus B, the head would learn to identify the corpus. Both the synthetic
generator and the planned MUSAN pipeline corrupt **the same source recordings**, so the
only thing distinguishing a positive from a negative is the condition itself.

**Shortcut learning in the language head.** If one language were recorded on telephone
channels and another in a studio, the head would learn microphone characteristics.
Channel noise is applied across all language classes with randomized SNR, and FLEURS
gives comparable recording conditions across languages.

**Spoof domain generalization.** A spoof classifier can learn a codec or a specific
generator's artefacts rather than "synthetic versus real". Following the official
ASVspoof train/dev protocol means the attack families in evaluation are **unseen** during
training, which is the point of that benchmark's design.

**Speaker overlap between splits.** Speakers must not appear on both sides of a split, or
the model can identify people instead of the target property. FLEURS and ASVspoof
protocol splits handle this; any future custom split must preserve it.

**Partial labels.** No real corpus carries all four annotations. This is a data-format
problem, and Section 7.2 describes the solution built in from the first commit.

---

## 7. Method

### 7.1 Cache once, iterate cheaply

The frozen encoder runs **exactly once per clip**, at cache time. Pooled 768-dimensional
vectors for probe layers {3, 6, 9, 12} are stored as one `.npz` per task — a few kilobytes
per clip instead of full `[T, 768]` temporal sequences, which is what keeps the disk
budget in megabytes rather than gigabytes.

Heads then train in **seconds** on cached vectors. This is what makes hundreds of
experiments viable on a laptop: the expensive computation happens once, and the research
loop afterwards is nearly free.

The distinction that must not be blurred: **caching is a development optimization, not the
deployed architecture.** Production inference and every benchmark in this report run the
real `audio → encoder → heads` path. Benchmarking cached embeddings as if they were
production inference would be self-deception, and the pipeline is structured so that
mistake is not available.

For temporal tasks (overlap, code-switching, phonemes) frame-level features would be
required; those tasks are deferred, and the caching strategy would change for them.

### 7.2 Partial labels and multi-task batching

Manifests are JSONL where any task label may simply be absent:

```json
{"sample_id": "...", "audio": "...", "split": "train", "labels": {"language": "en"}}
```

Joint training uses **task-specific batches** drawn with configurable sampling
probabilities: each optimization step selects one task and updates only that head. This is
the simplest correct implementation of masked losses — no collation complexity, no
sentinel values, and no dataset is excluded for lacking three of four annotations.

The alternative (mixed batches with per-task loss masks) is noted in the code as a valid
design; task-specific batching was chosen for the prototype because it is easier to
verify. Sampling probabilities and per-task loss weights are both configuration values,
never hard-coded.

### 7.3 Single-task baselines first

Multi-task numbers are meaningless without them. Each head is trained independently on
the same frozen features first; the per-task delta between that and joint training *is*
the negative-transfer measurement. The pipeline enforces the ordering: the multi-task
script reads the baseline file to produce its comparison.

### 7.4 Metrics chosen per task, not generically

Accuracy and macro-F1 throughout; **EER** additionally for the binary spoof task, because
that is the field's convention; macro and micro F1 with per-label breakdown for
multi-label quality. For endpointing, a separate **false-cutoff rate** — the share of
CONTINUE turns wrongly called FINISHED.

That last metric deserves its own justification. These two failures are not equivalent:

```
User: "Could you please check my—"        vs        (agent waits 200 ms longer)
Agent: "Sure!"
```

Interrupting a caller is the failure that makes an agent feel rude; waiting slightly too
long is barely noticed. A single accuracy number hides that asymmetry entirely, so the
asymmetric metric is tracked separately and reported alongside.

### 7.5 Never track only total loss

Per-task losses are logged every epoch. A falling total loss can conceal one task
degrading while others improve, which is precisely the phenomenon this project is trying
to measure.

---

## 8. Engineering

**ONNX export.** The full model — encoder plus all heads — exports to a single graph
taking a raw `[1, T]` waveform and returning every task's logits, so ONNX Runtime
reproduces the exact one-pass production path. The Hugging Face feature extractor's
zero-mean/unit-variance normalization is baked into the graph so the deployed artefact
accepts raw waveforms with no Python preprocessing dependency. Dynamic axes allow variable
input length.

**Equivalence is asserted before any timing is recorded.** The benchmark script fails hard
if PyTorch and ONNX disagree beyond 1e-3, and a test verifies agreement across multiple
input lengths. Benchmarking a graph you have not validated produces confident nonsense.

**Benchmarking methodology.** Warm-up iterations, then many measured runs; p50/p90/p95/p99
plus mean, real-time factor, and platform metadata recorded in every report. Multiple
input durations, because transformer cost depends on sequence length. A single timed
inference is not a measurement.

**Serving.** FastAPI with `GET /health`, `GET /model-info`, `POST /audio-profile`. The
model loads **once** at application startup via the lifespan handler — model loading must
never appear inside request latency. Undecodable audio returns HTTP 400 rather than a 500.

**Tests (28, all passing).** Preprocessing shapes and resampling; schema validation
including rejection of out-of-range confidences; backbone frozen-ness and hidden-state
shapes; that different layers actually differ; head output shapes against config; loss
behaviour; that missing labels do not crash training; **that the encoder is called exactly
once**; ONNX/PyTorch equivalence across lengths; and the API on both valid and invalid
audio.

**Configuration discipline.** Backbone, per-task layers, pooling method, head size,
dropout, learning rate, batch size, epochs, seed, loss weights, task sampling
probabilities, and abstention thresholds all live in `configs/base.yaml`. No research
choice is hard-coded in Python.

---

## 9. Results at development scale

Measured on a CPU-only Windows laptop over the synthetic development set. Raw JSON and CSV
in `reports/`. These validate method and machinery; they are not speech-level accuracy
claims.

### 9.1 The architecture question (RQ6) — the headline

Identical four-task output, 3-second input, same machine:

| Architecture | Encoder passes | p50 | p95 |
|---|---:|---:|---:|
| Four specialists | 4 | 5062 ms | 5335 ms |
| **Shared AudioProfile** | **1** | **990 ms** | **1093 ms** |

**A 5.11× latency reduction for the same information.** With ~94 M parameters in the
encoder against ~0.4 M per head, the cost of an AudioProfile is dominated almost entirely
by the encoder pass — exactly the quantity the shared design eliminates. The practical
consequence: adding a fifth or sixth field is close to free in this design and linear in
the specialist design. That is the whole argument for a single-pass audio profile,
reduced to one measured table.

### 9.2 Layer specialization (RQ2)

Macro-F1, identical head architecture and identical seed in every cell:

| Task | L3 | L6 | L9 | L12 | Best |
|---|---:|---:|---:|---:|---|
| Language | 0.726 | 0.779 | 0.779 | **0.847** | L12 |
| Spoof | **0.900** | 0.900 | 0.850 | 0.642 | L3 |
| Quality | **0.727** | 0.650 | 0.631 | 0.567 | L3 |
| Endpoint | 1.000 | 1.000 | 1.000 | 1.000 | tied |

The expected depth ordering appears clearly. Acoustic and channel-level properties are
best read early; the linguistic task is best read late; and the spread is large enough to
matter — language gains 0.12 F1 going L3→L12, while quality loses 0.16 going the same
direction. **Tapping a single layer for all heads would cost real accuracy.** This is the
cheapest architectural win available in the system, and it costs nothing at inference
time because all layers come out of the same pass.

Endpointing saturates at 1.000 across all layers: the synthetic cue is too easy. This is
stated plainly rather than presented as a strong result, and it identifies endpointing as
the task most in need of real conversational data.

### 9.3 Negative transfer (RQ3–RQ5)

Independently trained heads versus joint training under equal task sampling:

| Task | Single-task | Multi-task | Δ |
|---|---:|---:|---:|
| Language | 0.847 | 0.744 | **−0.103** |
| Spoof | 0.900 | 0.850 | −0.050 |
| Quality | 0.727 | 0.708 | −0.019 |
| Endpoint | 1.000 | 1.000 | ±0.000 |

Every non-saturated task lost accuracy under joint training, language most of all. This is
reported as measured; the goal was never to force a positive result.

The mechanism is worth stating precisely, because it is not the obvious one. Each head
reads its **own frozen layer**, and no trainable trunk is shared between tasks — so the
interference cannot be representational. It is optimization-level: a single shared AdamW
step over all heads, plus uniform task sampling that ignores the differing difficulty and
dataset size of each task. Both levers — loss weights and sampling ratios — are already
configuration values, which makes this the natural first experiment at real scale.

The capacity-ceiling question in AGIGO's brief is the sharper version of this same
measurement, and it becomes answerable the moment a trainable trunk enters the picture.

### 9.4 Runtime (RQ7)

ONNX Runtime reproduced PyTorch logits to **5.96e-06** maximum absolute difference —
asserted before timing — and was faster at every input length:

| Audio | PyTorch FP32 p50 | ONNX FP32 p50 | Speedup |
|---|---:|---:|---:|
| 1 s | 512 ms | 298 ms | 1.72× |
| 3 s | 1114 ms | 834 ms | 1.34× |
| 5 s | 1814 ms | 1551 ms | 1.17× |

Exported model size 381 MB.

Two caveats stated honestly. **First**, the real-time factor exceeds 1.0 on this machine.
It is far below the H200-class hardware this architecture targets, so the *ratios* between
architectures transfer while the absolute milliseconds do not. **Second**, and more
interesting than the ONNX gain itself: a pytest warning revealed that head inference was
running with autograd tracking enabled. Wrapping it in `torch.inference_mode()` reduced
shared-path p50 from **2137 ms to 990 ms** — more than half the original latency was
gradient bookkeeping in a path that never computes gradients. The lesson generalizes: the
first optimization pass belongs in the serving code, before reaching for a faster runtime.

### 9.5 End-to-end behaviour

A representative development clip (English pseudo-speech, natural jitter, trailing
silence, added channel noise) returns a coherent profile — correct on all four fields:

```json
{"schema_version": "1.0",
 "language": {"label": "en", "confidence": 0.605, "abstain": false},
 "spoof":    {"label": "bonafide", "confidence": 0.709, "abstain": false},
 "endpoint": {"label": "finished", "confidence": 0.974, "abstain": false},
 "audio_quality": {"noise": 0.989, "clipping": 0.137, "music": 0.008, "silence": 0.002},
 "duration_s": 3.17, "processing_ms": 1354.2}
```

### 9.6 What is deliberately not measured at this stage, and why

Four results that belong in the finished study are absent here: full-scale accuracy on
real corpora, INT8 quantization, calibrated abstention thresholds, and the micro
speech-LLM comparison. Their omission is a scoping decision rather than an open gap, and
the reasoning is worth stating.

This deliverable is scoped to establish that the **architecture and the measurement
methodology are correct and complete**, using only hardware and data available
immediately. Every number in Section 9 can therefore be reproduced by a reviewer in a
single sitting with no downloads, no registrations, and no GPU. That property is worth
more at this stage than a larger number obtained from a pipeline nobody else can run.

The deferred work is bounded by time and access rather than by design:

- **Full-scale training** requires the ASVspoof 2019 LA download (registration, ~8 GB)
  plus FLEURS streaming, MUSAN, and LibriSpeech alignments, then re-caching — on the order
  of days of wall-clock time, most of it transfer and encoder passes.
- **INT8 quantization** requires the FP32 quality baseline on real data first, since the
  entire point of the experiment is localizing where degradation appears.
- **Calibrated thresholds** must be derived from validation curves on real data;
  computing them on synthetic data would produce thresholds that transfer to nothing.
- **The speech-LLM comparison** requires downloading an audio-LLM and building a
  generation harness — roughly a day, and independent of the rest.

Critically, none of this requires changes to the code in this repository. The dataset
adapters write into the same manifest format the pipeline already consumes, so Stage 2 is
executed by running the existing scripts against different manifests. That is precisely
what the manifest abstraction and the configuration discipline were built for, and it is
why the roadmap in Section 12 is expressed as runs rather than as features.

---

## 10. Reproducing every number

```powershell
python -m venv venv
venv\Scripts\python -m pip install -e .[dev] --extra-index-url https://download.pytorch.org/whl/cpu

venv\Scripts\python scripts\generate_dev_data.py      # 360 clips, no downloads
venv\Scripts\python scripts\cache_embeddings.py       # frozen encoder runs ONCE (~9 min CPU)
venv\Scripts\python scripts\train_baselines.py        # single-task references (seconds)
venv\Scripts\python scripts\probe_layers.py           # Section 9.2 table
venv\Scripts\python scripts\train_multitask.py        # Section 9.3 table
venv\Scripts\python scripts\export_and_benchmark.py   # Sections 9.1 and 9.4
venv\Scripts\python -m pytest                         # 28 tests
venv\Scripts\python -m uvicorn api.main:app           # serving
```

Seeds are fixed and set from configuration; every experiment writes machine-readable
metadata to `reports/`.

---

## 11. Limitations

Stated directly, because a reviewer will find them anyway and the honest version is worth
more than the discovered one.

1. **The data is synthetic.** Every accuracy number in Section 9 describes procedurally
   generated pseudo-speech, not speech. The architecture, the measurement methodology, and
   the latency results transfer; the accuracy figures do not.
2. **Endpointing is saturated** and therefore currently measures nothing. It needs real
   conversational data with genuine mid-turn pauses.
3. **Absolute latency is laptop latency.** RTF > 1 here. Ratios transfer, milliseconds do
   not.
4. **Confidence is uncalibrated.** Abstention thresholds are currently sensible defaults
   from configuration, not values derived from validation calibration curves. The
   abstention *mechanism* is implemented and tested; the *thresholds* are not yet earned.
5. **Negative transfer is measured under one configuration** — equal task sampling, equal
   loss weights, one seed. It is a real observation, not a characterized phenomenon.
6. **No micro speech-LLM comparison has been run yet**, so only one side of AGIGO's
   central architectural question is currently answered with numbers.
7. **Single seed throughout.** Differences of a few F1 points on a validation set this
   small are within noise; multi-seed runs are needed before any of the smaller deltas
   should be trusted.

---

## 12. What is to be done

Ordered by value, with the reasoning for the ordering.

### Tier 1 — makes the accuracy numbers real (highest value)

**12.1 Full-scale training on real corpora.** Run `scripts/prepare_real_data.py` for
FLEURS (en/de/fr/it) and ASVspoof 2019 LA, build the MUSAN quality pipeline and the
LibriSpeech endpoint-prefix pipeline. Re-run the identical experiment sequence — no code
changes required, which is the point of the manifest abstraction. *Effort: 2–4 days,
mostly download and cache time.* This converts every table in Section 9 from
"machinery works" to "result".

**12.2 Re-run layer probing on real data.** The depth-ordering hypothesis deserves a test
on genuine speech; on real data the endpoint row will stop being degenerate. Also worth
extending to all 12 layers rather than 4, now that caching cost is understood.

**12.3 Multi-seed runs with variance reported.** Three to five seeds, mean ± std in every
table. Without this the smaller deltas in Section 9.3 cannot be distinguished from noise.

### Tier 2 — answers AGIGO's central question

**12.4 Zero-shot micro speech-LLM comparison.** The job brief's core question is
encoder-plus-heads *versus* a micro speech-LLM, and only the first half is currently
measured. The cheap and honest version: prompt a small audio-LLM (Qwen2-Audio or smaller)
to emit AudioProfile JSON for ~50 held-out clips, and score three things the heads can be
scored on too — per-field accuracy, p50 latency, and **JSON-validity rate**. That last
metric is the one a deployment actually cares about and the one a generative approach can
fail at. *Effort: ~1 day.* No training required; this is a measurement, not a model.

**12.5 Loss weights and task sampling sweep.** Directly attacks the negative transfer in
Section 9.3 using levers that already exist in configuration. Also the honest test of
whether that result survives tuning.

### Tier 3 — completes the optimization story

**12.6 INT8 dynamic quantization.** The benchmark harness and validation ordering are
already built; this is running it and reporting the truth. The correct sequence is
PyTorch FP32 quality → ONNX FP32 quality → verify equivalence → INT8 → INT8 quality →
INT8 benchmark, so any degradation is localized. **If INT8 turns out slower on this CPU,
that is the reported result** — ONNX Runtime documents that acceleration depends on
hardware support, and "smaller model, no latency gain on this processor" is a legitimate
engineering finding.

**12.7 Calibration and earned abstention thresholds.** ECE, Brier score, reliability
diagrams on validation; derive per-task thresholds from those curves rather than defaults;
publish the coverage-versus-accuracy table that turns abstention into a real operating
choice.

**12.8 Thread-count and concurrency study.** ONNX Runtime thread configuration measurably
affects CPU latency, and more threads is not monotonically better. Then 1/2/4 concurrent
requests against the API to produce a small serving study.

### Tier 4 — additional AudioProfile fields

Ordered by value per unit of effort:

**12.9 Speaker embedding head.** The strongest fifth field, because it makes the profile
span five genuinely different information types — linguistic, prosodic, acoustic, safety,
and identity — from one encoder pass. WavLM is documented as strong on speaker tasks. The
interesting experiment is the robustness one from AGIGO's brief: does moving a caller from
speakerphone to handset change the embedding more than changing the speaker does?

**12.10 Overlap detection and code-switch spans.** Both require frame-level rather than
pooled features, so both need the temporal-caching path. Worth doing together since they
share that infrastructure.

**12.11 Content triggers** (does this utterance contain a digit string, a spelled
sequence, a named entity?). Conceptually valuable — the point is to *detect* rather than
transcribe, so the ASR stack can change decoding strategy before the transcript exists.

**12.12 Phonemes (CTC) and watermarking.** Lowest priority. Spoof detection already
covers the safety story, and phoneme CTC is substantially more machinery for less
architectural insight.

### Explicitly not planned

Full encoder fine-tuning, training a speech-LLM from scratch, and GPU-specific
optimization all fall outside the demonstrated hypothesis. Partial fine-tuning of the last
2–4 transformer blocks is the one interesting variant — it is the experiment that would
turn the optimization-level negative transfer in Section 9.3 into a genuine capacity
question — but it requires more compute than a laptop and belongs on the H200 cluster,
not here.

---

## 13. What this demonstrates

The finished project exercises speech ML, representation analysis, multi-task learning,
data engineering, evaluation design, model optimization, ONNX, benchmarking discipline,
API serving, and awareness of real-time voice constraints — without a local GPU.

The laptop limitation turned out to be a useful constraint rather than a handicap: it
forced the smallest credible system that proves the architectural idea, and it made
measuring every trade-off cheaper than hand-waving past it.

