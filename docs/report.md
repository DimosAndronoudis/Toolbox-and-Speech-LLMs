# AudioProfile: One Encoder Pass, Many Answers
### A laptop-scale prototype for structured audio profiling in real-time voice agents

**Author:** Dimos Andronoudis · **Status:** Stage 1 (working pipeline, smoke-scale numbers) · **Date:** August 2026

---

## 1. Motivation

When a caller stops speaking, a voice agent must resolve several properties of the
utterance at once: language, channel condition, whether the voice is synthetic, and
whether the turn has actually ended. In a conventional stack each property comes from a
separate specialist model, so every turn incurs a chain of forward passes — costly to
serve and difficult to fit within the latency budget of a live call.

This project evaluates the alternative: **one frozen self-supervised speech encoder, run
once per turn, feeding several lightweight task heads** that jointly produce a versioned
`AudioProfile` with a confidence and an explicit abstain state per field. The objective is
not to reproduce a production system, but to build the smallest credible implementation of
that architecture and to quantify its trade-offs — per-task quality, interference between
tasks, and the latency actually saved by sharing the encoder.

## 2. The AudioProfile contract

The output schema is defined before the model (Pydantic, versioned `schema_version`):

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

Design choices in the contract itself:
- **Confidence + abstain per field.** Softmax mass is not treated as calibrated
  probability; per-task thresholds (config-driven, to be derived from validation
  calibration curves in Stage 2) map low confidence to an explicit `abstain` rather than
  a wrong guess.
- **Quality is multi-label**, because audio can be noisy *and* clipped simultaneously.
- **Versioned schema**, so heads can be added (speaker embedding, overlap spans) without
  breaking consumers.

## 3. Architecture

```
                         ┌─ Language head (en/de/fr/it)   ← encoder layer 9
                         ├─ Spoof head (bonafide/synth)   ← encoder layer 12
Audio 16 kHz ─► WavLM ───┼─ Quality head (multi-label)    ← encoder layer 3
   mono        Base+     └─ Endpoint head (finish/cont.)  ← encoder layer 9
              ONE PASS                 │
              (frozen)                 ▼
                              AudioProfile JSON ─► FastAPI
```

- **Backbone:** `microsoft/wavlm-base-plus` (12 transformer layers, hidden size 768),
  fully frozen — `requires_grad=False`, eval mode, `inference_mode`. The encoder is a
  feature extractor; the research question is representation *reuse*, not fine-tuning.
- **Per-task layers:** self-supervised encoders hold different information at different
  depths. Each head reads its own configured layer; the choice comes from a layer-probing
  experiment (§5), not assumption.
- **Heads:** one shared lightweight architecture (Linear 768→256, GELU, dropout,
  Linear→classes) instantiated per task — ~0.4 M parameters per head vs ~94 M in the
  encoder, which is precisely why sharing the encoder pass dominates the cost equation.
- **Pooling:** mean pooling by default, mean+std as a config switch; implemented
  independently of heads so it is swappable per experiment.

## 4. Training method

- **Cache once, iterate cheaply.** The frozen encoder runs exactly once per training
  clip; pooled 768-d vectors for probe layers {3, 6, 9, 12} are cached (a few KB per
  clip). Heads then train in seconds on CPU, making hundreds of experiments viable on a
  laptop. Caching is a *development* optimization only — production inference and all
  benchmarks run the real `audio → encoder → heads` path.
- **Partial labels from day one.** No real dataset carries all four annotations. The
  manifest format allows any label subset; joint training draws **task-specific batches**
  with configurable sampling probabilities, so each optimization step updates exactly one
  head — the simplest correct implementation of masked losses.
- **Single-task baselines first.** Multi-task results are only meaningful against
  independently trained heads on the same frozen features; the delta per task is the
  negative-transfer measurement (RQ3/RQ4).
- **Endpointing never sees the future.** CONTINUE examples are truncated streams (cut
  mid-syllable); the model receives audio only up to the decision point. Beyond accuracy,
  we track the **false-cutoff rate** — an agent interrupting a caller is far worse than
  waiting 200 ms more.

## 5. Experiments the pipeline runs

1. **Layer probing (RQ2):** identical head, identical seed, layers 3/6/9/12, per task →
   table of task × layer scores; the per-task layer in the config is set from this.
2. **Single-task vs multi-task (RQ3–RQ5):** per-task deltas quantify transfer.
3. **Shared vs specialists (RQ6):** the same heads served by ONE encoder pass vs four
   independent encoder passes, measured wall-clock (warmup + repeated runs, p50/p95/p99,
   real-time factor) on the same machine.
4. **Runtime study (RQ7/RQ8):** PyTorch FP32 vs ONNX Runtime FP32 (equivalence asserted
   to <1e-3 max abs diff before any benchmark), across 1/3/5/10-s inputs. INT8 dynamic
   quantization is scaffolded as the next runtime rung; results will be reported as
   measured — including the possibility that INT8 does not accelerate this CPU.

## 6. Results at development scale

Measured on a CPU-only Windows laptop over the synthetic development set. These validate
the method and the measurement machinery; they are not speech-level accuracy claims.

**The architecture question (RQ6).** Identical four-task output, 3-second input:

| Architecture | Encoder passes | p50 | p95 |
|---|---:|---:|---:|
| Four specialists | 4 | 5062 ms | 5335 ms |
| Shared AudioProfile | 1 | 990 ms | 1093 ms |

A **5.11× latency reduction** for the same information. With ~94 M parameters in the
encoder against ~0.4 M per head, the cost of an AudioProfile is dominated almost entirely
by the encoder pass — which is precisely the quantity the shared design removes. Adding a
fifth or sixth head is close to free in this design and linear in the specialist design.

**Layer specialization (RQ2).** Macro-F1, identical head architecture and seed per cell:

| Task | L3 | L6 | L9 | L12 | Best |
|---|---:|---:|---:|---:|---|
| Language | 0.726 | 0.779 | 0.779 | 0.847 | L12 |
| Spoof | 0.900 | 0.900 | 0.850 | 0.642 | L3 |
| Quality | 0.727 | 0.650 | 0.631 | 0.567 | L3 |
| Endpoint | 1.000 | 1.000 | 1.000 | 1.000 | tied |

The expected depth ordering appears clearly: acoustic and channel-level tasks are best
served by early layers, the linguistic task by late layers, and the spread is large
enough to matter (language +0.12 from L3→L12; quality −0.16 in the same direction).
This is direct evidence for per-head layer routing rather than a single tap point, and it
is the cheapest architectural win in the whole system. Endpointing saturates because the
synthetic cue (falling F0 plus trailing silence vs a mid-syllable cut) is too easy — an
honest limitation, and the clearest signal of which task most needs real conversational
data.

**Negative transfer (RQ3–RQ5).** Independently trained heads vs joint training under
equal task sampling:

| Task | Single-task | Multi-task | Δ |
|---|---:|---:|---:|
| Language | 0.847 | 0.744 | −0.103 |
| Spoof | 0.900 | 0.850 | −0.050 |
| Quality | 0.727 | 0.708 | −0.019 |
| Endpoint | 1.000 | 1.000 | ±0.000 |

Every non-saturated task lost accuracy under joint training, language most of all. This
is reported as measured rather than tuned into a positive result. The mechanism is worth
noting: because each head reads its own frozen layer and no trainable trunk is shared,
the interference is not representational but optimization-level — a shared AdamW step and
uniform task sampling. Loss weights and sampling ratios are both configuration values,
which makes this the natural first experiment at real scale, and the capacity-ceiling
question in AGIGO's brief is exactly the version of this that a trainable trunk would
raise.

**Runtime (RQ7).** ONNX Runtime reproduced PyTorch logits to 5.96e-06 maximum absolute
difference — asserted in the pipeline before any timing is recorded — and was faster at
every input length:

| Audio | PyTorch FP32 p50 | ONNX FP32 p50 | Speedup |
|---|---:|---:|---:|
| 1 s | 512 ms | 298 ms | 1.72× |
| 3 s | 1114 ms | 834 ms | 1.34× |
| 5 s | 1814 ms | 1551 ms | 1.17× |

Exported model size 381 MB. Two honest caveats. First, the real-time factor exceeds 1.0
on this machine: it is far below the H200-class hardware this architecture targets, so
the ratios between architectures transfer while the absolute latencies do not. Second, a
profiling finding worth more than the ONNX gain itself: wrapping head inference in
`torch.inference_mode()` reduced shared-path p50 from 2137 ms to 990 ms. More than half
the original latency was autograd bookkeeping in a path that never computes gradients —
a reminder that the first optimization pass belongs in the serving code, before the
runtime.

**What is deliberately not measured here.** Full-scale accuracy on real corpora, INT8
quantization, calibrated abstention thresholds, and the micro speech-LLM comparison are
absent by scoping decision, not oversight. This stage is scoped to establish that the
architecture and the measurement methodology are correct and complete using only data and
hardware available immediately — so every number above is reproducible by a reviewer in a
single sitting, with no downloads, registrations, or GPU. The deferred items are bounded
by access and wall-clock time rather than by design: ASVspoof requires registration and an
~8 GB download, INT8 requires an FP32 baseline on real data to localize any degradation,
thresholds must be derived from real validation curves to transfer at all, and the
speech-LLM comparison needs a separate generation harness. None of them requires changes
to the code in this repository — the dataset adapters write into the manifest format the
pipeline already consumes, so Stage 2 is a set of runs, not a rewrite.

## 7. Current status and honest scale statement

The entire pipeline is implemented and tested end to end: data manifests → embedding
cache → baselines → layer probing → multi-task training → negative-transfer report →
end-to-end inference → ONNX export with PyTorch-equivalence tests → CPU benchmark
harness → FastAPI serving (`/health`, `/model-info`, `/audio-profile`), with a pytest
suite covering preprocessing, shapes, frozen-ness, the one-encoder-pass guarantee,
partial labels, schema validation, ONNX equivalence, and the API.

Current metrics are **smoke-scale**: they come from a small synthetic development set
engineered so each task has learnable acoustic structure (F0 register and syllable rate
for pseudo-languages; jitter/shimmer presence for spoof; independent noise/clipping/music
corruptions for quality; falling-F0-plus-silence vs mid-syllable cuts for endpointing).
This proves the machinery learns and measures correctly; it does not claim speech-level
performance. Real-data adapters are already implemented (FLEURS en/de/fr/it via
streaming; ASVspoof 2019 LA indexer following the official train/dev protocol so spoof
generator families in validation are unseen in training; MUSAN-corruption plan for
quality that corrupts the *same* source clips to prevent dataset-shortcut learning).

**Stage 2 (available on request):** full-scale training on those datasets, calibration
(ECE/reliability) with validation-derived abstention thresholds, the INT8 experiment,
and a zero-shot micro speech-LLM comparison (prompting a small audio-LLM to emit
AudioProfile JSON; scoring accuracy, latency, and JSON-validity against the heads) —
directly addressing the encoder-heads vs micro-SpeechLLM question.

