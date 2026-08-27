# CLAUDE.md — project rules

PROJECT: Multi-Task AudioProfile for Real-Time Voice Agents.
A laptop-friendly research prototype: one frozen speech encoder (wavlm-base-plus),
one shared forward pass, four lightweight task heads (language en/de/fr/it, spoof,
multi-label audio quality, semantic endpointing) → versioned AudioProfile JSON with
confidence + abstain per field → ONNX/INT8 → CPU benchmarks → FastAPI.

## Process rules
- **Always update TODO.md** (local working file, not tracked in git): when a step is
  completed, move it from Pending to the Done log with a one-line note of what was
  decided and why. Never silently delete a step. New decisions or scope changes also
  get a Done-log line.
- Work milestone by milestone; do not start a later milestone before the current
  one works and is tested.
- Use the venv at `venv/` for every install and run (`venv\Scripts\python.exe`).

## Hard constraints
- CPU-only laptop, ~10 GB disk budget. Never fine-tune the encoder; freeze all
  backbone parameters, eval mode, inference_mode.
- Training uses cached pooled embeddings (layers 3/6/9/12); production inference
  uses ONE encoder forward pass feeding all heads.
- Endpointing must never see future audio (prefix simulation only).
- Losses are computed only where labels exist (partial-label manifests).
- No hard-coded research choices: backbone, layers, pooling, head size, loss
  weights, thresholds all come from configs/.
- No performance claims without measurements (warmup + many runs, p50/p95).
- Do not assume INT8 or ONNX is faster — measure and report the real result.

## Repo conventions
- src layout: `src/audioprofile/…`; scripts in `scripts/`; configs in `configs/`;
  tests in `tests/`; generated metrics/benchmarks in `reports/`.
- Every experiment writes machine-readable metadata (JSON/CSV) to `reports/`.
- Tests run with `venv\Scripts\python.exe -m pytest`.
