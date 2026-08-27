"""FastAPI serving. The model loads ONCE at startup, never per request."""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, UploadFile

from audioprofile.config import load_config
from audioprofile.inference import AudioProfiler
from audioprofile.schemas import AudioProfile

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = load_config()
    state["profiler"] = AudioProfiler(cfg)
    state["cfg"] = cfg
    yield
    state.clear()


app = FastAPI(title="AudioProfile", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": "profiler" in state}


@app.get("/model-info")
def model_info() -> dict:
    cfg = state["cfg"]
    return {
        "model": cfg.backbone.name,
        "runtime": "pytorch",
        "sample_rate": cfg.backbone.sample_rate,
        "tasks": {t: cfg.tasks[t]["labels"] for t in cfg.tasks},
        "task_layers": {t: cfg.tasks[t]["layer"] for t in cfg.tasks},
        "profile_version": cfg.profile.schema_version,
    }


@app.post("/audio-profile", response_model=AudioProfile)
async def audio_profile(file: UploadFile) -> AudioProfile:
    data = await file.read()
    try:
        return state["profiler"].profile(data)
    except Exception as e:  # undecodable/invalid audio
        raise HTTPException(status_code=400, detail=f"Could not process audio: {e}") from e
