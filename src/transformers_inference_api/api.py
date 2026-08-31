"""FastAPI service: POST /generate, POST /embed, GET /health, GET /model."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel

from transformers_inference_api.config import EMBEDDING_MODEL, GENERATION_MODEL
from transformers_inference_api.embeddings import Embedder
from transformers_inference_api.generation import Generator

_state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load once at startup, not per-request: loading is the expensive part.
    _state["generator"] = Generator()
    _state["embedder"] = Embedder()
    yield
    _state.clear()


app = FastAPI(title="transformers-inference-api", lifespan=lifespan)


class GenerateRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 50


class GenerateResponse(BaseModel):
    text: str
    prompt_tokens: int
    completion_tokens: int
    total_time_s: float
    tokens_per_second: float


class EmbedRequest(BaseModel):
    text: str


class EmbedResponse(BaseModel):
    embedding: list[float]
    dimensions: int


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "models_loaded": "generator" in _state}


@app.get("/model")
def model_info() -> dict:
    generator = _state["generator"]
    return {
        "generation_model": GENERATION_MODEL,
        "embedding_model": EMBEDDING_MODEL,
        "device": str(generator.device),
        "generation_params": sum(p.numel() for p in generator.model.parameters()),
    }


@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest) -> GenerateResponse:
    result = _state["generator"].generate(req.prompt, max_new_tokens=req.max_new_tokens)
    return GenerateResponse(**result.__dict__)


@app.post("/embed", response_model=EmbedResponse)
def embed(req: EmbedRequest) -> EmbedResponse:
    vector = _state["embedder"].embed(req.text)
    return EmbedResponse(embedding=vector, dimensions=len(vector))
