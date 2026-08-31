# transformers-inference-api

Part of the [AI Architect Stack](https://juancastillo.bio) series: a
FastAPI service that wraps two Hugging Face Transformers models (one
for text generation, one for embeddings) and measures real latency and
throughput instead of just showing that the code runs.

## What is Hugging Face Transformers

Transformers is Hugging Face's library for loading and running
pretrained Transformer-architecture models: language models like GPT
and Llama, encoder models like BERT, and many vision and multimodal
models too, all through a consistent API. It sits one layer above a
deep learning framework like PyTorch: PyTorch gives you tensors,
autograd, and neural network building blocks; Transformers gives you
`AutoTokenizer` and `AutoModel*` classes that download a specific
architecture's weights and configuration from the Hugging Face Hub and
wire them into a ready-to-use PyTorch (or TensorFlow/JAX) model with a
couple of lines of code, instead of you hand-assembling the
architecture yourself. The core flow is: text goes into a tokenizer,
which turns it into integer token IDs; those IDs go into the model,
which produces either logits (for generation, one score per possible
next token) or hidden states (for embeddings); and a final
post-processing step turns that back into something usable, either
decoded text or a numeric vector.

## Problem

A model that only runs inside a Python script or notebook isn't a
service. This repo takes two real models and wraps them behind an
HTTP API with the endpoints a production consumer would actually call:
`POST /generate`, `POST /embed`, `GET /health`, `GET /model`, each one
returning real timing data alongside the result, not just the output.

## Architecture

![Pipeline diagram: prompt -> tokenizer -> transformer model -> logits or hidden states -> FastAPI service -> response with metrics](docs/pipeline_diagram.png)

## Technology stack

- Python 3.12
- PyTorch 2.13 (backend for Transformers)
- Transformers 5.16
- FastAPI + Uvicorn
- pytest + FastAPI's `TestClient`
- Docker
- GitHub Actions (CI)
- Kaggle (GPU benchmark run, see [Benchmarks](#benchmarks))

## Requirements

- Python 3.11–3.13
- ~500MB disk for the two model downloads (`distilgpt2`, `distilbert-base-uncased`)
- No GPU required: CPU works, MPS and CUDA are auto-detected when available

## Installation

```bash
git clone https://github.com/jmmana/transformers-inference-api.git
cd transformers-inference-api
make install
```

## Quick start

```bash
make serve
```

Then, from another terminal:

```bash
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Artificial intelligence is", "max_new_tokens": 30}'

curl -X POST http://localhost:8000/embed \
  -H "Content-Type: application/json" \
  -d '{"text": "PyTorch is a deep learning framework"}'

curl http://localhost:8000/health
curl http://localhost:8000/model
```

Both models load once at startup (see the `lifespan` handler in
`api.py`), not on every request. Loading is the slow part; keeping the
process warm is what makes the per-request latency numbers below
meaningful.

## Generation

`generation.py`'s `Generator` class loads `distilgpt2` and its
tokenizer once, then exposes a `generate()` method that tokenizes the
prompt, calls `model.generate()` with greedy decoding
(`do_sample=False`, for reproducible output), and times the whole
call. The response includes prompt token count, completion token
count, wall-clock time, and tokens/second, the four numbers you need
to reason about generation performance instead of just "it works."

## Embeddings

`transformers` doesn't ship a dedicated embedding-model class the way
a library like `sentence-transformers` does. `embeddings.py` builds
one from a plain encoder (`distilbert-base-uncased`) using mean
pooling over the last hidden layer, masked so padding tokens don't
skew the average. This is the standard technique for turning any
encoder into a sentence-embedding model with no extra dependencies.

## Testing

`tests/test_generation.py` and `tests/test_embeddings.py` load the
real models (no mocking) and check real properties: output token
counts are within bounds, generated text actually continues the
prompt, similar sentences produce embeddings closer to each other
(cosine similarity) than to an unrelated sentence. `tests/test_api.py`
drives the FastAPI app itself through `TestClient`, exercising the
full HTTP layer including the `lifespan` startup that loads both
models.

## API

See [Quick start](#quick-start) above for example requests. Request
and response shapes are defined as Pydantic models in `api.py`
(`GenerateRequest`/`GenerateResponse`, `EmbedRequest`/`EmbedResponse`),
which also gives you interactive docs for free at `/docs` once the
service is running.

## Docker

```bash
make docker-build
make docker-run
```

## Observability

Out of scope here beyond the per-response timing fields. Structured
tracing across a full request path matters once this sits behind a
larger system with multiple hops.

## Benchmarks

Same generation job, three real devices: CPU and MPS locally, CUDA on
a Kaggle GPU kernel. Full methodology and an explanation of the
(surprising) result: [`docs/benchmarks.md`](docs/benchmarks.md).

Live Kaggle kernel (public, re-runnable):
https://www.kaggle.com/code/maktub83/transformers-inference-api-gpu-benchmark

## Results

- CPU: **196.1 tokens/second** average
- MPS (Apple GPU): **118.1 tokens/second** average
- CUDA (Kaggle Tesla P100): **115.7 tokens/second** average

CPU wins here. See [Benchmarks](#benchmarks) for why: this is a
batch-size-1, greedy-decoding workload on a small model, exactly the
regime where GPU dispatch overhead outweighs the compute it saves.

## Lessons learned

- Loading a model is the expensive operation (~1 second here), not
  running it. A service that reloads the model per-request instead of
  once at startup would look catastrophically slow for reasons that
  have nothing to do with the model itself.
- GPUs are not automatically faster. Small model, batch size 1,
  sequential token-by-token decoding: CPU won every single comparison
  in this repo's benchmarks. Scale (batch size, model size, or both)
  is what makes a GPU's advantage show up.
- Pinning one dependency's version without checking what else depends
  on it can break things in a new way. See
  [`docs/benchmarks.md`](docs/benchmarks.md#errata-encountered-while-producing-these-numbers)
  for the `torch`/`torchvision` mismatch this caused on Kaggle.

## Roadmap

- [ ] Add batching support to `/generate` so multiple prompts can
      share one forward pass
- [ ] Swap `distilgpt2` for a larger, more capable model and re-run
      the same benchmark to see where the CPU/GPU crossover happens
- [ ] Add request-level tracing instead of just per-call timing

## License

MIT. See [LICENSE](LICENSE).

---

Part of the **AI Architect Stack** series by
[Juan Manuel Castillo Pinto](https://juancastillo.bio): a hands-on
tour of the tools behind production AI systems, covering model
training, LLM engineering, agents, RAG, MLOps, serving, distributed
computing, and observability. Article for this repo:
*[link added once published on juancastillo.bio]*.
