# Benchmarks

Same generation job (same model, same 3 prompts, same `max_new_tokens=50`,
greedy decoding, batch size 1) run on three real devices. Every number
here came from actually running this repo's code.

## Methodology

| Field | Value |
|---|---|
| Model | `distilgpt2` |
| Decoding | greedy (`do_sample=False`), `max_new_tokens=50` |
| Batch size | 1 (single request at a time, no batching) |
| Framework | `transformers==5.16.1`, PyTorch 2.13.0 (local), 2.3.1+cu121 (Kaggle) |
| Prompts | 3 short prompts, 6-9 tokens each |

## Results

| Device | Hardware | Avg tokens/second |
|---|---|---|
| CPU | Apple Silicon (local) | 196.1 |
| MPS | Apple Silicon GPU (local) | 118.1 |
| CUDA | Tesla P100-PCIE-16GB (Kaggle) | 115.7 |

Raw output: [`docs/benchmark_cpu.json`](benchmark_cpu.json),
[`docs/benchmark_mps.json`](benchmark_mps.json),
[`kaggle/kaggle_gpu_benchmark.json`](../kaggle/kaggle_gpu_benchmark.json).
Live kernel: https://www.kaggle.com/code/maktub83/transformers-inference-api-gpu-benchmark

## What this does (and doesn't) show

CPU beat both GPUs here, and that is the interesting result, not a
mistake. Greedy, batch-size-1 autoregressive generation issues one
tiny matrix multiply per token, waits for it, then issues the next
one. On a GPU, each of those tiny operations pays a fixed dispatch and
kernel-launch overhead (getting work onto the device, waiting for the
result back) that costs more than the operation itself saves compared
to just running it on CPU. GPUs win decisively once you either batch
many requests together or use a large enough model that the per-token
compute genuinely dominates the dispatch overhead; a 500M-ish-parameter
generation of a few dozen tokens for one request at a time is exactly
the regime where they don't. This is not a claim that "CPU beats GPU
for LLM inference" in general: it is a demonstration of why serving
frameworks built for concurrency exist, and why the numbers only mean
anything alongside the exact model, batch size, and decoding strategy
that produced them.

## Errata encountered while producing these numbers

Downgrading `torch` on Kaggle to reach a build with Pascal-GPU support
(Kaggle's default GPU image can assign a Tesla P100, whose preinstalled
`torch` build lacks the right compiled kernels) broke on the first
attempt here with a different error:

```text
AttributeError: module 'torch.library' has no attribute 'register_fake'
...
ModuleNotFoundError: Could not import module 'GPT2LMHeadModel'.
```

Cause: the script pinned `torch==2.3.1` but left Kaggle's newer
preinstalled `torchvision` in place. `transformers` imports
`torchvision` opportunistically as part of its lazy module loading,
and that newer `torchvision` calls a `torch.library` API that doesn't
exist in the older `torch`. Fix: pin `torchvision==0.18.1` alongside
`torch==2.3.1`, matching versions instead of only downgrading one of
the two. See `_ensure_compatible_torch()` in
[`kaggle/benchmark_kaggle.py`](../kaggle/benchmark_kaggle.py).
