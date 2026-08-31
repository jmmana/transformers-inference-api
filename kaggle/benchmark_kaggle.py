"""Standalone benchmark script for Kaggle GPU. Self-contained on purpose,
same reasoning as the PyTorch article's Kaggle script: only this one
file gets pushed by the script-kernel API. Source of truth is the repo:
https://github.com/jmmana/transformers-inference-api
"""

import json
import subprocess
import sys
import time


def _ensure_compatible_torch() -> None:
    """Same fix documented in the PyTorch article of this series: Kaggle's
    default GPU image can assign a Tesla P100 whose preinstalled torch
    build doesn't ship Pascal (sm_60) kernels.
    """
    subprocess.run(
        [
            sys.executable, "-m", "pip", "install", "--quiet",
            "torch==2.3.1", "torchvision==0.18.1",
            "--index-url", "https://download.pytorch.org/whl/cu121",
        ],
        check=True,
    )


_ensure_compatible_torch()

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

PROMPTS = [
    "The future of artificial intelligence is",
    "In machine learning, the most important concept is",
    "PyTorch and Transformers work together by",
]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    print(f"device={device} gpu_name={gpu_name} torch={torch.__version__}")

    tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
    model = AutoModelForCausalLM.from_pretrained("distilgpt2").to(device)
    model.eval()
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    results = []
    for prompt in PROMPTS:
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        prompt_tokens = inputs["input_ids"].shape[1]

        start = time.perf_counter()
        with torch.no_grad():
            output_ids = model.generate(
                **inputs, max_new_tokens=50, do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        elapsed = time.perf_counter() - start

        completion_tokens = output_ids.shape[1] - prompt_tokens
        tps = completion_tokens / elapsed if elapsed > 0 else 0.0
        results.append({
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_time_s": elapsed,
            "tokens_per_second": tps,
        })
        print(f"  prompt_tokens={prompt_tokens} completion_tokens={completion_tokens} "
              f"time={elapsed:.2f}s tok/s={tps:.1f}")

    avg_tps = sum(r["tokens_per_second"] for r in results) / len(results)
    summary = {"device": str(device), "gpu_name": gpu_name, "avg_tokens_per_second": avg_tps, "runs": results}

    with open("/kaggle/working/kaggle_gpu_benchmark.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"AVG_TOKENS_PER_SECOND={avg_tps:.1f}")


if __name__ == "__main__":
    main()
