"""Measure real generation latency/throughput on the local device."""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from transformers_inference_api.generation import Generator  # noqa: E402

PROMPTS = [
    "The future of artificial intelligence is",
    "In machine learning, the most important concept is",
    "PyTorch and Transformers work together by",
]


def main(device: str) -> None:
    print(f"loading model on device={device}...")
    load_start = time.perf_counter()
    generator = Generator(device=device)
    load_time = time.perf_counter() - load_start
    print(f"model loaded in {load_time:.2f}s on {generator.device}")

    results = []
    for prompt in PROMPTS:
        result = generator.generate(prompt, max_new_tokens=50)
        results.append(
            {
                "prompt": prompt,
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.completion_tokens,
                "total_time_s": result.total_time_s,
                "tokens_per_second": result.tokens_per_second,
            }
        )
        print(
            f"  prompt_tokens={result.prompt_tokens} "
            f"completion_tokens={result.completion_tokens} "
            f"time={result.total_time_s:.2f}s "
            f"tok/s={result.tokens_per_second:.1f}"
        )

    avg_tps = sum(r["tokens_per_second"] for r in results) / len(results)
    summary = {
        "device": str(generator.device),
        "load_time_s": load_time,
        "avg_tokens_per_second": avg_tps,
        "runs": results,
    }

    out_path = Path(f"benchmark_{device}.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"avg_tokens_per_second={avg_tps:.1f}")
    print(f"saved to {out_path}")


if __name__ == "__main__":
    device = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    main(device)
