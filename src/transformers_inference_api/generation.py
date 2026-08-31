"""Text generation wrapper around a Hugging Face causal LM, with timing."""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from transformers_inference_api.config import GENERATION_MODEL, resolve_device


@dataclass
class GenerationResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    total_time_s: float
    tokens_per_second: float


class Generator:
    """Loads once, generates many times. Loading a model is expensive
    (disk read + deserialization); a real service does this once at
    startup, never per-request.
    """

    def __init__(self, model_name: str = GENERATION_MODEL, device: str = "auto") -> None:
        self.device = resolve_device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name).to(self.device)
        self.model.eval()
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def generate(self, prompt: str, max_new_tokens: int = 50) -> GenerationResult:
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        prompt_tokens = inputs["input_ids"].shape[1]

        start = time.perf_counter()
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        elapsed = time.perf_counter() - start

        completion_tokens = output_ids.shape[1] - prompt_tokens
        text = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)

        return GenerationResult(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_time_s=elapsed,
            tokens_per_second=completion_tokens / elapsed if elapsed > 0 else 0.0,
        )
