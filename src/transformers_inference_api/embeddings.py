"""Sentence embeddings via mean-pooling a base encoder's hidden states.

`transformers` alone doesn't ship a dedicated "embedding model" class;
mean-pooling the last hidden layer, masked so padding doesn't count,
is the standard technique for turning an encoder like BERT into a
sentence-embedding model without extra dependencies.
"""

from __future__ import annotations

import torch
from transformers import AutoModel, AutoTokenizer

from transformers_inference_api.config import EMBEDDING_MODEL, resolve_device


class Embedder:
    def __init__(self, model_name: str = EMBEDDING_MODEL, device: str = "auto") -> None:
        self.device = resolve_device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

    def embed(self, text: str) -> list[float]:
        inputs = self.tokenizer(
            text, return_tensors="pt", truncation=True, padding=True
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)

        # outputs.last_hidden_state: (batch, seq_len, hidden_size)
        token_embeddings = outputs.last_hidden_state
        attention_mask = inputs["attention_mask"].unsqueeze(-1).expand(
            token_embeddings.size()
        ).float()

        summed = (token_embeddings * attention_mask).sum(dim=1)
        counted = attention_mask.sum(dim=1).clamp(min=1e-9)
        mean_pooled = summed / counted

        return mean_pooled[0].cpu().tolist()
