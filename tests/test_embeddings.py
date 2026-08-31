import pytest

from transformers_inference_api.embeddings import Embedder


@pytest.fixture(scope="module")
def embedder():
    return Embedder(device="cpu")


def test_embed_returns_fixed_dimension_vector(embedder):
    vector = embedder.embed("PyTorch is a deep learning framework.")

    assert len(vector) == 768  # distilbert-base-uncased hidden size


def test_similar_sentences_are_closer_than_unrelated_ones(embedder):
    import math

    def cosine(a, b):
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(y * y for y in b))
        return dot / (norm_a * norm_b)

    a = embedder.embed("The cat sat on the mat.")
    b = embedder.embed("A cat was sitting on a rug.")
    c = embedder.embed("Quarterly revenue exceeded analyst expectations.")

    assert cosine(a, b) > cosine(a, c)
