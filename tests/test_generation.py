import pytest

from transformers_inference_api.generation import Generator


@pytest.fixture(scope="module")
def generator():
    return Generator(device="cpu")


def test_generate_returns_more_tokens_than_prompt(generator):
    result = generator.generate("The weather today is", max_new_tokens=10)

    assert result.completion_tokens > 0
    assert result.completion_tokens <= 10
    assert result.prompt_tokens > 0


def test_generate_text_contains_prompt(generator):
    result = generator.generate("Machine learning is", max_new_tokens=5)

    assert result.text.startswith("Machine learning is")


def test_generate_reports_positive_throughput(generator):
    result = generator.generate("Hello", max_new_tokens=8)

    assert result.total_time_s > 0
    assert result.tokens_per_second > 0
