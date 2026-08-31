.PHONY: install serve test benchmark docker-build docker-run

install:
	python3.12 -m venv .venv
	. .venv/bin/activate && pip install -r requirements.txt && pip install -e .

serve:
	uvicorn transformers_inference_api.api:app --reload --port 8000

test:
	pytest -v

benchmark:
	python scripts/benchmark.py auto

docker-build:
	docker build -t transformers-inference-api .

docker-run:
	docker run --rm -p 8000:8000 transformers-inference-api
