.PHONY: install db eval gate seed health dashboard test lint fmt

DATASET  := datasets/ci-triage-v1.yaml
BASELINE := datasets/baselines/ci-triage-v1.heuristic-v1.two_step.json

install:        ## install with every extra, editable
	pip install -e ".[all]"

db:             ## start PostgreSQL and apply migrations
	docker compose up -d postgres
	llm-evals db upgrade

eval:           ## run the eval suite with the rule-based baseline and store it
	llm-evals run --dataset $(DATASET)

gate:           ## what CI runs: evaluate, then compare against the committed baseline
	llm-evals run --dataset $(DATASET) --no-db --export reports/candidate.json --report reports/eval.md
	llm-evals compare --candidate reports/candidate.json --baseline $(BASELINE)

seed:           ## a month of synthetic CI history for the dashboard
	llm-evals seed-demo

health:
	llm-evals health

dashboard:
	llm-evals dashboard

test:
	pytest

lint:
	ruff format --check .
	ruff check .
	mypy

fmt:
	ruff format .
	ruff check --fix .
