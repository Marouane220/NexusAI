LINT_PATHS = src tests

install:
	uv sync --locked

run:
	uv run nexusai

unit-tests:
	uv run pytest -v

generate-openapi-doc:
	uv run python -m nexusai.api.doc.generate_api_doc

run-phase-01:
	cd examples/phase-01 && uv run uvicorn main:app --reload

test-phase-01:
	cd examples/phase-01 && uv run pytest -v

uv-sync:
	uv sync

format:
	uv run ruff check --fix $(LINT_PATHS)
	uv run ruff format $(LINT_PATHS)

lint: ruff mypy deptry

ruff:
	uv run ruff check $(LINT_PATHS)
	uv run ruff format --check $(LINT_PATHS)

mypy:
	uv run mypy $(LINT_PATHS)

deptry:
	uv run deptry src

.PHONY: install run unit-tests generate-openapi-doc run-phase-01 test-phase-01 uv-sync format lint ruff mypy deptry
