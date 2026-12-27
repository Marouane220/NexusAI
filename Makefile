.PHONY: run test generate-api-doc run-phase-01 test-phase-01

run:
	uv run nexusai

test:
	uv run pytest -v

generate-opena-api-doc:
	uv run python -m nexusai.api.doc.generate_api_doc

run-phase-01:
	cd examples/phase-01 && uv run uvicorn main:app --reload

test-phase-01:
	cd examples/phase-01 && uv run pytest -v

uv-sync:
	uv sync
