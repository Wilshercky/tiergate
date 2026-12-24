.PHONY: sync fix lint typecheck test e2e check hooks

sync:
	uv sync --dev

fix:
	uv run --frozen ruff check --fix .
	uv run --frozen ruff format .

lint:
	uv run --frozen ruff check .
	uv run --frozen ruff format --check .
	uv run --frozen python scripts/check_cleanroom.py

typecheck:
	uv run --frozen pyright

test:
	env -u GEMINI_API_KEY uv run --frozen pytest

e2e:
	env -u GEMINI_API_KEY uv run --frozen pytest -m e2e

check: lint typecheck test

hooks:
	uv run --frozen pre-commit install --hook-type pre-commit --hook-type pre-push
