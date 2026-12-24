.PHONY: sync fix lint typecheck test e2e check hooks frontier

sync:
	uv sync --dev

fix:
	uv run --frozen ruff check --fix .
	uv run --frozen ruff format .

lint:
	uv run --frozen ruff check --output-format=concise .
	uv run --frozen ruff format --check .
	uv run --frozen python scripts/check_cleanroom.py
	uv run --frozen python scripts/check_harness.py

typecheck:
	uv run --frozen pyright

test:
	env -u GEMINI_API_KEY uv run --frozen pytest -q --tb=short

e2e:
	env -u GEMINI_API_KEY uv run --frozen pytest -q --tb=short -m e2e

check: lint typecheck test

hooks:
	uv run --frozen pre-commit install --hook-type pre-commit --hook-type pre-push

frontier:
	gh api 'repos/Wilshercky/tiergate/issues?state=open&labels=ready-for-agent&per_page=100' --jq '[.[] | select(.pull_request == null and (.issue_dependencies_summary.blocked_by // 0) == 0 and (.sub_issues_summary.total // 0) == (.sub_issues_summary.completed // 0))] | sort_by(.number) | .[] | "#\(.number)\t\(.title)"'
