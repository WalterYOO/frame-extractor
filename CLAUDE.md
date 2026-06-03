# CLAUDE.md

This file guides Claude (claude.ai/code) when working with code in this repository.

## Python & Environment

- Python 3.12+ managed by **uv**
- 包索引：清华源 `https://pypi.tuna.tsinghua.edu.cn/simple`（配置于 `pyproject.toml` `[tool.uv.index]`）
- Activate: `uv venv && source .venv/bin/activate` (or use `uv run` prefix)
- Install deps: `uv add <package>`, dev deps: `uv add --dev <package>`
- Never `pip install`; always use `uv`
- Update lock: `uv lock`, sync: `uv sync`

## Code Quality

- **Ruff** for linting and formatting (replaces black + isort + flake8)
  - Format: `uv run ruff format`
  - Lint: `uv run ruff check`
  - Fix auto-fixable: `uv run ruff check --fix`
  - Config in `pyproject.toml` `[tool.ruff]` section
- **basedpyright** for type checking
  - Run: `uv run basedpyright`
  - Config in `pyproject.toml` `[tool.basedpyright]` section

## Before Committing

1. `uv run ruff format .`  // format
2. `uv run ruff check --fix .`  // lint + auto-fix
3. `uv run basedpyright`  // type check
4. Ensure all three pass before proposing a commit

## Project Structure

Source code lives in `src/frame_extractor/` (src layout). Tests in `tests/`.
