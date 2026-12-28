# Contributing

Issues and pull requests are welcome. For anything larger than a fix, open an issue first so the
approach can be agreed before you write it.

## Setup and checks

Python 3.12 and [uv](https://docs.astral.sh/uv/):

```
uv sync --dev --extra embed --extra mcp --extra proxy
uv run ruff check . && uv run ruff format --check .
uv run mypy src
uv run pytest
```

CI runs the same four checks on Ubuntu and Windows for every pull request.

## Rules

- Branch off `main`; one topic per pull request.
- Add a dated line to `CHANGELOG.md` under "Unreleased" for anything a user would notice.
- Tests cover the algorithmic core (segmentation, supersession, scoring, selection, session
  forking). Thin CLI glue needs only a smoke test.
- Read [docs/DESIGN.md](docs/DESIGN.md) before changing the algorithm, and
  [CLAUDE.md](CLAUDE.md) for the layout and the conventions the code follows.
- Never commit real session logs or anything under `data/`. Session fixtures are synthetic and
  re-recorded with `tests/session_recorder.py`.
- `uv run pytest -m live` runs opt-in tests against the real `claude` and `codex` CLIs. It needs
  both logged in and spends a little API use, so CI does not run it.

## Reporting a bug

Include the `loosy-goose` version or commit, your OS, the command you ran and the error. Do not
attach a real session log: it holds your code and conversations. A small synthetic transcript
that reproduces the problem is best.
