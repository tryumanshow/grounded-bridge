# Contributing

Set up with `uv sync`, then run the same checks as CI before you push:

```bash
uv run pytest -q
uv run ruff check . && uv run ruff format --check .
uv run mypy
uv run pip-audit --skip-editable
```

`uvx pre-commit install` runs the linters, mypy and the tests on every commit.

- Code lives in one folder per responsibility under `src/grounded_bridge/`. `method/` holds the steps of the paper and `method/reranker.py` puts them in order. It asks a model, a tagger and an encoder only through the protocols in `core/contracts.py`.
- A new model, tagger or encoder is one file in `adapters/`. A new method to compare with is one file in `baselines/` that offers `rerank`.
- What a model is told is in `prompts/`, word for word from the appendix of the paper where it gives the words.
- Constants live in `core/config.py` or beside their only use, each with a comment that says where the value comes from: the section of the paper, the authors' code, or our choice and its reason.
- `require_*` refuses an argument with an error that names it.
- Tests in `tests/spec/` were written from the paper before the code. Do not change them to make code pass.
