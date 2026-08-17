# Contributing

## Setup

```bash
git clone https://github.com/Jayden04260/local-rag.git
cd local-rag
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
```

`llama-cpp-python` may build from source on Windows if no prebuilt wheel
matches your Python version - that's expected, not a broken install,
and can take 10-15 minutes.

## Running checks

```bash
pytest -v
ruff check .
```

Both run in CI on every push and pull request.

## Notes for contributors

- `llm.py`'s actual generation path needs a downloaded GGUF model (see
  README "Setup") and isn't unit tested directly for that reason - keep
  new logic that needs testing in pure functions (like `chunk_text`,
  `VectorIndex.search`, `build_prompt`) that don't need the model loaded.
- Keep dependencies in `requirements.txt` minimal; add dev-only tools to
  `requirements-dev.txt`.
