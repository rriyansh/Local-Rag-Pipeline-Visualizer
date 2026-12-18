# Contributing to Local RAG Pipeline Visualizer

Install Python 3.12 and create a virtual environment. The tests check text cleaning, input preparation, and the Streamlit workbench without downloading or running Ollama models:

```sh
python -m pip install -r requirements-dev.txt
python -m compileall -q *.py tests
python -m pytest -q
```

Follow the [local setup](README.md#run-the-local-streamlit-app) when a change needs real Ollama inference. Keep pull requests focused, list the checks you ran, and add a regression for bug fixes. Use synthetic examples only; do not commit private corpora, `.env`, or Chroma state.

For an index-building test, use a copy of the sample FAQ and a separate
`CHROMA_DIR`. The Knowledge base rebuild can rewrite the configured FAQ source,
and `data/faq.txt` is tracked. Check `git diff -- data/faq.txt` before pushing so
local test edits or customer records don't replace the sample.
