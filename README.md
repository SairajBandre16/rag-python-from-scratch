# Build RAG in Python from Scratch with Ollama (Tested)

Build RAG in Python from scratch with Ollama and NumPy, no framework. Tested on 36 questions: what k changes, citations, and getting \"I don't know\" answers.

Full walkthrough, explanations and test results: [Build RAG in Python from Scratch with Ollama (Tested)](https://ctrlautomate.dev/blog/rag-python-from-scratch)

## Files

- `evaluate.py`
- `questions.py`
- `rag.py`

## Install

```bash
pip install -r requirements.txt
```

## Tested with

Python 3.14.6, Python 3.11.18, Ollama 0.40.21, ollama-python 0.6.5, numpy 2.5.5, nomic-embed-text v1.5, Qwen3 1.7B Q4_K_M, Linux (tested 2026-12-19).

## Notes

- Read the post before running anything: it explains the settings, limits and safe defaults.
- Secrets come from environment variables. Never commit a `.env` file.

More code from the blog: [ctrlautomate-code](https://github.com/SairajBandre16/ctrlautomate-code). Blog: [Ctrl+Automate](https://ctrlautomate.dev).

## License

MIT
