# Installation

Python 3.11+ (tested on 3.14). Core has no GPU requirement.

```powershell
cd cognitive-mmu
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
pip install -e ".[api]"           # uploads/API
pip install -e ".[embeddings]"    # optional dense retrieval
pip install -e ".[runtime]"       # optional transformers/torch
```

Verify: `python -m pytest -q` and `python -m app.main runtime status`.
Copy `.env.example` to `.env` and export variables in your shell.
