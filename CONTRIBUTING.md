# Contributing

- Keep changes additive; do not rewrite stable subsystems.
- Run `python -m pytest -q` before opening a change.
- Add tests for new behavior and update `V10_CAPABILITY_MATRIX.md`.
- Mark experimental capabilities explicitly; never present a design as implemented.
- Use type hints, deterministic seeds and no hard-coded credentials.
- Document every schema migration with `CREATE TABLE IF NOT EXISTS`.
