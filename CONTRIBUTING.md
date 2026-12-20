# Contributing

This started as a solo learning project (see `README.md` for the full,
honest development history, including negative results) and is maintained
by a single author, but issues and pull requests from anyone are welcome.

## Reporting a bug or requesting a feature

Please open a GitHub issue. Useful things to include:

- what you ran (the exact `scripts/extract_features.py` or
  `scripts/classify.py` command) and what dataset/feature CSV you used
- what you expected vs. what happened
- your Python version and whether `MLstatkit` was installed (it is
  optional — see the comment in `requirements.txt`)

## Making a change

1. Fork the repository and create a branch from `main`.
2. Install dev dependencies: `pip install -r requirements-dev.txt` (this
   intentionally skips the optional `MLstatkit` dependency so the test
   suite also exercises the hand-written DeLong's-test fallback in
   `scripts/classify.py`).
3. Run `pytest tests/ -v` and make sure everything passes before and after
   your change.
4. If you change behaviour in `scripts/`, add or update a test under
   `tests/` covering it. If you change a documented result or limitation,
   update the relevant section of `README.md` rather than deleting the
   surrounding discussion — this project's documentation style is to keep
   a running, honest record of what changed and why (including negative
   or inconclusive results), not just the current numbers.
5. Open a pull request describing what changed and, if relevant, why.

## Code style

Plain, readable Python; no particular style tool is enforced yet. Comments
in this codebase are mostly in Traditional Chinese, explaining *why* a
design choice was made (not restating what the code already says); feel
free to write new comments in English or Chinese.

## License

By contributing, you agree that your contribution will be licensed under
this project's MIT license (see `LICENSE`).
