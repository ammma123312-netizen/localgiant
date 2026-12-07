---
name: lg-ship
description: Checklist before committing LocalGiant changes: tests, consistency of numbers between README/REPORT/code, docs language, and pushing to the working branch. Use before every commit and push in this repository.
---

# Before you commit

1. `python -m pytest -q`: all green. New behavior has a test (the toy GGUF writer in
   tests/test_localgiant_core.py builds models; `_RangeHandler` serves them over HTTP).
2. Numbers agree everywhere: every speed or disk figure in README.md matches REPORT.md, and
   REPORT.md matches the bench JSON. Code defaults (serve.py, plan.py constants) match what the
   report says is the default.
3. Lossless claims: anything new that is on by default keeps `identical_text_across_arms: true`.
4. Docs: README.md and docs/localgiant/*.md are Arabic with an English summary in README;
   new commands appear in README's command table and in `localgiant/__main__.py`'s docstring.
5. Nothing hosted: no workflow runs a model; no code depends on free third-party compute.
6. No secrets, no personal data, no model identifiers in commits or files.
7. Commit with a message that says what changed and why (measured numbers if any), then
   `git push -u origin <working branch>`. Do not open a pull request unless asked.
