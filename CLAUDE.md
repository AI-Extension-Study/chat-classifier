# chat-classifier

Rules for any session working here, on top of the home's CLAUDE.md.

- No participant data in this repo, ever (IRB). Nothing here reads the home's `data/raw/`. The only bridge is `train/config/platform_lengths.json`: per-platform quantiles, written by the home script `scripts/classifier/length_quantiles.py`.
- Never label or generate chats with the team's Claude accounts or any API (user, 2026-11-30). Labels and synthetic chats come from ChatGPT "medium" mode, pasted by hand into a new temporary chat per batch.
- Python runs in the conda env `chat-classifier`: `cd train && conda run -n chat-classifier python ...`. Tests: `cd train && conda run -n chat-classifier python -m pytest -q`.
- Data stays out of git: `data/` is ignored except `data/MANIFEST.json`. A frozen pool is never rewritten. Test pools never feed training or model choice.
- Prompt files in `taxonomy/` are pinned by sha256 in `train/chatcls/taxonomy.py`. Changing one means a new pin and a line in the design doc.
- Commits: during the labelling-pipeline build, commits to its feature branch need no ask each time (user, 2026-11-30); otherwise ask first. Pushing and pull requests always need the user's yes. No Claude attribution in commits or PRs.
- Docs follow the home writing rules: plain and direct, no em dashes.
- Design: `docs/superpowers/specs/2026-11-30-chat-classifier-design.md`. Plan: `docs/superpowers/plans/2026-11-30-labelling-pipeline.md`.
