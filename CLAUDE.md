# chat-classifier

Rules for any session working here, on top of the home's CLAUDE.md.

- No participant data in this repo, ever (IRB). Nothing here reads the home's `data/raw/`. The only bridge is `train/config/platform_lengths.json`: per-platform quantiles, participant and chat counts per platform, and the names of the pull folders (aggregates, with no identifiers and no text), written by the home script `scripts/classifier/length_quantiles.py`.
- Labels and synthetic chats come from DeepSeek's API: `deepseek-flash` with thinking off, sent by `./bin/paste api-run --budget USD` (user, 2026-12-01, who reopened the no-API rule for this). The key is in the macOS Keychain (service `chat-classifier-deepseek`) or `$DEEPSEEK_API_KEY`, never in a file, a log or git. Only WildChat chats and synthetic chats are sent. v3 also uses Anthropic's Message Batches API through the `anthropic` SDK, key in Keychain service `chat-classifier-anthropic` (account `chat-classifier`) or `$ANTHROPIC_API_KEY`, under the caps in `train/config/v3_budget.json`; only WildChat, public search queries and synthetic chats are sent. The Claude in Chrome runner page (`RUN.html`, ChatGPT Instant) stays as the fallback. Never the team's own Claude accounts.
- Python runs in the conda env `chat-classifier`: `cd train && conda run -n chat-classifier python ...`. Tests: `cd train && conda run -n chat-classifier python -m pytest -q`.
- Data stays out of git: `data/` is ignored except `data/MANIFEST.json`. A frozen pool is never rewritten. Test pools never feed training or model choice.
- Prompt files in `taxonomy/` are pinned by sha256 in `train/chatcls/taxonomy.py`. Changing one means a new pin and a line in the design doc.
- Commits: during the labelling-pipeline build, commits to its feature branch need no ask each time (user, 2026-11-30); otherwise ask first. Pushing and pull requests always need the user's yes. No Claude attribution in commits or PRs.
- Docs follow the home writing rules: plain and direct, no em dashes.
- Design: `docs/superpowers/specs/2026-11-30-chat-classifier-design.md` (v1) and `docs/superpowers/specs/2026-12-02-classifier-v3-design.md` (v3). Plans: `docs/superpowers/plans/2026-11-30-labelling-pipeline.md`, `docs/superpowers/plans/2026-12-01-classifier-v1.md` and `docs/superpowers/plans/2026-12-02-classifier-v3.md`.
- Status (2026-12-03): v3's pick, candidate B, fails its bar on rule 1 and stays out of the extension until the team has looked at why (`reports/v3/report.md`, the v3 design's Result section).
