# taxonomy

The prompts the labelling and generating models get, and their smoke tests. v1's labels are those of Chatterji et al. (2025), "How People Use ChatGPT" (NBER w34255), Appendix A. v3's are the five main labels and the Commercial flag of the v3 design (`docs/superpowers/specs/2026-12-02-classifier-v3-design.md`).

| File | What it is |
|---|---|
| `label-batch-prompt.txt` | The label paste. Transcripts first (`{{ITEMS}}`), then the paper's three Appendix A prompts (work A.1, intent A.2, topic A.3 with its 24 categories and their examples), then the reply format: `BATCH,<id>`, one `n,work,intent,topic` line per item, `END,<count>`. |
| `generate-batch-prompt.txt` | The generator paste for the training cells (`{{CELLS}}`). Each cell is written once per chatbot; the reply holds a `<<<CHAT cell platform>>>` block or a `SKIP` line per cell and chatbot, then `END,<count>`. |
| `generate-batch-prompt.test.txt` | The generator paste for the test cells: the same rules in other words, so the test chats come from instruction wording the training chats never saw. Only its WHAT TO WRITE section differs from the training template. The first line stays, since a paste that starts like a prompt is refused as one (`taxonomy.PROMPT_OPENINGS`), and the REPLY FORMAT and CATEGORIES sections stay byte for byte, so one parser reads replies to both. |
| `label-batch-smoke-test.txt` | Five made-up items in the label paste, batch `smoke-test-1`. |
| `label-batch-smoke-test.reply.txt` | ChatGPT's reply to it (2026-11-30, "medium" mode). |
| `generate-batch-smoke-test.txt` | Two cells in the training generator paste, batch `gen-smoke-test-1`. |
| `generate-batch-smoke-test.reply.txt` | ChatGPT's reply to it (2026-11-30, "medium" mode): 8 conversations. |
| `v3-label-prompt.txt` | v3's label prompt. Conversations first (`{{ITEMS}}`), then the design's five rules in order, each naming its label with the design's examples, the hard cases, the Commercial flag, and the reply format: `BATCH,<id>`, one `n,main,commercial` line per item, `END,<count>`. |
| `v3-label-smoke-test.txt` | Five made-up items in v3's label paste, batch `v3-smoke-test-1`. |
| `v3-label-smoke-test.reply.txt` | A reply to it written by hand (2026-12-02), not a model's: the labels the design's rules give. |
| `v3-generate-prompt.txt` | v3's generator paste for the training cells, which DeepSeek flash writes. It is `generate-batch-prompt.txt` with four changes: the need is a kind (one of the five main labels), the Commercial flag and a life area, and the last message must clearly fit both; right after that, what each kind's last message must be, and where a style note goes when it cannot fit that message (2026-12-03, after the first training paste ended several cells on another kind); the reply format's example says CELL_ID, the cell's own id, where v1's says c0001 (2026-12-02, after the full training run lost 31 pastes to copied example ids); and a KINDS section replaces CATEGORIES. |
| `v3-generate-prompt.test.txt` | The same for the test cells, which Claude Haiku 5.5 writes: `generate-batch-prompt.test.txt` with the same four changes, the first two in its own wording. Its REPLY FORMAT and KINDS sections are byte for byte the training template's, so one parser reads replies to both. |
| `v3-generate-smoke-test.txt` | Two cells in v3's training generator paste, batch `v3-gen-smoke-test-1`. |

The Appendix A text in `label-batch-prompt.txt` was rebuilt from the paper's PDF (`misc/w34255.pdf` in the home): extracted with `pdftotext -layout`, then line-wrap markers, page breaks and split accents removed. v1's generator templates' CATEGORIES section repeats the 24 one-line category descriptions of that prompt's topic task. v3's KINDS section repeats rules 1 to 5 of `v3-label-prompt.txt`, each up to `Examples:` with its examples in parentheses.

The templates are pinned by sha256 in `PINNED` in `train/chatcls/taxonomy.py`, and `load_prompt` refuses a file whose hash differs. An edit needs a new pin there and a line in the design doc: `docs/superpowers/specs/2026-11-30-chat-classifier-design.md` for v1's prompts, `docs/superpowers/specs/2026-12-02-classifier-v3-design.md` for the `v3-` ones. The smoke files are not pinned: the tests rebuild each smoke paste byte for byte and parse each smoke reply.
