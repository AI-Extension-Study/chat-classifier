# taxonomy

The prompts pasted into ChatGPT, and their smoke tests. The labels are those of Chatterji et al. (2025), "How People Use ChatGPT" (NBER w34255), Appendix A.

| File | What it is |
|---|---|
| `label-batch-prompt.txt` | The label paste. Transcripts first (`{{ITEMS}}`), then the paper's three Appendix A prompts (work A.1, intent A.2, topic A.3 with its 24 categories and their examples), then the reply format: `BATCH,<id>`, one `n,work,intent,topic` line per item, `END,<count>`. |
| `generate-batch-prompt.txt` | The generator paste for the training cells (`{{CELLS}}`). Each cell is written once per chatbot; the reply holds a `<<<CHAT cell platform>>>` block or a `SKIP` line per cell and chatbot, then `END,<count>`. |
| `generate-batch-prompt.test.txt` | The generator paste for the test cells: the same rules in other words, so the test chats come from instruction wording the training chats never saw. Only its WHAT TO WRITE section differs from the training template. The first line stays, since a paste that starts like a prompt is refused as one (`taxonomy.PROMPT_OPENINGS`), and the REPLY FORMAT and CATEGORIES sections stay byte for byte, so one parser reads replies to both. |
| `label-batch-smoke-test.txt` | Five made-up items in the label paste, batch `smoke-test-1`. |
| `label-batch-smoke-test.reply.txt` | ChatGPT's reply to it (2026-11-30, "medium" mode). |
| `generate-batch-smoke-test.txt` | Two cells in the training generator paste, batch `gen-smoke-test-1`. |
| `generate-batch-smoke-test.reply.txt` | ChatGPT's reply to it (2026-11-30, "medium" mode): 8 conversations. |

The Appendix A text in `label-batch-prompt.txt` was rebuilt from the paper's PDF (`misc/w34255.pdf` in the home): extracted with `pdftotext -layout`, then line-wrap markers, page breaks and split accents removed. The generator templates' CATEGORIES section repeats the 24 one-line category descriptions of that prompt's topic task.

The three templates are pinned by sha256 in `PINNED` in `train/chatcls/taxonomy.py`, and `load_prompt` refuses a file whose hash differs. An edit needs a new pin there and a line in the design doc (`docs/superpowers/specs/2026-11-30-chat-classifier-design.md`). The smoke files are not pinned: the tests rebuild each smoke paste byte for byte and parse each smoke reply.
