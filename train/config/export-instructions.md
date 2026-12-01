# Round {{ROUND}}: {{N_BATCHES}} batches for Claude on the web

This folder holds {{N_BATCHES}} batches: {{N_GEN}} ask Claude to write example chats (ids starting with G) and {{N_LABEL}} ask it to label chats (ids starting with L). Each batch is one message for one new chat.

## Set up once

- Sign in to claude.ai with the test account. Never use a team member's own account.
- In the model menu pick Sonnet, turn extended thinking off, and use that same model for every batch.
- Turn off memory, and any setting that lets Claude see past chats, if the account has them.

## For each batch, in any order

1. Open a new chat. **Never put two batches in one chat:** each reply must come from a chat that has seen nothing else.
2. Paste the batch's whole text as your message, unchanged, and send it. The text is in `batches/<id>.txt`, or between its `BEGIN` and `END` lines in `ALL.md` (leave those two lines out). A long paste may turn into an attachment; that is fine.
3. Wait until the reply is finished. Copy its code block with the code block's copy button. If the reply has several code blocks, or Claude stopped and you pressed Continue, copy every part, in order.
4. Add what you copied to the end of the output file, then a blank line.

If Claude asks whether to go on, say yes. If it refuses, or answers without a code block, add the line `REFUSED,<id>` to the output file and go on. If it names the item or cell it will not do (for example "item 17"), add that number: `REFUSED,<id>,17`. Refused and missing batches come back in the next round.

## The output file

One plain text file (`.txt` or `.md`), any name.

- First line: `MODEL: ` and the model's name as the menu shows it, for example `MODEL: Claude Sonnet 4.5`.
- Then every reply, one after another, in any order. Each reply starts with its `BATCH,` line, as Claude writes it.

Send the file back as it is.
