# Round {{ROUND}}: {{N_BATCHES}} batches for ChatGPT

You are a Claude Code session with Claude in Chrome. Send every batch in this folder to ChatGPT's Instant model on chatgpt.com, each in a new temporary chat, and collect the replies in `replies.md`. Work through to the end without asking. Stop only for the reasons under "When to stop". If your context is compacted, read this file again (`{{FOLDER}}/INSTRUCTIONS.md`) and carry on: `./run.sh` keeps track of what is done.

Everything is in `{{FOLDER}}` (if the folder has moved, use its new place):

- `batches/<id>.txt`: the {{N_BATCHES}} batches. {{N_GEN}} ask ChatGPT to write example chats (ids starting with G) and {{N_LABEL}} ask it to label chats (ids starting with L).
- `run.sh`: does all the file and clipboard work. Run it from the folder as `./run.sh <command>`; `./run.sh help` lists the commands.
- `replies.md`: the output. Only `run.sh` writes it.
- `ALL.md` and `round.json`: not needed.

## Rules

1. Never read a batch or a reply into your context, and never type one out. Text moves only through the clipboard: `./run.sh copy <id>` puts a batch on it and you press Cmd+V in ChatGPT's message box; ChatGPT's copy button puts a reply on it and `./run.sh save <id>` stores it. Look at a chat only as much as you need to find a button, check the model, or read a short refusal.
2. There is one clipboard. Paste straight after `copy`, and save straight after pressing a copy button, with nothing in between.
3. Change nothing outside this folder, and inside it use only `./run.sh`. Never edit `replies.md`, `batches/` or `.run/` yourself.
4. Each batch gets a new temporary chat: `https://chatgpt.com/?temporary-chat=true`. In a batch's chat, send only the batch, and `continue` when ChatGPT stops partway.
5. One model for the whole run: Instant, picked in ChatGPT's model menu.
6. Leave at least 10 seconds between two sends.

## Set up

1. Run `cd {{FOLDER}} && ./run.sh status`. If `replies.md` exists, you are resuming an earlier run: run `./run.sh release --all`, do steps 2, 3, 4 and 7, check that the model's name is the one on the first line of `status` (stop if not), and go to the loop.
2. Load the Chrome tools in one ToolSearch call: `select:mcp__claude-in-chrome__tabs_context_mcp,mcp__claude-in-chrome__tabs_create_mcp,mcp__claude-in-chrome__tabs_close_mcp,mcp__claude-in-chrome__navigate,mcp__claude-in-chrome__computer,mcp__claude-in-chrome__find,mcp__claude-in-chrome__read_page,mcp__claude-in-chrome__javascript_tool`. Call `tabs_context_mcp`, then open a new tab of your own.
3. Open `https://chatgpt.com/?temporary-chat=true`. Check that you are signed in and that the page says the chat is temporary. A login page or a check that you are human: stop.
4. In the model menu, pick Instant. Note the model's name exactly as the menu shows it, with its version if it shows one.
5. Run `./run.sh model "chatgpt.com <that name>"`. This writes the first line of `replies.md`.
6. Once, in ChatGPT's settings: turn off custom instructions (Personalization), and web search, canvas and code if they can be turned off. Each changes how ChatGPT answers. Note what you changed, and any you could not find; both go in your final report.
7. Test the clipboard both ways with a tiny question:
   - Run `./run.sh selftest-copy`, click the message box and press Cmd+V. Read the box's text with javascript_tool: it should be the question. Send it.
   - When the answer is finished, press the copy button under it and run `./run.sh selftest-save`. It says OK, STILL_PROMPT or UNEXPECTED.

   If either way fails, run `open -a "Google Chrome"` to bring Chrome to the front, and try again. If pasting still fails, stop: there is no other way to get a batch into ChatGPT without reading it. If copying still fails, use the download route (end of the loop) for every reply.
8. Send the largest label batch first: the loop below, with the id that `./run.sh largest` prints in place of step 1. If ChatGPT says the message is too long, or turns the paste into an attached file, stop.

Page hints, true of chatgpt.com in 2025 and possibly changed since: the message box is `#prompt-textarea`, the stop button `[data-testid="stop-button"]`, and each answer is an element with `data-message-author-role="assistant"`. If one has changed, find the new one once and reuse it.

## The loop

Repeat until `./run.sh next` prints `DONE`:

1. `./run.sh next` prints the id to send. `WAIT` means the rest are in flight in your other tabs.
2. In an idle tab, open `https://chatgpt.com/?temporary-chat=true`. Check that the model menu still shows the model you noted.
3. Run `./run.sh copy <id>`. It prints how many characters the message box should hold and the line it should end with. Click the box, press Cmd+V, and check with javascript_tool that the box's text, newlines left out, is within 1% of that length and ends with that line. If not, clear the box, run `./run.sh copy <id>` again, and paste again. Then send.
4. Wait until the reply is finished: the stop button has gone and the reply's copy buttons show. A label reply takes seconds, example chats up to a few minutes. Check every 15 to 30 seconds with javascript_tool or find, not with screenshots.
5. Press the copy button on the reply's code block (the block's own button), then run `./run.sh save <id>`. The first word of what it prints says what to do:
   - `STORED`: done. When it adds that the batch goes back in the queue, `next` hands it out again later.
   - `PARTIAL`: no END line yet. If the reply has another code block, copy that one and save again. If ChatGPT stopped partway, or asks whether to go on, send `continue` in the same chat, wait, then copy and save the new reply's block. At most three times. A finished reply that still has no END line was cut off: `./run.sh drop <id>`.
   - `EMPTY`, `STILL_PROMPT` or `DUPLICATE`: the copy missed. Press the copy button again and save again.
   - `NO_BATCH_LINE`: look at the reply; it is short if ChatGPT refused. If ChatGPT refused, or answered without a code block, run `./run.sh refused <id>`, adding the item or chat number if it names one (`./run.sh refused <id> 17`). If the reply looks right but does not start with the line `BATCH,<id>`, run `./run.sh drop <id>`.
   - `WRONG_BATCH`: the reply belongs to another batch, so tabs got mixed up. Find out which tab holds which batch before you save anything else.
6. Every 25 batches, run `./run.sh status` and write one line: stored, refused, left.

More tabs: keep to one tab until 5 batches are stored without trouble. Then use up to 3: while ChatGPT writes in one tab, fill the next. Keep a note of which id is in which tab. Paste right after `copy` and save right after a copy button, one tab at a time. If copying or pasting fails in a tab that is not in front, go back to one tab.

If ChatGPT shows two answers and asks which you prefer, pick the first and use it. If it opens the reply in a side panel instead of the chat, close the panel and run `./run.sh drop <id>`.

The download route, only if setup step 7 found that copying fails: in place of the copy button, use javascript_tool to take the `textContent` of the reply's code block and download it as `reply-<id>.txt`, without returning the text to yourself. Then run `./run.sh save <id> --file ~/Downloads/reply-<id>.txt`. If Chrome asks whether to allow several downloads, stop and ask the user to allow them.

## When to stop

Stop sending, and report what you saw and what you tried, when:

- ChatGPT says you have reached a limit or that it will answer with another model, or the model menu shows another model. If it says when the limit resets, wait until then and carry on; stop if that is more than 6 hours away.
- ChatGPT says a message is too long, or turns a paste into an attached file.
- ChatGPT shows a login page, a check that you are human, or an error that stays after a reload.
- The Chrome extension stops responding, or the same action fails 3 times in a row.
- 3 batches in a row fail to save.
- Anything you do not recognise.

## When you are done

When `./run.sh next` prints `DONE`, run `./run.sh status`, close the tabs you opened, and report:

- the path of `replies.md`;
- how many batches were stored, refused, and sent twice;
- the run's length and the seconds per batch, from `status`;
- the settings you changed in setup step 6 (the user may want them back), any you could not find, and anything odd.

The user brings `replies.md` back to be imported.
