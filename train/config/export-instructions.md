# Round {{ROUND}}: {{N_BATCHES}} batches for ChatGPT

You are Claude in Chrome. Run every batch of this round through ChatGPT's Instant model, one new temporary chat per batch, using the runner page, and download the replies file at the end. Keep going until every batch is done without asking me; stop only for the reasons under "When to stop".

You work in two tabs:

- The runner page: {{RUN_URL}}. It holds the {{N_BATCHES}} batches: {{N_GEN}} ask ChatGPT to write example chats (ids starting with G) and {{N_LABEL}} ask it to label chats (ids starting with L). It puts each batch on the clipboard, checks each reply you paste into it, and builds the replies file. Its status line, the large box at the top, says what happened and what is on the clipboard. The page remembers everything, so a reload or a new session loses nothing.
- ChatGPT: a new temporary chat for every batch, https://chatgpt.com/?temporary-chat=true

## Rules

1. Never read a batch or a reply, and never type one. Text moves only through the clipboard: the runner page's buttons and ChatGPT's copy buttons put text on it, and Cmd+V pastes it. Look at ChatGPT only to check the model, see that a reply is finished, find its copy button, or read a short refusal.
2. One batch per chat. In a batch's chat, send only the batch, and the word continue if ChatGPT stops partway.
3. One model for the whole run: Instant, in ChatGPT's model menu.
4. In the runner page, type only the model's name and an item number. Paste only into its two paste boxes.
5. Leave at least 10 seconds between two sends to ChatGPT.

## Set up

1. Open the runner page. If its status line starts with RESUMED, a run was under way: close the ChatGPT tabs from before, click "Release all in flight", and go to the loop.
2. In another tab, open https://chatgpt.com/?temporary-chat=true. Check that you are signed in and that the chat is temporary. If you see a login page or a check that you are human, stop.
3. In ChatGPT's model menu, pick Instant. Note the model's name exactly as the menu shows it, with its version if it shows one.
4. In ChatGPT's settings, turn off custom instructions, and web search, canvas and code if they can be turned off. Note what you changed.
5. In the runner page, type "chatgpt.com " and the model's name in the Model box, and click "Set model".
6. Clipboard test: in the runner page, click "Copy test question". In ChatGPT, click the message box, press Cmd+V, check that the question appears, and send it. When the answer is finished, click the copy button under it. In the runner page, click the test answer box and press Cmd+V. The status line should start with OK. If pasting or copying does not work, stop.

## The loop

1. In the runner page, click "Copy next batch". The status line starts with COPIED and gives the batch id, its length, and the line ChatGPT's message box should end with. After the first batch you seldom need this button: when you paste a reply that is stored, the page puts the next batch on the clipboard itself, and the status line says which.
2. In ChatGPT, open a new temporary chat (https://chatgpt.com/?temporary-chat=true). Check that the model is still Instant, and pick it again if not. Click the message box, press Cmd+V, and check in a screenshot that the box ends with the line the status line named. Send it.
3. Wait until the reply is finished: a label reply takes seconds, example chats up to a few minutes. Then click the copy button of the reply's code block, or the copy button under the reply if it has no code block.
4. In the runner page, click the reply box and press Cmd+V. The first word of the status line says what to do:
   - STORED: done, and the next batch is on the clipboard: go to step 2. If the status line also says DONE, go to "When you are done".
   - PARTIAL: no END line yet. If the reply has another code block, copy it and paste it into the reply box. If ChatGPT stopped partway, or asks whether to go on, send continue in the same chat, wait, then copy and paste the new reply's code block. At most three times. If the reply is finished and still has no END line, click Drop for that batch.
   - EMPTY, STILL_PROMPT or DUPLICATE: the copy missed. Click the copy button in ChatGPT again, and paste again.
   - NO_BATCH_LINE: look at ChatGPT's reply. If ChatGPT refused, or answered without a code block, click Refused for that batch, after typing in its box the item or chat number if ChatGPT named one. If the reply looks right but does not start with BATCH and the batch id, click Drop.
   - NOT_IN_FLIGHT: the clipboard holds an old reply. Copy the reply of the batch in flight.
   - WHICH: click the batch the pasted part belongs to.
   After Drop or Refused, the page puts the next batch on the clipboard itself; the status line says which.
5. Every 25 batches, click "Download replies" as a backup.

Two ChatGPT tabs: once 5 batches are stored without trouble, you may keep two going. While ChatGPT writes in one tab, click "Copy next batch" in the runner page and send that batch in the other tab. The page allows two batches in flight and files each reply under the batch its first line names, so you need not track which tab holds which. Paste right after a copy, one tab at a time. If copying or pasting fails in a tab that is not in front, go back to one tab.

If ChatGPT shows two answers and asks which you prefer, pick the first. If it opens the reply in a side panel instead of the chat, close the panel and click Drop.

## When to stop

Click "Download replies" first, then stop and tell me what you saw, when:

- ChatGPT says you reached a limit, or that it will answer with another model, or Instant is gone from the model menu. If it says when the limit resets, wait until then and carry on; stop if that is more than 6 hours away.
- ChatGPT says a message is too long, or turns a paste into an attached file.
- ChatGPT shows a login page, a check that you are human, or an error that stays after a reload.
- You cannot open or use the runner page.
- The same action fails 3 times in a row, or 3 batches in a row fail.
- Anything you do not recognise.

If you have to stop for any other reason, click "Download replies" first. When I tell you to continue, open the runner page again: it picks up where it left off.

## When you are done

When the status line says DONE, click "Download replies". The file is round-{{ROUND}}-replies-{{N_BATCHES}}-of-{{N_BATCHES}}.md in the Downloads folder. Then tell me how many batches were stored, refused and sent twice, the timing shown under the status line, the ChatGPT settings you changed (I may want them back), and anything odd.
