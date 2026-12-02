# Round {{ROUND}}: {{N_BATCHES}} batches for ChatGPT

You are Claude in Chrome. Run every batch of this round through ChatGPT's Instant model, one new temporary chat per batch, using the runner page, and download the replies file at the end. Keep going until every batch is done without asking me; stop only for the reasons under "When to stop".

You work in two tabs, and only these two:

- The runner page. It holds the {{N_BATCHES}} batches: {{N_GEN}} ask ChatGPT to write example chats (ids starting with G) and {{N_LABEL}} ask it to label chats (ids starting with L). It puts each batch on the clipboard, checks each reply you paste into it, and builds the replies file. Its status line, the large box at the top, says what happened and what is on the clipboard. The page remembers everything, so a reload or a new session loses nothing. Use the tab I opened (its title starts with "Round {{ROUND}} runner"); if there is none, open {{RUN_URL}}. Keep exactly one runner tab.
- ChatGPT: a new temporary chat for every batch, https://chatgpt.com/?temporary-chat=true

## Rules

1. Never read a batch or a reply, and never type one. Text moves only through the clipboard: the runner page's buttons and ChatGPT's copy buttons put text on it, and Cmd+V pastes it. Look at ChatGPT only to check the model, see that a reply is finished, find its copy button, or read a short refusal.
2. Read the runner page's status line from a screenshot. Never run JavaScript on the runner page, and never extract its whole text.
3. One batch at a time, one batch per chat. In a batch's chat, send only the batch, and the word continue if ChatGPT stops partway.
4. One model for the whole run: Instant, in ChatGPT's model menu.
5. In the runner page, type only the model's name and an item number. Paste only into its two paste boxes.
6. Leave at least 10 seconds between two sends to ChatGPT.

## Set up

1. Go to the runner page. If you cannot open it, or it shows nothing, or clicks on it do nothing, stop and tell me to turn on "Allow access to file URLs" for Claude at chrome://extensions.
2. In another tab, open https://chatgpt.com/?temporary-chat=true. Check that you are signed in and that the chat is temporary. If you see a login page or a check that you are human, stop.
3. In ChatGPT's model menu, pick Instant. Note the model's name exactly as the menu shows it, with its version if it shows one.
4. In ChatGPT's settings, turn off custom instructions, and web search, canvas and code if they can be turned off. Note what you changed.
5. If the runner page's Model box is empty, type "chatgpt.com " and the model's name in it, and click "Set model". If it already shows a model, this run was started before: check that ChatGPT's menu shows the same name (stop if it does not), and if the status line names a batch in flight, click "Release all in flight".
6. Clipboard test: in the runner page, click "Copy test question". In ChatGPT, click the message box, press Cmd+V, check that the question appears, and send it. When the answer is finished, click the copy button under it. In the runner page, click the test answer box and press Cmd+V. The status line should start with OK. If it says UNEXPECTED, copy ChatGPT's answer again and paste again. If pasting or copying does not work, stop.

## The loop

1. In the runner page, click "Copy next batch". The status line starts with COPIED: the batch id, its length, and the line ChatGPT's message box should end with. After the first batch you seldom click this: when a reply is stored, the page puts the next batch on the clipboard itself.
2. In ChatGPT, open a new temporary chat (https://chatgpt.com/?temporary-chat=true). Check that the model is still Instant, and pick it again if not. Click the message box, press Cmd+V, and check in a screenshot that the box ends with the line the status line named. If it does not, clear the box, click "Copy again" next to the batch in the runner page, and paste again. Then send it.
3. Wait until the reply is finished: a label reply takes seconds, example chats up to a few minutes. Then click the copy button of the reply's code block, or the copy button under the reply if it has no code block.
4. In the runner page, click the reply box and press Cmd+V. Read the status line:
   - STORED, DROPPED or REFUSED, then a second line. If the second line starts with NEXT, the next batch is on the clipboard: go to step 2. If it starts with DONE, go to "When you are done". If it starts with COPY_FAILED, click "Copy next batch".
   - PARTIAL: the reply has no END line yet. If it has another code block, copy that block and paste it into the reply box. If ChatGPT stopped partway or asks whether to go on, send continue in the same chat, wait, then copy and paste the new reply's code block. If after three continues it still has no END line, or the reply is finished without one, click Drop.
   - EMPTY, STILL_PROMPT or DUPLICATE: the copy missed. Click the copy button in ChatGPT again, and paste again.
   - NO_BATCH_LINE: look at ChatGPT's reply. If the copy missed, copy again. If ChatGPT refused, click Refused next to the batch (for a label batch, if ChatGPT names the item it will not label, type that number in the item box first). If ChatGPT answered in another form, or without a code block, click Drop: the batch gets one more try in a new chat.
   - NOT_IN_FLIGHT or TWO_REPLIES: the clipboard holds an old reply, or more than one. Copy the reply of the batch in flight, and paste again.
   - NOT_SENT: no batch is in flight. Click "Copy next batch".
   - COPY_FAILED: click once on an empty part of the runner page, then click the button again.
   - USAGE: the item box holds something that is not one of the batch's item numbers. Fix it, or leave it empty, and click Refused again.
   - PASTE_ONLY: something was typed into a paste box. Paste only.
   - OTHER_TAB: another runner tab was used. Close every other runner tab, read the status line, and carry on.
5. Every 25 batches, click "Download replies" as a backup. If the line under the status says NO_STORAGE, do it every 10 batches.

If ChatGPT shows two answers and asks which you prefer, pick the first. If it opens the reply in a side panel instead of the chat, close the panel and click Drop.

## When to stop

Click "Download replies" first, then stop and tell me what you saw, when:

- ChatGPT says you reached a limit, or that it will answer with another model, or Instant is gone from the model menu. If it says when the limit resets, wait until then and carry on; stop if that is more than 6 hours away.
- ChatGPT says a message is too long, or turns a paste into an attached file.
- ChatGPT shows a login page, a check that you are human, or an error that stays after a reload.
- The runner page says MODEL_CHANGED.
- The same action fails 3 times in a row, or 3 batches in a row fail.
- Anything you do not recognise.

If you have to stop for any other reason, click "Download replies" first. When I tell you to continue, go back to the runner page: it picks up where it left off.

## When you are done

When the status line says DONE, click "Download replies". The file is round-{{ROUND}}-replies-{{N_BATCHES}}-of-{{N_BATCHES}}.md in the Downloads folder. Then tell me how many batches were stored, refused and sent twice, the timing shown under the status line, the ChatGPT settings you changed (I may want them back), and anything odd.
