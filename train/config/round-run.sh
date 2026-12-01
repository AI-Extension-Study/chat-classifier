#!/bin/bash
# run.sh: the file and clipboard work of one round run. `./bin/paste export` copies it into every round folder
# (from train/config/round-run.sh), and the folder's INSTRUCTIONS.md has a Claude Code session with Claude in
# Chrome use it. The session moves each batch from batches/ into ChatGPT, and each reply back, through the
# clipboard and never through its own context. This script checks both ends and keeps replies.md, the file
# `./bin/paste import` reads. Its state is in .run/ and its log in run-log.tsv, so a run that stops goes on
# where it left off. Bash 3.2 and the tools every Mac has.

export LC_ALL=C      # byte-wise text tools, so no reply can trip them with an odd character
DIR=$(cd "$(dirname "$0")" && pwd)
OUT="$DIR/replies.md"
LOG="$DIR/run-log.tsv"
STATE="$DIR/.run"
TRIES=2              # sends of a batch; after the last, a reply that is cut off or miscounted is final
PROBE="Reply with only the number you get from 4417 times 2, and nothing else."
ANSWER=8834

say() { printf '%s\n' "$*"; }
die() { code=$1; shift; printf '%s\n' "$*" >&2; exit "$code"; }
log() { printf '%s\t%s\t%s\t%s\t%s\n' "$(date +%s)" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$1" "$2" "${3:-}" >> "$LOG"; }
# pbcopy and pbpaste take text as UTF-8 only under a UTF-8 locale.
clip_in() { LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 pbcopy; }
clip_out() { LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 pbpaste; }

ids() {         # every batch of the folder, generator batches first
  for f in "$DIR"/batches/*.txt; do [ -e "$f" ] && basename "$f" .txt; done | sort
}
status_of() {   # "stored" or "refused" once a batch is done, else nothing
  [ -f "$STATE/done" ] && awk -v id="$1" '$1 == id { s = $2 } END { print s }' "$STATE/done"
}
tries() {       # how often a batch was sent: its copies, less those released without a reply
  [ -f "$LOG" ] || { echo 0; return; }
  awk -F'\t' -v id="$1" '$3 == id && $4 == "copy" { n++ } $3 == id && $4 == "release" { n-- } END { print n + 0 }' "$LOG"
}
check_id() {
  case "$1" in ''|*[!A-Za-z0-9]*) die 2 "UNKNOWN: '$1' is not a batch id." ;; esac
  [ -f "$DIR/batches/$1.txt" ] || die 2 "UNKNOWN: there is no batch $1 in this folder."
}
need_model() { [ -f "$OUT" ] || die 2 "NO_MODEL: run ./run.sh model \"chatgpt.com <the model's name>\" first."; }
forget() { rm -f "$STATE/parts/$1" "$STATE/parts/$1.last" "$STATE/parts/$1.n" "$STATE/inflight/$1"; }
in_flight() { for f in "$STATE"/inflight/*; do [ -e "$f" ] && printf ' %s' "$(basename "$f")"; done; }

cmd_model() {
  name=$(printf '%s' "$*" | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//')
  [ -n "$name" ] || die 2 "USAGE: ./run.sh model \"chatgpt.com <the model's name as the model menu shows it>\""
  if [ -f "$OUT" ]; then
    first=$(head -n 1 "$OUT")
    [ "$first" = "MODEL: $name" ] && { say "MODEL is $name already."; return; }
    die 3 "MODEL_CHANGED: replies.md was started with ${first#MODEL: }, not $name. One run keeps one model: stop and tell the user."
  fi
  printf 'MODEL: %s\n\n' "$name" > "$OUT"
  log - model "$name"
  say "MODEL set: $name"
}

cmd_next() {
  finished=" $([ -f "$STATE/done" ] && awk '{ printf "%s ", $1 }' "$STATE/done")"
  waiting=""
  for id in $(ids); do
    case "$finished" in *" $id "*) continue ;; esac
    if [ -e "$STATE/inflight/$id" ]; then waiting="$waiting $id"; continue; fi
    say "$id"
    return
  done
  if [ -n "$waiting" ]; then say "WAIT:$waiting are in flight: collect their replies first."; else say "DONE"; fi
}

cmd_copy() {
  id=${1:-}
  check_id "$id"
  need_model
  state=$(status_of "$id")
  [ -z "$state" ] || die 2 "DONE_ALREADY: $id is $state already; run ./run.sh next."
  batch="$DIR/batches/$id.txt"
  if [ -e "$STATE/inflight/$id" ]; then
    event=recopy                     # the same send, pasted again
  else
    n=$(tries "$id")
    [ "$n" -lt "$TRIES" ] || die 2 "TRIED: $id was sent $n times already; record it with ./run.sh refused $id."
    event=copy
  fi
  { clip_in < "$batch" && clip_out | cmp -s - "$batch"; } ||
    die 4 "CLIPBOARD: the clipboard did not take $id. Run ./run.sh copy $id again."
  : > "$STATE/inflight/$id"
  say "$id" > "$STATE/last-copy"
  log "$id" "$event"
  # What the message box should hold: JavaScript counts UTF-16 units, and the box's textContent has no newlines.
  units=$(tr -d '\r\n' < "$batch" | iconv -f UTF-8 -t UTF-16LE | wc -c | tr -d ' ')
  last=$(awk 'NF { line = $0 } END { print line }' "$batch")
  say "COPIED $id: paste it now. The message box should hold $((units / 2)) characters with newlines left out (textContent.length, within 1%), and end with: $last"
}

cmd_save() {
  id=${1:-}
  check_id "$id"
  shift
  src=""
  if [ "${1:-}" = "--file" ]; then
    src=${2:-}
    { [ -n "$src" ] && [ -f "$src" ]; } || die 2 "NO_FILE: there is no file '$src'."
  fi
  [ -e "$STATE/inflight/$id" ] || die 2 "NOT_SENT: $id is not in flight. Run ./run.sh copy $id before you send it."
  clip="$STATE/clip"
  if [ -n "$src" ]; then tr -d '\r' < "$src" > "$clip"; else clip_out | tr -d '\r' > "$clip"; fi
  grep -q '[^[:space:]]' "$clip" || die 5 "EMPTY: the clipboard holds no text. Press the copy button again, then save."
  last=$(cat "$STATE/last-copy" 2>/dev/null)
  for b in "$id" "$last"; do
    if [ -n "$b" ] && [ -f "$DIR/batches/$b.txt" ] && cmp -s "$clip" "$DIR/batches/$b.txt"; then
      die 5 "STILL_PROMPT: the clipboard still holds batch $b, so the copy button did nothing. Press it again, then save."
    fi
  done
  # The BATCH lines, as the import reads them: spaces and backticks around them do not count.
  own=no
  others=""
  for b in $(sed -n 's/^[[:space:]`]*BATCH,\([A-Za-z0-9]*\)[[:space:]`]*$/\1/p' "$clip" | sort -u); do
    if [ "$b" = "$id" ]; then own=yes; elif [ -f "$DIR/batches/$b.txt" ]; then others="$others $b"; fi
  done
  wrong="WRONG_BATCH: the clipboard holds the reply to$others, not $id. Work out which tab holds which batch before you save anything else; nothing was stored."
  part="$STATE/parts/$id"
  if [ ! -f "$part" ]; then
    [ -z "$others" ] || [ "$own" = yes ] || die 6 "$wrong"
    [ "$own" = yes ] || die 5 "NO_BATCH_LINE: the clipboard holds no line BATCH,$id. If ChatGPT refused, or answered without a code block, run ./run.sh refused $id (adding the item or chat number if it names one). If the copy missed, press the copy button again and save. If the reply looks right but does not start with BATCH,$id, run ./run.sh drop $id."
    first=1
  else
    [ -z "$others" ] || die 6 "$wrong"
    cmp -s "$clip" "$part.last" &&
      die 5 "DUPLICATE: the clipboard holds the part saved last, so the copy missed. Press the copy button of the newest code block, then save."
    first=0
  fi
  cp "$clip" "$part.last"
  # Code fences go (no reply has one inside its block), and so does a later part's repeat of the BATCH line.
  awk -v id="$id" -v first="$first" '
    /^[ \t]*```[A-Za-z0-9_+.-]*[ \t]*$/ { next }
    { s = $0; sub(/^[ \t`]+/, "", s); sub(/[ \t`]+$/, "", s) }
    !first && s == "BATCH," id { next }
    { print }' "$clip" >> "$part"
  set -- $(awk -v id="$id" '
    { s = $0; sub(/^[ \t`]+/, "", s); sub(/[ \t`]+$/, "", s) }
    !on { if (s == "BATCH," id) on = 1; next }
    s ~ /^END,[0-9]+$/ { ended = 1; count = substr(s, 5); exit }
    s ~ /^[0-9]+,/ { rows++ }
    s ~ /^<<<CHAT / { chats++ }
    s ~ /^SKIP / { skips++ }
    END { print ended + 0, rows + 0, chats + 0, skips + 0, (ended ? count : "-") }' "$part")
  ended=$1 rows=$2 chats=$3 skips=$4 count=$5
  if [ "$ended" = 0 ]; then
    n=$(( $(cat "$part.n" 2>/dev/null || echo 0) + 1 ))
    echo "$n" > "$part.n"
    log "$id" part "$n"
    say "PARTIAL $id: part $n saved, with no END line yet. If the reply has another code block, copy that one and save again. If ChatGPT stopped partway or asks whether to go on, send continue in the same chat, then copy and save the new block. If the reply is finished and has no END line, it was cut off: run ./run.sh drop $id."
    exit 7
  fi
  batch="$DIR/batches/$id.txt"
  case "$id" in
    G*) want=$((4 * $(grep -c '^CELL ' "$batch")))
        detail="$chats chats and $skips skipped of $want versions, END,$count"
        { [ $((chats + skips)) -eq "$want" ] && [ "$count" -eq "$chats" ]; } 2>/dev/null && ok=1 || ok=0 ;;
    *)  want=$(grep -c '^<<<ITEM ' "$batch")
        detail="rows $rows of $want, END,$count"
        { [ "$rows" -eq "$want" ] && [ "$count" -eq "$want" ]; } 2>/dev/null && ok=1 || ok=0 ;;
  esac
  { cat "$part"; echo; } >> "$OUT"                   # awk ended the part with a newline; this adds the blank line
  echo "$id" >> "$STATE/copies"
  forget "$id"
  n=$(tries "$id")
  { [ "$ok" = 1 ] || [ "$n" -ge "$TRIES" ]; } && echo "$id stored" >> "$STATE/done"
  log "$id" stored "$detail"
  if [ "$ok" = 1 ]; then
    say "STORED $id: $detail."
  elif [ "$n" -lt "$TRIES" ]; then
    say "STORED $id: $detail. The counts do not match, so it goes back in the queue for one more try in a new chat; ./run.sh next hands it out."
  else
    say "STORED $id: $detail. The counts do not match, and that was its last try, so the import decides."
  fi
}

cmd_refused() {
  id=${1:-}
  check_id "$id"
  need_model
  num=${2:-}
  case "$num" in '') ;; *[!0-9]*) die 2 "USAGE: ./run.sh refused $id [N], N being the number of the item or chat ChatGPT named." ;; esac
  state=$(status_of "$id")
  [ -z "$state" ] || die 2 "DONE_ALREADY: $id is $state already."
  line="REFUSED,$id${num:+,$num}"
  printf '%s\n\n' "$line" >> "$OUT"
  echo "$id refused" >> "$STATE/done"
  forget "$id"
  log "$id" refused "$num"
  say "RECORDED $line"
}

cmd_drop() {
  id=${1:-}
  check_id "$id"
  [ -e "$STATE/inflight/$id" ] || die 2 "NOT_SENT: $id is not in flight."
  forget "$id"
  n=$(tries "$id")
  if [ "$n" -lt "$TRIES" ]; then
    log "$id" drop
    say "DROPPED $id: it goes back in the queue for a new chat; ./run.sh next hands it out."
  elif grep -qx "$id" "$STATE/copies" 2>/dev/null; then
    echo "$id stored" >> "$STATE/done"
    log "$id" drop "last try; an earlier copy stays"
    say "DROPPED $id: that was its last try, and the copy saved earlier stays for the import."
  else
    need_model
    printf 'REFUSED,%s\n\n' "$id" >> "$OUT"
    echo "$id refused" >> "$STATE/done"
    log "$id" drop "last try; REFUSED"
    say "DROPPED $id: that was its last try, so it is recorded as REFUSED,$id and comes back in the next round."
  fi
}

cmd_release() {
  if [ "${1:-}" = "--all" ]; then
    freed=$(in_flight)
    for id in $freed; do forget "$id"; log "$id" release; done
    say "RELEASED:${freed:- nothing was in flight}"
    return
  fi
  id=${1:-}
  check_id "$id"
  [ -e "$STATE/inflight/$id" ] || die 2 "NOT_SENT: $id is not in flight."
  forget "$id"
  log "$id" release
  say "RELEASED: $id"
}

cmd_status() {
  model=$(head -n 1 "$OUT" 2>/dev/null)
  say "${model:-MODEL: not set yet (./run.sh model)}"
  total=$(ids | grep -c .)
  gen=$(ids | grep -c '^G')
  say "batches: $total ($gen generator, $((total - gen)) label)"
  stored=$(grep -c ' stored$' "$STATE/done" 2>/dev/null)
  refused=$(grep -c ' refused$' "$STATE/done" 2>/dev/null)
  flying=$(in_flight)
  n=$(printf '%s' "$flying" | wc -w | tr -d ' ')
  say "stored ${stored:-0}, refused ${refused:-0}, in flight $n${flying:+ (${flying# })}, left $((total - ${stored:-0} - ${refused:-0} - n))"
  [ -f "$LOG" ] || { say "sent twice: 0"; say "time: nothing logged yet"; return; }
  awk -F'\t' '$4 == "copy" { n[$3]++ } $4 == "release" { n[$3]-- }
    END { c = 0; for (i in n) if (n[i] >= 2) c++; print "sent twice: " c }' "$LOG"
  awk -F'\t' '
    NR == 1 { first = $1 }
    { last = $1 }
    $4 == "copy" || $4 == "recopy" { start[$3] = $1 }
    $4 == "stored" && ($3 in start) { k = substr($3, 1, 1); sum[k] += $1 - start[$3]; n[k]++ }
    END {
      line = sprintf("time: %d min since the run began", (last - first) / 60)
      if (n["G"]) line = line sprintf("; copy to stored, on average: generator %d s (%d)", sum["G"] / n["G"], n["G"])
      if (n["L"]) line = line sprintf("%s label %d s (%d)", n["G"] ? "," : "; copy to stored, on average:", sum["L"] / n["L"], n["L"])
      print line
    }' "$LOG"
}

cmd_largest() {
  f=$(ls -S "$DIR"/batches/L*.txt 2>/dev/null | head -n 1)
  [ -n "$f" ] || f=$(ls -S "$DIR"/batches/*.txt 2>/dev/null | head -n 1)
  [ -n "$f" ] || die 2 "UNKNOWN: this folder has no batches."
  basename "$f" .txt
}

cmd_selftest_copy() {
  { printf '%s' "$PROBE" | clip_in && [ "$(clip_out)" = "$PROBE" ]; } ||
    die 4 "CLIPBOARD: the clipboard did not take the test question."
  say "COPIED the test question: paste it in a new temporary chat and send it. The answer should be $ANSWER. Then press the answer's copy button and run ./run.sh selftest-save."
}

cmd_selftest_save() {
  if [ "${1:-}" = "--file" ]; then
    { [ -n "${2:-}" ] && [ -f "$2" ]; } || die 2 "NO_FILE: there is no file '${2:-}'."
    text=$(cat "$2")
  else
    text=$(clip_out)
  fi
  [ "$text" = "$PROBE" ] && die 5 "STILL_PROMPT: the clipboard still holds the test question, so the copy button did nothing."
  case "$text" in
    *"$ANSWER"*) say "OK: copying an answer from ChatGPT works." ;;
    *) die 5 "UNEXPECTED: the clipboard holds something else: $(printf '%s' "$text" | head -c 80)" ;;
  esac
}

usage() {
  cat <<'EOF'
./run.sh model "chatgpt.com <name>"    start replies.md with the model's name, as ChatGPT's model menu shows it
./run.sh next                          the next batch to send (WAIT: the rest are in flight; DONE: all done)
./run.sh copy ID                       put batch ID on the clipboard, to paste into a new temporary chat
./run.sh save ID [--file PATH]         store the reply on the clipboard (or in PATH) as batch ID's
./run.sh refused ID [N]                record that ChatGPT refused batch ID (N: the item or chat it named)
./run.sh drop ID                       throw away a cut-off reply; the batch goes back in the queue once
./run.sh release ID | --all            free a batch whose tab is gone, without using up a try
./run.sh status                        counts, the model, and how long batches take
./run.sh largest                       the largest label batch, to send first
./run.sh selftest-copy                 put a test question on the clipboard
./run.sh selftest-save [--file PATH]   check that the answer to it was copied
EOF
}

mkdir -p "$STATE/inflight" "$STATE/parts"
cmd=${1:-help}
[ $# -gt 0 ] && shift
case "$cmd" in
  model) cmd_model "$@" ;;
  next) cmd_next ;;
  copy) cmd_copy "$@" ;;
  save) cmd_save "$@" ;;
  refused) cmd_refused "$@" ;;
  drop) cmd_drop "$@" ;;
  release) cmd_release "$@" ;;
  status) cmd_status ;;
  largest) cmd_largest ;;
  selftest-copy) cmd_selftest_copy ;;
  selftest-save) cmd_selftest_save "$@" ;;
  help|-h|--help) usage ;;
  *) usage >&2; exit 2 ;;
esac
