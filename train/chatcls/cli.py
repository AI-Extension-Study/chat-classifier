"""The command line, run from train/ as python -m chatcls <command>."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator

from chatcls import api_run, cells, evaluate, gold, relabel, rounds, store, train_model, wildchat, workflow
from chatcls.taxonomy import PLATFORMS, REPO_ROOT, PromptChanged

# The real pools (plan, Global Constraints). One seed serves the sampling and the split.
WILDCHAT_SEED = 20261130
REAL_TEST_SIZE = 4000
REAL_TRAIN_SIZE = 3000

# The synthetic cell pools (plan, Global Constraints): name -> (split, size, seed).
CELL_POOLS = {"cells-train": ("train", 400, 1), "cells-test": ("test", 1000, 2)}
CELL_VALUES = REPO_ROOT / "train" / "config" / "cell_values.json"
# The only thing from the study's exports in this repo (IRB): per-platform length quantiles, participant and
# chat counts per platform, and the names of the pull folders; aggregates, with no identifiers and no text.
PLATFORM_LENGTHS = REPO_ROOT / "train" / "config" / "platform_lengths.json"


# What the paste loop's commands print as one line, with exit code 1. Anything else is a bug and keeps
# its traceback; so does everything with CHATCLS_DEBUG=1 set.
LOOP_ERRORS = (workflow.OpenBatch, workflow.WaitForOpen, workflow.AllDone, store.AlreadyIngested, store.PoolExists,
               store.UnknownBatch, PromptChanged, ValueError, OSError, subprocess.CalledProcessError, api_run.ApiError)
PASTE_INTO = "paste it into a new chat with the chatbot, memory off."


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m chatcls")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("wildchat", help="download WildChat-1M and freeze the real-test and real-train pools")
    commands.add_parser("cells", help="draw the synthetic cells and freeze the cells-train and cells-test pools")
    next_ = commands.add_parser("next", help="make the next batch and save its paste in data/batches/")
    next_.add_argument("--copy", action="store_true", help="also put the paste on the clipboard")
    next_.add_argument("--phase", help="make a batch of this phase instead of the current one")
    copy = commands.add_parser("copy", help="put an open batch's paste back on the clipboard, to paste it again")
    copy.add_argument("batch_id")
    ingest = commands.add_parser("ingest", help="read the chatbot's reply from the clipboard and store it")
    ingest.add_argument("--file", type=Path, help="read the reply from this file instead")
    ingest.add_argument("--labeller", default=workflow.DEFAULT_LABELLER,
                        help="the model's name as the chatbot's model menu shows it, stored with every label and "
                             f"generator batch (default {workflow.DEFAULT_LABELLER})")
    commands.add_parser("status", help="show each phase's progress and the labeller's agreement with itself")
    abandon = commands.add_parser("abandon", help="give up a batch; its items go back in the queue")
    abandon.add_argument("batch_id")
    skip = commands.add_parser("skip", help="set aside item or cell N of a batch, so no batch takes it again")
    skip.add_argument("batch_id")
    skip.add_argument("n", type=int, help="the <<<ITEM n>>> number in a label batch, or the n-th CELL in a "
                                          "generator batch")
    unskip = commands.add_parser("unskip", help="put a set-aside item or cell back in the queue")
    unskip.add_argument("id", help="the item or cell id, as status lists it")
    export = commands.add_parser("export", help="write a round's folder with every batch that can be made now")
    export.add_argument("--out", type=Path, help="write the folder here instead of data/exports/round-<k>/; it must "
                                                 "not exist yet")
    api = commands.add_parser("api-run", help="send a round's batches to DeepSeek's API (deepseek-flash, thinking off) "
                                                "and write its replies file")
    api.add_argument("--budget", type=float, required=True, help="the most this run may spend, in dollars")
    api.add_argument("--round", type=int, help="the round (default: the latest exported)")
    api.add_argument("--workers", type=int, default=16, help="requests at the same time (default 16)")
    api.add_argument("--only", help="comma-separated batch ids: send only these, and write no file (a smoke test)")
    pilot = commands.add_parser("pilot", help="relabel the pilot set (every item labelled twice, and 125 synthetic chats a "
                                              "platform) with a smarter DeepSeek model or mode, apart from the pipeline")
    pilot.add_argument("arm", choices=sorted(relabel.ARMS))
    pilot.add_argument("--budget", type=float, required=True, help="the most this run may spend, in dollars")
    pilot.add_argument("--workers", type=int, default=8, help="requests at the same time (default 8)")
    commands.add_parser("pilot-compare", help="put each pilot arm next to the current labels")
    commands.add_parser("gold-page", help="write the hand-labelling page for the pilot set's real WildChat chats")
    gold_compare = commands.add_parser("gold-compare", help="score each labeller against the hand labels")
    gold_compare.add_argument("file", type=Path, help="the file the page downloads")
    refresh = commands.add_parser("refresh-runner", help="write an exported round's RUN.html and INSTRUCTIONS.md again "
                                                          "from the current templates; the page's saved progress carries over")
    refresh.add_argument("--round", type=int, help="the round (default: the latest exported)")
    import_ = commands.add_parser("import", help="read a round's file of replies and store each reply")
    import_.add_argument("file", type=Path)
    import_.add_argument("--labeller", help="the model's name, stored with every label and generator batch, in place "
                                            "of the file's MODEL: line")
    model_train = commands.add_parser("model-train", help="fit the classifier on the training pools, choose the base, "
                                                          "and write data/models/v<N>-<base>.bin")
    model_train.add_argument("--version", type=int, required=True, help="the classifier version the file holds")
    model_train.add_argument("--base", help="train this Hugging Face repo id instead of choosing among the candidates; "
                                            "a repo with no pin in embed.REVISIONS floats: it takes the revision the Hub "
                                            "reports when it runs")
    model_eval = commands.add_parser("model-eval", help="score a model file on the test pools against the bar, and write "
                                                        "reports/v<N>/")
    model_eval.add_argument("model_file", type=Path)
    model_eval.add_argument("--boot", type=int, default=2000, help="bootstrap resamples for the intervals (default 2000)")
    args = parser.parse_args(argv)
    if args.command == "wildchat":
        build_wildchat_pools()
    elif args.command == "cells":
        build_cell_pools()
    else:
        loop = {"next": _next, "copy": _copy, "ingest": _ingest, "status": _status, "abandon": _abandon,
                "skip": _skip, "unskip": _unskip, "export": _export, "import": _import, "refresh-runner": _refresh_runner,
                "api-run": _api_run, "pilot": _pilot, "pilot-compare": _pilot_compare,
                "gold-page": _gold_page, "gold-compare": _gold_compare, "model-train": _model_train,
                "model-eval": _model_eval}
        try:
            loop[args.command](args)
        except LOOP_ERRORS as error:
            if os.environ.get("CHATCLS_DEBUG") == "1":
                raise
            print(_one_line(error), file=sys.stderr)
            return 1
    return 0


def _one_line(error: Exception) -> str:
    # str() of a KeyError is the repr of its message, quotes included.
    message = error.args[0] if isinstance(error, KeyError) and error.args else error
    return " ".join(str(message).split()) or type(error).__name__


def _next(args: argparse.Namespace) -> None:
    out = workflow.next_batch(copy=args.copy, phase=args.phase)
    record = store.load_manifest(out["batch_id"])
    if out["kind"] == "gen":
        what = f"{out['n']} cells for {out['pool']}"
    else:
        repeats = len(record["repeat_ids"])
        what = f"{out['n']} items from {out['pool']}" + (f", {repeats} of them repeats" if repeats else "")
    print(f"{out['batch_id']} ({record['phase']}): {what}, {out['chars']:,} characters.")
    if args.copy:
        print(f"It is on the clipboard: {PASTE_INTO}")
    else:
        print(f"The paste is in {store.paste_path(out['batch_id'])}.")


def _copy(args: argparse.Namespace) -> None:
    workflow.copy_batch(args.batch_id)
    print(f"{args.batch_id} is on the clipboard: {PASTE_INTO}")


def _ingest(args: argparse.Namespace) -> None:
    text = args.file.read_text(encoding="utf-8") if args.file else workflow.read_clipboard()
    print("\n".join(_report_lines(workflow.ingest(text, labeller=args.labeller))))


def _report_lines(report: dict) -> list[str]:
    """What ingest stored from a reply: a headline, then one line per detail, with the lines of the
    errors and the warnings indented under their titles."""
    accepted, missing, skipped = report["accepted"], report["missing"], report["skipped"]
    if report["kind"] == "label":
        lines = [f"{report['batch_id']}: {accepted} of {accepted + len(missing)} items labelled."]
    else:
        lines = [f"{report['batch_id']}: {accepted} of {accepted + len(missing)} cells accepted, "
                 f"{report['added']} chats added."]
        if skipped:
            lines.append("SKIP lines: " + ", ".join(f"{cell_id} {platform}" for cell_id, platform in skipped))
    back = [missing_id for missing_id in missing if missing_id not in report["set_aside"]]
    if back:
        lines.append("Back in the queue: " + ", ".join(back))
    if report["set_aside"]:
        lines.append(f"Set aside, not back in the queue: {', '.join(report['set_aside'])} (./bin/paste unskip ID "
                     "puts one back)")
    for title, found in (("Errors in the reply (nothing from these lines was stored):", report["errors"]),
                         ("Warnings (the chats were kept):", report["warnings"])):
        if found:
            lines += [title, *(f"  {line}" for line in found)]
    return lines


def _status(args: argparse.Namespace) -> None:
    print(workflow.status())


def _abandon(args: argparse.Namespace) -> None:
    workflow.abandon(args.batch_id)
    print(f"{args.batch_id} is abandoned; its items go back in the queue.")


def _skip(args: argparse.Namespace) -> None:
    out = workflow.skip(args.batch_id, args.n)
    what = "cell" if args.batch_id.startswith("G") else "item"
    print(f"Set aside {what} {args.n} of {args.batch_id}, {out['id']} in {out['pool']}: no batch takes it again "
          f"(./bin/paste unskip {out['id']} puts it back).")
    if out["open"]:
        print(f"{args.batch_id} is still open: abandon it (./bin/paste abandon {args.batch_id}), then make the "
              "next batch.")


def _unskip(args: argparse.Namespace) -> None:
    pools = workflow.unskip(args.id)
    print(f"{args.id} is back in the queue of {', '.join(pools)}.")


def _export(args: argparse.Namespace) -> None:
    out = rounds.export(args.out)
    if out["abandoned"]:
        print(f"Abandoned, since they were refused at two imports: {', '.join(out['abandoned'])}. Their work is back "
              "in the queue.")
    if out["folder"] is None:
        print(_nothing_to_export(out))
        return
    n = sum(count for _, _, count, _ in out["counts"])
    print(f"Round {out['round']}: {_plural(n, 'batch', 'batches')}, {out['chars']:,} characters, in {out['folder']}")
    for phase, kind, count, again in out["counts"]:
        noun = "generator" if kind == "gen" else "label"
        if not again:
            earlier = ""
        elif count == 1:
            earlier = ", from an earlier round"
        else:
            earlier = ", all from earlier rounds" if again == count else f", {again} of them from earlier rounds"
        print(f"  {phase}: {_plural(count, f'{noun} batch', f'{noun} batches')}{earlier}")
    k = out["round"]
    print(f"Open RUN.html from that folder in Chrome, and paste INSTRUCTIONS.md into Claude in Chrome. At the end the page "
          f"downloads round-{k}-replies-{n}-of-{n}.md; read it with ./bin/paste import FILE.")


def _api_run(args: argparse.Namespace) -> None:
    folder = api_run.round_folder(args.round)
    now = datetime.now(timezone.utc)
    print(f"Round folder: {folder}")
    print(f"What is left costs about ${api_run.estimate(folder, now):.2f} at {'peak' if api_run.is_peak(now) else 'off-peak'} "
          f"prices; this run stops before spending more than ${args.budget:.2f}.")
    out = api_run.run(folder, args.budget, workers=args.workers, only=args.only.split(",") if args.only else None)
    print(f"Replies so far: {out['sent']} ({out['ok_first']} good at the first try this run, {out['retried']} batches sent "
          f"twice). This run cost ${out['cost']:.4f}.")
    if out["failed"]:
        print(f"No reply stored whole after {api_run.TRIES} tries: {', '.join(out['failed'])}. Their best try goes in the file "
              "last: the import stores what is whole in it (valid rows, complete cells), and the rest comes back next round.")
    if out["unfinished"]:
        print(f"Unfinished (budget, or the API kept failing): {', '.join(out['unfinished'])}. Run again to finish them.")
    if out["file"]:
        print(f"Wrote {out['file']}. Read it with ./bin/paste import {out['file']}")


def _pilot(args: argparse.Namespace) -> None:
    batches = relabel.make_batches(relabel.pilot_items())
    print(f"Pilot set: {sum(len(b['item_ids']) for b in batches)} items in {len(batches)} batches, in {relabel.folder()}.")
    out = relabel.run(args.arm, args.budget, workers=args.workers)
    print(f"{args.arm}: {out['labelled']} of {out['items']} items labelled; this run cost ${out['cost']:.4f}.")
    if out["unfinished"]:
        print(f"Unfinished (budget, or the API kept failing): {', '.join(out['unfinished'])}. Run again to finish them.")


def _pilot_compare(args: argparse.Namespace) -> None:
    pct = lambda share: "n/a" if share is None else f"{share:.0%}"
    found = relabel.compare()
    if not found:
        print("No pilot arm has results yet: ./bin/paste pilot ARM --budget USD")
    for arm, m in found.items():
        w = m["written"]
        print(f"{arm}: {m['items']} items.")
        print(f"  Same as the current labels: intent {pct(m['agree']['intent'])}, topic group {pct(m['agree']['topic_group'])}.")
        print(f"  Synthetic chats labelled as written (n={w['n']}), now -> {arm}: intent {pct(w['flash']['intent'])} -> "
              f"{pct(w['arm']['intent'])}, topic group {pct(w['flash']['topic_group'])} -> {pct(w['arm']['topic_group'])}.")
        for platform, b in m["by_platform"].items():
            print(f"    {platform} (n={b['n']}): intent {pct(b['flash']['intent'])} -> {pct(b['arm']['intent'])}, "
                  f"topic group {pct(b['flash']['topic_group'])} -> {pct(b['arm']['topic_group'])}")


def _gold_page(args: argparse.Namespace) -> None:
    items = gold.gold_items()
    path = gold.write_page(store.data_dir() / "gold" / "LABEL.html", items)
    print(f"Wrote {path}: {len(items)} chats. Open it in a browser; the answers stay in that browser until you download them.")


def _gold_compare(args: argparse.Namespace) -> None:
    hand = gold.read_gold(args.file)
    print(f"{len(hand)} hand labels. Each labeller against them (accuracy, kappa):")
    for name, s in gold.agreement(hand).items():
        print(f"  {name} (n={s['intent']['n']}): intent {s['intent']['accuracy']:.0%}, {s['intent']['kappa']:.2f}; "
              f"topic group {s['topic_group']['accuracy']:.0%}, {s['topic_group']['kappa']:.2f}; "
              f"24 topics {s['topic']['accuracy']:.0%}")
    print("The paper (Table 5, 149 WildChat chats): human vs human kappa 0.60 intent, 0.47 topic group; "
          "gpt-5-mini vs the humans' plurality 0.74 and 0.56.")


def _model_train(args: argparse.Namespace) -> None:
    try:
        out = train_model.run(args.version, args.base)
    except train_model.Stopped as stopped:
        # What the run computed before it stopped, the dev check included, so that train.txt keeps it; main then
        # prints the stop as one line on stderr.
        _print_training(stopped.partial)
        raise
    _print_training(out)


def _print_training(out: dict) -> None:
    """model-train's printout of run's result, or of a stop's partial one: the split, the bases, the pick and the curve,
    then the dev check, the shift and the file as far as out has them."""
    choice = out["choice"]
    print(f"Split: {out['train']:,} training and {out['dev']:,} dev items (dev: {train_model.DEV_SHARE:.0%} of "
          "real-train's users and of synthetic-train's cells).")
    print("Each base's dev kappa at its heads' C and scaling (scalars: only the two scalars standardized; all: every "
          "column), and its model file:")
    for name, c in choice["candidates"].items():
        line = (f"  {name} at revision {c.prepared.base.revision}: intent {c.kappa['intent']:.3f} "
                f"(C {c.C['intent']:g}, {c.scaling['intent']}), topic group {c.kappa['topic_group']:.3f} "
                f"(C {c.C['topic_group']:g}, {c.scaling['topic_group']}), mean {c.mean_kappa:.3f}; {c.bytes:,} bytes")
        print(line + (f"; dropped: {choice['dropped'][name]}" if name in choice["dropped"] else ""))
    pick, best = choice["pick"], choice["best"]
    if len(choice["candidates"]) == 1:
        why = "the only candidate."
    elif pick == best:
        why = "the best mean kappa."
    else:
        why = f"a smaller file within {train_model.BASE_MARGIN} of the best mean kappa, {best}'s."
    print(f"Picked {pick}: {why}")
    picked = choice["candidates"][pick]
    print(f"C and scaling: intent {picked.C['intent']:g} {picked.scaling['intent']}, "
          f"topic group {picked.C['topic_group']:g} {picked.scaling['topic_group']}.")
    print(f"Learning curve of {pick} (dev kappa, trained on a seeded random subset, each head at its best C and "
          "scaling there):")
    for point in out["curve"]:
        size = f"{point['n']:,}" + (" (all)" if point is out["curve"][-1] else "")
        print(f"  {size}: intent {point['kappa_intent']:.3f}, topic group {point['kappa_topic_group']:.3f}")
    gain = out["doubling"]
    if gain is None:
        print("No size in the curve is twice another, so there is no doubling gain.")
    else:
        more = [head.replace("_", " ") for head in ("intent", "topic_group")
                if gain[f"gain_{head}"] >= train_model.STOP_GAIN]
        verdict = f"more labels would help {' and '.join(more)}" if more else "labelling can stop"
        print(f"Last doubling, {gain['from']:,} to {gain['to']:,} items: intent {gain['gain_intent']:+.3f}, topic group "
              f"{gain['gain_topic_group']:+.3f}. By the stopping rule (more labels while a doubling gains "
              f"{train_model.STOP_GAIN} or more), {verdict}.")
    if "check" in out:
        check = out["check"]
        for head in train_model.HEADS:
            found = check["heads"][head]
            errors = found["share_errors"]
            on_wildchat = (f"{_largest(errors['wildchat'][0], ' points')} without, "
                           f"{_largest(errors['wildchat'][1])} with")
            platforms = "; ".join(f"{platform} {_largest(errors[platform][0])}, {_largest(errors[platform][1])}"
                                  for platform in PLATFORMS)
            print(f"Dev check, {head.replace('_', ' ')}: kappa {found['kappa'][0]:.3f} without the shift, "
                  f"{found['kappa'][1]:.3f} with it; largest WildChat share error {on_wildchat}; synthetic, by "
                  f"platform, without and with: {platforms}.")
        without, with_ = check["mean_kappa"]
        print(f"Dev mean kappa {without:.3f} without the shift, {with_:.3f} with it ({_signed(with_ - without, 4)}); "
              f"the run stops when the shift lowers it by more than {train_model.KAPPA_DROP}.")
    if "shift" in out:
        for head, labels in train_model.HEADS.items():
            shift = out["shift"][head]
            print(f"Shift (train plus dev), {head.replace('_', ' ')}: "
                  + ", ".join(f"{label} {_signed(d, 2)}" for label, d in zip(labels, shift["d"]))
                  + f"; residual {shift['residual'] * 100:.2f} points.")
    if "path" in out:
        # From the repo root, so that the printout goes into reports/v<N>/train.txt with no machine path in it.
        path = out["path"]
        print(f"Wrote {path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path}, {out['bytes']:,} "
              "bytes.")


def _largest(errors: dict[str, float], unit: str = "") -> str:
    """The share error of the largest size in errors (label -> error), in points, with its label: +8.4 (writing). The
    first label in errors' order on a tie."""
    label = max(errors, key=lambda label: abs(errors[label]))
    return f"{_signed(errors[label] * 100, 1)}{unit} ({label})"


def _signed(x: float, places: int) -> str:
    """x at places decimals with its sign, rounded first, so that a value that rounds to 0 prints as +0.00, not -0.00,
    which would read as a move down in train.txt."""
    return f"{round(x, places) + 0.0:+.{places}f}"


def _model_eval(args: argparse.Namespace) -> None:
    result = evaluate.evaluate(args.model_file, n_boot=args.boot)
    path = evaluate.write_report(result, store.reports_dir() / f"v{result['model']['classifier_version']}")
    print(evaluate.verdict(result))
    for what, needs, found, holds in evaluate.bar_rows(result):
        print(f"  {what}: {found}; needs {needs}. {'Holds' if holds else 'Fails'}.")
    print("\n".join(evaluate.unbiased_lines(result)))
    counts = [(name, pool["counts"]) for name, pool in result["pools"].items()]
    print("Evaluated: " + "; ".join(f"{name} {c['evaluated']:,} of {c['items']:,} items ({c['set_aside'] + c['set_aside_by_cell']:,} "
                                    f"set aside, {c['unlabelled']:,} unlabelled)" for name, c in counts) + ".")
    print(f"Wrote {path}, metrics.json and confusion.json.")


def _refresh_runner(args: argparse.Namespace) -> None:
    folder = rounds.refresh_runner(args.round)
    print(f"Wrote RUN.html and INSTRUCTIONS.md again in {folder}. Reload the runner page: its saved progress carries over. "
          "Paste the new INSTRUCTIONS.md into Claude in Chrome.")


def _nothing_to_export(out: dict) -> str:
    if out["waiting"]:
        n = sum(len(ids) for ids in out["waiting"].values())
        numbers = [str(k) for k in sorted(out["waiting"])]
        which = f" {numbers[0]}" if len(numbers) == 1 else f"s {', '.join(numbers[:-1])} and {numbers[-1]}"
        return (f"Nothing to export: the {_plural(n, 'batch', 'batches')} of round{which} {'is' if n == 1 else 'are'} "
                "waiting on an import (./bin/paste import FILE).")
    if out["complete"]:
        return "Nothing to export: every phase is complete."
    return (f"Nothing to export, though phase {out['current']} is not complete: ./bin/paste status shows where it "
            "stands.")


def _import(args: argparse.Namespace) -> None:
    out = rounds.import_file(args.file, labeller=args.labeller)
    print(f"Labeller: {out['labeller']}, from {out['source']}.")
    print(f"The file is kept as {out['copy']}.")
    for outcome in out["outcomes"]:
        print("\n".join(_outcome_lines(outcome)))
    found = {kind: [o["batch_id"] for o in out["outcomes"] if o["outcome"] == kind]
             for kind in ("stored", "refused", "not_stored", "chatbot_refused", "set_aside", "unknown", "closed",
                          "abandoned")}
    # After an import that counts, every batch still open goes in the next export; after one that does
    # not, the batches out with the user stay out.
    absent = ""
    if out["absent"]:
        absent = f" (still open{', so in the next export' if out['counts'] else ''}: {', '.join(out['absent'])})"
    unknown = f" ({', '.join(found['unknown'])})" if found["unknown"] else ""
    totals = [f"{len(found['stored'])} stored", f"{len(found['refused'])} refused",
              f"{len(found['chatbot_refused'])} refused by the chatbot",
              f"{len(out['absent'])} exported but absent from the file{absent}",
              f"{_plural(len(found['unknown']), 'unknown id', 'unknown ids')}{unknown}"]
    for kind, words in (("set_aside", "abandoned by a numbered REFUSED line"),
                        ("not_stored", "not stored for another reason"), ("closed", "stored before"),
                        ("abandoned", "abandoned before")):
        if found[kind]:
            totals.append(f"{len(found[kind])} {words} ({', '.join(found[kind])})")
    print(f"Totals: {', '.join(totals)}.")
    if not out["counts"]:
        print("This file names no batch that is out (exported since the last import that counted), so it does not "
              "count as a round coming back: the batches out stay out, and no refusal in it counts toward abandoning.")


def _outcome_lines(outcome: dict) -> list[str]:
    """What the import did with one batch: a headline, then indented details, then the REFUSED lines
    that changed nothing."""
    batch_id, kind, copies = outcome["batch_id"], outcome["outcome"], outcome["copies"]
    still_open = "still open, so in the next export."
    notes = [f"  {_sentence(note)}" for note in outcome["notes"]]
    failed = [f"  {_copy_label(copies, f['copy'])}{_sentence(f['why'])}" for f in outcome["failed"]]
    if kind == "stored":
        lines = _report_lines(outcome["report"])
        if copies > 1:
            lines[0] = f"{lines[0][:-1]}, from copy {outcome['used']} of {copies}."
        lines[1:] = [f"  {line}" for line in lines[1:]]
        lines += [f"  Copy {f['copy']} was not stored: {_sentence(f['why'])}" for f in outcome["failed"]]
        lines += [f"  Copy {n} was left unused, since a later copy was stored." for n in range(1, outcome["used"])]
        return lines + notes
    if kind == "not_stored" and outcome["labels_stored"]:
        return [f"{batch_id}: its labels were stored by an ingest or import that stopped before closing it, so this "
                f"reply is not stored; abandon it (./bin/paste abandon {batch_id}), and its labels stay."] + notes
    if kind in ("refused", "not_stored"):
        head = "refused, so nothing is stored" if kind == "refused" else "not stored"
        return [f"{batch_id}: {head}; {still_open}"] + failed + notes
    if kind == "set_aside":
        what = "item" if batch_id.startswith("L") else "cell"
        numbers = [str(done["n"]) for done in outcome["set_aside"]]
        ids = [done["id"] for done in outcome["set_aside"]]
        return [f"{batch_id}: the chatbot refused it over {what}{'' if len(numbers) == 1 else 's'} {_and(numbers)}: "
                f"{_and(ids)} {'is' if len(ids) == 1 else 'are'} set aside, and {batch_id} is abandoned, so the next "
                "export re-batches the rest."] + failed + notes
    return [{"chatbot_refused": f"{batch_id}: the chatbot refused it (a REFUSED line); {still_open}",
             "unknown": f"{batch_id}: unknown batch; nothing stored.",
             "closed": f"{batch_id}: its reply was stored before; nothing more is stored.",
             "abandoned": f"{batch_id}: the batch was abandoned; nothing is stored."}[kind]] + notes


def _copy_label(copies: int, n: int) -> str:
    return "" if copies == 1 else f"Copy {n}: "


def _and(words: list[str]) -> str:
    return words[0] if len(words) == 1 else f"{', '.join(words[:-1])} and {words[-1]}"


def _sentence(text: str) -> str:
    return text if text.endswith(".") else f"{text}."


def _plural(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


def build_wildchat_pools() -> None:
    """Download WildChat-1M into data/external/wildchat-1m/, sample it, freeze real-test and real-train,
    and record the build under "wildchat" in MANIFEST.json."""
    dest = store.data_dir() / "external" / "wildchat-1m"
    paths = wildchat.download(dest)
    print(f"{wildchat.WILDCHAT_REPO} at {wildchat.WILDCHAT_REVISION}: {len(paths)} files in {dest / 'data'}")
    rows = _Counted(wildchat.iter_rows(paths))
    sampled = wildchat.sample_items(rows, WILDCHAT_SEED)
    print(f"rows after the filter: {rows.n}")
    print(f"items after dedupe: {len(sampled)}")
    test, train = wildchat.split_pools(sampled, REAL_TEST_SIZE, REAL_TRAIN_SIZE, WILDCHAT_SEED)
    store.freeze_pool("real-test", test)
    store.freeze_pool("real-train", train)
    store.record_manifest("wildchat", {
        "repo": wildchat.WILDCHAT_REPO,
        "revision": wildchat.WILDCHAT_REVISION,
        "filter": wildchat.ROW_FILTER,
        "seed": WILDCHAT_SEED,
        "rows_after_filter": rows.n,
        "items_after_dedupe": len(sampled),
        "pool_sizes": {"real-test": len(test), "real-train": len(train)},
        "versions": _versions(),
    })
    print(f"froze real-test ({len(test)} items) and real-train ({len(train)} items); "
          f"MANIFEST.json has their sha256 and the wildchat entry")


def build_cell_pools() -> None:
    """Draw the cells of CELL_POOLS from CELL_VALUES and PLATFORM_LENGTHS, freeze each pool, and record
    the seeds, the sizes and the sha256 of both inputs under "cells" in MANIFEST.json."""
    # The bytes that are hashed are the bytes parsed, so the manifest names the inputs actually used.
    values_bytes, lengths_bytes = CELL_VALUES.read_bytes(), PLATFORM_LENGTHS.read_bytes()
    values, lengths = json.loads(values_bytes), json.loads(lengths_bytes)
    # Every pool is drawn before any is frozen, so inputs that make_cells refuses leave nothing behind.
    pools = {name: cells.make_cells(size, split, seed, values, lengths)
             for name, (split, size, seed) in CELL_POOLS.items()}
    for name, drawn in pools.items():
        store.freeze_records(name, [cells.cell_to_dict(cell) for cell in drawn])
    store.record_manifest("cells", {
        "seeds": {name: seed for name, (_, _, seed) in CELL_POOLS.items()},
        "pool_sizes": {name: len(drawn) for name, drawn in pools.items()},
        "cell_values_sha256": hashlib.sha256(values_bytes).hexdigest(),
        "platform_lengths_sha256": hashlib.sha256(lengths_bytes).hexdigest(),
        # random.Random draws the cells, so the Python version is the one that matters for a rebuild.
        "versions": {"python": platform.python_version()},
    })
    sizes = " and ".join(f"{name} ({len(drawn)} cells)" for name, drawn in pools.items())
    print(f"froze {sizes}; MANIFEST.json has their sha256 and the cells entry")


class _Counted:
    """Passes items through and counts them, so the rows can stream into sample_items."""

    def __init__(self, items: Iterable):
        self.items, self.n = items, 0

    def __iter__(self) -> Iterator:
        for item in self.items:
            self.n += 1
            yield item


def _versions() -> dict[str, str]:
    """The versions that built the pools, so they can be traced if data/ is ever rebuilt."""
    packages = ("numpy", "pandas", "pyarrow", "huggingface_hub")
    return {"python": platform.python_version(), **{name: importlib.metadata.version(name) for name in packages}}
