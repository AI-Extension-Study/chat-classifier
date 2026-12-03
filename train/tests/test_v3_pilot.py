# test_v3_pilot.py: the pilot (v3/pilot.py): the items of each pilot job, the report that compares the voters with each
# other and with Opus, and the v3-pilot, v3-check and v3-pilot-report commands. conftest.py points CHATCLS_DATA and
# CHATCLS_REPORTS at temporary folders. The providers are faked as in test_v3_votes.py; no test reaches the network or
# the Keychain.
import json

import numpy as np
import pytest

from chatcls import api_run, cli, store, taxonomy as t
from chatcls.v3 import anthropic_run, budget, jobs, pilot, pools, samples, simulate, votes
from chatcls.v3.labels import LABEL_TEMPLATE, MAIN_LABELS
from helpers import v3_query, v3_synthetic, v3_wildchat
from test_v3_cells import log_try
from test_v3_samples import trap
from test_v3_votes import fake_runs, reply

SO, MC, NV, FL, EA = MAIN_LABELS
SMALL_CHECK1 = {"wildchat": 4, "nq": 2, "msmarco": 2, "orcas": 2, "synthetic-chatgpt": 2, "synthetic-gemini": 2,
                "synthetic-claude": 2, "synthetic-ai_mode": 2}
SMALL_CHECK2 = {"wildchat": 3, "nq": 1, "msmarco": 1, "orcas": 1, "synthetic-chatgpt": 1, "synthetic-gemini": 1,
                "synthetic-claude": 1, "synthetic-ai_mode": 1}


@pytest.fixture(autouse=True)
def _no_keychain_or_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a test reached the Keychain, the network or a real API client")

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setattr(anthropic_run.subprocess, "run", refuse)
    monkeypatch.setattr(api_run.urllib.request, "urlopen", refuse)
    monkeypatch.setattr(anthropic_run, "make_client", refuse)


# The toy set: six messages of the training pools, the first four of them the pilot set. Each labeller's (main label,
# commercial); deepseek and haiku agree on w1 and s3, so sonnet's job leaves s3 out.
TOY = {
    #      opus         deepseek     haiku        sonnet
    "w1": ((FL, False), (EA, False), (EA, False), (EA, False)),
    "w2": ((MC, False), (MC, False), (EA, False), (MC, False)),
    "q1": ((FL, False), (FL, False), (FL, True), (FL, True)),
    "s1": ((FL, True), (FL, True), (NV, True), (NV, True)),
    "s2": ((FL, True), (EA, True), (FL, True), (EA, True)),
    "s3": ((SO, False), (SO, False), (SO, False), None),
}
LABELLERS = ("opus", "deepseek", "haiku", "sonnet")
TEXTS = {"w1": "draft a polite note to my landlord about the heating", "w2": "rewrite this cover letter so it sounds warmer",
         "q1": "who painted the ceiling of the sistine chapel", "s1": "take me to the ikea website",
         "s2": "how many ounces are in a liter", "s3": "thanks, that really helped"}


def toy_items(test_pools=True):
    """Freeze the toy set into the training pools, and with test_pools a few test messages beside them, and return its
    six items as pools.read gives them (each knows its pool), in TOY's order."""
    made = {"w1": v3_wildchat(1, text=TEXTS["w1"]), "w2": v3_wildchat(2, text=TEXTS["w2"]),
            "q1": v3_query("nq", 1, text=TEXTS["q1"]),
            "s1": v3_synthetic("v3tr00001", "chatgpt", NV, True, text=TEXTS["s1"]),
            "s2": v3_synthetic("v3tr00002", "gemini", FL, True, text=TEXTS["s2"]),
            "s3": v3_synthetic("v3tr00003", "claude", SO, False, text=TEXTS["s3"])}
    store.freeze_pool(pools.WILDCHAT_TRAIN, [made["w1"], made["w2"]])
    store.freeze_pool(pools.SEARCH_TRAIN, [made["q1"]])
    store.freeze_pool(pools.SYNTHETIC_TRAIN, [made["s1"], made["s2"], made["s3"]])
    if test_pools:
        store.freeze_pool(pools.WILDCHAT_TEST, [v3_wildchat(k) for k in (10, 11, 12)])
        store.freeze_pool(pools.SEARCH_TEST, [v3_query("msmarco", 1), v3_query("orcas", 1)])
    by_id = {item.item_id: item for item in pools.read(pools.TRAIN_POOLS)}
    return {key: by_id[item.item_id] for key, item in made.items()}


def toy_round(monkeypatch, test_pools=True):
    """The toy set frozen (toy_items), check 1 and the pilot set patched to its six messages and their first four, and
    round 1's four jobs made and answered. Returns the items by TOY's keys."""
    items = toy_items(test_pools)
    six = list(items.values())
    monkeypatch.setattr(samples, "check1_items", lambda: six)
    monkeypatch.setattr(samples, "pilot_items", lambda: six[:4])
    toy_jobs(items)
    return items


def fast_simulations(monkeypatch):
    """Quick stand-ins for simulate's gap_pass and share_pass, so the real size_synthetic_test runs in no time."""
    monkeypatch.setattr(simulate, "gap_pass", lambda shares, d, n_cells, **kwargs: {"pass_share": 0.9, "mean_width": 0.03})
    monkeypatch.setattr(simulate, "share_pass", lambda shares, d, n_items, **kwargs: {"pass_share": 1.0, "mean_width": 0.01})


def toy_jobs(items, round_no=1):
    """The round's four jobs, each with one whole try that labels its items as TOY says."""
    key_of = {item.item_id: key for key, item in items.items()}
    for k, labeller in enumerate(LABELLERS):
        mine = [item for key, item in items.items() if TOY[key][k] is not None]
        if labeller == "opus":
            name, line = votes.check_job(1, round_no), votes.CHECK_LINE
        else:
            name, line = votes.pilot_job(labeller, round_no), votes.pilot_line(labeller, round_no)
        votes.make_job(name, mine, voter=labeller, line=line)
        labels = {item.item_id: TOY[key_of[item.item_id]][k] for item in mine}
        for paste in jobs.read_job(name)["pastes"]:
            log_try(jobs.jobs_root() / name, paste["id"], 1, reply(paste, labels), True, votes.MODELS[labeller][1])


USAGE = ({"prompt_tokens": 3000, "completion_tokens": 7000}, {"prompt_tokens": 3000, "completion_tokens": 9000})


def line_1(accepted=8, usages=USAGE):
    """Line 1's training chats as Task 6 leaves them: gen-train's log, one try a paste with each of usages (6,000 tokens
    in and 16,000 out by default), and the frozen pool's accepted cells in MANIFEST.json."""
    jobs.create_job("gen-train", line=1, provider="deepseek", model="deepseek-flash", kind="gen",
                    template="v3-generate-prompt.txt",
                    pastes=[{"id": f"P000{k}", "kind": "gen", "paste": "x", "cells": [{"cell_id": f"v3tr0000{k}"}]}
                            for k in (1, 2)])
    folder = jobs.jobs_root() / "gen-train"
    for k, usage in enumerate(usages, 1):
        entry = {"id": f"P000{k}", "try": 1, "ok": True, "why": "", "cost": 0.002, "model": "deepseek-flash",
                 "usage": usage, "request": f"r{k}", "at": "x"}
        with (folder / "log.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
    store.record_manifest("v3_synthetic", {pools.SYNTHETIC_TRAIN: {"accepted_cells": accepted}})


def test_the_pilot_report_of_a_toy_set(monkeypatch):
    items = toy_round(monkeypatch)
    six = list(items.values())
    line_1()
    # Every read below happens inside test_v3_samples.py's trap: a read of a test pool's items raises.
    asked = trap(monkeypatch, pools.TEST_POOLS)
    sized, shared = [], []
    canned = {"table": [{"cells": 1260, "pass_share": 0.85, "mean_width": 0.06, "affordable": True, "short": [],
                         "needs": {"2": 1.0, "4": 2.0, "5": 0.5, "6": 0.25}}], "pick": 1260, "why": "the toy's pick"}

    def size_synthetic_test(**kwargs):
        sized.append(kwargs)
        return canned

    def share_pass(shares, d, n_items, **kwargs):
        shared.append((list(shares), d, n_items, kwargs))
        return {"pass_share": 0.9, "mean_width": 0.02}

    monkeypatch.setattr(simulate, "size_synthetic_test", size_synthetic_test)
    monkeypatch.setattr(simulate, "share_pass", share_pass)
    result = pilot.compare()
    assert result["round"] == 1 and result["jobs"] == {"deepseek": "pilot-deepseek", "haiku": "pilot-haiku",
                                                       "sonnet": "pilot-sonnet", "opus": "check1-opus"}
    assert result["prompts"] == dict.fromkeys(result["jobs"].values(), t.PINNED[LABEL_TEMPLATE])
    assert result["messages"] == {"check1": 6, "pilot": 4, "by_stratum": {
        "wildchat": 2, "nq": 1, "synthetic-chatgpt": 1, "synthetic-gemini": 1, "synthetic-claude": 1}}
    assert result["labelled"] == {"deepseek": {"asked": 6, "labelled": 6}, "haiku": {"asked": 6, "labelled": 6},
                                  "sonnet": {"asked": 5, "labelled": 5}, "opus": {"asked": 6, "labelled": 6}}

    def scores(n, kappa, agreement, flag_n, flag_kappa, flag_agreement):
        return {"main": {"n": n, "kappa": pytest.approx(kappa), "agreement": pytest.approx(agreement)},
                "commercial": {"n": flag_n, "kappa": pytest.approx(flag_kappa), "agreement": pytest.approx(flag_agreement)}}

    # Between the voters, on the pilot set (w1, w2, q1, s1). deepseek-haiku's main labels agree on w1 and q1 (2 of 4);
    # by chance, from deepseek's EA 1, MC 1, FL 2 and haiku's EA 2, FL 1, NV 1, they would agree (1*2 + 2*1) / 16 of
    # the time, so kappa is (8 - 4) / (16 - 4) = 1/3. The rest by the same sums.
    assert result["between_voters"] == {"deepseek-haiku": scores(4, 1 / 3, 0.5, 4, 0.5, 0.75),
                                        "deepseek-sonnet": scores(4, 2 / 3, 0.75, 4, 0.5, 0.75),
                                        "haiku-sonnet": scores(4, 2 / 3, 0.75, 4, 1.0, 1.0)}
    # Against Opus, on the check-1 set. The voted labels: w1 EA no, w2 MC no (sonnet's), q1 FL yes (sonnet's flag), s1 NV
    # yes and s2 EA yes (sonnet's), s3 SO no. Their main labels agree with Opus's on w2, q1 and s3: chance (1*4 + 1 + 1)
    # / 36, kappa (18 - 6) / (36 - 6) = 0.4.
    assert result["against_opus"] == {"deepseek": scores(6, 7 / 13, 4 / 6, 6, 1.0, 1.0),
                                      "haiku": scores(6, 1 / 3, 0.5, 6, 2 / 3, 5 / 6),
                                      "sonnet": scores(5, 0.25, 0.4, 5, 8 / 13, 0.8),
                                      "voted": scores(6, 0.4, 0.5, 6, 2 / 3, 5 / 6)}
    # Rows are Opus's labels, columns the voted ones, both in MAIN_LABELS' order. Opus's four fact_lookups went to
    # explanation_advice (w1, s2), fact_lookup (q1) and navigational (s1).
    assert result["confusion"] == {"rows": "opus", "columns": "voted", "labels": list(MAIN_LABELS),
                                   "matrix": [[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 1, 1, 2],
                                              [0, 0, 0, 0, 0]]}
    assert result["most_confused"] == [
        {"labels": [FL, EA], "count": 2, "opus_items": 4, "share": 0.5},
        {"labels": [NV, FL], "count": 1, "opus_items": 4, "share": 0.25}]
    # Splits between deepseek and haiku on the check-1 set: w2, q1, s1 and s2.
    assert result["splits"] == {"overall": {"items": 6, "splits": 4, "rate": pytest.approx(2 / 3)}, "by_group": {
        "wildchat": {"items": 2, "splits": 1, "rate": 0.5}, "nq": {"items": 1, "splits": 1, "rate": 1.0},
        "msmarco": {"items": 0, "splits": 0, "rate": None}, "orcas": {"items": 0, "splits": 0, "rate": None},
        "synthetic": {"items": 3, "splits": 2, "rate": pytest.approx(2 / 3)}}}
    # The synthetic chats' voted labels against the need they were written for: s1 and s3 got theirs, s2 did not.
    assert result["intended"] == {
        "overall": {"items": 3, "intended": 2, "share": pytest.approx(2 / 3)},
        "by_platform": {"chatgpt": {"items": 1, "intended": 1, "share": 1.0},
                        "gemini": {"items": 1, "intended": 0, "share": 0.0},
                        "claude": {"items": 1, "intended": 1, "share": 1.0},
                        "ai_mode": {"items": 0, "intended": 0, "share": None}},
        "by_kind": {SO: {"items": 1, "intended": 1, "share": 1.0}, MC: {"items": 0, "intended": 0, "share": None},
                    NV: {"items": 1, "intended": 1, "share": 1.0}, FL: {"items": 1, "intended": 0, "share": 0.0},
                    EA: {"items": 0, "intended": 0, "share": None}}}
    # The sizing's inputs. d: deepseek differs from the voted label on s1 (1 of 6), haiku on w2 and s2 (2 of 6). The
    # synthetic shares are the voted labels of s1, s2 and s3. Line 1 spent 6,000 tokens in and 16,000 out on 8 accepted
    # cells: 750 and 2,000 a cell, which Haiku's batch price makes 0.5 * (750 * 0.10 + 2,000 * 0.50) / 1e6, times 1.5.
    # Each paste's one try cost $0.001, and a job has a paste for its dev messages and one for its train messages.
    dev = sum(pools.is_dev(item) for item in six)
    spent = {labeller: 0.001 * len(jobs.read_job(name)["pastes"]) for labeller, name in result["jobs"].items()}
    assert spent["deepseek"] == 0.001 * (1 + (0 < dev < 6))
    assert len(sized) == 1
    kwargs = dict(sized[0])
    shares = kwargs.pop("shares")
    assert isinstance(shares, np.ndarray) and list(shares) == pytest.approx([1 / 3, 0, 1 / 3, 0, 1 / 3])
    assert kwargs == {
        "d": pytest.approx(0.25), "cost_per_cell": pytest.approx(0.5 * (750 * 0.10 + 2000 * 0.50) / 1e6 * 1.5),
        "cost_per_message": pytest.approx({2: spent["deepseek"] / 6, 5: spent["haiku"] / 6, 6: spent["sonnet"] / 5}),
        "line_left": pytest.approx({2: 10 - spent["deepseek"], 4: 5.0, 5: 5.0, 6: 10.0}),
        "other_messages": 11, "test_dev_messages": 5 + dev, "split_rate": pytest.approx(2 / 3)}
    assert result["sizing"] == {**canned, "error": None, "inputs": {
        "d": pytest.approx(0.25), "disagreement": {"deepseek": pytest.approx(1 / 6), "haiku": pytest.approx(1 / 3)},
        "shares": pytest.approx([1 / 3, 0, 1 / 3, 0, 1 / 3]), "tokens_per_cell": {"input": 750.0, "output": 2000.0},
        "accepted_cells": 8, "cost_per_cell": pytest.approx(0.5 * (750 * 0.10 + 2000 * 0.50) / 1e6 * 1.5),
        "other_messages": 11, "dev_messages": dev, "test_dev_messages": 5 + dev, "split_rate": pytest.approx(2 / 3)}}
    # WildChat's rule at 5,000 test messages, two a user, with the WildChat check-1 items' voted shares (w1 EA, w2 MC).
    assert shared == [([0, 0.5, 0, 0, 0.5], pytest.approx(0.25), 5000, {})]
    assert result["wildchat_rule"] == {"messages": 5000, "shares": [0, 0.5, 0, 0, 0.5], "d": pytest.approx(0.25),
                                       "pass_share": 0.9, "mean_width": 0.02}
    # The cost: each voter's measured cost a message, and lines 2, 5 and 6 at the picked size, 1,260 cells.
    assert result["costs"]["measured"] == {
        labeller: {"messages": n, "spent": pytest.approx(spent[labeller]), "per_message": pytest.approx(spent[labeller] / n)}
        for labeller, n in (("deepseek", 6), ("haiku", 6), ("sonnet", 5), ("opus", 6))}
    every, test_dev = 11 + 4 * 1260, 5 + dev + 4 * 1260
    assert result["costs"]["at_full_size"] == {"cells": 1260, "messages": every, "test_and_dev_messages": test_dev, "lines": {
        "2": {"projected": pytest.approx(every * spent["deepseek"] / 6), "left": pytest.approx(10 - spent["deepseek"])},
        "5": {"projected": pytest.approx(every * spent["haiku"] / 6), "left": 5.0},
        "6": {"every_split": pytest.approx(every * 2 / 3 * spent["sonnet"] / 5),
              "test_and_dev_splits": pytest.approx(test_dev * 2 / 3 * spent["sonnet"] / 5), "left": 10.0}}}

    # The files: pilot.md and pilot.json, with no message text and no item id in either.
    folder = store.reports_dir() / "v3"
    path = pilot.write(result, folder)
    assert path == folder / "pilot.md"
    texts = {name: (folder / name).read_text(encoding="utf-8") for name in ("pilot.md", "pilot.json")}
    assert json.loads(texts["pilot.json"]) == result
    for text in texts.values():
        for key, item in items.items():
            assert TEXTS[key] not in text and item.item_id not in text
    md = texts["pilot.md"]
    assert md.startswith("# v3 pilot, round 1\n")
    assert "| deepseek-haiku | 4 | 0.333 | 50.0% | 4 | 0.500 | 75.0% |" in md
    assert "| voted | 6 | 0.400 | 50.0% | 6 | 0.667 | 83.3% |" in md
    assert "| fact_lookup | 0 | 0 | 1 | 1 | 2 |" in md
    assert "fact_lookup and explanation_advice: 2 messages (50.0% of the 4 Opus gave either label)" in md
    assert "the toy's pick" in md and "1,260" in md
    # Round 2's report goes beside round 1's.
    assert pilot.write({**result, "round": 2}, folder) == folder / "pilot2.md"
    assert (folder / "pilot2.json").exists() and (folder / "pilot.md").read_text(encoding="utf-8") == md
    # v3-pilot-report writes the same files.
    (folder / "pilot.md").unlink()
    assert cli.main(["v3-pilot-report"]) == 0
    assert (folder / "pilot.md").read_text(encoding="utf-8") == md
    # The report took the training pools' items, for the dev count, and the test pools' sizes from MANIFEST.json only.
    assert set(asked) == set(pools.TRAIN_POOLS)


def test_the_report_reads_each_round_as_it_was_made(monkeypatch):
    # A sharpened prompt changes the pin, but round 1's report still reads round 1's jobs; a round with no jobs stops.
    toy_round(monkeypatch)
    line_1()
    fast_simulations(monkeypatch)
    before = pilot.compare()
    monkeypatch.setitem(t.PINNED, LABEL_TEMPLATE, "0" * 64)
    assert pilot.compare() == before
    with pytest.raises(ValueError, match="pilot2-deepseek"):
        pilot.compare(2)


def test_a_round_whose_jobs_were_made_with_different_prompts_is_refused(monkeypatch):
    # Sonnet's pilot job made after the prompt was sharpened: the round would compare votes of two prompts.
    toy_round(monkeypatch)
    line_1()
    fast_simulations(monkeypatch)
    path = jobs.jobs_root() / "pilot-sonnet" / "job.json"
    path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), "template_sha256": "1" * 64}),
                    encoding="utf-8")
    with pytest.raises(ValueError, match="different label prompts") as refused:
        pilot.compare()
    pin = t.PINNED[LABEL_TEMPLATE]
    for name, sha256 in (("pilot-deepseek", pin), ("pilot-haiku", pin), ("pilot-sonnet", "1" * 64), ("check1-opus", pin)):
        assert f"{name} {sha256}" in str(refused.value)
    assert cli.main(["v3-pilot-report"]) == 1 and not (store.reports_dir() / "v3" / "pilot.md").exists()


@pytest.mark.parametrize("usages", [
    (),                                                                           # no try logged
    (None, None),                                                                 # tries with no usage
    ({}, {}),
    ({"prompt_tokens": 3000, "completion_tokens": 7000}, None),                   # one try's tokens not counted
    ({"prompt_tokens": 3000, "completion_tokens": 7000}, {"prompt_tokens": 3000}),
    ({"prompt_tokens": 0, "completion_tokens": 0},) * 2,                          # tokens that add up to nothing
    ({"prompt_tokens": 3000, "completion_tokens": 0},) * 2,
    ({"prompt_tokens": 0, "completion_tokens": 7000},) * 2,
])
def test_a_test_cell_is_never_priced_from_a_log_without_its_tokens(monkeypatch, usages):
    # A cell priced at $0 would make every test size affordable on line 4.
    toy_round(monkeypatch)
    line_1(usages=usages)
    fast_simulations(monkeypatch)
    with pytest.raises(ValueError, match="gen-train"):
        pilot.compare()


def test_the_report_is_written_when_no_size_is_affordable(monkeypatch, capsys):
    # One accepted cell for line 1's 6,000 tokens in and 16,000 out: Haiku would take 0.5 * (6,000 * 0.10 + 16,000 *
    # 0.50) / 1e6 * 1.5 = $0.00645 a cell, so 1,000 cells need $8.06 of line 4's $5 with the margin.
    toy_round(monkeypatch)
    line_1(accepted=1)
    fast_simulations(monkeypatch)
    result = pilot.compare()
    sizing = result["sizing"]
    assert sizing["pick"] is None and sizing["why"] is None
    assert sizing["error"].startswith("no synthetic test size is affordable: 1,000 cells, the smallest, needs more than "
                                      "line 4 has left")
    assert [row["cells"] for row in sizing["table"]] == list(simulate.SIZES)
    assert [row["short"] for row in sizing["table"]] == [[4]] * 5
    assert sizing["inputs"]["cost_per_cell"] == pytest.approx(0.00645)
    # The costs are projected at the smallest size, which the report says no line can afford.
    assert result["costs"]["at_full_size"]["cells"] == 1000
    folder = store.reports_dir() / "v3"
    md = pilot.write(result, folder).read_text(encoding="utf-8")
    assert json.loads((folder / "pilot.json").read_text(encoding="utf-8"))["sizing"] == sizing
    assert f"No synthetic test size is affordable, so none is proposed: {sizing['error']}." in md
    assert "with the 1,000-cell synthetic test, the smallest, though no size is affordable" in md
    assert "Proposed:" not in md
    assert cli.main(["v3-pilot-report"]) == 0
    assert "no synthetic test size is affordable" in capsys.readouterr().out


def test_the_report_needs_the_pools_frozen_for_their_sizes(monkeypatch):
    # The full vote's size comes from MANIFEST.json, so a pool not frozen yet stops the report, naming it.
    toy_round(monkeypatch, test_pools=False)
    line_1()
    fast_simulations(monkeypatch)
    with pytest.raises(ValueError, match="v3-wildchat-test, v3-search-test are not frozen"):
        pilot.compare()


def small_pools(test=False):
    """Training pools big enough for SMALL_CHECK1, and with test, test pools for SMALL_CHECK2."""
    sources = ("nq", "msmarco", "orcas")
    store.freeze_pool(pools.WILDCHAT_TRAIN, [v3_wildchat(k) for k in range(8)])
    store.freeze_pool(pools.SEARCH_TRAIN, [v3_query(source, k) for source in sources for k in range(4)])
    store.freeze_pool(pools.SYNTHETIC_TRAIN, [v3_synthetic(f"v3tr{k:05d}", name) for k in range(1, 5) for name in t.PLATFORMS])
    if test:
        store.freeze_pool(pools.WILDCHAT_TEST, [v3_wildchat(k) for k in range(100, 104)])
        store.freeze_pool(pools.SEARCH_TEST, [v3_query(source, k) for source in sources for k in range(100, 102)])
        store.freeze_pool(pools.SYNTHETIC_TEST, [v3_synthetic(f"v3te{k:05d}", name) for k in range(1, 3) for name in t.PLATFORMS])


def ids(name):
    return sorted(item_id for paste in jobs.read_job(name)["pastes"] for item_id in paste["item_ids"])


def test_the_pilot_commands_send_each_job_on_its_line_and_sonnet_waits_for_both_voters(monkeypatch, capsys):
    monkeypatch.setattr(samples, "CHECK1", SMALL_CHECK1)
    small_pools()
    check1, chosen = samples.check1_items(), samples.pilot_items()
    pilot_ids = {item.item_id for item in chosen}
    others = [item.item_id for item in check1 if item.item_id not in pilot_ids]
    deepseek = {item.item_id: (FL, False) for item in check1}
    haiku = {**deepseek, chosen[0].item_id: (EA, False), others[0]: (EA, False), others[1]: (FL, True)}
    calls = fake_runs(monkeypatch, {"deepseek": deepseek, "haiku": haiku, "sonnet": dict.fromkeys(deepseek, (NV, True))})
    # Sonnet's job needs both voters' pilot votes first.
    assert cli.main(["v3-pilot", "--voter", "sonnet", "--budget", "1"]) == 1
    assert "pilot-deepseek" in capsys.readouterr().err and calls == [] and jobs.job_names() == []
    assert cli.main(["v3-pilot", "--voter", "deepseek", "--budget", "0.5"]) == 0
    out = capsys.readouterr().out
    assert [call[:3] for call in calls] == [("pilot-deepseek", 0.5, votes.check)] and calls[0][3] == {"peak_ok": False}
    job = jobs.read_job("pilot-deepseek")
    assert (job["line"], job["model"]) == (2, "deepseek-flash") and ids("pilot-deepseek") == sorted(pilot_ids | set(others))
    spent = budget.line_spent(2)
    assert "Line 2 (first vote on every message): cap $10.00, spent $0.0000, left $10.0000." in out
    assert f"Line 2 (first vote on every message): cap $10.00, spent ${spent:.4f}, left ${10 - spent:.4f}." in out
    assert f"pilot-deepseek: this run spent ${spent:.4f}" in out and f"{len(check1)} votes" in out
    # Haiku's job made but not sent: sonnet still waits, and says how to finish it.
    assert cli.main(["v3-pilot", "--voter", "haiku", "--budget", "0"]) == 0
    assert cli.main(["v3-pilot", "--voter", "sonnet", "--budget", "1"]) == 1
    err = capsys.readouterr().err
    assert "pilot-haiku" in err and "./bin/paste v3-pilot --voter haiku" in err and "pilot-sonnet" not in jobs.job_names()
    assert cli.main(["v3-pilot", "--voter", "haiku", "--budget", "1"]) == 0
    assert jobs.read_job("pilot-haiku")["pastes"] == job["pastes"] and jobs.read_job("pilot-haiku")["line"] == 3
    assert cli.main(["v3-pilot", "--voter", "sonnet", "--budget", "1"]) == 0
    assert "Line 3 (pilot, 300 messages, three models): cap $5.00" in capsys.readouterr().out
    sonnet = jobs.read_job("pilot-sonnet")
    # The pilot set, and the other check-1 items where the two voters split.
    assert (sonnet["line"], sonnet["model"]) == (3, "claude-sonnet-5-5")
    assert ids("pilot-sonnet") == sorted(pilot_ids | {others[0], others[1]})
    assert pilot.job_items("sonnet") == [item for item in check1 if item.item_id in pilot_ids | {others[0], others[1]}]
    # Round 2: DeepSeek's pilot spends from the reserve, line 8; the others keep line 3.
    assert cli.main(["v3-pilot", "--voter", "deepseek", "--round", "2", "--budget", "0.5"]) == 0
    assert jobs.read_job("pilot2-deepseek")["line"] == 8 and ids("pilot2-deepseek") == ids("pilot-deepseek")
    assert "Line 8 (reserve: a rerun after the pilot, or a third voter): cap $5.00" in capsys.readouterr().out
    assert (votes.pilot_job("haiku", 2), votes.pilot_line("haiku", 2), votes.pilot_line("sonnet", 3)) == ("pilot2-haiku", 3, 3)
    assert cli.main(["v3-pilot", "--voter", "deepseek", "--round", "0", "--budget", "0.5"]) == 1


def test_v3_check_sends_opus_on_line_7_and_check_1_takes_at_most_2_dollars_in_all(monkeypatch, capsys):
    monkeypatch.setattr(samples, "CHECK1", SMALL_CHECK1)
    monkeypatch.setattr(samples, "CHECK2", SMALL_CHECK2)
    small_pools()
    labels = {item.item_id: (SO, False) for item in pools.read([*pools.TRAIN_POOLS])}
    calls = fake_runs(monkeypatch, {"opus": labels})
    assert cli.main(["v3-check", "--set", "1", "--budget", "5"]) == 0
    out = capsys.readouterr().out
    assert [call[:3] for call in calls] == [("check1-opus", 2.0, votes.check)] and votes.CHECK1_CAP == 2.0
    job = jobs.read_job("check1-opus")
    assert (job["line"], job["model"]) == (7, "claude-opus-5-5")
    assert ids("check1-opus") == sorted(item.item_id for item in samples.check1_items())
    assert "Line 7 (quality checks, ~500 + ~1,000 messages (Claude Opus 5.5)): cap $5.00" in out and "$2.00" in out
    # Round 2 of check 1 may spend what round 1 left of the $2.
    spent = jobs.job_spent("check1-opus")
    assert 0 < spent < 0.1
    assert cli.main(["v3-check", "--set", "1", "--round", "2", "--budget", "5"]) == 0
    assert calls[-1][:2] == ("check1r2-opus", 2.0 - spent) and ids("check1r2-opus") == ids("check1-opus")
    assert cli.main(["v3-check", "--set", "1", "--round", "3", "--budget", "0.001"]) == 0
    assert calls[-1][:2] == ("check1r3-opus", 0.001)
    # Check 2 is drawn from the test pools: refused until they are made, then sent with the budget given.
    assert cli.main(["v3-check", "--set", "2", "--budget", "3"]) == 1
    assert "v3-wildchat-test" in capsys.readouterr().err and "check2-opus" not in jobs.job_names()
    store.freeze_pool(pools.WILDCHAT_TEST, [v3_wildchat(k) for k in range(100, 104)])
    store.freeze_pool(pools.SEARCH_TEST, [v3_query(source, k) for source in ("nq", "msmarco", "orcas") for k in range(100, 102)])
    store.freeze_pool(pools.SYNTHETIC_TEST, [v3_synthetic(f"v3te{k:05d}", name) for k in range(1, 3) for name in t.PLATFORMS])
    labels.update({item.item_id: (FL, True) for item in pools.read([*pools.TEST_POOLS])})
    assert cli.main(["v3-check", "--set", "2", "--budget", "3"]) == 0
    assert calls[-1][:2] == ("check2-opus", 3.0) and jobs.read_job("check2-opus")["line"] == 7
    assert ids("check2-opus") == sorted(item.item_id for item in samples.check2_items())
    assert all(item_id in {item.item_id for item in pools.read([*pools.TEST_POOLS])} for item_id in ids("check2-opus"))
    # A set that is not 1 or 2, or no budget, is argparse's to refuse; a budget below 0, the command's.
    for argv in (["--set", "3", "--budget", "1"], ["--set", "1"]):
        with pytest.raises(SystemExit):
            cli.main(["v3-check", *argv])
    assert cli.main(["v3-check", "--set", "1", "--budget", "-1"]) == 1
    assert "budget" in capsys.readouterr().err
