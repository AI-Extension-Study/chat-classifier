# Classifier v2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Amended during execution:** Task 2's search adapts its step, starting at `SHIFT_STEP` and judging an overshoot on phi rather than on the gap, where Step 3 below keeps the step fixed (`train/chatcls/rebalance.py`'s docstring says how and why); Task 4 also stops when a shift leaves a WildChat share more than 1 point from its target (`SHIFT_MAX_RESIDUAL`), when a label has no WildChat item, or when a dev group is empty, and on any stop `model-train` prints what it had computed before the error.

**Goal:** Train and evaluate v2 of the chat classifier: 1,500 more WildChat labels, a feature scaling chosen on dev, and one rebalancing shift per head so the model's label shares on real chats match the reference shares.

**Architecture:** The labels come from one more labelling round through the existing pipeline (`export`, `api-run`, `import`). `rebalance.py` holds the share arithmetic and the search for the shift. `train_model.py` gains the scaling choice (folded into W and b, so the model file format and its reader do not change), out-of-fold logits, the dev check with its stop rule, and writes b + d as each head's intercepts. `model-train --version 2` prints the dev check; `model-eval` runs once.

**Tech Stack:** Python 3.12 (conda env `chat-classifier`), numpy, scikit-learn, pytest; DeepSeek's API through `./bin/paste api-run`.

**Spec:** `docs/superpowers/specs/2026-12-01-classifier-v2-design.md`, which builds on the v1 block of `docs/superpowers/specs/2026-11-30-chat-classifier-design.md`.

## Global Constraints

- IRB: nothing reads the home's `data/raw/`; only WildChat and synthetic chats go to DeepSeek; chat text goes nowhere else.
- Spending: the labelling rounds together cost at most $0.50, enforced with `--budget` (user, 2026-12-01).
- Approach A (user, 2026-12-01): one shift per head, the same for every chat. The platform never enters the model.
- Target shares for the shift: the reference (first-label) shares of the `real-train` (WildChat) items it is fitted on.
- Test pools (`real-test`, `synthetic-test`) never feed any choice: base, C, scaling, the shift, the dev check.
- The model file format, `model_file.py` and its reader do not change. Evaluation runs on the exported file.
- A model changes only with its version: v2 is version 2. `reports/v1/` and `data/models/v1-*.bin` are never touched.
- Dev check stop rule: if the shift lowers dev mean kappa (the mean over the two heads) by more than 0.02, `model-train` stops before writing v2.
- One run of `model-train --version 2` and one of `model-eval` on its file; nothing is changed after the test numbers are seen.
- Commits on `classifier-v2` need no ask; no Claude attribution; never push. Docs plain, no em dashes. Tests never touch the network.

## Review Focus

1. A shift fitted on in-sample logits: a head looks more confident on its own training rows than on new chats, so the shift would under-correct. Every logit given to the search must come from a head that did not see that item's user or cell (Task 4 test).
2. A scaling folded wrongly into W and b: the reader's features would no longer match the fitting features, and accuracy would drop with no error. The file's probabilities must equal the scaled-space head's (Task 3 test).
3. The shift fitted to the wrong rows or the wrong target: synthetic rows, or shares pooled with them, would chase the synthetic chats' label mix. The search must get only WildChat rows and WildChat reference shares (Task 4 test).
4. A search that never settles: shares move in steps of 1/n, and a target can be out of reach. The search stops at its cap and returns the best shift it saw with its residual (Task 2 test).
5. A leak through the new code paths: `run()` reads only the training pools, and the dev check uses dev items only for its report, never to fit the shift (Task 4 test).

---

### Task 1: 1,500 more WildChat labels

**Files:**
- Modify: `train/config/phases.json` (`label-train`: `"real-train": 3000`)
- Modify: `train/tests/test_train_model.py:79` (its copy of the phases)
- Modify: present-tense statements of the 1,500 target in `README.md` (dated paragraphs in the design doc stay as written)

**Interfaces:**
- Consumes: `./bin/paste export`, `./bin/paste api-run --budget USD`, `./bin/paste import FILE`, `./bin/paste status` (the labelling pipeline; `./bin/paste api-run --help` gives its arguments).
- Produces: first labels for all 3,000 `real-train` items, less any the loop sets aside, in `data/labels.jsonl`.

- [ ] **Step 1:** Set `label-train`'s `real-train` target to 3000 and update the test fixture's copy. Run the suite: `cd train && conda run -n chat-classifier python -m pytest -q -W error`. Expected: all pass.
- [ ] **Step 2:** Commit: `git commit -m "Label all 3,000 real-train items"`.
- [ ] **Step 3:** `./bin/paste export`. Expected: a new round folder holding only `label-train` batches over `real-train` (about 27). If any other phase has work, stop and report.
- [ ] **Step 4:** `./bin/paste api-run <round folder> --budget 0.50`, then `./bin/paste import <its replies file>`. Repeats that fall due come in the next round: export, run with `--budget` set to $0.50 minus what earlier rounds spent (from the run's printout and `api/log.jsonl`), and import, until `export` makes no batch.
- [ ] **Step 5:** Verify with `./bin/paste status`: `label-train` shows `real-train` at its target (set-asides listed). Report: rounds, batches, labels stored, set-asides, repeat pairs, total spend.

### Task 2: The shares and the search for a shift

**Files:**
- Create: `train/chatcls/rebalance.py`
- Test: `train/tests/test_rebalance.py`

**Interfaces:**
- Produces: `label_shares(predicted: np.ndarray, k: int) -> np.ndarray` (the share of each label index 0..k-1); `top_labels(Z: np.ndarray) -> np.ndarray` (each row's argmax, the first on a tie, as `train_model._predict`); `fit_shift(Z: np.ndarray, target: np.ndarray, tol: float = SHIFT_TOL, max_iter: int = SHIFT_ITERS) -> tuple[np.ndarray, float]` (d [k] with mean 0, and its residual: the largest absolute gap between `label_shares(top_labels(Z + d), k)` and `target`). Constants `SHIFT_TOL = 0.002`, `SHIFT_STEP = 0.5`, `SHIFT_ITERS = 2000`.

- [ ] **Step 1: Write the failing tests** in `test_rebalance.py`:
  - `test_label_shares_count_each_label`: `label_shares(np.array([0, 0, 2]), 3)` equals `[2/3, 0, 1/3]`.
  - `test_a_shift_brings_the_top_label_shares_to_the_target`: Z of 1,000 seeded rows where label 0 wins about 70%; target `[0.4, 0.3, 0.3]`. The residual is at most 0.002, equals the gap recomputed from the returned d, and `abs(d.mean()) < 1e-12`.
  - `test_shares_already_on_the_target_need_no_shift`: d is exactly zeros and the residual is at most 0.002.
  - `test_the_search_stops_at_its_cap_with_the_best_shift_seen`: 2 rows and target `[0.5, 0.25, 0.25]` (out of reach). It returns within `max_iter=50`, the residual is above 0.002, and it equals the gap recomputed from the returned d.
  - `test_a_bad_target_is_refused`: a target with a 0, a negative entry, a sum other than 1 (beyond 1e-9), or a length other than Z's columns raises ValueError.
- [ ] **Step 2: Run them:** `cd train && conda run -n chat-classifier python -m pytest -q -W error tests/test_rebalance.py`. Expected: FAIL, no module `chatcls.rebalance`.
- [ ] **Step 3: Implement `rebalance.py`.** The search is a damped fixed point on the log ratio of target to current shares:

```python
d = zeros(k); best = (gap at d, d)
for _ in range(max_iter):
    q = label_shares(top_labels(Z + d), k)
    gap = max(abs(q - target))
    keep (gap, d) if gap < best gap
    if gap <= tol: break
    d = d + SHIFT_STEP * (log(target) - log(maximum(q, 1 / (2 * n))))
    d = d - d.mean()
return best d, best gap
```

- [ ] **Step 4: Run them:** same command. Expected: PASS. Then the full suite.
- [ ] **Step 5: Commit:** `git commit -m "Rebalancing: label shares and the search for a shift"`.

### Task 3: A feature scaling chosen on dev

**Files:**
- Modify: `train/chatcls/train_model.py` (C_GRID, the scaling, the per-head choice, Prepared, Candidate, learning_curve, _refit_and_write)
- Modify: `train/chatcls/cli.py` (`_model_train`'s base and pick lines)
- Test: `train/tests/test_train_model.py`

**Interfaces:**
- Consumes: `features.featurize`, `fit_head`, `_scalar_stats`, `MIN_STD`, `SCALARS`.
- Produces (in `train_model.py`):
  - `C_GRID = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)`: scaled embedding columns are about 16 times larger than raw ones (sd about 0.06), so the best C for them is likely smaller.
  - `SCALINGS = ("scalars", "all")`: v1's scaling (only the two scalars standardized) and every column standardized.
  - `@dataclass(frozen=True, eq=False) class Scaling` with fields `kind: str`, `mean: np.ndarray`, `divisor: np.ndarray` (one entry per feature column) and methods `apply(raw) -> np.ndarray` (`(raw - mean) / divisor`), `header() -> tuple[np.ndarray, np.ndarray]` (the scalar columns' mean and divisor, for `write_model`'s `scalar_mean` and `scalar_std`), and `fold(W, b) -> tuple[np.ndarray, np.ndarray]` (the W and b that give the same logits on the reader's features, which standardize only the scalars: embedding columns of W divided by their divisor, and b less those columns of W times mean / divisor; scalar columns unchanged).
  - `scaling_of(raw: np.ndarray, kind: str) -> Scaling`. The scalar columns always come from `_scalar_stats(raw)`, so both kinds write the same header. Embedding columns: mean 0 and divisor 1 for `"scalars"`; for `"all"`, their mean and std over raw's rows, with divisor 1 where the std is below MIN_STD.
  - `_best_config(raw_tr, ytr, raw_dev, ydev, labels) -> Config`, replacing `_best_C`, where `Config` is a frozen dataclass `(kind, C, kappa, W, b, scaling)` with W and b in the scaled space. It tries each kind in SCALINGS order and each C in ascending order, scaling with `scaling_of(raw_tr, kind)`, and moves only on a strictly better dev kappa, so a tie keeps `"scalars"` and the smaller C.
  - `Prepared` holds `base, q, scale, train_items, dev_items, ytr, ydev, raw_train, raw_dev` (the scaled rows go). `Candidate` gains `scaling: dict[str, str]` (each head's kind).
  - `learning_curve(raw_train, ytr, raw_dev, ydev, seed=SEED)`: each size takes each head's `_best_config` on that subset's raw rows.
  - `_refit_and_write` scales train plus dev rows with each head's chosen kind, fits at its C, folds, and writes; the header comes from `scaling_of(raw, "scalars").header()`.

- [ ] **Step 1: Write the failing tests** in `test_train_model.py`:
  - `test_the_scalars_kind_folds_to_the_same_W_and_b`: `np.array_equal` for W and for b, so v1's files are unchanged by the fold.
  - `test_the_all_kind_folds_so_the_reader_gets_the_same_logits`: seeded raw rows with one constant embedding column, seeded W and b. Reader-space logits `fold(W, b)` applied to raw rows with only the scalars standardized by `header()` equal `W @ apply(raw).T + b` within 1e-9.
  - `test_both_kinds_write_the_same_header`: `np.array_equal` of `header()` for the two kinds on the same raw rows.
  - `test_a_head_takes_the_kind_and_C_with_the_best_dev_kappa`: a faked dev kappa by (kind, C). All tie: `("scalars", 0.01)`. `"all"` strictly better at C 0.1: `("all", 0.1)`. Every (kind, C) pair of SCALINGS and C_GRID is tried.
  - `test_a_file_with_the_all_kind_gives_the_scaled_space_probabilities`: with `SCALINGS` patched to `("all",)`, `build` writes a file whose `read_model` probabilities equal the softmax of the scaled-space head's logits within 1e-5.
  - Update the existing tests whose expected fits or printouts change (the C choice, the curve's fits per size, the CLI printout); their intent stays.
- [ ] **Step 2: Run them:** `cd train && conda run -n chat-classifier python -m pytest -q -W error tests/test_train_model.py`. Expected: the new tests FAIL (no `Scaling`, no `_best_config`).
- [ ] **Step 3: Implement** the interfaces above. `model-train`'s base lines give each head's kind next to its C, and the pick's line reads `C and scaling: intent <C> <kind>, topic group <C> <kind>.`
- [ ] **Step 4: Run them, then the full suite.** Expected: PASS, output pristine.
- [ ] **Step 5: Commit:** `git commit -m "Training: choose each head's feature scaling with its C on dev, folded into W and b"`.

### Task 4: The shift in training, and the dev check

**Files:**
- Modify: `train/chatcls/train_model.py` (out-of-fold logits, the shift, the dev check, `_refit_and_write`, `run`)
- Modify: `train/chatcls/cli.py` (`_model_train` prints the dev check and the shift)
- Test: `train/tests/test_train_model.py`

**Interfaces:**
- Consumes: `rebalance.fit_shift`, `rebalance.label_shares`, `rebalance.top_labels` (Task 2); `Config`, `scaling_of`, `_best_config` (Task 3); `_unit`.
- Produces (in `train_model.py`):
  - `FOLDS = 5`, `KAPPA_DROP = 0.02`.
  - `out_of_fold_logits(raw, y, units, labels, kind, C, folds=FOLDS, seed=SEED) -> np.ndarray` [n, k]. The distinct units are sorted, shuffled with `random.Random(f"{seed}:folds")`, and dealt to folds in turn (unit i to fold i % folds). Each fold's rows get the logits of a head fitted on the other folds' rows at C, scaled with `scaling_of(those rows, kind)`.
  - `wildchat_shift(raw, y, items, labels, kind, C) -> tuple[np.ndarray, float]`: `out_of_fold_logits` over all the items (units from `_unit`), then `fit_shift` on the rows of WildChat items (`item.source == "wildchat"`) with target `label_shares` of those items' reference labels.
  - `rebalance_check(candidate) -> dict`: per head, the chosen config fitted on the training split, d from `wildchat_shift` over the training split only, and on dev, without and with d: kappa, and each label's share error (model share minus reference share) on dev's WildChat items and on each platform's synthetic items. Returns `{"heads": {head: {"d", "residual", "kappa": (without, with), "share_errors": {group: (without, with)}}}, "kappa_drop", "stop"}`, where `kappa_drop` is the dev mean kappa without d minus with d, and `stop` is `kappa_drop > KAPPA_DROP + 1e-9`.
  - `_refit_and_write` adds, per head, d from `wildchat_shift` over train plus dev to the folded b, and returns the path with each head's d and residual.
  - `run()` runs `rebalance_check` on the pick after the curve. When `stop` is true it raises ValueError naming both dev mean kappas and writes nothing; otherwise it writes, and its result gains `"check"` and `"shift"`.

- [ ] **Step 1: Write the failing tests** in `test_train_model.py`:
  - `test_no_item_gets_logits_from_a_head_that_saw_its_unit`: a spy on `fit_head` records each fit's rows. For every fold, the units of its rows and of that fit's rows are disjoint; every row gets logits once; the same seed gives the same folds.
  - `test_the_shift_is_fitted_on_wildchat_rows_to_wildchat_shares`: a spy on `rebalance.fit_shift`. Z has as many rows as there are WildChat items, and the target equals `label_shares` of their reference labels, with synthetic items present in the fit.
  - `test_the_dev_check_reports_kappa_and_share_errors_with_and_without_the_shift`: a toy split where the head over-predicts one label on WildChat. With d, the largest absolute WildChat dev share error is smaller than without, and every group key (`"wildchat"` and each platform) is present.
  - `test_model_train_stops_before_writing_when_the_shift_costs_dev_kappa`: dev kappas faked so the drop is 0.0201: ValueError, no file in `data/models/`. A drop of exactly 0.02: the file is written.
  - `test_the_file_carries_the_shift_in_its_intercepts`: `read_model` probabilities equal the softmax of folded `W x + b + d` within 1e-5, and its predictions equal the top labels of those logits.
  - `test_model_train_prints_the_dev_check_and_the_shift`: the CLI test asserts the dev check lines, the shift line, and `set(faked.read) == {"real-train", "synthetic-train"}`.
- [ ] **Step 2: Run them:** `cd train && conda run -n chat-classifier python -m pytest -q -W error tests/test_train_model.py`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement** the interfaces above. The printout, after the curve, per head: `Dev check, <head>: kappa <without> without the shift, <with> with it; largest WildChat share error <without> (<label>) without, <with> (<label>) with; synthetic, by platform: ...`; then `Shift (train plus dev), <head>: <label> <+d.dd>, ...; residual <r> points.` A stop is the CLI's one-line error and exit code 1.
- [ ] **Step 4: Run them, then the full suite.** Expected: PASS, output pristine.
- [ ] **Step 5: Commit:** `git commit -m "Training: one shift per head from out-of-fold WildChat predictions, with a dev check that can stop the run"`.

### Task 5: Train and evaluate v2

**Files:**
- Create: `reports/v2/report.md`, `reports/v2/metrics.json`, `reports/v2/confusion.json`, `reports/v2/train.txt`
- Modify: `README.md` (the v2 line in "Training and evaluation"), the main design doc (a dated v2 paragraph), home `docs/repos/chat-classifier.md` (left uncommitted)

- [ ] **Step 1:** `./bin/paste model-train --version 2`, keeping its stdout as `reports/v2/train.txt`. If the dev check stops it, do not run `model-eval`: write the dev check into the design doc's v2 paragraph, commit that, and report.
- [ ] **Step 2:** `./bin/paste model-eval data/models/v2-<base>.bin`, once.
- [ ] **Step 3:** Write the dated v2 paragraph in the main design doc. Cover:
  - what changed from v1: 3,000 real-train labels, each head's scaling and C, the shift;
  - the dev check numbers;
  - a small table of every bar rule, v1 against v2;
  - the verdict;
  - the test-set reuse note (v2's direction was chosen after v1's test result; its own choices come from training and dev data only).
  
  Every number comes from `train.txt`, `report.md` or `metrics.json`.
- [ ] **Step 4:** Commit `reports/v2/`, the README and the design doc (check that the reports hold aggregates only, with no machine paths). The model file stays in `data/models/`.
