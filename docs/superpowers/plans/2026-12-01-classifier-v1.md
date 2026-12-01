# Classifier v1 (Python) Implementation Plan

Rulings during execution amended Tasks 4 and 5; the design doc's Classifier v1 block lists what changed under "Method changes made while the plan ran" (`docs/superpowers/specs/2026-11-30-chat-classifier-design.md`).

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train v1 of the chat classifier in Python (frozen Model2Vec static embeddings, 8-bit, plus one multinomial logistic regression per classifier, for intent and topic group), export it as one binary model file, and evaluate that file per platform against the design doc's bar.

**Architecture:** `embed.py` loads a base model (WordPiece tokenizer + vectors). `features.py` quantizes the vectors and turns an item into one feature vector (target-message mean embedding, context mean embedding, two scalars). `model_file.py` writes and reads the versioned binary file and predicts from it; it is the reference the later TypeScript package must match. `train_model.py` splits the training pools, fits the heads, draws the learning curve and picks the base. `evaluate.py` reads the exported file, scores the frozen test pools and checks the bar. CLI: `./bin/paste model-train`, `./bin/paste model-eval`.

**Tech Stack:** Python 3.12 (conda env `chat-classifier`), numpy, scikit-learn, Hugging Face `tokenizers` and `safetensors`, `huggingface_hub` (download only), pytest.

**Spec:** `docs/superpowers/specs/2026-11-30-chat-classifier-design.md` (Scope; Unit and outputs; Data; Model; Evaluation and the bar; the dated paragraphs of 2026-12-01: DeepSeek labels, work dropped, the labeller pilot, no hand-labelled set).

## Global Constraints

- IRB: train and evaluate only on WildChat (public) and the synthetic pools; nothing reads the home's `data/raw/`; no chat text leaves this machine (no API call anywhere in this plan).
- v1 classifiers: intent (`asking`, `doing`, `expressing`) and topic group (`writing`, `practical_guidance`, `technical_help`, `multimedia`, `seeking_information`, `self_expression`, `other_unknown`). Work was dropped (user, 2026-12-01); its labels stay in `data/labels.jsonl`, unused.
- Reference labels: the first labels (`not is_repeat`) in `data/labels.jsonl`, from `api.deepseek.com deepseek-flash` (user, 2026-12-01: "just use labels we have").
- Unit: each item's last turn is the user message to classify, with up to 10 turns before it as context, each cut as the labeller saw it: `items.MAX_CONTEXT_TURNS` (10), `items.USER_CUT` (5,000), `items.ASSISTANT_CUT` (1,500), through `items._shown_text`.
- Features (spec, Model): "the mean-pooled embedding of the target message and the mean-pooled embedding of its context, concatenated, plus a few cheap scalars (message length, position in the chat)".
- Heads (spec, Model): "one multinomial logistic regression per classifier ... on frozen embeddings, with unweighted classes, since class weights would bias the shares".
- Base (spec, Model): Model2Vec-family English static embeddings; "its tokenizer must be portable to plain TypeScript with exact parity (BERT-style WordPiece is the easy case), and its licence must allow shipping it"; vectors quantized to 8 bits; vocabulary pruned only if the file would pass the size budget.
- "Evaluation always runs on the exported, quantized model file, read by a Python reader of the same format."
- Test pools (`real-test`, `synthetic-test`) never feed training, the dev split, the choice of C or the choice of base.
- The bar (spec, Evaluation, with work removed): real set, every label's share error has its 90% interval within ±3 points; synthetic sets, for every label and every pair of platforms, the 90% interval of the difference of the two platforms' share errors lies within ±5 points; κ against the reference labels at least 0.60 (intent) and 0.47 (topic group); the model file at most 10 MB (speed is measured in the TypeScript plan).
- Set-asides are read with `workflow.set_aside()` and reported per pool with the evaluation.
- Commits on the branch `classifier-v1` (from `labelling-pipeline`); pushing and pull requests need the user's yes; no Claude attribution. Docs plain, no em dashes. Tests never touch the network.
- Out of scope, for the TypeScript plan: the package, the tokenizer port and its parity tests, the runtime benchmark, the English check that skips messages in the browser, and releasing weights under `model/`.

## Review Focus

1. A test-pool item reaching training or the dev split: the matrices built for training must hold no `real-test` or `synthetic-test` id (Task 4 test).
2. A synthetic cell split between training and dev: its four platform versions must land on one side, or dev κ is inflated (Task 4 test).
3. Numbers reported from the in-memory model instead of the exported file: `evaluate` takes a file path, and a file whose bytes changed is refused (Tasks 3 and 5 tests).
4. An empty target message or a chat with no context: a zero vector, never NaN (Task 2 test).
5. The wrong bootstrap unit for platform gaps: synthetic intervals resample cells, so a bias equal on every platform gives a gap of exactly zero (Task 5 test).

---

### Task 1: Environment and base embeddings

**Files:**
- Modify: `train/environment.yml` (add `scikit-learn`, `tokenizers`, `safetensors` from conda-forge; then pin the installed versions)
- Create: `train/chatcls/embed.py`
- Test: `train/tests/test_embed.py`

**Interfaces:**
- Produces: `Base` (frozen dataclass: `name: str`, `tokenizer_json: str`, `vectors: np.ndarray` float32 `[vocab, dims]`, `licence: str`); `load_base_dir(path: Path, name: str, licence: str) -> Base`; `fetch_base(repo_id: str) -> Base` (network: `huggingface_hub.snapshot_download` of `tokenizer.json`, `model.safetensors`, `README.md`, and `model_info(repo_id).card_data.license`); `CANDIDATES = ("minishlab/potion-base-2M", "minishlab/potion-base-4M", "minishlab/potion-base-8M")`; `LICENCES = {"mit", "apache-2.0"}`.

- [ ] **Step 1: The user approves updating the project env.** Their global rule forbids installing into a project env unaided: ask, then run `conda env update -n chat-classifier -f train/environment.yml`, read the installed versions with `conda list -n chat-classifier`, and pin them in `environment.yml`.
- [ ] **Step 2: Write the failing tests** with a tiny base built in `tmp_path` (a `tokenizers` WordPiece tokenizer over a 12-token vocab saved as `tokenizer.json`, a `[12, 4]` float32 array saved with `safetensors.numpy.save_file`):
  - `test_a_wordpiece_base_loads_with_its_vectors`: `load_base_dir(...)` returns the array unchanged and the tokenizer JSON as written.
  - `test_a_tokenizer_that_is_not_wordpiece_is_refused`: a BPE `tokenizer.json` raises `ValueError` matching `"WordPiece"`.
  - `test_vectors_must_match_the_vocab`: a `[11, 4]` array raises `ValueError` matching `"12 tokens"`.
  - `test_a_licence_that_does_not_allow_shipping_is_refused`: licence `"cc-by-nc-4.0"` raises `ValueError` matching `"licence"`.
  - `test_the_safetensors_file_must_hold_one_matrix`: two tensors raise `ValueError`.
- [ ] **Step 3: Run them:** `cd train && conda run -n chat-classifier python -m pytest -q tests/test_embed.py` fails with `ModuleNotFoundError: chatcls.embed`.
- [ ] **Step 4: Implement `embed.py`.** The tokenizer check reads `json.loads(tokenizer_json)["model"]["type"] == "WordPiece"`; the vocab size is `len(...["model"]["vocab"])`.
- [ ] **Step 5: Run the tests** (pass), then the whole suite (`python -m pytest -q -W error`).
- [ ] **Step 6: Fetch the three candidates once** (`fetch_base` for each) and note in the task report each one's vocab size, dims, licence and tokenizer type. A candidate that fails a check is dropped, with the reason.
- [ ] **Step 7: Commit** (`environment.yml`, `embed.py`, the test).

### Task 2: Quantization and features

**Files:**
- Create: `train/chatcls/features.py`
- Test: `train/tests/test_features.py`

**Interfaces:**
- Consumes: `Base` (Task 1); `items.Item`, `items._shown_text`, `items.MAX_CONTEXT_TURNS`.
- Produces: `quantize(vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]` (int8 `[V, d]`, float32 row scales `[V]`); `dequantize(q, scale) -> np.ndarray`; `Embedder(tokenizer_json: str, q: np.ndarray, scale: np.ndarray)` with `ids(text: str) -> list[int]` and `pool(texts: list[str]) -> np.ndarray` (`[d]`); `raw_features(item: Item, embedder: Embedder) -> np.ndarray` (`[2d + 2]`); `featurize(items: list[Item], embedder: Embedder) -> np.ndarray` (`[n, 2d + 2]`); `SCALARS = ("log_words", "log_position")`.

Rules the tests pin:
- Quantization is symmetric per row: `scale = max|row| / 127` (a zero row gets scale 1), `q = round(row / scale)` clipped to ±127.
- `ids` encodes without special tokens (`add_special_tokens=False`).
- `pool` is the mean of the dequantized rows of every token of every text, then L2-normalized; no tokens gives the zero vector.
- Target: `pool([_shown_text(item.turns[-1])])`. Context: `pool` over `_shown_text` of the up to `MAX_CONTEXT_TURNS` turns before it.
- Scalars, unscaled here: `log1p` of the target's word count (whitespace split), and `log1p` of the number of user turns before the target. Standardization happens in the model file (Task 3), with means and deviations from the training data.

- [ ] **Step 1: Write the failing tests** (toy base from Task 1's helpers, moved to `tests/helpers.py`):
  - `test_quantization_is_per_row_and_round_trips_within_half_a_step`: `abs(dequantize(*quantize(v)) - v) <= scale/2 + 1e-7` row by row; an all-zero row stays zero.
  - `test_pool_is_the_normalized_mean_of_token_rows_and_zero_for_no_tokens`: exact values on a 2-token text; `pool([""])` is all zeros and has no NaN.
  - `test_features_use_the_last_turn_as_target_and_at_most_ten_turns_of_context_cut_as_labelled`: a 13-turn item uses only the 10 turns before the target as context (turns 3 to 12, counting from 1); a 6,000-character assistant turn is pooled from its first 1,500 characters (`_shown_text`).
  - `test_the_scalars_are_log_words_and_log_user_turns_before`: exact values for a 3-word target after two user turns.
- [ ] **Step 2: Run them** (fail: no module), **Step 3: implement**, **Step 4: run them and the suite** (pass), **Step 5: commit.**

### Task 3: The model file

**Files:**
- Create: `train/chatcls/model_file.py`
- Test: `train/tests/test_model_file.py`

**Interfaces:**
- Consumes: `Embedder`, `raw_features`, `quantize` (Task 2).
- Produces: `MAGIC = b"CHATCLS\x01"`; `FORMAT = 1`; `write_model(path: Path, *, version: int, base_name: str, tokenizer_json: str, q: np.ndarray, scale: np.ndarray, scalar_mean: np.ndarray, scalar_std: np.ndarray, heads: dict[str, tuple[list[str], np.ndarray, np.ndarray]]) -> Path` (heads: name -> (labels, W `[k, 2d+2]`, b `[k]`)); `read_model(path: Path) -> ModelFile`; `ModelFile` with `.header: dict`, `.features(item) -> np.ndarray` (raw features with the scalars standardized), `.predict(item) -> dict[str, tuple[str, np.ndarray]]` (label and softmax probabilities per head), `.predict_many(items) -> dict[str, list[str]]`.

The format, v1 (the TypeScript plan reads exactly this; amended 2026-12-01 by the controller's ruling after Task 3, below): `MAGIC`, then a little-endian uint32 header length, then the header as UTF-8 JSON: `{"format": 1, "classifier_version", "base", "dims", "vocab_size", "scalars": ["log_words", "log_position"], "scalar_mean", "scalar_std", "context": {"max_turns": 10, "user_cut": 5000, "assistant_cut": 1500}, "classifiers": [{"name": "intent", "labels": [...]}, {"name": "topic_group", "labels": [...]}], "tokenizer": <tokenizer.json text>}`, padded with trailing spaces so the payload starts at a byte offset that is a multiple of 8. Then the payload: int8 vectors `[V, d]` row-major, float32 LE scales `[V]`, then per classifier in header order float32 LE `W` `[k, 2d+2]` row-major and `b` `[k]`. Then a 32-byte trailer: the raw SHA-256 digest of every byte before it, which the reader checks before it parses anything, so a change to any header or payload byte is refused. A scalar's standardization is `(x - mean) / std` with `std` 1 where the training std is 0.

- [ ] **Step 1: Write the failing tests:**
  - `test_a_written_model_reads_back_and_predicts_as_computed_in_memory`: probabilities equal `softmax(W @ x + b)` from Task 2's features to 1e-6, for both heads.
  - `test_a_changed_byte_is_refused`: flip one payload byte; `read_model` raises `ValueError` matching `"sha256"`.
  - `test_a_wrong_magic_or_format_is_refused`.
  - `test_the_header_holds_the_labels_in_taxonomy_order`: intent labels equal `taxonomy.INTENTS`; topic group labels equal the seven groups in Global Constraints order.
- [ ] **Step 2: Run them** (fail), **Step 3: implement**, **Step 4: run them and the suite**, **Step 5: commit.**

### Task 4: Training, the learning curve and the base

**Files:**
- Create: `train/chatcls/train_model.py`
- Modify: `train/chatcls/cli.py` (`model-train --version N [--base REPO_ID]`)
- Test: `train/tests/test_train_model.py`

**Interfaces:**
- Consumes: `fetch_base`, `CANDIDATES` (Task 1); `Embedder`, `featurize`, `quantize` (Task 2); `write_model` (Task 3); `store.read_pool`, `store.read_labels`, `workflow.set_aside()`, `gen_replies.cell_id_of`.
- Produces: `TRAIN_POOLS = ("real-train", "synthetic-train")`; `split(seed: int = 20261201) -> tuple[list[Item], list[Item], dict[str, LabelRecord]]` (train items, dev items, first label by item id); `targets(items, first) -> dict[str, list[str]]` (`"intent"`, `"topic_group"`); `fit_head(X, y, labels: list[str], C: float) -> tuple[np.ndarray, np.ndarray]`; `C_GRID = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0)`; `choose_C(Xtr, ytr, Xdev, ydev, labels) -> float`; `learning_curve(...) -> list[dict]` (`{"n", "kappa_intent", "kappa_topic_group"}`); `choose_base(...) -> dict` (per candidate: dev κ by head, file size; and the pick); `build(version: int, base_name: str | None = None) -> Path` (writes `data/models/v<version>-<base short name>.bin`).

Rules the tests pin:
- Items: the training pools' items with a first label, less every set-aside id; test pools never read.
- Dev: 20% of `real-train` items at random, and 20% of `synthetic-train` cells at random with all their platform versions (cell from `cell_id_of`), seeded.
- Heads: `sklearn.linear_model.LogisticRegression(C=C, max_iter=5000)` (multinomial with lbfgs), no `class_weight`; scalars standardized with the training rows' mean and std before fitting.
- C: the best dev κ for each head over `C_GRID`; a tie goes to the smaller C.
- Learning curve: dev κ when training on seeded random subsets of 400, 800, 1,600 items and on all training items; the report gives the κ gain of the last doubling (the spec's stopping rule: more labels when doubling raises κ by 0.01 or more).
- Base: for each candidate that passed Task 1, the mean of the two heads' dev κ (each at its chosen C); the best wins, but a smaller candidate within 0.01 of it wins instead; a candidate whose file would pass 10 MB is dropped, with the reason in the report (vocabulary pruning is not built in this plan).
- `build` refits each head on train plus dev at its chosen C and writes the file.

- [ ] **Step 1: Write the failing tests** (toy pools and labels through `monkeypatch` of `store.read_pool`, `store.read_labels`, `workflow.set_aside`, as `test_relabel.py` does):
  - `test_the_split_reads_only_the_training_pools_and_drops_set_asides`.
  - `test_a_synthetic_cell_stays_on_one_side_of_the_split`.
  - `test_heads_separate_a_separable_toy_set_and_keep_the_label_order`.
  - `test_C_is_chosen_by_dev_kappa_and_a_tie_takes_the_smaller`.
  - `test_the_learning_curve_reports_each_size_and_the_last_doubling_gain`.
  - `test_a_smaller_base_within_a_hundredth_wins`.
- [ ] **Step 2: Run them** (fail), **Step 3: implement, and the CLI** (prints each candidate's dev κ by head and file size, the pick, the C per head, the learning curve with the last doubling's gain, and the file path and size), **Step 4: run them and the suite**, **Step 5: commit.**

### Task 5: Evaluation and the bar

**Files:**
- Create: `train/chatcls/evaluate.py`
- Modify: `train/chatcls/cli.py` (`model-eval MODEL_FILE [--boot 2000]`)
- Test: `train/tests/test_evaluate.py`

**Interfaces:**
- Consumes: `read_model` (Task 3); `stats.cohen_kappa`; `workflow.set_aside()`; `gen_replies.cell_id_of`.
- Produces: `evaluate(model_path: Path, n_boot: int = 2000, seed: int = 0) -> dict`; `write_report(result: dict, folder: Path) -> Path` (writes `report.md`, `metrics.json`, `confusion.json`); `BAR = {"real_share_error": 0.03, "platform_gap": 0.05, "kappa": {"intent": 0.60, "topic_group": 0.47}, "max_bytes": 10_000_000}`.

What `evaluate` reports, for each head, from the file's predictions on `real-test` and `synthetic-test` (first labels as reference, set-asides left out and counted per pool):
- overall and per platform: accuracy, κ, the reference labels' own test-retest κ (repeat pairs in that pool), per-label precision and recall, the confusion matrix;
- each label's share error (model share minus reference share) with a 90% bootstrap interval: `real-test` resamples items; `synthetic-test` resamples cells, each with all its platform versions;
- synthetic: for every label and each of the 6 platform pairs, the difference of the two platforms' share errors, with its 90% interval from the same cell resamples;
- joint shares of topic group by intent, model and reference (reported, not gated);
- the bar, rule by rule, and the overall verdict;
- the probability that an unbiased model passes: 200 simulated runs in which each item's prediction is its reference label replaced, with the measured disagreement rate of that head, by a label drawn from the reference shares (500 resamples each), and the share of runs that pass.

- [ ] **Step 1: Write the failing tests:**
  - `test_the_metrics_of_a_small_fixed_set`: exact accuracy, κ, precision, recall and confusion matrix on 6 hand-made items.
  - `test_a_perfect_model_has_zero_share_errors_and_passes`.
  - `test_a_bias_equal_on_every_platform_leaves_every_platform_gap_at_zero` (cells resampled together).
  - `test_the_bar_fails_a_gap_wider_than_five_points`.
  - `test_evaluate_reads_the_file_and_refuses_a_changed_one`.
  - `test_the_unbiased_pass_probability_is_reproducible_and_between_0_and_1`.
- [ ] **Step 2: Run them** (fail), **Step 3: implement, and the CLI** (prints the verdict and writes the report under `reports/v<version>/`), **Step 4: run them and the suite**, **Step 5: commit.**

### Task 6: Train and evaluate v1

**Files:**
- Create: `reports/v1/report.md`, `reports/v1/metrics.json`, `reports/v1/confusion.json`
- Modify: `README.md` (a short "Training and evaluation" section), the design doc (a dated paragraph with the results), home `docs/repos/chat-classifier.md` (left uncommitted)

- [ ] **Step 1:** `./bin/paste model-train --version 1`; keep its printout for the report.
- [ ] **Step 2:** `./bin/paste model-eval data/models/v1-<base>.bin`; read the verdict.
- [ ] **Step 3:** Write the design doc paragraph: the base and why, the C per head, dev κ, the learning curve's last-doubling gain (and so whether more labels would help: labelling the 1,500 unlabelled `real-train` items costs about $0.15), test κ against the bar, the worst share error and platform gap, the unbiased pass probability, the set-asides, and the verdict. If the bar fails, name which rule and propose the next step (more labels, a larger base, or the spec's fallback, fine-tuning) for the user to choose; do not start it.
- [ ] **Step 4:** Commit the report and the docs. The model file stays in `data/models/` (gitignored): released weights go under `model/` with the TypeScript package plan.
