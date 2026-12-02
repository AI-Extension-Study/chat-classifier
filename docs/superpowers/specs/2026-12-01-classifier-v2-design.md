# Classifier v2 design

2026-12-01. Builds on v1: the main design doc (`2026-11-30-chat-classifier-design.md`, its v1 block) and `reports/v1/`.

## Why

v1 fails 4 of 7 rules of the bar. Its clearest failure is real-test shares: it labels 42.3% of WildChat messages `writing` against 33.9% in the reference labels, and it under-predicts the rare labels (`other_unknown` -4.6 points, `expressing` -2.9). An unbiased model at v1's error rate passes that rule in 81.5% of simulated runs, so the failure is bias, not test-set size. The study measures label shares, so this is the failure that matters most. v2 goes after it with the two changes the user chose (2026-12-01): more labels, and a rebalancing step judged on dev, then one test run.

What v2 will probably not fix: intent kappa (on dev, a doubling of the labels gained about 0.03, and real-test intent is 0.065 short of 0.60) and the platform-gap rule (it needs a better model and more test cells). Success for v2 is the real-test share rule, with no loss of kappa.

## Goals, non-goals, anti-goals

Goals:
- label the other 1,500 `real-train` items through deepseek-flash, about $0.15;
- add one rebalancing shift per head, the same for every chat, so the model's label shares on real chats match the reference shares;
- train v2 and evaluate it once.

Non-goals: a shift per platform; a larger base or a pruned vocabulary; fine-tuning; larger test sets; the TypeScript package.

Anti-goals: any choice made from test numbers; a change to the model file format; anything that sends participant text out of this machine.

## Approaches

- **A. One shift per head for every chat (chosen by the user, 2026-12-01).** It corrects labels the model over-uses everywhere. The platform stays out of the model, so any difference between platforms in v2's labels comes from the chat text alone. Platform gaps stay about where they are.
- **B. A shift per platform** (the crawler knows the platform). It would close some AI Mode gaps on `synthetic-test`, but the shifts would be learned from 400 synthetic chats per platform and would move each platform's shares by a fixed amount in real data, which is the comparison the study wants to measure. It could pass the test by construction without labelling real chats better. Not chosen.

## Design

1. **Labels.** In `train/config/phases.json`, `label-train` takes `real-train` to 3,000. One round: `./bin/paste export`, `./bin/paste api-run --budget 0.50`, `./bin/paste import`. Same labeller, prompt and checks as rounds 1 to 4; repeats that fall due under the 5% rule come along. Items the loop sets aside stay out, as before.

2. **Why a shift should work.** The heads' intercepts are not penalized, so the model's average probability for each label already matches its training share. The bias most likely comes from taking each message's most likely label, which favours common labels like `writing` and starves rare ones. So the shift moves the decision boundaries: a vector d per head, added to the intercepts, chosen so the shares of most-likely labels match the target shares. The dev check (5) tests this before anything is written.

3. **Target shares.** The reference shares of `real-train` (WildChat). Real chats are what the model will label; the synthetic chats exist to compare platforms, and one shift for every chat leaves the platform gaps about where they are.

4. **Fitting d.** On out-of-fold predictions: the training items are split into K folds by user (WildChat) and by cell (synthetic), as the dev split is; each fold is predicted by a model fitted on the other folds at the head's chosen C. d is fitted on those predictions for the WildChat items.

5. **Dev check, before v2 is written.** Fit d on out-of-fold predictions within the training split, apply it to the model fitted on the training split, and report on dev, with and without d: each label's share error on dev's WildChat items and on each synthetic platform, and kappa per head. If d lowers dev mean kappa by more than 0.02, stop and report instead of writing v2.

6. **The final model.** Refit on train plus dev at the chosen C, fit d on out-of-fold predictions over train plus dev, and write b + d as the intercepts. The file format and the reader do not change.

7. **Feature scaling (my call).** Try scaling every feature column to mean 0 and standard deviation 1 before fitting, then fold the scaling into W and b before writing (W/s, and b - (W/s)·m), so the file and the reader are unchanged. Chosen on dev with C, kept only if it raises dev mean kappa. v1 scales only the two scalars, so the penalty treats the small embedding columns differently from them.

8. **Base and C** as in v1: best dev mean kappa, a smaller base within 0.01 wins.

9. **Version 2.** `./bin/paste model-train --version 2`, then `./bin/paste model-eval` once. Results in `reports/v2/` and a dated v2 paragraph in the main design doc. v1's record (`reports/v1/`) stays as it is.

## Constraints

As for v1: nothing reads the home's `data/raw/`; only WildChat and synthetic chats go to DeepSeek; test pools never feed any choice; evaluation runs on the exported file; a model changes only with its version; no attribution; docs plain. Test-set reuse: v2's direction was chosen after v1's test result was seen. v2's own choices (base, C, scaling, d, the dev check) come from training and dev data only, and its report says so.

## Left to the plan

K for the folds (5 by default), the search for d (for example a damped fixed point on the log ratio of target to predicted shares, to a stated tolerance), the printout, and the tests.
