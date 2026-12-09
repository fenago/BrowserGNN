# Do prerequisite links help estimate what a learner knows?

Pre-registered in `PREREGISTRATION.md` (commit 292cb74, before any run). Run 2026-12-08 to 09. Numbers below are copied from `results.md`, which `analyze.ts` generates from the committed run logs.

## Answer

**No.** All four pre-registered criteria fail on the test seeds (101 to 130, run once). In the pre-registered words: links do not help at this size with these models.

1. **Criterion 1, fail (0 of 8 counted cells).** At 20 answers on 50 and 200 skills, the best graph model with real links (the direction-aware GraphSAGE variant in every counted cell) is between 0.4 points below and 0.8 points above the best method without links (an item-response model in 7 of 8 cells). The bar was 5 points and 0.03 AUC. The largest gain is on S4 (changing mastery): +0.6 and +0.8 points, +0.007 and +0.004 AUC, intervals excluding zero.
2. **Criterion 2, fail.** There is no qualifying gain for rewiring to remove.
3. **Criterion 3, fail by the letter.** On the null simulator no model gains from links. But on 12 skills the chosen model is 1.7 points *worse* with links than without (interval -3.0 to -0.5), so "within noise of zero" is not met. A loss, not a gain: no sign of leakage.
4. **Criterion 4, fail (0 of 4 simulators).** Placement with the best graph model needs between 16% more and 25% fewer questions than the best method without links. Only S4 at 50 skills reaches the bar's edge (11.8 against 15.7 questions, ratio 0.75 before rounding 0.752).

**GAT in particular:** with real links it is 0.4 to 1.3 points *below* the same GAT with no links in every counted cell, and takes several times as many questions to place a learner. GCN behaves the same way. Only the GraphSAGE family (separate weights for the skill itself and for its neighbours) does not lose from the links.

**Real data (Junyi Academy Math Practicing Log, Chang, Hsu and Chen, EDM 2015; 30 folds, frozen settings, non-commercial research evaluation only; [citation and terms below](#real-data-source-citation-and-terms)):** the direction does not hold. Best graph model minus best method without links at 20 answers: -0.1 points [-0.6, 0.5], AUC -0.015 [-0.025, -0.006].

## Why, as far as this experiment can say

The exact-inference diagnostic (`oracle.ts`: someone who knows the simulator's rule, links and difficulties) beats the best method without links by only 0.0 to 1.4 points on 50 and 200 skills. In these simulators, once a method knows the learner's overall level and each skill's difficulty, the links have at most about a point left to give at 20 random answers. So the 5-point bar could not have been met here by any model. This says the simulators (which were fixed in advance, S1 being the existing rule) do not make links informative; it does not say links are useless for real learners. The Junyi check is the only evidence on that, and it is also negative, with the limits listed below.

## What to use

Unanswered skills: the item-response model (class difficulty per skill plus the learner's level), which is the best or equal-best method without links in 7 of 8 counted cells, needs no graph, fits in about 0.25 s for 200 skills in a browser Web Worker and estimates in 0.2 ms. Placement: the same model, asking the skill whose estimate is closest to 50%. It needs other learners' answers (or simulated ones) to set skill difficulty; where there are none, the per-skill Bayesian average remains the fallback.

## Browser timing (Chrome 158, Web Worker, 200 skills, 247 links, one run, Mac Studio M4 Max)

| Method | Fit or pre-train once | Update after an answer | Estimate |
|---|---|---|---|
| Item-response model | 250 ms | none needed | 0.2 ms |
| dirsage, real links | 2,051 ms | 10.1 ms (30 fine-tuning steps) | 0.2 ms |
| sage, no links | 1,073 ms | 5.4 ms | 0.1 ms |
| gat, real links | 1,801 ms | 7.7 ms | 0.2 ms |
| gcn, no links | 748 ms | 3.7 ms | 0.1 ms |

Every per-answer update is far inside the 500 ms budget. Page: `browser-bench/`.

## Limits

- Simulated learners; the class every method learns from follows the same rule as the test learners.
- Answers are on uniformly random skills. The curriculum order was not run.
- Graphs come from one generator (six levels, one or two prerequisites per skill) plus the 12-skill toy.
- The simulators' constants were set once, before any run, and were not varied. A simulator in which mastery depends less on overall ability and more on specific prerequisites would leave more for links to add; none was tried, because inventing one after seeing the result is what the pre-registration forbids.
- Placement: networks were not fine-tuned between questions; 10 learners per seed.
- Junyi: learners chose their own exercises, only exercises they later tried are scored, nothing was tuned on it, 191 links among 200 exercises (sparser than the simulated graphs), and its terms forbid commercial use.
- Nothing was compared with PyTorch Geometric. Browser timing is one run in one browser.

## Real data: source, citation and terms

The real-data result was computed on the **Junyi Academy Math Practicing Log** (the problem log to January 2015 and the site's expert-drawn prerequisite map).

Citation, as the data set's README requires of published work:

> Haw-Shiuan Chang, Hwai-Jung Hsu and Kuan-Ta Chen, "Modeling Exercise Relationships in E-Learning: A Unified Approach," International Conference on Educational Data Mining (EDM), 2015.

- **Terms.** The data set carries no named licence (it is not under a Creative Commons or open-source licence). Its README, section "Authorization", says: "Any form of commercial usage is not allowed!" and "Please cite the following paper if you publish your work".
- **Use here.** Non-commercial research evaluation only. Nothing was tuned on it, and no model fitted on it is distributed or shipped in any product.
- **Not redistributed.** No file of the data set, no row of it, no exercise name from it and no per-learner file derived from it is in this repository or its history. `real-runs.jsonl` holds, for each of 30 folds, scores pooled over that fold's 30 test learners, plus timings and counts. `.gitignore` excludes the data files by name.
- **How to obtain it.** The original source is PSLC DataShop, dataset 1198: <https://pslcdatashop.web.cmu.edu/DatasetInfo?datasetId=1198> (Files tab; needs a DataShop login, and DataShop's own terms of use apply there). The copy used here was fetched on 2026-12-08 from a public mirror, <https://base.ustc.edu.cn/data/JunyiAcademy_Math_Practicing_Log/>, whose README carries the same terms. Then follow the header comments of `real-prep.ts` and `real-eval.ts`.
- This is a different data set from the later "Junyi Academy Online Learning Activity Dataset" (2020), which was not used.

## Files

`PREREGISTRATION.md`, `CHOICES.md` (details the pre-registration left open, committed before any development run bar the incident in `DEVIATIONS.md`), `DEVIATIONS.md`, `dev-log.md` (tuning record), `settings.frozen.json`, `test-runs.jsonl` (raw log), `results.md` / `results.json` (generated), `dev-results.md` (same tables on development seeds), `REAL_DATA_PLAN.md`, `real-runs.jsonl` (aggregate scores only).

## Reproduce

```bash
# from the repository root
npx vitest run tests/value-links-matter.test.ts            # 28 value tests
npx esbuild experiments/links-matter/run.ts --bundle --platform=node --format=esm --outfile=experiments/links-matter/.build/run.mjs
mv experiments/links-matter/test-runs.jsonl /tmp/test-runs.committed.jsonl   # the runner refuses to overwrite
node experiments/links-matter/.build/run.mjs --phase test   # about 20 minutes on 14 workers
npx vite-node experiments/links-matter/analyze.ts           # rewrites results.md and results.json
git diff --stat experiments/links-matter/results.md         # timing table aside, expect no change
```

Everything except the two timing fields (`preMs`, `ftMs`) is deterministic. Development pass: `node experiments/links-matter/.build/run.mjs --phase dev --seeds 1-20 --settings <tuned settings> --out <file>` then `npx vite-node experiments/links-matter/freeze.ts -- <tuned settings> <file>`; the tuned settings equal the `settings` block of `settings.frozen.json`. Junyi: see the header comments of `real-prep.ts` and `real-eval.ts`; the data must be fetched separately and is not to be committed.
