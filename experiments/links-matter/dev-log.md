# Development log: what was tuned, on which seeds, and what was chosen

All runs here use development seeds only (1 to 20). The per-run logs are in `dev/` (not committed; each is reproducible with the command shown). Score = mean over the five simulators and three sizes of accuracy and of AUC on unanswered skills at 20 answers; placement = mean questions as a share of the cap.

## Round A: methods without links and smoothing (seeds 1 to 6, 22 settings tried)

| What | Tried | Result | Chosen |
|---|---|---|---|
| Prior strength (Bayesian average, class average, item-response own-answer weight, smoothing) | 0.05, 0.1, 0.25, 0.5, 1, 2, 4 | No effect on unanswered skills for the first three (by construction). Placement: Bayesian average 0.39 to 0.47 of cap, best at 0.25; class average 0.30 to 0.53, best at 0.25 or below; item-response 0.15 to 0.20, best at 1 | 0.25, 0.25, 1 |
| Item-response variant x iterations | 1PL, 2PL, 2PL with guess and slip asymptotes; 300, 800 | accuracy / AUC: 1PL 0.811 / 0.887; 2PL 0.814 / 0.889; with asymptotes 0.817 / 0.890; iterations made no difference | 2PL with asymptotes, 300 |
| Smoothing: neighbour weight x hops x prior | 0.25, 0.5, 0.75, 1; 1, 2; 1, 2 | mean score 0.734 to 0.747 | weight 0.5, 2 hops, prior 1 |
| Placement rule "ask not-yet-asked skills first" | on, off | Better or equal for all four (smoothing 0.55 to 0.40) | on for all four |

## Round B: network width and depth (seeds 1 to 6, all 18 networks)

| Setting | gcn real / none | gat real / none | sage real / none | gin real / none | dirsage real / none | dirgat real / none |
|---|---|---|---|---|---|---|
| 16 units, 2 layers | 0.823 / 0.851 | 0.834 / 0.851 | 0.853 / 0.851 | 0.837 / 0.850 | 0.855 / 0.852 | 0.847 / 0.852 |
| 32 units, 2 layers | 0.824 / 0.851 | 0.833 / 0.852 | 0.854 / 0.851 | 0.834 / 0.850 | 0.856 / 0.851 | 0.849 / 0.851 |
| 16 units, 3 layers | 0.822 / 0.851 | 0.831 / 0.853 | 0.853 / 0.850 | 0.834 / 0.849 | 0.853 / 0.851 | 0.844 / 0.851 |
| 32 units, 3 layers | 0.822 / 0.852 | 0.833 / 0.853 | 0.852 / 0.851 | 0.831 / 0.849 | 0.854 / 0.851 | 0.846 / 0.851 |

(mean score.) Width and depth changed no network by more than 0.004. Chosen: 16 units, 2 layers for all (the cheapest of equals).

## Round C: training (seeds 1 to 6, 16 units, 2 layers)

| Setting | gcn-real | gat-real | sage-real | gin-real | dirsage-real | dirgat-real | best no-links network |
|---|---|---|---|---|---|---|---|
| 30 pre-training passes, fine-tune 30 steps at 0.003 (default) | 0.823 | 0.834 | 0.853 | 0.837 | 0.855 | 0.847 | 0.852 |
| fine-tune 10 steps at 0.001 | 0.824 | 0.832 | 0.852 | 0.837 | 0.853 | 0.846 | 0.848 |
| fine-tune 5 steps at 0.003 | 0.823 | 0.832 | 0.852 | 0.837 | 0.853 | 0.846 | 0.848 |
| 60 pre-training passes | 0.825 | 0.835 | 0.854 | 0.841 | 0.854 | 0.845 | 0.853 |
| attention heads 1 instead of 4 | | 0.827 | | | | 0.842 | |

Nothing moved a network by more than 0.004 except one attention head (worse). Chosen: the defaults (30 passes over 200 class learners at rate 0.01; fine-tune 30 steps at 0.003; 4 heads).

## Tuning effort, side by side

Methods without links: 22 settings of the counting and item-response methods, plus the six no-links networks in every one of the 8 network settings. Graph models: 8 settings each (9 for the two attention models). The item-response model's gain from tuning (+0.004) is the same size as any network's.

## What the development seeds already showed

On seeds 1 to 6 the exact-inference diagnostic and the best method without links were within about one point of each other at 20 answers, and no graph model with real links was more than about half a point above the same network without links; GCN, GAT and GIN with real links were 1 to 3 points below their own no-links versions. This was known before the test seeds were run. The settings were frozen anyway and the test run made once, as pre-registered.

## Round D: full development pass (seeds 1 to 20, tuned settings, every method, placement)

`node experiments/links-matter/.build/run.mjs --phase dev --seeds 1-20 --settings experiments/links-matter/dev/settings-tuned.json --out experiments/links-matter/dev/D-full.jsonl`, then `select-best.ts` chose the best graph model and best method without links per simulator and size (written into `settings.frozen.json`). The same tables as the test results, for this run, are in `dev-results.md`.
