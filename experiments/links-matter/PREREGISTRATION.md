# Do prerequisite links help estimate what a learner knows? Pre-registered test

Written 2026-12-08, before any result of this experiment exists, and committed before the first run. Nothing below the line "Fixed in advance" may be changed after the first run; any deviation is recorded in DEVIATIONS.md with the reason and the time.

## Why
The single-learner experiment found that a pre-trained model helps on unanswered skills, but on 50- and 200-skill graphs the same network without links did as well. The owner wants an honest breakthrough or an honest "no". This test decides whether any graph model (GAT first) makes the links matter.

## Fixed in advance

### The question
On skills a learner has not answered yet, does a model that uses the prerequisite links beat the best method that does not, by a margin that matters?

### Data
1. **Five simulators**, each on graphs of 12, 50 and 200 skills, with different rules so that no model is tuned to one:
   S1 the existing rule (hard prerequisite gate); S2 soft prerequisites (each missing prerequisite lowers the chance, never to near zero); S3 noisy answers with slip 0.10 and guess 0.20; S4 mastery that changes during the sequence (learning and forgetting); S5 a **null simulator in which links carry no information** (skills independent given ability). On S5 a correct method must show no gain from links; a gain there means leakage or a bug.
2. **Real data if obtainable**: a public data set with learner answers and an expert prerequisite graph (first choice: Junyi Academy; otherwise any found with a licence that allows research use). If none can be obtained tonight, say so; the simulated result is then labelled "simulated only".
3. Splits: models and all settings are chosen on development seeds 1 to 20 only. The reported numbers come from test seeds 101 to 130, run once, after the settings are frozen and committed.

### Methods compared
Baselines without links: per-skill Bayesian average; class average; item-response style ability-plus-difficulty model; the network with no edges, pre-trained. With links but no learning: prerequisite smoothing. Graph models, each pre-trained on simulated learners then fine-tuned per learner, **each run with real links, with no links, and with randomly rewired links (same number of links)**: GCN, GAT, GraphSAGE (separate self and neighbour weights), GIN; plus direction-aware variants (separate parent and child links).

### Measures
Primary: accuracy and AUC on unanswered skills after 10, 20, 40 and 80 answers.
Secondary (the product measure): **questions needed to place a learner**, meaning the number of adaptively chosen questions needed before the estimate of every skill is correct for at least 90% of skills, when the next question is chosen by each method's own uncertainty.
Also: calibration (expected calibration error), and training and inference time in the browser.

### What counts as a breakthrough
All of the following, on the test seeds:
1. On 50- and 200-skill graphs, in at least three of the four simulators S1 to S4, the best graph model with real links beats the best method without links (including the same network with no links) by at least **5 points of accuracy and 0.03 AUC** on unanswered skills at 20 answers, with a 95% interval that excludes zero.
2. The same model with randomly rewired links loses at least half of that gain. (This shows the links, not the extra parameters, do the work.)
3. On the null simulator S5 the gain from links is within noise of zero.
4. Placement needs at least **25% fewer questions** than the best method without links.
If real data was obtained: the direction of 1 and 4 must hold there too, or the claim is limited to "in simulation".

### What counts as "no"
If criterion 1 fails, the result is "links do not help at this size with these models", stated in those words. If 1 holds but 2 fails, the result is "the model helps, the links are not shown to be the reason".

### Rules against fooling ourselves
- No tuning on test seeds. No dropping of simulators, graph sizes, baselines or seeds after seeing results.
- The baselines get the same tuning effort as the graph models, recorded.
- Every reported number is produced by a committed script from a clean checkout; the run log is committed.
- A second agent (Val) reruns the frozen scripts and checks the statistics before anything is reported as a breakthrough.
- Negative and mixed results are reported with the same prominence as positive ones.
