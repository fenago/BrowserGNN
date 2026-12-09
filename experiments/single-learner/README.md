# Single-learner knowledge tracing: does a GCN beat counting on ONE learner's data?

Date: 2026-12-08. Everything here is simulated and seeded; nothing was measured on real learners.

## The question

`tests/value-mastery-toy.test.ts` shows a GCN reaching about 78% on hidden skills when it is trained across 300 simulated learners. An app that keeps all data on the device trains on **one** learner. This experiment tests that case: with only one learner's first N answers, which method best predicts that learner's later answers?

## Short answer

1. **Skills the learner has already answered ("seen"): the GCN trained on one learner does not beat the per-skill Bayesian average at any N.** At 10 and 20 answers it is 1 to 15 points worse (outside the noise in 11 of 12 cases). By 160 answers it ranges from 3 points worse to half a point better. Its only win over the Bayesian average in 30 cells is +0.5 points of accuracy at N = 160 on the 200-skill graph in random order, with no gain in AUC.
2. **Skills not yet answered ("unseen"): the one-learner GCN beats both counting methods in places, but the same network with no edges does as well or better.** On the 50- and 200-skill graphs in random order it wins from N = 10 (+4 to +7 points over smoothing, accuracy and AUC). In curriculum order, which is what a real learner does, it does not help at 10 answers; accuracy wins start at 20 answers (200 skills) or 40 answers (12 and 50 skills), while its AUC is worse than smoothing up to 40 answers and better only from 80 answers on the 200-skill graph. Against the no-edges control it is level or behind almost everywhere (two isolated cells favour the edges: accuracy at N = 20 on 200 skills in curriculum order, where its AUC is 7 points worse, and AUC at N = 80 on 50 skills in curriculum order, +1 point). So the gain comes from the inputs (difficulty, and the "prerequisites mastered" count, which the no-edges network also sees), not from message passing.
3. **A GCN pre-trained on other simulated learners and then fine-tuned on this learner is the best of the four methods for unseen skills at every N from 10** (+5 to +17 points over smoothing on the 50- and 200-skill graphs, +2 to +11 on the 12-skill graph) and stays within 3 points of the Bayesian average on seen skills (above it in some conditions, below in others). Two cautions. The pre-training learners follow the same rule as the test learners, so this is a best case. And on the 50- and 200-skill graphs the no-edges control does equally well on unseen skills and slightly better on seen skills; only on the 12-skill toy do the edges add something (+2 to +7 points on unseen skills, most of them outside the noise).

## Recommendation for LearnGraph

Use the per-skill Bayesian average for every skill the learner has answered, at every amount of data: on those skills there is no switch-over point, and the architecture's "GCN once there are 10 answers" rule is not supported by this experiment. Do not train a GCN from scratch on one learner: for skills not yet answered it adds little or nothing below about 40 answers in curriculum order, and above that a plain per-skill network with the same inputs does as well. For not-yet-answered skills ("inferred" estimates), use the prerequisite-smoothed average as the default, and move to a model only if it is pre-trained: pre-train on simulated learners over the learner's own skill graph (about 1.7 s for 200 skills in Node, once per graph, on the device) and fine-tune for 30 epochs after each answer (about 9 ms); that helped from the first 10 answers. Before building it, note that its measured gain here is an upper bound (simulated learners that match the test learners) and that it did not need the edges on the larger graphs, so a pre-trained per-skill network, or simply a fallback that knows skill difficulty, should be tried first. This should be re-tested on real answer logs before the product claims that the skill map model beats the simple average.

## Design

**Skill graphs.** 12, 50 and 200 skills. The 12-skill graph is the mastery-toy graph, unchanged. The larger graphs have the same shape: six levels (depth 0 to 5) of equal size; every skill below the top level has one or two prerequisites in the level above. A new random graph per seed.

**Learners.** The mastery-toy rule, unchanged: ability a is uniform in (0, 1); going through the skills in prerequisite order, a skill whose prerequisites are all mastered is mastered with probability sigmoid(8a - 1.4 depth - 0.5), otherwise with probability 0.05. Mastery is fixed for the whole sequence (no learning or forgetting inside it). Answers are noisy: correct with probability 0.9 on a mastered skill and 0.2 otherwise.

**Answer order.** Each learner gives 160 answers; "the first N" is a prefix (N = 10, 20, 40, 80, 160).
- *random*: every answer is on a uniformly random skill.
- *curriculum*: answer t is on a random skill among the first max(2, ceil(S (t + 1) / 160)) skills in prerequisite order, so early answers are on early skills and the unseen skills are the later, deeper ones.

**Held-out answers.** Two later answers on every skill, per learner. A skill is "seen" if it appears in the learner's first N answers, otherwise "unseen". A cell is reported only when it has at least 60 predictions per seed.

**Methods.**
- (i) *Per-skill Bayesian average*: p = (c + 2g) / (n + 2), with c correct of n answers on the skill and g = (C + 1) / (N + 2) the learner's overall rate. An unseen skill gets g.
- (ii) *(i) plus prerequisite smoothing, no learning*: each answer on a neighbouring skill (prerequisite or dependent) counts as half an answer on this skill.
- (iii) *GCN, this learner only*: 2-layer `GCNConv` (32 hidden units, ReLU, one output logit per skill, sigmoid = probability the next answer is correct), prerequisite links in both directions plus self-loops. Trained from scratch on the learner's N answers for 200 epochs (Adam, lr 0.01). Each epoch splits the answers at random into evidence (30% to 90%, builds the input features) and targets (binary cross-entropy on those answers), so the network learns to predict answers it was not shown, on skills with and without evidence.
- (iv) *GCN pre-trained, then fine-tuned*: the same network trained first on 200 other simulated learners on the same graph (30 passes, random prefix lengths), then fine-tuned on this learner for 30 epochs at lr 0.003.
- Controls: (iii) and (iv) with the edge list emptied (each skill sees only itself), and (iv) without fine-tuning (in `results.md`).

**Input features.** Five of the architecture's nine: attempts (min(n, 5) / 5), share correct (scaled to -1..1, 0 with no attempts), share correct in the last 5, difficulty (depth / 5), and number of prerequisites mastered (prerequisites with at least one answer and share correct >= 0.6, divided by 2). Not used, because the simulation has nothing to base them on: time since last attempt, mean confidence, calibration gap, Bloom level. The counting methods (i) and (ii) do not see difficulty.

**Spread and "more than the noise".** 30 learners x 10 seeds per condition (the brief asked for at least 5 seeds; 10 were run to narrow the intervals). A seed fixes the graph, the learners, the weight initialization and the training splits. Each seed gives one pooled accuracy and one pooled AUC per cell; tables show the mean and standard deviation across seeds. A method "wins" against another when the seed-by-seed difference is positive and outside its two-sided 95% t interval (9 degrees of freedom), "loss" when negative and outside; no mark means inside the noise. With this many cells a few marks are expected by chance, so read patterns, not single cells.

**What was fixed in advance.** Every number above (architecture, learning rates, epochs, prior strength 2, neighbour weight 0.5, slip and guess rates) was chosen before the first full run and none was changed afterwards; nothing was tuned to make a method win. One thing was added after the first full run: the "(iv) with no edges" control. It draws from its own random generators, and the other methods' numbers were checked to be identical before and after (largest change in any cell: 0).

## Training time (Node 22 on an Apple M4 Max; not a browser, not a Web Worker)

| | 12 skills | 50 skills | 200 skills |
|---|---|---|---|
| (iii) from scratch, 200 epochs, per learner | 5 ms | 15 to 17 ms | 54 to 60 ms |
| (iv) fine-tune, 30 epochs, per learner | 0.7 to 0.8 ms | 2.2 to 2.5 ms | 8.0 to 8.9 ms |
| (iv) pre-training, once per graph | 0.15 s | 0.48 s | 1.7 s |

All are far inside the 500 ms retrain budget for 200 skills, in Node. The timings were taken while other test runs were using the machine, so treat them as approximate.

## Limits

- Simulated learners with one fixed rule; mastery does not change during a sequence. Real learners learn and forget.
- Pre-training and test learners come from the same generator, which is the best case for (iv).
- The larger graphs come from one generator (six equal levels, one or two prerequisites per skill). Other shapes were not tried.
- The no-edges controls still use graph information through the "prerequisites mastered" input. The experiment therefore shows that message passing added nothing beyond that input on the larger graphs; it does not show that prerequisite information is useless (method (ii) beats (i) on unseen skills almost everywhere).
- Only GCN was tried, with one training scheme. Other schemes (for example warm-starting from the previous answer's weights) were not.
- Four of the nine planned input features are missing.
- Accuracy uses a 0.5 threshold. Where a method gains accuracy but not AUC (curriculum order, method (iii)), it is better calibrated, not better at ranking skills.

## Reproduce

```bash
npx vite-node experiments/single-learner/run.ts            # full run, about 9 minutes; rewrites results.md and results.json
npx vite-node experiments/single-learner/run.ts -- --quick # 2 seeds, 12 and 50 skills, prints only
npx vitest run tests/value-single-learner.test.ts          # building blocks by value + the main conclusions on a reduced run
```

`results.md` is the full output of the run reported here (every method, accuracy and AUC, and all paired differences). `results.json` (per-seed values) is not committed.

## Results

Cells are "seen / unseen".

**12 skills, random order: accuracy, seen / unseen skills (mean ± sd over 10 seeds of 30 learners)**

| method | N=10 | N=20 | N=40 | N=80 | N=160 |
|---|---|---|---|---|---|
| (i) per-skill Bayesian average | 0.768 ± 0.019 / 0.658 ± 0.037 | 0.782 ± 0.017 / 0.690 ± 0.060 | 0.813 ± 0.015 / n/a | 0.837 ± 0.013 / n/a | 0.852 ± 0.011 / n/a |
| (ii) (i) + prerequisite smoothing | 0.763 ± 0.023 / 0.688 ± 0.032 | 0.780 ± 0.016 / 0.732 ± 0.043 | 0.802 ± 0.016 / n/a | 0.818 ± 0.013 / n/a | 0.831 ± 0.013 / n/a |
| (iii) GCN, this learner only | 0.716 ± 0.021 / 0.681 ± 0.030 | 0.758 ± 0.018 / 0.735 ± 0.048 | 0.784 ± 0.016 / n/a | 0.808 ± 0.010 / n/a | 0.821 ± 0.013 / n/a |
| control: (iii) with no edges | 0.694 ± 0.029 / 0.682 ± 0.041 | 0.759 ± 0.016 / 0.714 ± 0.057 | 0.808 ± 0.015 / n/a | 0.839 ± 0.011 / n/a | 0.852 ± 0.011 / n/a |
| (iv) GCN pre-trained + fine-tuned | 0.779 ± 0.026 / 0.709 ± 0.025 | 0.784 ± 0.020 / 0.751 ± 0.038 | 0.804 ± 0.018 / n/a | 0.816 ± 0.010 / n/a | 0.823 ± 0.015 / n/a |
| control: (iv) with no edges | 0.779 ± 0.029 / 0.692 ± 0.035 | 0.797 ± 0.023 / 0.696 ± 0.031 | 0.818 ± 0.018 / n/a | 0.842 ± 0.010 / n/a | 0.850 ± 0.012 / n/a |
| share of held-out answers that are correct | 0.56 / 0.57 | 0.56 / 0.56 | 0.56 / n/a | 0.56 / n/a | 0.56 / n/a |
| predictions per seed | 415 / 305 | 595 / 125 | 699 / 21 | 719 / 1 | 720 / 0 |

**12 skills, random order: AUC, seen / unseen skills (mean ± sd over 10 seeds of 30 learners)**

| method | N=10 | N=20 | N=40 | N=80 | N=160 |
|---|---|---|---|---|---|
| (i) per-skill Bayesian average | 0.812 ± 0.022 / 0.686 ± 0.042 | 0.832 ± 0.017 / 0.731 ± 0.068 | 0.850 ± 0.012 / n/a | 0.857 ± 0.013 / n/a | 0.858 ± 0.011 / n/a |
| (ii) (i) + prerequisite smoothing | 0.812 ± 0.019 / 0.723 ± 0.025 | 0.830 ± 0.016 / 0.777 ± 0.044 | 0.848 ± 0.011 / n/a | 0.853 ± 0.011 / n/a | 0.855 ± 0.009 / n/a |
| (iii) GCN, this learner only | 0.765 ± 0.025 / 0.712 ± 0.035 | 0.807 ± 0.018 / 0.778 ± 0.044 | 0.833 ± 0.017 / n/a | 0.846 ± 0.015 / n/a | 0.853 ± 0.013 / n/a |
| control: (iii) with no edges | 0.743 ± 0.030 / 0.712 ± 0.041 | 0.793 ± 0.015 / 0.760 ± 0.049 | 0.842 ± 0.012 / n/a | 0.853 ± 0.013 / n/a | 0.853 ± 0.013 / n/a |
| (iv) GCN pre-trained + fine-tuned | 0.825 ± 0.027 / 0.762 ± 0.018 | 0.834 ± 0.018 / 0.803 ± 0.036 | 0.845 ± 0.014 / n/a | 0.850 ± 0.013 / n/a | 0.852 ± 0.013 / n/a |
| control: (iv) with no edges | 0.825 ± 0.026 / 0.738 ± 0.031 | 0.836 ± 0.018 / 0.748 ± 0.033 | 0.851 ± 0.014 / n/a | 0.856 ± 0.017 / n/a | 0.856 ± 0.012 / n/a |

**12 skills, curriculum order: accuracy, seen / unseen skills (mean ± sd over 10 seeds of 30 learners)**

| method | N=10 | N=20 | N=40 | N=80 | N=160 |
|---|---|---|---|---|---|
| (i) per-skill Bayesian average | 0.880 ± 0.050 / 0.577 ± 0.031 | 0.893 ± 0.041 / 0.565 ± 0.035 | 0.870 ± 0.039 / 0.558 ± 0.033 | 0.846 ± 0.020 / 0.524 ± 0.041 | 0.820 ± 0.015 / n/a |
| (ii) (i) + prerequisite smoothing | 0.880 ± 0.050 / 0.578 ± 0.031 | 0.893 ± 0.041 / 0.568 ± 0.033 | 0.853 ± 0.046 / 0.574 ± 0.029 | 0.810 ± 0.029 / 0.572 ± 0.038 | 0.791 ± 0.007 / n/a |
| (iii) GCN, this learner only | 0.867 ± 0.053 / 0.582 ± 0.030 | 0.883 ± 0.044 / 0.579 ± 0.031 | 0.861 ± 0.042 / 0.617 ± 0.043 | 0.838 ± 0.018 / 0.662 ± 0.045 | 0.811 ± 0.012 / n/a |
| control: (iii) with no edges | 0.872 ± 0.049 / 0.571 ± 0.038 | 0.890 ± 0.044 / 0.590 ± 0.036 | 0.864 ± 0.039 / 0.623 ± 0.043 | 0.851 ± 0.024 / 0.651 ± 0.045 | 0.836 ± 0.011 / n/a |
| (iv) GCN pre-trained + fine-tuned | 0.867 ± 0.040 / 0.651 ± 0.017 | 0.878 ± 0.047 / 0.653 ± 0.022 | 0.860 ± 0.042 / 0.672 ± 0.030 | 0.836 ± 0.020 / 0.679 ± 0.030 | 0.804 ± 0.007 / n/a |
| control: (iv) with no edges | 0.878 ± 0.048 / 0.584 ± 0.051 | 0.892 ± 0.042 / 0.579 ± 0.044 | 0.862 ± 0.039 / 0.600 ± 0.048 | 0.852 ± 0.022 / 0.634 ± 0.078 | 0.839 ± 0.011 / n/a |
| share of held-out answers that are correct | 0.81 / 0.51 | 0.81 / 0.51 | 0.77 / 0.50 | 0.70 / 0.44 | 0.57 / n/a |
| predictions per seed | 120 / 600 | 120 / 600 | 180 / 540 | 355 / 365 | 698 / 22 |

**12 skills, curriculum order: AUC, seen / unseen skills (mean ± sd over 10 seeds of 30 learners)**

| method | N=10 | N=20 | N=40 | N=80 | N=160 |
|---|---|---|---|---|---|
| (i) per-skill Bayesian average | 0.764 ± 0.078 / 0.588 ± 0.050 | 0.763 ± 0.083 / 0.610 ± 0.057 | 0.799 ± 0.048 / 0.623 ± 0.045 | 0.836 ± 0.021 / 0.665 ± 0.052 | 0.851 ± 0.010 / n/a |
| (ii) (i) + prerequisite smoothing | 0.764 ± 0.078 / 0.609 ± 0.049 | 0.763 ± 0.083 / 0.625 ± 0.055 | 0.790 ± 0.046 / 0.644 ± 0.038 | 0.830 ± 0.022 / 0.676 ± 0.045 | 0.849 ± 0.010 / n/a |
| (iii) GCN, this learner only | 0.749 ± 0.078 / 0.593 ± 0.046 | 0.762 ± 0.091 / 0.570 ± 0.075 | 0.784 ± 0.034 / 0.647 ± 0.068 | 0.831 ± 0.020 / 0.672 ± 0.056 | 0.848 ± 0.010 / n/a |
| control: (iii) with no edges | 0.751 ± 0.074 / 0.591 ± 0.056 | 0.765 ± 0.090 / 0.589 ± 0.040 | 0.783 ± 0.051 / 0.651 ± 0.055 | 0.826 ± 0.029 / 0.667 ± 0.059 | 0.852 ± 0.008 / n/a |
| (iv) GCN pre-trained + fine-tuned | 0.761 ± 0.073 / 0.696 ± 0.024 | 0.761 ± 0.088 / 0.702 ± 0.027 | 0.799 ± 0.042 / 0.713 ± 0.024 | 0.834 ± 0.025 / 0.716 ± 0.031 | 0.847 ± 0.010 / n/a |
| control: (iv) with no edges | 0.762 ± 0.083 / 0.666 ± 0.034 | 0.759 ± 0.089 / 0.661 ± 0.031 | 0.793 ± 0.053 / 0.674 ± 0.028 | 0.837 ± 0.023 / 0.691 ± 0.027 | 0.857 ± 0.011 / n/a |

**50 skills, random order: accuracy, seen / unseen skills (mean ± sd over 10 seeds of 30 learners)**

| method | N=10 | N=20 | N=40 | N=80 | N=160 |
|---|---|---|---|---|---|
| (i) per-skill Bayesian average | 0.738 ± 0.030 / 0.610 ± 0.023 | 0.748 ± 0.018 / 0.626 ± 0.021 | 0.758 ± 0.008 / 0.627 ± 0.027 | 0.770 ± 0.006 / 0.634 ± 0.033 | 0.793 ± 0.010 / 0.636 ± 0.044 |
| (ii) (i) + prerequisite smoothing | 0.734 ± 0.028 / 0.619 ± 0.018 | 0.741 ± 0.015 / 0.638 ± 0.018 | 0.755 ± 0.011 / 0.657 ± 0.020 | 0.768 ± 0.011 / 0.669 ± 0.016 | 0.783 ± 0.008 / 0.674 ± 0.034 |
| (iii) GCN, this learner only | 0.631 ± 0.052 / 0.658 ± 0.020 | 0.682 ± 0.033 / 0.681 ± 0.022 | 0.736 ± 0.025 / 0.705 ± 0.015 | 0.759 ± 0.012 / 0.721 ± 0.023 | 0.775 ± 0.014 / 0.720 ± 0.064 |
| control: (iii) with no edges | 0.656 ± 0.044 / 0.676 ± 0.023 | 0.662 ± 0.043 / 0.694 ± 0.018 | 0.735 ± 0.023 / 0.721 ± 0.016 | 0.774 ± 0.011 / 0.730 ± 0.024 | 0.804 ± 0.010 / 0.744 ± 0.043 |
| (iv) GCN pre-trained + fine-tuned | 0.751 ± 0.027 / 0.685 ± 0.015 | 0.759 ± 0.022 / 0.700 ± 0.022 | 0.768 ± 0.013 / 0.710 ± 0.016 | 0.774 ± 0.012 / 0.719 ± 0.018 | 0.782 ± 0.012 / 0.724 ± 0.057 |
| control: (iv) with no edges | 0.757 ± 0.023 / 0.677 ± 0.024 | 0.759 ± 0.021 / 0.688 ± 0.022 | 0.778 ± 0.014 / 0.694 ± 0.015 | 0.787 ± 0.010 / 0.702 ± 0.020 | 0.807 ± 0.008 / 0.700 ± 0.060 |
| share of held-out answers that are correct | 0.52 / 0.51 | 0.52 / 0.51 | 0.51 / 0.51 | 0.51 / 0.52 | 0.51 / 0.49 |
| predictions per seed | 547 / 2453 | 1003 / 1997 | 1669 / 1331 | 2408 / 592 | 2885 / 115 |

**50 skills, random order: AUC, seen / unseen skills (mean ± sd over 10 seeds of 30 learners)**

| method | N=10 | N=20 | N=40 | N=80 | N=160 |
|---|---|---|---|---|---|
| (i) per-skill Bayesian average | 0.778 ± 0.028 / 0.642 ± 0.026 | 0.790 ± 0.012 / 0.657 ± 0.022 | 0.803 ± 0.010 / 0.666 ± 0.028 | 0.815 ± 0.010 / 0.672 ± 0.036 | 0.830 ± 0.011 / 0.682 ± 0.059 |
| (ii) (i) + prerequisite smoothing | 0.782 ± 0.027 / 0.655 ± 0.022 | 0.793 ± 0.013 / 0.678 ± 0.019 | 0.803 ± 0.012 / 0.700 ± 0.019 | 0.814 ± 0.012 / 0.718 ± 0.017 | 0.824 ± 0.014 / 0.732 ± 0.043 |
| (iii) GCN, this learner only | 0.669 ± 0.055 / 0.696 ± 0.023 | 0.735 ± 0.033 / 0.725 ± 0.023 | 0.781 ± 0.022 / 0.753 ± 0.015 | 0.802 ± 0.013 / 0.766 ± 0.017 | 0.816 ± 0.015 / 0.772 ± 0.056 |
| control: (iii) with no edges | 0.687 ± 0.051 / 0.719 ± 0.021 | 0.702 ± 0.047 / 0.738 ± 0.020 | 0.772 ± 0.024 / 0.764 ± 0.013 | 0.815 ± 0.012 / 0.776 ± 0.022 | 0.833 ± 0.011 / 0.796 ± 0.049 |
| (iv) GCN pre-trained + fine-tuned | 0.798 ± 0.024 / 0.741 ± 0.020 | 0.807 ± 0.017 / 0.755 ± 0.021 | 0.812 ± 0.015 / 0.765 ± 0.015 | 0.816 ± 0.015 / 0.769 ± 0.017 | 0.820 ± 0.015 / 0.776 ± 0.053 |
| control: (iv) with no edges | 0.803 ± 0.024 / 0.742 ± 0.021 | 0.812 ± 0.018 / 0.749 ± 0.022 | 0.820 ± 0.013 / 0.757 ± 0.019 | 0.827 ± 0.013 / 0.769 ± 0.025 | 0.835 ± 0.013 / 0.775 ± 0.053 |

**50 skills, curriculum order: accuracy, seen / unseen skills (mean ± sd over 10 seeds of 30 learners)**

| method | N=10 | N=20 | N=40 | N=80 | N=160 |
|---|---|---|---|---|---|
| (i) per-skill Bayesian average | 0.842 ± 0.032 / 0.559 ± 0.023 | 0.864 ± 0.015 / 0.536 ± 0.023 | 0.855 ± 0.011 / 0.503 ± 0.025 | 0.826 ± 0.011 / 0.467 ± 0.027 | 0.777 ± 0.013 / 0.460 ± 0.062 |
| (ii) (i) + prerequisite smoothing | 0.842 ± 0.032 / 0.561 ± 0.022 | 0.864 ± 0.015 / 0.539 ± 0.021 | 0.848 ± 0.011 / 0.508 ± 0.023 | 0.811 ± 0.018 / 0.480 ± 0.030 | 0.769 ± 0.016 / 0.537 ± 0.045 |
| (iii) GCN, this learner only | 0.798 ± 0.029 / 0.548 ± 0.032 | 0.836 ± 0.026 / 0.540 ± 0.032 | 0.840 ± 0.013 / 0.553 ± 0.037 | 0.811 ± 0.012 / 0.624 ± 0.037 | 0.774 ± 0.015 / 0.679 ± 0.031 |
| control: (iii) with no edges | 0.806 ± 0.027 / 0.538 ± 0.017 | 0.851 ± 0.021 / 0.525 ± 0.021 | 0.841 ± 0.014 / 0.568 ± 0.031 | 0.827 ± 0.014 / 0.629 ± 0.038 | 0.803 ± 0.012 / 0.695 ± 0.025 |
| (iv) GCN pre-trained + fine-tuned | 0.836 ± 0.030 / 0.622 ± 0.037 | 0.845 ± 0.014 / 0.627 ± 0.040 | 0.842 ± 0.012 / 0.627 ± 0.036 | 0.812 ± 0.017 / 0.655 ± 0.043 | 0.786 ± 0.016 / 0.683 ± 0.032 |
| control: (iv) with no edges | 0.839 ± 0.034 / 0.652 ± 0.025 | 0.852 ± 0.022 / 0.646 ± 0.022 | 0.847 ± 0.017 / 0.648 ± 0.020 | 0.827 ± 0.013 / 0.666 ± 0.024 | 0.805 ± 0.009 / 0.703 ± 0.024 |
| share of held-out answers that are correct | 0.78 / 0.50 | 0.79 / 0.48 | 0.77 / 0.45 | 0.70 / 0.39 | 0.57 / 0.33 |
| predictions per seed | 185 / 2815 | 318 / 2682 | 607 / 2393 | 1178 / 1822 | 2328 / 672 |

**50 skills, curriculum order: AUC, seen / unseen skills (mean ± sd over 10 seeds of 30 learners)**

| method | N=10 | N=20 | N=40 | N=80 | N=160 |
|---|---|---|---|---|---|
| (i) per-skill Bayesian average | 0.755 ± 0.074 / 0.597 ± 0.027 | 0.769 ± 0.049 / 0.611 ± 0.026 | 0.783 ± 0.034 / 0.640 ± 0.024 | 0.826 ± 0.024 / 0.652 ± 0.020 | 0.837 ± 0.009 / 0.628 ± 0.027 |
| (ii) (i) + prerequisite smoothing | 0.755 ± 0.074 / 0.604 ± 0.027 | 0.769 ± 0.049 / 0.619 ± 0.023 | 0.778 ± 0.033 / 0.649 ± 0.023 | 0.816 ± 0.028 / 0.661 ± 0.018 | 0.832 ± 0.013 / 0.645 ± 0.022 |
| (iii) GCN, this learner only | 0.710 ± 0.080 / 0.557 ± 0.039 | 0.728 ± 0.058 / 0.583 ± 0.040 | 0.757 ± 0.045 / 0.623 ± 0.039 | 0.804 ± 0.035 / 0.662 ± 0.010 | 0.826 ± 0.016 / 0.655 ± 0.027 |
| control: (iii) with no edges | 0.711 ± 0.077 / 0.592 ± 0.033 | 0.743 ± 0.055 / 0.613 ± 0.025 | 0.761 ± 0.039 / 0.603 ± 0.035 | 0.804 ± 0.039 / 0.652 ± 0.012 | 0.835 ± 0.011 / 0.647 ± 0.024 |
| (iv) GCN pre-trained + fine-tuned | 0.748 ± 0.077 / 0.709 ± 0.027 | 0.757 ± 0.047 / 0.709 ± 0.026 | 0.775 ± 0.042 / 0.695 ± 0.017 | 0.815 ± 0.031 / 0.683 ± 0.022 | 0.830 ± 0.015 / 0.656 ± 0.027 |
| control: (iv) with no edges | 0.750 ± 0.078 / 0.712 ± 0.024 | 0.761 ± 0.052 / 0.704 ± 0.020 | 0.777 ± 0.036 / 0.689 ± 0.018 | 0.825 ± 0.029 / 0.679 ± 0.020 | 0.844 ± 0.010 / 0.661 ± 0.026 |

**200 skills, random order: accuracy, seen / unseen skills (mean ± sd over 10 seeds of 30 learners)**

| method | N=10 | N=20 | N=40 | N=80 | N=160 |
|---|---|---|---|---|---|
| (i) per-skill Bayesian average | 0.728 ± 0.024 / 0.594 ± 0.028 | 0.737 ± 0.021 / 0.616 ± 0.020 | 0.741 ± 0.016 / 0.629 ± 0.016 | 0.746 ± 0.011 / 0.638 ± 0.013 | 0.753 ± 0.009 / 0.637 ± 0.017 |
| (ii) (i) + prerequisite smoothing | 0.727 ± 0.022 / 0.597 ± 0.026 | 0.738 ± 0.019 / 0.620 ± 0.018 | 0.739 ± 0.014 / 0.634 ± 0.018 | 0.746 ± 0.007 / 0.649 ± 0.016 | 0.755 ± 0.008 / 0.662 ± 0.014 |
| (iii) GCN, this learner only | 0.575 ± 0.024 / 0.647 ± 0.024 | 0.617 ± 0.038 / 0.676 ± 0.013 | 0.690 ± 0.031 / 0.695 ± 0.013 | 0.734 ± 0.011 / 0.714 ± 0.009 | 0.758 ± 0.009 / 0.722 ± 0.009 |
| control: (iii) with no edges | 0.651 ± 0.038 / 0.662 ± 0.025 | 0.658 ± 0.043 / 0.696 ± 0.017 | 0.668 ± 0.037 / 0.717 ± 0.012 | 0.738 ± 0.013 / 0.731 ± 0.011 | 0.770 ± 0.012 / 0.740 ± 0.005 |
| (iv) GCN pre-trained + fine-tuned | 0.741 ± 0.019 / 0.682 ± 0.013 | 0.754 ± 0.020 / 0.690 ± 0.012 | 0.760 ± 0.012 / 0.699 ± 0.012 | 0.765 ± 0.007 / 0.705 ± 0.012 | 0.769 ± 0.010 / 0.710 ± 0.013 |
| control: (iv) with no edges | 0.737 ± 0.027 / 0.682 ± 0.010 | 0.754 ± 0.021 / 0.691 ± 0.010 | 0.756 ± 0.015 / 0.699 ± 0.011 | 0.764 ± 0.010 / 0.705 ± 0.010 | 0.773 ± 0.008 / 0.710 ± 0.010 |
| share of held-out answers that are correct | 0.52 / 0.52 | 0.52 / 0.52 | 0.53 / 0.52 | 0.52 / 0.52 | 0.52 / 0.52 |
| predictions per seed | 587 / 11413 | 1149 / 10851 | 2187 / 9813 | 3966 / 8034 | 6636 / 5364 |

**200 skills, random order: AUC, seen / unseen skills (mean ± sd over 10 seeds of 30 learners)**

| method | N=10 | N=20 | N=40 | N=80 | N=160 |
|---|---|---|---|---|---|
| (i) per-skill Bayesian average | 0.765 ± 0.025 / 0.625 ± 0.028 | 0.786 ± 0.019 / 0.647 ± 0.021 | 0.787 ± 0.016 / 0.660 ± 0.019 | 0.794 ± 0.011 / 0.669 ± 0.017 | 0.803 ± 0.009 / 0.673 ± 0.021 |
| (ii) (i) + prerequisite smoothing | 0.765 ± 0.026 / 0.628 ± 0.027 | 0.787 ± 0.019 / 0.654 ± 0.021 | 0.789 ± 0.016 / 0.672 ± 0.018 | 0.797 ± 0.010 / 0.691 ± 0.016 | 0.807 ± 0.009 / 0.708 ± 0.018 |
| (iii) GCN, this learner only | 0.611 ± 0.030 / 0.691 ± 0.024 | 0.652 ± 0.054 / 0.719 ± 0.013 | 0.732 ± 0.036 / 0.745 ± 0.013 | 0.780 ± 0.013 / 0.765 ± 0.010 | 0.803 ± 0.012 / 0.774 ± 0.010 |
| control: (iii) with no edges | 0.686 ± 0.053 / 0.702 ± 0.029 | 0.679 ± 0.066 / 0.740 ± 0.017 | 0.694 ± 0.041 / 0.761 ± 0.011 | 0.778 ± 0.009 / 0.778 ± 0.011 | 0.812 ± 0.012 / 0.785 ± 0.008 |
| (iv) GCN pre-trained + fine-tuned | 0.796 ± 0.023 / 0.739 ± 0.013 | 0.809 ± 0.021 / 0.750 ± 0.012 | 0.810 ± 0.013 / 0.758 ± 0.011 | 0.813 ± 0.010 / 0.764 ± 0.012 | 0.816 ± 0.010 / 0.769 ± 0.012 |
| control: (iv) with no edges | 0.802 ± 0.023 / 0.747 ± 0.011 | 0.815 ± 0.019 / 0.756 ± 0.010 | 0.814 ± 0.013 / 0.763 ± 0.008 | 0.818 ± 0.010 / 0.769 ± 0.008 | 0.822 ± 0.010 / 0.774 ± 0.006 |

**200 skills, curriculum order: accuracy, seen / unseen skills (mean ± sd over 10 seeds of 30 learners)**

| method | N=10 | N=20 | N=40 | N=80 | N=160 |
|---|---|---|---|---|---|
| (i) per-skill Bayesian average | 0.847 ± 0.022 / 0.535 ± 0.034 | 0.855 ± 0.016 / 0.516 ± 0.036 | 0.849 ± 0.013 / 0.504 ± 0.038 | 0.830 ± 0.014 / 0.497 ± 0.039 | 0.778 ± 0.012 / 0.519 ± 0.026 |
| (ii) (i) + prerequisite smoothing | 0.847 ± 0.022 / 0.535 ± 0.034 | 0.855 ± 0.016 / 0.517 ± 0.036 | 0.847 ± 0.012 / 0.506 ± 0.037 | 0.822 ± 0.015 / 0.504 ± 0.038 | 0.772 ± 0.012 / 0.542 ± 0.018 |
| (iii) GCN, this learner only | 0.803 ± 0.021 / 0.536 ± 0.028 | 0.830 ± 0.018 / 0.539 ± 0.038 | 0.828 ± 0.018 / 0.546 ± 0.035 | 0.815 ± 0.017 / 0.622 ± 0.023 | 0.783 ± 0.011 / 0.697 ± 0.015 |
| control: (iii) with no edges | 0.806 ± 0.017 / 0.532 ± 0.034 | 0.839 ± 0.022 / 0.517 ± 0.030 | 0.838 ± 0.018 / 0.578 ± 0.037 | 0.825 ± 0.014 / 0.648 ± 0.021 | 0.798 ± 0.012 / 0.714 ± 0.011 |
| (iv) GCN pre-trained + fine-tuned | 0.844 ± 0.028 / 0.639 ± 0.017 | 0.848 ± 0.012 / 0.643 ± 0.016 | 0.840 ± 0.013 / 0.643 ± 0.019 | 0.823 ± 0.015 / 0.661 ± 0.017 | 0.794 ± 0.012 / 0.687 ± 0.013 |
| control: (iv) with no edges | 0.848 ± 0.016 / 0.660 ± 0.022 | 0.850 ± 0.010 / 0.660 ± 0.021 | 0.839 ± 0.015 / 0.661 ± 0.011 | 0.825 ± 0.016 / 0.674 ± 0.013 | 0.798 ± 0.011 / 0.687 ± 0.011 |
| share of held-out answers that are correct | 0.83 / 0.51 | 0.82 / 0.50 | 0.80 / 0.48 | 0.75 / 0.45 | 0.64 / 0.43 |
| predictions per seed | 367 / 11633 | 707 / 11293 | 1373 / 10627 | 2714 / 9286 | 5372 / 6628 |

**200 skills, curriculum order: AUC, seen / unseen skills (mean ± sd over 10 seeds of 30 learners)**

| method | N=10 | N=20 | N=40 | N=80 | N=160 |
|---|---|---|---|---|---|
| (i) per-skill Bayesian average | 0.731 ± 0.043 / 0.590 ± 0.023 | 0.730 ± 0.044 / 0.612 ± 0.024 | 0.745 ± 0.024 / 0.629 ± 0.016 | 0.789 ± 0.014 / 0.650 ± 0.017 | 0.818 ± 0.008 / 0.663 ± 0.017 |
| (ii) (i) + prerequisite smoothing | 0.731 ± 0.043 / 0.593 ± 0.023 | 0.730 ± 0.044 / 0.616 ± 0.024 | 0.744 ± 0.025 / 0.636 ± 0.016 | 0.786 ± 0.012 / 0.659 ± 0.015 | 0.818 ± 0.007 / 0.679 ± 0.014 |
| (iii) GCN, this learner only | 0.668 ± 0.054 / 0.529 ± 0.029 | 0.672 ± 0.035 / 0.545 ± 0.032 | 0.706 ± 0.040 / 0.593 ± 0.030 | 0.770 ± 0.013 / 0.675 ± 0.024 | 0.814 ± 0.008 / 0.727 ± 0.014 |
| control: (iii) with no edges | 0.658 ± 0.051 / 0.592 ± 0.026 | 0.666 ± 0.043 / 0.618 ± 0.016 | 0.699 ± 0.036 / 0.577 ± 0.033 | 0.759 ± 0.019 / 0.678 ± 0.024 | 0.818 ± 0.009 / 0.735 ± 0.013 |
| (iv) GCN pre-trained + fine-tuned | 0.712 ± 0.042 / 0.717 ± 0.011 | 0.717 ± 0.037 / 0.718 ± 0.010 | 0.740 ± 0.027 / 0.720 ± 0.011 | 0.789 ± 0.014 / 0.726 ± 0.013 | 0.826 ± 0.006 / 0.724 ± 0.016 |
| control: (iv) with no edges | 0.725 ± 0.037 / 0.723 ± 0.005 | 0.721 ± 0.038 / 0.723 ± 0.008 | 0.741 ± 0.021 / 0.720 ± 0.011 | 0.793 ± 0.015 / 0.724 ± 0.015 | 0.831 ± 0.007 / 0.724 ± 0.015 |


**Where each GCN variant beats the counting methods by more than the noise (accuracy / AUC)**


(iii) minus the better-known baselines, seen skills:

| graph, order | against | N=10 | N=20 | N=40 | N=80 | N=160 |
|---|---|---|---|---|---|---|
| 12, random | (i) | -0.053 loss / -0.047 loss | -0.023 loss / -0.025 loss | -0.028 loss / -0.017 loss | -0.029 loss / -0.011 loss | -0.031 loss / -0.006 |
| 12, random | (ii) | -0.047 loss / -0.047 loss | -0.022 loss / -0.024 loss | -0.018 loss / -0.015 loss | -0.009 loss / -0.007 loss | -0.010 loss / -0.003 |
| 12, random | no edges | +0.021 / +0.022 win | -0.001 / +0.014 win | -0.023 loss / -0.009 loss | -0.031 loss / -0.007 | -0.031 loss / -0.001 |
| 12, curriculum | (i) | -0.013 / -0.016 loss | -0.010 loss / -0.001 | -0.009 / -0.015 | -0.008 loss / -0.005 | -0.009 / -0.003 |
| 12, curriculum | (ii) | -0.013 / -0.016 loss | -0.010 loss / -0.001 | +0.008 / -0.006 | +0.028 win / +0.001 | +0.020 win / -0.001 |
| 12, curriculum | no edges | -0.005 / -0.002 | -0.007 / -0.003 | -0.003 / +0.001 | -0.013 loss / +0.005 | -0.025 loss / -0.003 |
| 50, random | (i) | -0.107 loss / -0.109 loss | -0.066 loss / -0.056 loss | -0.021 loss / -0.022 loss | -0.010 loss / -0.012 loss | -0.018 loss / -0.013 loss |
| 50, random | (ii) | -0.103 loss / -0.113 loss | -0.058 loss / -0.059 loss | -0.019 loss / -0.023 loss | -0.009 loss / -0.011 loss | -0.008 loss / -0.007 loss |
| 50, random | no edges | -0.025 / -0.018 | +0.020 / +0.033 win | +0.002 / +0.009 | -0.015 loss / -0.013 loss | -0.029 loss / -0.016 loss |
| 50, curriculum | (i) | -0.043 loss / -0.046 loss | -0.029 loss / -0.041 loss | -0.015 loss / -0.026 loss | -0.015 loss / -0.022 loss | -0.002 / -0.011 loss |
| 50, curriculum | (ii) | -0.043 loss / -0.046 loss | -0.029 loss / -0.041 loss | -0.008 loss / -0.021 loss | +0.000 / -0.012 loss | +0.005 win / -0.006 loss |
| 50, curriculum | no edges | -0.008 / -0.002 | -0.016 loss / -0.015 | -0.001 / -0.004 | -0.016 loss / -0.000 | -0.029 loss / -0.009 loss |
| 200, random | (i) | -0.153 loss / -0.154 loss | -0.120 loss / -0.135 loss | -0.051 loss / -0.055 loss | -0.012 loss / -0.014 loss | +0.005 win / -0.000 |
| 200, random | (ii) | -0.152 loss / -0.154 loss | -0.121 loss / -0.135 loss | -0.049 loss / -0.057 loss | -0.012 loss / -0.017 loss | +0.003 win / -0.004 loss |
| 200, random | no edges | -0.076 loss / -0.074 loss | -0.041 loss / -0.027 loss | +0.022 win / +0.038 win | -0.005 / +0.002 | -0.012 loss / -0.009 loss |
| 200, curriculum | (i) | -0.044 loss / -0.063 loss | -0.025 loss / -0.058 loss | -0.021 loss / -0.039 loss | -0.015 loss / -0.019 loss | +0.004 / -0.004 loss |
| 200, curriculum | (ii) | -0.044 loss / -0.063 loss | -0.025 loss / -0.058 loss | -0.020 loss / -0.038 loss | -0.007 loss / -0.015 loss | +0.011 win / -0.004 loss |
| 200, curriculum | no edges | -0.003 / +0.010 | -0.008 loss / +0.006 | -0.010 loss / +0.008 | -0.010 loss / +0.011 win | -0.016 loss / -0.004 |

(iii) minus the better-known baselines, unseen skills:

| graph, order | against | N=10 | N=20 | N=40 | N=80 | N=160 |
|---|---|---|---|---|---|---|
| 12, random | (i) | +0.023 win / +0.026 | +0.044 win / +0.046 win | n/a | n/a | n/a |
| 12, random | (ii) | -0.007 / -0.011 | +0.003 / +0.001 | n/a | n/a | n/a |
| 12, random | no edges | -0.001 / -0.000 | +0.021 / +0.018 | n/a | n/a | n/a |
| 12, curriculum | (i) | +0.004 / +0.005 | +0.013 / -0.040 loss | +0.060 win / +0.024 | +0.138 win / +0.006 | n/a |
| 12, curriculum | (ii) | +0.003 / -0.016 loss | +0.011 / -0.055 loss | +0.044 win / +0.003 | +0.090 win / -0.005 | n/a |
| 12, curriculum | no edges | +0.010 / +0.003 | -0.011 / -0.020 | -0.006 / -0.005 | +0.011 / +0.004 | n/a |
| 50, random | (i) | +0.048 win / +0.054 win | +0.055 win / +0.068 win | +0.078 win / +0.088 win | +0.088 win / +0.094 win | +0.084 win / +0.090 win |
| 50, random | (ii) | +0.039 win / +0.042 win | +0.044 win / +0.046 win | +0.049 win / +0.054 win | +0.052 win / +0.048 win | +0.046 win / +0.041 win |
| 50, random | no edges | -0.018 loss / -0.022 loss | -0.013 loss / -0.014 loss | -0.015 loss / -0.011 loss | -0.009 / -0.010 loss | -0.024 / -0.024 loss |
| 50, curriculum | (i) | -0.011 / -0.040 loss | +0.004 / -0.027 loss | +0.050 win / -0.017 | +0.157 win / +0.010 | +0.218 win / +0.027 win |
| 50, curriculum | (ii) | -0.013 / -0.046 loss | +0.001 / -0.036 loss | +0.045 win / -0.026 loss | +0.144 win / +0.001 | +0.142 win / +0.011 |
| 50, curriculum | no edges | +0.010 / -0.034 loss | +0.014 / -0.029 loss | -0.015 / +0.020 | -0.005 / +0.010 win | -0.016 loss / +0.009 |
| 200, random | (i) | +0.053 win / +0.066 win | +0.060 win / +0.073 win | +0.066 win / +0.086 win | +0.077 win / +0.095 win | +0.085 win / +0.100 win |
| 200, random | (ii) | +0.051 win / +0.062 win | +0.055 win / +0.066 win | +0.061 win / +0.073 win | +0.066 win / +0.074 win | +0.060 win / +0.066 win |
| 200, random | no edges | -0.015 loss / -0.012 loss | -0.020 loss / -0.021 loss | -0.021 loss / -0.015 loss | -0.017 loss / -0.014 loss | -0.018 loss / -0.011 loss |
| 200, curriculum | (i) | +0.001 / -0.061 loss | +0.023 win / -0.067 loss | +0.042 win / -0.035 loss | +0.125 win / +0.025 win | +0.178 win / +0.065 win |
| 200, curriculum | (ii) | +0.001 / -0.064 loss | +0.022 win / -0.071 loss | +0.040 win / -0.043 loss | +0.118 win / +0.015 win | +0.155 win / +0.049 win |
| 200, curriculum | no edges | +0.004 / -0.063 loss | +0.022 win / -0.073 loss | -0.032 loss / +0.016 | -0.026 loss / -0.003 | -0.017 loss / -0.007 loss |

(iv) minus the better-known baselines, seen skills:

| graph, order | against | N=10 | N=20 | N=40 | N=80 | N=160 |
|---|---|---|---|---|---|---|
| 12, random | (i) | +0.011 / +0.013 win | +0.002 / +0.002 | -0.009 loss / -0.004 | -0.021 loss / -0.008 loss | -0.029 loss / -0.006 loss |
| 12, random | (ii) | +0.017 win / +0.014 win | +0.003 / +0.003 | +0.001 / -0.002 | -0.002 / -0.003 | -0.008 loss / -0.003 |
| 12, random | no edges | +0.000 / +0.001 | -0.013 loss / -0.003 | -0.014 loss / -0.006 loss | -0.026 loss / -0.006 | -0.027 loss / -0.004 |
| 12, curriculum | (i) | -0.013 / -0.003 | -0.015 loss / -0.002 | -0.010 / -0.001 | -0.010 loss / -0.002 | -0.016 loss / -0.004 |
| 12, curriculum | (ii) | -0.013 / -0.003 | -0.015 loss / -0.002 | +0.007 / +0.009 | +0.026 win / +0.004 | +0.013 win / -0.002 |
| 12, curriculum | no edges | -0.012 loss / -0.001 | -0.013 loss / +0.002 | -0.002 / +0.005 | -0.016 loss / -0.003 | -0.036 loss / -0.010 loss |
| 50, random | (i) | +0.013 win / +0.020 win | +0.011 win / +0.017 win | +0.010 win / +0.010 win | +0.004 / +0.001 | -0.011 loss / -0.009 loss |
| 50, random | (ii) | +0.017 win / +0.016 win | +0.018 win / +0.014 win | +0.012 win / +0.009 win | +0.005 win / +0.002 | -0.002 / -0.003 |
| 50, random | no edges | -0.006 loss / -0.005 | -0.000 / -0.004 loss | -0.010 loss / -0.008 loss | -0.013 loss / -0.011 loss | -0.025 loss / -0.015 loss |
| 50, curriculum | (i) | -0.005 / -0.007 | -0.019 loss / -0.012 loss | -0.012 loss / -0.009 | -0.014 loss / -0.011 loss | +0.009 win / -0.008 loss |
| 50, curriculum | (ii) | -0.005 / -0.007 | -0.019 loss / -0.012 loss | -0.006 loss / -0.004 | +0.001 / -0.001 | +0.017 win / -0.003 loss |
| 50, curriculum | no edges | -0.003 / -0.001 | -0.008 / -0.003 | -0.005 / -0.002 | -0.015 loss / -0.011 loss | -0.020 loss / -0.014 loss |
| 200, random | (i) | +0.013 win / +0.031 win | +0.017 win / +0.022 win | +0.019 win / +0.022 win | +0.020 win / +0.019 win | +0.016 win / +0.013 win |
| 200, random | (ii) | +0.014 win / +0.031 win | +0.017 win / +0.022 win | +0.021 win / +0.020 win | +0.019 win / +0.016 win | +0.014 win / +0.009 win |
| 200, random | no edges | +0.004 / -0.006 loss | -0.000 / -0.006 loss | +0.004 / -0.004 loss | +0.001 / -0.005 loss | -0.004 / -0.006 loss |
| 200, curriculum | (i) | -0.003 / -0.019 loss | -0.007 loss / -0.013 loss | -0.009 loss / -0.005 | -0.006 loss / +0.000 | +0.016 win / +0.007 win |
| 200, curriculum | (ii) | -0.003 / -0.019 loss | -0.007 loss / -0.013 loss | -0.008 loss / -0.004 | +0.001 / +0.004 win | +0.022 win / +0.007 win |
| 200, curriculum | no edges | -0.004 / -0.013 | -0.002 / -0.005 | +0.000 / -0.001 | -0.002 / -0.004 | -0.004 / -0.005 loss |

(iv) minus the better-known baselines, unseen skills:

| graph, order | against | N=10 | N=20 | N=40 | N=80 | N=160 |
|---|---|---|---|---|---|---|
| 12, random | (i) | +0.051 win / +0.076 win | +0.061 win / +0.072 win | n/a | n/a | n/a |
| 12, random | (ii) | +0.021 / +0.039 win | +0.019 win / +0.026 win | n/a | n/a | n/a |
| 12, random | no edges | +0.017 / +0.024 win | +0.055 win / +0.055 win | n/a | n/a | n/a |
| 12, curriculum | (i) | +0.073 win / +0.108 win | +0.088 win / +0.092 win | +0.114 win / +0.090 win | +0.155 win / +0.050 win | n/a |
| 12, curriculum | (ii) | +0.073 win / +0.087 win | +0.086 win / +0.077 win | +0.098 win / +0.068 win | +0.106 win / +0.039 win | n/a |
| 12, curriculum | no edges | +0.067 win / +0.030 win | +0.075 win / +0.041 win | +0.072 win / +0.038 win | +0.045 / +0.024 win | n/a |
| 50, random | (i) | +0.075 win / +0.099 win | +0.073 win / +0.098 win | +0.083 win / +0.100 win | +0.085 win / +0.096 win | +0.089 win / +0.094 win |
| 50, random | (ii) | +0.066 win / +0.087 win | +0.062 win / +0.077 win | +0.054 win / +0.066 win | +0.050 win / +0.050 win | +0.051 win / +0.045 win |
| 50, random | no edges | +0.008 / -0.001 | +0.011 / +0.006 | +0.016 win / +0.008 | +0.016 / -0.000 | +0.024 / +0.001 |
| 50, curriculum | (i) | +0.063 win / +0.112 win | +0.091 win / +0.098 win | +0.124 win / +0.055 win | +0.188 win / +0.031 win | +0.222 win / +0.028 win |
| 50, curriculum | (ii) | +0.061 win / +0.105 win | +0.088 win / +0.090 win | +0.119 win / +0.046 win | +0.175 win / +0.022 win | +0.146 win / +0.012 |
| 50, curriculum | no edges | -0.030 / -0.003 | -0.019 / +0.005 | -0.021 / +0.006 | -0.011 / +0.003 | -0.020 / -0.005 |
| 200, random | (i) | +0.088 win / +0.114 win | +0.074 win / +0.103 win | +0.069 win / +0.098 win | +0.067 win / +0.095 win | +0.074 win / +0.096 win |
| 200, random | (ii) | +0.085 win / +0.111 win | +0.070 win / +0.096 win | +0.064 win / +0.086 win | +0.056 win / +0.073 win | +0.048 win / +0.061 win |
| 200, random | no edges | -0.000 / -0.008 loss | -0.001 / -0.006 loss | -0.001 / -0.005 loss | -0.001 / -0.005 loss | +0.001 / -0.005 |
| 200, curriculum | (i) | +0.104 win / +0.126 win | +0.128 win / +0.106 win | +0.139 win / +0.092 win | +0.164 win / +0.076 win | +0.168 win / +0.062 win |
| 200, curriculum | (ii) | +0.104 win / +0.124 win | +0.126 win / +0.102 win | +0.137 win / +0.084 win | +0.157 win / +0.066 win | +0.145 win / +0.045 win |
| 200, curriculum | no edges | -0.021 / -0.006 loss | -0.017 / -0.004 | -0.018 loss / +0.000 | -0.013 / +0.001 | +0.001 / +0.000 |
