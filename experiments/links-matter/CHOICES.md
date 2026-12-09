# Choices the pre-registration left open

Written 2026-12-08 after the code was built and smoke-tested on seed 900 (a seed that is in neither the development set nor the test set), and committed before any development-seed or test-seed run. Nothing here changes the section "Fixed in advance" of PREREGISTRATION.md; these are the details it did not specify. Anything that later departs from this file or from the pre-registration goes in DEVIATIONS.md.

## Simulators

All five use the graphs of the single-learner experiment (the 12-skill toy graph; six-level random graphs for 50 and 200 skills) and its ability-and-depth rule: a skill whose prerequisites are in place is mastered with probability sigmoid(8 ability - 1.4 difficulty - 0.5), ability uniform on (0, 1).

| | Prerequisite rule | Answers | Notes |
|---|---|---|---|
| S1 | hard gate: with any prerequisite missing the chance is 0.05 | correct exactly when mastered | the mastery-toy rule, which observes mastery directly |
| S2 | soft: each missing prerequisite halves the chance | correct exactly when mastered | |
| S3 | hard gate as S1 | slip 0.10, guess 0.20 | this is the single-learner experiment's generator |
| S4 | hard gate at the start; then after each answer the answered skill, if not mastered, becomes mastered with chance 0.30 (0.05 with a prerequisite missing), and every other mastered skill is lost with chance 0.003 | correct exactly when mastered at that moment | scoring answers come from the state after N answers |
| S5 | none: prerequisites are ignored | correct exactly when mastered | difficulty is the depths shuffled across skills, so difficulty is unrelated to the links too |

Reading of an ambiguity: the single-learner generator already has slip 0.10 and guess 0.20, so "S1 the existing rule" and "S3 noisy answers with slip 0.10 and guess 0.20" would be the same simulator. S1 is therefore taken to be the mastery-toy rule (answers show mastery exactly) and S3 the same rule with the stated noise. S2, S4 and S5 have exact answers so that S3 is the only simulator that tests noise.

## Order of answers

Uniformly random skill for each answer (the single-learner experiment's "random" order). The curriculum order of that experiment is not run: it would double the run and confounds "not yet answered" with "deep". This is a limit of the result. Adaptive order is covered by the placement measure.

## Who the methods learn from

Each unit (simulator, size, seed) has a class of 200 simulated learners on the same graph and rule, separate from the 30 test learners (separate random streams; the code throws if a test learner's data also appears in the class). Class learners answer max(80, 2 x skills) questions. The class supplies: the class average, the item-response model's skill parameters, and the networks' pre-training. This is the best case for every learned method, linked or not: the class follows the same rule as the test learners.

## Inputs to the networks

The same six inputs for every network and every link set: attempts on the skill, share correct, share correct in the last five, the learner's overall rate, how many answers so far, and the class average for the skill. **No input is derived from the links** (the single-learner experiment's "prerequisites mastered" and "depth" inputs are removed), so a network with no links knows nothing about the prerequisite structure. Pre-training target: the chance of a correct answer on every skill given the class learner's simulated mastery after a prefix of their answers. Fine-tuning: on the test learner's own first N answers only.

## Link conditions

Real: the prerequisite links, both directions. None: no links (each skill sees itself). Rewired: the same number of links between uniformly random pairs of skills, one draw per unit, used for both pre-training and prediction. Direction-aware variants: `dirsage` and `dirgat`, a layer that adds a library layer over parent-to-child links and a second library layer over child-to-parent links, so prerequisites and dependents have separate weights.

## Baselines and their tuning

Per-skill Bayesian average (prior strength tuned). Class average, updated by the learner's own answers on a skill (prior strength tuned). Item-response model: posterior-mean prediction over an ability grid, skill difficulty (and discrimination, and asymptotes) fitted on the class; variant, iterations and own-answer weight tuned. Prerequisite smoothing (prior, neighbour weight, 1 or 2 hops tuned): it uses links and does no learning, so it is reported but belongs to neither side of criterion 1. Networks: hidden width, number of layers, attention heads, fine-tuning epochs and rate tuned. All tuning uses development seeds 1 to 20 and is logged in `dev-log.md`.

## "Best" in criterion 1

To avoid picking winners on the test seeds, **the best graph model and the best method without links are chosen per simulator and graph size on the development seeds** (highest mean of accuracy and AUC on unanswered skills at 20 answers) and written into the frozen settings. The test seeds then compare those two. The results file also shows, for information, what the comparison would be if the best of each side were picked on the test seeds themselves.

The methods without links are: Bayesian average, class average, item-response model, and all six networks with no links. The graph models are the six networks with real links.

## Statistics

One number per seed (30 test learners pooled). Differences are paired by seed; the interval is the two-sided 95% t interval over the 30 test seeds. A cell with fewer than 60 predictions in a seed is undefined for that seed. Criterion 1 needs, on both 50 and 200 skills, in at least three of S1 to S4: accuracy gain >= 0.05 and AUC gain >= 0.03 as point estimates, and both intervals excluding zero. Criterion 2: (rewired - best without links) <= half of (real - best without links), for accuracy and for AUC, for the same architecture. Criterion 3: on S5, for the chosen graph model, real minus no-links has an interval that includes zero, or is smaller than 0.01 in size. Criterion 4: mean questions to place with the chosen graph model is at most 75% of the best method without links (best chosen for placement on the development seeds), with the interval of the paired difference excluding zero, in at least three of S1 to S4 on both 50 and 200 skills.

## Placement

10 fresh learners per unit, the same for every method. One question at a time on the skill whose estimate is closest to 0.5 (ties: fewer answers, then lower index). After each answer the estimate is recomputed; the count stops when the estimate (above or below 0.5) matches true mastery on at least 90% of skills. Cap: 2 x skills questions, recorded as the cap if never reached. For the counting baselines a variant "ask not-yet-asked skills first" may be chosen on development seeds. Networks use their pre-trained weights without fine-tuning between questions (fine-tuning after every question would cost more than the whole rest of the run); this applies equally to linked and unlinked networks.

## Diagnostic that is not a method

`oracle.ts`: exact Bayesian inference by someone who knows the simulator's own rule, links and difficulties (Gibbs sampling; S1, S2, S3, S5 only). It is never a candidate for "best graph model" or "best method without links". It shows how much information the links hold in each simulator, which tells a "models cannot use the links" result apart from a "the links hold little to use" result.

## Calibration

Expected calibration error with 10 equal-width bins on unanswered skills.
