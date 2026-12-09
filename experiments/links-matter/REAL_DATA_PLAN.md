# Real-data evaluation plan (Junyi Academy)

Written 2026-12-08 before the answer log was downloaded or opened. Only the exercise table (837 exercises, 988 prerequisite links) and its README had been read. If the log cannot be obtained or read tonight, the result is "simulated only" and this plan is unused.

## The data and its terms

Junyi Academy Math Practicing Log (Chang, Hsu and Chen, "Modeling Exercise Relationships in E-Learning: A Unified Approach", EDM 2015): the problem log and an expert-drawn prerequisite map (each exercise's parents in the site's knowledge map). Terms stated in its README: "Any form of commercial usage is not allowed" and the paper must be cited in published work. Fetched from the public mirror at base.ustc.edu.cn (no login, no account, nothing accepted on anyone's behalf); the original is DataShop dataset 1198, which needs a login and was not used.

Use here: **evaluation only**. The data is not committed, not shipped, and nothing trained on it goes into the product. It stays in the scratch folder. Only aggregate scores are committed. Because the terms forbid commercial use, the owner should treat even this evaluation as research and decide with Prue before citing it in product material.

## What is fixed before looking

- **Skills**: the 200 exercises answered by the most distinct learners, among exercises in the exercise table. **Links**: the prerequisite pairs of the table with both ends among the 200.
- **Answers**: one per problem a learner worked on, correct or not as the log's `correct` field records it (right at the first try, no hint), in time order.
- **Learners**: those with at least 100 answers on the 200 exercises, ordered by a hash of their id; the first 30 x 230 are used: 30 folds, each with a class of 200 learners and 30 different test learners. No learner is in two folds or on both sides of one fold (asserted).
- **Length**: each learner's first 400 answers on the 200 exercises are used and the rest ignored (400 is the simulated class's sequence length for 200 skills).
- **Task**, mirroring the simulated one: from a test learner's first N answers (N = 10, 20, 40, 80), predict that learner's first later answer (within the 400) on each exercise not among those N. Exercises the learner never tried later have no label and are not scored. Primary cell: N = 20.
- **Methods and settings**: exactly the frozen settings of the simulated experiment (no tuning on Junyi). Class average and item-response model fitted on the fold's class. Networks pre-trained on the fold's class (input: a prefix of a class learner's answers; target: that learner's first later answer on each exercise, where there is one), then fine-tuned on the test learner's first N answers. Each network with real, no and rewired links.
- **Comparison**: the best graph model and the best method without links are chosen on folds 1 to 10 and compared on folds 11 to 30 (paired by fold, 95% t interval). Also shown: every method on all 30 folds.
- **What it can and cannot answer**: criterion 1's direction (do real links add accuracy and AUC over the best method without links, and do rewired links lose it). Criterion 4 (placement) cannot be tested on a fixed log, since the log cannot be asked a question of our choosing; it is reported as not testable.

## Differences from the simulation that cannot be avoided

Learners chose their own exercises, largely following the site's map, so "not yet answered" exercises are mostly later ones (like the single-learner experiment's curriculum order, unlike this experiment's random order). Only exercises the learner went on to try are scored. Learners learn while answering. An exercise's first later answer may come long after the first N answers.
