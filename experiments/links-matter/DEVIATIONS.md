# Deviations and incidents

Each entry: when, what, why. Newest last.

## 2026-12-08, before the first commit of the code

1. **One development unit ran before CHOICES.md was committed.** While checking that the worker-thread runner starts, one unit (S1, 12 skills, development seed 1, default settings) was run. Only the progress line ("1/1 units") was read; the output file was deleted without being opened. CHOICES.md was already written and was not edited afterwards. No test seed was touched.
2. **Sanity seeds.** Smoke tests and unit tests use seeds 900 to 999, which are in neither the development set (1 to 20) nor the test set (101 to 130). Their numbers were seen while building the code (one unit per simulator and size with default settings). They are not reported as results.
3. **A diagnostic was added that the pre-registration does not list**: exact Bayesian inference with knowledge of the simulator (`oracle.ts`). It takes no part in any criterion. Reason: on the sanity seed it was within about one point of the item-response model, which suggested that the links hold little extra information in these simulators at 20 answers; the diagnostic lets the report say whether a failed criterion 1 is the models' failure or the simulators' ceiling.

## 2026-12-09, at the freeze (before any test-seed run)

4. **Clarification of criterion 4.** CHOICES.md says "the chosen graph model" for placement. The frozen settings choose, on the development seeds, the graph model that is best *for placement* (fewest questions) and the method without links that is best for placement; criterion 4 compares those two. This is the reading most favourable to the links. The placement result of the criterion-1 graph model is printed beside it.
5. **What was already known at the freeze.** On development seeds 1 to 20 all of criteria 1, 2 and 4 failed, and the exact-inference diagnostic was at most about 1 point of accuracy above the best method without links on 50 and 200 skills. The test run is made anyway, once, as pre-registered; it is a confirmation, not a discovery.
6. **Script entry points.** `select-best.ts` first held the freeze step; it did nothing when run through vite-node (the script path is not in the argument list), so the step moved to `freeze.ts`. No numbers were affected: the first attempts wrote no file.
