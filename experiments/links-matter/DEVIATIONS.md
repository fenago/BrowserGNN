# Deviations and incidents

Each entry: when, what, why. Newest last.

## 2026-12-08, before the first commit of the code

1. **One development unit ran before CHOICES.md was committed.** While checking that the worker-thread runner starts, one unit (S1, 12 skills, development seed 1, default settings) was run. Only the progress line ("1/1 units") was read; the output file was deleted without being opened. CHOICES.md was already written and was not edited afterwards. No test seed was touched.
2. **Sanity seeds.** Smoke tests and unit tests use seeds 900 to 999, which are in neither the development set (1 to 20) nor the test set (101 to 130). Their numbers were seen while building the code (one unit per simulator and size with default settings). They are not reported as results.
3. **A diagnostic was added that the pre-registration does not list**: exact Bayesian inference with knowledge of the simulator (`oracle.ts`). It takes no part in any criterion. Reason: on the sanity seed it was within about one point of the item-response model, which suggested that the links hold little extra information in these simulators at 20 answers; the diagnostic lets the report say whether a failed criterion 1 is the models' failure or the simulators' ceiling.
