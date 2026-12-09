# Changelog

## Unreleased

### A claim corrected, and the experiment behind the correction

- **Withdrawn: "about 79 right out of 100 with BrowserGNN against 67 without the map".**
  The front page and the 12-skill toy test compared a GCN with a baseline that ignored the
  learner's overall level. On the same data an item-response model with no links scores
  80.5% and the GCN with no links, given the learner's overall share correct, scores 80.7%.
  The gain credited to the links was the learner's ability.
- **Pre-registered experiment added** (`experiments/links-matter/`, with an independent
  review in `VAL_REVIEW.md`): prerequisite links did not improve estimates of unanswered
  skills over an item-response model, on simulated learners or on the Junyi Academy data
  set (Chang, Hsu and Chen, EDM 2015; evaluation only, non-commercial terms; no Junyi data
  is in the repository; full citation and terms in `experiments/links-matter/README.md`). GAT with
  links was worse than GAT without.
- The front page now scores three methods live on the same hidden skills (each skill on
  its own, an item-response model, the graph model), uses the item-response model as the
  default comparison in the interactive map, and has a "When does a graph help?" section.
- README, FAQ, roadmap and `novel.md` no longer say or imply that a graph model knows what
  a learner knows better than a simple model. README has "What we tested and found".
- `tests/value-mastery-toy.test.ts` keeps its checks of the library and now also asserts
  the item-response and learner-level results, so it cannot be read as evidence for links.

## 0.7.0 (2026-12-09)

0.7.0 brings two lines of work together: the fixes made to the repository after 0.5.1
(training, GAT, self-loops), and the 0.6.0 work that had been published to npm but never
committed to the repository. Every name that npm's 0.6.0 exported is still exported
(`tests/exports-compat.test.ts`). The test suite has 467 tests (about 130 at 0.5.1; the
0.6.0 work came with none), most of the new ones comparing numbers against an
independent float64 reference.

### Training now works

- **Trainer.** In 0.5.1 and 0.6.0 the `Trainer` did not train: the step that should have
  copied gradients into the layers was a placeholder, so the loss never fell. `GCNConv`
  now has a real backward pass and the `Trainer` learns (Karate Club, 100 epochs: loss
  falls by more than half; gradients match finite differences).
- **GATConv, SAGEConv and GINConv are trainable.** Each has a backward pass, tested
  against finite differences of a float64 reference on a directed graph and on a graph
  with an existing self-loop.
- **New losses in the Trainer:** `'bce_with_logits'` and `'bce'`, for one probability per
  node. `'mse'` and `'nll'` throw an error instead of silently using cross-entropy.
- **`Sigmoid` and `Dropout`** have backward passes. Models and layers have training and
  evaluation modes; the `Trainer` switches between them.
- **`GNNModel`** (new export): the container the `Trainer` trains. A model that contains
  a layer without a backward pass throws an error that names the layer.

### Fixes to results (your numbers may change)

- **GATConv attention.** The softmax subtracted the constant 10 instead of each node's
  maximum, which overflowed to `NaN` for large features. It now subtracts the maximum.
- **Self-loops in GCNConv, GATConv and TAGConv.** Self-loops were added only if the graph
  had none at all, so one existing self-loop left every other node without its own. The
  missing ones are now always added.
- **ChebConv.** `normalization: 'rw'` was accepted but ignored (the layer always used
  `'sym'`); it is now implemented. Self-loops in the input no longer enter the Laplacian.
  Graphs without self-loops under `'sym'` give the same output as before.
- **infoNCELoss.** The gradient skipped the normalization step and was wrong for every
  input (errors of 0.6 to 3.5 on a small case); with `reduction: 'none'` there was no
  gradient at all. Both are fixed. The loss value itself is unchanged.
- **KarateClub.** Member 8 was labelled with the wrong club. Labels now match the
  published split (17 and 17).
- **LazyTensor.** `add(2)`, `mul(2)`, `sub(2)` and `div(2)` threw a shape error.
- **MemoryPool.** A pool's clean-up timer kept a Node.js process from exiting.

### Said more plainly

- **`CoraDataset`, `CiteseerDataset` and `PubMedDataset` are synthetic.** They always
  were: `load()` generates a random graph of similar size and never loaded the real data.
  The documentation now says so and the result carries `info.synthetic === true`.
- `KarateClub.load(n)` with `n` other than 34 builds features from the labels; this is
  documented as unsuitable for measuring accuracy.
- The README has a status table: which layers run, which train, and which are tested by
  value. Wording is "one of the first", not "the first".
- A plain-language page that shows what the library does in pictures is now the front
  page of the demo site (`examples/index.html`); the technical demos are at `demos.html`.

### Added (experimental, not tested)

These were written for 0.6.0 but were not in the published 0.6.0 build. They are
exported in 0.7.0 so the work is available, and are marked experimental in the README:

- Layers: `GraphConv` (relational GCN) and `TAGConv` (both with forward value tests);
  `HeteroConv`, `HeteroLinear`, `RGCNConv`; `TGAT`, `TGNMemory`, `TGN`; `HGNNConv`,
  `HyperGCN`, `AllSetConv`, `UniGNNConv` (no tests).
- Graph types and tools: `HeteroGraphData`, `TemporalGraphData`, `HypergraphData`, graph
  generators (`erdosRenyi`, `barabasiAlbert`, ...), `NeighborSampler`, `MiniBatchLoader`,
  `ClusterSampler`, `GraphCompressor`, `StreamingInference`, `LazyTensor`, `MemoryPool`.
- Utilities: transfer-learning helpers (`freeze()` on modules, `prepareForTransfer`,
  `Adapter`, ...), `PyGLoader` and related functions.
- Losses: `contrastiveLoss`, `tripletMarginLoss`, `infoNCELoss` (tested).

Known gaps: `StreamingInference` passes only node features to the model, so it cannot
run graph layers; `FeatureExtractor` captures nothing; `loadFromONNX` is a heuristic byte
scan, not an ONNX parser.

### Compatibility

- No export was removed. `Trainer`'s private `_copyGradients` and `_gatherRows` are gone;
  they were never part of the API.
- `DatasetInfo` has a new required field, `synthetic`. Code that builds a `DatasetInfo`
  object by hand in TypeScript needs to add it; code that only reads one is unaffected.
- The abstract `Module.forward` is now typed `(...args: any[]) => any` so that layers
  with other inputs (heterogeneous, temporal, hypergraph) can extend `Module`. Existing
  code compiles as before.
- The unused `onnxruntime-web` dependency was removed. Installing `browser-gnn` no longer
  downloads it. If your own code imports `onnxruntime-web`, add it to your own
  dependencies.

## 0.6.0 (2025-12-08, reconstructed)

Published to npm without a matching commit; this entry is reconstructed from the
published package and the working folder it was built from.

- Added `ChebConv`, `EdgeConv`, `TopKPool` and `GlobalPool` (forward pass only).
- Added `KarateClub` and the synthetic `CoraDataset`, `CiteseerDataset`, `PubMedDataset`
  generators, and the `Planetoid` base class.
- 88 exports. No tests were added for the new code.
- Still present from 0.5.1: the `Trainer` did not train, the GAT softmax constant, and
  the self-loop bug. Use 0.7.0.

## 0.5.1 and earlier

See the git history. 0.5.0 added `GINConv`, the Model Zoo and serialization.
