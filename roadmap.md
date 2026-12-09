# BrowserGNN Roadmap

A detailed roadmap for BrowserGNN - One of the First Browser-Based Graph Neural Network Libraries.

---

## Vision

BrowserGNN aims to become the **"PyTorch Geometric for the browser"** - enabling developers to build privacy-preserving, client-side graph AI applications without server infrastructure.

### The Gap We're Filling

| Library | Platform | GNN Support |
|---------|----------|-------------|
| PyTorch Geometric | Python/CUDA | ✅ Excellent |
| DGL | Python/CUDA | ✅ Excellent |
| TensorFlow.js | Browser | ❌ None (open feature request since 2022) |
| Transformers.js | Browser | ❌ No GNN models |
| ONNX Runtime Web | Browser | ⚠️ Can run exported models, no native GNN ops |
| **BrowserGNN** | **Browser** | **✅ GCN, GAT, GraphSAGE, GIN, EdgeConv, ChebConv** |

---

## Current Status: Phase 4 Complete ✅

**Version:** 0.7.0
**Released:** December 2024

### What's Working Now

#### Phase 1 Foundation ✅
- ✅ Core tensor operations (add, multiply, matmul, transpose)
- ✅ GraphData class with full graph manipulation
- ✅ Sparse matrix operations (COO, CSR formats)
- ✅ **GCNConv** - Graph Convolutional Networks
- ✅ **GATConv** - Graph Attention Networks (multi-head)
- ✅ **SAGEConv** - GraphSAGE (mean/max/sum aggregation)
- ✅ Sequential model container
- ✅ Activation functions (ReLU, Softmax, Sigmoid, etc.)
- ✅ Dropout layer
- ✅ CLI tool (`npx browser-gnn`)
- ✅ Interactive demos (Karate Club, benchmarks)
- ✅ Comprehensive test suite (129+ tests)
- ✅ npm package published
- ✅ Live demo deployed

#### Phase 2 Performance ✅
- ✅ **WASM-optimized kernels** with 8x loop unrolling
- ✅ **WASM scatter operations** (scatterAdd, scatterMean, scatterMax)
- ✅ **WASM gather operations** for message passing
- ✅ **WASM matmul** with 4x loop unrolling
- ✅ **WASM ReLU and Add** element-wise operations
- ✅ **WebGPU compute shaders** for async inference
- ✅ All GNN layers (GCN, GAT, SAGE) use WASM-optimized forward()

#### Phase 3 Training ✅
- ✅ **Autograd system** with computational graph tracking
- ✅ **Variable class** with requiresGrad and backward()
- ✅ **Loss functions**: CrossEntropy, MSE, BCE, NLL, L1, SmoothL1
- ✅ **Optimizers**: SGD (momentum, Nesterov), Adam (AMSGrad), Adagrad, RMSprop
- ✅ **LR Schedulers**: Step, Exponential, Cosine Annealing, Reduce on Plateau
- ✅ **Trainer class** with early stopping and callbacks
- ✅ **Live training dashboard** with real-time metrics visualization
- ✅ **Interactive graph visualization** with node tooltips
- ✅ **t-SNE embedding visualization** for learned representations
- ✅ **Prediction visualization** showing correct/incorrect classifications
- ✅ **Training benchmarks** (0.5-1.2ms per epoch for 34-node graphs)

#### Phase 4 Advanced Features ✅
- ✅ **GINConv** - Graph Isomorphism Network layer
- ✅ **EdgeConv** - Dynamic Graph CNN for point clouds
- ✅ **ChebConv** - Chebyshev spectral graph convolution
- ✅ **TopKPool** - Top-k graph pooling layer
- ✅ **GlobalPool** - Global mean/max/sum/attention pooling
- ✅ **Model Zoo** - Education-focused model architectures (untrained; not shown to beat a simple model):
  - StudentMasteryPredictor for knowledge assessment
  - LearningPathRecommender for curriculum sequencing
  - ConceptPrerequisiteMapper for dependency analysis
- ✅ **Model Serialization** - Save/load models to JSON or browser storage
- ✅ **Dataset Loaders**:
  - KarateClub (34 nodes, 2 classes): the real network, bundled
  - Cora-, Citeseer- and PubMed-sized **synthetic** generators (random graphs of similar size; the real datasets are not included)

---

## Phase 2: Performance Optimization ✅

**Target:** Q4 2024
**Status:** Complete

### Goals

Transform BrowserGNN from a working library into a **high-performance** library that can handle real-world graph sizes efficiently.

### Completed Milestones

#### 2.1 WebGPU Compute Shaders ✅
**Status:** Complete

| Task | Status | Description |
|------|--------|-------------|
| WebGPU backend detection | ✅ Done | Detect if WebGPU is available |
| Basic compute pipeline | ✅ Done | Set up WebGPU compute infrastructure |
| Sparse matrix multiply shader | ✅ Done | SpMM kernel for message passing |
| Attention computation shader | ✅ Done | Efficient attention for GAT |
| Aggregation shaders | ✅ Done | Mean/max/sum reduction kernels |
| forwardAsync() API | ✅ Done | GPU-accelerated inference path |

**Result:** WebGPU compute shaders available via `forwardAsync()` for browsers with GPU support

#### 2.2 WASM Optimization ✅
**Status:** Complete

| Task | Status | Description |
|------|--------|-------------|
| Loop-unrolled matrix ops | ✅ Done | 4x unrolling for matmul |
| Scatter operations | ✅ Done | 8x unrolled scatterAdd/Mean/Max |
| Gather operations | ✅ Done | Optimized message gathering |
| Element-wise ops | ✅ Done | WASM-accelerated ReLU, Add |
| forward() integration | ✅ Done | All layers use WASM by default |

**Result:** All forward() calls now use WASM-optimized kernels automatically

#### 2.3 Memory Optimization
**Status:** ⏳ Deferred to Phase 5

| Task | Status | Description |
|------|--------|-------------|
| Lazy evaluation | ⏳ Planned | Defer computation until needed |
| Memory pooling | ⏳ Planned | Reuse tensor buffers |
| Streaming inference | ⏳ Planned | Process large graphs in chunks |
| Graph compression | ⏳ Planned | Efficient storage for large graphs |

*Note: Memory optimizations moved to Phase 5 as WASM integration provides sufficient performance gains for current use cases.*

### Phase 2 Success Criteria

- [x] WASM-optimized forward() for all layers
- [x] WebGPU backend functional in Chrome/Edge
- [x] WASM fallback provides significant speedup over pure JS
- [ ] Handle 50K+ node graphs without OOM (moved to Phase 5)

---

## Phase 3: Training Support ✅

**Target:** Q4 2024
**Status:** Complete (v0.4.0)

### Goals

Enable **training and fine-tuning** of GNN models directly in the browser, completing the ML lifecycle without requiring Python.

### Completed Milestones

#### 3.1 Automatic Differentiation ✅
**Status:** Complete

| Task | Status | Description |
|------|--------|-------------|
| Computation graph recording | ✅ Done | Track operations for backprop |
| Tensor gradient tracking | ✅ Done | Variable class with requiresGrad |
| Backward pass implementation | ✅ Done | Reverse-mode autodiff |
| Gradient computation | ✅ Done | Per-operation gradient calculation |

#### 3.2 Optimizers ✅
**Status:** Complete

| Task | Status | Description |
|------|--------|-------------|
| SGD optimizer | ✅ Done | With momentum and Nesterov support |
| Adam optimizer | ✅ Done | With AMSGrad variant |
| Adagrad optimizer | ✅ Done | Adaptive learning per-parameter |
| RMSprop optimizer | ✅ Done | Root mean square propagation |
| Learning rate schedulers | ✅ Done | Step, Exponential, Cosine Annealing, Reduce on Plateau |

#### 3.3 Loss Functions ✅
**Status:** Complete

| Task | Status | Description |
|------|--------|-------------|
| Cross-entropy loss | ✅ Done | For node classification |
| MSE loss | ✅ Done | For regression tasks |
| BCE loss | ✅ Done | Binary cross-entropy |
| NLL loss | ✅ Done | Negative log-likelihood |
| L1 loss | ✅ Done | Mean absolute error |
| Smooth L1 loss | ✅ Done | Huber loss variant |
| Contrastive loss | ⏳ Phase 5 | For self-supervised learning |

#### 3.4 Training Utilities ✅
**Status:** Complete

| Task | Status | Description |
|------|--------|-------------|
| Trainer class | ✅ Done | Full training loop management |
| Early stopping | ✅ Done | With configurable patience |
| Callbacks | ✅ Done | onEpochEnd, onTrainEnd hooks |
| Training dashboard | ✅ Done | Real-time metrics visualization |
| Graph visualization | ✅ Done | Interactive with node tooltips |
| Embedding visualization | ✅ Done | t-SNE projection of learned features |
| Prediction visualization | ✅ Done | Correct/incorrect classification display |
| Mini-batch training | ⏳ Phase 5 | Handle large graphs |
| Neighbor sampling | ⏳ Phase 5 | GraphSAGE-style sampling |

#### 3.5 Fine-Tuning Pre-trained Models
**Status:** ⏳ Deferred to Phase 5

| Task | Status | Description |
|------|--------|-------------|
| Weight loading from PyG | ⏳ Phase 5 | Import pre-trained PyTorch Geometric weights |
| Frozen layer support | ⏳ Phase 5 | Freeze backbone, train classifier head |
| Transfer learning API | ⏳ Phase 5 | Simple API for domain adaptation |

### Phase 3 Success Criteria

- [x] Train a 2-layer GCN on Karate Club dataset in browser
- [x] Training time ~0.5-1.2ms per epoch (34-node graph)
- [x] Interactive training dashboard with real-time visualization
- [x] Full training example in documentation
- [ ] Train on larger datasets (Cora, PubMed) - Phase 5

---

## Phase 4: Advanced Features ✅

**Target:** Q4 2024
**Status:** Complete (v0.6.0)

### 4.1 Additional Layer Types

| Layer | Paper | Status |
|-------|-------|--------|
| GINConv | Graph Isomorphism Network (Xu et al. 2019) | ✅ Done |
| EdgeConv | Dynamic Graph CNN (Wang et al. 2019) | ✅ Done |
| ChebConv | Chebyshev spectral convolution (Defferrard et al. 2016) | ✅ Done |
| GraphConv | Relational GCN | ✅ Forward pass, tested by value (0.7.0) |
| TAGConv | Topology Adaptive GCN | ✅ Forward pass, tested by value (0.7.0) |

### 4.2 Graph Operations

| Feature | Status | Description |
|---------|--------|-------------|
| TopKPool | ✅ Done | Top-k graph pooling layer |
| GlobalPool | ✅ Done | Mean/max/sum/attention pooling |
| Heterogeneous graphs | ⏳ Phase 5 | Multiple node/edge types |
| Temporal graphs | ⏳ Phase 5 | Time-evolving graphs |
| Hypergraphs | ⏳ Phase 5 | Hyperedge support |
| Graph generation | ⏳ Phase 5 | Generate new graphs |

### 4.3 Dataset Loaders

| Dataset | Nodes | Classes | Status |
|---------|-------|---------|--------|
| Cora | 2,708 | 7 | Synthetic generator only; real data planned |
| Citeseer | 3,327 | 6 | Synthetic generator only; real data planned |
| PubMed | 19,717 | 3 | Synthetic generator only; real data planned |
| KarateClub | 34 | 2 | ✅ Real data, bundled |

### 4.4 Model Zoo

| Model | Task | Status |
|-------|------|--------|
| **StudentMasteryPredictor** | **Knowledge assessment** | ✅ Done |
| **LearningPathRecommender** | **Curriculum sequencing** | ✅ Done |
| **ConceptPrerequisiteMapper** | **Dependency analysis** | ✅ Done |
| Molecule classifier | Drug discovery | ⏳ Phase 5 |
| Knowledge graph embedder | Link prediction | ⏳ Phase 5 |
| Social network analyzer | Community detection | ⏳ Phase 5 |

### 4.5 Import/Export

| Format | Direction | Status |
|--------|-----------|--------|
| **BrowserGNN JSON** | Export/Import | ✅ Done |
| **Browser Storage** | Export/Import | ✅ Done |
| ONNX | Import | ⏳ Planned |
| PyTorch Geometric | Import | ⏳ Planned |
| TensorFlow GNN | Import | ⏳ Planned |

---

## Phase 5: Educational AI Platform 📋

**Target:** 2026+
**Status:** Vision

### Integration with LearningScience.ai

BrowserGNN is designed to power the next generation of **privacy-preserving educational AI**.

### Educational Use Cases

#### Knowledge Tracing with GNNs

**Tested 2026-12-09: no gain.** In a pre-registered experiment, graph models using prerequisite links did not estimate unanswered skills better than an item-response model (the learner's overall level plus each skill's difficulty), on simulated learners or on the Junyi Academy Math Practicing Log (Chang, Hsu and Chen, EDM 2015; non-commercial research evaluation only; [citation and terms](./experiments/links-matter/README.md#real-data-source-citation-and-terms)). See [What we tested and found](./README.md#what-we-tested-and-found) and [`experiments/links-matter/`](./experiments/links-matter/). The diagram below is the original vision and is kept for the record; it is not a claim that this works.

```
┌─────────────────────────────────────────────────────────┐
│  BROWSER (continuous, private)                          │
│  ┌─────────────────────────────────────────────────┐   │
│  │  Dynamic Graph Updates                           │   │
│  │  - Student node (their current knowledge state)  │   │
│  │  - Mastery edges (student → concepts)            │   │
│  │  - Interaction history                           │   │
│  │  - Struggle patterns                             │   │
│  └─────────────────────────────────────────────────┘   │
│                         │                               │
│                         ▼                               │
│  ┌─────────────────────────────────────────────────┐   │
│  │  GNN Inference (WebGPU/WASM)                     │   │
│  │  - Next concept recommendation                   │   │
│  │  - Prerequisite gap detection                    │   │
│  │  - Productive struggle optimization              │   │
│  └─────────────────────────────────────────────────┘   │
│                                                         │
│  ★ All student data stays on device ★                  │
└─────────────────────────────────────────────────────────┘
```

#### Planned Educational Models

| Model | Purpose | Status |
|-------|---------|--------|
| KnowledgeTracerGNN | Estimate concept mastery | Tested: no gain over an item-response model. On hold unless real data shows nearly independent skill strands |
| ProductiveStruggleDetector | Identify optimal challenge zone | ⏳ Research |
| PrerequisiteGapFinder | Find missing foundational knowledge | ⏳ Research |
| PeerLearningMatcher | Privacy-preserving collaboration | ⏳ Research |

#### Privacy Guarantees for Education

| Data | Location | Shared? |
|------|----------|---------|
| Curriculum structure | Server → Client | ✅ Public |
| Pre-trained model | Server → Client | ✅ Public |
| Student interactions | Client only | ❌ Never |
| Mastery levels | Client only | ❌ Never |
| Struggle patterns | Client only | ❌ Never |
| Recommendations | Client only | ❌ Never |

---

## Contribution Opportunities

### Good First Issues

- [ ] Add more activation functions (GELU, Mish)
- [ ] Improve documentation examples
- [x] Add graph visualization utilities
- [ ] Write more comprehensive tests

### Medium Difficulty

- [x] Implement GINConv layer
- [x] Add graph pooling operations (TopKPool, GlobalPool)
- [x] Create model serialization
- [x] Add Cora/PubMed/Citeseer dataset loaders
- [ ] Implement heterogeneous graph support
- [ ] Add mini-batch training for large graphs

### Advanced

- [x] WebGPU compute shader implementation
- [x] Automatic differentiation system
- [ ] ONNX model import
- [ ] Pre-trained model weights from PyTorch Geometric

---

## Timeline Summary

```
2024 Q4  ████████████████████████████ Phase 1: Core Library ✅
         [COMPLETE] GCN, GAT, SAGE, demos, npm

2024 Q4  ████████████████████████████ Phase 2: Performance ✅
         [COMPLETE] WebGPU, WASM optimization

2024 Q4  ████████████████████████████ Phase 3: Training ✅
         [COMPLETE] Autograd, optimizers, training dashboard

2024 Q4  ████████████████████████████ Phase 4: Advanced Features ✅
         [COMPLETE] GIN, EdgeConv, ChebConv, TopKPool, datasets, Model Zoo, serialization

2025 Q1  ░░░░░░░░░░░░░░░░░░░░░░░░░░░░ Phase 5: Educational AI
         [PLANNED] LearningScience.ai integration (knowledge tracing with links: tested 2026-12, no gain)

2025+    ░░░░░░░░░░░░░░░░░░░░░░░░░░░░ Phase 5: Extended Features
         [VISION] Heterogeneous graphs, ONNX import, more model zoo
```

---

## How to Track Progress

- **GitHub Issues**: Tagged with milestone labels
- **GitHub Projects**: Kanban board for each phase
- **Changelog**: Updated with each release
- **This Document**: Updated monthly

---

## Get Involved

We welcome contributions! See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

- **Discord**: Coming soon
- **GitHub Discussions**: For questions and ideas
- **Issues**: For bugs and feature requests

---

*Last updated: December 7, 2024*
