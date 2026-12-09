# What Makes BrowserGNN Novel?

> **Status note, 2026-12-09.** This is an early planning document. The education ideas below are proposals, not results. One of them has since been tested: in a pre-registered experiment, graph models using prerequisite links did **not** estimate what a learner knows better than an item-response model, on simulated learners or on the Junyi Academy Math Practicing Log (Chang, Hsu and Chen, EDM 2015; non-commercial research evaluation only; [citation and terms](./experiments/links-matter/README.md#real-data-source-citation-and-terms)). See [What we tested and found](./README.md#what-we-tested-and-found). What the library does deliver is graph neural network layers that run and train in the browser.

## 1. Technical Novelty

| Aspect | Current State | Your Contribution |
|--------|---------------|-------------------|
| Browser GNN libraries | Few exist (TF.js has had an open request since 2022) | One of the first general-purpose browser GNN libraries |
| GNN inference runtime | Server-side only (PyG, DGL) | Client-side WebGPU/WASM execution |
| Educational knowledge tracing | Cloud-based, data leaves device | Fully private, edge-based |
| GNN + Edge AI | Unexplored intersection | Novel architecture pattern |

## 2. Research Gaps Addressed

### Gap 1: No Democratized Browser GNN Toolkit

Transformers.js democratized LLMs in browser. We know of no widely used equivalent for graph learning.

### Gap 2: Privacy-Preserving Educational AI

Current adaptive learning systems (Knewton, ALEKS, Khan Academy) require sending student data to servers. FERPA/COPPA compliance is complex. Keeping the data on the device removes the need to send it.

### Gap 3: Interpretable AI for Learning

Most educational AI is a black box. A proposal, not yet tested: attention weights might help show students why a recommendation was made. Attention weights are not a verified explanation.

### Gap 4: Edge AI for Resource-Constrained Environments

Schools with poor connectivity, developing regions, offline scenarios — all underserved by cloud-dependent educational AI.

## 3. Theoretical Contributions

Untested ideas that could be formalized:

- **Edge Knowledge Tracing (EKT)**: A new paradigm for privacy-preserving student modeling
- **Productive Struggle Zone Detection**: GNN-based identification of optimal challenge levels
- **Prerequisite Graph Attention**: Using attention weights to describe learning dependencies (in our test, GAT with prerequisite links was worse than GAT without them)

---

## Comprehensive Use Cases

### Educational (Primary Focus)

| Use Case | Description | Status |
|----------|-------------|--------|
| Adaptive Learning Paths | Personalized next-concept recommendations | Proposal, untested |
| Knowledge Tracing | Estimate student mastery | Tested: no gain from prerequisite links over an item-response model |
| Productive Struggle Detection | Identify optimal challenge zone | Proposal, untested |
| Misconception Detection | Find gaps in understanding | Proposal, untested |
| Peer Matching | Connect students for collaboration | Proposal, untested |
| Curriculum Analytics | Identify problematic concept sequences | Proposal, untested |
| Intelligent Tutoring | Context-aware hints and scaffolding | Proposal, untested. A graph model was not shown to know what a student knows better than a simple model |

### Beyond Education

| Domain | Use Case | Why Browser GNN? |
|--------|----------|------------------|
| Healthcare | Patient symptom reasoning | HIPAA compliance, data stays local |
| Finance | Client-side fraud detection | Real-time, no server latency |
| Chemistry | Molecule property prediction | Interactive visualization tools |
| Social | Privacy-preserving recommendations | User graph never uploaded |
| IoT | Device network anomaly detection | Edge deployment, no cloud dependency |
| Gaming | NPC behavior on social graphs | Real-time in-game inference |
| Research Tools | Citation network analysis | Academics exploring their own data |
