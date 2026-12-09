# BrowserGNN API Reference

## Version 0.7.0 by Dr. Lee

One of the first comprehensive Graph Neural Network libraries for the browser.

> **Read this first.** This reference was written alongside the 0.6.0 work and has not been checked line by line against the code. Several of the demo pages written at the same time called functions with argument names the library does not have. Where this document and the TypeScript definitions (`dist/index.d.ts`) disagree, the definitions are right. For what is tested and what is experimental, see the status table in the [README](../README.md#supported-layers). `CoraDataset`, `CiteseerDataset` and `PubMedDataset` generate synthetic graphs; they do not load the real datasets.

---

## Table of Contents

1. [Installation](#installation)
2. [Quick Start](#quick-start)
3. [Core Data Structures](#core-data-structures)
4. [GNN Layers](#gnn-layers)
5. [Neural Network Primitives](#neural-network-primitives)
6. [Training & Optimization](#training--optimization)
7. [Graph Generation](#graph-generation)
8. [Advanced Features](#advanced-features)
9. [Datasets](#datasets)
10. [Utilities](#utilities)

---

## Installation

```bash
npm install browser-gnn
```

```typescript
import {
  GraphData,
  GCNConv,
  GATConv,
  SAGEConv,
  Tensor,
  Variable,
  Adam,
  crossEntropyLoss
} from 'browser-gnn';
```

---

## Quick Start

```typescript
import { GraphData, GCNConv, Sequential, ReLU, Linear, Variable, crossEntropyLoss, Adam } from 'browser-gnn';

// Create a simple graph
const graph = new GraphData({
  numNodes: 4,
  numFeatures: 3,
  x: new Float32Array([
    1, 0, 0,  // Node 0
    0, 1, 0,  // Node 1
    0, 0, 1,  // Node 2
    1, 1, 0,  // Node 3
  ]),
  edgeIndex: new Uint32Array([0, 1, 2, 3, 1, 2, 3, 0]),
  numEdges: 4,
});

// Build a GNN model
const gcn1 = new GCNConv({ inChannels: 3, outChannels: 16 });
const gcn2 = new GCNConv({ inChannels: 16, outChannels: 2 });
const relu = new ReLU();

// Forward pass
let h = gcn1.forward(graph.x, graph.edgeIndex);
h = relu.forward(h);
h = gcn2.forward(h, graph.edgeIndex);

console.log('Output shape:', h.shape); // [4, 2]
```

---

## Core Data Structures

### Tensor

The fundamental data structure for numerical operations.

```typescript
import { Tensor, concat, stack } from 'browser-gnn';

// Create a tensor
const tensor = new Tensor(
  new Float32Array([1, 2, 3, 4, 5, 6]),
  [2, 3]  // shape: 2 rows, 3 columns
);

// Properties
tensor.shape;     // [2, 3]
tensor.data;      // Float32Array
tensor.size;      // 6

// Operations
tensor.add(otherTensor);      // Element-wise addition
tensor.mul(otherTensor);      // Element-wise multiplication
tensor.matmul(otherTensor);   // Matrix multiplication
tensor.transpose();           // Transpose
tensor.reshape([3, 2]);       // Reshape
tensor.slice([0, 0], [1, 2]); // Slice

// Static methods
concat([tensor1, tensor2], 0);  // Concatenate along axis
stack([tensor1, tensor2], 0);   // Stack tensors
```

### GraphData

Represents a graph with node features and edges.

```typescript
import { GraphData, batchGraphs, fromEdgeList, randomGraph } from 'browser-gnn';

// Create from config
const graph = new GraphData({
  numNodes: 100,
  numFeatures: 16,
  x: new Float32Array(100 * 16),          // Node features [N, F]
  edgeIndex: new Uint32Array([...]),       // Edge index [2*E]
  numEdges: 200,
  y: new Float32Array([0, 1, 0, ...]),    // Optional labels
  edgeAttr: new Float32Array([...]),       // Optional edge attributes
  numEdgeFeatures: 4,
});

// Properties
graph.x;          // Node features tensor [N, F]
graph.edgeIndex;  // Edge index tensor [2, E]
graph.numNodes;   // Number of nodes
graph.numEdges;   // Number of edges
graph.y;          // Labels (if provided)

// Utility functions
const graph2 = fromEdgeList([[0, 1], [1, 2], [2, 0]], 3);
const random = randomGraph(100, 0.1, 16);  // 100 nodes, 10% edge prob, 16 features
const batched = batchGraphs([graph1, graph2, graph3]);
```

### Sparse Matrices

COO and CSR sparse matrix formats for efficient graph operations.

```typescript
import { SparseCOO, SparseCSR, computeGCNNorm } from 'browser-gnn';

// COO format
const coo = new SparseCOO(
  [0, 0, 1, 1, 2],  // row indices
  [0, 1, 0, 2, 1],  // col indices
  [1, 2, 3, 4, 5],  // values
  [3, 3]            // shape
);

// Convert to CSR
const csr = coo.toCSR();

// Sparse-dense multiplication
const result = csr.spmm(denseMatrix);

// GCN normalization (D^{-1/2} A D^{-1/2})
const normalizedAdj = computeGCNNorm(edgeIndex, numNodes);
```

---

## GNN Layers

### GCNConv (Graph Convolutional Network)

Based on "Semi-Supervised Classification with Graph Convolutional Networks" (Kipf & Welling, 2017).

```typescript
import { GCNConv, type GCNConvConfig } from 'browser-gnn';

const config: GCNConvConfig = {
  inChannels: 64,      // Input feature dimension
  outChannels: 32,     // Output feature dimension
  bias: true,          // Use bias (default: true)
  normalize: true,     // Apply symmetric normalization (default: true)
};

const gcn = new GCNConv(config);
const output = gcn.forward(x, edgeIndex);  // [N, outChannels]
```

### GATConv (Graph Attention Network)

Based on "Graph Attention Networks" (Veličković et al., 2018).

```typescript
import { GATConv, type GATConvConfig } from 'browser-gnn';

const config: GATConvConfig = {
  inChannels: 64,
  outChannels: 32,
  heads: 8,              // Number of attention heads (default: 1)
  concat: true,          // Concatenate heads (default: true)
  dropout: 0.6,          // Dropout rate (default: 0.0)
  negativeSlope: 0.2,    // LeakyReLU slope (default: 0.2)
  bias: true,
};

const gat = new GATConv(config);
// Output: [N, heads * outChannels] if concat=true, else [N, outChannels]
const output = gat.forward(x, edgeIndex);
```

### SAGEConv (GraphSAGE)

Based on "Inductive Representation Learning on Large Graphs" (Hamilton et al., 2017).

```typescript
import { SAGEConv, type SAGEConvConfig, type SAGEAggregator } from 'browser-gnn';

const config: SAGEConvConfig = {
  inChannels: 64,
  outChannels: 32,
  aggregator: 'mean',    // 'mean' | 'max' | 'lstm' | 'gcn'
  normalize: true,       // L2 normalize output (default: false)
  bias: true,
};

const sage = new SAGEConv(config);
const output = sage.forward(x, edgeIndex);
```

### GINConv (Graph Isomorphism Network)

Based on "How Powerful are Graph Neural Networks?" (Xu et al., 2019).

```typescript
import { GINConv, type GINConvConfig, Sequential, Linear, ReLU } from 'browser-gnn';

const mlp = new Sequential([
  new Linear({ inFeatures: 64, outFeatures: 64 }),
  new ReLU(),
  new Linear({ inFeatures: 64, outFeatures: 32 }),
]);

const config: GINConvConfig = {
  nn: mlp,
  eps: 0.0,              // Learnable epsilon (default: 0.0)
  trainEps: true,        // Train epsilon (default: false)
};

const gin = new GINConv(config);
const output = gin.forward(x, edgeIndex);
```

### EdgeConv (Dynamic Graph CNN)

Based on "Dynamic Graph CNN for Learning on Point Clouds" (Wang et al., 2019).

```typescript
import { EdgeConv, type EdgeConvConfig, Sequential, Linear, ReLU } from 'browser-gnn';

const mlp = new Sequential([
  new Linear({ inFeatures: 128, outFeatures: 64 }),  // 2x input for concat
  new ReLU(),
  new Linear({ inFeatures: 64, outFeatures: 32 }),
]);

const config: EdgeConvConfig = {
  nn: mlp,
  aggr: 'max',           // 'max' | 'mean' | 'sum'
};

const edge = new EdgeConv(config);
const output = edge.forward(x, edgeIndex);
```

### ChebConv (Chebyshev Spectral Conv)

Based on "Convolutional Neural Networks on Graphs with Fast Localized Spectral Filtering".

```typescript
import { ChebConv, type ChebConvConfig } from 'browser-gnn';

const config: ChebConvConfig = {
  inChannels: 64,
  outChannels: 32,
  K: 3,                  // Chebyshev filter order
  bias: true,
};

const cheb = new ChebConv(config);
const output = cheb.forward(x, edgeIndex);
```

### GraphConv (Relational GCN)

General graph convolution with configurable aggregation.

```typescript
import { GraphConv, type GraphConvConfig } from 'browser-gnn';

const config: GraphConvConfig = {
  inChannels: 64,
  outChannels: 32,
  aggr: 'add',           // 'add' | 'mean' | 'max'
  bias: true,
};

const conv = new GraphConv(config);
const output = conv.forward(x, edgeIndex);
```

### TAGConv (Topology Adaptive GCN)

Based on "Topology Adaptive Graph Convolutional Networks".

```typescript
import { TAGConv, type TAGConvConfig } from 'browser-gnn';

const config: TAGConvConfig = {
  inChannels: 64,
  outChannels: 32,
  K: 3,                  // Number of hops
  bias: true,
};

const tag = new TAGConv(config);
const output = tag.forward(x, edgeIndex);
```

### TopKPool (Top-K Pooling)

Graph pooling layer that selects top-k nodes.

```typescript
import { TopKPool, type TopKPoolConfig, type PoolingResult } from 'browser-gnn';

const config: TopKPoolConfig = {
  inChannels: 64,
  ratio: 0.5,            // Keep 50% of nodes
  minScore: null,        // Optional minimum score threshold
};

const pool = new TopKPool(config);
const result: PoolingResult = pool.forward(x, edgeIndex);
// result.x: Pooled node features
// result.edgeIndex: New edge index
// result.perm: Node permutation indices
// result.score: Node scores
```

### GlobalPool

Global graph-level pooling operations.

```typescript
import { GlobalPool } from 'browser-gnn';

const pool = new GlobalPool('mean');  // 'mean' | 'max' | 'sum'
const graphEmbedding = pool.forward(x, batch);  // [numGraphs, features]
```

---

## Heterogeneous Graph Layers

### HeteroConv

Heterogeneous graph convolution for multi-relational graphs.

```typescript
import { HeteroConv, type HeteroConvConfig, GCNConv, GATConv, HeteroGraphData } from 'browser-gnn';

// Create hetero graph
const heteroGraph = new HeteroGraphData({
  nodeTypes: ['user', 'item'],
  edgeTypes: [['user', 'rates', 'item'], ['item', 'rated_by', 'user']],
});

// Define convolutions for each edge type
const config: HeteroConvConfig = {
  convs: {
    'user__rates__item': new GCNConv({ inChannels: 64, outChannels: 32 }),
    'item__rated_by__user': new GATConv({ inChannels: 64, outChannels: 32 }),
  },
  aggr: 'sum',           // 'sum' | 'mean' | 'max'
};

const heteroConv = new HeteroConv(config);
```

### RGCNConv (Relational GCN)

Based on "Modeling Relational Data with Graph Convolutional Networks".

```typescript
import { RGCNConv, type RGCNConfig } from 'browser-gnn';

const config: RGCNConfig = {
  inChannels: 64,
  outChannels: 32,
  numRelations: 5,       // Number of edge types
  numBases: 4,           // Basis decomposition (optional)
  bias: true,
};

const rgcn = new RGCNConv(config);
const output = rgcn.forward(x, edgeIndex, edgeType);
```

---

## Temporal Graph Layers

### TGAT (Temporal Graph Attention)

Based on "Inductive Representation Learning on Temporal Graphs".

```typescript
import { TGAT, type TGATConfig } from 'browser-gnn';

const config: TGATConfig = {
  inChannels: 64,
  outChannels: 32,
  heads: 4,
  timeEncodingDim: 16,   // Time encoding dimension
  dropout: 0.1,
};

const tgat = new TGAT(config);
const output = tgat.forward(x, edgeIndex, timestamps);
```

### TGN (Temporal Graph Network)

Complete temporal graph network with memory module.

```typescript
import { TGN, type TGNConfig, TGNMemory, type TGNMemoryConfig } from 'browser-gnn';

// Memory module
const memoryConfig: TGNMemoryConfig = {
  numNodes: 1000,
  memoryDim: 64,
  messageDim: 32,
};
const memory = new TGNMemory(memoryConfig);

// Full TGN
const config: TGNConfig = {
  inChannels: 64,
  hiddenChannels: 128,
  outChannels: 32,
  memory: memory,
  numLayers: 2,
};

const tgn = new TGN(config);
```

---

## Hypergraph Layers

### HGNNConv (Hypergraph Neural Network)

Based on "Hypergraph Neural Networks" (AAAI 2019).

```typescript
import { HGNNConv, type HGNNConvConfig, HypergraphData, createHypergraph } from 'browser-gnn';

// Create hypergraph
const hypergraph = createHypergraph({
  numNodes: 100,
  hyperedges: [
    { nodes: [0, 1, 2] },
    { nodes: [2, 3, 4] },
    { nodes: [1, 4, 5, 6] },
  ],
});

const config: HGNNConvConfig = {
  inChannels: 64,
  outChannels: 32,
  bias: true,
};

const hgnn = new HGNNConv(config);
const output = hgnn.forward(x, hypergraph);
```

### HyperGCN

Based on "HyperGCN" (NeurIPS 2019).

```typescript
import { HyperGCN, type HyperGCNConfig } from 'browser-gnn';

const config: HyperGCNConfig = {
  inChannels: 64,
  outChannels: 32,
  useMediators: true,    // Use mediator nodes
  bias: true,
};

const hyperGCN = new HyperGCN(config);
const output = hyperGCN.forward(x, hypergraph);
```

### AllSetConv

Based on "You are AllSet" (ICLR 2022).

```typescript
import { AllSetConv, type AllSetConfig } from 'browser-gnn';

const config: AllSetConfig = {
  inChannels: 64,
  hiddenChannels: 128,
  outChannels: 32,
  numLayers: 2,
};

const allset = new AllSetConv(config);
const output = allset.forward(x, hypergraph);
```

### UniGNNConv

Based on "UniGNN" (IJCAI 2021).

```typescript
import { UniGNNConv, type UniGNNConfig } from 'browser-gnn';

const config: UniGNNConfig = {
  inChannels: 64,
  outChannels: 32,
  useAttention: true,
  heads: 4,
};

const unignn = new UniGNNConv(config);
const output = unignn.forward(x, hypergraph);
```

---

## Neural Network Primitives

### Linear Layer

```typescript
import { Linear, type LinearConfig } from 'browser-gnn';

const linear = new Linear({
  inFeatures: 64,
  outFeatures: 32,
  bias: true,
});

const output = linear.forward(input);
```

### Activation Functions

```typescript
import { ReLU, LeakyReLU, ELU, Sigmoid, Tanh, Softmax, LogSoftmax, GELU, SiLU, PReLU } from 'browser-gnn';

const relu = new ReLU();
const leaky = new LeakyReLU(0.01);
const elu = new ELU(1.0);
const sigmoid = new Sigmoid();
const tanh = new Tanh();
const softmax = new Softmax(1);      // dim=1
const logSoftmax = new LogSoftmax(1);
const gelu = new GELU();
const silu = new SiLU();
const prelu = new PReLU(0.25);
```

### Dropout

```typescript
import { Dropout } from 'browser-gnn';

const dropout = new Dropout(0.5);
dropout.train();   // Enable dropout
dropout.eval();    // Disable dropout
const output = dropout.forward(input);
```

### Sequential Container

```typescript
import { Sequential, Linear, ReLU, Dropout } from 'browser-gnn';

const model = new Sequential([
  new Linear({ inFeatures: 64, outFeatures: 128 }),
  new ReLU(),
  new Dropout(0.5),
  new Linear({ inFeatures: 128, outFeatures: 32 }),
]);

const output = model.forward(input);
```

---

## Training & Optimization

### Variable (Autograd)

Tensor with gradient tracking for backpropagation.

```typescript
import { Variable } from 'browser-gnn';

const x = new Variable(tensor, true);  // requiresGrad=true
const y = x.add(anotherVariable);
const loss = y.sum();

loss.backward();  // Compute gradients
console.log(x.grad);  // Gradient tensor
x.zeroGrad();     // Reset gradients
```

### Loss Functions

```typescript
import {
  crossEntropyLoss,
  mseLoss,
  binaryCrossEntropyLoss,
  nllLoss,
  l1Loss,
  smoothL1Loss,
  contrastiveLoss,
  tripletMarginLoss,
  infoNCELoss
} from 'browser-gnn';

// Cross-entropy (for classification)
const loss = crossEntropyLoss(predictions, labels);

// Mean squared error (for regression)
const loss = mseLoss(predictions, targets);

// Binary cross-entropy
const loss = binaryCrossEntropyLoss(predictions, binaryLabels);

// Negative log-likelihood
const loss = nllLoss(logProbabilities, labels);

// L1 loss
const loss = l1Loss(predictions, targets);

// Smooth L1 loss
const loss = smoothL1Loss(predictions, targets);

// Contrastive loss (for similarity learning)
const loss = contrastiveLoss(embedding1, embedding2, labels, margin);

// Triplet margin loss
const loss = tripletMarginLoss(anchor, positive, negative, margin);

// InfoNCE loss (for contrastive learning)
const loss = infoNCELoss(query, positiveKey, negativeKeys, temperature);
```

### Optimizers

```typescript
import { SGD, Adam, Adagrad, RMSprop } from 'browser-gnn';

// SGD with momentum
const sgd = new SGD(model.parameters(), {
  lr: 0.01,
  momentum: 0.9,
  weightDecay: 1e-4,
});

// Adam
const adam = new Adam(model.parameters(), {
  lr: 0.001,
  betas: [0.9, 0.999],
  eps: 1e-8,
  weightDecay: 1e-4,
});

// Adagrad
const adagrad = new Adagrad(model.parameters(), {
  lr: 0.01,
  eps: 1e-10,
});

// RMSprop
const rmsprop = new RMSprop(model.parameters(), {
  lr: 0.01,
  alpha: 0.99,
  eps: 1e-8,
});

// Training step
optimizer.zeroGrad();
const output = model.forward(input);
const loss = crossEntropyLoss(output, labels);
loss.backward();
optimizer.step();
```

### Learning Rate Schedulers

```typescript
import { StepLR, ExponentialLR, CosineAnnealingLR } from 'browser-gnn';

// Step decay
const stepLR = new StepLR(optimizer, {
  stepSize: 30,
  gamma: 0.1,
});

// Exponential decay
const expLR = new ExponentialLR(optimizer, {
  gamma: 0.95,
});

// Cosine annealing
const cosineLR = new CosineAnnealingLR(optimizer, {
  T_max: 100,
  eta_min: 1e-6,
});

// After each epoch
scheduler.step();
```

### Trainer

High-level training interface.

```typescript
import { Trainer, type TrainerConfig, type TrainingMetrics } from 'browser-gnn';

const config: TrainerConfig = {
  model: myModel,
  optimizer: adam,
  lossFunction: crossEntropyLoss,
  metrics: ['accuracy', 'f1'],
  epochs: 100,
  validationSplit: 0.1,
  patience: 10,          // Early stopping patience
  verbose: true,
};

const trainer = new Trainer(config);
const metrics: TrainingMetrics = await trainer.fit(trainData, trainLabels);
```

---

## Graph Generation

### Random Graph Models

```typescript
import {
  erdosRenyi,
  barabasiAlbert,
  wattsStrogatz,
  stochasticBlockModel,
  latticeGraph,
  treeGraph,
  completeGraph,
  cycleGraph,
  bipartiteGraph,
  GraphGenerator
} from 'browser-gnn';

// Erdős–Rényi random graph
const er = erdosRenyi({
  numNodes: 100,
  p: 0.1,                // Edge probability
  // or m: 200,          // Exact number of edges
  directed: false,
  featureDim: 16,
  seed: 42,
});

// Barabási–Albert (scale-free)
const ba = barabasiAlbert({
  numNodes: 100,
  m: 3,                  // Edges per new node
  featureDim: 16,
});

// Watts-Strogatz (small-world)
const ws = wattsStrogatz({
  numNodes: 100,
  k: 4,                  // Neighbors in ring
  p: 0.1,                // Rewiring probability
  featureDim: 16,
});

// Stochastic Block Model (communities)
const sbm = stochasticBlockModel({
  blockSizes: [50, 50],
  probMatrix: [
    [0.5, 0.05],
    [0.05, 0.5],
  ],
  featureDim: 16,
});

// Lattice/grid graph
const grid = latticeGraph({
  dims: [10, 10],        // 2D 10x10 grid
  periodic: false,       // Torus topology
  featureDim: 16,
});

// Tree graphs
const path = treeGraph({ numNodes: 50, type: 'path' });
const star = treeGraph({ numNodes: 50, type: 'star' });
const balanced = treeGraph({ numNodes: 50, type: 'balanced', branchingFactor: 3 });
const random = treeGraph({ numNodes: 50, type: 'random' });

// Complete graph
const clique = completeGraph({ numNodes: 10 });

// Cycle graph
const cycle = cycleGraph({ numNodes: 20 });

// Bipartite graph
const bipartite = bipartiteGraph({
  n1: 20,
  n2: 30,
  p: 0.3,
});

// Using GraphGenerator class
const generator = new GraphGenerator(42);  // With seed
const g1 = generator.erdosRenyi({ numNodes: 100, p: 0.1 });
const g2 = generator.barabasiAlbert({ numNodes: 100, m: 3 });
```

---

## Advanced Features

### Heterogeneous Graphs

```typescript
import {
  HeteroGraphData,
  createHeteroGraph,
  createBipartiteGraph,
  mergeHeteroGraphs,
  edgeTypeToStr,
  strToEdgeType
} from 'browser-gnn';

// Create heterogeneous graph
const hetero = createHeteroGraph({
  nodeTypes: {
    user: { numNodes: 100, features: userFeatures },
    item: { numNodes: 500, features: itemFeatures },
  },
  edgeTypes: {
    'user__rates__item': { sources: [...], targets: [...] },
    'user__follows__user': { sources: [...], targets: [...] },
  },
});

// Access data
hetero.getNodeFeatures('user');
hetero.getEdgeIndex('user', 'rates', 'item');
hetero.numNodesDict;   // { user: 100, item: 500 }
```

### Temporal Graphs

```typescript
import {
  TemporalGraphData,
  createTemporalGraph,
  randomTemporalGraph
} from 'browser-gnn';

// Create temporal graph
const temporal = createTemporalGraph({
  numNodes: 100,
  edges: [
    { source: 0, target: 1, timestamp: 1000 },
    { source: 1, target: 2, timestamp: 2000 },
    // ...
  ],
  nodeFeatures: features,
});

// Query temporal neighborhoods
const neighbors = temporal.getTemporalNeighbors(0, {
  startTime: 0,
  endTime: 5000,
  k: 10,
});

// Get snapshot at time
const snapshot = temporal.getSnapshot(3000);
```

### Hypergraphs

```typescript
import {
  HypergraphData,
  createHypergraph,
  randomHypergraph,
  randomKUniformHypergraph
} from 'browser-gnn';

// Create hypergraph
const hypergraph = createHypergraph({
  numNodes: 100,
  hyperedges: [
    { nodes: [0, 1, 2], weight: 1.0 },
    { nodes: [2, 3, 4, 5], weight: 2.0 },
    // ...
  ],
  nodeFeatures: features,
});

// Random hypergraph
const random = randomHypergraph({
  numNodes: 100,
  numHyperedges: 50,
  minHyperedgeSize: 2,
  maxHyperedgeSize: 5,
});

// K-uniform hypergraph (all edges have k nodes)
const uniform = randomKUniformHypergraph({
  numNodes: 100,
  numHyperedges: 50,
  k: 3,
});

// Get incidence matrix
const H = hypergraph.getIncidenceMatrix();

// Convert to regular graph
const cliqueGraph = hypergraph.toCliqueGraph();
const starGraph = hypergraph.toStarGraph();
```

### Mini-batch Training & Sampling

```typescript
import {
  NeighborSampler,
  MiniBatchLoader,
  ClusterSampler,
  subgraphToGraphData
} from 'browser-gnn';

// Neighbor sampling
const sampler = new NeighborSampler({
  numNeighbors: [25, 10],  // Per layer
  replace: false,
});
const subgraph = sampler.sample(graph, [0, 1, 2]);

// Mini-batch loader
const loader = new MiniBatchLoader({
  graph: graph,
  sampler: sampler,
  batchSize: 32,
  shuffle: true,
});

for (const batch of loader) {
  // batch.x, batch.edgeIndex, batch.targetNodes
}

// Cluster-based sampling
const clusterSampler = new ClusterSampler({
  numClusters: 10,
  batchSize: 2,
});
```

### Memory Pool

```typescript
import {
  MemoryPool,
  getGlobalPool,
  resetGlobalPool,
  acquireBuffer,
  releaseBuffer
} from 'browser-gnn';

// Use global memory pool
const buffer = acquireBuffer('float32', 1000);
// ... use buffer ...
releaseBuffer(buffer);

// Create custom pool
const pool = new MemoryPool({
  maxSize: 100 * 1024 * 1024,  // 100MB
  growthFactor: 2,
});

const buf = pool.acquire('float32', 1000);
pool.release(buf);
pool.stats();  // { allocated, available, peakUsage }
```

### Lazy Evaluation

```typescript
import { LazyTensor, lazy, materializeAll } from 'browser-gnn';

// Create lazy tensors
const a = lazy(tensor1);
const b = lazy(tensor2);

// Operations are deferred
const c = a.add(b);
const d = c.mul(a);

// Materialize when needed
const result = d.materialize();

// Or materialize multiple
const [r1, r2] = materializeAll([c, d]);
```

### Streaming Inference

```typescript
import {
  StreamingInference,
  createStreamingInference,
  streamProcess
} from 'browser-gnn';

// Process large graphs in chunks
const stream = createStreamingInference({
  model: myModel,
  chunkSize: 1000,
  overlap: 100,
});

// Stream processing
const results = await streamProcess(stream, largeGraph, {
  onProgress: (progress) => console.log(`${progress * 100}%`),
  onChunk: (result) => console.log('Chunk processed'),
});
```

### Graph Compression

```typescript
import {
  GraphCompressor,
  compressGraph,
  quantizeGraphFeatures,
  graphToBinary,
  binaryToGraph
} from 'browser-gnn';

// Compress graph
const compressor = new GraphCompressor({
  quantizationBits: 8,
  pruneThreshold: 0.01,
});

const compressed = compressor.compress(graph);
const decompressed = compressor.decompress(compressed);

// Binary serialization
const binary = graphToBinary(graph);
const restored = binaryToGraph(binary);

// Quantize features
const quantized = quantizeGraphFeatures(graph, 8);  // 8-bit
```

---

## Datasets

### Citation Networks

```typescript
import { CoraDataset, CiteseerDataset, PubMedDataset, Planetoid } from 'browser-gnn';

// Load Cora
const cora = new CoraDataset();
await cora.load();
const graph = cora.data;
console.log(cora.info);  // { numClasses: 7, numFeatures: 1433, ... }

// Using Planetoid base class
const citeseer = new Planetoid('citeseer');
await citeseer.load();
```

### Karate Club

```typescript
import { KarateClub } from 'browser-gnn';

const karate = new KarateClub();
await karate.load();
// Small social network dataset
```

---

## Utilities

### Model Serialization

```typescript
import {
  serializeModel,
  deserializeModel,
  getStateDict,
  loadStateDict,
  saveModelToJSON,
  loadModelFromJSON,
  downloadModel,
  saveModelToStorage,
  loadModelFromStorage,
  listSavedModels,
  deleteSavedModel,
  getModelSize
} from 'browser-gnn';

// Get/load state dict
const stateDict = getStateDict(model);
loadStateDict(model, stateDict);

// JSON serialization
const json = saveModelToJSON(model);
const restoredModel = loadModelFromJSON(json, ModelClass);

// Browser storage
await saveModelToStorage(model, 'my-model');
const loaded = await loadModelFromStorage('my-model', ModelClass);
const models = await listSavedModels();
await deleteSavedModel('my-model');

// Download as file
downloadModel(model, 'model.json');

// Get model size
const size = getModelSize(model);  // in bytes
```

### Transfer Learning

```typescript
import {
  prepareForTransfer,
  unfreezeLayer,
  replaceHead,
  extractFeatures,
  FeatureExtractor,
  computeDomainSimilarity,
  computeMMD,
  Adapter,
  loadPretrainedWeights
} from 'browser-gnn';

// Freeze all layers except head
prepareForTransfer(model, {
  freezeBackbone: true,
  headLayerNames: ['classifier', 'fc'],
});

// Unfreeze specific layer
unfreezeLayer(model, 'conv2');

// Replace classification head
replaceHead(model, 'classifier', new Linear({
  inFeatures: 256,
  outFeatures: 10,
}));

// Feature extraction
const extractor = new FeatureExtractor(model, 'conv2');
const features = extractor.forward(input);

// Domain adaptation
const similarity = computeDomainSimilarity(sourceFeatures, targetFeatures);
const mmd = computeMMD(sourceFeatures, targetFeatures);

// Adapter layers
const adapter = new Adapter({
  inFeatures: 256,
  bottleneckDim: 64,
});
```

### PyTorch Geometric Weight Loading

```typescript
import {
  PyGLoader,
  loadPyGWeights,
  loadPyGWeightsFromSafeTensors,
  exportToPyGFormat,
  loadFromONNX,
  verifyWeights,
  DEFAULT_PYG_MAPPINGS
} from 'browser-gnn';

// Load PyG weights from JSON
const result = await loadPyGWeights(model, '/path/to/weights.json', {
  strict: true,
  layerMappings: DEFAULT_PYG_MAPPINGS,
});

// Load from safetensors
const result = await loadPyGWeightsFromSafeTensors(model, safetensorsBuffer);

// Export to PyG format
const exported = exportToPyGFormat(model);

// Verify weight shapes match
const isValid = verifyWeights(model, stateDict);
```

### Backend Management

```typescript
import {
  initBrowserGNN,
  getBackend,
  checkCapabilities,
  getBackendInfo,
  createBrowserGNN
} from 'browser-gnn';

// Initialize with preferred backend
const backend = await initBrowserGNN({
  preferredBackend: 'webgpu',  // 'webgpu' | 'wasm' | 'cpu'
  enableProfiling: true,
});

// Check capabilities
const caps = checkCapabilities();
// { webgpu: true, wasm: true, simd: true, threads: true }

// Get backend info
const info = getBackendInfo();

// Convenience function
const { backend, info } = await createBrowserGNN();
```

---

## Error Handling

All BrowserGNN functions throw descriptive errors:

```typescript
try {
  const gcn = new GCNConv({ inChannels: 64, outChannels: 32 });
  const output = gcn.forward(x, edgeIndex);
} catch (error) {
  if (error instanceof TypeError) {
    console.error('Invalid input types:', error.message);
  } else if (error instanceof RangeError) {
    console.error('Invalid dimensions:', error.message);
  } else {
    console.error('GNN error:', error.message);
  }
}
```

---

## TypeScript Support

BrowserGNN is written in TypeScript and provides full type definitions:

```typescript
import type {
  Shape,
  DataType,
  GraphDataConfig,
  GCNConvConfig,
  GATConvConfig,
  SAGEConvConfig,
  TrainerConfig,
  // ... all config types
} from 'browser-gnn';
```

---

## Performance Tips

1. **Use GPU when available**: Check `isGPUAvailable()` and prefer WebGPU backend
2. **Batch operations**: Use `batchGraphs()` for mini-batch training
3. **Memory pooling**: Use `acquireBuffer()`/`releaseBuffer()` for frequent allocations
4. **Lazy evaluation**: Use `lazy()` for complex computation graphs
5. **Streaming**: Use `StreamingInference` for large graphs that don't fit in memory
6. **Compression**: Use `GraphCompressor` for storage/transfer optimization

---

## License

MIT License - Free for academic and commercial use.

---

## Citation

If you use BrowserGNN in your research, please cite:

```bibtex
@software{browsergnn2024,
  author = {Dr. Lee},
  title = {BrowserGNN: Graph Neural Networks for the Browser},
  year = {2024},
  version = {0.6.0}
}
```
