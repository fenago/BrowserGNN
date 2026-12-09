/**
 * BrowserGNN by Dr. Lee
 * TopKPool Layer (Top-K Graph Pooling)
 *
 * Implementation of TopKPool from:
 * "Graph U-Nets" by Gao & Ji (2019)
 * and "Towards Sparse Hierarchical Graph Classifiers" by Cangea et al. (2018)
 *
 * Formula:
 * 1. Compute node scores: y = σ(X·p / ||p||)
 * 2. Select top-k nodes based on scores
 * 3. Gate selected features: X' = X[idx] ⊙ y[idx]
 * 4. Update edges to only include selected nodes
 *
 * TopKPool learns which nodes are important for graph-level tasks,
 * enabling hierarchical graph representations.
 */

import { Tensor } from '../core/tensor';
import { GraphData } from '../core/graph';
import { Module } from '../nn/module';

export interface TopKPoolConfig {
  inChannels: number;
  ratio?: number;               // Ratio of nodes to keep (default: 0.5)
  minScore?: number;            // Minimum score threshold (default: -Infinity)
  multiplier?: number;          // Score multiplier for gating (default: 1.0)
  nonlinearity?: 'tanh' | 'sigmoid' | 'none'; // Score activation (default: 'tanh')
}

export interface PoolingResult {
  /**
   * Pooled graph with selected nodes
   */
  graph: GraphData;

  /**
   * Indices of selected nodes in original graph
   */
  selectedIndices: number[];

  /**
   * Node scores before selection
   */
  scores: Float32Array;

  /**
   * Permutation from new to old node indices
   */
  perm: Uint32Array;
}

/**
 * Top-K Graph Pooling Layer
 *
 * Selects top-k nodes based on learned projection scores.
 * Used for hierarchical graph classification and graph generation.
 *
 * Key operations:
 * 1. Project features to scalar scores
 * 2. Select top-k nodes by score
 * 3. Gate features by scores (multiplicative attention)
 * 4. Induce subgraph on selected nodes
 */
export class TopKPool extends Module {
  readonly inChannels: number;
  readonly ratio: number;
  readonly minScore: number;
  readonly multiplier: number;
  readonly nonlinearity: 'tanh' | 'sigmoid' | 'none';

  constructor(config: TopKPoolConfig) {
    super();

    this.inChannels = config.inChannels;
    this.ratio = config.ratio ?? 0.5;
    this.minScore = config.minScore ?? -Infinity;
    this.multiplier = config.multiplier ?? 1.0;
    this.nonlinearity = config.nonlinearity ?? 'tanh';

    // Learnable projection vector for computing scores
    const stdv = Math.sqrt(1.0 / this.inChannels);
    const projData = new Float32Array(this.inChannels);
    for (let i = 0; i < this.inChannels; i++) {
      const u1 = Math.random();
      const u2 = Math.random();
      projData[i] = stdv * Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    }
    const proj = new Tensor(projData, [this.inChannels, 1]);
    this.registerParameter('proj', proj);
  }

  /**
   * Apply nonlinearity to scores
   */
  private applyNonlinearity(score: number): number {
    switch (this.nonlinearity) {
      case 'tanh':
        return Math.tanh(score);
      case 'sigmoid':
        return 1 / (1 + Math.exp(-score));
      case 'none':
      default:
        return score;
    }
  }

  /**
   * Compute node scores from features
   */
  private computeScores(x: Tensor): Float32Array {
    const proj = this._parameters.get('proj')!.tensor;
    const numNodes = x.shape[0]!;
    const scores = new Float32Array(numNodes);

    // Compute projection norm for normalization
    let normSq = 0;
    for (let i = 0; i < this.inChannels; i++) {
      normSq += (proj.data[i] ?? 0) ** 2;
    }
    const norm = Math.sqrt(normSq);

    // Compute scores: y = σ(X·p / ||p||)
    for (let i = 0; i < numNodes; i++) {
      let score = 0;
      for (let f = 0; f < this.inChannels; f++) {
        score += (x.data[i * this.inChannels + f] ?? 0) * (proj.data[f] ?? 0);
      }
      if (norm > 1e-8) {
        score /= norm;
      }
      scores[i] = this.applyNonlinearity(score * this.multiplier);
    }

    return scores;
  }

  /**
   * Select top-k nodes based on scores
   */
  private selectTopK(scores: Float32Array, numNodes: number): number[] {
    // Create index-score pairs
    const indexed: { idx: number; score: number }[] = [];
    for (let i = 0; i < numNodes; i++) {
      if (scores[i]! >= this.minScore) {
        indexed.push({ idx: i, score: scores[i]! });
      }
    }

    // Sort by score (descending)
    indexed.sort((a, b) => b.score - a.score);

    // Select top-k
    const k = Math.max(1, Math.ceil(numNodes * this.ratio));
    const selected = indexed.slice(0, k).map(item => item.idx);

    // Sort selected indices for consistent ordering
    selected.sort((a, b) => a - b);

    return selected;
  }

  /**
   * Filter edges to only include selected nodes
   */
  private filterEdges(
    edgeIndex: Uint32Array,
    numEdges: number,
    selectedSet: Set<number>,
    nodeMap: Map<number, number>
  ): { newEdgeIndex: Uint32Array; newNumEdges: number } {
    const newSrc: number[] = [];
    const newTgt: number[] = [];

    for (let e = 0; e < numEdges; e++) {
      const src = edgeIndex[e]!;
      const tgt = edgeIndex[numEdges + e]!;

      if (selectedSet.has(src) && selectedSet.has(tgt)) {
        newSrc.push(nodeMap.get(src)!);
        newTgt.push(nodeMap.get(tgt)!);
      }
    }

    const newEdgeIndex = new Uint32Array([...newSrc, ...newTgt]);
    return { newEdgeIndex, newNumEdges: newSrc.length };
  }

  /**
   * Pool operation - performs top-k pooling
   *
   * @param input GraphData with node features
   * @returns PoolingResult with pooled graph and metadata
   */
  pool(input: GraphData): PoolingResult {
    const { x, edgeIndex, numEdges, numNodes } = input;

    // Validate input dimensions
    if (x.shape[1] !== this.inChannels) {
      throw new Error(
        `TopKPool: Expected ${this.inChannels} input channels, got ${x.shape[1]}`
      );
    }

    // Compute scores
    const scores = this.computeScores(x);

    // Select top-k nodes
    const selectedIndices = this.selectTopK(scores, numNodes);
    const numSelected = selectedIndices.length;

    // Create node index mapping (old -> new)
    const nodeMap = new Map<number, number>();
    const selectedSet = new Set<number>();
    for (let i = 0; i < numSelected; i++) {
      const oldIdx = selectedIndices[i]!;
      nodeMap.set(oldIdx, i);
      selectedSet.add(oldIdx);
    }

    // Extract and gate selected features
    const newFeatures = new Float32Array(numSelected * this.inChannels);
    for (let i = 0; i < numSelected; i++) {
      const oldIdx = selectedIndices[i]!;
      const score = scores[oldIdx]!;

      for (let f = 0; f < this.inChannels; f++) {
        // Gate features by score
        newFeatures[i * this.inChannels + f] =
          (x.data[oldIdx * this.inChannels + f] ?? 0) * score;
      }
    }

    // Filter edges
    const { newEdgeIndex, newNumEdges } = this.filterEdges(
      edgeIndex,
      numEdges,
      selectedSet,
      nodeMap
    );

    // Create pooled graph
    const pooledGraph = new GraphData({
      x: newFeatures,
      numNodes: numSelected,
      numFeatures: this.inChannels,
      edgeIndex: newEdgeIndex,
      numEdges: newNumEdges,
    });

    // Create permutation array
    const perm = new Uint32Array(selectedIndices);

    return {
      graph: pooledGraph,
      selectedIndices,
      scores,
      perm,
    };
  }

  /**
   * Forward pass - performs top-k pooling and returns just the pooled graph
   * For Module compatibility. Use pool() to get full metadata.
   *
   * @param input GraphData with node features
   * @returns GraphData with pooled nodes
   */
  forward(input: GraphData): GraphData {
    return this.pool(input).graph;
  }

  /**
   * Unpool - restore features to original positions
   * Useful for U-Net style architectures
   */
  unpool(
    pooledFeatures: Tensor,
    perm: Uint32Array,
    originalNumNodes: number
  ): Tensor {
    const numFeatures = pooledFeatures.shape[1]!;
    const unpooled = new Float32Array(originalNumNodes * numFeatures);

    // Scatter pooled features back to original positions
    for (let i = 0; i < perm.length; i++) {
      const origIdx = perm[i]!;
      for (let f = 0; f < numFeatures; f++) {
        unpooled[origIdx * numFeatures + f] =
          pooledFeatures.data[i * numFeatures + f] ?? 0;
      }
    }

    return new Tensor(unpooled, [originalNumNodes, numFeatures]);
  }

  /**
   * Reset parameters
   */
  resetParameters(): void {
    const stdv = Math.sqrt(1.0 / this.inChannels);
    const proj = this._parameters.get('proj')!.tensor;
    for (let i = 0; i < this.inChannels; i++) {
      const u1 = Math.random();
      const u2 = Math.random();
      proj.data[i] = stdv * Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    }
  }

  /**
   * Get layer description
   */
  toString(): string {
    return `TopKPool(${this.inChannels}, ratio=${this.ratio})`;
  }
}

/**
 * Global pooling operations for graph-level representations
 */
export class GlobalPool {
  /**
   * Global mean pooling over nodes
   *
   * @param x Node features [numNodes, numFeatures]
   * @param batchIndex Optional batch assignment for batched graphs
   * @returns Graph-level features [batchSize, numFeatures]
   */
  static mean(x: Tensor, batchIndex?: Uint32Array): Tensor {
    if (!batchIndex) {
      // Single graph - mean over all nodes
      const numNodes = x.shape[0]!;
      const numFeatures = x.shape[1]!;
      const result = new Float32Array(numFeatures);

      for (let f = 0; f < numFeatures; f++) {
        let sum = 0;
        for (let i = 0; i < numNodes; i++) {
          sum += x.data[i * numFeatures + f] ?? 0;
        }
        result[f] = sum / numNodes;
      }

      return new Tensor(result, [1, numFeatures]);
    }

    // Batched graphs
    const numNodes = x.shape[0]!;
    const numFeatures = x.shape[1]!;
    const maxBatch = Math.max(...Array.from(batchIndex)) + 1;

    const sums = new Float32Array(maxBatch * numFeatures);
    const counts = new Float32Array(maxBatch);

    for (let i = 0; i < numNodes; i++) {
      const b = batchIndex[i]!;
      counts[b] = (counts[b] ?? 0) + 1;
      for (let f = 0; f < numFeatures; f++) {
        const idx = b * numFeatures + f;
        sums[idx] = (sums[idx] ?? 0) + (x.data[i * numFeatures + f] ?? 0);
      }
    }

    for (let b = 0; b < maxBatch; b++) {
      const c = counts[b] ?? 0;
      if (c > 0) {
        for (let f = 0; f < numFeatures; f++) {
          const idx = b * numFeatures + f;
          sums[idx] = (sums[idx] ?? 0) / c;
        }
      }
    }

    return new Tensor(sums, [maxBatch, numFeatures]);
  }

  /**
   * Global max pooling over nodes
   */
  static max(x: Tensor, batchIndex?: Uint32Array): Tensor {
    if (!batchIndex) {
      const numNodes = x.shape[0]!;
      const numFeatures = x.shape[1]!;
      const result = new Float32Array(numFeatures).fill(-Infinity);

      for (let f = 0; f < numFeatures; f++) {
        for (let i = 0; i < numNodes; i++) {
          const val = x.data[i * numFeatures + f] ?? 0;
          if (val > result[f]!) {
            result[f] = val;
          }
        }
      }

      return new Tensor(result, [1, numFeatures]);
    }

    const numNodes = x.shape[0]!;
    const numFeatures = x.shape[1]!;
    const maxBatch = Math.max(...Array.from(batchIndex)) + 1;

    const maxVals = new Float32Array(maxBatch * numFeatures).fill(-Infinity);

    for (let i = 0; i < numNodes; i++) {
      const b = batchIndex[i]!;
      for (let f = 0; f < numFeatures; f++) {
        const val = x.data[i * numFeatures + f] ?? 0;
        const idx = b * numFeatures + f;
        if (val > maxVals[idx]!) {
          maxVals[idx] = val;
        }
      }
    }

    return new Tensor(maxVals, [maxBatch, numFeatures]);
  }

  /**
   * Global sum pooling over nodes
   */
  static sum(x: Tensor, batchIndex?: Uint32Array): Tensor {
    if (!batchIndex) {
      const numNodes = x.shape[0]!;
      const numFeatures = x.shape[1]!;
      const result = new Float32Array(numFeatures);

      for (let f = 0; f < numFeatures; f++) {
        let sum = 0;
        for (let i = 0; i < numNodes; i++) {
          sum += x.data[i * numFeatures + f] ?? 0;
        }
        result[f] = sum;
      }

      return new Tensor(result, [1, numFeatures]);
    }

    const numNodes = x.shape[0]!;
    const numFeatures = x.shape[1]!;
    const maxBatch = Math.max(...Array.from(batchIndex)) + 1;

    const sums = new Float32Array(maxBatch * numFeatures);

    for (let i = 0; i < numNodes; i++) {
      const b = batchIndex[i]!;
      for (let f = 0; f < numFeatures; f++) {
        const idx = b * numFeatures + f;
        sums[idx] = (sums[idx] ?? 0) + (x.data[i * numFeatures + f] ?? 0);
      }
    }

    return new Tensor(sums, [maxBatch, numFeatures]);
  }

  /**
   * Global attention pooling over nodes
   * Uses a learnable attention mechanism to weight nodes
   */
  static attention(
    x: Tensor,
    gate: Tensor,
    batchIndex?: Uint32Array
  ): Tensor {
    const numNodes = x.shape[0]!;
    const numFeatures = x.shape[1]!;

    // Compute softmax attention weights per batch
    if (!batchIndex) {
      // Single graph
      let maxGate = -Infinity;
      for (let i = 0; i < numNodes; i++) {
        const g = gate.data[i] ?? 0;
        if (g > maxGate) maxGate = g;
      }

      let sumExp = 0;
      const weights = new Float32Array(numNodes);
      for (let i = 0; i < numNodes; i++) {
        weights[i] = Math.exp((gate.data[i] ?? 0) - maxGate);
        sumExp += weights[i] ?? 0;
      }

      const result = new Float32Array(numFeatures);
      for (let i = 0; i < numNodes; i++) {
        const w = (weights[i] ?? 0) / sumExp;
        for (let f = 0; f < numFeatures; f++) {
          result[f] = (result[f] ?? 0) + w * (x.data[i * numFeatures + f] ?? 0);
        }
      }

      return new Tensor(result, [1, numFeatures]);
    }

    // Batched implementation
    const maxBatch = Math.max(...Array.from(batchIndex)) + 1;
    const maxGates = new Float32Array(maxBatch).fill(-Infinity);
    const sumExps = new Float32Array(maxBatch);

    // Find max per batch
    for (let i = 0; i < numNodes; i++) {
      const b = batchIndex[i]!;
      const g = gate.data[i] ?? 0;
      const mg = maxGates[b] ?? -Infinity;
      if (g > mg) {
        maxGates[b] = g;
      }
    }

    // Compute exp and sum
    const weights = new Float32Array(numNodes);
    for (let i = 0; i < numNodes; i++) {
      const b = batchIndex[i]!;
      weights[i] = Math.exp((gate.data[i] ?? 0) - (maxGates[b] ?? 0));
      sumExps[b] = (sumExps[b] ?? 0) + (weights[i] ?? 0);
    }

    // Weighted sum
    const result = new Float32Array(maxBatch * numFeatures);
    for (let i = 0; i < numNodes; i++) {
      const b = batchIndex[i]!;
      const w = (weights[i] ?? 0) / (sumExps[b] ?? 1);
      for (let f = 0; f < numFeatures; f++) {
        const idx = b * numFeatures + f;
        result[idx] = (result[idx] ?? 0) + w * (x.data[i * numFeatures + f] ?? 0);
      }
    }

    return new Tensor(result, [maxBatch, numFeatures]);
  }
}
