/**
 * BrowserGNN by Dr. Lee
 * Mini-batch Training and Neighbor Sampling
 *
 * Implements efficient neighbor sampling for training on large graphs.
 * Inspired by GraphSAGE and PyG's sampling utilities.
 */

import { Tensor } from './tensor';
import { GraphData } from './graph';

/**
 * Neighbor sampling configuration
 */
export interface NeighborSamplerConfig {
  /** Number of neighbors to sample per layer (e.g., [25, 10] for 2 layers) */
  numNeighbors: number[];
  /** Whether to replace sampled neighbors (sampling with replacement) */
  replace?: boolean;
  /** Random seed for reproducibility */
  seed?: number;
}

/**
 * Mini-batch configuration
 */
export interface MiniBatchConfig {
  /** Batch size (number of target nodes per batch) */
  batchSize: number;
  /** Shuffle nodes before batching */
  shuffle?: boolean;
  /** Drop last incomplete batch */
  dropLast?: boolean;
  /** Random seed for shuffling */
  seed?: number;
}

/**
 * Sampled subgraph result
 */
export interface SampledSubgraph {
  /** Node features for the sampled subgraph */
  x: Tensor;
  /** Edge indices for the sampled subgraph */
  edgeIndex: Uint32Array;
  /** Number of edges in the sampled subgraph */
  numEdges: number;
  /** Number of nodes in the sampled subgraph */
  numNodes: number;
  /** Original node indices (maps sampled indices to original) */
  nodeMapping: Uint32Array;
  /** Target node indices (the nodes we're computing embeddings for) */
  targetNodes: Uint32Array;
  /** Batch index for each node */
  batchIndex?: Uint32Array;
  /** Optional node labels */
  y?: Uint32Array;
}

/**
 * Random number generator with seed support
 */
class SeededRandom {
  private state: number;

  constructor(seed?: number) {
    this.state = seed ?? Date.now();
  }

  next(): number {
    // Linear congruential generator
    this.state = (this.state * 1664525 + 1013904223) >>> 0;
    return this.state / 0xffffffff;
  }

  nextInt(max: number): number {
    return Math.floor(this.next() * max);
  }

  shuffle<T>(array: T[]): T[] {
    const result = [...array];
    for (let i = result.length - 1; i > 0; i--) {
      const j = this.nextInt(i + 1);
      [result[i], result[j]] = [result[j]!, result[i]!];
    }
    return result;
  }
}

/**
 * Neighbor Sampler for mini-batch GNN training
 *
 * Samples a fixed number of neighbors for each node at each layer,
 * enabling efficient training on large graphs.
 *
 * @example
 * ```typescript
 * const sampler = new NeighborSampler({
 *   numNeighbors: [25, 10]  // Sample 25 neighbors at layer 1, 10 at layer 2
 * });
 *
 * // Sample subgraph for target nodes
 * const subgraph = sampler.sample(graph, targetNodeIndices);
 *
 * // Use subgraph for forward pass
 * const output = model.forward(subgraph);
 * ```
 */
export class NeighborSampler {
  readonly numNeighbors: number[];
  readonly replace: boolean;
  private rng: SeededRandom;

  constructor(config: NeighborSamplerConfig) {
    this.numNeighbors = config.numNeighbors;
    this.replace = config.replace ?? false;
    this.rng = new SeededRandom(config.seed);
  }

  /**
   * Build adjacency list for efficient neighbor lookup
   */
  private buildAdjacencyList(
    edgeIndex: Uint32Array,
    numEdges: number,
    numNodes: number
  ): Map<number, number[]> {
    const adjList = new Map<number, number[]>();

    // Initialize empty arrays for all nodes
    for (let i = 0; i < numNodes; i++) {
      adjList.set(i, []);
    }

    // Build adjacency list (target -> sources)
    for (let e = 0; e < numEdges; e++) {
      const src = edgeIndex[e]!;
      const tgt = edgeIndex[numEdges + e]!;
      adjList.get(tgt)!.push(src);
    }

    return adjList;
  }

  /**
   * Sample neighbors for a set of nodes
   */
  private sampleNeighbors(
    nodes: Set<number>,
    numSamples: number,
    adjList: Map<number, number[]>
  ): Set<number> {
    const sampled = new Set<number>();

    for (const node of nodes) {
      const neighbors = adjList.get(node) || [];

      if (neighbors.length === 0) {
        continue;
      }

      if (neighbors.length <= numSamples || !this.replace) {
        // Take all neighbors if fewer than sample size, or sample without replacement
        const numToSample = Math.min(neighbors.length, numSamples);
        const indices = this.rng.shuffle([...Array(neighbors.length).keys()]).slice(0, numToSample);

        for (const idx of indices) {
          sampled.add(neighbors[idx]!);
        }
      } else {
        // Sample with replacement
        for (let i = 0; i < numSamples; i++) {
          const idx = this.rng.nextInt(neighbors.length);
          sampled.add(neighbors[idx]!);
        }
      }
    }

    return sampled;
  }

  /**
   * Sample a subgraph for mini-batch training
   *
   * @param graph Full graph data
   * @param targetNodes Indices of target nodes (nodes to compute embeddings for)
   * @returns Sampled subgraph with all necessary information
   */
  sample(graph: GraphData, targetNodes: number[] | Uint32Array): SampledSubgraph {
    const targetArray = targetNodes instanceof Uint32Array
      ? targetNodes
      : new Uint32Array(targetNodes);

    const numLayers = this.numNeighbors.length;

    // Build adjacency list
    const adjList = this.buildAdjacencyList(
      graph.edgeIndex,
      graph.numEdges,
      graph.numNodes
    );

    // Layer-wise sampling (from output to input)
    const nodesByLayer: Set<number>[] = [];
    let currentNodes = new Set(targetArray);
    nodesByLayer.push(new Set(currentNodes));

    for (let layer = 0; layer < numLayers; layer++) {
      const numSamples = this.numNeighbors[layer]!;
      const sampledNeighbors = this.sampleNeighbors(currentNodes, numSamples, adjList);

      // Merge sampled neighbors with current nodes
      const nextNodes = new Set(currentNodes);
      for (const n of sampledNeighbors) {
        nextNodes.add(n);
      }

      nodesByLayer.push(nextNodes);
      currentNodes = nextNodes;
    }

    // Get all unique nodes in the subgraph
    const allNodes = nodesByLayer[nodesByLayer.length - 1]!;
    const nodeArray = Array.from(allNodes).sort((a, b) => a - b);
    const numSubgraphNodes = nodeArray.length;

    // Create node mapping (original index -> subgraph index)
    const nodeToSubgraph = new Map<number, number>();
    for (let i = 0; i < nodeArray.length; i++) {
      nodeToSubgraph.set(nodeArray[i]!, i);
    }

    // Extract node features for sampled nodes
    const numFeatures = graph.x.shape[1]!;
    const subgraphFeatures = new Float32Array(numSubgraphNodes * numFeatures);

    for (let i = 0; i < nodeArray.length; i++) {
      const originalIdx = nodeArray[i]!;
      for (let f = 0; f < numFeatures; f++) {
        subgraphFeatures[i * numFeatures + f] =
          graph.x.data[originalIdx * numFeatures + f]!;
      }
    }

    // Build edges for the subgraph
    const subgraphEdges: [number, number][] = [];

    for (let e = 0; e < graph.numEdges; e++) {
      const src = graph.edgeIndex[e]!;
      const tgt = graph.edgeIndex[graph.numEdges + e]!;

      // Include edge only if both endpoints are in the subgraph
      if (nodeToSubgraph.has(src) && nodeToSubgraph.has(tgt)) {
        const mappedSrc = nodeToSubgraph.get(src)!;
        const mappedTgt = nodeToSubgraph.get(tgt)!;
        subgraphEdges.push([mappedSrc, mappedTgt]);
      }
    }

    // Create edge index
    const numSubgraphEdges = subgraphEdges.length;
    const subgraphEdgeIndex = new Uint32Array(numSubgraphEdges * 2);

    for (let e = 0; e < numSubgraphEdges; e++) {
      subgraphEdgeIndex[e] = subgraphEdges[e]![0];
      subgraphEdgeIndex[numSubgraphEdges + e] = subgraphEdges[e]![1];
    }

    // Map target nodes to subgraph indices
    const mappedTargets = new Uint32Array(targetArray.length);
    for (let i = 0; i < targetArray.length; i++) {
      mappedTargets[i] = nodeToSubgraph.get(targetArray[i]!)!;
    }

    // Extract labels if available
    let subgraphLabels: Uint32Array | undefined;
    if (graph.y) {
      subgraphLabels = new Uint32Array(numSubgraphNodes);
      const yData = graph.y.data;
      for (let i = 0; i < nodeArray.length; i++) {
        const nodeIdx = nodeArray[i];
        if (nodeIdx !== undefined) {
          subgraphLabels[i] = yData[nodeIdx] as number;
        }
      }
    }

    return {
      x: new Tensor(subgraphFeatures, [numSubgraphNodes, numFeatures]),
      edgeIndex: subgraphEdgeIndex,
      numEdges: numSubgraphEdges,
      numNodes: numSubgraphNodes,
      nodeMapping: new Uint32Array(nodeArray),
      targetNodes: mappedTargets,
      y: subgraphLabels,
    };
  }

  /**
   * Reset random state
   */
  reset(seed?: number): void {
    this.rng = new SeededRandom(seed);
  }
}

/**
 * Mini-batch data loader for graph training
 *
 * @example
 * ```typescript
 * const loader = new MiniBatchLoader(graph, {
 *   batchSize: 256,
 *   shuffle: true,
 *   neighborSampler: new NeighborSampler({ numNeighbors: [25, 10] })
 * });
 *
 * for (const batch of loader) {
 *   const output = model.forward(batch);
 *   // ... compute loss and backprop
 * }
 * ```
 */
export class MiniBatchLoader implements Iterable<SampledSubgraph> {
  private graph: GraphData;
  private batchSize: number;
  private shuffle: boolean;
  private dropLast: boolean;
  private sampler: NeighborSampler;
  private nodeIndices: number[];
  private rng: SeededRandom;
  private trainMask?: Uint8Array | boolean[];

  constructor(
    graph: GraphData,
    config: MiniBatchConfig & {
      neighborSampler: NeighborSampler;
      trainMask?: Uint8Array | boolean[];
    }
  ) {
    this.graph = graph;
    this.batchSize = config.batchSize;
    this.shuffle = config.shuffle ?? true;
    this.dropLast = config.dropLast ?? false;
    this.sampler = config.neighborSampler;
    this.trainMask = config.trainMask;
    this.rng = new SeededRandom(config.seed);

    // Get training node indices
    if (this.trainMask) {
      this.nodeIndices = [];
      for (let i = 0; i < graph.numNodes; i++) {
        if (this.trainMask[i]) {
          this.nodeIndices.push(i);
        }
      }
    } else {
      this.nodeIndices = Array.from({ length: graph.numNodes }, (_, i) => i);
    }
  }

  /**
   * Get number of batches
   */
  get numBatches(): number {
    const numNodes = this.nodeIndices.length;
    if (this.dropLast) {
      return Math.floor(numNodes / this.batchSize);
    }
    return Math.ceil(numNodes / this.batchSize);
  }

  /**
   * Get batch by index
   */
  getBatch(batchIdx: number): SampledSubgraph {
    const start = batchIdx * this.batchSize;
    const end = Math.min(start + this.batchSize, this.nodeIndices.length);
    const targetNodes = this.nodeIndices.slice(start, end);

    return this.sampler.sample(this.graph, targetNodes);
  }

  /**
   * Iterator implementation
   */
  *[Symbol.iterator](): Iterator<SampledSubgraph> {
    // Shuffle indices if requested
    let indices = [...this.nodeIndices];
    if (this.shuffle) {
      indices = this.rng.shuffle(indices);
    }

    const numBatches = this.numBatches;

    for (let b = 0; b < numBatches; b++) {
      const start = b * this.batchSize;
      const end = Math.min(start + this.batchSize, indices.length);

      if (this.dropLast && end - start < this.batchSize) {
        break;
      }

      const targetNodes = indices.slice(start, end);
      yield this.sampler.sample(this.graph, targetNodes);
    }
  }

  /**
   * Reset loader state (for new epoch)
   */
  reset(seed?: number): void {
    this.rng = new SeededRandom(seed);
    this.sampler.reset(seed);
  }
}

/**
 * Cluster-GCN style subgraph sampler
 * Partitions graph into clusters and samples entire clusters
 */
export class ClusterSampler {
  private numClusters: number;
  private clusterAssignments: Uint32Array;
  private clusterSizes: number[];
  private rng: SeededRandom;

  constructor(graph: GraphData, numClusters: number, seed?: number) {
    this.numClusters = numClusters;
    this.rng = new SeededRandom(seed);
    [this.clusterAssignments, this.clusterSizes] = this.partition(graph);
  }

  /**
   * Simple METIS-style partitioning (simplified version)
   * For production, would use proper graph partitioning algorithm
   */
  private partition(graph: GraphData): [Uint32Array, number[]] {
    const numNodes = graph.numNodes;
    const assignments = new Uint32Array(numNodes);
    const sizes = new Array(this.numClusters).fill(0) as number[];

    // Simple random partitioning (can be improved with METIS)
    for (let i = 0; i < numNodes; i++) {
      const cluster = this.rng.nextInt(this.numClusters);
      assignments[i] = cluster;
      const currentSize = sizes[cluster];
      sizes[cluster] = (currentSize !== undefined ? currentSize : 0) + 1;
    }

    return [assignments, sizes];
  }

  /**
   * Sample clusters and return subgraph
   */
  sample(graph: GraphData, numSampleClusters: number): SampledSubgraph {
    // Sample cluster indices
    const allClusters = Array.from({ length: this.numClusters }, (_, i) => i);
    const sampledClusters = new Set(
      this.rng.shuffle(allClusters).slice(0, numSampleClusters)
    );

    // Get nodes in sampled clusters
    const nodeArray: number[] = [];
    for (let i = 0; i < graph.numNodes; i++) {
      if (sampledClusters.has(this.clusterAssignments[i]!)) {
        nodeArray.push(i);
      }
    }

    const numSubgraphNodes = nodeArray.length;

    // Create node mapping
    const nodeToSubgraph = new Map<number, number>();
    for (let i = 0; i < nodeArray.length; i++) {
      nodeToSubgraph.set(nodeArray[i]!, i);
    }

    // Extract features
    const numFeatures = graph.x.shape[1]!;
    const subgraphFeatures = new Float32Array(numSubgraphNodes * numFeatures);

    for (let i = 0; i < nodeArray.length; i++) {
      const originalIdx = nodeArray[i]!;
      for (let f = 0; f < numFeatures; f++) {
        subgraphFeatures[i * numFeatures + f] =
          graph.x.data[originalIdx * numFeatures + f]!;
      }
    }

    // Build subgraph edges
    const subgraphEdges: [number, number][] = [];

    for (let e = 0; e < graph.numEdges; e++) {
      const src = graph.edgeIndex[e]!;
      const tgt = graph.edgeIndex[graph.numEdges + e]!;

      if (nodeToSubgraph.has(src) && nodeToSubgraph.has(tgt)) {
        subgraphEdges.push([nodeToSubgraph.get(src)!, nodeToSubgraph.get(tgt)!]);
      }
    }

    const numSubgraphEdges = subgraphEdges.length;
    const subgraphEdgeIndex = new Uint32Array(numSubgraphEdges * 2);

    for (let e = 0; e < numSubgraphEdges; e++) {
      subgraphEdgeIndex[e] = subgraphEdges[e]![0];
      subgraphEdgeIndex[numSubgraphEdges + e] = subgraphEdges[e]![1];
    }

    // Extract labels
    let subgraphLabels: Uint32Array | undefined;
    if (graph.y) {
      subgraphLabels = new Uint32Array(numSubgraphNodes);
      const yData = graph.y.data;
      for (let i = 0; i < nodeArray.length; i++) {
        const nodeIdx = nodeArray[i];
        if (nodeIdx !== undefined) {
          subgraphLabels[i] = yData[nodeIdx] as number;
        }
      }
    }

    // Create batch index
    const batchIndex = new Uint32Array(numSubgraphNodes);
    for (let i = 0; i < nodeArray.length; i++) {
      batchIndex[i] = this.clusterAssignments[nodeArray[i]!]!;
    }

    return {
      x: new Tensor(subgraphFeatures, [numSubgraphNodes, numFeatures]),
      edgeIndex: subgraphEdgeIndex,
      numEdges: numSubgraphEdges,
      numNodes: numSubgraphNodes,
      nodeMapping: new Uint32Array(nodeArray),
      targetNodes: new Uint32Array(nodeArray),
      batchIndex,
      y: subgraphLabels,
    };
  }
}

/**
 * Convert sampled subgraph to GraphData for model forward pass
 */
export function subgraphToGraphData(subgraph: SampledSubgraph): GraphData {
  const numFeatures = subgraph.x.shape[1] ?? 1;

  return new GraphData({
    x: subgraph.x.data as Float32Array,
    edgeIndex: subgraph.edgeIndex,
    numEdges: subgraph.numEdges,
    numNodes: subgraph.numNodes,
    numFeatures,
    y: subgraph.y ? new Float32Array(subgraph.y) : undefined,
  });
}
