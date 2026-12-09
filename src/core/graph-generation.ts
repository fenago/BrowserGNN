/**
 * BrowserGNN by Dr. Lee
 * Graph Generation Module
 *
 * Comprehensive graph generation utilities including:
 * - Erdős–Rényi random graphs
 * - Barabási–Albert preferential attachment
 * - Watts-Strogatz small-world graphs
 * - Stochastic Block Models
 * - Regular/lattice graphs
 * - Tree generation
 */

import { GraphData, type GraphDataConfig } from './graph';

// ============================================================================
// Configuration Types
// ============================================================================

export interface ErdosRenyiConfig {
  /** Number of nodes */
  numNodes: number;
  /** Edge probability (for G(n,p) model) */
  p?: number;
  /** Number of edges (for G(n,m) model) */
  m?: number;
  /** Whether to create directed graph */
  directed?: boolean;
  /** Whether to allow self-loops */
  selfLoops?: boolean;
  /** Feature dimension for random node features */
  featureDim?: number;
  /** Random seed for reproducibility */
  seed?: number;
}

export interface BarabasiAlbertConfig {
  /** Number of nodes */
  numNodes: number;
  /** Number of edges to attach from new node to existing nodes */
  m: number;
  /** Feature dimension for random node features */
  featureDim?: number;
  /** Random seed for reproducibility */
  seed?: number;
}

export interface WattsStrogatzConfig {
  /** Number of nodes */
  numNodes: number;
  /** Each node is connected to k nearest neighbors in ring topology */
  k: number;
  /** Probability of rewiring each edge */
  p: number;
  /** Feature dimension for random node features */
  featureDim?: number;
  /** Random seed for reproducibility */
  seed?: number;
}

export interface StochasticBlockModelConfig {
  /** Sizes of each block/community */
  blockSizes: number[];
  /** Probability matrix (blockSizes.length x blockSizes.length) */
  probMatrix: number[][];
  /** Feature dimension for random node features */
  featureDim?: number;
  /** Whether to create directed graph */
  directed?: boolean;
  /** Random seed for reproducibility */
  seed?: number;
}

export interface LatticeGraphConfig {
  /** Dimensions of the lattice (e.g., [10, 10] for 2D grid) */
  dims: number[];
  /** Whether to wrap around edges (torus topology) */
  periodic?: boolean;
  /** Feature dimension for random node features */
  featureDim?: number;
}

export interface TreeConfig {
  /** Number of nodes */
  numNodes: number;
  /** Type of tree: 'random', 'balanced', 'path', 'star' */
  type?: 'random' | 'balanced' | 'path' | 'star';
  /** Branching factor for balanced trees */
  branchingFactor?: number;
  /** Feature dimension for random node features */
  featureDim?: number;
  /** Random seed for reproducibility */
  seed?: number;
}

export interface CompleteGraphConfig {
  /** Number of nodes */
  numNodes: number;
  /** Whether to create directed graph */
  directed?: boolean;
  /** Feature dimension for random node features */
  featureDim?: number;
}

export interface CycleGraphConfig {
  /** Number of nodes */
  numNodes: number;
  /** Feature dimension for random node features */
  featureDim?: number;
}

export interface BipartiteGraphConfig {
  /** Number of nodes in first partition */
  n1: number;
  /** Number of nodes in second partition */
  n2: number;
  /** Edge probability */
  p?: number;
  /** Feature dimension for random node features */
  featureDim?: number;
  /** Random seed for reproducibility */
  seed?: number;
}

// ============================================================================
// Seeded Random Number Generator
// ============================================================================

class SeededRandom {
  private state: number;

  constructor(seed?: number) {
    this.state = seed ?? Math.floor(Math.random() * 2147483647);
    if (this.state <= 0) this.state = 1;
  }

  /** Returns random number in [0, 1) */
  random(): number {
    // Linear congruential generator
    this.state = (this.state * 1103515245 + 12345) % 2147483648;
    return this.state / 2147483648;
  }

  /** Returns random integer in [0, max) */
  randInt(max: number): number {
    return Math.floor(this.random() * max);
  }

  /** Returns random integer in [min, max) */
  randRange(min: number, max: number): number {
    return min + Math.floor(this.random() * (max - min));
  }

  /** Shuffle array in place */
  shuffle<T>(array: T[]): T[] {
    for (let i = array.length - 1; i > 0; i--) {
      const j = this.randInt(i + 1);
      const temp = array[i];
      const swapVal = array[j];
      if (temp !== undefined && swapVal !== undefined) {
        array[i] = swapVal;
        array[j] = temp;
      }
    }
    return array;
  }
}

// ============================================================================
// Helper function to build GraphData from edge list
// ============================================================================

function buildGraphData(
  numNodes: number,
  sources: number[],
  targets: number[],
  featureDim: number,
  rng: SeededRandom,
  labels?: number[]
): GraphData {
  // Build edge index in COO format [src0, src1, ..., tgt0, tgt1, ...]
  const edgeIndex = new Uint32Array(sources.length + targets.length);
  for (let i = 0; i < sources.length; i++) {
    edgeIndex[i] = sources[i] ?? 0;
    edgeIndex[sources.length + i] = targets[i] ?? 0;
  }

  // Generate features
  const actualFeatureDim = featureDim > 0 ? featureDim : 1;
  const x = new Float32Array(numNodes * actualFeatureDim);
  for (let i = 0; i < x.length; i++) {
    x[i] = featureDim > 0 ? rng.random() * 2 - 1 : 1;
  }

  const config: GraphDataConfig = {
    numNodes,
    numFeatures: actualFeatureDim,
    x,
    edgeIndex,
    numEdges: sources.length,
  };

  if (labels) {
    config.y = new Float32Array(labels);
  }

  return new GraphData(config);
}

// ============================================================================
// Graph Generation Functions
// ============================================================================

/**
 * Generate Erdős–Rényi random graph
 *
 * Two variants:
 * - G(n, p): Each edge exists with probability p
 * - G(n, m): Exactly m edges are chosen uniformly at random
 *
 * @param config - Configuration for graph generation
 * @returns GraphData instance
 *
 * @example
 * ```typescript
 * // G(n, p) model - each edge with probability 0.1
 * const graph1 = erdosRenyi({ numNodes: 100, p: 0.1 });
 *
 * // G(n, m) model - exactly 200 edges
 * const graph2 = erdosRenyi({ numNodes: 100, m: 200 });
 * ```
 */
export function erdosRenyi(config: ErdosRenyiConfig): GraphData {
  const {
    numNodes,
    p,
    m,
    directed = false,
    selfLoops = false,
    featureDim = 0,
    seed,
  } = config;

  const rng = new SeededRandom(seed);

  if (p === undefined && m === undefined) {
    throw new Error('Either p or m must be specified');
  }

  const sources: number[] = [];
  const targets: number[] = [];

  if (p !== undefined) {
    // G(n, p) model
    for (let i = 0; i < numNodes; i++) {
      const jStart = directed ? 0 : i + 1;
      for (let j = jStart; j < numNodes; j++) {
        if (!selfLoops && i === j) continue;
        if (rng.random() < p) {
          sources.push(i);
          targets.push(j);
          if (!directed && i !== j) {
            sources.push(j);
            targets.push(i);
          }
        }
      }
    }
  } else if (m !== undefined) {
    // G(n, m) model
    const maxEdges = directed
      ? selfLoops ? numNodes * numNodes : numNodes * (numNodes - 1)
      : selfLoops ? numNodes * (numNodes + 1) / 2 : numNodes * (numNodes - 1) / 2;

    if (m > maxEdges) {
      throw new Error(`Cannot create ${m} edges in graph with ${numNodes} nodes (max: ${maxEdges})`);
    }

    // Generate all possible edges
    const allEdges: [number, number][] = [];
    for (let i = 0; i < numNodes; i++) {
      const jStart = directed ? 0 : i;
      for (let j = jStart; j < numNodes; j++) {
        if (!selfLoops && i === j) continue;
        allEdges.push([i, j]);
      }
    }

    // Randomly select m edges
    rng.shuffle(allEdges);
    for (let i = 0; i < m; i++) {
      const edge = allEdges[i];
      if (edge) {
        sources.push(edge[0]);
        targets.push(edge[1]);
        if (!directed && edge[0] !== edge[1]) {
          sources.push(edge[1]);
          targets.push(edge[0]);
        }
      }
    }
  }

  return buildGraphData(numNodes, sources, targets, featureDim, rng);
}

/**
 * Generate Barabási–Albert preferential attachment graph
 *
 * A scale-free network generated by starting with a small complete graph
 * and adding nodes one at a time, each connecting to m existing nodes
 * with probability proportional to their degree.
 *
 * @param config - Configuration for graph generation
 * @returns GraphData instance
 *
 * @example
 * ```typescript
 * // 100 nodes, each new node connects to 3 existing nodes
 * const graph = barabasiAlbert({ numNodes: 100, m: 3 });
 * ```
 */
export function barabasiAlbert(config: BarabasiAlbertConfig): GraphData {
  const { numNodes, m, featureDim = 0, seed } = config;

  if (m < 1 || m >= numNodes) {
    throw new Error(`m must be in range [1, numNodes-1], got ${m}`);
  }

  const rng = new SeededRandom(seed);

  const sources: number[] = [];
  const targets: number[] = [];
  const degrees = new Array<number>(numNodes).fill(0);

  // Start with a complete graph of m+1 nodes
  for (let i = 0; i < m + 1; i++) {
    for (let j = i + 1; j < m + 1; j++) {
      sources.push(i, j);
      targets.push(j, i);
      degrees[i] = (degrees[i] ?? 0) + 1;
      degrees[j] = (degrees[j] ?? 0) + 1;
    }
  }

  // Add remaining nodes one at a time
  for (let newNode = m + 1; newNode < numNodes; newNode++) {
    // Calculate total degree for probability
    let totalDegree = 0;
    for (let i = 0; i < newNode; i++) {
      totalDegree += degrees[i] ?? 0;
    }

    // Select m distinct nodes to connect to
    const connected = new Set<number>();
    let attempts = 0;
    const maxAttempts = m * 100;

    while (connected.size < m && attempts < maxAttempts) {
      attempts++;
      let cumsum = 0;
      const r = rng.random() * totalDegree;

      for (let i = 0; i < newNode; i++) {
        cumsum += degrees[i] ?? 0;
        if (r <= cumsum && !connected.has(i)) {
          connected.add(i);
          break;
        }
      }
    }

    // Add edges
    for (const target of connected) {
      sources.push(newNode, target);
      targets.push(target, newNode);
      degrees[newNode] = (degrees[newNode] ?? 0) + 1;
      degrees[target] = (degrees[target] ?? 0) + 1;
    }
  }

  return buildGraphData(numNodes, sources, targets, featureDim, rng);
}

/**
 * Generate Watts-Strogatz small-world graph
 *
 * Creates a ring lattice where each node is connected to its k nearest neighbors,
 * then rewires each edge with probability p.
 *
 * @param config - Configuration for graph generation
 * @returns GraphData instance
 *
 * @example
 * ```typescript
 * // 100 nodes, k=4 neighbors, 10% rewiring probability
 * const graph = wattsStrogatz({ numNodes: 100, k: 4, p: 0.1 });
 * ```
 */
export function wattsStrogatz(config: WattsStrogatzConfig): GraphData {
  const { numNodes, k, p, featureDim = 0, seed } = config;

  if (k % 2 !== 0) {
    throw new Error('k must be even');
  }
  if (k >= numNodes) {
    throw new Error('k must be less than numNodes');
  }

  const rng = new SeededRandom(seed);

  // Create adjacency set for efficient edge lookup
  const adjacency = new Map<number, Set<number>>();
  for (let i = 0; i < numNodes; i++) {
    adjacency.set(i, new Set());
  }

  // Create ring lattice
  for (let i = 0; i < numNodes; i++) {
    for (let j = 1; j <= k / 2; j++) {
      const neighbor = (i + j) % numNodes;
      adjacency.get(i)?.add(neighbor);
      adjacency.get(neighbor)?.add(i);
    }
  }

  // Rewire edges
  for (let i = 0; i < numNodes; i++) {
    for (let j = 1; j <= k / 2; j++) {
      if (rng.random() < p) {
        const oldTarget = (i + j) % numNodes;

        // Find new random target
        let newTarget = rng.randInt(numNodes);
        let attempts = 0;
        const maxAttempts = 100;

        while (
          (newTarget === i || adjacency.get(i)?.has(newTarget)) &&
          attempts < maxAttempts
        ) {
          newTarget = rng.randInt(numNodes);
          attempts++;
        }

        if (attempts < maxAttempts) {
          // Remove old edge
          adjacency.get(i)?.delete(oldTarget);
          adjacency.get(oldTarget)?.delete(i);
          // Add new edge
          adjacency.get(i)?.add(newTarget);
          adjacency.get(newTarget)?.add(i);
        }
      }
    }
  }

  // Convert to edge list
  const sources: number[] = [];
  const targets: number[] = [];

  for (const [src, neighbors] of adjacency) {
    for (const tgt of neighbors) {
      sources.push(src);
      targets.push(tgt);
    }
  }

  return buildGraphData(numNodes, sources, targets, featureDim, rng);
}

/**
 * Generate Stochastic Block Model graph
 *
 * Generates a graph with community structure where edge probabilities
 * depend on the block membership of the nodes.
 *
 * @param config - Configuration for graph generation
 * @returns GraphData instance with block labels
 *
 * @example
 * ```typescript
 * // Two communities with high intra-community and low inter-community connections
 * const graph = stochasticBlockModel({
 *   blockSizes: [50, 50],
 *   probMatrix: [[0.5, 0.05], [0.05, 0.5]]
 * });
 * ```
 */
export function stochasticBlockModel(config: StochasticBlockModelConfig): GraphData {
  const {
    blockSizes,
    probMatrix,
    featureDim = 0,
    directed = false,
    seed,
  } = config;

  const numBlocks = blockSizes.length;
  if (probMatrix.length !== numBlocks) {
    throw new Error('probMatrix must have same dimensions as number of blocks');
  }

  const rng = new SeededRandom(seed);
  const numNodes = blockSizes.reduce((a, b) => a + b, 0);

  // Assign nodes to blocks
  const blockAssignment: number[] = [];
  for (let b = 0; b < numBlocks; b++) {
    const size = blockSizes[b] ?? 0;
    for (let i = 0; i < size; i++) {
      blockAssignment.push(b);
    }
  }

  const sources: number[] = [];
  const targets: number[] = [];

  for (let i = 0; i < numNodes; i++) {
    const jStart = directed ? 0 : i + 1;
    for (let j = jStart; j < numNodes; j++) {
      if (i === j) continue;

      const blockI = blockAssignment[i] ?? 0;
      const blockJ = blockAssignment[j] ?? 0;
      const prob = probMatrix[blockI]?.[blockJ] ?? 0;

      if (rng.random() < prob) {
        sources.push(i);
        targets.push(j);
        if (!directed) {
          sources.push(j);
          targets.push(i);
        }
      }
    }
  }

  return buildGraphData(numNodes, sources, targets, featureDim, rng, blockAssignment);
}

/**
 * Generate lattice/grid graph
 *
 * Creates a regular lattice graph with specified dimensions.
 *
 * @param config - Configuration for graph generation
 * @returns GraphData instance
 *
 * @example
 * ```typescript
 * // 2D grid 10x10
 * const grid2d = latticeGraph({ dims: [10, 10] });
 *
 * // 3D lattice 5x5x5 with periodic boundary
 * const lattice3d = latticeGraph({ dims: [5, 5, 5], periodic: true });
 * ```
 */
export function latticeGraph(config: LatticeGraphConfig): GraphData {
  const { dims, periodic = false, featureDim = 0 } = config;

  const rng = new SeededRandom();
  const numNodes = dims.reduce((a, b) => a * b, 1);
  const numDims = dims.length;

  // Helper to convert multi-index to flat index
  const toFlatIndex = (indices: number[]): number => {
    let idx = 0;
    let multiplier = 1;
    for (let d = numDims - 1; d >= 0; d--) {
      idx += (indices[d] ?? 0) * multiplier;
      multiplier *= dims[d] ?? 1;
    }
    return idx;
  };

  // Helper to convert flat index to multi-index
  const toMultiIndex = (flatIdx: number): number[] => {
    const indices: number[] = [];
    let remainder = flatIdx;
    for (let d = numDims - 1; d >= 0; d--) {
      const dim = dims[d] ?? 1;
      indices.unshift(remainder % dim);
      remainder = Math.floor(remainder / dim);
    }
    return indices;
  };

  const sources: number[] = [];
  const targets: number[] = [];
  const addedEdges = new Set<string>();

  for (let i = 0; i < numNodes; i++) {
    const multiIdx = toMultiIndex(i);

    // Connect to neighbors in each dimension
    for (let d = 0; d < numDims; d++) {
      const dim = dims[d] ?? 1;
      const currentPos = multiIdx[d] ?? 0;

      // Forward neighbor
      if (currentPos < dim - 1 || periodic) {
        const neighborIdx = [...multiIdx];
        neighborIdx[d] = (currentPos + 1) % dim;
        const j = toFlatIndex(neighborIdx);

        // Avoid duplicate edges
        const edgeKey = i < j ? `${i}-${j}` : `${j}-${i}`;
        if (!addedEdges.has(edgeKey)) {
          addedEdges.add(edgeKey);
          sources.push(i, j);
          targets.push(j, i);
        }
      }
    }
  }

  return buildGraphData(numNodes, sources, targets, featureDim, rng);
}

/**
 * Generate tree graph
 *
 * @param config - Configuration for tree generation
 * @returns GraphData instance
 *
 * @example
 * ```typescript
 * // Random spanning tree with 50 nodes
 * const randomTree = treeGraph({ numNodes: 50, type: 'random' });
 *
 * // Balanced tree with branching factor 3
 * const balancedTree = treeGraph({ numNodes: 40, type: 'balanced', branchingFactor: 3 });
 *
 * // Path graph (linear tree)
 * const path = treeGraph({ numNodes: 10, type: 'path' });
 *
 * // Star graph
 * const star = treeGraph({ numNodes: 10, type: 'star' });
 * ```
 */
export function treeGraph(config: TreeConfig): GraphData {
  const {
    numNodes,
    type = 'random',
    branchingFactor = 2,
    featureDim = 0,
    seed,
  } = config;

  const rng = new SeededRandom(seed);
  const sources: number[] = [];
  const targets: number[] = [];

  switch (type) {
    case 'path':
      // Linear chain
      for (let i = 0; i < numNodes - 1; i++) {
        sources.push(i, i + 1);
        targets.push(i + 1, i);
      }
      break;

    case 'star':
      // All nodes connected to center
      for (let i = 1; i < numNodes; i++) {
        sources.push(0, i);
        targets.push(i, 0);
      }
      break;

    case 'balanced':
      // Balanced k-ary tree
      for (let i = 0; i < numNodes; i++) {
        for (let c = 0; c < branchingFactor; c++) {
          const child = i * branchingFactor + c + 1;
          if (child < numNodes) {
            sources.push(i, child);
            targets.push(child, i);
          }
        }
      }
      break;

    case 'random':
    default:
      // Random spanning tree using Prüfer sequence
      if (numNodes <= 2) {
        if (numNodes === 2) {
          sources.push(0, 1);
          targets.push(1, 0);
        }
      } else {
        // Generate random Prüfer sequence
        const prufer: number[] = [];
        for (let i = 0; i < numNodes - 2; i++) {
          prufer.push(rng.randInt(numNodes));
        }

        // Convert Prüfer sequence to tree
        const degree = new Array<number>(numNodes).fill(1);
        for (const p of prufer) {
          degree[p] = (degree[p] ?? 0) + 1;
        }

        for (const p of prufer) {
          // Find smallest leaf
          for (let i = 0; i < numNodes; i++) {
            if (degree[i] === 1) {
              sources.push(i, p);
              targets.push(p, i);
              degree[i] = (degree[i] ?? 0) - 1;
              degree[p] = (degree[p] ?? 0) - 1;
              break;
            }
          }
        }

        // Connect remaining two nodes with degree 1
        const remaining: number[] = [];
        for (let i = 0; i < numNodes; i++) {
          if (degree[i] === 1) {
            remaining.push(i);
          }
        }
        if (remaining.length === 2) {
          const a = remaining[0] ?? 0;
          const b = remaining[1] ?? 1;
          sources.push(a, b);
          targets.push(b, a);
        }
      }
      break;
  }

  return buildGraphData(numNodes, sources, targets, featureDim, rng);
}

/**
 * Generate complete graph (clique)
 *
 * @param config - Configuration for graph generation
 * @returns GraphData instance
 *
 * @example
 * ```typescript
 * const K10 = completeGraph({ numNodes: 10 });
 * ```
 */
export function completeGraph(config: CompleteGraphConfig): GraphData {
  const { numNodes, directed = false, featureDim = 0 } = config;

  const rng = new SeededRandom();
  const sources: number[] = [];
  const targets: number[] = [];

  for (let i = 0; i < numNodes; i++) {
    for (let j = 0; j < numNodes; j++) {
      if (i !== j) {
        if (directed || i < j) {
          sources.push(i);
          targets.push(j);
          if (!directed) {
            sources.push(j);
            targets.push(i);
          }
        }
      }
    }
  }

  return buildGraphData(numNodes, sources, targets, featureDim, rng);
}

/**
 * Generate cycle graph
 *
 * @param config - Configuration for graph generation
 * @returns GraphData instance
 *
 * @example
 * ```typescript
 * const cycle = cycleGraph({ numNodes: 10 });
 * ```
 */
export function cycleGraph(config: CycleGraphConfig): GraphData {
  const { numNodes, featureDim = 0 } = config;

  const rng = new SeededRandom();
  const sources: number[] = [];
  const targets: number[] = [];

  for (let i = 0; i < numNodes; i++) {
    const next = (i + 1) % numNodes;
    sources.push(i, next);
    targets.push(next, i);
  }

  return buildGraphData(numNodes, sources, targets, featureDim, rng);
}

/**
 * Generate random bipartite graph
 *
 * @param config - Configuration for graph generation
 * @returns GraphData instance with partition labels
 *
 * @example
 * ```typescript
 * const bipartite = bipartiteGraph({ n1: 20, n2: 30, p: 0.3 });
 * ```
 */
export function bipartiteGraph(config: BipartiteGraphConfig): GraphData {
  const { n1, n2, p = 0.5, featureDim = 0, seed } = config;

  const rng = new SeededRandom(seed);
  const numNodes = n1 + n2;

  const sources: number[] = [];
  const targets: number[] = [];

  // Edges only between partitions
  for (let i = 0; i < n1; i++) {
    for (let j = n1; j < numNodes; j++) {
      if (rng.random() < p) {
        sources.push(i, j);
        targets.push(j, i);
      }
    }
  }

  // Labels: 0 for first partition, 1 for second
  const labels: number[] = [];
  for (let i = 0; i < n1; i++) labels.push(0);
  for (let i = 0; i < n2; i++) labels.push(1);

  return buildGraphData(numNodes, sources, targets, featureDim, rng, labels);
}

// ============================================================================
// Graph Generator Class
// ============================================================================

/**
 * Graph Generator class providing a unified interface for graph generation
 */
export class GraphGenerator {
  private seed?: number;

  constructor(seed?: number) {
    this.seed = seed;
  }

  /** Generate Erdős–Rényi random graph */
  erdosRenyi(config: Omit<ErdosRenyiConfig, 'seed'>): GraphData {
    return erdosRenyi({ ...config, seed: this.seed });
  }

  /** Generate Barabási–Albert preferential attachment graph */
  barabasiAlbert(config: Omit<BarabasiAlbertConfig, 'seed'>): GraphData {
    return barabasiAlbert({ ...config, seed: this.seed });
  }

  /** Generate Watts-Strogatz small-world graph */
  wattsStrogatz(config: Omit<WattsStrogatzConfig, 'seed'>): GraphData {
    return wattsStrogatz({ ...config, seed: this.seed });
  }

  /** Generate Stochastic Block Model graph */
  stochasticBlockModel(config: Omit<StochasticBlockModelConfig, 'seed'>): GraphData {
    return stochasticBlockModel({ ...config, seed: this.seed });
  }

  /** Generate lattice graph */
  latticeGraph(config: LatticeGraphConfig): GraphData {
    return latticeGraph(config);
  }

  /** Generate tree graph */
  treeGraph(config: Omit<TreeConfig, 'seed'>): GraphData {
    return treeGraph({ ...config, seed: this.seed });
  }

  /** Generate complete graph */
  completeGraph(config: CompleteGraphConfig): GraphData {
    return completeGraph(config);
  }

  /** Generate cycle graph */
  cycleGraph(config: CycleGraphConfig): GraphData {
    return cycleGraph(config);
  }

  /** Generate bipartite graph */
  bipartiteGraph(config: Omit<BipartiteGraphConfig, 'seed'>): GraphData {
    return bipartiteGraph({ ...config, seed: this.seed });
  }

  /** Set seed for reproducibility */
  setSeed(seed: number): void {
    this.seed = seed;
  }
}
