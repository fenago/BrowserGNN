/**
 * BrowserGNN by Dr. Lee
 * Hypergraph Data Structure
 *
 * Handles hypergraphs where edges can connect any number of nodes (hyperedges).
 * Supports hypergraph neural networks like HGNN, HyperGCN, and AllSetTransformer.
 */

import { Tensor } from './tensor';
import { GraphData, type GraphDataConfig } from './graph';

/**
 * Hyperedge - an edge connecting multiple nodes
 */
export interface Hyperedge {
  nodes: number[];
  weight?: number;
  features?: Float32Array;
}

/**
 * Configuration for hypergraph
 */
export interface HypergraphConfig {
  /** Node features [numNodes, numFeatures] */
  nodeFeatures?: Float32Array | Tensor;
  /** Number of nodes */
  numNodes: number;
  /** Number of node features */
  numFeatures?: number;
  /** Hyperedges */
  hyperedges?: Hyperedge[];
  /** Hyperedge features dimension */
  hyperedgeFeatureDim?: number;
}

/**
 * Incidence matrix representation
 */
export interface IncidenceMatrix {
  /** Node indices for each entry */
  nodeIndices: Uint32Array;
  /** Hyperedge indices for each entry */
  hyperedgeIndices: Uint32Array;
  /** Values (usually 1) */
  values: Float32Array;
  /** Number of nodes */
  numNodes: number;
  /** Number of hyperedges */
  numHyperedges: number;
  /** Number of entries */
  numEntries: number;
}

/**
 * Hypergraph Data Structure
 *
 * Represents a hypergraph where hyperedges can connect arbitrary numbers of nodes.
 * Used for higher-order relationships in GNNs.
 */
export class HypergraphData {
  private nodeFeatures: Tensor;
  private hyperedges: Hyperedge[];
  private numNodes: number;
  private numFeatures: number;
  private hyperedgeFeatureDim: number;

  // Cached incidence matrix
  private _incidenceMatrix: IncidenceMatrix | null = null;
  // Node to hyperedge mapping
  private nodeToHyperedges: Map<number, number[]> = new Map();
  // Hyperedge degrees (number of nodes per hyperedge)
  private _hyperedgeDegrees: Uint32Array | null = null;
  // Node degrees (number of hyperedges containing each node)
  private _nodeDegrees: Uint32Array | null = null;

  constructor(config: HypergraphConfig) {
    this.numNodes = config.numNodes;
    this.numFeatures = config.numFeatures ?? 0;
    this.hyperedgeFeatureDim = config.hyperedgeFeatureDim ?? 0;
    this.hyperedges = config.hyperedges ?? [];

    // Initialize node features
    if (config.nodeFeatures instanceof Tensor) {
      this.nodeFeatures = config.nodeFeatures;
      this.numFeatures = config.nodeFeatures.shape[1] ?? 0;
    } else if (config.nodeFeatures) {
      const numFeats = config.numFeatures ?? config.nodeFeatures.length / config.numNodes;
      this.nodeFeatures = new Tensor(config.nodeFeatures, [config.numNodes, numFeats]);
      this.numFeatures = numFeats;
    } else {
      this.nodeFeatures = new Tensor(new Float32Array(0), [0, 0]);
    }

    // Build node to hyperedge mapping
    this.buildIndices();
  }

  /**
   * Build index structures for efficient lookup
   */
  private buildIndices(): void {
    this.nodeToHyperedges.clear();

    for (let heIdx = 0; heIdx < this.hyperedges.length; heIdx++) {
      const hyperedge = this.hyperedges[heIdx];
      if (!hyperedge) continue;

      for (const nodeId of hyperedge.nodes) {
        if (!this.nodeToHyperedges.has(nodeId)) {
          this.nodeToHyperedges.set(nodeId, []);
        }
        this.nodeToHyperedges.get(nodeId)!.push(heIdx);
      }
    }

    // Invalidate cached computations
    this._incidenceMatrix = null;
    this._hyperedgeDegrees = null;
    this._nodeDegrees = null;
  }

  /**
   * Add a hyperedge
   */
  addHyperedge(nodes: number[], weight?: number, features?: Float32Array): void {
    const heIdx = this.hyperedges.length;
    this.hyperedges.push({ nodes, weight, features });

    // Update node to hyperedge mapping
    for (const nodeId of nodes) {
      if (!this.nodeToHyperedges.has(nodeId)) {
        this.nodeToHyperedges.set(nodeId, []);
      }
      this.nodeToHyperedges.get(nodeId)!.push(heIdx);
    }

    // Invalidate caches
    this._incidenceMatrix = null;
    this._hyperedgeDegrees = null;
    this._nodeDegrees = null;
  }

  /**
   * Get hyperedges containing a node
   */
  getHyperedgesForNode(nodeId: number): number[] {
    return this.nodeToHyperedges.get(nodeId) ?? [];
  }

  /**
   * Get nodes in a hyperedge
   */
  getNodesInHyperedge(hyperedgeIdx: number): number[] {
    return this.hyperedges[hyperedgeIdx]?.nodes ?? [];
  }

  /**
   * Get the incidence matrix H (numNodes x numHyperedges)
   * H[i,j] = 1 if node i is in hyperedge j
   */
  getIncidenceMatrix(): IncidenceMatrix {
    if (this._incidenceMatrix) {
      return this._incidenceMatrix;
    }

    // Count total entries
    let numEntries = 0;
    for (const he of this.hyperedges) {
      numEntries += he.nodes.length;
    }

    const nodeIndices = new Uint32Array(numEntries);
    const hyperedgeIndices = new Uint32Array(numEntries);
    const values = new Float32Array(numEntries);

    let idx = 0;
    for (let heIdx = 0; heIdx < this.hyperedges.length; heIdx++) {
      const hyperedge = this.hyperedges[heIdx];
      if (!hyperedge) continue;

      for (const nodeId of hyperedge.nodes) {
        nodeIndices[idx] = nodeId;
        hyperedgeIndices[idx] = heIdx;
        values[idx] = hyperedge.weight ?? 1;
        idx++;
      }
    }

    this._incidenceMatrix = {
      nodeIndices,
      hyperedgeIndices,
      values,
      numNodes: this.numNodes,
      numHyperedges: this.hyperedges.length,
      numEntries,
    };

    return this._incidenceMatrix;
  }

  /**
   * Get hyperedge degrees (number of nodes per hyperedge)
   */
  getHyperedgeDegrees(): Uint32Array {
    if (this._hyperedgeDegrees) {
      return this._hyperedgeDegrees;
    }

    this._hyperedgeDegrees = new Uint32Array(this.hyperedges.length);
    for (let i = 0; i < this.hyperedges.length; i++) {
      const he = this.hyperedges[i];
      if (he) {
        this._hyperedgeDegrees[i] = he.nodes.length;
      }
    }

    return this._hyperedgeDegrees;
  }

  /**
   * Get node degrees (number of hyperedges containing each node)
   */
  getNodeDegrees(): Uint32Array {
    if (this._nodeDegrees) {
      return this._nodeDegrees;
    }

    this._nodeDegrees = new Uint32Array(this.numNodes);
    for (const [nodeId, hyperedgeIndices] of this.nodeToHyperedges) {
      if (this._nodeDegrees[nodeId] !== undefined) {
        this._nodeDegrees[nodeId] = hyperedgeIndices.length;
      }
    }

    return this._nodeDegrees;
  }

  /**
   * Compute the normalized Laplacian for hypergraph (HGNN style)
   * L = I - D_v^{-1/2} H W D_e^{-1} H^T D_v^{-1/2}
   * Returns the adjacency-like matrix A = D_v^{-1/2} H W D_e^{-1} H^T D_v^{-1/2}
   */
  computeHGNNAdjacency(): Tensor {
    const incidence = this.getIncidenceMatrix();
    const nodeDegrees = this.getNodeDegrees();
    const hyperedgeDegrees = this.getHyperedgeDegrees();

    // Compute D_v^{-1/2}
    const dvInvSqrt = new Float32Array(this.numNodes);
    for (let i = 0; i < this.numNodes; i++) {
      const deg = nodeDegrees[i] ?? 0;
      dvInvSqrt[i] = deg > 0 ? 1 / Math.sqrt(deg) : 0;
    }

    // Compute D_e^{-1}
    const deInv = new Float32Array(this.hyperedges.length);
    for (let i = 0; i < this.hyperedges.length; i++) {
      const deg = hyperedgeDegrees[i] ?? 0;
      deInv[i] = deg > 0 ? 1 / deg : 0;
    }

    // Compute A = D_v^{-1/2} H W D_e^{-1} H^T D_v^{-1/2}
    // For simplicity, we compute this as a dense matrix
    // In practice, use sparse operations for large graphs
    const adjacency = new Float32Array(this.numNodes * this.numNodes);

    // For each hyperedge
    for (let heIdx = 0; heIdx < this.hyperedges.length; heIdx++) {
      const hyperedge = this.hyperedges[heIdx];
      if (!hyperedge) continue;

      const weight = hyperedge.weight ?? 1;
      const deInvVal = deInv[heIdx] ?? 0;

      // For each pair of nodes in the hyperedge
      for (const nodeI of hyperedge.nodes) {
        for (const nodeJ of hyperedge.nodes) {
          const dvInvSqrtI = dvInvSqrt[nodeI] ?? 0;
          const dvInvSqrtJ = dvInvSqrt[nodeJ] ?? 0;
          const val = dvInvSqrtI * weight * deInvVal * dvInvSqrtJ;
          const idx = nodeI * this.numNodes + nodeJ;
          const currentVal = adjacency[idx] ?? 0;
          adjacency[idx] = currentVal + val;
        }
      }
    }

    return new Tensor(adjacency, [this.numNodes, this.numNodes]);
  }

  /**
   * Convert hypergraph to clique-expanded regular graph
   * Each hyperedge becomes a clique (fully connected subgraph)
   */
  toCliqueGraph(): GraphData {
    const edges: [number, number][] = [];

    for (const hyperedge of this.hyperedges) {
      const nodes = hyperedge.nodes;
      // Create all pairs (clique)
      for (let i = 0; i < nodes.length; i++) {
        for (let j = i + 1; j < nodes.length; j++) {
          const nodeI = nodes[i];
          const nodeJ = nodes[j];
          if (nodeI !== undefined && nodeJ !== undefined) {
            edges.push([nodeI, nodeJ]);
            edges.push([nodeJ, nodeI]); // Undirected
          }
        }
      }
    }

    // Remove duplicates
    const edgeSet = new Set(edges.map(e => `${e[0]}-${e[1]}`));
    const uniqueEdges = Array.from(edgeSet).map(s => {
      const parts = s.split('-');
      return [parseInt(parts[0] ?? '0'), parseInt(parts[1] ?? '0')] as [number, number];
    });

    const numEdges = uniqueEdges.length;
    const edgeIndex = new Uint32Array(numEdges * 2);
    for (let i = 0; i < numEdges; i++) {
      const edge = uniqueEdges[i];
      if (edge) {
        edgeIndex[i] = edge[0];
        edgeIndex[numEdges + i] = edge[1];
      }
    }

    return new GraphData({
      x: this.nodeFeatures.data,
      numNodes: this.numNodes,
      numFeatures: this.numFeatures,
      edgeIndex,
      numEdges,
    });
  }

  /**
   * Convert hypergraph to star-expanded bipartite graph
   * Nodes and hyperedges become two sets of nodes
   * Edges connect nodes to their hyperedges
   */
  toStarGraph(): GraphData {
    const totalNodes = this.numNodes + this.hyperedges.length;
    const edges: [number, number][] = [];

    for (let heIdx = 0; heIdx < this.hyperedges.length; heIdx++) {
      const hyperedge = this.hyperedges[heIdx];
      if (!hyperedge) continue;

      const hyperedgeNodeIdx = this.numNodes + heIdx;
      for (const nodeId of hyperedge.nodes) {
        edges.push([nodeId, hyperedgeNodeIdx]);
        edges.push([hyperedgeNodeIdx, nodeId]);
      }
    }

    const numEdges = edges.length;
    const edgeIndex = new Uint32Array(numEdges * 2);
    for (let i = 0; i < numEdges; i++) {
      const edge = edges[i];
      if (edge) {
        edgeIndex[i] = edge[0];
        edgeIndex[numEdges + i] = edge[1];
      }
    }

    // Create extended features (zeros for hyperedge nodes)
    const extendedFeatures = new Float32Array(totalNodes * this.numFeatures);
    extendedFeatures.set(this.nodeFeatures.data);

    return new GraphData({
      x: extendedFeatures,
      numNodes: totalNodes,
      numFeatures: this.numFeatures,
      edgeIndex,
      numEdges,
    });
  }

  /**
   * Get 2-hop neighbors through hyperedges
   */
  getHypergraphNeighbors(nodeId: number): Set<number> {
    const neighbors = new Set<number>();
    const hyperedgeIndices = this.nodeToHyperedges.get(nodeId) ?? [];

    for (const heIdx of hyperedgeIndices) {
      const hyperedge = this.hyperedges[heIdx];
      if (!hyperedge) continue;

      for (const neighborId of hyperedge.nodes) {
        if (neighborId !== nodeId) {
          neighbors.add(neighborId);
        }
      }
    }

    return neighbors;
  }

  /**
   * Sample hyperedges for mini-batch training
   */
  sampleHyperedges(batchSize: number): Hyperedge[] {
    const indices: number[] = [];
    for (let i = 0; i < batchSize && i < this.hyperedges.length; i++) {
      const idx = Math.floor(Math.random() * this.hyperedges.length);
      indices.push(idx);
    }

    return indices.map(idx => this.hyperedges[idx]!).filter(he => he !== undefined);
  }

  /**
   * Create a subgraph induced by a set of hyperedges
   */
  induceByHyperedges(hyperedgeIndices: number[]): HypergraphData {
    // Collect all nodes
    const activeNodes = new Set<number>();
    const selectedHyperedges: Hyperedge[] = [];

    for (const heIdx of hyperedgeIndices) {
      const hyperedge = this.hyperedges[heIdx];
      if (!hyperedge) continue;

      for (const nodeId of hyperedge.nodes) {
        activeNodes.add(nodeId);
      }
      selectedHyperedges.push(hyperedge);
    }

    // Create node mapping
    const nodeMapping = new Map<number, number>();
    let newNodeIdx = 0;
    for (const nodeId of activeNodes) {
      nodeMapping.set(nodeId, newNodeIdx++);
    }

    // Remap hyperedges
    const remappedHyperedges: Hyperedge[] = selectedHyperedges.map(he => ({
      nodes: he.nodes.map(n => nodeMapping.get(n) ?? 0),
      weight: he.weight,
      features: he.features,
    }));

    // Extract features
    const numNewNodes = activeNodes.size;
    const newFeatures = new Float32Array(numNewNodes * this.numFeatures);
    for (const [oldId, newId] of nodeMapping) {
      for (let f = 0; f < this.numFeatures; f++) {
        const val = this.nodeFeatures.data[oldId * this.numFeatures + f] ?? 0;
        newFeatures[newId * this.numFeatures + f] = val;
      }
    }

    return new HypergraphData({
      numNodes: numNewNodes,
      numFeatures: this.numFeatures,
      nodeFeatures: newFeatures,
      hyperedges: remappedHyperedges,
      hyperedgeFeatureDim: this.hyperedgeFeatureDim,
    });
  }

  // Getters
  get nodeFeaturesTensor(): Tensor { return this.nodeFeatures; }
  get allHyperedges(): Hyperedge[] { return this.hyperedges; }
  get totalNodes(): number { return this.numNodes; }
  get totalHyperedges(): number { return this.hyperedges.length; }
  get featureDim(): number { return this.numFeatures; }
}

/**
 * Create a hypergraph from incidence list
 */
export function createHypergraph(
  numNodes: number,
  hyperedges: number[][],
  nodeFeatures?: Float32Array,
  numFeatures?: number
): HypergraphData {
  const formattedHyperedges: Hyperedge[] = hyperedges.map(nodes => ({ nodes }));

  return new HypergraphData({
    numNodes,
    numFeatures,
    nodeFeatures,
    hyperedges: formattedHyperedges,
  });
}

/**
 * Generate random hypergraph for testing
 */
export function randomHypergraph(
  numNodes: number,
  numHyperedges: number,
  avgHyperedgeSize: number = 3,
  numFeatures: number = 16
): HypergraphData {
  const nodeFeatures = new Float32Array(numNodes * numFeatures);
  for (let i = 0; i < nodeFeatures.length; i++) {
    nodeFeatures[i] = Math.random() * 2 - 1;
  }

  const hyperedges: Hyperedge[] = [];
  for (let i = 0; i < numHyperedges; i++) {
    // Random size around average
    const size = Math.max(2, Math.round(avgHyperedgeSize + (Math.random() - 0.5) * 2));
    const nodes: number[] = [];
    const nodeSet = new Set<number>();

    while (nodes.length < size) {
      const nodeId = Math.floor(Math.random() * numNodes);
      if (!nodeSet.has(nodeId)) {
        nodeSet.add(nodeId);
        nodes.push(nodeId);
      }
    }

    hyperedges.push({ nodes });
  }

  return new HypergraphData({
    numNodes,
    numFeatures,
    nodeFeatures,
    hyperedges,
  });
}

/**
 * Create a k-uniform hypergraph (all hyperedges have exactly k nodes)
 */
export function randomKUniformHypergraph(
  numNodes: number,
  numHyperedges: number,
  k: number,
  numFeatures: number = 16
): HypergraphData {
  const nodeFeatures = new Float32Array(numNodes * numFeatures);
  for (let i = 0; i < nodeFeatures.length; i++) {
    nodeFeatures[i] = Math.random() * 2 - 1;
  }

  const hyperedges: Hyperedge[] = [];
  for (let i = 0; i < numHyperedges; i++) {
    const nodes: number[] = [];
    const nodeSet = new Set<number>();

    while (nodes.length < k) {
      const nodeId = Math.floor(Math.random() * numNodes);
      if (!nodeSet.has(nodeId)) {
        nodeSet.add(nodeId);
        nodes.push(nodeId);
      }
    }

    hyperedges.push({ nodes });
  }

  return new HypergraphData({
    numNodes,
    numFeatures,
    nodeFeatures,
    hyperedges,
  });
}
