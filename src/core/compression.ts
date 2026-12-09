/**
 * BrowserGNN by Dr. Lee
 * Graph Compression Utilities
 *
 * Provides efficient graph compression for storage and transmission:
 * - Graph coarsening (Heavy Edge Matching, Variation Neighborhoods)
 * - Graph sparsification (edge sampling, spanning tree)
 * - Feature quantization (8-bit, 16-bit)
 * - Delta encoding for incremental updates
 * - Binary serialization for compact storage
 */

import { Tensor } from './tensor';
import { GraphData, type GraphDataConfig } from './graph';

/**
 * Configuration for graph compression
 */
export interface CompressionConfig {
  /** Coarsening ratio (0-1, e.g., 0.5 = reduce to 50% of nodes) */
  coarseningRatio?: number;
  /** Sparsification ratio (0-1, e.g., 0.8 = keep 80% of edges) */
  sparsificationRatio?: number;
  /** Feature quantization bits (8, 16, or 32) */
  quantizationBits?: 8 | 16 | 32;
  /** Enable delta encoding for temporal graphs */
  enableDeltaEncoding?: boolean;
  /** Coarsening method */
  coarseningMethod?: 'heavy-edge' | 'variation-neighborhoods' | 'random';
  /** Sparsification method */
  sparsificationMethod?: 'random' | 'importance' | 'spanning-tree';
}

/**
 * Result of graph compression
 */
export interface CompressionResult {
  /** Compressed graph */
  compressedGraph: GraphData;
  /** Mapping from original to compressed node indices */
  nodeMapping: Map<number, number>;
  /** Reverse mapping from compressed to original node indices */
  reverseMapping: Map<number, number[]>;
  /** Compression statistics */
  stats: CompressionStats;
}

/**
 * Statistics about compression
 */
export interface CompressionStats {
  /** Original number of nodes */
  originalNodes: number;
  /** Compressed number of nodes */
  compressedNodes: number;
  /** Original number of edges */
  originalEdges: number;
  /** Compressed number of edges */
  compressedEdges: number;
  /** Node compression ratio */
  nodeCompressionRatio: number;
  /** Edge compression ratio */
  edgeCompressionRatio: number;
  /** Original memory size (bytes) */
  originalMemory: number;
  /** Compressed memory size (bytes) */
  compressedMemory: number;
  /** Overall compression ratio */
  overallCompressionRatio: number;
}

/**
 * Quantized tensor representation
 */
export interface QuantizedTensor {
  /** Quantized data */
  data: Uint8Array | Uint16Array | Float32Array;
  /** Scale factor for dequantization */
  scale: number;
  /** Zero point for dequantization */
  zeroPoint: number;
  /** Original shape */
  shape: number[];
  /** Quantization bits */
  bits: number;
}

/**
 * Delta-encoded graph for temporal updates
 */
export interface DeltaEncodedGraph {
  /** Base graph (full representation) */
  baseGraph: GraphData;
  /** Added nodes since base */
  addedNodes: {
    features: Float32Array;
    indices: number[];
  };
  /** Removed node indices */
  removedNodes: number[];
  /** Added edges [src, tgt] pairs */
  addedEdges: [number, number][];
  /** Removed edge indices */
  removedEdges: number[];
  /** Timestamp of delta */
  timestamp: number;
}

/**
 * Binary-serialized graph format
 */
export interface BinaryGraph {
  /** Header with metadata */
  header: ArrayBuffer;
  /** Compressed node features */
  features: ArrayBuffer;
  /** Compressed edge index */
  edgeIndex: ArrayBuffer;
  /** Optional labels */
  labels?: ArrayBuffer;
  /** Total size in bytes */
  totalBytes: number;
}

/**
 * Graph Compressor class
 */
export class GraphCompressor {
  private config: Required<CompressionConfig>;

  constructor(config: CompressionConfig = {}) {
    this.config = {
      coarseningRatio: config.coarseningRatio ?? 0.5,
      sparsificationRatio: config.sparsificationRatio ?? 1.0,
      quantizationBits: config.quantizationBits ?? 32,
      enableDeltaEncoding: config.enableDeltaEncoding ?? false,
      coarseningMethod: config.coarseningMethod ?? 'heavy-edge',
      sparsificationMethod: config.sparsificationMethod ?? 'importance',
    };
  }

  /**
   * Compress a graph using all configured methods
   */
  compress(graph: GraphData): CompressionResult {
    let result = this.createInitialResult(graph);

    // Apply coarsening if ratio < 1
    if (this.config.coarseningRatio < 1.0) {
      result = this.applyCoarsening(result.compressedGraph, this.config.coarseningRatio);
    }

    // Apply sparsification if ratio < 1
    if (this.config.sparsificationRatio < 1.0) {
      result = this.applySparsification(result, this.config.sparsificationRatio);
    }

    // Update statistics
    result.stats = this.calculateStats(graph, result.compressedGraph);

    return result;
  }

  /**
   * Create initial compression result (identity mapping)
   */
  private createInitialResult(graph: GraphData): CompressionResult {
    const nodeMapping = new Map<number, number>();
    const reverseMapping = new Map<number, number[]>();

    for (let i = 0; i < graph.numNodes; i++) {
      nodeMapping.set(i, i);
      reverseMapping.set(i, [i]);
    }

    return {
      compressedGraph: graph,
      nodeMapping,
      reverseMapping,
      stats: this.calculateStats(graph, graph),
    };
  }

  /**
   * Apply graph coarsening
   */
  private applyCoarsening(
    graph: GraphData,
    ratio: number
  ): CompressionResult {
    switch (this.config.coarseningMethod) {
      case 'heavy-edge':
        return this.heavyEdgeMatching(graph, ratio);
      case 'variation-neighborhoods':
        return this.variationNeighborhoods(graph, ratio);
      case 'random':
        return this.randomCoarsening(graph, ratio);
      default:
        return this.heavyEdgeMatching(graph, ratio);
    }
  }

  /**
   * Heavy Edge Matching coarsening
   * Groups nodes by matching them along heavy (high-weight) edges
   */
  private heavyEdgeMatching(
    graph: GraphData,
    ratio: number
  ): CompressionResult {
    const numNodes = graph.numNodes;
    const targetNodes = Math.max(2, Math.floor(numNodes * ratio));

    // Build adjacency with edge weights
    const adjacency = this.buildWeightedAdjacency(graph);

    // Matching: pair nodes along heaviest edges
    const matched = new Set<number>();
    const nodeGroups: number[][] = [];
    const nodeOrder = this.getNodeOrderByDegree(adjacency);

    for (const node of nodeOrder) {
      if (matched.has(node)) continue;

      // Find best unmatched neighbor (heaviest edge)
      let bestNeighbor: number | null = null;
      let bestWeight = -Infinity;

      const neighbors = adjacency.get(node);
      if (neighbors) {
        for (const [neighbor, weight] of neighbors) {
          if (!matched.has(neighbor) && weight > bestWeight) {
            bestWeight = weight;
            bestNeighbor = neighbor;
          }
        }
      }

      if (bestNeighbor !== null) {
        nodeGroups.push([node, bestNeighbor]);
        matched.add(node);
        matched.add(bestNeighbor);
      } else {
        nodeGroups.push([node]);
        matched.add(node);
      }

      // Stop if we've reached target size
      if (nodeGroups.length >= targetNodes) break;
    }

    // Add remaining unmatched nodes
    for (let i = 0; i < numNodes; i++) {
      if (!matched.has(i)) {
        nodeGroups.push([i]);
      }
    }

    return this.buildCoarsenedGraph(graph, nodeGroups);
  }

  /**
   * Variation Neighborhoods coarsening
   * Groups nodes that have similar neighborhoods
   */
  private variationNeighborhoods(
    graph: GraphData,
    ratio: number
  ): CompressionResult {
    const numNodes = graph.numNodes;
    const targetNodes = Math.max(2, Math.floor(numNodes * ratio));

    // Build adjacency
    const adjacency = this.buildAdjacency(graph);

    // Compute neighborhood signatures for each node
    const signatures = new Map<number, Set<number>>();
    for (let i = 0; i < numNodes; i++) {
      const sig = new Set<number>();
      const neighbors = adjacency.get(i);
      if (neighbors) {
        for (const neighbor of neighbors) {
          sig.add(neighbor);
        }
      }
      signatures.set(i, sig);
    }

    // Group nodes with similar neighborhoods
    const nodeGroups: number[][] = [];
    const assigned = new Set<number>();

    for (let i = 0; i < numNodes && nodeGroups.length < targetNodes; i++) {
      if (assigned.has(i)) continue;

      const group: number[] = [i];
      assigned.add(i);

      const sig1 = signatures.get(i)!;

      // Find similar nodes
      for (let j = i + 1; j < numNodes; j++) {
        if (assigned.has(j)) continue;

        const sig2 = signatures.get(j)!;
        const similarity = this.jaccardSimilarity(sig1, sig2);

        if (similarity > 0.5) {
          // Threshold for grouping
          group.push(j);
          assigned.add(j);

          if (group.length >= 3) break; // Limit group size
        }
      }

      nodeGroups.push(group);
    }

    // Add remaining nodes
    for (let i = 0; i < numNodes; i++) {
      if (!assigned.has(i)) {
        nodeGroups.push([i]);
      }
    }

    return this.buildCoarsenedGraph(graph, nodeGroups);
  }

  /**
   * Random coarsening (baseline)
   */
  private randomCoarsening(
    graph: GraphData,
    ratio: number
  ): CompressionResult {
    const numNodes = graph.numNodes;
    const targetNodes = Math.max(2, Math.floor(numNodes * ratio));

    // Randomly assign nodes to groups
    const nodeGroups: number[][] = [];
    const shuffled = Array.from({ length: numNodes }, (_, i) => i);
    this.shuffle(shuffled);

    const groupSize = Math.ceil(numNodes / targetNodes);
    for (let i = 0; i < shuffled.length; i += groupSize) {
      nodeGroups.push(shuffled.slice(i, i + groupSize));
    }

    return this.buildCoarsenedGraph(graph, nodeGroups);
  }

  /**
   * Build coarsened graph from node groups
   */
  private buildCoarsenedGraph(
    graph: GraphData,
    nodeGroups: number[][]
  ): CompressionResult {
    const numCoarsened = nodeGroups.length;
    const numFeatures = graph.numFeatures;

    // Build mappings
    const nodeMapping = new Map<number, number>();
    const reverseMapping = new Map<number, number[]>();

    for (let i = 0; i < nodeGroups.length; i++) {
      const group = nodeGroups[i]!;
      reverseMapping.set(i, group);
      for (const node of group) {
        nodeMapping.set(node, i);
      }
    }

    // Aggregate features (mean pooling)
    const coarsenedFeatures = new Float32Array(numCoarsened * numFeatures);

    for (let i = 0; i < nodeGroups.length; i++) {
      const group = nodeGroups[i]!;

      for (let f = 0; f < numFeatures; f++) {
        let sum = 0;
        for (const node of group) {
          sum += graph.x.data[node * numFeatures + f] ?? 0;
        }
        coarsenedFeatures[i * numFeatures + f] = sum / group.length;
      }
    }

    // Build coarsened edges
    const edgeSet = new Set<string>();
    const edgeSources: number[] = [];
    const edgeTargets: number[] = [];

    if (graph.edgeIndex) {
      const numEdges = graph.numEdges;
      for (let e = 0; e < numEdges; e++) {
        const src = graph.edgeIndex[e] ?? 0;
        const tgt = graph.edgeIndex[numEdges + e] ?? 0;

        const coarseSrc = nodeMapping.get(src);
        const coarseTgt = nodeMapping.get(tgt);

        if (
          coarseSrc !== undefined &&
          coarseTgt !== undefined &&
          coarseSrc !== coarseTgt
        ) {
          const key = `${coarseSrc}-${coarseTgt}`;
          if (!edgeSet.has(key)) {
            edgeSet.add(key);
            edgeSources.push(coarseSrc);
            edgeTargets.push(coarseTgt);
          }
        }
      }
    }

    const edgeIndex = new Uint32Array(edgeSources.length * 2);
    for (let i = 0; i < edgeSources.length; i++) {
      edgeIndex[i] = edgeSources[i] ?? 0;
      edgeIndex[edgeSources.length + i] = edgeTargets[i] ?? 0;
    }

    // Create coarsened graph
    const compressedGraph = new GraphData({
      x: coarsenedFeatures,
      numNodes: numCoarsened,
      numFeatures,
      edgeIndex,
      numEdges: edgeSources.length,
    });

    return {
      compressedGraph,
      nodeMapping,
      reverseMapping,
      stats: this.calculateStats(graph, compressedGraph),
    };
  }

  /**
   * Apply graph sparsification
   */
  private applySparsification(
    result: CompressionResult,
    ratio: number
  ): CompressionResult {
    const graph = result.compressedGraph;
    if (!graph.edgeIndex || graph.numEdges === 0) {
      return result;
    }

    const numEdges = graph.numEdges;
    const targetEdges = Math.max(graph.numNodes - 1, Math.floor(numEdges * ratio));

    let keptEdges: [number, number][];

    switch (this.config.sparsificationMethod) {
      case 'importance':
        keptEdges = this.importanceBasedSparsification(graph, targetEdges);
        break;
      case 'spanning-tree':
        keptEdges = this.spanningTreeSparsification(graph, targetEdges);
        break;
      case 'random':
      default:
        keptEdges = this.randomSparsification(graph, targetEdges);
    }

    // Build new edge index
    const newEdgeIndex = new Uint32Array(keptEdges.length * 2);
    for (let i = 0; i < keptEdges.length; i++) {
      const edge = keptEdges[i]!;
      newEdgeIndex[i] = edge[0];
      newEdgeIndex[keptEdges.length + i] = edge[1];
    }

    // Create sparsified graph
    const sparsifiedGraph = new GraphData({
      x: graph.x.data,
      numNodes: graph.numNodes,
      numFeatures: graph.numFeatures,
      edgeIndex: newEdgeIndex,
      numEdges: keptEdges.length,
    });

    return {
      ...result,
      compressedGraph: sparsifiedGraph,
      stats: this.calculateStats(graph, sparsifiedGraph),
    };
  }

  /**
   * Random edge sparsification
   */
  private randomSparsification(
    graph: GraphData,
    targetEdges: number
  ): [number, number][] {
    const edges: [number, number][] = [];
    const numEdges = graph.numEdges;

    for (let i = 0; i < numEdges; i++) {
      edges.push([
        graph.edgeIndex![i] ?? 0,
        graph.edgeIndex![numEdges + i] ?? 0,
      ]);
    }

    this.shuffle(edges);
    return edges.slice(0, targetEdges);
  }

  /**
   * Importance-based sparsification (keep high-degree node edges)
   */
  private importanceBasedSparsification(
    graph: GraphData,
    targetEdges: number
  ): [number, number][] {
    const numEdges = graph.numEdges;
    const degrees = new Map<number, number>();

    // Compute node degrees
    for (let i = 0; i < numEdges; i++) {
      const src = graph.edgeIndex![i] ?? 0;
      const tgt = graph.edgeIndex![numEdges + i] ?? 0;
      degrees.set(src, (degrees.get(src) ?? 0) + 1);
      degrees.set(tgt, (degrees.get(tgt) ?? 0) + 1);
    }

    // Score edges by endpoint degrees
    const edges: { edge: [number, number]; score: number }[] = [];
    for (let i = 0; i < numEdges; i++) {
      const src = graph.edgeIndex![i] ?? 0;
      const tgt = graph.edgeIndex![numEdges + i] ?? 0;
      const score = (degrees.get(src) ?? 0) + (degrees.get(tgt) ?? 0);
      edges.push({ edge: [src, tgt], score });
    }

    // Sort by score (descending)
    edges.sort((a, b) => b.score - a.score);

    return edges.slice(0, targetEdges).map((e) => e.edge);
  }

  /**
   * Spanning tree-based sparsification (keep connectivity + random extras)
   */
  private spanningTreeSparsification(
    graph: GraphData,
    targetEdges: number
  ): [number, number][] {
    const numNodes = graph.numNodes;
    const numEdges = graph.numEdges;

    // Build spanning tree using union-find
    const parent = Array.from({ length: numNodes }, (_, i) => i);

    const find = (x: number): number => {
      if (parent[x] !== x) {
        parent[x] = find(parent[x] ?? x);
      }
      return parent[x] ?? x;
    };

    const union = (x: number, y: number): boolean => {
      const px = find(x);
      const py = find(y);
      if (px === py) return false;
      parent[px] = py;
      return true;
    };

    const spanningTree: [number, number][] = [];
    const nonTreeEdges: [number, number][] = [];

    // Randomly shuffle edges
    const allEdges: [number, number][] = [];
    for (let i = 0; i < numEdges; i++) {
      allEdges.push([
        graph.edgeIndex![i] ?? 0,
        graph.edgeIndex![numEdges + i] ?? 0,
      ]);
    }
    this.shuffle(allEdges);

    // Build spanning tree
    for (const edge of allEdges) {
      if (union(edge[0], edge[1])) {
        spanningTree.push(edge);
      } else {
        nonTreeEdges.push(edge);
      }
    }

    // Add extra edges up to target
    const extraNeeded = Math.max(0, targetEdges - spanningTree.length);
    this.shuffle(nonTreeEdges);
    const extraEdges = nonTreeEdges.slice(0, extraNeeded);

    return [...spanningTree, ...extraEdges];
  }

  /**
   * Quantize node features
   */
  quantizeFeatures(graph: GraphData): QuantizedTensor {
    const data = graph.x.data;
    const bits = this.config.quantizationBits;

    // Find min/max for scaling
    let min = Infinity;
    let max = -Infinity;
    for (let i = 0; i < data.length; i++) {
      const val = data[i] ?? 0;
      min = Math.min(min, val);
      max = Math.max(max, val);
    }

    const range = max - min || 1;
    const maxQuantized = (1 << bits) - 1;
    const scale = range / maxQuantized;
    const zeroPoint = min;

    let quantizedData: Uint8Array | Uint16Array | Float32Array;

    if (bits === 8) {
      quantizedData = new Uint8Array(data.length);
      for (let i = 0; i < data.length; i++) {
        const val = data[i] ?? 0;
        quantizedData[i] = Math.round((val - zeroPoint) / scale);
      }
    } else if (bits === 16) {
      quantizedData = new Uint16Array(data.length);
      for (let i = 0; i < data.length; i++) {
        const val = data[i] ?? 0;
        quantizedData[i] = Math.round((val - zeroPoint) / scale);
      }
    } else {
      quantizedData = new Float32Array(data);
    }

    return {
      data: quantizedData,
      scale,
      zeroPoint,
      shape: [...graph.x.shape],
      bits,
    };
  }

  /**
   * Dequantize tensor back to float32
   */
  dequantize(quantized: QuantizedTensor): Tensor {
    const { data, scale, zeroPoint, shape, bits } = quantized;

    if (bits === 32) {
      return new Tensor(data as Float32Array, shape);
    }

    const floatData = new Float32Array(data.length);
    for (let i = 0; i < data.length; i++) {
      floatData[i] = (data[i] ?? 0) * scale + zeroPoint;
    }

    return new Tensor(floatData, shape);
  }

  /**
   * Create delta encoding for temporal graph updates
   */
  createDelta(
    baseGraph: GraphData,
    newGraph: GraphData
  ): DeltaEncodedGraph {
    const baseNodes = baseGraph.numNodes;
    const newNodes = newGraph.numNodes;

    // Find added/removed nodes
    const addedIndices: number[] = [];
    const removedNodes: number[] = [];

    if (newNodes > baseNodes) {
      for (let i = baseNodes; i < newNodes; i++) {
        addedIndices.push(i);
      }
    } else if (newNodes < baseNodes) {
      for (let i = newNodes; i < baseNodes; i++) {
        removedNodes.push(i);
      }
    }

    // Extract added node features
    const addedFeatures = new Float32Array(addedIndices.length * newGraph.numFeatures);
    for (let i = 0; i < addedIndices.length; i++) {
      const nodeIdx = addedIndices[i]!;
      for (let f = 0; f < newGraph.numFeatures; f++) {
        addedFeatures[i * newGraph.numFeatures + f] =
          newGraph.x.data[nodeIdx * newGraph.numFeatures + f] ?? 0;
      }
    }

    // Find edge differences
    const baseEdgeSet = new Set<string>();
    const newEdgeSet = new Set<string>();

    if (baseGraph.edgeIndex) {
      for (let i = 0; i < baseGraph.numEdges; i++) {
        const src = baseGraph.edgeIndex[i] ?? 0;
        const tgt = baseGraph.edgeIndex[baseGraph.numEdges + i] ?? 0;
        baseEdgeSet.add(`${src}-${tgt}`);
      }
    }

    if (newGraph.edgeIndex) {
      for (let i = 0; i < newGraph.numEdges; i++) {
        const src = newGraph.edgeIndex[i] ?? 0;
        const tgt = newGraph.edgeIndex[newGraph.numEdges + i] ?? 0;
        newEdgeSet.add(`${src}-${tgt}`);
      }
    }

    // Added edges
    const addedEdges: [number, number][] = [];
    for (const edge of newEdgeSet) {
      if (!baseEdgeSet.has(edge)) {
        const [src, tgt] = edge.split('-').map(Number);
        addedEdges.push([src ?? 0, tgt ?? 0]);
      }
    }

    // Removed edges (as indices)
    const removedEdges: number[] = [];
    let edgeIdx = 0;
    for (const edge of baseEdgeSet) {
      if (!newEdgeSet.has(edge)) {
        removedEdges.push(edgeIdx);
      }
      edgeIdx++;
    }

    return {
      baseGraph,
      addedNodes: {
        features: addedFeatures,
        indices: addedIndices,
      },
      removedNodes,
      addedEdges,
      removedEdges,
      timestamp: Date.now(),
    };
  }

  /**
   * Apply delta to base graph
   */
  applyDelta(delta: DeltaEncodedGraph): GraphData {
    const { baseGraph, addedNodes, removedNodes, addedEdges, removedEdges } = delta;

    // Calculate new node count
    const newNumNodes =
      baseGraph.numNodes + addedNodes.indices.length - removedNodes.length;
    const numFeatures = baseGraph.numFeatures;

    // Create new feature array
    const removedSet = new Set(removedNodes);
    const newFeatures = new Float32Array(newNumNodes * numFeatures);

    // Copy existing nodes (excluding removed)
    let newIdx = 0;
    const oldToNew = new Map<number, number>();

    for (let i = 0; i < baseGraph.numNodes; i++) {
      if (!removedSet.has(i)) {
        for (let f = 0; f < numFeatures; f++) {
          newFeatures[newIdx * numFeatures + f] =
            baseGraph.x.data[i * numFeatures + f] ?? 0;
        }
        oldToNew.set(i, newIdx);
        newIdx++;
      }
    }

    // Add new nodes
    for (let i = 0; i < addedNodes.indices.length; i++) {
      for (let f = 0; f < numFeatures; f++) {
        newFeatures[newIdx * numFeatures + f] =
          addedNodes.features[i * numFeatures + f] ?? 0;
      }
      oldToNew.set(addedNodes.indices[i] ?? 0, newIdx);
      newIdx++;
    }

    // Build new edge list
    const removedEdgeSet = new Set(removedEdges);
    const newEdgeSources: number[] = [];
    const newEdgeTargets: number[] = [];

    // Copy existing edges (excluding removed)
    if (baseGraph.edgeIndex) {
      for (let i = 0; i < baseGraph.numEdges; i++) {
        if (!removedEdgeSet.has(i)) {
          const src = baseGraph.edgeIndex[i] ?? 0;
          const tgt = baseGraph.edgeIndex[baseGraph.numEdges + i] ?? 0;

          const newSrc = oldToNew.get(src);
          const newTgt = oldToNew.get(tgt);

          if (newSrc !== undefined && newTgt !== undefined) {
            newEdgeSources.push(newSrc);
            newEdgeTargets.push(newTgt);
          }
        }
      }
    }

    // Add new edges
    for (const [src, tgt] of addedEdges) {
      const newSrc = oldToNew.get(src);
      const newTgt = oldToNew.get(tgt);

      if (newSrc !== undefined && newTgt !== undefined) {
        newEdgeSources.push(newSrc);
        newEdgeTargets.push(newTgt);
      }
    }

    const newEdgeIndex = new Uint32Array(newEdgeSources.length * 2);
    for (let i = 0; i < newEdgeSources.length; i++) {
      newEdgeIndex[i] = newEdgeSources[i] ?? 0;
      newEdgeIndex[newEdgeSources.length + i] = newEdgeTargets[i] ?? 0;
    }

    return new GraphData({
      x: newFeatures,
      numNodes: newNumNodes,
      numFeatures,
      edgeIndex: newEdgeIndex,
      numEdges: newEdgeSources.length,
    });
  }

  /**
   * Serialize graph to compact binary format
   */
  toBinary(graph: GraphData): BinaryGraph {
    // Header: [version, numNodes, numFeatures, numEdges, hasLabels]
    const header = new ArrayBuffer(20);
    const headerView = new DataView(header);
    headerView.setUint32(0, 1, true); // Version
    headerView.setUint32(4, graph.numNodes, true);
    headerView.setUint32(8, graph.numFeatures, true);
    headerView.setUint32(12, graph.numEdges, true);
    headerView.setUint32(16, graph.y ? 1 : 0, true);

    // Features (quantized if configured)
    let features: ArrayBuffer;
    if (this.config.quantizationBits < 32) {
      const quantized = this.quantizeFeatures(graph);
      features = quantized.data.buffer.slice(0) as ArrayBuffer;
    } else {
      features = graph.x.data.buffer.slice(0) as ArrayBuffer;
    }

    // Edge index
    const edgeIndex = graph.edgeIndex
      ? graph.edgeIndex.buffer.slice(0) as ArrayBuffer
      : new ArrayBuffer(0);

    // Labels (if present)
    const labels = graph.y ? graph.y.data.buffer.slice(0) as ArrayBuffer : undefined;

    const totalBytes =
      header.byteLength +
      features.byteLength +
      edgeIndex.byteLength +
      (labels?.byteLength ?? 0);

    return {
      header,
      features,
      edgeIndex,
      labels,
      totalBytes,
    };
  }

  /**
   * Deserialize binary format back to graph
   */
  fromBinary(binary: BinaryGraph): GraphData {
    const headerView = new DataView(binary.header);
    // const version = headerView.getUint32(0, true);
    const numNodes = headerView.getUint32(4, true);
    const numFeatures = headerView.getUint32(8, true);
    const numEdges = headerView.getUint32(12, true);
    const hasLabels = headerView.getUint32(16, true) === 1;

    // Reconstruct features
    const features = new Float32Array(binary.features);

    // Reconstruct edge index (empty array if no edges)
    const edgeIndex = numEdges > 0
      ? new Uint32Array(binary.edgeIndex)
      : new Uint32Array(0);

    // Reconstruct labels
    const y = hasLabels && binary.labels
      ? new Float32Array(binary.labels)
      : undefined;

    return new GraphData({
      x: features,
      numNodes,
      numFeatures,
      edgeIndex,
      numEdges,
      ...(y ? { y } : {}),
    });
  }

  // Helper methods

  private buildAdjacency(graph: GraphData): Map<number, Set<number>> {
    const adjacency = new Map<number, Set<number>>();

    for (let i = 0; i < graph.numNodes; i++) {
      adjacency.set(i, new Set());
    }

    if (graph.edgeIndex) {
      const numEdges = graph.numEdges;
      for (let i = 0; i < numEdges; i++) {
        const src = graph.edgeIndex[i] ?? 0;
        const tgt = graph.edgeIndex[numEdges + i] ?? 0;
        adjacency.get(src)?.add(tgt);
        adjacency.get(tgt)?.add(src);
      }
    }

    return adjacency;
  }

  private buildWeightedAdjacency(
    graph: GraphData
  ): Map<number, Map<number, number>> {
    const adjacency = new Map<number, Map<number, number>>();

    for (let i = 0; i < graph.numNodes; i++) {
      adjacency.set(i, new Map());
    }

    if (graph.edgeIndex) {
      const numEdges = graph.numEdges;
      for (let i = 0; i < numEdges; i++) {
        const src = graph.edgeIndex[i] ?? 0;
        const tgt = graph.edgeIndex[numEdges + i] ?? 0;

        // Use feature similarity as edge weight
        let weight = 1.0;
        if (graph.x) {
          const numFeatures = graph.numFeatures;
          let dot = 0;
          let norm1 = 0;
          let norm2 = 0;

          for (let f = 0; f < numFeatures; f++) {
            const v1 = graph.x.data[src * numFeatures + f] ?? 0;
            const v2 = graph.x.data[tgt * numFeatures + f] ?? 0;
            dot += v1 * v2;
            norm1 += v1 * v1;
            norm2 += v2 * v2;
          }

          const denom = Math.sqrt(norm1) * Math.sqrt(norm2);
          if (denom > 0) {
            weight = dot / denom;
          }
        }

        adjacency.get(src)?.set(tgt, weight);
        adjacency.get(tgt)?.set(src, weight);
      }
    }

    return adjacency;
  }

  private getNodeOrderByDegree(
    adjacency: Map<number, Map<number, number>>
  ): number[] {
    const nodes = Array.from(adjacency.keys());
    nodes.sort((a, b) => {
      const degA = adjacency.get(a)?.size ?? 0;
      const degB = adjacency.get(b)?.size ?? 0;
      return degB - degA;
    });
    return nodes;
  }

  private jaccardSimilarity(set1: Set<number>, set2: Set<number>): number {
    const intersection = new Set([...set1].filter((x) => set2.has(x)));
    const union = new Set([...set1, ...set2]);

    if (union.size === 0) return 0;
    return intersection.size / union.size;
  }

  private shuffle<T>(array: T[]): void {
    for (let i = array.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      const temp = array[i]!;
      array[i] = array[j]!;
      array[j] = temp;
    }
  }

  private calculateStats(
    original: GraphData,
    compressed: GraphData
  ): CompressionStats {
    const originalMemory =
      original.x.data.byteLength +
      (original.edgeIndex?.byteLength ?? 0) +
      (original.y?.data.byteLength ?? 0);

    const compressedMemory =
      compressed.x.data.byteLength +
      (compressed.edgeIndex?.byteLength ?? 0) +
      (compressed.y?.data.byteLength ?? 0);

    return {
      originalNodes: original.numNodes,
      compressedNodes: compressed.numNodes,
      originalEdges: original.numEdges,
      compressedEdges: compressed.numEdges,
      nodeCompressionRatio: original.numNodes / Math.max(1, compressed.numNodes),
      edgeCompressionRatio: original.numEdges / Math.max(1, compressed.numEdges),
      originalMemory,
      compressedMemory,
      overallCompressionRatio: originalMemory / Math.max(1, compressedMemory),
    };
  }
}

/**
 * Convenience function to compress a graph
 */
export function compressGraph(
  graph: GraphData,
  config?: CompressionConfig
): CompressionResult {
  const compressor = new GraphCompressor(config);
  return compressor.compress(graph);
}

/**
 * Convenience function to quantize graph features
 */
export function quantizeGraphFeatures(
  graph: GraphData,
  bits: 8 | 16 | 32 = 8
): QuantizedTensor {
  const compressor = new GraphCompressor({ quantizationBits: bits });
  return compressor.quantizeFeatures(graph);
}

/**
 * Convenience function to serialize graph to binary
 */
export function graphToBinary(
  graph: GraphData,
  config?: CompressionConfig
): BinaryGraph {
  const compressor = new GraphCompressor(config);
  return compressor.toBinary(graph);
}

/**
 * Convenience function to deserialize binary to graph
 */
export function binaryToGraph(binary: BinaryGraph): GraphData {
  const compressor = new GraphCompressor();
  return compressor.fromBinary(binary);
}
