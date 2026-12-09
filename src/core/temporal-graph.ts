/**
 * BrowserGNN by Dr. Lee
 * Temporal Graph Data Structure
 *
 * Handles dynamic/temporal graphs where edges and nodes have timestamps.
 * Supports temporal sampling, snapshot creation, and temporal neighborhoods.
 */

import { Tensor } from './tensor';
import { GraphData, type GraphDataConfig } from './graph';

/**
 * Temporal edge with timestamp
 */
export interface TemporalEdge {
  src: number;
  dst: number;
  timestamp: number;
  features?: Float32Array;
}

/**
 * Temporal node event
 */
export interface TemporalNodeEvent {
  nodeId: number;
  timestamp: number;
  features?: Float32Array;
  eventType?: 'appear' | 'update' | 'disappear';
}

/**
 * Configuration for temporal graph
 */
export interface TemporalGraphConfig {
  /** Node features [numNodes, numFeatures] */
  nodeFeatures?: Float32Array | Tensor;
  /** Number of nodes */
  numNodes: number;
  /** Number of node features */
  numFeatures?: number;
  /** Temporal edges with timestamps */
  edges?: TemporalEdge[];
  /** Node events with timestamps */
  nodeEvents?: TemporalNodeEvent[];
  /** Edge feature dimension */
  edgeFeatureDim?: number;
}

/**
 * Temporal Snapshot - a static graph at a specific time point
 */
export interface TemporalSnapshot {
  graph: GraphData;
  timestamp: number;
  nodeMapping: Map<number, number>;
  activeNodes: Set<number>;
}

/**
 * Temporal neighborhood
 */
export interface TemporalNeighborhood {
  neighbors: number[];
  timestamps: number[];
  edgeFeatures?: Float32Array[];
}

/**
 * Temporal Graph Data Structure
 *
 * Supports graphs where edges have timestamps, enabling temporal analysis
 * and dynamic graph learning (e.g., for link prediction over time).
 */
export class TemporalGraphData {
  private nodeFeatures: Tensor;
  private edges: TemporalEdge[];
  private nodeEvents: TemporalNodeEvent[];
  private numNodes: number;
  private numFeatures: number;
  private edgeFeatureDim: number;

  // Cached sorted edges by timestamp
  private sortedEdges: TemporalEdge[] | null = null;
  // Time-indexed edge lookup
  private edgeIndex: Map<number, number[]> = new Map();
  // Reverse edge lookup (dst -> src edges)
  private reverseEdgeIndex: Map<number, number[]> = new Map();

  constructor(config: TemporalGraphConfig) {
    this.numNodes = config.numNodes;
    this.numFeatures = config.numFeatures ?? 0;
    this.edgeFeatureDim = config.edgeFeatureDim ?? 0;
    this.edges = config.edges ?? [];
    this.nodeEvents = config.nodeEvents ?? [];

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

    // Build indices
    this.buildIndices();
  }

  /**
   * Build edge indices for efficient lookup
   */
  private buildIndices(): void {
    this.edgeIndex.clear();
    this.reverseEdgeIndex.clear();

    for (let i = 0; i < this.edges.length; i++) {
      const edge = this.edges[i];
      if (!edge) continue;

      // Forward index (src -> edge indices)
      if (!this.edgeIndex.has(edge.src)) {
        this.edgeIndex.set(edge.src, []);
      }
      this.edgeIndex.get(edge.src)!.push(i);

      // Reverse index (dst -> edge indices)
      if (!this.reverseEdgeIndex.has(edge.dst)) {
        this.reverseEdgeIndex.set(edge.dst, []);
      }
      this.reverseEdgeIndex.get(edge.dst)!.push(i);
    }
  }

  /**
   * Add a temporal edge
   */
  addEdge(src: number, dst: number, timestamp: number, features?: Float32Array): void {
    const edge: TemporalEdge = { src, dst, timestamp, features };
    const idx = this.edges.length;
    this.edges.push(edge);

    // Update indices
    if (!this.edgeIndex.has(src)) {
      this.edgeIndex.set(src, []);
    }
    this.edgeIndex.get(src)!.push(idx);

    if (!this.reverseEdgeIndex.has(dst)) {
      this.reverseEdgeIndex.set(dst, []);
    }
    this.reverseEdgeIndex.get(dst)!.push(idx);

    // Invalidate sorted cache
    this.sortedEdges = null;
  }

  /**
   * Add a node event
   */
  addNodeEvent(nodeId: number, timestamp: number, features?: Float32Array, eventType?: 'appear' | 'update' | 'disappear'): void {
    this.nodeEvents.push({ nodeId, timestamp, features, eventType });
  }

  /**
   * Get all edges sorted by timestamp
   */
  getSortedEdges(): TemporalEdge[] {
    if (!this.sortedEdges) {
      this.sortedEdges = [...this.edges].sort((a, b) => a.timestamp - b.timestamp);
    }
    return this.sortedEdges;
  }

  /**
   * Get edges before a given timestamp
   */
  getEdgesBefore(timestamp: number): TemporalEdge[] {
    return this.getSortedEdges().filter(e => e.timestamp < timestamp);
  }

  /**
   * Get edges in a time window
   */
  getEdgesInWindow(startTime: number, endTime: number): TemporalEdge[] {
    return this.getSortedEdges().filter(e => e.timestamp >= startTime && e.timestamp < endTime);
  }

  /**
   * Get temporal neighborhood of a node before a given timestamp
   */
  getTemporalNeighborhood(
    nodeId: number,
    timestamp: number,
    numNeighbors: number = 10,
    direction: 'in' | 'out' | 'both' = 'in'
  ): TemporalNeighborhood {
    const neighbors: number[] = [];
    const timestamps: number[] = [];
    const edgeFeatures: Float32Array[] = [];

    // Get relevant edge indices
    let edgeIndices: number[] = [];
    if (direction === 'in' || direction === 'both') {
      const inEdges = this.reverseEdgeIndex.get(nodeId) ?? [];
      edgeIndices.push(...inEdges);
    }
    if (direction === 'out' || direction === 'both') {
      const outEdges = this.edgeIndex.get(nodeId) ?? [];
      edgeIndices.push(...outEdges);
    }

    // Filter edges before timestamp and sort by recency
    const validEdges = edgeIndices
      .map(idx => this.edges[idx]!)
      .filter(e => e && e.timestamp < timestamp)
      .sort((a, b) => b.timestamp - a.timestamp)
      .slice(0, numNeighbors);

    for (const edge of validEdges) {
      const neighborId = edge.dst === nodeId ? edge.src : edge.dst;
      neighbors.push(neighborId);
      timestamps.push(edge.timestamp);
      if (edge.features) {
        edgeFeatures.push(edge.features);
      }
    }

    return {
      neighbors,
      timestamps,
      edgeFeatures: edgeFeatures.length > 0 ? edgeFeatures : undefined,
    };
  }

  /**
   * Create a static snapshot at a given timestamp
   */
  createSnapshot(timestamp: number): TemporalSnapshot {
    const edges = this.getEdgesBefore(timestamp);

    // Find active nodes
    const activeNodes = new Set<number>();
    for (const edge of edges) {
      activeNodes.add(edge.src);
      activeNodes.add(edge.dst);
    }

    // Create node mapping
    const nodeMapping = new Map<number, number>();
    let idx = 0;
    for (const node of activeNodes) {
      nodeMapping.set(node, idx++);
    }

    // Build edge index
    const numActiveNodes = activeNodes.size;
    const numEdges = edges.length;
    const edgeIndexData = new Uint32Array(numEdges * 2);

    for (let i = 0; i < edges.length; i++) {
      const edge = edges[i]!;
      edgeIndexData[i] = nodeMapping.get(edge.src) ?? 0;
      edgeIndexData[numEdges + i] = nodeMapping.get(edge.dst) ?? 0;
    }

    // Extract features for active nodes
    const activeFeatures = new Float32Array(numActiveNodes * this.numFeatures);
    for (const [originalId, newId] of nodeMapping) {
      for (let f = 0; f < this.numFeatures; f++) {
        activeFeatures[newId * this.numFeatures + f] =
          this.nodeFeatures.data[originalId * this.numFeatures + f] ?? 0;
      }
    }

    const graph = new GraphData({
      x: activeFeatures,
      numNodes: numActiveNodes,
      numFeatures: this.numFeatures,
      edgeIndex: edgeIndexData,
      numEdges,
    });

    return {
      graph,
      timestamp,
      nodeMapping,
      activeNodes,
    };
  }

  /**
   * Create multiple snapshots at regular intervals
   */
  createSnapshots(startTime: number, endTime: number, numSnapshots: number): TemporalSnapshot[] {
    const snapshots: TemporalSnapshot[] = [];
    const interval = (endTime - startTime) / numSnapshots;

    for (let i = 0; i < numSnapshots; i++) {
      const t = startTime + (i + 1) * interval;
      snapshots.push(this.createSnapshot(t));
    }

    return snapshots;
  }

  /**
   * Get time range of the temporal graph
   */
  getTimeRange(): { minTime: number; maxTime: number } {
    if (this.edges.length === 0) {
      return { minTime: 0, maxTime: 0 };
    }

    let minTime = Infinity;
    let maxTime = -Infinity;

    for (const edge of this.edges) {
      if (edge.timestamp < minTime) minTime = edge.timestamp;
      if (edge.timestamp > maxTime) maxTime = edge.timestamp;
    }

    return { minTime, maxTime };
  }

  /**
   * Sample temporal batches for training
   */
  sampleTemporalBatch(
    batchSize: number,
    timeWindow: number,
    negSampleRatio: number = 1
  ): {
    srcNodes: Uint32Array;
    dstNodes: Uint32Array;
    timestamps: Float32Array;
    labels: Float32Array;
    negDstNodes?: Uint32Array;
  } {
    const sortedEdges = this.getSortedEdges();
    const numEdges = sortedEdges.length;

    // Sample positive edges
    const posIndices: number[] = [];
    for (let i = 0; i < batchSize && i < numEdges; i++) {
      const idx = Math.floor(Math.random() * numEdges);
      posIndices.push(idx);
    }

    const actualBatchSize = posIndices.length;
    const totalSize = actualBatchSize * (1 + negSampleRatio);

    const srcNodes = new Uint32Array(totalSize);
    const dstNodes = new Uint32Array(totalSize);
    const timestamps = new Float32Array(totalSize);
    const labels = new Float32Array(totalSize);
    const negDstNodes = new Uint32Array(actualBatchSize * negSampleRatio);

    // Fill positive samples
    for (let i = 0; i < actualBatchSize; i++) {
      const edge = sortedEdges[posIndices[i] ?? 0]!;
      srcNodes[i] = edge.src;
      dstNodes[i] = edge.dst;
      timestamps[i] = edge.timestamp;
      labels[i] = 1;
    }

    // Fill negative samples
    for (let i = 0; i < actualBatchSize * negSampleRatio; i++) {
      const posIdx = i % actualBatchSize;
      const edge = sortedEdges[posIndices[posIdx] ?? 0]!;
      srcNodes[actualBatchSize + i] = edge.src;

      // Random negative destination
      let negDst = Math.floor(Math.random() * this.numNodes);
      while (negDst === edge.dst) {
        negDst = Math.floor(Math.random() * this.numNodes);
      }
      dstNodes[actualBatchSize + i] = negDst;
      negDstNodes[i] = negDst;
      timestamps[actualBatchSize + i] = edge.timestamp;
      labels[actualBatchSize + i] = 0;
    }

    return {
      srcNodes,
      dstNodes,
      timestamps,
      labels,
      negDstNodes,
    };
  }

  /**
   * Compute temporal encoding for timestamps
   */
  static computeTemporalEncoding(
    timestamps: Float32Array,
    dimension: number = 64
  ): Tensor {
    const numTimestamps = timestamps.length;
    const encoding = new Float32Array(numTimestamps * dimension);

    // Time2Vec style encoding
    for (let i = 0; i < numTimestamps; i++) {
      const t = timestamps[i] ?? 0;
      for (let d = 0; d < dimension; d++) {
        const freq = 1.0 / Math.pow(10000, (2 * Math.floor(d / 2)) / dimension);
        if (d % 2 === 0) {
          encoding[i * dimension + d] = Math.sin(t * freq);
        } else {
          encoding[i * dimension + d] = Math.cos(t * freq);
        }
      }
    }

    return new Tensor(encoding, [numTimestamps, dimension]);
  }

  // Getters
  get nodeFeaturesTensor(): Tensor { return this.nodeFeatures; }
  get allEdges(): TemporalEdge[] { return this.edges; }
  get allNodeEvents(): TemporalNodeEvent[] { return this.nodeEvents; }
  get totalNodes(): number { return this.numNodes; }
  get totalEdges(): number { return this.edges.length; }
  get featureDim(): number { return this.numFeatures; }
}

/**
 * Create a temporal graph from edge list with timestamps
 */
export function createTemporalGraph(
  numNodes: number,
  edges: Array<[number, number, number]>, // [src, dst, timestamp]
  nodeFeatures?: Float32Array,
  numFeatures?: number
): TemporalGraphData {
  const temporalEdges: TemporalEdge[] = edges.map(([src, dst, timestamp]) => ({
    src,
    dst,
    timestamp,
  }));

  return new TemporalGraphData({
    numNodes,
    numFeatures,
    nodeFeatures,
    edges: temporalEdges,
  });
}

/**
 * Generate random temporal graph for testing
 */
export function randomTemporalGraph(
  numNodes: number,
  numEdges: number,
  numFeatures: number = 16,
  timeRange: [number, number] = [0, 100]
): TemporalGraphData {
  const nodeFeatures = new Float32Array(numNodes * numFeatures);
  for (let i = 0; i < nodeFeatures.length; i++) {
    nodeFeatures[i] = Math.random() * 2 - 1;
  }

  const edges: TemporalEdge[] = [];
  for (let i = 0; i < numEdges; i++) {
    edges.push({
      src: Math.floor(Math.random() * numNodes),
      dst: Math.floor(Math.random() * numNodes),
      timestamp: timeRange[0] + Math.random() * (timeRange[1] - timeRange[0]),
    });
  }

  return new TemporalGraphData({
    numNodes,
    numFeatures,
    nodeFeatures,
    edges,
  });
}
