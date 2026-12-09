/**
 * BrowserGNN by Dr. Lee
 * Streaming Inference System
 *
 * Enables memory-efficient inference on large graphs or continuous data streams.
 * Processes graph data in chunks, supports real-time inference, and provides
 * progressive updates to predictions.
 *
 * Benefits:
 * - Memory-efficient processing of large graphs
 * - Real-time inference on streaming data
 * - Progressive prediction updates
 * - Configurable chunk sizes and update frequencies
 */

import { Tensor, Shape } from './tensor';
import { GraphData } from './graph';
import { Module } from '../nn';

/**
 * Configuration for streaming inference
 */
export interface StreamingConfig {
  /** Number of nodes to process per chunk (default: 1000) */
  chunkSize?: number;
  /** Number of hops for local neighborhood (default: 2) */
  numHops?: number;
  /** Enable overlap between chunks (default: true) */
  enableOverlap?: boolean;
  /** Overlap ratio when enabled (default: 0.1) */
  overlapRatio?: number;
  /** Callback for progress updates */
  onProgress?: (progress: number, processed: number, total: number) => void;
  /** Callback for chunk results */
  onChunkComplete?: (chunkResult: StreamingChunkResult) => void;
  /** Enable caching of intermediate results (default: true) */
  enableCache?: boolean;
  /** Maximum cache size in MB (default: 100) */
  maxCacheSize?: number;
}

/**
 * Result from processing a single chunk
 */
export interface StreamingChunkResult {
  /** Node indices processed in this chunk */
  nodeIndices: number[];
  /** Predictions for these nodes */
  predictions: Tensor;
  /** Processing time in milliseconds */
  processingTime: number;
  /** Chunk index */
  chunkIndex: number;
  /** Total number of chunks */
  totalChunks: number;
}

/**
 * Complete streaming inference result
 */
export interface StreamingResult {
  /** Full predictions tensor */
  predictions: Tensor;
  /** Total processing time in milliseconds */
  totalTime: number;
  /** Number of chunks processed */
  chunksProcessed: number;
  /** Average time per chunk */
  avgChunkTime: number;
  /** Peak memory usage estimate in bytes */
  peakMemoryEstimate: number;
}

/**
 * Node event for real-time streaming
 */
export interface NodeEvent {
  type: 'add' | 'update' | 'remove';
  nodeId: number;
  features?: Float32Array;
  edges?: Array<{ source: number; target: number }>;
  timestamp: number;
}

/**
 * Streaming inference state for incremental updates
 */
interface StreamingState {
  nodeFeatures: Map<number, Float32Array>;
  edges: Map<number, Set<number>>;
  predictions: Map<number, Float32Array>;
  lastUpdate: Map<number, number>;
  dirty: Set<number>;
}

/**
 * Streaming Inference Engine
 *
 * Example usage:
 * ```typescript
 * const engine = new StreamingInference(model, {
 *   chunkSize: 500,
 *   numHops: 2,
 *   onProgress: (p) => console.log(`${p}% complete`)
 * });
 *
 * // Process a large graph in chunks
 * const result = await engine.processGraph(largeGraph);
 *
 * // Or process in real-time
 * engine.startRealTime();
 * engine.addNode(nodeId, features, edges);
 * const prediction = engine.getPrediction(nodeId);
 * engine.stopRealTime();
 * ```
 */
export class StreamingInference {
  private model: Module;
  private config: Required<StreamingConfig>;
  private state: StreamingState;
  private cache: Map<string, Tensor>;
  private cacheSize: number = 0;
  private isRealTime: boolean = false;
  private updateQueue: NodeEvent[] = [];
  private processing: boolean = false;

  constructor(model: Module, config: StreamingConfig = {}) {
    this.model = model;
    this.config = {
      chunkSize: config.chunkSize ?? 1000,
      numHops: config.numHops ?? 2,
      enableOverlap: config.enableOverlap ?? true,
      overlapRatio: config.overlapRatio ?? 0.1,
      onProgress: config.onProgress ?? (() => {}),
      onChunkComplete: config.onChunkComplete ?? (() => {}),
      enableCache: config.enableCache ?? true,
      maxCacheSize: config.maxCacheSize ?? 100,
    };

    this.state = {
      nodeFeatures: new Map(),
      edges: new Map(),
      predictions: new Map(),
      lastUpdate: new Map(),
      dirty: new Set(),
    };

    this.cache = new Map();
  }

  /**
   * Process a large graph in chunks
   */
  async processGraph(graph: GraphData): Promise<StreamingResult> {
    const startTime = performance.now();
    const numNodes = graph.numNodes;
    const { chunkSize, enableOverlap, overlapRatio } = this.config;

    // Calculate chunks
    const effectiveChunkSize = enableOverlap
      ? Math.floor(chunkSize * (1 - overlapRatio))
      : chunkSize;
    const totalChunks = Math.ceil(numNodes / effectiveChunkSize);

    // Initialize result array
    const outputDim = this.estimateOutputDim(graph);
    const allPredictions = new Float32Array(numNodes * outputDim);
    const processingTimes: number[] = [];
    let peakMemory = 0;

    // Build adjacency for neighborhood lookup
    const adjacency = this.buildAdjacency(graph);

    // Process each chunk
    for (let chunkIdx = 0; chunkIdx < totalChunks; chunkIdx++) {
      const chunkStart = chunkIdx * effectiveChunkSize;
      const chunkEnd = Math.min(chunkStart + chunkSize, numNodes);

      // Get node indices for this chunk
      const nodeIndices: number[] = [];
      for (let i = chunkStart; i < chunkEnd; i++) {
        nodeIndices.push(i);
      }

      // Get extended neighborhood
      const extendedNodes = this.getExtendedNeighborhood(
        nodeIndices,
        adjacency,
        this.config.numHops
      );

      // Extract subgraph
      const subgraph = this.extractSubgraph(graph, extendedNodes);

      // Process chunk
      const chunkStartTime = performance.now();
      const chunkPredictions = this.model.forward(subgraph.x) as Tensor;
      const chunkTime = performance.now() - chunkStartTime;
      processingTimes.push(chunkTime);

      // Map predictions back to original indices
      const nodeToSubgraph = new Map<number, number>();
      extendedNodes.forEach((n, i) => nodeToSubgraph.set(n, i));

      for (let i = 0; i < nodeIndices.length; i++) {
        const nodeIdx = nodeIndices[i]!;
        const subgraphIdx = nodeToSubgraph.get(nodeIdx);
        if (subgraphIdx !== undefined) {
          for (let j = 0; j < outputDim; j++) {
            const srcIdx = subgraphIdx * outputDim + j;
            const dstIdx = nodeIdx * outputDim + j;
            allPredictions[dstIdx] = chunkPredictions.data[srcIdx] ?? 0;
          }
        }
      }

      // Estimate memory usage
      const memEstimate =
        subgraph.x.size * 4 + // Features
        (subgraph.edgeIndex?.size ?? 0) * 4 + // Edges
        chunkPredictions.size * 4; // Predictions
      peakMemory = Math.max(peakMemory, memEstimate);

      // Report progress
      const progress = ((chunkIdx + 1) / totalChunks) * 100;
      this.config.onProgress(progress, chunkIdx + 1, totalChunks);

      // Report chunk result
      const chunkResult: StreamingChunkResult = {
        nodeIndices,
        predictions: chunkPredictions,
        processingTime: chunkTime,
        chunkIndex: chunkIdx,
        totalChunks,
      };
      this.config.onChunkComplete(chunkResult);

      // Yield to allow UI updates
      await this.yieldToMain();
    }

    const totalTime = performance.now() - startTime;

    return {
      predictions: new Tensor(allPredictions, [numNodes, outputDim]),
      totalTime,
      chunksProcessed: totalChunks,
      avgChunkTime:
        processingTimes.reduce((a, b) => a + b, 0) / processingTimes.length,
      peakMemoryEstimate: peakMemory,
    };
  }

  /**
   * Process graph as an async generator (for streaming APIs)
   */
  async *processGraphStreaming(
    graph: GraphData
  ): AsyncGenerator<StreamingChunkResult> {
    const numNodes = graph.numNodes;
    const { chunkSize, enableOverlap, overlapRatio } = this.config;

    const effectiveChunkSize = enableOverlap
      ? Math.floor(chunkSize * (1 - overlapRatio))
      : chunkSize;
    const totalChunks = Math.ceil(numNodes / effectiveChunkSize);

    const adjacency = this.buildAdjacency(graph);

    for (let chunkIdx = 0; chunkIdx < totalChunks; chunkIdx++) {
      const chunkStart = chunkIdx * effectiveChunkSize;
      const chunkEnd = Math.min(chunkStart + chunkSize, numNodes);

      const nodeIndices: number[] = [];
      for (let i = chunkStart; i < chunkEnd; i++) {
        nodeIndices.push(i);
      }

      const extendedNodes = this.getExtendedNeighborhood(
        nodeIndices,
        adjacency,
        this.config.numHops
      );

      const subgraph = this.extractSubgraph(graph, extendedNodes);

      const chunkStartTime = performance.now();
      const chunkPredictions = this.model.forward(subgraph.x) as Tensor;
      const chunkTime = performance.now() - chunkStartTime;

      yield {
        nodeIndices,
        predictions: chunkPredictions,
        processingTime: chunkTime,
        chunkIndex: chunkIdx,
        totalChunks,
      };
    }
  }

  /**
   * Start real-time streaming mode
   */
  startRealTime(): void {
    this.isRealTime = true;
    this.processQueue();
  }

  /**
   * Stop real-time streaming mode
   */
  stopRealTime(): void {
    this.isRealTime = false;
  }

  /**
   * Add a node event to the stream
   */
  addEvent(event: NodeEvent): void {
    this.updateQueue.push(event);
    if (this.isRealTime && !this.processing) {
      this.processQueue();
    }
  }

  /**
   * Add a node to the streaming graph
   */
  addNode(
    nodeId: number,
    features: Float32Array,
    edges?: Array<{ source: number; target: number }>
  ): void {
    this.addEvent({
      type: 'add',
      nodeId,
      features,
      edges,
      timestamp: Date.now(),
    });
  }

  /**
   * Update a node's features
   */
  updateNode(nodeId: number, features: Float32Array): void {
    this.addEvent({
      type: 'update',
      nodeId,
      features,
      timestamp: Date.now(),
    });
  }

  /**
   * Remove a node from the streaming graph
   */
  removeNode(nodeId: number): void {
    this.addEvent({
      type: 'remove',
      nodeId,
      timestamp: Date.now(),
    });
  }

  /**
   * Get the latest prediction for a node
   */
  getPrediction(nodeId: number): Float32Array | null {
    return this.state.predictions.get(nodeId) ?? null;
  }

  /**
   * Get all current predictions
   */
  getAllPredictions(): Map<number, Float32Array> {
    return new Map(this.state.predictions);
  }

  /**
   * Check if a node needs recomputation
   */
  isDirty(nodeId: number): boolean {
    return this.state.dirty.has(nodeId);
  }

  /**
   * Force recomputation of specific nodes
   */
  async recompute(nodeIds: number[]): Promise<void> {
    for (const nodeId of nodeIds) {
      this.state.dirty.add(nodeId);
    }
    await this.processQueue();
  }

  /**
   * Clear all state and cache
   */
  clear(): void {
    this.state.nodeFeatures.clear();
    this.state.edges.clear();
    this.state.predictions.clear();
    this.state.lastUpdate.clear();
    this.state.dirty.clear();
    this.cache.clear();
    this.cacheSize = 0;
    this.updateQueue = [];
  }

  /**
   * Get streaming statistics
   */
  getStats(): {
    nodeCount: number;
    edgeCount: number;
    dirtyCount: number;
    cacheSize: number;
    queueLength: number;
  } {
    let edgeCount = 0;
    for (const edges of this.state.edges.values()) {
      edgeCount += edges.size;
    }

    return {
      nodeCount: this.state.nodeFeatures.size,
      edgeCount,
      dirtyCount: this.state.dirty.size,
      cacheSize: this.cacheSize,
      queueLength: this.updateQueue.length,
    };
  }

  // Private helper methods

  private async processQueue(): Promise<void> {
    if (this.processing || this.updateQueue.length === 0) return;

    this.processing = true;

    while (this.updateQueue.length > 0) {
      const event = this.updateQueue.shift()!;
      await this.processEvent(event);
    }

    // Process dirty nodes
    if (this.state.dirty.size > 0) {
      await this.processDirtyNodes();
    }

    this.processing = false;
  }

  private async processEvent(event: NodeEvent): Promise<void> {
    switch (event.type) {
      case 'add':
        if (event.features) {
          this.state.nodeFeatures.set(event.nodeId, event.features);
          this.state.edges.set(event.nodeId, new Set());

          if (event.edges) {
            for (const edge of event.edges) {
              // Add bidirectional edges
              const srcEdges = this.state.edges.get(edge.source);
              const tgtEdges = this.state.edges.get(edge.target);
              if (srcEdges) srcEdges.add(edge.target);
              if (tgtEdges) tgtEdges.add(edge.source);
            }
          }

          this.state.dirty.add(event.nodeId);
          this.markNeighborsDirty(event.nodeId);
        }
        break;

      case 'update':
        if (event.features) {
          this.state.nodeFeatures.set(event.nodeId, event.features);
          this.state.dirty.add(event.nodeId);
          this.markNeighborsDirty(event.nodeId);
        }
        break;

      case 'remove':
        this.state.nodeFeatures.delete(event.nodeId);
        this.state.predictions.delete(event.nodeId);

        // Remove edges
        const edges = this.state.edges.get(event.nodeId);
        if (edges) {
          for (const neighbor of edges) {
            const neighborEdges = this.state.edges.get(neighbor);
            if (neighborEdges) {
              neighborEdges.delete(event.nodeId);
            }
            this.state.dirty.add(neighbor);
          }
        }
        this.state.edges.delete(event.nodeId);
        this.state.dirty.delete(event.nodeId);
        break;
    }

    this.state.lastUpdate.set(event.nodeId, event.timestamp);
  }

  private markNeighborsDirty(nodeId: number, hops: number = this.config.numHops): void {
    const visited = new Set<number>();
    const queue: Array<{ id: number; depth: number }> = [{ id: nodeId, depth: 0 }];

    while (queue.length > 0) {
      const { id, depth } = queue.shift()!;
      if (visited.has(id) || depth > hops) continue;
      visited.add(id);

      if (id !== nodeId) {
        this.state.dirty.add(id);
      }

      const edges = this.state.edges.get(id);
      if (edges && depth < hops) {
        for (const neighbor of edges) {
          if (!visited.has(neighbor)) {
            queue.push({ id: neighbor, depth: depth + 1 });
          }
        }
      }
    }
  }

  private async processDirtyNodes(): Promise<void> {
    const dirtyArray = Array.from(this.state.dirty);
    if (dirtyArray.length === 0) return;

    // Group dirty nodes into batches
    const batchSize = this.config.chunkSize;
    for (let i = 0; i < dirtyArray.length; i += batchSize) {
      const batch = dirtyArray.slice(i, i + batchSize);

      // Get extended neighborhood for batch
      const extendedNodes = this.getExtendedNeighborhoodFromState(batch);

      // Build local graph
      const localGraph = this.buildLocalGraph(extendedNodes);
      if (!localGraph) continue;

      // Run inference
      const predictions = this.model.forward(localGraph.x) as Tensor;

      // Map predictions back
      const nodeToIdx = new Map<number, number>();
      extendedNodes.forEach((n, idx) => nodeToIdx.set(n, idx));

      const outputDim = predictions.shape[predictions.shape.length - 1] ?? 1;

      for (const nodeId of batch) {
        const idx = nodeToIdx.get(nodeId);
        if (idx !== undefined) {
          const pred = new Float32Array(outputDim);
          for (let j = 0; j < outputDim; j++) {
            pred[j] = predictions.data[idx * outputDim + j] ?? 0;
          }
          this.state.predictions.set(nodeId, pred);
          this.state.dirty.delete(nodeId);
        }
      }

      await this.yieldToMain();
    }
  }

  private getExtendedNeighborhoodFromState(nodeIds: number[]): number[] {
    const visited = new Set<number>(nodeIds);
    const queue: Array<{ id: number; depth: number }> = nodeIds.map((id) => ({
      id,
      depth: 0,
    }));

    while (queue.length > 0) {
      const { id, depth } = queue.shift()!;
      if (depth >= this.config.numHops) continue;

      const edges = this.state.edges.get(id);
      if (edges) {
        for (const neighbor of edges) {
          if (!visited.has(neighbor) && this.state.nodeFeatures.has(neighbor)) {
            visited.add(neighbor);
            queue.push({ id: neighbor, depth: depth + 1 });
          }
        }
      }
    }

    return Array.from(visited);
  }

  private buildLocalGraph(nodeIds: number[]): { x: Tensor; edgeIndex: Tensor } | null {
    if (nodeIds.length === 0) return null;

    const nodeToIdx = new Map<number, number>();
    nodeIds.forEach((n, i) => nodeToIdx.set(n, i));

    // Get feature dimension from first node
    const firstFeatures = this.state.nodeFeatures.get(nodeIds[0]!);
    if (!firstFeatures) return null;

    const featureDim = firstFeatures.length;
    const features = new Float32Array(nodeIds.length * featureDim);

    // Build features matrix
    for (let i = 0; i < nodeIds.length; i++) {
      const nodeFeatures = this.state.nodeFeatures.get(nodeIds[i]!);
      if (nodeFeatures) {
        for (let j = 0; j < featureDim; j++) {
          features[i * featureDim + j] = nodeFeatures[j] ?? 0;
        }
      }
    }

    // Build edge index
    const edgeSources: number[] = [];
    const edgeTargets: number[] = [];

    for (const nodeId of nodeIds) {
      const srcIdx = nodeToIdx.get(nodeId);
      const edges = this.state.edges.get(nodeId);
      if (srcIdx !== undefined && edges) {
        for (const neighbor of edges) {
          const tgtIdx = nodeToIdx.get(neighbor);
          if (tgtIdx !== undefined) {
            edgeSources.push(srcIdx);
            edgeTargets.push(tgtIdx);
          }
        }
      }
    }

    const edgeIndexData = new Float32Array(edgeSources.length * 2);
    for (let i = 0; i < edgeSources.length; i++) {
      edgeIndexData[i] = edgeSources[i] ?? 0;
      edgeIndexData[edgeSources.length + i] = edgeTargets[i] ?? 0;
    }

    return {
      x: new Tensor(features, [nodeIds.length, featureDim]),
      edgeIndex: new Tensor(edgeIndexData, [2, edgeSources.length]),
    };
  }

  private estimateOutputDim(graph: GraphData): number {
    // Try to infer output dimension from model or use a default
    // For now, run a small forward pass
    const sampleSize = Math.min(10, graph.numNodes);
    const sampleFeatures = new Float32Array(sampleSize * graph.numFeatures);

    for (let i = 0; i < sampleSize * graph.numFeatures; i++) {
      sampleFeatures[i] = graph.x.data[i] ?? 0;
    }

    const sampleTensor = new Tensor(sampleFeatures, [sampleSize, graph.numFeatures]);
    const sampleOutput = this.model.forward(sampleTensor) as Tensor;

    return sampleOutput.shape[sampleOutput.shape.length - 1] ?? 1;
  }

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

  private getExtendedNeighborhood(
    nodeIds: number[],
    adjacency: Map<number, Set<number>>,
    numHops: number
  ): number[] {
    const visited = new Set<number>(nodeIds);
    const queue: Array<{ id: number; depth: number }> = nodeIds.map((id) => ({
      id,
      depth: 0,
    }));

    while (queue.length > 0) {
      const { id, depth } = queue.shift()!;
      if (depth >= numHops) continue;

      const neighbors = adjacency.get(id);
      if (neighbors) {
        for (const neighbor of neighbors) {
          if (!visited.has(neighbor)) {
            visited.add(neighbor);
            queue.push({ id: neighbor, depth: depth + 1 });
          }
        }
      }
    }

    return Array.from(visited).sort((a, b) => a - b);
  }

  private extractSubgraph(
    graph: GraphData,
    nodeIds: number[]
  ): { x: Tensor; edgeIndex?: Tensor } {
    const nodeToIdx = new Map<number, number>();
    nodeIds.forEach((n, i) => nodeToIdx.set(n, i));

    // Extract features
    const features = new Float32Array(nodeIds.length * graph.numFeatures);
    for (let i = 0; i < nodeIds.length; i++) {
      const originalIdx = nodeIds[i]!;
      for (let j = 0; j < graph.numFeatures; j++) {
        const srcIdx = originalIdx * graph.numFeatures + j;
        features[i * graph.numFeatures + j] = graph.x.data[srcIdx] ?? 0;
      }
    }

    // Extract edges that are within the subgraph
    if (graph.edgeIndex) {
      const edgeSources: number[] = [];
      const edgeTargets: number[] = [];
      const numEdges = graph.numEdges;

      for (let i = 0; i < numEdges; i++) {
        const src = graph.edgeIndex[i] ?? 0;
        const tgt = graph.edgeIndex[numEdges + i] ?? 0;

        const newSrc = nodeToIdx.get(src);
        const newTgt = nodeToIdx.get(tgt);

        if (newSrc !== undefined && newTgt !== undefined) {
          edgeSources.push(newSrc);
          edgeTargets.push(newTgt);
        }
      }

      const edgeIndexData = new Float32Array(edgeSources.length * 2);
      for (let i = 0; i < edgeSources.length; i++) {
        edgeIndexData[i] = edgeSources[i] ?? 0;
        edgeIndexData[edgeSources.length + i] = edgeTargets[i] ?? 0;
      }

      return {
        x: new Tensor(features, [nodeIds.length, graph.numFeatures]),
        edgeIndex: new Tensor(edgeIndexData, [2, edgeSources.length]),
      };
    }

    return {
      x: new Tensor(features, [nodeIds.length, graph.numFeatures]),
    };
  }

  private async yieldToMain(): Promise<void> {
    return new Promise((resolve) => setTimeout(resolve, 0));
  }
}

/**
 * Create a streaming inference engine
 */
export function createStreamingInference(
  model: Module,
  config?: StreamingConfig
): StreamingInference {
  return new StreamingInference(model, config);
}

/**
 * Helper to process a graph with progress reporting via callback
 */
export async function streamProcess(
  model: Module,
  graph: GraphData,
  onProgress?: (progress: number) => void
): Promise<Tensor> {
  const engine = new StreamingInference(model, {
    onProgress: (p) => onProgress?.(p),
  });
  const result = await engine.processGraph(graph);
  return result.predictions;
}
