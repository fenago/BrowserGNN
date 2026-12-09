/**
 * BrowserGNN by Dr. Lee
 * Heterogeneous Graph Support
 *
 * Enables graphs with multiple node types and edge types.
 * Similar to PyTorch Geometric's HeteroData.
 */

import { Tensor } from './tensor';
import { GraphData, type GraphDataConfig } from './graph';

/**
 * Node type string
 */
export type NodeType = string;

/**
 * Edge type tuple: [source_node_type, edge_type, target_node_type]
 */
export type EdgeType = [NodeType, string, NodeType];

/**
 * String representation of an edge type
 */
export type EdgeTypeStr = `${string}__${string}__${string}`;

/**
 * Storage for node features
 */
export interface NodeStore {
  /** Node features tensor */
  x?: Tensor;
  /** Raw node features as Float32Array */
  features?: Float32Array;
  /** Number of nodes of this type */
  numNodes: number;
  /** Feature dimension */
  numFeatures?: number;
  /** Node labels */
  y?: Tensor | Float32Array;
  /** Train mask */
  trainMask?: boolean[];
  /** Validation mask */
  valMask?: boolean[];
  /** Test mask */
  testMask?: boolean[];
  /** Additional attributes */
  [key: string]: unknown;
}

/**
 * Storage for edge features
 */
export interface EdgeStore {
  /** Edge index tensor [2, numEdges] */
  edgeIndex: Tensor;
  /** Raw edge index as Uint32Array (flattened [src, src, ...], [dst, dst, ...]) */
  rawEdgeIndex?: Uint32Array;
  /** Number of edges of this type */
  numEdges: number;
  /** Edge features */
  edgeAttr?: Tensor | Float32Array;
  /** Edge weights */
  edgeWeight?: Float32Array;
  /** Additional attributes */
  [key: string]: unknown;
}

/**
 * Configuration for creating a heterogeneous graph
 */
export interface HeteroGraphConfig {
  /** Node stores by node type */
  nodeStores?: Record<NodeType, Partial<NodeStore>>;
  /** Edge stores by edge type string */
  edgeStores?: Record<EdgeTypeStr, Partial<EdgeStore>>;
}

/**
 * Convert edge type tuple to string
 */
export function edgeTypeToStr(edgeType: EdgeType): EdgeTypeStr {
  return `${edgeType[0]}__${edgeType[1]}__${edgeType[2]}` as EdgeTypeStr;
}

/**
 * Convert edge type string to tuple
 */
export function strToEdgeType(str: EdgeTypeStr): EdgeType {
  const parts = str.split('__');
  if (parts.length !== 3 || parts[0] === undefined || parts[1] === undefined || parts[2] === undefined) {
    throw new Error(`Invalid edge type string: ${str}`);
  }
  return [parts[0], parts[1], parts[2]];
}

/**
 * Heterogeneous Graph Data
 *
 * Stores graphs with multiple node types and edge types.
 *
 * Example:
 * ```typescript
 * const heteroGraph = new HeteroGraphData();
 *
 * // Add node types
 * heteroGraph.setNodeFeatures('user', new Float32Array([...]));
 * heteroGraph.setNodeFeatures('item', new Float32Array([...]));
 *
 * // Add edge types
 * heteroGraph.setEdges(['user', 'buys', 'item'], edgeIndex);
 * heteroGraph.setEdges(['user', 'follows', 'user'], edgeIndex);
 * ```
 */
export class HeteroGraphData {
  private _nodeStores: Map<NodeType, NodeStore>;
  private _edgeStores: Map<EdgeTypeStr, EdgeStore>;
  private _metadata: Record<string, unknown>;

  constructor(config?: HeteroGraphConfig) {
    this._nodeStores = new Map();
    this._edgeStores = new Map();
    this._metadata = {};

    if (config?.nodeStores) {
      for (const [nodeType, store] of Object.entries(config.nodeStores)) {
        this._nodeStores.set(nodeType, {
          numNodes: store.numNodes ?? 0,
          ...store,
        });
      }
    }

    if (config?.edgeStores) {
      for (const [edgeTypeStr, store] of Object.entries(config.edgeStores)) {
        if (store.edgeIndex || store.rawEdgeIndex) {
          const edgeIndex = store.edgeIndex ?? this.createEdgeIndexTensor(store.rawEdgeIndex!);
          this._edgeStores.set(edgeTypeStr as EdgeTypeStr, {
            edgeIndex,
            numEdges: store.numEdges ?? edgeIndex.shape[1] ?? 0,
            ...store,
          });
        }
      }
    }
  }

  /**
   * Get all node types
   */
  get nodeTypes(): NodeType[] {
    return Array.from(this._nodeStores.keys());
  }

  /**
   * Get all edge types
   */
  get edgeTypes(): EdgeType[] {
    return Array.from(this._edgeStores.keys()).map(strToEdgeType);
  }

  /**
   * Get all edge type strings
   */
  get edgeTypeStrs(): EdgeTypeStr[] {
    return Array.from(this._edgeStores.keys());
  }

  /**
   * Get metadata
   */
  get metadata(): Record<string, unknown> {
    return this._metadata;
  }

  /**
   * Set metadata
   */
  set metadata(value: Record<string, unknown>) {
    this._metadata = value;
  }

  /**
   * Get number of node types
   */
  get numNodeTypes(): number {
    return this._nodeStores.size;
  }

  /**
   * Get number of edge types
   */
  get numEdgeTypes(): number {
    return this._edgeStores.size;
  }

  /**
   * Get total number of nodes across all types
   */
  get totalNodes(): number {
    let total = 0;
    for (const store of this._nodeStores.values()) {
      total += store.numNodes;
    }
    return total;
  }

  /**
   * Get total number of edges across all types
   */
  get totalEdges(): number {
    let total = 0;
    for (const store of this._edgeStores.values()) {
      total += store.numEdges;
    }
    return total;
  }

  /**
   * Get node store for a specific type
   */
  getNodeStore(nodeType: NodeType): NodeStore | undefined {
    return this._nodeStores.get(nodeType);
  }

  /**
   * Get edge store for a specific type
   */
  getEdgeStore(edgeType: EdgeType | EdgeTypeStr): EdgeStore | undefined {
    const key = typeof edgeType === 'string' ? edgeType : edgeTypeToStr(edgeType);
    return this._edgeStores.get(key);
  }

  /**
   * Set node features for a node type
   */
  setNodeFeatures(
    nodeType: NodeType,
    features: Float32Array | Tensor,
    numNodes?: number,
    numFeatures?: number
  ): this {
    const store = this._nodeStores.get(nodeType) ?? { numNodes: 0 };

    if (features instanceof Tensor) {
      store.x = features;
      store.features = features.data;
      store.numNodes = numNodes ?? features.shape[0] ?? store.numNodes;
      store.numFeatures = numFeatures ?? features.shape[1];
    } else {
      if (!numNodes || !numFeatures) {
        throw new Error('numNodes and numFeatures required for Float32Array input');
      }
      store.features = features;
      store.x = new Tensor(features, [numNodes, numFeatures]);
      store.numNodes = numNodes;
      store.numFeatures = numFeatures;
    }

    this._nodeStores.set(nodeType, store);
    return this;
  }

  /**
   * Get node features for a type
   */
  getNodeFeatures(nodeType: NodeType): Tensor | undefined {
    return this._nodeStores.get(nodeType)?.x;
  }

  /**
   * Set node labels for a node type
   */
  setNodeLabels(nodeType: NodeType, labels: Float32Array | Tensor): this {
    const store = this._nodeStores.get(nodeType);
    if (!store) {
      throw new Error(`Node type "${nodeType}" not found. Set features first.`);
    }
    store.y = labels instanceof Tensor ? labels : labels;
    return this;
  }

  /**
   * Get node labels for a type
   */
  getNodeLabels(nodeType: NodeType): Tensor | Float32Array | undefined {
    return this._nodeStores.get(nodeType)?.y;
  }

  /**
   * Set masks for a node type
   */
  setMasks(
    nodeType: NodeType,
    trainMask?: boolean[],
    valMask?: boolean[],
    testMask?: boolean[]
  ): this {
    const store = this._nodeStores.get(nodeType);
    if (!store) {
      throw new Error(`Node type "${nodeType}" not found. Set features first.`);
    }
    if (trainMask) store.trainMask = trainMask;
    if (valMask) store.valMask = valMask;
    if (testMask) store.testMask = testMask;
    return this;
  }

  /**
   * Set edges for an edge type
   */
  setEdges(
    edgeType: EdgeType,
    edgeIndex: Uint32Array | Tensor,
    numEdges?: number
  ): this {
    const key = edgeTypeToStr(edgeType);

    let edgeTensor: Tensor;
    let rawLength: number;
    if (edgeIndex instanceof Tensor) {
      edgeTensor = edgeIndex;
      rawLength = edgeIndex.data.length;
    } else {
      edgeTensor = this.createEdgeIndexTensor(edgeIndex);
      rawLength = edgeIndex.length;
    }

    const actualNumEdges = numEdges ?? edgeTensor.shape[1] ?? rawLength / 2;

    this._edgeStores.set(key, {
      edgeIndex: edgeTensor,
      rawEdgeIndex: edgeIndex instanceof Uint32Array ? edgeIndex : undefined,
      numEdges: actualNumEdges,
    });

    return this;
  }

  /**
   * Get edges for an edge type
   */
  getEdges(edgeType: EdgeType | EdgeTypeStr): Tensor | undefined {
    const key = typeof edgeType === 'string' ? edgeType : edgeTypeToStr(edgeType);
    return this._edgeStores.get(key)?.edgeIndex;
  }

  /**
   * Set edge features for an edge type
   */
  setEdgeFeatures(
    edgeType: EdgeType | EdgeTypeStr,
    features: Float32Array | Tensor
  ): this {
    const key = typeof edgeType === 'string' ? edgeType : edgeTypeToStr(edgeType);
    const store = this._edgeStores.get(key);
    if (!store) {
      throw new Error(`Edge type "${key}" not found. Set edges first.`);
    }
    store.edgeAttr = features;
    return this;
  }

  /**
   * Get edge features for an edge type
   */
  getEdgeFeatures(edgeType: EdgeType | EdgeTypeStr): Tensor | Float32Array | undefined {
    const key = typeof edgeType === 'string' ? edgeType : edgeTypeToStr(edgeType);
    return this._edgeStores.get(key)?.edgeAttr;
  }

  /**
   * Set edge weights for an edge type
   */
  setEdgeWeights(
    edgeType: EdgeType | EdgeTypeStr,
    weights: Float32Array
  ): this {
    const key = typeof edgeType === 'string' ? edgeType : edgeTypeToStr(edgeType);
    const store = this._edgeStores.get(key);
    if (!store) {
      throw new Error(`Edge type "${key}" not found. Set edges first.`);
    }
    store.edgeWeight = weights;
    return this;
  }

  /**
   * Get number of nodes for a type
   */
  getNumNodes(nodeType: NodeType): number {
    return this._nodeStores.get(nodeType)?.numNodes ?? 0;
  }

  /**
   * Get number of edges for a type
   */
  getNumEdges(edgeType: EdgeType | EdgeTypeStr): number {
    const key = typeof edgeType === 'string' ? edgeType : edgeTypeToStr(edgeType);
    return this._edgeStores.get(key)?.numEdges ?? 0;
  }

  /**
   * Check if node type exists
   */
  hasNodeType(nodeType: NodeType): boolean {
    return this._nodeStores.has(nodeType);
  }

  /**
   * Check if edge type exists
   */
  hasEdgeType(edgeType: EdgeType | EdgeTypeStr): boolean {
    const key = typeof edgeType === 'string' ? edgeType : edgeTypeToStr(edgeType);
    return this._edgeStores.has(key);
  }

  /**
   * Remove a node type
   */
  removeNodeType(nodeType: NodeType): boolean {
    return this._nodeStores.delete(nodeType);
  }

  /**
   * Remove an edge type
   */
  removeEdgeType(edgeType: EdgeType | EdgeTypeStr): boolean {
    const key = typeof edgeType === 'string' ? edgeType : edgeTypeToStr(edgeType);
    return this._edgeStores.delete(key);
  }

  /**
   * Convert to homogeneous graph (merges all node types and edge types)
   */
  toHomogeneous(): GraphData {
    // Calculate node offsets for each type
    const nodeOffsets = new Map<NodeType, number>();
    let offset = 0;
    for (const [nodeType, store] of this._nodeStores) {
      nodeOffsets.set(nodeType, offset);
      offset += store.numNodes;
    }

    const totalNodes = offset;

    // Get feature dimension (assume all same or use max)
    let featureDim = 0;
    for (const store of this._nodeStores.values()) {
      if (store.numFeatures && store.numFeatures > featureDim) {
        featureDim = store.numFeatures;
      }
    }

    // Merge node features
    const features = new Float32Array(totalNodes * featureDim);
    for (const [nodeType, store] of this._nodeStores) {
      const nodeOffset = nodeOffsets.get(nodeType) ?? 0;
      if (store.features && store.numFeatures) {
        for (let i = 0; i < store.numNodes; i++) {
          for (let j = 0; j < store.numFeatures; j++) {
            const srcIdx = i * store.numFeatures + j;
            const dstIdx = (nodeOffset + i) * featureDim + j;
            features[dstIdx] = store.features[srcIdx] ?? 0;
          }
        }
      }
    }

    // Merge edges
    let totalEdges = 0;
    for (const store of this._edgeStores.values()) {
      totalEdges += store.numEdges;
    }

    const edgeIndex = new Uint32Array(totalEdges * 2);
    let edgeOffset = 0;
    for (const [edgeTypeStr, store] of this._edgeStores) {
      const edgeType = strToEdgeType(edgeTypeStr);
      const srcOffset = nodeOffsets.get(edgeType[0]) ?? 0;
      const dstOffset = nodeOffsets.get(edgeType[2]) ?? 0;

      const srcData = store.edgeIndex.data;
      const numEdges = store.numEdges;

      for (let i = 0; i < numEdges; i++) {
        edgeIndex[edgeOffset + i] = (srcData[i] ?? 0) + srcOffset;
        edgeIndex[totalEdges + edgeOffset + i] = (srcData[numEdges + i] ?? 0) + dstOffset;
      }
      edgeOffset += numEdges;
    }

    return new GraphData({
      x: features,
      numNodes: totalNodes,
      numFeatures: featureDim,
      edgeIndex,
      numEdges: totalEdges,
    });
  }

  /**
   * Extract a subgraph for specific node and edge types
   */
  subgraph(
    nodeTypes: NodeType[],
    edgeTypes?: EdgeType[]
  ): HeteroGraphData {
    const result = new HeteroGraphData();

    // Copy node stores
    for (const nodeType of nodeTypes) {
      const store = this._nodeStores.get(nodeType);
      if (store) {
        result._nodeStores.set(nodeType, { ...store });
      }
    }

    // Copy edge stores
    const nodeTypeSet = new Set(nodeTypes);
    for (const [edgeTypeStr, store] of this._edgeStores) {
      const edgeType = strToEdgeType(edgeTypeStr);

      // Include if edge types specified and this is one of them
      // Or if both source and target node types are in our selection
      const includeEdge = edgeTypes
        ? edgeTypes.some(et =>
            et[0] === edgeType[0] && et[1] === edgeType[1] && et[2] === edgeType[2]
          )
        : nodeTypeSet.has(edgeType[0]) && nodeTypeSet.has(edgeType[2]);

      if (includeEdge) {
        result._edgeStores.set(edgeTypeStr, { ...store });
      }
    }

    return result;
  }

  /**
   * Get reverse edge type
   */
  static reverseEdgeType(edgeType: EdgeType): EdgeType {
    return [edgeType[2], `rev_${edgeType[1]}`, edgeType[0]];
  }

  /**
   * Add reverse edges for message passing
   */
  addReverseEdges(): this {
    const edgesToAdd: Array<{ edgeType: EdgeType; edgeIndex: Uint32Array; numEdges: number }> = [];

    for (const [edgeTypeStr, store] of this._edgeStores) {
      const edgeType = strToEdgeType(edgeTypeStr);
      const reverseType = HeteroGraphData.reverseEdgeType(edgeType);
      const reverseKey = edgeTypeToStr(reverseType);

      // Skip if reverse already exists
      if (this._edgeStores.has(reverseKey)) continue;

      // Create reverse edge index
      const srcData = store.edgeIndex.data;
      const numEdges = store.numEdges;
      const reverseEdgeIndex = new Uint32Array(numEdges * 2);

      for (let i = 0; i < numEdges; i++) {
        // Swap source and destination
        reverseEdgeIndex[i] = srcData[numEdges + i] ?? 0;
        reverseEdgeIndex[numEdges + i] = srcData[i] ?? 0;
      }

      edgesToAdd.push({ edgeType: reverseType, edgeIndex: reverseEdgeIndex, numEdges });
    }

    // Add all reverse edges
    for (const { edgeType, edgeIndex, numEdges } of edgesToAdd) {
      this.setEdges(edgeType, edgeIndex, numEdges);
    }

    return this;
  }

  /**
   * Clone the heterogeneous graph
   */
  clone(): HeteroGraphData {
    const result = new HeteroGraphData();

    // Deep copy node stores
    for (const [nodeType, store] of this._nodeStores) {
      result._nodeStores.set(nodeType, {
        ...store,
        features: store.features ? new Float32Array(store.features) : undefined,
        x: store.x ? new Tensor(new Float32Array(store.x.data), [...store.x.shape]) : undefined,
        y: store.y instanceof Tensor
          ? new Tensor(new Float32Array(store.y.data), [...store.y.shape])
          : store.y ? new Float32Array(store.y) : undefined,
        trainMask: store.trainMask ? [...store.trainMask] : undefined,
        valMask: store.valMask ? [...store.valMask] : undefined,
        testMask: store.testMask ? [...store.testMask] : undefined,
      });
    }

    // Deep copy edge stores
    for (const [edgeTypeStr, store] of this._edgeStores) {
      result._edgeStores.set(edgeTypeStr, {
        ...store,
        edgeIndex: new Tensor(new Float32Array(store.edgeIndex.data), [...store.edgeIndex.shape]),
        rawEdgeIndex: store.rawEdgeIndex ? new Uint32Array(store.rawEdgeIndex) : undefined,
        edgeAttr: store.edgeAttr instanceof Tensor
          ? new Tensor(new Float32Array(store.edgeAttr.data), [...store.edgeAttr.shape])
          : store.edgeAttr ? new Float32Array(store.edgeAttr) : undefined,
        edgeWeight: store.edgeWeight ? new Float32Array(store.edgeWeight) : undefined,
      });
    }

    result._metadata = { ...this._metadata };

    return result;
  }

  /**
   * Get summary statistics
   */
  summary(): string {
    const lines: string[] = ['HeteroGraphData:'];

    lines.push(`  Node Types (${this.numNodeTypes}):`);
    for (const [nodeType, store] of this._nodeStores) {
      const features = store.numFeatures ? `, features=${store.numFeatures}` : '';
      const labels = store.y ? ', has labels' : '';
      lines.push(`    ${nodeType}: ${store.numNodes} nodes${features}${labels}`);
    }

    lines.push(`  Edge Types (${this.numEdgeTypes}):`);
    for (const [edgeTypeStr, store] of this._edgeStores) {
      const edgeType = strToEdgeType(edgeTypeStr);
      const attrs = store.edgeAttr ? ', has attributes' : '';
      const weights = store.edgeWeight ? ', has weights' : '';
      lines.push(`    ${edgeType[0]} -[${edgeType[1]}]-> ${edgeType[2]}: ${store.numEdges} edges${attrs}${weights}`);
    }

    lines.push(`  Total: ${this.totalNodes} nodes, ${this.totalEdges} edges`);

    return lines.join('\n');
  }

  /**
   * Helper to create edge index tensor from Uint32Array
   */
  private createEdgeIndexTensor(edgeIndex: Uint32Array): Tensor {
    const numEdges = edgeIndex.length / 2;
    return new Tensor(new Float32Array(edgeIndex), [2, numEdges]);
  }
}

/**
 * Create a heterogeneous graph from node and edge definitions
 */
export function createHeteroGraph(
  nodes: Record<NodeType, { features: Float32Array; numNodes: number; numFeatures: number }>,
  edges: Record<string, { src: NodeType; rel: string; dst: NodeType; edgeIndex: Uint32Array }>
): HeteroGraphData {
  const graph = new HeteroGraphData();

  // Add nodes
  for (const [nodeType, { features, numNodes, numFeatures }] of Object.entries(nodes)) {
    graph.setNodeFeatures(nodeType, features, numNodes, numFeatures);
  }

  // Add edges
  for (const { src, rel, dst, edgeIndex } of Object.values(edges)) {
    graph.setEdges([src, rel, dst], edgeIndex);
  }

  return graph;
}

/**
 * Create a simple bipartite heterogeneous graph
 */
export function createBipartiteGraph(
  srcFeatures: Float32Array,
  dstFeatures: Float32Array,
  numSrc: number,
  numDst: number,
  numSrcFeatures: number,
  numDstFeatures: number,
  edgeIndex: Uint32Array,
  srcType: NodeType = 'src',
  dstType: NodeType = 'dst',
  relationType: string = 'to'
): HeteroGraphData {
  const graph = new HeteroGraphData();

  graph.setNodeFeatures(srcType, srcFeatures, numSrc, numSrcFeatures);
  graph.setNodeFeatures(dstType, dstFeatures, numDst, numDstFeatures);
  graph.setEdges([srcType, relationType, dstType], edgeIndex);

  return graph;
}

/**
 * Merge multiple heterogeneous graphs
 */
export function mergeHeteroGraphs(graphs: HeteroGraphData[]): HeteroGraphData {
  if (graphs.length === 0) {
    return new HeteroGraphData();
  }
  if (graphs.length === 1) {
    return graphs[0]!.clone();
  }

  const result = new HeteroGraphData();

  // Track node offsets for each graph and type
  const nodeOffsets = new Map<NodeType, number[]>();

  // First pass: calculate offsets
  for (const graph of graphs) {
    for (const nodeType of graph.nodeTypes) {
      if (!nodeOffsets.has(nodeType)) {
        nodeOffsets.set(nodeType, [0]);
      }
      const offsets = nodeOffsets.get(nodeType)!;
      offsets.push((offsets[offsets.length - 1] ?? 0) + graph.getNumNodes(nodeType));
    }
  }

  // Merge node features
  for (const [nodeType, offsets] of nodeOffsets) {
    const totalNodes = offsets[offsets.length - 1] ?? 0;
    const firstStore = graphs[0]!.getNodeStore(nodeType);
    const numFeatures = firstStore?.numFeatures ?? 0;

    if (numFeatures === 0 || totalNodes === 0) continue;

    const mergedFeatures = new Float32Array(totalNodes * numFeatures);
    let idx = 0;

    for (let g = 0; g < graphs.length; g++) {
      const graph = graphs[g]!;
      const store = graph.getNodeStore(nodeType);
      if (store?.features) {
        mergedFeatures.set(store.features, idx);
        idx += store.features.length;
      }
    }

    result.setNodeFeatures(nodeType, mergedFeatures, totalNodes, numFeatures);
  }

  // Merge edges with offset adjustment
  const edgeTypeSet = new Set<EdgeTypeStr>();
  for (const graph of graphs) {
    for (const edgeTypeStr of graph.edgeTypeStrs) {
      edgeTypeSet.add(edgeTypeStr);
    }
  }

  for (const edgeTypeStr of edgeTypeSet) {
    const edgeType = strToEdgeType(edgeTypeStr);
    const srcOffsets = nodeOffsets.get(edgeType[0]) ?? [0];
    const dstOffsets = nodeOffsets.get(edgeType[2]) ?? [0];

    let totalEdges = 0;
    for (const graph of graphs) {
      totalEdges += graph.getNumEdges(edgeType);
    }

    const mergedEdgeIndex = new Uint32Array(totalEdges * 2);
    let edgeIdx = 0;

    for (let g = 0; g < graphs.length; g++) {
      const graph = graphs[g]!;
      const store = graph.getEdgeStore(edgeType);
      if (!store) continue;

      const srcOffset = srcOffsets[g] ?? 0;
      const dstOffset = dstOffsets[g] ?? 0;
      const numEdges = store.numEdges;

      for (let i = 0; i < numEdges; i++) {
        mergedEdgeIndex[edgeIdx + i] = (store.edgeIndex.data[i] ?? 0) + srcOffset;
        mergedEdgeIndex[totalEdges + edgeIdx + i] = (store.edgeIndex.data[numEdges + i] ?? 0) + dstOffset;
      }
      edgeIdx += numEdges;
    }

    result.setEdges(edgeType, mergedEdgeIndex, totalEdges);
  }

  return result;
}
