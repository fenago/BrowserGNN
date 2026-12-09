/**
 * BrowserGNN by Dr. Lee
 * Heterogeneous Graph Convolution
 *
 * Applies different convolutions to different edge types in a heterogeneous graph.
 */

import { Tensor } from '../core/tensor';
import { Module, type Parameter } from '../nn/module';
import {
  HeteroGraphData,
  type NodeType,
  type EdgeType,
  type EdgeTypeStr,
  edgeTypeToStr,
  strToEdgeType,
} from '../core/hetero-graph';
import { GraphData } from '../core/graph';

/**
 * Configuration for HeteroConv
 */
export interface HeteroConvConfig {
  /** Aggregation method for combining messages from different edge types */
  aggr?: 'sum' | 'mean' | 'max';
}

/**
 * Heterogeneous Graph Convolution
 *
 * A wrapper module that applies different convolution layers to different
 * edge types and aggregates the results.
 *
 * Example:
 * ```typescript
 * // Create convolutions for each edge type
 * const convs = {
 *   'user__buys__item': new SAGEConv(64, 64),
 *   'user__follows__user': new GCNConv(64, 64),
 *   'item__related_to__item': new GATConv(64, 64, { heads: 4 }),
 * };
 *
 * const heteroConv = new HeteroConv(convs, { aggr: 'sum' });
 * const output = heteroConv.forward(heteroGraph, nodeFeatures);
 * ```
 */
export class HeteroConv extends Module {
  private convs: Map<EdgeTypeStr, Module>;
  private aggr: 'sum' | 'mean' | 'max';

  constructor(
    convs: Record<EdgeTypeStr, Module> | Map<EdgeTypeStr, Module>,
    config: HeteroConvConfig = {}
  ) {
    super();
    this.aggr = config.aggr ?? 'sum';

    // Store convolutions
    if (convs instanceof Map) {
      this.convs = convs;
    } else {
      this.convs = new Map(Object.entries(convs) as [EdgeTypeStr, Module][]);
    }

    // Register child modules
    for (const [edgeType, conv] of this.convs) {
      this.registerModule(edgeType, conv);
    }
  }

  /**
   * Forward pass for heterogeneous graph
   *
   * @param graph The heterogeneous graph
   * @param nodeFeatures Node features by type: Map<NodeType, Tensor>
   * @returns Updated node features by type
   */
  forward(
    graph: HeteroGraphData,
    nodeFeatures: Map<NodeType, Tensor>
  ): Map<NodeType, Tensor> {
    // Track accumulated outputs for each node type
    const accumulated = new Map<NodeType, Tensor[]>();
    const counts = new Map<NodeType, number>();

    // Process each edge type
    for (const [edgeTypeStr, conv] of this.convs) {
      const store = graph.getEdgeStore(edgeTypeStr);
      if (!store) continue;

      const edgeType = strToEdgeType(edgeTypeStr);
      const srcType = edgeType[0];
      const dstType = edgeType[2];

      const srcFeatures = nodeFeatures.get(srcType);
      const dstFeatures = nodeFeatures.get(dstType);

      if (!srcFeatures || !dstFeatures) continue;

      // Create a temporary homogeneous graph for this edge type
      const tempGraph = this.createTempGraph(
        srcFeatures,
        dstFeatures,
        store.edgeIndex,
        store.numEdges,
        srcType === dstType
      );

      // Apply the convolution
      // Most GNN layers expect (x, edgeIndex) or (x, graph)
      let output: Tensor;
      try {
        // Try different calling conventions
        const result = conv.forward(srcFeatures, tempGraph) as Tensor | GraphData;
        output = result instanceof Tensor ? result : (result as GraphData).x ?? srcFeatures;
      } catch {
        // Fallback: try with just features
        const result = conv.forward(srcFeatures) as Tensor | GraphData;
        output = result instanceof Tensor ? result : (result as GraphData).x ?? srcFeatures;
      }

      // Accumulate outputs for destination node type
      if (!accumulated.has(dstType)) {
        accumulated.set(dstType, []);
        counts.set(dstType, 0);
      }
      accumulated.get(dstType)!.push(output);
      counts.set(dstType, (counts.get(dstType) ?? 0) + 1);
    }

    // Aggregate outputs for each node type
    const result = new Map<NodeType, Tensor>();

    for (const [nodeType, tensors] of accumulated) {
      if (tensors.length === 0) continue;
      if (tensors.length === 1) {
        result.set(nodeType, tensors[0]!);
        continue;
      }

      result.set(nodeType, this.aggregate(tensors));
    }

    // Copy over node types that weren't updated
    for (const [nodeType, features] of nodeFeatures) {
      if (!result.has(nodeType)) {
        result.set(nodeType, features);
      }
    }

    return result;
  }

  /**
   * Create a temporary graph for a single edge type
   */
  private createTempGraph(
    srcFeatures: Tensor,
    dstFeatures: Tensor,
    edgeIndex: Tensor,
    numEdges: number,
    isSameType: boolean
  ): GraphData {
    const numSrc = srcFeatures.shape[0] ?? 0;
    const numDst = dstFeatures.shape[0] ?? 0;
    const numFeatures = srcFeatures.shape[1] ?? 0;

    // For bipartite graphs, we need to handle node indexing carefully
    if (isSameType) {
      // Same source and destination type - use source features directly
      return new GraphData({
        x: srcFeatures.data,
        numNodes: numSrc,
        numFeatures,
        edgeIndex: new Uint32Array(edgeIndex.data),
        numEdges,
      });
    }

    // Different types - concatenate features and adjust edge indices
    const totalNodes = numSrc + numDst;
    const mergedFeatures = new Float32Array(totalNodes * numFeatures);
    mergedFeatures.set(srcFeatures.data, 0);
    mergedFeatures.set(dstFeatures.data, numSrc * numFeatures);

    // Adjust destination indices
    const adjustedEdgeIndex = new Uint32Array(numEdges * 2);
    for (let i = 0; i < numEdges; i++) {
      adjustedEdgeIndex[i] = edgeIndex.data[i] ?? 0;
      adjustedEdgeIndex[numEdges + i] = (edgeIndex.data[numEdges + i] ?? 0) + numSrc;
    }

    return new GraphData({
      x: mergedFeatures,
      numNodes: totalNodes,
      numFeatures,
      edgeIndex: adjustedEdgeIndex,
      numEdges,
    });
  }

  /**
   * Aggregate tensors
   */
  private aggregate(tensors: Tensor[]): Tensor {
    if (tensors.length === 0) {
      throw new Error('Cannot aggregate empty tensor list');
    }

    const first = tensors[0]!;
    const result = new Float32Array(first.data.length);

    switch (this.aggr) {
      case 'sum':
        for (const tensor of tensors) {
          for (let i = 0; i < result.length; i++) {
            const currentVal = result[i] ?? 0;
            result[i] = currentVal + (tensor.data[i] ?? 0);
          }
        }
        break;

      case 'mean':
        for (const tensor of tensors) {
          for (let i = 0; i < result.length; i++) {
            const currentVal = result[i] ?? 0;
            result[i] = currentVal + (tensor.data[i] ?? 0);
          }
        }
        for (let i = 0; i < result.length; i++) {
          const currentVal = result[i] ?? 0;
          result[i] = currentVal / tensors.length;
        }
        break;

      case 'max':
        result.fill(-Infinity);
        for (const tensor of tensors) {
          for (let i = 0; i < result.length; i++) {
            const val = tensor.data[i] ?? -Infinity;
            if (val > (result[i] ?? -Infinity)) {
              result[i] = val;
            }
          }
        }
        break;
    }

    return new Tensor(result, [...first.shape]);
  }

  /**
   * Get convolution for a specific edge type
   */
  getConv(edgeType: EdgeType | EdgeTypeStr): Module | undefined {
    const key = typeof edgeType === 'string' ? edgeType : edgeTypeToStr(edgeType);
    return this.convs.get(key);
  }

  /**
   * Set convolution for a specific edge type
   */
  setConv(edgeType: EdgeType | EdgeTypeStr, conv: Module): void {
    const key = typeof edgeType === 'string' ? edgeType : edgeTypeToStr(edgeType);
    this.convs.set(key, conv);
    this.registerModule(key, conv);
  }

  /**
   * Get all edge types with convolutions
   */
  get edgeTypes(): EdgeType[] {
    return Array.from(this.convs.keys()).map(strToEdgeType);
  }

  parameters(): Parameter[] {
    const params: Parameter[] = [];
    for (const conv of this.convs.values()) {
      params.push(...conv.parameters());
    }
    return params;
  }
}

/**
 * Configuration for HeteroLinear
 */
export interface HeteroLinearConfig {
  /** Input dimensions by node type */
  inChannels: Record<NodeType, number>;
  /** Output dimension (same for all types) */
  outChannels: number;
  /** Whether to use bias */
  bias?: boolean;
}

/**
 * Heterogeneous Linear Transformation
 *
 * Applies type-specific linear transformations to node features.
 */
export class HeteroLinear extends Module {
  private linears: Map<NodeType, { weight: Tensor; bias?: Tensor }>;
  private outChannels: number;
  private hasBias: boolean;

  constructor(config: HeteroLinearConfig) {
    super();
    this.linears = new Map();
    this.outChannels = config.outChannels;
    this.hasBias = config.bias ?? true;

    // Create linear layers for each node type
    for (const [nodeType, inChannels] of Object.entries(config.inChannels)) {
      // Xavier initialization
      const stdv = Math.sqrt(2.0 / (inChannels + config.outChannels));
      const weightData = new Float32Array(inChannels * config.outChannels);
      for (let i = 0; i < weightData.length; i++) {
        weightData[i] = (Math.random() * 2 - 1) * stdv;
      }

      const weight = new Tensor(weightData, [inChannels, config.outChannels]);

      let bias: Tensor | undefined;
      if (this.hasBias) {
        const biasData = new Float32Array(config.outChannels);
        for (let i = 0; i < biasData.length; i++) {
          biasData[i] = (Math.random() * 2 - 1) * 0.01;
        }
        bias = new Tensor(biasData, [config.outChannels]);
      }

      this.linears.set(nodeType, { weight, bias });

      // Register parameters
      this.registerParameter(`${nodeType}_weight`, weight);
      if (bias) {
        this.registerParameter(`${nodeType}_bias`, bias);
      }
    }
  }

  /**
   * Forward pass
   */
  forward(nodeFeatures: Map<NodeType, Tensor>): Map<NodeType, Tensor> {
    const result = new Map<NodeType, Tensor>();

    for (const [nodeType, features] of nodeFeatures) {
      const linear = this.linears.get(nodeType);
      if (!linear) {
        // Pass through if no linear for this type
        result.set(nodeType, features);
        continue;
      }

      const { weight, bias } = linear;
      const [numNodes, inChannels] = features.shape;

      if (numNodes === undefined || inChannels === undefined) continue;

      // Matrix multiplication: [numNodes, inChannels] @ [inChannels, outChannels]
      const output = new Float32Array(numNodes * this.outChannels);

      for (let n = 0; n < numNodes; n++) {
        for (let o = 0; o < this.outChannels; o++) {
          let sum = 0;
          for (let i = 0; i < inChannels; i++) {
            sum += (features.data[n * inChannels + i] ?? 0) *
                   (weight.data[i * this.outChannels + o] ?? 0);
          }
          if (bias) {
            sum += bias.data[o] ?? 0;
          }
          output[n * this.outChannels + o] = sum;
        }
      }

      result.set(nodeType, new Tensor(output, [numNodes, this.outChannels]));
    }

    return result;
  }

  parameters(): Parameter[] {
    const params: Parameter[] = [];
    for (const [nodeType, { weight, bias }] of this.linears) {
      params.push({ name: `${nodeType}_weight`, tensor: weight, requiresGrad: true });
      if (bias) {
        params.push({ name: `${nodeType}_bias`, tensor: bias, requiresGrad: true });
      }
    }
    return params;
  }
}

/**
 * Relational Graph Convolution for heterogeneous graphs
 *
 * Implements R-GCN (Relational Graph Convolutional Networks) which handles
 * multiple edge types with relation-specific weight matrices.
 */
export interface RGCNConfig {
  /** Input feature dimension */
  inChannels: number;
  /** Output feature dimension */
  outChannels: number;
  /** Number of relation types */
  numRelations: number;
  /** Number of basis functions (for basis decomposition) */
  numBases?: number;
  /** Whether to use self-loop */
  selfLoop?: boolean;
  /** Whether to use bias */
  bias?: boolean;
}

export class RGCNConv extends Module {
  private inChannels: number;
  private outChannels: number;
  private numRelations: number;
  private numBases: number | null;
  private selfLoop: boolean;

  private weight: Tensor;
  private bases?: Tensor;
  private comps?: Tensor;
  private bias?: Tensor;
  private selfLoopWeight?: Tensor;

  constructor(config: RGCNConfig) {
    super();
    this.inChannels = config.inChannels;
    this.outChannels = config.outChannels;
    this.numRelations = config.numRelations;
    this.numBases = config.numBases ?? null;
    this.selfLoop = config.selfLoop ?? true;

    const stdv = Math.sqrt(2.0 / (config.inChannels + config.outChannels));

    if (this.numBases !== null) {
      // Basis decomposition
      const basesData = new Float32Array(this.numBases * config.inChannels * config.outChannels);
      for (let i = 0; i < basesData.length; i++) {
        basesData[i] = (Math.random() * 2 - 1) * stdv;
      }
      this.bases = new Tensor(basesData, [this.numBases, config.inChannels, config.outChannels]);
      this.registerParameter('bases', this.bases);

      const compsData = new Float32Array(config.numRelations * this.numBases);
      for (let i = 0; i < compsData.length; i++) {
        compsData[i] = (Math.random() * 2 - 1) * 0.1;
      }
      this.comps = new Tensor(compsData, [config.numRelations, this.numBases]);
      this.registerParameter('comps', this.comps);

      // Placeholder weight (computed from bases)
      this.weight = new Tensor(new Float32Array(0), [0]);
    } else {
      // Standard relation-specific weights
      const weightData = new Float32Array(config.numRelations * config.inChannels * config.outChannels);
      for (let i = 0; i < weightData.length; i++) {
        weightData[i] = (Math.random() * 2 - 1) * stdv;
      }
      this.weight = new Tensor(weightData, [config.numRelations, config.inChannels, config.outChannels]);
      this.registerParameter('weight', this.weight);
    }

    if (this.selfLoop) {
      const selfLoopData = new Float32Array(config.inChannels * config.outChannels);
      for (let i = 0; i < selfLoopData.length; i++) {
        selfLoopData[i] = (Math.random() * 2 - 1) * stdv;
      }
      this.selfLoopWeight = new Tensor(selfLoopData, [config.inChannels, config.outChannels]);
      this.registerParameter('selfLoopWeight', this.selfLoopWeight);
    }

    if (config.bias !== false) {
      const biasData = new Float32Array(config.outChannels);
      this.bias = new Tensor(biasData, [config.outChannels]);
      this.registerParameter('bias', this.bias);
    }
  }

  /**
   * Forward pass for heterogeneous graph with relation types
   *
   * @param x Node features [numNodes, inChannels]
   * @param edgeIndex Edge indices [2, numEdges]
   * @param edgeType Edge types [numEdges] (values 0 to numRelations-1)
   */
  forward(x: Tensor, edgeIndex: Tensor, edgeType: Uint32Array): Tensor {
    const numNodes = x.shape[0] ?? 0;
    const output = new Float32Array(numNodes * this.outChannels);

    // Compute relation-specific weights (from bases if using decomposition)
    const relationWeights = this.getRelationWeights();

    // Group edges by relation type for efficiency
    const edgesByRelation = new Map<number, Array<[number, number]>>();
    const numEdges = edgeIndex.shape[1] ?? 0;

    for (let e = 0; e < numEdges; e++) {
      const relType = edgeType[e] ?? 0;
      if (!edgesByRelation.has(relType)) {
        edgesByRelation.set(relType, []);
      }
      const src = edgeIndex.data[e] ?? 0;
      const dst = edgeIndex.data[numEdges + e] ?? 0;
      edgesByRelation.get(relType)!.push([src, dst]);
    }

    // Count incoming edges for normalization
    const inDegree = new Float32Array(numNodes);
    for (const edges of edgesByRelation.values()) {
      for (const [, dst] of edges) {
        const currentDeg = inDegree[dst] ?? 0;
        inDegree[dst] = currentDeg + 1;
      }
    }

    // Process each relation type
    for (const [relType, edges] of edgesByRelation) {
      const weight = relationWeights[relType];
      if (!weight) continue;

      for (const [src, dst] of edges) {
        const degVal = inDegree[dst] ?? 0;
        const norm = degVal > 0 ? 1 / degVal : 1;

        // Transform and aggregate
        for (let o = 0; o < this.outChannels; o++) {
          let sum = 0;
          for (let i = 0; i < this.inChannels; i++) {
            sum += (x.data[src * this.inChannels + i] ?? 0) *
                   (weight[i * this.outChannels + o] ?? 0);
          }
          const idx = dst * this.outChannels + o;
          const currentVal = output[idx] ?? 0;
          output[idx] = currentVal + sum * norm;
        }
      }
    }

    // Add self-loop
    if (this.selfLoop && this.selfLoopWeight) {
      for (let n = 0; n < numNodes; n++) {
        for (let o = 0; o < this.outChannels; o++) {
          let sum = 0;
          for (let i = 0; i < this.inChannels; i++) {
            sum += (x.data[n * this.inChannels + i] ?? 0) *
                   (this.selfLoopWeight.data[i * this.outChannels + o] ?? 0);
          }
          const idx = n * this.outChannels + o;
          const currentVal = output[idx] ?? 0;
          output[idx] = currentVal + sum;
        }
      }
    }

    // Add bias
    if (this.bias) {
      for (let n = 0; n < numNodes; n++) {
        for (let o = 0; o < this.outChannels; o++) {
          const idx = n * this.outChannels + o;
          const currentVal = output[idx] ?? 0;
          output[idx] = currentVal + (this.bias.data[o] ?? 0);
        }
      }
    }

    return new Tensor(output, [numNodes, this.outChannels]);
  }

  /**
   * Get relation-specific weight matrices
   */
  private getRelationWeights(): Float32Array[] {
    const weights: Float32Array[] = [];

    if (this.numBases !== null && this.bases && this.comps) {
      // Compute weights from basis decomposition
      const baseSize = this.inChannels * this.outChannels;

      for (let r = 0; r < this.numRelations; r++) {
        const weight = new Float32Array(baseSize);
        for (let b = 0; b < this.numBases; b++) {
          const coef = this.comps.data[r * this.numBases + b] ?? 0;
          for (let i = 0; i < baseSize; i++) {
            const currentVal = weight[i] ?? 0;
            weight[i] = currentVal + coef * (this.bases.data[b * baseSize + i] ?? 0);
          }
        }
        weights.push(weight);
      }
    } else {
      // Direct weight matrices
      const baseSize = this.inChannels * this.outChannels;
      for (let r = 0; r < this.numRelations; r++) {
        weights.push(new Float32Array(
          this.weight.data.slice(r * baseSize, (r + 1) * baseSize)
        ));
      }
    }

    return weights;
  }

  parameters(): Parameter[] {
    const params: Parameter[] = [];

    if (this.numBases !== null) {
      if (this.bases) {
        params.push({ name: 'bases', tensor: this.bases, requiresGrad: true });
      }
      if (this.comps) {
        params.push({ name: 'comps', tensor: this.comps, requiresGrad: true });
      }
    } else {
      params.push({ name: 'weight', tensor: this.weight, requiresGrad: true });
    }

    if (this.selfLoopWeight) {
      params.push({ name: 'selfLoopWeight', tensor: this.selfLoopWeight, requiresGrad: true });
    }
    if (this.bias) {
      params.push({ name: 'bias', tensor: this.bias, requiresGrad: true });
    }

    return params;
  }
}
