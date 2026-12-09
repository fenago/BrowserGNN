/**
 * BrowserGNN by Dr. Lee
 * Hypergraph Neural Network Layers
 *
 * Implements HGNN, HyperGCN, and other hypergraph convolution layers.
 */

import { Module } from '../nn/module';
import { Tensor } from '../core/tensor';
import { Linear } from '../nn/linear';
import { HypergraphData } from '../core/hypergraph';

/**
 * HGNN Configuration
 */
export interface HGNNConvConfig {
  inChannels: number;
  outChannels: number;
  bias?: boolean;
  dropout?: number;
  useAttention?: boolean;
}

/**
 * Hypergraph Neural Network Convolution (HGNN)
 *
 * Based on "Hypergraph Neural Networks" by Feng et al. (AAAI 2019)
 *
 * Message passing: X' = D_v^{-1/2} H W D_e^{-1} H^T D_v^{-1/2} X Θ
 * where H is the incidence matrix, W are hyperedge weights,
 * D_v and D_e are node and hyperedge degree matrices.
 */
export class HGNNConv extends Module {
  private linear: Linear;
  private dropout: number;
  private useAttention: boolean;

  constructor(config: HGNNConvConfig) {
    super();
    this.linear = new Linear({
      inFeatures: config.inChannels,
      outFeatures: config.outChannels,
      bias: config.bias ?? true,
    });
    this.dropout = config.dropout ?? 0;
    this.useAttention = config.useAttention ?? false;

    this.registerModule('linear', this.linear);
  }

  /**
   * Forward pass through HGNN layer
   */
  forward(x: Tensor, hypergraph: HypergraphData): Tensor {
    const numNodes = x.shape[0] ?? 0;
    const incidence = hypergraph.getIncidenceMatrix();
    const nodeDegrees = hypergraph.getNodeDegrees();
    const hyperedgeDegrees = hypergraph.getHyperedgeDegrees();

    // First apply linear transformation
    const xTransformed = this.linear.forward(x);
    const outChannels = this.linear.outFeatures;

    // Compute D_v^{-1/2}
    const dvInvSqrt = new Float32Array(numNodes);
    for (let i = 0; i < numNodes; i++) {
      const deg = nodeDegrees[i] ?? 0;
      dvInvSqrt[i] = deg > 0 ? 1 / Math.sqrt(deg) : 0;
    }

    // Compute D_e^{-1}
    const numHyperedges = hypergraph.totalHyperedges;
    const deInv = new Float32Array(numHyperedges);
    for (let i = 0; i < numHyperedges; i++) {
      const deg = hyperedgeDegrees[i] ?? 0;
      deInv[i] = deg > 0 ? 1 / deg : 0;
    }

    // Step 1: Aggregate node features to hyperedges
    // H^T D_v^{-1/2} X
    const hyperedgeFeatures = new Float32Array(numHyperedges * outChannels);
    for (let i = 0; i < incidence.numEntries; i++) {
      const nodeIdx = incidence.nodeIndices[i] ?? 0;
      const heIdx = incidence.hyperedgeIndices[i] ?? 0;
      const weight = incidence.values[i] ?? 1;
      const nodeWeight = (dvInvSqrt[nodeIdx] ?? 0) * weight;

      for (let c = 0; c < outChannels; c++) {
        const nodeVal = xTransformed.data[nodeIdx * outChannels + c] ?? 0;
        const currentVal = hyperedgeFeatures[heIdx * outChannels + c] ?? 0;
        hyperedgeFeatures[heIdx * outChannels + c] = currentVal + nodeWeight * nodeVal;
      }
    }

    // Step 2: Apply D_e^{-1}
    for (let he = 0; he < numHyperedges; he++) {
      const deInvVal = deInv[he] ?? 0;
      for (let c = 0; c < outChannels; c++) {
        const idx = he * outChannels + c;
        const currentVal = hyperedgeFeatures[idx] ?? 0;
        hyperedgeFeatures[idx] = currentVal * deInvVal;
      }
    }

    // Step 3: Aggregate hyperedge features back to nodes
    // H W D_e^{-1} (H^T D_v^{-1/2} X)
    const output = new Float32Array(numNodes * outChannels);
    for (let i = 0; i < incidence.numEntries; i++) {
      const nodeIdx = incidence.nodeIndices[i] ?? 0;
      const heIdx = incidence.hyperedgeIndices[i] ?? 0;
      const weight = incidence.values[i] ?? 1;

      for (let c = 0; c < outChannels; c++) {
        const heVal = hyperedgeFeatures[heIdx * outChannels + c] ?? 0;
        const currentVal = output[nodeIdx * outChannels + c] ?? 0;
        output[nodeIdx * outChannels + c] = currentVal + weight * heVal;
      }
    }

    // Step 4: Apply D_v^{-1/2}
    for (let node = 0; node < numNodes; node++) {
      const dvInvSqrtVal = dvInvSqrt[node] ?? 0;
      for (let c = 0; c < outChannels; c++) {
        const idx = node * outChannels + c;
        const currentVal = output[idx] ?? 0;
        output[idx] = currentVal * dvInvSqrtVal;
      }
    }

    // Apply dropout during training
    if (this._training && this.dropout > 0) {
      for (let i = 0; i < output.length; i++) {
        if (Math.random() < this.dropout) {
          output[i] = 0;
        } else {
          const currentVal = output[i] ?? 0;
          output[i] = currentVal / (1 - this.dropout);
        }
      }
    }

    return new Tensor(output, [numNodes, outChannels]);
  }
}

/**
 * HyperGCN Configuration
 */
export interface HyperGCNConfig {
  inChannels: number;
  outChannels: number;
  bias?: boolean;
  mediators?: boolean;
}

/**
 * HyperGCN Layer
 *
 * Based on "HyperGCN: A New Method For Training Graph Convolutional Networks
 * on Hypergraphs" by Yadati et al. (NeurIPS 2019)
 *
 * Approximates hypergraph convolution by selecting representative pairs
 * from each hyperedge based on feature similarity.
 */
export class HyperGCN extends Module {
  private linear: Linear;
  private useMediators: boolean;
  private inChannels: number;

  constructor(config: HyperGCNConfig) {
    super();
    this.inChannels = config.inChannels;
    this.linear = new Linear({
      inFeatures: config.inChannels,
      outFeatures: config.outChannels,
      bias: config.bias ?? true,
    });
    this.useMediators = config.mediators ?? false;

    this.registerModule('linear', this.linear);
  }

  /**
   * Forward pass through HyperGCN layer
   */
  forward(x: Tensor, hypergraph: HypergraphData): Tensor {
    const numNodes = x.shape[0] ?? 0;
    const inChannels = this.inChannels;
    const outChannels = this.linear.outFeatures;

    // For each hyperedge, select the most and least similar pair of nodes
    const edges: Array<{ src: number; dst: number; weight: number }> = [];

    for (const hyperedge of hypergraph.allHyperedges) {
      if (hyperedge.nodes.length < 2) continue;

      // Find most dissimilar pair (HyperGCN style)
      let maxDist = -Infinity;
      let selectedI = 0;
      let selectedJ = 1;

      for (let i = 0; i < hyperedge.nodes.length; i++) {
        for (let j = i + 1; j < hyperedge.nodes.length; j++) {
          const nodeI = hyperedge.nodes[i] ?? 0;
          const nodeJ = hyperedge.nodes[j] ?? 0;

          // Compute distance based on features
          let dist = 0;
          for (let c = 0; c < inChannels; c++) {
            const valI = x.data[nodeI * inChannels + c] ?? 0;
            const valJ = x.data[nodeJ * inChannels + c] ?? 0;
            dist += (valI - valJ) * (valI - valJ);
          }

          if (dist > maxDist) {
            maxDist = dist;
            selectedI = nodeI;
            selectedJ = nodeJ;
          }
        }
      }

      // Add edge with weight based on hyperedge weight
      const weight = (hyperedge.weight ?? 1) / hyperedge.nodes.length;
      edges.push({ src: selectedI, dst: selectedJ, weight });
      edges.push({ src: selectedJ, dst: selectedI, weight });

      // If using mediators, add edges to all other nodes
      if (this.useMediators) {
        for (const node of hyperedge.nodes) {
          if (node !== selectedI && node !== selectedJ) {
            edges.push({ src: selectedI, dst: node, weight: weight * 0.5 });
            edges.push({ src: node, dst: selectedI, weight: weight * 0.5 });
            edges.push({ src: selectedJ, dst: node, weight: weight * 0.5 });
            edges.push({ src: node, dst: selectedJ, weight: weight * 0.5 });
          }
        }
      }
    }

    // Compute node degrees
    const degrees = new Float32Array(numNodes);
    for (const edge of edges) {
      const currentDeg = degrees[edge.dst] ?? 0;
      degrees[edge.dst] = currentDeg + edge.weight;
    }

    // Apply GCN-style message passing on the induced graph
    const xTransformed = this.linear.forward(x);
    const output = new Float32Array(numNodes * outChannels);

    // Aggregate messages
    for (const edge of edges) {
      const srcDeg = degrees[edge.src] ?? 1;
      const dstDeg = degrees[edge.dst] ?? 1;
      const norm = 1 / Math.sqrt(srcDeg * dstDeg);

      for (let c = 0; c < outChannels; c++) {
        const srcVal = xTransformed.data[edge.src * outChannels + c] ?? 0;
        const currentVal = output[edge.dst * outChannels + c] ?? 0;
        output[edge.dst * outChannels + c] = currentVal + edge.weight * norm * srcVal;
      }
    }

    return new Tensor(output, [numNodes, outChannels]);
  }
}

/**
 * AllSet Configuration
 */
export interface AllSetConfig {
  inChannels: number;
  outChannels: number;
  heads?: number;
  dropout?: number;
}

/**
 * AllSet Layer
 *
 * Based on "You are AllSet: A Multiset Function Framework for Hypergraph
 * Neural Networks" by Chien et al. (ICLR 2022)
 *
 * Uses DeepSets-style architecture for hyperedge aggregation.
 */
export class AllSetConv extends Module {
  private nodeToEdge: Linear;
  private edgeToNode: Linear;
  private nodeUpdate: Linear;
  private heads: number;
  private dropout: number;
  private inChannels: number;

  constructor(config: AllSetConfig) {
    super();
    this.heads = config.heads ?? 1;
    this.dropout = config.dropout ?? 0;
    this.inChannels = config.inChannels;

    const hiddenDim = config.outChannels * this.heads;

    this.nodeToEdge = new Linear({
      inFeatures: config.inChannels,
      outFeatures: hiddenDim,
      bias: true,
    });

    this.edgeToNode = new Linear({
      inFeatures: hiddenDim,
      outFeatures: hiddenDim,
      bias: true,
    });

    this.nodeUpdate = new Linear({
      inFeatures: hiddenDim + config.inChannels,
      outFeatures: config.outChannels,
      bias: true,
    });

    this.registerModule('nodeToEdge', this.nodeToEdge);
    this.registerModule('edgeToNode', this.edgeToNode);
    this.registerModule('nodeUpdate', this.nodeUpdate);
  }

  /**
   * Forward pass through AllSet layer
   */
  forward(x: Tensor, hypergraph: HypergraphData): Tensor {
    const numNodes = x.shape[0] ?? 0;
    const inChannels = this.inChannels;
    const numHyperedges = hypergraph.totalHyperedges;
    const incidence = hypergraph.getIncidenceMatrix();
    const outChannels = this.nodeUpdate.outFeatures;
    const hiddenDim = this.nodeToEdge.outFeatures;

    // Step 1: Node to hyperedge message (mean aggregation)
    const nodeEmbeddings = this.nodeToEdge.forward(x);
    const hyperedgeFeatures = new Float32Array(numHyperedges * hiddenDim);
    const hyperedgeCounts = new Float32Array(numHyperedges);

    for (let i = 0; i < incidence.numEntries; i++) {
      const nodeIdx = incidence.nodeIndices[i] ?? 0;
      const heIdx = incidence.hyperedgeIndices[i] ?? 0;

      const currentCount = hyperedgeCounts[heIdx] ?? 0;
      hyperedgeCounts[heIdx] = currentCount + 1;

      for (let c = 0; c < hiddenDim; c++) {
        const nodeVal = nodeEmbeddings.data[nodeIdx * hiddenDim + c] ?? 0;
        const currentVal = hyperedgeFeatures[heIdx * hiddenDim + c] ?? 0;
        hyperedgeFeatures[heIdx * hiddenDim + c] = currentVal + nodeVal;
      }
    }

    // Mean pooling for hyperedge features
    for (let he = 0; he < numHyperedges; he++) {
      const count = hyperedgeCounts[he] ?? 1;
      for (let c = 0; c < hiddenDim; c++) {
        const idx = he * hiddenDim + c;
        const currentVal = hyperedgeFeatures[idx] ?? 0;
        hyperedgeFeatures[idx] = currentVal / count;
      }
    }

    // Apply ReLU
    for (let i = 0; i < hyperedgeFeatures.length; i++) {
      const val = hyperedgeFeatures[i] ?? 0;
      hyperedgeFeatures[i] = Math.max(0, val);
    }

    // Step 2: Transform hyperedge features
    const heTensor = new Tensor(hyperedgeFeatures, [numHyperedges, hiddenDim]);
    const heTransformed = this.edgeToNode.forward(heTensor);

    // Step 3: Hyperedge to node message (mean aggregation)
    const nodeMessages = new Float32Array(numNodes * hiddenDim);
    const nodeCounts = new Float32Array(numNodes);

    for (let i = 0; i < incidence.numEntries; i++) {
      const nodeIdx = incidence.nodeIndices[i] ?? 0;
      const heIdx = incidence.hyperedgeIndices[i] ?? 0;

      const currentCount = nodeCounts[nodeIdx] ?? 0;
      nodeCounts[nodeIdx] = currentCount + 1;

      for (let c = 0; c < hiddenDim; c++) {
        const heVal = heTransformed.data[heIdx * hiddenDim + c] ?? 0;
        const currentVal = nodeMessages[nodeIdx * hiddenDim + c] ?? 0;
        nodeMessages[nodeIdx * hiddenDim + c] = currentVal + heVal;
      }
    }

    // Mean pooling
    for (let node = 0; node < numNodes; node++) {
      const count = nodeCounts[node] ?? 1;
      for (let c = 0; c < hiddenDim; c++) {
        const idx = node * hiddenDim + c;
        const currentVal = nodeMessages[idx] ?? 0;
        nodeMessages[idx] = currentVal / Math.max(count, 1);
      }
    }

    // Apply ReLU
    for (let i = 0; i < nodeMessages.length; i++) {
      const val = nodeMessages[i] ?? 0;
      nodeMessages[i] = Math.max(0, val);
    }

    // Step 4: Concatenate with original features and update
    const concatDim = hiddenDim + inChannels;
    const concat = new Float32Array(numNodes * concatDim);
    for (let node = 0; node < numNodes; node++) {
      for (let c = 0; c < hiddenDim; c++) {
        concat[node * concatDim + c] = nodeMessages[node * hiddenDim + c] ?? 0;
      }
      for (let c = 0; c < inChannels; c++) {
        concat[node * concatDim + hiddenDim + c] = x.data[node * inChannels + c] ?? 0;
      }
    }

    const concatTensor = new Tensor(concat, [numNodes, concatDim]);
    const output = this.nodeUpdate.forward(concatTensor);

    // Apply dropout
    if (this._training && this.dropout > 0) {
      for (let i = 0; i < output.data.length; i++) {
        if (Math.random() < this.dropout) {
          output.data[i] = 0;
        } else {
          const currentVal = output.data[i] ?? 0;
          output.data[i] = currentVal / (1 - this.dropout);
        }
      }
    }

    return output;
  }
}

/**
 * UniGNN Configuration
 */
export interface UniGNNConfig {
  inChannels: number;
  outChannels: number;
  bias?: boolean;
  aggr?: 'mean' | 'sum' | 'max';
}

/**
 * UniGNN Layer
 *
 * Based on "UniGNN: a Unified Framework for Graph and Hypergraph Neural
 * Networks" by Huang and Yang (IJCAI 2021)
 *
 * Unifies graph and hypergraph message passing.
 */
export class UniGNNConv extends Module {
  private linear: Linear;
  private aggr: 'mean' | 'sum' | 'max';

  constructor(config: UniGNNConfig) {
    super();
    this.linear = new Linear({
      inFeatures: config.inChannels,
      outFeatures: config.outChannels,
      bias: config.bias ?? true,
    });
    this.aggr = config.aggr ?? 'mean';

    this.registerModule('linear', this.linear);
  }

  /**
   * Forward pass through UniGNN layer
   */
  forward(x: Tensor, hypergraph: HypergraphData): Tensor {
    const numNodes = x.shape[0] ?? 0;
    const outChannels = this.linear.outFeatures;

    // Transform features
    const xTransformed = this.linear.forward(x);

    // Aggregate from hyperedges
    const output = new Float32Array(numNodes * outChannels);
    const counts = new Float32Array(numNodes);

    // Initialize max values for max aggregation
    const maxVals = this.aggr === 'max'
      ? new Float32Array(numNodes * outChannels).fill(-Infinity)
      : null;

    for (const hyperedge of hypergraph.allHyperedges) {
      // First, aggregate all node features in the hyperedge
      const heAgg = new Float32Array(outChannels);

      if (this.aggr === 'mean' || this.aggr === 'sum') {
        for (const nodeId of hyperedge.nodes) {
          for (let c = 0; c < outChannels; c++) {
            const nodeVal = xTransformed.data[nodeId * outChannels + c] ?? 0;
            const currentVal = heAgg[c] ?? 0;
            heAgg[c] = currentVal + nodeVal;
          }
        }
        if (this.aggr === 'mean' && hyperedge.nodes.length > 0) {
          for (let c = 0; c < outChannels; c++) {
            const val = heAgg[c] ?? 0;
            heAgg[c] = val / hyperedge.nodes.length;
          }
        }
      } else if (this.aggr === 'max') {
        for (let c = 0; c < outChannels; c++) {
          heAgg[c] = -Infinity;
        }
        for (const nodeId of hyperedge.nodes) {
          for (let c = 0; c < outChannels; c++) {
            const nodeVal = xTransformed.data[nodeId * outChannels + c] ?? 0;
            const heAggVal = heAgg[c] ?? -Infinity;
            heAgg[c] = Math.max(heAggVal, nodeVal);
          }
        }
      }

      // Distribute back to nodes
      for (const nodeId of hyperedge.nodes) {
        const currentCount = counts[nodeId] ?? 0;
        counts[nodeId] = currentCount + 1;

        if (this.aggr === 'max' && maxVals) {
          for (let c = 0; c < outChannels; c++) {
            const idx = nodeId * outChannels + c;
            const currentMax = maxVals[idx] ?? -Infinity;
            const heAggVal = heAgg[c] ?? -Infinity;
            maxVals[idx] = Math.max(currentMax, heAggVal);
          }
        } else {
          for (let c = 0; c < outChannels; c++) {
            const idx = nodeId * outChannels + c;
            const heAggVal = heAgg[c] ?? 0;
            const currentVal = output[idx] ?? 0;
            output[idx] = currentVal + heAggVal;
          }
        }
      }
    }

    // Finalize aggregation
    if (this.aggr === 'max' && maxVals) {
      for (let i = 0; i < output.length; i++) {
        const val = maxVals[i] ?? 0;
        output[i] = val === -Infinity ? 0 : val;
      }
    } else if (this.aggr === 'mean') {
      for (let node = 0; node < numNodes; node++) {
        const count = counts[node] ?? 1;
        for (let c = 0; c < outChannels; c++) {
          const idx = node * outChannels + c;
          const currentVal = output[idx] ?? 0;
          output[idx] = currentVal / Math.max(count, 1);
        }
      }
    }

    return new Tensor(output, [numNodes, outChannels]);
  }
}
