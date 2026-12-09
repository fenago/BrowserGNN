/**
 * BrowserGNN by Dr. Lee
 * Temporal Graph Convolution Layers
 *
 * Implements temporal graph neural network layers for dynamic graphs:
 * - TGAT: Temporal Graph Attention Network
 * - TGN: Temporal Graph Network Memory Module
 */

import { Tensor } from '../core/tensor';
import { Module, type Parameter } from '../nn/module';
import { TemporalGraphData, type TemporalNeighborhood } from '../core/temporal-graph';

/**
 * Configuration for Temporal Graph Attention
 */
export interface TGATConfig {
  /** Input feature dimension */
  inChannels: number;
  /** Output feature dimension */
  outChannels: number;
  /** Temporal encoding dimension */
  timeEncodingDim?: number;
  /** Number of attention heads */
  numHeads?: number;
  /** Dropout rate */
  dropout?: number;
  /** Number of temporal neighbors to sample */
  numNeighbors?: number;
}

/**
 * Temporal Graph Attention Network (TGAT)
 *
 * Combines graph attention with temporal encoding for dynamic graphs.
 * Uses time-aware attention to aggregate information from temporal neighbors.
 */
export class TGAT extends Module {
  private inChannels: number;
  private outChannels: number;
  private timeEncodingDim: number;
  private numHeads: number;
  private headDim: number;
  private dropout: number;
  private numNeighbors: number;

  // Parameters
  private queryWeight: Tensor;
  private keyWeight: Tensor;
  private valueWeight: Tensor;
  private timeLinear: Tensor;
  private outputProjection: Tensor;
  private bias: Tensor;

  constructor(config: TGATConfig) {
    super();
    this.inChannels = config.inChannels;
    this.outChannels = config.outChannels;
    this.timeEncodingDim = config.timeEncodingDim ?? 64;
    this.numHeads = config.numHeads ?? 4;
    this.headDim = Math.floor(this.outChannels / this.numHeads);
    this.dropout = config.dropout ?? 0.1;
    this.numNeighbors = config.numNeighbors ?? 10;

    // Combined input dim (features + time encoding)
    const combinedDim = this.inChannels + this.timeEncodingDim;

    // Initialize weights with Xavier initialization
    const queryStd = Math.sqrt(2.0 / (combinedDim + this.outChannels));
    const queryData = new Float32Array(combinedDim * this.outChannels);
    for (let i = 0; i < queryData.length; i++) {
      queryData[i] = (Math.random() * 2 - 1) * queryStd;
    }
    this.queryWeight = new Tensor(queryData, [combinedDim, this.outChannels]);
    this.registerParameter('queryWeight', this.queryWeight);

    const keyData = new Float32Array(combinedDim * this.outChannels);
    for (let i = 0; i < keyData.length; i++) {
      keyData[i] = (Math.random() * 2 - 1) * queryStd;
    }
    this.keyWeight = new Tensor(keyData, [combinedDim, this.outChannels]);
    this.registerParameter('keyWeight', this.keyWeight);

    const valueData = new Float32Array(combinedDim * this.outChannels);
    for (let i = 0; i < valueData.length; i++) {
      valueData[i] = (Math.random() * 2 - 1) * queryStd;
    }
    this.valueWeight = new Tensor(valueData, [combinedDim, this.outChannels]);
    this.registerParameter('valueWeight', this.valueWeight);

    // Time embedding linear layer
    const timeStd = Math.sqrt(2.0 / (1 + this.timeEncodingDim));
    const timeData = new Float32Array(this.timeEncodingDim);
    for (let i = 0; i < timeData.length; i++) {
      timeData[i] = (Math.random() * 2 - 1) * timeStd;
    }
    this.timeLinear = new Tensor(timeData, [1, this.timeEncodingDim]);
    this.registerParameter('timeLinear', this.timeLinear);

    // Output projection
    const outStd = Math.sqrt(2.0 / (this.outChannels + this.outChannels));
    const outData = new Float32Array(this.outChannels * this.outChannels);
    for (let i = 0; i < outData.length; i++) {
      outData[i] = (Math.random() * 2 - 1) * outStd;
    }
    this.outputProjection = new Tensor(outData, [this.outChannels, this.outChannels]);
    this.registerParameter('outputProjection', this.outputProjection);

    // Bias
    const biasData = new Float32Array(this.outChannels);
    this.bias = new Tensor(biasData, [this.outChannels]);
    this.registerParameter('bias', this.bias);
  }

  /**
   * Forward pass
   *
   * @param nodeFeatures Node features [numNodes, inChannels]
   * @param graph Temporal graph data
   * @param queryTimestamp Query timestamp for temporal attention
   * @param targetNodes Optional specific nodes to compute (default: all)
   */
  forward(
    nodeFeatures: Tensor,
    graph: TemporalGraphData,
    queryTimestamp: number,
    targetNodes?: number[]
  ): Tensor {
    const numNodes = targetNodes?.length ?? graph.totalNodes;
    const nodesToProcess = targetNodes ?? Array.from({ length: numNodes }, (_, i) => i);
    const output = new Float32Array(numNodes * this.outChannels);

    for (let i = 0; i < nodesToProcess.length; i++) {
      const nodeId = nodesToProcess[i] ?? i;
      const neighborhood = graph.getTemporalNeighborhood(
        nodeId,
        queryTimestamp,
        this.numNeighbors
      );

      const nodeOutput = this.computeNodeEmbedding(
        nodeId,
        nodeFeatures,
        neighborhood,
        queryTimestamp
      );

      for (let j = 0; j < this.outChannels; j++) {
        output[i * this.outChannels + j] = nodeOutput[j] ?? 0;
      }
    }

    return new Tensor(output, [numNodes, this.outChannels]);
  }

  /**
   * Compute embedding for a single node using temporal attention
   */
  private computeNodeEmbedding(
    nodeId: number,
    nodeFeatures: Tensor,
    neighborhood: TemporalNeighborhood,
    queryTimestamp: number
  ): Float32Array {
    const result = new Float32Array(this.outChannels);

    if (neighborhood.neighbors.length === 0) {
      // No neighbors - return transformed node features
      for (let o = 0; o < this.outChannels; o++) {
        let sum = 0;
        for (let i = 0; i < this.inChannels; i++) {
          sum += (nodeFeatures.data[nodeId * this.inChannels + i] ?? 0) *
                 (this.valueWeight.data[i * this.outChannels + o] ?? 0);
        }
        result[o] = sum + (this.bias.data[o] ?? 0);
      }
      return result;
    }

    // Compute query from target node
    const queryEmbed = this.computeQueryKeyValue(
      nodeId,
      nodeFeatures,
      queryTimestamp,
      this.queryWeight
    );

    // Compute keys and values from neighbors
    const keys: Float32Array[] = [];
    const values: Float32Array[] = [];

    for (let n = 0; n < neighborhood.neighbors.length; n++) {
      const neighborId = neighborhood.neighbors[n] ?? 0;
      const neighborTime = neighborhood.timestamps[n] ?? 0;

      keys.push(this.computeQueryKeyValue(neighborId, nodeFeatures, neighborTime, this.keyWeight));
      values.push(this.computeQueryKeyValue(neighborId, nodeFeatures, neighborTime, this.valueWeight));
    }

    // Compute attention scores
    const attentionScores = new Float32Array(neighborhood.neighbors.length);
    const scale = 1.0 / Math.sqrt(this.headDim);

    for (let n = 0; n < neighborhood.neighbors.length; n++) {
      const key = keys[n]!;
      let score = 0;
      for (let d = 0; d < this.outChannels; d++) {
        score += (queryEmbed[d] ?? 0) * (key[d] ?? 0);
      }
      attentionScores[n] = score * scale;
    }

    // Softmax
    let maxScore = -Infinity;
    for (let n = 0; n < attentionScores.length; n++) {
      if ((attentionScores[n] ?? 0) > maxScore) maxScore = attentionScores[n] ?? 0;
    }

    let sumExp = 0;
    for (let n = 0; n < attentionScores.length; n++) {
      attentionScores[n] = Math.exp((attentionScores[n] ?? 0) - maxScore);
      sumExp += attentionScores[n] ?? 0;
    }

    for (let n = 0; n < attentionScores.length; n++) {
      attentionScores[n] = (attentionScores[n] ?? 0) / (sumExp + 1e-10);
    }

    // Aggregate values
    for (let o = 0; o < this.outChannels; o++) {
      let sum = 0;
      for (let n = 0; n < neighborhood.neighbors.length; n++) {
        const val = values[n]![o] ?? 0;
        sum += (attentionScores[n] ?? 0) * val;
      }
      result[o] = sum + (this.bias.data[o] ?? 0);
    }

    return result;
  }

  /**
   * Compute query/key/value embedding with time encoding
   */
  private computeQueryKeyValue(
    nodeId: number,
    nodeFeatures: Tensor,
    timestamp: number,
    weight: Tensor
  ): Float32Array {
    const combinedDim = this.inChannels + this.timeEncodingDim;
    const result = new Float32Array(this.outChannels);

    // Time encoding
    const timeEncoding = new Float32Array(this.timeEncodingDim);
    for (let d = 0; d < this.timeEncodingDim; d++) {
      const freq = 1.0 / Math.pow(10000, (2 * Math.floor(d / 2)) / this.timeEncodingDim);
      if (d % 2 === 0) {
        timeEncoding[d] = Math.sin(timestamp * freq);
      } else {
        timeEncoding[d] = Math.cos(timestamp * freq);
      }
    }

    // Linear transform: [features || timeEncoding] @ weight
    for (let o = 0; o < this.outChannels; o++) {
      let sum = 0;
      // Node features part
      for (let i = 0; i < this.inChannels; i++) {
        sum += (nodeFeatures.data[nodeId * this.inChannels + i] ?? 0) *
               (weight.data[i * this.outChannels + o] ?? 0);
      }
      // Time encoding part
      for (let t = 0; t < this.timeEncodingDim; t++) {
        sum += (timeEncoding[t] ?? 0) *
               (weight.data[(this.inChannels + t) * this.outChannels + o] ?? 0);
      }
      result[o] = sum;
    }

    return result;
  }

  parameters(): Parameter[] {
    return [
      { name: 'queryWeight', tensor: this.queryWeight, requiresGrad: true },
      { name: 'keyWeight', tensor: this.keyWeight, requiresGrad: true },
      { name: 'valueWeight', tensor: this.valueWeight, requiresGrad: true },
      { name: 'timeLinear', tensor: this.timeLinear, requiresGrad: true },
      { name: 'outputProjection', tensor: this.outputProjection, requiresGrad: true },
      { name: 'bias', tensor: this.bias, requiresGrad: true },
    ];
  }
}

/**
 * Configuration for TGN Memory
 */
export interface TGNMemoryConfig {
  /** Memory dimension */
  memoryDim: number;
  /** Number of nodes */
  numNodes: number;
  /** Message dimension */
  messageDim?: number;
  /** Memory updater type */
  memoryUpdater?: 'gru' | 'rnn';
}

/**
 * Temporal Graph Network Memory Module
 *
 * Maintains a memory state for each node that gets updated
 * as new interactions occur.
 */
export class TGNMemory extends Module {
  private memoryDim: number;
  private numNodes: number;
  private messageDim: number;
  private memoryUpdater: 'gru' | 'rnn';

  // Memory state
  private memory: Tensor;
  private lastUpdate: Float32Array;

  // GRU parameters
  private Wz: Tensor;  // Update gate
  private Wr: Tensor;  // Reset gate
  private Wh: Tensor;  // Hidden state
  private Uz: Tensor;
  private Ur: Tensor;
  private Uh: Tensor;
  private bz: Tensor;
  private br: Tensor;
  private bh: Tensor;

  constructor(config: TGNMemoryConfig) {
    super();
    this.memoryDim = config.memoryDim;
    this.numNodes = config.numNodes;
    this.messageDim = config.messageDim ?? config.memoryDim;
    this.memoryUpdater = config.memoryUpdater ?? 'gru';

    // Initialize memory to zeros
    this.memory = new Tensor(
      new Float32Array(config.numNodes * config.memoryDim),
      [config.numNodes, config.memoryDim]
    );
    this.lastUpdate = new Float32Array(config.numNodes);

    // Initialize GRU parameters
    const stdv = Math.sqrt(2.0 / (this.messageDim + this.memoryDim));

    // Input weights
    const WzData = new Float32Array(this.messageDim * this.memoryDim);
    const WrData = new Float32Array(this.messageDim * this.memoryDim);
    const WhData = new Float32Array(this.messageDim * this.memoryDim);
    for (let i = 0; i < WzData.length; i++) {
      WzData[i] = (Math.random() * 2 - 1) * stdv;
      WrData[i] = (Math.random() * 2 - 1) * stdv;
      WhData[i] = (Math.random() * 2 - 1) * stdv;
    }
    this.Wz = new Tensor(WzData, [this.messageDim, this.memoryDim]);
    this.Wr = new Tensor(WrData, [this.messageDim, this.memoryDim]);
    this.Wh = new Tensor(WhData, [this.messageDim, this.memoryDim]);
    this.registerParameter('Wz', this.Wz);
    this.registerParameter('Wr', this.Wr);
    this.registerParameter('Wh', this.Wh);

    // Recurrent weights
    const UzData = new Float32Array(this.memoryDim * this.memoryDim);
    const UrData = new Float32Array(this.memoryDim * this.memoryDim);
    const UhData = new Float32Array(this.memoryDim * this.memoryDim);
    for (let i = 0; i < UzData.length; i++) {
      UzData[i] = (Math.random() * 2 - 1) * stdv;
      UrData[i] = (Math.random() * 2 - 1) * stdv;
      UhData[i] = (Math.random() * 2 - 1) * stdv;
    }
    this.Uz = new Tensor(UzData, [this.memoryDim, this.memoryDim]);
    this.Ur = new Tensor(UrData, [this.memoryDim, this.memoryDim]);
    this.Uh = new Tensor(UhData, [this.memoryDim, this.memoryDim]);
    this.registerParameter('Uz', this.Uz);
    this.registerParameter('Ur', this.Ur);
    this.registerParameter('Uh', this.Uh);

    // Biases
    this.bz = new Tensor(new Float32Array(this.memoryDim), [this.memoryDim]);
    this.br = new Tensor(new Float32Array(this.memoryDim), [this.memoryDim]);
    this.bh = new Tensor(new Float32Array(this.memoryDim), [this.memoryDim]);
    this.registerParameter('bz', this.bz);
    this.registerParameter('br', this.br);
    this.registerParameter('bh', this.bh);
  }

  /**
   * Get memory for specific nodes
   */
  forward(nodeIds: number[]): Tensor {
    const result = new Float32Array(nodeIds.length * this.memoryDim);

    for (let i = 0; i < nodeIds.length; i++) {
      const nodeId = nodeIds[i] ?? 0;
      for (let d = 0; d < this.memoryDim; d++) {
        result[i * this.memoryDim + d] =
          this.memory.data[nodeId * this.memoryDim + d] ?? 0;
      }
    }

    return new Tensor(result, [nodeIds.length, this.memoryDim]);
  }

  /**
   * Update memory for nodes based on messages
   */
  updateMemory(
    nodeIds: number[],
    messages: Tensor,
    timestamps: Float32Array
  ): void {
    for (let i = 0; i < nodeIds.length; i++) {
      const nodeId = nodeIds[i] ?? 0;
      const message = new Float32Array(this.messageDim);
      for (let d = 0; d < this.messageDim; d++) {
        message[d] = messages.data[i * this.messageDim + d] ?? 0;
      }

      const oldMemory = new Float32Array(this.memoryDim);
      for (let d = 0; d < this.memoryDim; d++) {
        oldMemory[d] = this.memory.data[nodeId * this.memoryDim + d] ?? 0;
      }

      const newMemory = this.gruUpdate(message, oldMemory);

      for (let d = 0; d < this.memoryDim; d++) {
        this.memory.data[nodeId * this.memoryDim + d] = newMemory[d] ?? 0;
      }
      this.lastUpdate[nodeId] = timestamps[i] ?? 0;
    }
  }

  /**
   * GRU update step
   */
  private gruUpdate(message: Float32Array, hiddenState: Float32Array): Float32Array {
    const newHidden = new Float32Array(this.memoryDim);

    // Compute gates
    const z = new Float32Array(this.memoryDim);  // Update gate
    const r = new Float32Array(this.memoryDim);  // Reset gate
    const h_tilde = new Float32Array(this.memoryDim);  // Candidate

    // z = sigmoid(Wz @ message + Uz @ hiddenState + bz)
    for (let d = 0; d < this.memoryDim; d++) {
      let zVal = this.bz.data[d] ?? 0;
      let rVal = this.br.data[d] ?? 0;

      for (let m = 0; m < this.messageDim; m++) {
        zVal += (message[m] ?? 0) * (this.Wz.data[m * this.memoryDim + d] ?? 0);
        rVal += (message[m] ?? 0) * (this.Wr.data[m * this.memoryDim + d] ?? 0);
      }
      for (let h = 0; h < this.memoryDim; h++) {
        zVal += (hiddenState[h] ?? 0) * (this.Uz.data[h * this.memoryDim + d] ?? 0);
        rVal += (hiddenState[h] ?? 0) * (this.Ur.data[h * this.memoryDim + d] ?? 0);
      }

      z[d] = 1 / (1 + Math.exp(-zVal));  // sigmoid
      r[d] = 1 / (1 + Math.exp(-rVal));  // sigmoid
    }

    // h_tilde = tanh(Wh @ message + Uh @ (r * hiddenState) + bh)
    for (let d = 0; d < this.memoryDim; d++) {
      let hVal = this.bh.data[d] ?? 0;

      for (let m = 0; m < this.messageDim; m++) {
        hVal += (message[m] ?? 0) * (this.Wh.data[m * this.memoryDim + d] ?? 0);
      }
      for (let h = 0; h < this.memoryDim; h++) {
        const gatedHidden = (r[h] ?? 0) * (hiddenState[h] ?? 0);
        hVal += gatedHidden * (this.Uh.data[h * this.memoryDim + d] ?? 0);
      }

      h_tilde[d] = Math.tanh(hVal);
    }

    // h = (1 - z) * hiddenState + z * h_tilde
    for (let d = 0; d < this.memoryDim; d++) {
      newHidden[d] = (1 - (z[d] ?? 0)) * (hiddenState[d] ?? 0) + (z[d] ?? 0) * (h_tilde[d] ?? 0);
    }

    return newHidden;
  }

  /**
   * Reset memory to initial state
   */
  resetMemory(): void {
    this.memory.data.fill(0);
    this.lastUpdate.fill(0);
  }

  /**
   * Get last update timestamps
   */
  getLastUpdate(nodeIds: number[]): Float32Array {
    const result = new Float32Array(nodeIds.length);
    for (let i = 0; i < nodeIds.length; i++) {
      result[i] = this.lastUpdate[nodeIds[i] ?? 0] ?? 0;
    }
    return result;
  }

  /**
   * Detach memory gradients (for truncated BPTT)
   */
  detachMemory(): void {
    const detachedData = new Float32Array(this.memory.data);
    this.memory = new Tensor(detachedData, [...this.memory.shape]);
  }

  // Getters
  get memoryState(): Tensor { return this.memory; }
  get dimension(): number { return this.memoryDim; }
  get nodeCount(): number { return this.numNodes; }

  parameters(): Parameter[] {
    return [
      { name: 'Wz', tensor: this.Wz, requiresGrad: true },
      { name: 'Wr', tensor: this.Wr, requiresGrad: true },
      { name: 'Wh', tensor: this.Wh, requiresGrad: true },
      { name: 'Uz', tensor: this.Uz, requiresGrad: true },
      { name: 'Ur', tensor: this.Ur, requiresGrad: true },
      { name: 'Uh', tensor: this.Uh, requiresGrad: true },
      { name: 'bz', tensor: this.bz, requiresGrad: true },
      { name: 'br', tensor: this.br, requiresGrad: true },
      { name: 'bh', tensor: this.bh, requiresGrad: true },
    ];
  }
}

/**
 * Temporal Graph Network (TGN) - Complete model combining memory and attention
 */
export interface TGNConfig {
  /** Node feature dimension */
  nodeFeatureDim: number;
  /** Memory dimension */
  memoryDim: number;
  /** Output embedding dimension */
  embeddingDim: number;
  /** Number of nodes */
  numNodes: number;
  /** Time encoding dimension */
  timeEncodingDim?: number;
  /** Number of attention heads */
  numHeads?: number;
  /** Number of temporal neighbors */
  numNeighbors?: number;
}

export class TGN extends Module {
  private memory: TGNMemory;
  private attention: TGAT;
  private embeddingDim: number;

  constructor(config: TGNConfig) {
    super();
    this.embeddingDim = config.embeddingDim;

    // Memory module
    this.memory = new TGNMemory({
      memoryDim: config.memoryDim,
      numNodes: config.numNodes,
      messageDim: config.nodeFeatureDim + config.memoryDim,
    });
    this.registerModule('memory', this.memory);

    // Temporal attention
    this.attention = new TGAT({
      inChannels: config.nodeFeatureDim + config.memoryDim,
      outChannels: config.embeddingDim,
      timeEncodingDim: config.timeEncodingDim ?? 64,
      numHeads: config.numHeads ?? 4,
      numNeighbors: config.numNeighbors ?? 10,
    });
    this.registerModule('attention', this.attention);
  }

  /**
   * Forward pass - compute embeddings for nodes at a given time
   */
  forward(
    nodeFeatures: Tensor,
    graph: TemporalGraphData,
    queryNodes: number[],
    queryTimestamp: number
  ): Tensor {
    // Get memory for query nodes
    const memories = this.memory.forward(queryNodes);

    // Concatenate node features with memory
    const numNodes = queryNodes.length;
    const featureDim = nodeFeatures.shape[1] ?? 0;
    const memoryDim = this.memory.dimension;
    const combinedDim = featureDim + memoryDim;

    const combinedFeatures = new Float32Array(numNodes * combinedDim);
    for (let i = 0; i < numNodes; i++) {
      const nodeId = queryNodes[i] ?? 0;
      // Copy node features
      for (let f = 0; f < featureDim; f++) {
        combinedFeatures[i * combinedDim + f] =
          nodeFeatures.data[nodeId * featureDim + f] ?? 0;
      }
      // Copy memory
      for (let m = 0; m < memoryDim; m++) {
        combinedFeatures[i * combinedDim + featureDim + m] =
          memories.data[i * memoryDim + m] ?? 0;
      }
    }

    const combinedTensor = new Tensor(combinedFeatures, [numNodes, combinedDim]);

    // Apply temporal attention
    return this.attention.forward(combinedTensor, graph, queryTimestamp, queryNodes);
  }

  /**
   * Process a batch of temporal events and update memory
   */
  processEvents(
    srcNodes: number[],
    dstNodes: number[],
    timestamps: Float32Array,
    nodeFeatures: Tensor
  ): void {
    const featureDim = nodeFeatures.shape[1] ?? 0;
    const memoryDim = this.memory.dimension;
    const messageDim = featureDim + memoryDim;

    // Create messages from source node features and memory
    const messages = new Float32Array(srcNodes.length * messageDim);
    for (let i = 0; i < srcNodes.length; i++) {
      const srcId = srcNodes[i] ?? 0;
      // Node features
      for (let f = 0; f < featureDim; f++) {
        messages[i * messageDim + f] = nodeFeatures.data[srcId * featureDim + f] ?? 0;
      }
      // Memory
      const srcMemory = this.memory.forward([srcId]);
      for (let m = 0; m < memoryDim; m++) {
        messages[i * messageDim + featureDim + m] = srcMemory.data[m] ?? 0;
      }
    }

    const messageTensor = new Tensor(messages, [srcNodes.length, messageDim]);

    // Update destination node memories
    this.memory.updateMemory(dstNodes, messageTensor, timestamps);
  }

  /**
   * Reset memory state
   */
  resetMemory(): void {
    this.memory.resetMemory();
  }

  parameters(): Parameter[] {
    return [
      ...this.memory.parameters(),
      ...this.attention.parameters(),
    ];
  }
}
