/**
 * BrowserGNN by Dr. Lee
 * EdgeConv Layer (Dynamic Graph CNN)
 *
 * Implementation of EdgeConv from:
 * "Dynamic Graph CNN for Learning on Point Clouds"
 * by Wang et al. (DGCNN, 2019)
 *
 * Formula: x_i' = max_{j ∈ N(i)} h_Θ(x_i, x_j - x_i)
 *
 * EdgeConv computes edge features from both the source node and the
 * difference between source and target nodes, enabling the network
 * to capture local geometric structure.
 *
 * Commonly used for:
 * - Point cloud classification/segmentation
 * - 3D shape analysis
 * - Molecular property prediction
 */

import { Tensor } from '../core/tensor';
import { GraphData } from '../core/graph';
import { MessagePassing } from '../core/sparse';
import { GPUSparse, GPUTensor, isGPUAvailable } from '../core/gpu-sparse';
import { Module } from '../nn/module';

export interface EdgeConvConfig {
  inChannels: number;
  outChannels: number;
  hiddenChannels?: number;      // MLP hidden dimension (default: outChannels)
  aggregation?: 'max' | 'mean' | 'sum';  // Aggregation method (default: 'max')
  bias?: boolean;               // Use bias in MLP (default: true)
}

/**
 * EdgeConv Layer (Dynamic Graph CNN)
 *
 * Computes edge features using both node features and pairwise differences:
 * e_ij = MLP([x_i || x_j - x_i])
 * x_i' = aggregate_{j ∈ N(i)} e_ij
 *
 * The concatenation [x_i || x_j - x_i] captures both absolute position
 * and relative geometric information.
 */
export class EdgeConv extends Module {
  readonly inChannels: number;
  readonly outChannels: number;
  readonly hiddenChannels: number;
  readonly aggregation: 'max' | 'mean' | 'sum';
  readonly useBias: boolean;

  constructor(config: EdgeConvConfig) {
    super();

    this.inChannels = config.inChannels;
    this.outChannels = config.outChannels;
    this.hiddenChannels = config.hiddenChannels ?? config.outChannels;
    this.aggregation = config.aggregation ?? 'max';
    this.useBias = config.bias ?? true;

    // Edge MLP input: [x_i || x_j - x_i] has size 2 * inChannels
    const mlpInputDim = 2 * this.inChannels;

    // Initialize MLP weights
    // Layer 1: 2*inChannels -> hiddenChannels
    const stdv1 = Math.sqrt(2.0 / (mlpInputDim + this.hiddenChannels));
    const weight1Data = new Float32Array(mlpInputDim * this.hiddenChannels);
    for (let i = 0; i < weight1Data.length; i++) {
      const u1 = Math.random();
      const u2 = Math.random();
      weight1Data[i] = stdv1 * Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    }
    const weight1 = new Tensor(weight1Data, [mlpInputDim, this.hiddenChannels]);
    this.registerParameter('mlp_weight1', weight1);

    if (this.useBias) {
      const bias1 = Tensor.zeros([this.hiddenChannels]);
      this.registerParameter('mlp_bias1', bias1);
    }

    // Layer 2: hiddenChannels -> outChannels
    const stdv2 = Math.sqrt(2.0 / (this.hiddenChannels + this.outChannels));
    const weight2Data = new Float32Array(this.hiddenChannels * this.outChannels);
    for (let i = 0; i < weight2Data.length; i++) {
      const u1 = Math.random();
      const u2 = Math.random();
      weight2Data[i] = stdv2 * Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    }
    const weight2 = new Tensor(weight2Data, [this.hiddenChannels, this.outChannels]);
    this.registerParameter('mlp_weight2', weight2);

    if (this.useBias) {
      const bias2 = Tensor.zeros([this.outChannels]);
      this.registerParameter('mlp_bias2', bias2);
    }
  }

  /**
   * Apply ReLU activation
   */
  private relu(tensor: Tensor): Tensor {
    const result = new Float32Array(tensor.size);
    for (let i = 0; i < tensor.size; i++) {
      result[i] = Math.max(0, tensor.data[i] ?? 0);
    }
    return new Tensor(result, tensor.shape);
  }

  /**
   * Compute edge features for all edges
   * e_ij = MLP([x_i || x_j - x_i])
   */
  private computeEdgeFeatures(
    x: Tensor,
    srcIndices: Uint32Array,
    tgtIndices: Uint32Array,
    numEdges: number
  ): Tensor {
    const mlpInputDim = 2 * this.inChannels;
    const edgeInput = new Float32Array(numEdges * mlpInputDim);

    // Build edge features: [x_tgt || x_src - x_tgt]
    // Note: In message passing, we gather FROM source TO target
    // So src_j -> tgt_i, and we want [x_i || x_j - x_i]
    for (let e = 0; e < numEdges; e++) {
      const src = srcIndices[e]!;  // j
      const tgt = tgtIndices[e]!;  // i

      for (let f = 0; f < this.inChannels; f++) {
        const x_i = x.data[tgt * this.inChannels + f] ?? 0;
        const x_j = x.data[src * this.inChannels + f] ?? 0;

        // [x_i || x_j - x_i]
        edgeInput[e * mlpInputDim + f] = x_i;
        edgeInput[e * mlpInputDim + this.inChannels + f] = x_j - x_i;
      }
    }

    const edgeTensor = new Tensor(edgeInput, [numEdges, mlpInputDim]);

    // Apply MLP Layer 1
    const weight1 = this._parameters.get('mlp_weight1')!.tensor;
    let hidden = edgeTensor.matmul(weight1);

    if (this.useBias) {
      const bias1 = this._parameters.get('mlp_bias1')!.tensor;
      for (let e = 0; e < numEdges; e++) {
        for (let f = 0; f < this.hiddenChannels; f++) {
          const idx = e * this.hiddenChannels + f;
          hidden.data[idx] = (hidden.data[idx] ?? 0) + (bias1.data[f] ?? 0);
        }
      }
    }

    hidden = this.relu(hidden);

    // Apply MLP Layer 2
    const weight2 = this._parameters.get('mlp_weight2')!.tensor;
    let output = hidden.matmul(weight2);

    if (this.useBias) {
      const bias2 = this._parameters.get('mlp_bias2')!.tensor;
      for (let e = 0; e < numEdges; e++) {
        for (let f = 0; f < this.outChannels; f++) {
          const idx = e * this.outChannels + f;
          output.data[idx] = (output.data[idx] ?? 0) + (bias2.data[f] ?? 0);
        }
      }
    }

    return output;
  }

  /**
   * Forward pass
   *
   * @param input GraphData with node features
   * @returns GraphData with updated node features
   */
  forward(input: GraphData): GraphData {
    const { x, edgeIndex, numEdges, numNodes } = input;

    // Validate input dimensions
    if (x.shape[1] !== this.inChannels) {
      throw new Error(
        `EdgeConv: Expected ${this.inChannels} input channels, got ${x.shape[1]}`
      );
    }

    // Get source and target indices
    const srcIndices = edgeIndex.slice(0, numEdges);
    const tgtIndices = edgeIndex.slice(numEdges);

    // Compute edge features
    const edgeFeatures = this.computeEdgeFeatures(x, srcIndices, tgtIndices, numEdges);

    // Aggregate edge features to nodes
    let output: Tensor;

    if (this.aggregation === 'max') {
      output = MessagePassing.scatterMax(edgeFeatures, tgtIndices, numNodes);
    } else if (this.aggregation === 'mean') {
      output = MessagePassing.scatterMean(edgeFeatures, tgtIndices, numNodes);
    } else {
      output = MessagePassing.scatterAdd(edgeFeatures, tgtIndices, numNodes);
    }

    return input.withFeatures(output);
  }

  /**
   * Async forward pass with GPU acceleration
   *
   * @param input GraphData with node features
   * @returns Promise<GraphData> with updated node features
   */
  async forwardAsync(input: GraphData): Promise<GraphData> {
    // If GPU not available, use synchronous CPU path
    if (!isGPUAvailable()) {
      return this.forward(input);
    }

    const { x, edgeIndex, numEdges, numNodes } = input;

    // Validate input dimensions
    if (x.shape[1] !== this.inChannels) {
      throw new Error(
        `EdgeConv: Expected ${this.inChannels} input channels, got ${x.shape[1]}`
      );
    }

    const srcIndices = edgeIndex.slice(0, numEdges);
    const tgtIndices = edgeIndex.slice(numEdges);

    // Build edge input tensor (CPU - requires custom indexing)
    const mlpInputDim = 2 * this.inChannels;
    const edgeInput = new Float32Array(numEdges * mlpInputDim);

    for (let e = 0; e < numEdges; e++) {
      const src = srcIndices[e]!;
      const tgt = tgtIndices[e]!;

      for (let f = 0; f < this.inChannels; f++) {
        const x_i = x.data[tgt * this.inChannels + f] ?? 0;
        const x_j = x.data[src * this.inChannels + f] ?? 0;
        edgeInput[e * mlpInputDim + f] = x_i;
        edgeInput[e * mlpInputDim + this.inChannels + f] = x_j - x_i;
      }
    }

    const edgeTensor = new Tensor(edgeInput, [numEdges, mlpInputDim]);

    // GPU-accelerated MLP
    const weight1 = this._parameters.get('mlp_weight1')!.tensor;
    let hidden = await GPUTensor.matmul(edgeTensor, weight1);

    if (this.useBias) {
      const bias1 = this._parameters.get('mlp_bias1')!.tensor;
      for (let e = 0; e < numEdges; e++) {
        for (let f = 0; f < this.hiddenChannels; f++) {
          const idx = e * this.hiddenChannels + f;
          hidden.data[idx] = (hidden.data[idx] ?? 0) + (bias1.data[f] ?? 0);
        }
      }
    }

    hidden = this.relu(hidden);

    const weight2 = this._parameters.get('mlp_weight2')!.tensor;
    let edgeFeatures = await GPUTensor.matmul(hidden, weight2);

    if (this.useBias) {
      const bias2 = this._parameters.get('mlp_bias2')!.tensor;
      for (let e = 0; e < numEdges; e++) {
        for (let f = 0; f < this.outChannels; f++) {
          const idx = e * this.outChannels + f;
          edgeFeatures.data[idx] = (edgeFeatures.data[idx] ?? 0) + (bias2.data[f] ?? 0);
        }
      }
    }

    // GPU-accelerated aggregation
    let output: Tensor;

    if (this.aggregation === 'max') {
      output = await GPUSparse.scatterMax(edgeFeatures, tgtIndices, numNodes);
    } else if (this.aggregation === 'mean') {
      output = await GPUSparse.scatterMean(edgeFeatures, tgtIndices, numNodes);
    } else {
      output = await GPUSparse.scatterAdd(edgeFeatures, tgtIndices, numNodes);
    }

    return input.withFeatures(output);
  }

  /**
   * Reset parameters
   */
  resetParameters(): void {
    const mlpInputDim = 2 * this.inChannels;

    const stdv1 = Math.sqrt(2.0 / (mlpInputDim + this.hiddenChannels));
    const weight1 = this._parameters.get('mlp_weight1')!.tensor;
    for (let i = 0; i < weight1.size; i++) {
      const u1 = Math.random();
      const u2 = Math.random();
      weight1.data[i] = stdv1 * Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    }

    const stdv2 = Math.sqrt(2.0 / (this.hiddenChannels + this.outChannels));
    const weight2 = this._parameters.get('mlp_weight2')!.tensor;
    for (let i = 0; i < weight2.size; i++) {
      const u1 = Math.random();
      const u2 = Math.random();
      weight2.data[i] = stdv2 * Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    }

    if (this.useBias) {
      const bias1 = this._parameters.get('mlp_bias1')!.tensor;
      bias1.data.fill(0);
      const bias2 = this._parameters.get('mlp_bias2')!.tensor;
      bias2.data.fill(0);
    }
  }

  /**
   * Get layer description
   */
  toString(): string {
    return `EdgeConv(${this.inChannels} -> ${this.outChannels}, agg=${this.aggregation})`;
  }
}
