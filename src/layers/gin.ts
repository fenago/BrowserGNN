/**
 * BrowserGNN by Dr. Lee
 * Graph Isomorphism Network (GIN) Layer
 *
 * Implementation of GIN layer from:
 * "How Powerful are Graph Neural Networks?"
 * by Xu et al. (2019)
 *
 * Formula: h_v' = MLP((1 + ε) · h_v + Σ_{u∈N(v)} h_u)
 * where ε is a learnable parameter (or fixed at 0)
 *
 * GIN is one of the most powerful GNN architectures for graph isomorphism testing
 * and is widely used for graph-level tasks like molecule classification.
 */

import { Tensor } from '../core/tensor';
import { GraphData } from '../core/graph';
import { MessagePassing } from '../core/sparse';
import { GPUSparse, GPUTensor, isGPUAvailable } from '../core/gpu-sparse';
import { Module } from '../nn/module';
import { Variable } from '../autograd/variable';

export interface GINConvConfig {
  inChannels: number;
  outChannels: number;
  hiddenChannels?: number;      // MLP hidden layer size (default: outChannels)
  epsilon?: number;             // Initial epsilon value (default: 0)
  trainEpsilon?: boolean;       // Whether to learn epsilon (default: true)
  bias?: boolean;               // Use bias in MLP layers (default: true)
  numLayers?: number;           // Number of MLP layers (default: 2)
}

/**
 * Graph Isomorphism Network Layer
 *
 * GIN aggregates neighbor features and applies an MLP:
 * x_i' = MLP((1 + ε) · x_i + Σ_{j∈N(i)} x_j)
 *
 * This is proven to be as powerful as the Weisfeiler-Lehman test
 * for distinguishing non-isomorphic graphs.
 */
export class GINConv extends Module {
  readonly inChannels: number;
  readonly outChannels: number;
  readonly hiddenChannels: number;
  readonly trainEpsilon: boolean;
  readonly useBias: boolean;
  readonly numLayers: number;

  // What the last forward pass computed, kept for backward()
  private _backwardCache: {
    x: Tensor;
    src: Uint32Array;
    dst: Uint32Array;
    eps: number;
    /** (1 + eps) x + sum of neighbours, [numNodes, inChannels] */
    combined: Tensor;
    /** MLP hidden layer after ReLU, [numNodes, hiddenChannels] */
    hidden: Tensor;
    numNodes: number;
  } | null = null;

  constructor(config: GINConvConfig) {
    super();

    this.inChannels = config.inChannels;
    this.outChannels = config.outChannels;
    this.hiddenChannels = config.hiddenChannels ?? config.outChannels;
    this.trainEpsilon = config.trainEpsilon ?? true;
    this.useBias = config.bias ?? true;
    this.numLayers = config.numLayers ?? 2;

    // Initialize epsilon (learnable or fixed)
    const epsilonData = new Float32Array([config.epsilon ?? 0]);
    const epsilon = new Tensor(epsilonData, [1]);
    if (this.trainEpsilon) {
      this.registerParameter('epsilon', epsilon);
    } else {
      // Store as buffer (non-trainable)
      this.registerBuffer('epsilon', epsilon);
    }

    // Initialize MLP weights
    // Layer 1: inChannels -> hiddenChannels
    const stdv1 = Math.sqrt(2.0 / (this.inChannels + this.hiddenChannels));
    const weight1Data = new Float32Array(this.inChannels * this.hiddenChannels);
    for (let i = 0; i < weight1Data.length; i++) {
      const u1 = Math.random();
      const u2 = Math.random();
      weight1Data[i] = stdv1 * Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    }
    const weight1 = new Tensor(weight1Data, [this.inChannels, this.hiddenChannels]);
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
   * Apply ReLU activation in-place
   */
  private relu(tensor: Tensor): Tensor {
    const result = new Float32Array(tensor.size);
    for (let i = 0; i < tensor.size; i++) {
      result[i] = Math.max(0, tensor.data[i] ?? 0);
    }
    return new Tensor(result, tensor.shape);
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
        `GINConv: Expected ${this.inChannels} input channels, got ${x.shape[1]}`
      );
    }

    // Step 1: Gather source node features
    const srcFeatures = MessagePassing.gather(
      x,
      edgeIndex.slice(0, numEdges)
    );

    // Step 2: Aggregate neighbor features using sum
    const aggregated = MessagePassing.scatterAdd(
      srcFeatures,
      edgeIndex.slice(numEdges),
      numNodes
    );

    // Step 3: Apply (1 + ε) scaling to self-features and add aggregated neighbors
    // combined = (1 + ε) · x + aggregated
    const epsilon = this.trainEpsilon
      ? this._parameters.get('epsilon')!.tensor
      : this._buffers.get('epsilon')!;
    const eps = epsilon.data[0] ?? 0;

    const combined = new Float32Array(numNodes * this.inChannels);
    for (let i = 0; i < numNodes; i++) {
      for (let f = 0; f < this.inChannels; f++) {
        const idx = i * this.inChannels + f;
        combined[idx] = (1 + eps) * (x.data[idx] ?? 0) + (aggregated.data[idx] ?? 0);
      }
    }
    const combinedTensor = new Tensor(combined, [numNodes, this.inChannels]);

    // Step 4: Apply MLP
    // Layer 1: Linear + ReLU
    const weight1 = this._parameters.get('mlp_weight1')!.tensor;
    let hidden = combinedTensor.matmul(weight1);

    if (this.useBias) {
      const bias1 = this._parameters.get('mlp_bias1')!.tensor;
      for (let i = 0; i < numNodes; i++) {
        for (let f = 0; f < this.hiddenChannels; f++) {
          const idx = i * this.hiddenChannels + f;
          hidden.data[idx] = (hidden.data[idx] ?? 0) + (bias1.data[f] ?? 0);
        }
      }
    }

    hidden = this.relu(hidden);

    // Layer 2: Linear
    const weight2 = this._parameters.get('mlp_weight2')!.tensor;
    let output = hidden.matmul(weight2);

    if (this.useBias) {
      const bias2 = this._parameters.get('mlp_bias2')!.tensor;
      for (let i = 0; i < numNodes; i++) {
        for (let f = 0; f < this.outChannels; f++) {
          const idx = i * this.outChannels + f;
          output.data[idx] = (output.data[idx] ?? 0) + (bias2.data[f] ?? 0);
        }
      }
    }

    this._cacheForBackward(input, eps, combinedTensor, hidden);

    // Return new GraphData with updated features
    return input.withFeatures(output);
  }

  /**
   * Async forward pass with GPU acceleration
   *
   * Uses WebGPU compute shaders when available for acceleration.
   * Falls back to CPU otherwise.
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
        `GINConv: Expected ${this.inChannels} input channels, got ${x.shape[1]}`
      );
    }

    // Step 1: GPU-accelerated gather
    const srcFeatures = await GPUSparse.gather(
      x,
      edgeIndex.slice(0, numEdges)
    );

    // Step 2: GPU-accelerated scatter-add
    const aggregated = await GPUSparse.scatterAdd(
      srcFeatures,
      edgeIndex.slice(numEdges),
      numNodes
    );

    // Step 3: Apply (1 + ε) scaling and combine (CPU - element-wise)
    const epsilon = this.trainEpsilon
      ? this._parameters.get('epsilon')!.tensor
      : this._buffers.get('epsilon')!;
    const eps = epsilon.data[0] ?? 0;

    const combined = new Float32Array(numNodes * this.inChannels);
    for (let i = 0; i < numNodes; i++) {
      for (let f = 0; f < this.inChannels; f++) {
        const idx = i * this.inChannels + f;
        combined[idx] = (1 + eps) * (x.data[idx] ?? 0) + (aggregated.data[idx] ?? 0);
      }
    }
    const combinedTensor = new Tensor(combined, [numNodes, this.inChannels]);

    // Step 4: GPU-accelerated MLP
    const weight1 = this._parameters.get('mlp_weight1')!.tensor;
    let hidden = await GPUTensor.matmul(combinedTensor, weight1);

    if (this.useBias) {
      const bias1 = this._parameters.get('mlp_bias1')!.tensor;
      for (let i = 0; i < numNodes; i++) {
        for (let f = 0; f < this.hiddenChannels; f++) {
          const idx = i * this.hiddenChannels + f;
          hidden.data[idx] = (hidden.data[idx] ?? 0) + (bias1.data[f] ?? 0);
        }
      }
    }

    hidden = this.relu(hidden);

    const weight2 = this._parameters.get('mlp_weight2')!.tensor;
    let output = await GPUTensor.matmul(hidden, weight2);

    if (this.useBias) {
      const bias2 = this._parameters.get('mlp_bias2')!.tensor;
      for (let i = 0; i < numNodes; i++) {
        for (let f = 0; f < this.outChannels; f++) {
          const idx = i * this.outChannels + f;
          output.data[idx] = (output.data[idx] ?? 0) + (bias2.data[f] ?? 0);
        }
      }
    }

    this._cacheForBackward(input, eps, combinedTensor, hidden);

    return input.withFeatures(output);
  }

  /**
   * Remember what backward() needs from this forward pass (references, no copies).
   */
  private _cacheForBackward(input: GraphData, eps: number, combined: Tensor, hidden: Tensor): void {
    const { x, edgeIndex, numEdges, numNodes } = input;
    this._backwardCache = {
      x,
      src: edgeIndex.subarray(0, numEdges),
      dst: edgeIndex.subarray(numEdges, 2 * numEdges),
      eps,
      combined,
      hidden,
      numNodes,
    };
  }

  /**
   * Trainable parameters as autograd Variables, in the order
   * [epsilon, mlp_weight1, mlp_bias1, mlp_weight2, mlp_bias2]. epsilon is included only
   * when trainEpsilon is true, the biases only when bias is true. The same Variable
   * objects are returned on every call and share memory with the layer's parameters.
   */
  getTrainableVariables(): Variable[] {
    return this._ownTrainableVariables();
  }

  /**
   * Backward pass for the most recent forward() call.
   *
   * The layer computes
   *   c   = (1 + eps) x + sum of neighbours' x
   *   h   = ReLU(c W1 + b1)
   *   out = h W2 + b2
   * Given dOut = dLoss/dOut this adds the gradients of W2, b2, W1, b1 and (when it is
   * trainable) eps to their Variables and returns dLoss/dX:
   *   dW2 = h^T dOut,  db2 = column sums of dOut,  dh = dOut W2^T
   *   dpre = dh where h > 0, else 0
   *   dW1 = c^T dpre,  db1 = column sums of dpre,  dc = dpre W1^T
   *   deps = sum of dc * x
   *   dX = (1 + eps) dc + (each edge passes its target's dc back to its source)
   * Sums are accumulated in double precision.
   *
   * @param gradOutput dLoss/dOut, shape [numNodes, outChannels]
   * @returns dLoss/dX, shape [numNodes, inChannels]
   */
  backward(gradOutput: Tensor): Tensor {
    const cache = this._backwardCache;
    if (!cache) {
      throw new Error('GINConv.backward: call forward() before backward()');
    }
    const { x, src, dst, eps, combined, hidden, numNodes } = cache;
    const inC = this.inChannels;
    const hidC = this.hiddenChannels;
    const outC = this.outChannels;
    if (gradOutput.shape[0] !== numNodes || gradOutput.shape[1] !== outC) {
      throw new Error(
        `GINConv.backward: expected gradient of shape [${numNodes}, ${outC}], got [${gradOutput.shape.join(', ')}]`
      );
    }

    const dOut = gradOutput.data;
    const weight1 = this._parameters.get('mlp_weight1')!.tensor.data;
    const weight2 = this._parameters.get('mlp_weight2')!.tensor.data;

    // Second linear layer, then the ReLU
    const dW2 = new Float64Array(hidC * outC);
    const dPre = new Float64Array(numNodes * hidC);
    for (let n = 0; n < numNodes; n++) {
      for (let q = 0; q < hidC; q++) {
        const hv = hidden.data[n * hidC + q]!;
        let acc = 0;
        for (let o = 0; o < outC; o++) {
          const g = dOut[n * outC + o]!;
          dW2[q * outC + o]! += hv * g;
          acc += g * weight2[q * outC + o]!;
        }
        // hidden = ReLU(pre): the gradient passes only where pre > 0, i.e. hidden > 0
        dPre[n * hidC + q] = hv > 0 ? acc : 0;
      }
    }

    // First linear layer
    const dW1 = new Float64Array(inC * hidC);
    const dComb = new Float64Array(numNodes * inC);
    for (let n = 0; n < numNodes; n++) {
      for (let i = 0; i < inC; i++) {
        const cv = combined.data[n * inC + i]!;
        let acc = 0;
        for (let q = 0; q < hidC; q++) {
          const g = dPre[n * hidC + q]!;
          dW1[i * hidC + q]! += cv * g;
          acc += g * weight1[i * hidC + q]!;
        }
        dComb[n * inC + i] = acc;
      }
    }

    // combined = (1 + eps) x + sum over incoming edges of x_source
    const dX = new Float64Array(numNodes * inC);
    let dEps = 0;
    for (let i = 0; i < dX.length; i++) {
      dX[i] = (1 + eps) * dComb[i]!;
      dEps += dComb[i]! * x.data[i]!;
    }
    for (let e = 0; e < src.length; e++) {
      const s = src[e]!;
      const t = dst[e]!;
      for (let i = 0; i < inC; i++) dX[s * inC + i]! += dComb[t * inC + i]!;
    }

    const columnSums = (grad: ArrayLike<number>, width: number): Float32Array => {
      const sums = new Float64Array(width);
      for (let n = 0; n < numNodes; n++) {
        for (let o = 0; o < width; o++) sums[o]! += grad[n * width + o]!;
      }
      return Float32Array.from(sums);
    };

    for (const variable of this.getTrainableVariables()) {
      if (variable.name === 'epsilon') {
        variable.accumulateGrad(new Tensor(new Float32Array([dEps]), [1]));
      } else if (variable.name === 'mlp_weight1') {
        variable.accumulateGrad(new Tensor(Float32Array.from(dW1), [inC, hidC]));
      } else if (variable.name === 'mlp_bias1') {
        variable.accumulateGrad(new Tensor(columnSums(dPre, hidC), [hidC]));
      } else if (variable.name === 'mlp_weight2') {
        variable.accumulateGrad(new Tensor(Float32Array.from(dW2), [hidC, outC]));
      } else if (variable.name === 'mlp_bias2') {
        variable.accumulateGrad(new Tensor(columnSums(dOut, outC), [outC]));
      }
    }

    return new Tensor(Float32Array.from(dX), [numNodes, inC]);
  }

  /**
   * Reset parameters to initial values
   */
  resetParameters(): void {
    // Reset epsilon
    if (this.trainEpsilon) {
      const epsilon = this._parameters.get('epsilon')!.tensor;
      epsilon.data[0] = 0;
    }

    // Reset MLP weights with Xavier initialization
    const stdv1 = Math.sqrt(2.0 / (this.inChannels + this.hiddenChannels));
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
    return `GINConv(${this.inChannels} -> ${this.outChannels}, hidden=${this.hiddenChannels}, trainEps=${this.trainEpsilon})`;
  }
}
