/**
 * BrowserGNN by Dr. Lee
 * ChebConv Layer (Chebyshev Spectral Graph Convolution)
 *
 * Implementation of Chebyshev spectral convolution from:
 * "Convolutional Neural Networks on Graphs with Fast Localized Spectral Filtering"
 * by Defferrard et al. (2016)
 *
 * Formula: x' = Σ_{k=0}^{K-1} T_k(L̃) · X · Θ_k
 *
 * where:
 * - T_k(L̃) is the kth Chebyshev polynomial of the scaled Laplacian
 * - L̃ = 2L/λ_max - I (rescaled Laplacian for numerical stability)
 * - Θ_k is the kth filter parameter matrix
 *
 * ChebConv provides a localized spectral graph filter with K-hop support,
 * avoiding expensive eigen-decomposition of the graph Laplacian.
 */

import { Tensor } from '../core/tensor';
import { GraphData } from '../core/graph';
import { MessagePassing } from '../core/sparse';
import { GPUSparse, GPUTensor, isGPUAvailable } from '../core/gpu-sparse';
import { Module } from '../nn/module';

export interface ChebConvConfig {
  inChannels: number;
  outChannels: number;
  K?: number;                   // Order of Chebyshev polynomials (default: 3)
  bias?: boolean;               // Use bias (default: true)
  normalization?: 'sym' | 'rw'; // Laplacian normalization (default: 'sym')
  lambdaMax?: number;           // Largest eigenvalue estimate (default: 2.0)
}

/**
 * Chebyshev Spectral Graph Convolution Layer
 *
 * Uses Chebyshev polynomials to approximate spectral convolution:
 * x' = Σ_{k=0}^{K-1} T_k(L̃) X Θ_k
 *
 * Properties:
 * - K-localized: each layer considers K-hop neighborhoods
 * - Avoids eigen-decomposition: O(K|E|) complexity
 * - Spectral filtering in Chebyshev basis
 */
export class ChebConv extends Module {
  readonly inChannels: number;
  readonly outChannels: number;
  readonly K: number;
  readonly useBias: boolean;
  readonly normalization: 'sym' | 'rw';
  readonly lambdaMax: number;

  constructor(config: ChebConvConfig) {
    super();

    this.inChannels = config.inChannels;
    this.outChannels = config.outChannels;
    this.K = config.K ?? 3;
    this.useBias = config.bias ?? true;
    this.normalization = config.normalization ?? 'sym';
    this.lambdaMax = config.lambdaMax ?? 2.0;

    // Initialize K weight matrices (one for each Chebyshev order)
    const stdv = Math.sqrt(2.0 / (this.inChannels + this.outChannels));
    for (let k = 0; k < this.K; k++) {
      const weightData = new Float32Array(this.inChannels * this.outChannels);
      for (let i = 0; i < weightData.length; i++) {
        const u1 = Math.random();
        const u2 = Math.random();
        weightData[i] = stdv * Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
      }
      const weight = new Tensor(weightData, [this.inChannels, this.outChannels]);
      this.registerParameter(`weight_${k}`, weight);
    }

    if (this.useBias) {
      const bias = Tensor.zeros([this.outChannels]);
      this.registerParameter('bias', bias);
    }
  }

  /**
   * Compute node degrees from edge index
   */
  private computeDegrees(edgeIndex: Uint32Array, numEdges: number, numNodes: number): Float32Array {
    const degrees = new Float32Array(numNodes);
    const srcIndices = edgeIndex.slice(0, numEdges);

    for (let e = 0; e < numEdges; e++) {
      const idx = srcIndices[e]!;
      degrees[idx] = (degrees[idx] ?? 0) + 1;
    }

    return degrees;
  }

  /**
   * Apply scaled Laplacian: L̃ = 2L/λ_max - I
   * For symmetric normalization: L = I - D^{-1/2} A D^{-1/2}
   * So L̃ = 2(I - D^{-1/2} A D^{-1/2})/λ_max - I
   *      = -2 D^{-1/2} A D^{-1/2}/λ_max + (2/λ_max - 1)I
   */
  private applyScaledLaplacian(
    x: Tensor,
    edgeIndex: Uint32Array,
    numEdges: number,
    numNodes: number,
    degrees: Float32Array
  ): Tensor {
    const inChannels = x.shape[1]!;

    // Compute inverse sqrt degrees
    const degInvSqrt = new Float32Array(numNodes);
    for (let i = 0; i < numNodes; i++) {
      degInvSqrt[i] = degrees[i]! > 0 ? 1.0 / Math.sqrt(degrees[i]!) : 0;
    }

    const srcIndices = edgeIndex.slice(0, numEdges);
    const tgtIndices = edgeIndex.slice(numEdges);

    // Compute -2/λ_max * D^{-1/2} A D^{-1/2} x
    // = -2/λ_max * D^{-1/2} * scatter(gather(D^{-1/2} x))

    // First: scale x by D^{-1/2}
    const scaledX = new Float32Array(numNodes * inChannels);
    for (let i = 0; i < numNodes; i++) {
      for (let f = 0; f < inChannels; f++) {
        scaledX[i * inChannels + f] = (x.data[i * inChannels + f] ?? 0) * degInvSqrt[i]!;
      }
    }
    const scaledXTensor = new Tensor(scaledX, [numNodes, inChannels]);

    // Gather source features
    const srcFeatures = MessagePassing.gather(scaledXTensor, srcIndices);

    // Scatter to target nodes (sum aggregation)
    const aggregated = MessagePassing.scatterAdd(srcFeatures, tgtIndices, numNodes);

    // Scale by D^{-1/2} and -2/λ_max, add (2/λ_max - 1)*x
    const result = new Float32Array(numNodes * inChannels);
    const scale = -2.0 / this.lambdaMax;
    const diagScale = 2.0 / this.lambdaMax - 1.0;

    for (let i = 0; i < numNodes; i++) {
      for (let f = 0; f < inChannels; f++) {
        const idx = i * inChannels + f;
        result[idx] =
          scale * degInvSqrt[i]! * (aggregated.data[idx] ?? 0) +
          diagScale * (x.data[idx] ?? 0);
      }
    }

    return new Tensor(result, [numNodes, inChannels]);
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
        `ChebConv: Expected ${this.inChannels} input channels, got ${x.shape[1]}`
      );
    }

    // Compute degrees for normalization
    const degrees = this.computeDegrees(edgeIndex, numEdges, numNodes);

    // Chebyshev polynomial computation
    // T_0(L̃)x = x
    // T_1(L̃)x = L̃x
    // T_k(L̃)x = 2L̃·T_{k-1}(L̃)x - T_{k-2}(L̃)x

    let Tx_0 = x; // T_0 = I
    let Tx_1: Tensor | null = null;

    // Initialize output
    const outputData = new Float32Array(numNodes * this.outChannels);

    // k = 0: Θ_0 * T_0(L̃)x = Θ_0 * x
    const weight0 = this._parameters.get('weight_0')!.tensor;
    const out0 = x.matmul(weight0);
    for (let i = 0; i < outputData.length; i++) {
      outputData[i] = out0.data[i] ?? 0;
    }

    if (this.K > 1) {
      // k = 1: Θ_1 * T_1(L̃)x = Θ_1 * L̃x
      Tx_1 = this.applyScaledLaplacian(x, edgeIndex, numEdges, numNodes, degrees);
      const weight1 = this._parameters.get('weight_1')!.tensor;
      const out1 = Tx_1.matmul(weight1);
      for (let i = 0; i < outputData.length; i++) {
        outputData[i] = (outputData[i] ?? 0) + (out1.data[i] ?? 0);
      }
    }

    // k >= 2: Chebyshev recurrence
    for (let k = 2; k < this.K; k++) {
      // T_k = 2 L̃ T_{k-1} - T_{k-2}
      const LTx1 = this.applyScaledLaplacian(Tx_1!, edgeIndex, numEdges, numNodes, degrees);

      const Tx_k = new Float32Array(numNodes * this.inChannels);
      for (let i = 0; i < Tx_k.length; i++) {
        Tx_k[i] = 2 * (LTx1.data[i] ?? 0) - (Tx_0.data[i] ?? 0);
      }
      const Tx_kTensor = new Tensor(Tx_k, [numNodes, this.inChannels]);

      // Add Θ_k * T_k(L̃)x to output
      const weightK = this._parameters.get(`weight_${k}`)!.tensor;
      const outK = Tx_kTensor.matmul(weightK);
      for (let i = 0; i < outputData.length; i++) {
        outputData[i] = (outputData[i] ?? 0) + (outK.data[i] ?? 0);
      }

      // Shift for next iteration
      Tx_0 = Tx_1!;
      Tx_1 = Tx_kTensor;
    }

    // Add bias
    if (this.useBias) {
      const bias = this._parameters.get('bias')!.tensor;
      for (let i = 0; i < numNodes; i++) {
        for (let f = 0; f < this.outChannels; f++) {
          const idx = i * this.outChannels + f;
          outputData[idx] = (outputData[idx] ?? 0) + (bias.data[f] ?? 0);
        }
      }
    }

    const output = new Tensor(outputData, [numNodes, this.outChannels]);
    return input.withFeatures(output);
  }

  /**
   * Async forward pass with GPU acceleration
   */
  async forwardAsync(input: GraphData): Promise<GraphData> {
    // If GPU not available, use synchronous CPU path
    if (!isGPUAvailable()) {
      return this.forward(input);
    }

    const { x, edgeIndex, numEdges, numNodes } = input;

    if (x.shape[1] !== this.inChannels) {
      throw new Error(
        `ChebConv: Expected ${this.inChannels} input channels, got ${x.shape[1]}`
      );
    }

    const degrees = this.computeDegrees(edgeIndex, numEdges, numNodes);

    let Tx_0 = x;
    let Tx_1: Tensor | null = null;

    const outputData = new Float32Array(numNodes * this.outChannels);

    // k = 0
    const weight0 = this._parameters.get('weight_0')!.tensor;
    const out0 = await GPUTensor.matmul(x, weight0);
    for (let i = 0; i < outputData.length; i++) {
      outputData[i] = out0.data[i] ?? 0;
    }

    if (this.K > 1) {
      Tx_1 = this.applyScaledLaplacian(x, edgeIndex, numEdges, numNodes, degrees);
      const weight1 = this._parameters.get('weight_1')!.tensor;
      const out1 = await GPUTensor.matmul(Tx_1, weight1);
      for (let i = 0; i < outputData.length; i++) {
        outputData[i] = (outputData[i] ?? 0) + (out1.data[i] ?? 0);
      }
    }

    for (let k = 2; k < this.K; k++) {
      const LTx1 = this.applyScaledLaplacian(Tx_1!, edgeIndex, numEdges, numNodes, degrees);

      const Tx_k = new Float32Array(numNodes * this.inChannels);
      for (let i = 0; i < Tx_k.length; i++) {
        Tx_k[i] = 2 * (LTx1.data[i] ?? 0) - (Tx_0.data[i] ?? 0);
      }
      const Tx_kTensor = new Tensor(Tx_k, [numNodes, this.inChannels]);

      const weightK = this._parameters.get(`weight_${k}`)!.tensor;
      const outK = await GPUTensor.matmul(Tx_kTensor, weightK);
      for (let i = 0; i < outputData.length; i++) {
        outputData[i] = (outputData[i] ?? 0) + (outK.data[i] ?? 0);
      }

      Tx_0 = Tx_1!;
      Tx_1 = Tx_kTensor;
    }

    if (this.useBias) {
      const bias = this._parameters.get('bias')!.tensor;
      for (let i = 0; i < numNodes; i++) {
        for (let f = 0; f < this.outChannels; f++) {
          const idx = i * this.outChannels + f;
          outputData[idx] = (outputData[idx] ?? 0) + (bias.data[f] ?? 0);
        }
      }
    }

    const output = new Tensor(outputData, [numNodes, this.outChannels]);
    return input.withFeatures(output);
  }

  /**
   * Reset parameters
   */
  resetParameters(): void {
    const stdv = Math.sqrt(2.0 / (this.inChannels + this.outChannels));
    for (let k = 0; k < this.K; k++) {
      const weight = this._parameters.get(`weight_${k}`)!.tensor;
      for (let i = 0; i < weight.size; i++) {
        const u1 = Math.random();
        const u2 = Math.random();
        weight.data[i] = stdv * Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
      }
    }

    if (this.useBias) {
      const bias = this._parameters.get('bias')!.tensor;
      bias.data.fill(0);
    }
  }

  /**
   * Get layer description
   */
  toString(): string {
    return `ChebConv(${this.inChannels} -> ${this.outChannels}, K=${this.K})`;
  }
}
