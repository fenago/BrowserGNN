/**
 * BrowserGNN by Dr. Lee
 * TAGConv Layer (Topology Adaptive Graph Convolution)
 *
 * Implementation of TAGConv from:
 * "Topology Adaptive Graph Convolutional Networks"
 * by Du et al. (2017)
 *
 * Formula: x' = Σ_{k=0}^{K} Â^k X Θ_k, with Â = D^{-1/2} (A + I) D^{-1/2}
 *
 * Note: this layer adds a self-loop to every node that lacks one before normalizing
 * (PyTorch Geometric's TAGConv does not add self-loops). With `normalize: false`,
 * Â = A + I.
 *
 * where:
 * - Â^k is the normalized adjacency applied k times (k hops)
 * - D is the degree matrix of A + I
 * - Θ_k is the learnable weight for hop k
 *
 * TAGConv efficiently captures multi-hop neighborhood information
 * with a fixed number of parameters per hop.
 */

import { Tensor } from '../core/tensor';
import { GraphData } from '../core/graph';
import { MessagePassing, computeGCNNorm } from '../core/sparse';
import { GPUTensor, isGPUAvailable } from '../core/gpu-sparse';
import { Module } from '../nn/module';

export interface TAGConvConfig {
  inChannels: number;
  outChannels: number;
  K?: number;                    // Number of hops (default: 3)
  bias?: boolean;                // Use bias (default: true)
  normalize?: boolean;           // Use symmetric normalization (default: true)
}

/**
 * Topology Adaptive Graph Convolution Layer
 *
 * Aggregates information from multiple hops with learnable weights per hop.
 * Unlike ChebConv which uses Chebyshev polynomials, TAGConv directly
 * computes powers of the normalized adjacency matrix.
 *
 * Example usage:
 * ```typescript
 * const conv = new TAGConv({
 *   inChannels: 64,
 *   outChannels: 32,
 *   K: 3  // Consider up to 3-hop neighbors
 * });
 *
 * const output = conv.forward(graphData);
 * ```
 */
export class TAGConv extends Module {
  readonly inChannels: number;
  readonly outChannels: number;
  readonly K: number;
  readonly useBias: boolean;
  readonly normalize: boolean;

  constructor(config: TAGConvConfig) {
    super();

    this.inChannels = config.inChannels;
    this.outChannels = config.outChannels;
    this.K = config.K ?? 3;
    this.useBias = config.bias ?? true;
    this.normalize = config.normalize ?? true;

    // Initialize weight matrices (one for each hop: 0, 1, ..., K)
    const stdv = Math.sqrt(2.0 / (this.inChannels + this.outChannels));
    for (let k = 0; k <= this.K; k++) {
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
   * Compute normalized adjacency propagation: D^{-1/2} A D^{-1/2} x
   */
  private propagate(
    x: Tensor,
    edgeIndex: Uint32Array,
    numEdges: number,
    numNodes: number,
    norm: Float32Array
  ): Tensor {
    const numFeatures = x.shape[1]!;

    // Gather source node features
    const srcIndices = edgeIndex.slice(0, numEdges);
    const tgtIndices = edgeIndex.slice(numEdges);

    const srcFeatures = MessagePassing.gather(x, srcIndices);

    // Apply normalization coefficients
    const normalizedMessages = new Float32Array(numEdges * numFeatures);
    for (let e = 0; e < numEdges; e++) {
      for (let f = 0; f < numFeatures; f++) {
        normalizedMessages[e * numFeatures + f] =
          srcFeatures.data[e * numFeatures + f]! * norm[e]!;
      }
    }
    const normalizedTensor = new Tensor(normalizedMessages, [numEdges, numFeatures]);

    // Aggregate to target nodes
    return MessagePassing.scatterAdd(normalizedTensor, tgtIndices, numNodes);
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
        `TAGConv: Expected ${this.inChannels} input channels, got ${x.shape[1]}`
      );
    }

    // Add the missing self-loops. GraphData.addSelfLoops() only adds a loop to nodes
    // that do not have one, so it is called unconditionally: skipping it whenever the
    // graph already had one self-loop left every other node without its own.
    const processedGraph = input.addSelfLoops();

    // Compute normalization coefficients
    const norm = this.normalize
      ? computeGCNNorm(processedGraph.edgeIndex, processedGraph.numEdges, numNodes, false)
      : new Float32Array(processedGraph.numEdges).fill(1);

    // Initialize output
    const outputData = new Float32Array(numNodes * this.outChannels);

    // k = 0: Original features (no propagation)
    const weight0 = this._parameters.get('weight_0')!.tensor;
    const out0 = x.matmul(weight0);
    for (let i = 0; i < outputData.length; i++) {
      outputData[i] = out0.data[i]!;
    }

    // k > 0: Multi-hop propagation
    let h = x; // Current propagated features
    for (let k = 1; k <= this.K; k++) {
      // Propagate: h = D^{-1/2} A D^{-1/2} h
      h = this.propagate(
        h,
        processedGraph.edgeIndex,
        processedGraph.numEdges,
        numNodes,
        norm
      );

      // Transform and add to output
      const weightK = this._parameters.get(`weight_${k}`)!.tensor;
      const outK = h.matmul(weightK);
      const outKData = outK.data as Float32Array;
      for (let i = 0; i < outputData.length; i++) {
        const outVal = outputData[i] ?? 0;
        const addVal = outKData[i] ?? 0;
        outputData[i] = outVal + addVal;
      }
    }

    // Add bias
    if (this.useBias) {
      const bias = this._parameters.get('bias')!.tensor;
      const biasData = bias.data as Float32Array;
      for (let i = 0; i < numNodes; i++) {
        for (let f = 0; f < this.outChannels; f++) {
          const idx = i * this.outChannels + f;
          const outVal = outputData[idx] ?? 0;
          const biasVal = biasData[f] ?? 0;
          outputData[idx] = outVal + biasVal;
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
    if (!isGPUAvailable()) {
      return this.forward(input);
    }

    const { x, edgeIndex, numEdges, numNodes } = input;

    if (x.shape[1] !== this.inChannels) {
      throw new Error(
        `TAGConv: Expected ${this.inChannels} input channels, got ${x.shape[1]}`
      );
    }

    // See forward(): always add the missing self-loops
    const processedGraph = input.addSelfLoops();

    const norm = this.normalize
      ? computeGCNNorm(processedGraph.edgeIndex, processedGraph.numEdges, numNodes, false)
      : new Float32Array(processedGraph.numEdges).fill(1);

    const outputData = new Float32Array(numNodes * this.outChannels);

    // k = 0: GPU-accelerated matmul
    const weight0 = this._parameters.get('weight_0')!.tensor;
    const out0 = await GPUTensor.matmul(x, weight0);
    for (let i = 0; i < outputData.length; i++) {
      outputData[i] = out0.data[i]!;
    }

    // k > 0: Multi-hop with GPU matmul
    let h = x;
    for (let k = 1; k <= this.K; k++) {
      h = this.propagate(
        h,
        processedGraph.edgeIndex,
        processedGraph.numEdges,
        numNodes,
        norm
      );

      const weightK = this._parameters.get(`weight_${k}`)!.tensor;
      const outK = await GPUTensor.matmul(h, weightK);
      const outKData = outK.data as Float32Array;
      for (let i = 0; i < outputData.length; i++) {
        const outVal = outputData[i] ?? 0;
        const addVal = outKData[i] ?? 0;
        outputData[i] = outVal + addVal;
      }
    }

    if (this.useBias) {
      const bias = this._parameters.get('bias')!.tensor;
      const biasData = bias.data as Float32Array;
      for (let i = 0; i < numNodes; i++) {
        for (let f = 0; f < this.outChannels; f++) {
          const idx = i * this.outChannels + f;
          const outVal = outputData[idx] ?? 0;
          const biasVal = biasData[f] ?? 0;
          outputData[idx] = outVal + biasVal;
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

    for (let k = 0; k <= this.K; k++) {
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
    return `TAGConv(${this.inChannels} -> ${this.outChannels}, K=${this.K})`;
  }
}
