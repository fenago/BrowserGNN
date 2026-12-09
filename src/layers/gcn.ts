/**
 * BrowserGNN by Dr. Lee
 * Graph Convolutional Network (GCN) Layer
 *
 * Implementation of GCN layer from:
 * "Semi-Supervised Classification with Graph Convolutional Networks"
 * by Kipf & Welling (2017)
 *
 * Formula: H' = σ(D̃^{-1/2} Ã D̃^{-1/2} H W)
 * where Ã = A + I (adjacency with self-loops)
 * and D̃ is the degree matrix of Ã
 */

import { Tensor } from '../core/tensor';
import { GraphData } from '../core/graph';
import { MessagePassing, computeGCNNorm } from '../core/sparse';
import { GPUSparse, GPUTensor, isGPUAvailable } from '../core/gpu-sparse';
import { Module } from '../nn/module';
import { Variable } from '../autograd/variable';

export interface GCNConvConfig {
  inChannels: number;
  outChannels: number;
  bias?: boolean;
  addSelfLoops?: boolean;
  normalize?: boolean;
}

/**
 * Graph Convolutional Layer
 *
 * Performs message passing with symmetric normalization:
 * x_i' = W · Σ_{j∈N(i)∪{i}} (1/√(d_i·d_j)) · x_j
 */
export class GCNConv extends Module {
  readonly inChannels: number;
  readonly outChannels: number;
  readonly addSelfLoops: boolean;
  readonly normalize: boolean;
  readonly useBias: boolean;

  // Cached normalization coefficients
  private cachedNorm: Float32Array | null = null;
  private cachedGraphId: string | null = null;

  // Trainable views of the parameters (same memory as the parameter tensors)
  private _variables: Map<string, Variable> = new Map();

  // What the last forward pass saw, kept for backward()
  private _backwardCache: {
    x: Tensor;
    src: Uint32Array;
    dst: Uint32Array;
    norm: Float32Array | null;
    numNodes: number;
  } | null = null;

  constructor(config: GCNConvConfig) {
    super();

    this.inChannels = config.inChannels;
    this.outChannels = config.outChannels;
    this.addSelfLoops = config.addSelfLoops ?? true;
    this.normalize = config.normalize ?? true;
    this.useBias = config.bias ?? true;

    // Initialize weight matrix using Xavier initialization
    const stdv = Math.sqrt(2.0 / (this.inChannels + this.outChannels));
    const weightData = new Float32Array(this.inChannels * this.outChannels);
    for (let i = 0; i < weightData.length; i++) {
      const u1 = Math.random();
      const u2 = Math.random();
      weightData[i] = stdv * Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    }
    const weight = new Tensor(weightData, [this.inChannels, this.outChannels]);
    this.registerParameter('weight', weight);

    // Initialize bias
    if (this.useBias) {
      const bias = Tensor.zeros([this.outChannels]);
      this.registerParameter('bias', bias);
    }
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
        `GCNConv: Expected ${this.inChannels} input channels, got ${x.shape[1]}`
      );
    }

    // Add the missing self-loops. GraphData.addSelfLoops() only adds a loop to nodes
    // that do not have one, so this is correct when some nodes already have a self-loop
    // (same result as PyTorch Geometric's add_remaining_self_loops).
    let processedGraph = input;
    if (this.addSelfLoops) {
      processedGraph = input.addSelfLoops();
    }

    const weight = this._parameters.get('weight')!.tensor;

    // Step 1: Transform features: H_transformed = X @ W
    // X: [numNodes, inChannels], W: [inChannels, outChannels]
    const transformed = x.matmul(weight);

    // Step 2: Message passing with normalization
    let output: Tensor;

    let norm: Float32Array | null = null;

    if (this.normalize) {
      // Compute normalization coefficients
      norm = computeGCNNorm(
        processedGraph.edgeIndex,
        processedGraph.numEdges,
        numNodes,
        false // Already added self-loops above
      );

      // Gather source node features
      const srcFeatures = MessagePassing.gather(
        transformed,
        processedGraph.edgeIndex.slice(0, processedGraph.numEdges)
      );

      // Apply normalization to messages
      const normalizedMessages = new Float32Array(srcFeatures.size);
      for (let i = 0; i < processedGraph.numEdges; i++) {
        for (let f = 0; f < this.outChannels; f++) {
          normalizedMessages[i * this.outChannels + f] =
            srcFeatures.data[i * this.outChannels + f]! * norm[i]!;
        }
      }
      const normalizedTensor = new Tensor(normalizedMessages, srcFeatures.shape);

      // Aggregate to target nodes
      output = MessagePassing.scatterAdd(
        normalizedTensor,
        processedGraph.edgeIndex.slice(processedGraph.numEdges),
        numNodes
      );
    } else {
      // Simple sum aggregation without normalization
      const srcFeatures = MessagePassing.gather(
        transformed,
        processedGraph.edgeIndex.slice(0, processedGraph.numEdges)
      );
      output = MessagePassing.scatterAdd(
        srcFeatures,
        processedGraph.edgeIndex.slice(processedGraph.numEdges),
        numNodes
      );
    }

    this._cacheForBackward(x, processedGraph, norm, numNodes);

    // Step 3: Add bias
    if (this.useBias) {
      const bias = this._parameters.get('bias')!.tensor;
      for (let i = 0; i < numNodes; i++) {
        for (let f = 0; f < this.outChannels; f++) {
          const idx = i * this.outChannels + f;
          output.data[idx] = (output.data[idx] ?? 0) + (bias.data[f] ?? 0);
        }
      }
    }

    // Return new GraphData with updated features
    return input.withFeatures(output);
  }

  /**
   * Async forward pass with GPU acceleration
   *
   * Uses WebGPU compute shaders when available for 5-10x speedup
   * on graphs with 1000+ nodes. Falls back to CPU otherwise.
   *
   * @param input GraphData with node features
   * @returns Promise<GraphData> with updated node features
   */
  async forwardAsync(input: GraphData): Promise<GraphData> {
    // If GPU not available, use synchronous CPU path
    if (!isGPUAvailable()) {
      return this.forward(input);
    }

    const { x, numNodes } = input;

    // Validate input dimensions
    if (x.shape[1] !== this.inChannels) {
      throw new Error(
        `GCNConv: Expected ${this.inChannels} input channels, got ${x.shape[1]}`
      );
    }

    // Add the missing self-loops. GraphData.addSelfLoops() only adds a loop to nodes
    // that do not have one, so this is correct when some nodes already have a self-loop
    // (same result as PyTorch Geometric's add_remaining_self_loops).
    let processedGraph = input;
    if (this.addSelfLoops) {
      processedGraph = input.addSelfLoops();
    }

    const weight = this._parameters.get('weight')!.tensor;

    // Step 1: GPU-accelerated matrix multiplication: H_transformed = X @ W
    const transformed = await GPUTensor.matmul(x, weight);

    // Step 2: Message passing with normalization
    let output: Tensor;

    let norm: Float32Array | null = null;

    if (this.normalize) {
      // Compute normalization coefficients (CPU - small operation)
      norm = computeGCNNorm(
        processedGraph.edgeIndex,
        processedGraph.numEdges,
        numNodes,
        false
      );

      // GPU-accelerated gather
      const srcFeatures = await GPUSparse.gather(
        transformed,
        processedGraph.edgeIndex.slice(0, processedGraph.numEdges)
      );

      // Apply normalization to messages (could be GPU-accelerated too)
      const normalizedMessages = new Float32Array(srcFeatures.size);
      for (let i = 0; i < processedGraph.numEdges; i++) {
        for (let f = 0; f < this.outChannels; f++) {
          normalizedMessages[i * this.outChannels + f] =
            srcFeatures.data[i * this.outChannels + f]! * norm[i]!;
        }
      }
      const normalizedTensor = new Tensor(normalizedMessages, srcFeatures.shape);

      // GPU-accelerated scatter-add
      output = await GPUSparse.scatterAdd(
        normalizedTensor,
        processedGraph.edgeIndex.slice(processedGraph.numEdges),
        numNodes
      );
    } else {
      // Simple sum aggregation without normalization
      const srcFeatures = await GPUSparse.gather(
        transformed,
        processedGraph.edgeIndex.slice(0, processedGraph.numEdges)
      );
      output = await GPUSparse.scatterAdd(
        srcFeatures,
        processedGraph.edgeIndex.slice(processedGraph.numEdges),
        numNodes
      );
    }

    this._cacheForBackward(x, processedGraph, norm, numNodes);

    // Step 3: Add bias
    if (this.useBias) {
      const bias = this._parameters.get('bias')!.tensor;
      for (let i = 0; i < numNodes; i++) {
        for (let f = 0; f < this.outChannels; f++) {
          const idx = i * this.outChannels + f;
          output.data[idx] = (output.data[idx] ?? 0) + (bias.data[f] ?? 0);
        }
      }
    }

    return input.withFeatures(output);
  }

  /**
   * Remember the inputs of this forward pass so backward() can use them.
   * Only references are kept (no copies), so this costs nothing at inference.
   */
  private _cacheForBackward(
    x: Tensor,
    processedGraph: GraphData,
    norm: Float32Array | null,
    numNodes: number
  ): void {
    const numEdges = processedGraph.numEdges;
    this._backwardCache = {
      x,
      src: processedGraph.edgeIndex.subarray(0, numEdges),
      dst: processedGraph.edgeIndex.subarray(numEdges, 2 * numEdges),
      norm,
      numNodes,
    };
  }

  /**
   * Trainable parameters as autograd Variables, in the order [weight, bias].
   *
   * Each Variable wraps the same Tensor as the layer's parameter, so an optimizer
   * that updates the Variable updates the layer. The same Variable objects are
   * returned on every call, so they can be handed to an optimizer once.
   */
  getTrainableVariables(): Variable[] {
    const variables: Variable[] = [];
    for (const [name, param] of this._parameters) {
      if (!param.requiresGrad) continue;
      let variable = this._variables.get(name);
      if (!variable || variable.data !== param.tensor) {
        variable = new Variable(param.tensor, { requiresGrad: true, name });
        this._variables.set(name, variable);
      }
      variables.push(variable);
    }
    return variables;
  }

  /**
   * Backward pass for the most recent forward() call.
   *
   * With A the normalized adjacency (A[target][source], self-loops included), the
   * layer computes out = A (X W) + b. Given dOut = dLoss/dOut this method
   *   - adds dW = (A X)^T dOut = X^T (A^T dOut) to the weight Variable's gradient
   *   - adds db = column sums of dOut to the bias Variable's gradient
   *   - returns dX = (A^T dOut) W^T, the gradient with respect to the input features
   *
   * A^T is used rather than A so that directed graphs are handled correctly; for an
   * undirected graph the two are equal. Sums are accumulated in double precision.
   *
   * @param gradOutput dLoss/dOut, shape [numNodes, outChannels]
   * @returns dLoss/dX, shape [numNodes, inChannels]
   */
  backward(gradOutput: Tensor): Tensor {
    const cache = this._backwardCache;
    if (!cache) {
      throw new Error('GCNConv.backward: call forward() before backward()');
    }
    const { x, src, dst, norm, numNodes } = cache;
    const inC = this.inChannels;
    const outC = this.outChannels;
    if (gradOutput.shape[0] !== numNodes || gradOutput.shape[1] !== outC) {
      throw new Error(
        `GCNConv.backward: expected gradient of shape [${numNodes}, ${outC}], got [${gradOutput.shape.join(', ')}]`
      );
    }

    const dOut = gradOutput.data;
    const weight = this._parameters.get('weight')!.tensor.data;

    // G = A^T dOut: each edge source -> target carries the target's gradient back to the source
    const g = new Float64Array(numNodes * outC);
    for (let e = 0; e < src.length; e++) {
      const s = src[e]!;
      const t = dst[e]!;
      const w = norm ? norm[e]! : 1;
      for (let o = 0; o < outC; o++) {
        g[s * outC + o]! += w * dOut[t * outC + o]!;
      }
    }

    // dW = X^T G and dX = G W^T
    const dW = new Float64Array(inC * outC);
    const dX = new Float64Array(numNodes * inC);
    for (let n = 0; n < numNodes; n++) {
      for (let i = 0; i < inC; i++) {
        const xv = x.data[n * inC + i]!;
        let acc = 0;
        for (let o = 0; o < outC; o++) {
          const gv = g[n * outC + o]!;
          dW[i * outC + o]! += xv * gv;
          acc += gv * weight[i * outC + o]!;
        }
        dX[n * inC + i] = acc;
      }
    }

    const variables = this.getTrainableVariables();
    const weightVar = variables.find(v => v.name === 'weight');
    if (weightVar) {
      weightVar.accumulateGrad(new Tensor(Float32Array.from(dW), [inC, outC]));
    }

    const biasVar = variables.find(v => v.name === 'bias');
    if (biasVar) {
      const db = new Float64Array(outC);
      for (let n = 0; n < numNodes; n++) {
        for (let o = 0; o < outC; o++) {
          db[o]! += dOut[n * outC + o]!;
        }
      }
      biasVar.accumulateGrad(new Tensor(Float32Array.from(db), [outC]));
    }

    return new Tensor(Float32Array.from(dX), [numNodes, inC]);
  }

  /**
   * Reset parameters to initial values
   */
  resetParameters(): void {
    const stdv = Math.sqrt(2.0 / (this.inChannels + this.outChannels));
    const weight = this._parameters.get('weight')!.tensor;

    for (let i = 0; i < weight.size; i++) {
      const u1 = Math.random();
      const u2 = Math.random();
      weight.data[i] = stdv * Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    }

    if (this.useBias) {
      const bias = this._parameters.get('bias')!.tensor;
      bias.data.fill(0);
    }

    this.cachedNorm = null;
    this.cachedGraphId = null;
  }

  /**
   * Get layer description
   */
  toString(): string {
    return `GCNConv(${this.inChannels} -> ${this.outChannels}, bias=${this.useBias}, normalize=${this.normalize})`;
  }
}
