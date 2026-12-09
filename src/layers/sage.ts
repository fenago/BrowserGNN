/**
 * BrowserGNN by Dr. Lee
 * GraphSAGE Layer
 *
 * Implementation of GraphSAGE from:
 * "Inductive Representation Learning on Large Graphs"
 * by Hamilton et al. (2017)
 *
 * Supports multiple aggregation methods:
 * - mean: Average neighbor features
 * - max: Element-wise max of neighbor features
 * - sum: Sum neighbor features
 * - lstm: LSTM-based aggregation (sequential)
 */

import { Tensor } from '../core/tensor';
import { GraphData } from '../core/graph';
import { MessagePassing } from '../core/sparse';
import { GPUSparse, GPUTensor, isGPUAvailable } from '../core/gpu-sparse';
import { Module } from '../nn/module';
import { Variable } from '../autograd/variable';

export type SAGEAggregator = 'mean' | 'max' | 'sum' | 'pool';

export interface SAGEConvConfig {
  inChannels: number;
  outChannels: number;
  aggregator?: SAGEAggregator;
  normalize?: boolean;
  rootWeight?: boolean;
  bias?: boolean;
  projectNeighbors?: boolean;
}

/**
 * GraphSAGE Convolution Layer
 *
 * Aggregates neighbor features and combines with self features:
 * h_i' = W · [h_i || AGG({h_j : j ∈ N(i)})]
 *
 * Or with root_weight=false:
 * h_i' = W · AGG({h_j : j ∈ N(i)})
 */
export class SAGEConv extends Module {
  readonly inChannels: number;
  readonly outChannels: number;
  readonly aggregator: SAGEAggregator;
  readonly normalize: boolean;
  readonly rootWeight: boolean;
  readonly useBias: boolean;
  readonly projectNeighbors: boolean;

  // What the last forward pass computed, kept for backward()
  private _backwardCache: {
    x: Tensor;
    src: Uint32Array;
    dst: Uint32Array;
    /** aggregated neighbour features, [numNodes, inChannels] */
    aggregated: Tensor;
    /** pool aggregator only: ReLU(x_src @ pool_weight + pool_bias) per edge */
    projected: Tensor | null;
    /** layer output before L2 normalization (null when normalize = false) */
    preNorm: Float32Array | null;
    /** layer output as returned */
    output: Tensor;
    numNodes: number;
  } | null = null;

  constructor(config: SAGEConvConfig) {
    super();

    this.inChannels = config.inChannels;
    this.outChannels = config.outChannels;
    this.aggregator = config.aggregator ?? 'mean';
    this.normalize = config.normalize ?? false;
    this.rootWeight = config.rootWeight ?? true;
    this.useBias = config.bias ?? true;
    this.projectNeighbors = config.projectNeighbors ?? false;

    // Linear transformation for neighbors
    const linNeighborIn = this.projectNeighbors ? this.inChannels : this.inChannels;
    const stdv = Math.sqrt(2.0 / (linNeighborIn + this.outChannels));

    const linNeighborData = new Float32Array(linNeighborIn * this.outChannels);
    for (let i = 0; i < linNeighborData.length; i++) {
      const u1 = Math.random();
      const u2 = Math.random();
      linNeighborData[i] = stdv * Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    }
    const linNeighbor = new Tensor(linNeighborData, [linNeighborIn, this.outChannels]);
    this.registerParameter('lin_neighbor', linNeighbor);

    // Linear transformation for self (root node)
    if (this.rootWeight) {
      const linSelfData = new Float32Array(this.inChannels * this.outChannels);
      for (let i = 0; i < linSelfData.length; i++) {
        const u1 = Math.random();
        const u2 = Math.random();
        linSelfData[i] = stdv * Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
      }
      const linSelf = new Tensor(linSelfData, [this.inChannels, this.outChannels]);
      this.registerParameter('lin_self', linSelf);
    }

    // Bias
    if (this.useBias) {
      const bias = Tensor.zeros([this.outChannels]);
      this.registerParameter('bias', bias);
    }

    // Pool aggregator: additional MLP for neighbor projection
    if (this.aggregator === 'pool') {
      const poolData = new Float32Array(this.inChannels * this.inChannels);
      for (let i = 0; i < poolData.length; i++) {
        const u1 = Math.random();
        const u2 = Math.random();
        poolData[i] = stdv * Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
      }
      const poolWeight = new Tensor(poolData, [this.inChannels, this.inChannels]);
      this.registerParameter('pool_weight', poolWeight);

      const poolBias = Tensor.zeros([this.inChannels]);
      this.registerParameter('pool_bias', poolBias);
    }
  }

  /**
   * Forward pass
   */
  forward(input: GraphData): GraphData {
    const { x, edgeIndex, numNodes, numEdges } = input;

    if (x.shape[1] !== this.inChannels) {
      throw new Error(`SAGEConv: Expected ${this.inChannels} input channels, got ${x.shape[1]}`);
    }

    const srcNodes = edgeIndex.slice(0, numEdges);
    const dstNodes = edgeIndex.slice(numEdges);

    // Step 1: Gather source node features for each edge
    const srcFeatures = MessagePassing.gather(x, srcNodes);

    // Step 2: Apply aggregator-specific transformation
    let aggregatedFeatures: Tensor;
    let pooled: Tensor | null = null;

    switch (this.aggregator) {
      case 'mean':
        aggregatedFeatures = MessagePassing.scatterMean(srcFeatures, dstNodes, numNodes);
        break;

      case 'max':
        aggregatedFeatures = MessagePassing.scatterMax(srcFeatures, dstNodes, numNodes);
        break;

      case 'sum':
        aggregatedFeatures = MessagePassing.scatterAdd(srcFeatures, dstNodes, numNodes);
        break;

      case 'pool': {
        // Apply MLP to neighbors before max pooling
        const poolWeight = this._parameters.get('pool_weight')!.tensor;
        const poolBias = this._parameters.get('pool_bias')!.tensor;

        // Project: srcFeatures @ poolWeight + poolBias
        const projected = new Float32Array(srcFeatures.size);
        for (let i = 0; i < numEdges; i++) {
          for (let j = 0; j < this.inChannels; j++) {
            let sum = poolBias.data[j]!;
            for (let k = 0; k < this.inChannels; k++) {
              sum += srcFeatures.data[i * this.inChannels + k]! * poolWeight.data[k * this.inChannels + j]!;
            }
            // ReLU activation
            projected[i * this.inChannels + j] = Math.max(0, sum);
          }
        }
        const projectedTensor = new Tensor(projected, srcFeatures.shape);
        pooled = projectedTensor;

        // Max pooling
        aggregatedFeatures = MessagePassing.scatterMax(projectedTensor, dstNodes, numNodes);
        break;
      }

      default:
        throw new Error(`Unknown aggregator: ${this.aggregator}`);
    }

    // Step 3: Transform aggregated features
    const linNeighbor = this._parameters.get('lin_neighbor')!.tensor;
    const neighborTransformed = aggregatedFeatures.matmul(linNeighbor);

    // Step 4: Combine with self features (if rootWeight)
    let output: Tensor;

    if (this.rootWeight) {
      const linSelf = this._parameters.get('lin_self')!.tensor;
      const selfTransformed = x.matmul(linSelf);

      // Add self and neighbor transformations
      output = selfTransformed.add(neighborTransformed);
    } else {
      output = neighborTransformed;
    }

    // Step 5: Add bias
    if (this.useBias) {
      const bias = this._parameters.get('bias')!.tensor;
      for (let i = 0; i < numNodes; i++) {
        for (let f = 0; f < this.outChannels; f++) {
          const idx = i * this.outChannels + f;
          output.data[idx] = (output.data[idx] ?? 0) + bias.data[f]!;
        }
      }
    }

    // Step 6: L2 normalize output (optional)
    let preNorm: Float32Array | null = null;
    if (this.normalize) {
      preNorm = Float32Array.from(output.data);
      for (let i = 0; i < numNodes; i++) {
        let norm = 0;
        for (let f = 0; f < this.outChannels; f++) {
          const val = output.data[i * this.outChannels + f]!;
          norm += val * val;
        }
        norm = Math.sqrt(norm);
        if (norm > 0) {
          for (let f = 0; f < this.outChannels; f++) {
            const idx = i * this.outChannels + f;
            output.data[idx] = (output.data[idx] ?? 0) / norm;
          }
        }
      }
    }

    this._backwardCache = {
      x, src: srcNodes, dst: dstNodes, aggregated: aggregatedFeatures, projected: pooled, preNorm, output, numNodes,
    };

    return input.withFeatures(output);
  }

  /**
   * Async forward pass with GPU acceleration
   *
   * Uses WebGPU compute shaders when available.
   */
  async forwardAsync(input: GraphData): Promise<GraphData> {
    if (!isGPUAvailable()) {
      return this.forward(input);
    }

    const { x, edgeIndex, numNodes, numEdges } = input;

    if (x.shape[1] !== this.inChannels) {
      throw new Error(`SAGEConv: Expected ${this.inChannels} input channels, got ${x.shape[1]}`);
    }

    const srcNodes = edgeIndex.slice(0, numEdges);
    const dstNodes = edgeIndex.slice(numEdges);

    // Step 1: GPU-accelerated gather
    const srcFeatures = await GPUSparse.gather(x, srcNodes);

    // Step 2: Apply aggregator
    let aggregatedFeatures: Tensor;
    let pooled: Tensor | null = null;

    switch (this.aggregator) {
      case 'mean':
        aggregatedFeatures = await GPUSparse.scatterMean(srcFeatures, dstNodes, numNodes);
        break;

      case 'max':
        aggregatedFeatures = await GPUSparse.scatterMax(srcFeatures, dstNodes, numNodes);
        break;

      case 'sum':
        aggregatedFeatures = await GPUSparse.scatterAdd(srcFeatures, dstNodes, numNodes);
        break;

      case 'pool': {
        // Pool aggregator uses CPU for MLP (typically small operation)
        const poolWeight = this._parameters.get('pool_weight')!.tensor;
        const poolBias = this._parameters.get('pool_bias')!.tensor;

        const projected = new Float32Array(srcFeatures.size);
        for (let i = 0; i < numEdges; i++) {
          for (let j = 0; j < this.inChannels; j++) {
            let sum = poolBias.data[j]!;
            for (let k = 0; k < this.inChannels; k++) {
              sum += srcFeatures.data[i * this.inChannels + k]! * poolWeight.data[k * this.inChannels + j]!;
            }
            projected[i * this.inChannels + j] = Math.max(0, sum);
          }
        }
        const projectedTensor = new Tensor(projected, srcFeatures.shape);
        pooled = projectedTensor;
        aggregatedFeatures = await GPUSparse.scatterMax(projectedTensor, dstNodes, numNodes);
        break;
      }

      default:
        throw new Error(`Unknown aggregator: ${this.aggregator}`);
    }

    // Step 3: GPU-accelerated matrix multiplications
    const linNeighbor = this._parameters.get('lin_neighbor')!.tensor;
    const neighborTransformed = await GPUTensor.matmul(aggregatedFeatures, linNeighbor);

    // Step 4: Combine with self features
    let output: Tensor;

    if (this.rootWeight) {
      const linSelf = this._parameters.get('lin_self')!.tensor;
      const selfTransformed = await GPUTensor.matmul(x, linSelf);
      output = await GPUTensor.add(selfTransformed, neighborTransformed);
    } else {
      output = neighborTransformed;
    }

    // Step 5: Add bias
    if (this.useBias) {
      const bias = this._parameters.get('bias')!.tensor;
      for (let i = 0; i < numNodes; i++) {
        for (let f = 0; f < this.outChannels; f++) {
          const idx = i * this.outChannels + f;
          output.data[idx] = (output.data[idx] ?? 0) + bias.data[f]!;
        }
      }
    }

    // Step 6: L2 normalize (CPU - typically fast)
    let preNorm: Float32Array | null = null;
    if (this.normalize) {
      preNorm = Float32Array.from(output.data);
      for (let i = 0; i < numNodes; i++) {
        let norm = 0;
        for (let f = 0; f < this.outChannels; f++) {
          const val = output.data[i * this.outChannels + f]!;
          norm += val * val;
        }
        norm = Math.sqrt(norm);
        if (norm > 0) {
          for (let f = 0; f < this.outChannels; f++) {
            const idx = i * this.outChannels + f;
            output.data[idx] = (output.data[idx] ?? 0) / norm;
          }
        }
      }
    }

    this._backwardCache = {
      x, src: srcNodes, dst: dstNodes, aggregated: aggregatedFeatures, projected: pooled, preNorm, output, numNodes,
    };

    return input.withFeatures(output);
  }

  /**
   * Trainable parameters as autograd Variables, in the order
   * [lin_neighbor, lin_self, bias, pool_weight, pool_bias] (those the configuration has).
   * The same Variable objects are returned on every call and share memory with the
   * layer's parameters.
   */
  getTrainableVariables(): Variable[] {
    return this._ownTrainableVariables();
  }

  /**
   * Backward pass for the most recent forward() call.
   *
   * The layer computes z = AGG(x) W_neighbor (+ x W_self) (+ b), then optionally
   * out = z / |z| per row. Given dOut = dLoss/dOut this adds every parameter's gradient
   * to its Variable and returns dLoss/dX. All four aggregators are supported:
   *   - sum:  each edge passes its target's gradient back to its source
   *   - mean: the same, divided by the target's number of incoming edges
   *   - max:  per target and feature, the gradient goes to the first edge that attains
   *           the maximum (the edge forward() took the value from); a node with no
   *           incoming edge outputs 0 and passes nothing back
   *   - pool: as max, then through the ReLU and the pool projection, which also gives
   *           the gradients of pool_weight and pool_bias
   * L2 normalization: dz = (dOut - out (out . dOut)) / |z|. A row with |z| = 0 is
   * returned unnormalized by forward() and gets zero gradient here.
   * Sums are accumulated in double precision.
   *
   * @param gradOutput dLoss/dOut, shape [numNodes, outChannels]
   * @returns dLoss/dX, shape [numNodes, inChannels]
   */
  backward(gradOutput: Tensor): Tensor {
    const cache = this._backwardCache;
    if (!cache) {
      throw new Error('SAGEConv.backward: call forward() before backward()');
    }
    const { x, src, dst, aggregated, projected, preNorm, output, numNodes } = cache;
    const inC = this.inChannels;
    const outC = this.outChannels;
    if (gradOutput.shape[0] !== numNodes || gradOutput.shape[1] !== outC) {
      throw new Error(
        `SAGEConv.backward: expected gradient of shape [${numNodes}, ${outC}], got [${gradOutput.shape.join(', ')}]`
      );
    }
    const numEdges = src.length;

    // Through the L2 normalization (if any): dZ = dLoss/dz
    const dZ = new Float64Array(numNodes * outC);
    if (preNorm) {
      for (let n = 0; n < numNodes; n++) {
        let sq = 0;
        let dot = 0;
        for (let o = 0; o < outC; o++) {
          const z = preNorm[n * outC + o]!;
          sq += z * z;
          dot += output.data[n * outC + o]! * gradOutput.data[n * outC + o]!;
        }
        const norm = Math.sqrt(sq);
        if (norm === 0) continue;
        for (let o = 0; o < outC; o++) {
          dZ[n * outC + o] = (gradOutput.data[n * outC + o]! - output.data[n * outC + o]! * dot) / norm;
        }
      }
    } else {
      for (let i = 0; i < dZ.length; i++) dZ[i] = gradOutput.data[i]!;
    }

    const linNeighbor = this._parameters.get('lin_neighbor')!.tensor.data;
    const linSelf = this.rootWeight ? this._parameters.get('lin_self')!.tensor.data : null;

    // z = agg W_n (+ x W_s) (+ b)
    const dLinNeighbor = new Float64Array(inC * outC);
    const dLinSelf = new Float64Array(inC * outC);
    const dAgg = new Float64Array(numNodes * inC);
    const dX = new Float64Array(numNodes * inC);
    for (let n = 0; n < numNodes; n++) {
      for (let i = 0; i < inC; i++) {
        const av = aggregated.data[n * inC + i]!;
        const xv = x.data[n * inC + i]!;
        let accAgg = 0;
        let accSelf = 0;
        for (let o = 0; o < outC; o++) {
          const g = dZ[n * outC + o]!;
          dLinNeighbor[i * outC + o]! += av * g;
          accAgg += g * linNeighbor[i * outC + o]!;
          if (linSelf) {
            dLinSelf[i * outC + o]! += xv * g;
            accSelf += g * linSelf[i * outC + o]!;
          }
        }
        dAgg[n * inC + i] = accAgg;
        dX[n * inC + i] = accSelf;
      }
    }

    // Through the aggregator
    let dPoolWeight: Float64Array | null = null;
    let dPoolBias: Float64Array | null = null;

    if (this.aggregator === 'sum' || this.aggregator === 'mean') {
      let inv: Float64Array | null = null;
      if (this.aggregator === 'mean') {
        const counts = new Float64Array(numNodes);
        for (let e = 0; e < numEdges; e++) counts[dst[e]!]!++;
        inv = counts.map(c => (c > 0 ? 1 / c : 0));
      }
      for (let e = 0; e < numEdges; e++) {
        const s = src[e]!;
        const t = dst[e]!;
        const w = inv ? inv[t]! : 1;
        for (let i = 0; i < inC; i++) dX[s * inC + i]! += w * dAgg[t * inC + i]!;
      }
    } else {
      // max and pool: find, per (target, feature), the first edge that attains the maximum.
      const values = this.aggregator === 'pool' ? projected!.data : null;
      const valueAt = (e: number, i: number): number =>
        values ? values[e * inC + i]! : x.data[src[e]! * inC + i]!;
      const winner = new Int32Array(numNodes * inC).fill(-1);
      for (let e = 0; e < numEdges; e++) {
        const t = dst[e]!;
        for (let i = 0; i < inC; i++) {
          const w = winner[t * inC + i]!;
          if (w < 0 || valueAt(e, i) > valueAt(w, i)) winner[t * inC + i] = e;
        }
      }

      if (this.aggregator === 'max') {
        for (let t = 0; t < numNodes; t++) {
          for (let i = 0; i < inC; i++) {
            const e = winner[t * inC + i]!;
            if (e >= 0) dX[src[e]! * inC + i]! += dAgg[t * inC + i]!;
          }
        }
      } else {
        const poolWeight = this._parameters.get('pool_weight')!.tensor.data;
        dPoolWeight = new Float64Array(inC * inC);
        dPoolBias = new Float64Array(inC);
        for (let t = 0; t < numNodes; t++) {
          for (let j = 0; j < inC; j++) {
            const e = winner[t * inC + j]!;
            if (e < 0) continue;
            // ReLU: nothing passes where the projection was clipped to zero
            if (!(values![e * inC + j]! > 0)) continue;
            const g = dAgg[t * inC + j]!;
            const s = src[e]!;
            dPoolBias[j]! += g;
            for (let k = 0; k < inC; k++) {
              dPoolWeight[k * inC + j]! += x.data[s * inC + k]! * g;
              dX[s * inC + k]! += g * poolWeight[k * inC + j]!;
            }
          }
        }
      }
    }

    for (const variable of this.getTrainableVariables()) {
      if (variable.name === 'lin_neighbor') {
        variable.accumulateGrad(new Tensor(Float32Array.from(dLinNeighbor), [inC, outC]));
      } else if (variable.name === 'lin_self') {
        variable.accumulateGrad(new Tensor(Float32Array.from(dLinSelf), [inC, outC]));
      } else if (variable.name === 'bias') {
        const db = new Float64Array(outC);
        for (let n = 0; n < numNodes; n++) {
          for (let o = 0; o < outC; o++) db[o]! += dZ[n * outC + o]!;
        }
        variable.accumulateGrad(new Tensor(Float32Array.from(db), [outC]));
      } else if (variable.name === 'pool_weight' && dPoolWeight) {
        variable.accumulateGrad(new Tensor(Float32Array.from(dPoolWeight), [inC, inC]));
      } else if (variable.name === 'pool_bias' && dPoolBias) {
        variable.accumulateGrad(new Tensor(Float32Array.from(dPoolBias), [inC]));
      }
    }

    return new Tensor(Float32Array.from(dX), [numNodes, inC]);
  }

  /**
   * Reset parameters
   */
  resetParameters(): void {
    const stdv = Math.sqrt(2.0 / (this.inChannels + this.outChannels));

    const linNeighbor = this._parameters.get('lin_neighbor')!.tensor;
    for (let i = 0; i < linNeighbor.size; i++) {
      const u1 = Math.random();
      const u2 = Math.random();
      linNeighbor.data[i] = stdv * Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    }

    if (this.rootWeight) {
      const linSelf = this._parameters.get('lin_self')!.tensor;
      for (let i = 0; i < linSelf.size; i++) {
        const u1 = Math.random();
        const u2 = Math.random();
        linSelf.data[i] = stdv * Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
      }
    }

    if (this.useBias) {
      const bias = this._parameters.get('bias')!.tensor;
      bias.data.fill(0);
    }

    if (this.aggregator === 'pool') {
      const poolWeight = this._parameters.get('pool_weight')!.tensor;
      for (let i = 0; i < poolWeight.size; i++) {
        const u1 = Math.random();
        const u2 = Math.random();
        poolWeight.data[i] = stdv * Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
      }
      const poolBias = this._parameters.get('pool_bias')!.tensor;
      poolBias.data.fill(0);
    }
  }

  /**
   * Get layer description
   */
  toString(): string {
    return `SAGEConv(${this.inChannels} -> ${this.outChannels}, aggregator=${this.aggregator})`;
  }
}
