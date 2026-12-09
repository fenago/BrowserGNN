/**
 * BrowserGNN by Dr. Lee
 * Graph Attention Network (GAT) Layer
 *
 * Implementation of GAT layer from:
 * "Graph Attention Networks" by Velickovic et al. (2018)
 *
 * Uses attention mechanism to weight neighbor contributions:
 * α_ij = softmax_j(LeakyReLU(a^T [Wh_i || Wh_j]))
 * h_i' = σ(Σ_j α_ij W h_j)
 */

import { Tensor } from '../core/tensor';
import { GraphData } from '../core/graph';
import { GPUTensor, isGPUAvailable } from '../core/gpu-sparse';
import { Module } from '../nn/module';
import { Variable } from '../autograd/variable';

export interface GATConvConfig {
  inChannels: number;
  outChannels: number;
  heads?: number;
  concat?: boolean;
  negativeSlope?: number;
  dropout?: number;
  addSelfLoops?: boolean;
  bias?: boolean;
}

/**
 * Graph Attention Layer
 *
 * Multi-head attention mechanism for graph neural networks.
 * Each head learns different attention patterns.
 */
export class GATConv extends Module {
  readonly inChannels: number;
  readonly outChannels: number;
  readonly heads: number;
  readonly concat: boolean;
  readonly negativeSlope: number;
  readonly dropout: number;
  readonly addSelfLoops: boolean;
  readonly useBias: boolean;

  // What the last forward pass computed, kept for backward()
  private _backwardCache: {
    x: Tensor;
    H: Tensor;
    src: Uint32Array;
    dst: Uint32Array;
    attention: Float32Array;
    dropScale: Float32Array | null;
    slope: Float32Array;
    numNodes: number;
  } | null = null;

  constructor(config: GATConvConfig) {
    super();

    this.inChannels = config.inChannels;
    this.outChannels = config.outChannels;
    this.heads = config.heads ?? 1;
    this.concat = config.concat ?? true;
    this.negativeSlope = config.negativeSlope ?? 0.2;
    this.dropout = config.dropout ?? 0;
    this.addSelfLoops = config.addSelfLoops ?? true;
    this.useBias = config.bias ?? true;

    // Initialize weight matrix: [inChannels, heads * outChannels]
    const stdv = Math.sqrt(2.0 / (this.inChannels + this.outChannels));
    const weightData = new Float32Array(this.inChannels * this.heads * this.outChannels);
    for (let i = 0; i < weightData.length; i++) {
      const u1 = Math.random();
      const u2 = Math.random();
      weightData[i] = stdv * Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    }
    const weight = new Tensor(weightData, [this.inChannels, this.heads * this.outChannels]);
    this.registerParameter('weight', weight);

    // Attention parameters: [heads, 2 * outChannels]
    // Split into attention_src and attention_dst for efficiency
    const attData = new Float32Array(this.heads * 2 * this.outChannels);
    const attStdv = Math.sqrt(2.0 / (2 * this.outChannels));
    for (let i = 0; i < attData.length; i++) {
      const u1 = Math.random();
      const u2 = Math.random();
      attData[i] = attStdv * Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    }
    const attSrc = new Tensor(attData.slice(0, this.heads * this.outChannels), [
      this.heads,
      this.outChannels,
    ]);
    const attDst = new Tensor(attData.slice(this.heads * this.outChannels), [
      this.heads,
      this.outChannels,
    ]);
    this.registerParameter('att_src', attSrc);
    this.registerParameter('att_dst', attDst);

    // Bias
    if (this.useBias) {
      const biasSize = this.concat ? this.heads * this.outChannels : this.outChannels;
      const bias = Tensor.zeros([biasSize]);
      this.registerParameter('bias', bias);
    }
  }

  /**
   * Get output dimension
   */
  get outputDim(): number {
    return this.concat ? this.heads * this.outChannels : this.outChannels;
  }

  /**
   * Forward pass
   */
  forward(input: GraphData): GraphData {
    const { x } = input;

    if (x.shape[1] !== this.inChannels) {
      throw new Error(`GATConv: Expected ${this.inChannels} input channels, got ${x.shape[1]}`);
    }

    // Step 1: Linear transformation
    // H = X @ W, shape: [numNodes, heads * outChannels]
    const weight = this._parameters.get('weight')!.tensor;
    const H = x.matmul(weight);

    return this._attend(input, H);
  }

  /**
   * Async forward pass with GPU acceleration
   *
   * Uses WebGPU compute shaders when available for the linear transformation (matmul).
   * Attention scores, softmax and aggregation run on the CPU.
   */
  async forwardAsync(input: GraphData): Promise<GraphData> {
    if (!isGPUAvailable()) {
      return this.forward(input);
    }

    const { x } = input;

    if (x.shape[1] !== this.inChannels) {
      throw new Error(`GATConv: Expected ${this.inChannels} input channels, got ${x.shape[1]}`);
    }

    // Step 1: GPU-accelerated linear transformation
    const weight = this._parameters.get('weight')!.tensor;
    const H = await GPUTensor.matmul(x, weight);

    return this._attend(input, H);
  }

  /**
   * Steps 2 to 5 of the forward pass, given H = X @ W: attention scores, softmax per
   * target node, weighted aggregation and bias. Shared by forward() and forwardAsync().
   * Keeps what backward() needs.
   */
  private _attend(input: GraphData, H: Tensor): GraphData {
    const { x, numNodes } = input;
    const heads = this.heads;
    const C = this.outChannels;
    const HC = heads * C;

    // Add the missing self-loops. GraphData.addSelfLoops() only adds a loop to nodes
    // that do not have one, so this is correct when some nodes already have a self-loop
    // (same result as PyTorch Geometric's add_remaining_self_loops).
    let processedGraph = input;
    if (this.addSelfLoops) {
      processedGraph = input.addSelfLoops();
    }

    const attSrc = this._parameters.get('att_src')!.tensor;
    const attDst = this._parameters.get('att_dst')!.tensor;

    const numEdges = processedGraph.numEdges;
    const srcNodes = processedGraph.edgeIndex.slice(0, numEdges);
    const dstNodes = processedGraph.edgeIndex.slice(numEdges, 2 * numEdges);

    // Step 2: Compute attention scores for each edge and head:
    // LeakyReLU(a_src . h_src + a_dst . h_dst)
    const alpha = new Float32Array(numEdges * heads);
    // LeakyReLU slope actually applied to each score (1 or negativeSlope), for backward()
    const slope = new Float32Array(numEdges * heads);

    for (let e = 0; e < numEdges; e++) {
      const src = srcNodes[e]!;
      const dst = dstNodes[e]!;

      for (let h = 0; h < heads; h++) {
        const headOffset = h * C;
        let score = 0;

        for (let f = 0; f < C; f++) {
          const hSrc = H.data[src * HC + headOffset + f]!;
          const hDst = H.data[dst * HC + headOffset + f]!;
          score += attSrc.data[headOffset + f]! * hSrc + attDst.data[headOffset + f]! * hDst;
        }

        // Apply LeakyReLU
        if (score < 0) {
          score *= this.negativeSlope;
          slope[e * heads + h] = this.negativeSlope;
        } else {
          slope[e * heads + h] = 1;
        }

        alpha[e * heads + h] = score;
      }
    }

    // Step 3: Softmax attention per target node
    const alphaExp = new Float32Array(alpha.length);
    const alphaSum = new Float32Array(numNodes * heads);

    // Largest score per (target node, head). Subtracting it before exp() keeps the
    // softmax finite for any score magnitude: the largest term is always exp(0) = 1.
    const alphaMax = new Float32Array(numNodes * heads).fill(-Infinity);
    for (let e = 0; e < numEdges; e++) {
      const dst = dstNodes[e]!;
      for (let h = 0; h < heads; h++) {
        const score = alpha[e * heads + h]!;
        const maxIdx = dst * heads + h;
        if (score > alphaMax[maxIdx]!) {
          alphaMax[maxIdx] = score;
        }
      }
    }

    // Compute exp and sum per target node
    for (let e = 0; e < numEdges; e++) {
      const dst = dstNodes[e]!;
      for (let h = 0; h < heads; h++) {
        const expVal = Math.exp(alpha[e * heads + h]! - alphaMax[dst * heads + h]!);
        alphaExp[e * heads + h] = expVal;
        const sumIdx = dst * heads + h;
        alphaSum[sumIdx] = (alphaSum[sumIdx] ?? 0) + expVal;
      }
    }

    // Normalize
    for (let e = 0; e < numEdges; e++) {
      const dst = dstNodes[e]!;
      for (let h = 0; h < heads; h++) {
        const sum = alphaSum[dst * heads + h]!;
        if (sum > 0) {
          const expIdx = e * heads + h;
          alphaExp[expIdx] = (alphaExp[expIdx] ?? 0) / sum;
        }
      }
    }

    // Apply dropout to attention (during training). `attention` is what the softmax
    // produced; `dropScale` is the factor each coefficient was multiplied by (0 or
    // 1 / (1 - p)), or null when no dropout was applied.
    const attention = alphaExp;
    let used = alphaExp;
    let dropScale: Float32Array | null = null;
    if (this._training && this.dropout > 0) {
      dropScale = new Float32Array(alphaExp.length);
      used = new Float32Array(alphaExp.length);
      for (let i = 0; i < alphaExp.length; i++) {
        dropScale[i] = Math.random() < this.dropout ? 0 : 1 / (1 - this.dropout);
        used[i] = alphaExp[i]! * dropScale[i]!;
      }
    }

    // Step 4: Weighted aggregation
    const outputDim = this.concat ? HC : C;
    const output = new Float32Array(numNodes * outputDim);

    if (this.concat) {
      // Concatenate heads: [numNodes, heads * outChannels]
      for (let e = 0; e < numEdges; e++) {
        const src = srcNodes[e]!;
        const dst = dstNodes[e]!;

        for (let h = 0; h < heads; h++) {
          const attn = used[e * heads + h]!;
          const headOffset = h * C;

          for (let f = 0; f < C; f++) {
            const srcVal = H.data[src * HC + headOffset + f]!;
            const outIdx = dst * outputDim + headOffset + f;
            output[outIdx] = (output[outIdx] ?? 0) + attn * srcVal;
          }
        }
      }
    } else {
      // Average heads: [numNodes, outChannels]
      for (let e = 0; e < numEdges; e++) {
        const src = srcNodes[e]!;
        const dst = dstNodes[e]!;

        for (let h = 0; h < heads; h++) {
          const attn = used[e * heads + h]!;
          const headOffset = h * C;

          for (let f = 0; f < C; f++) {
            const srcVal = H.data[src * HC + headOffset + f]!;
            const outIdx = dst * C + f;
            output[outIdx] = (output[outIdx] ?? 0) + attn * srcVal / heads;
          }
        }
      }
    }

    // Step 5: Add bias
    if (this.useBias) {
      const bias = this._parameters.get('bias')!.tensor;
      for (let i = 0; i < numNodes; i++) {
        for (let f = 0; f < outputDim; f++) {
          const outIdx = i * outputDim + f;
          output[outIdx] = (output[outIdx] ?? 0) + bias.data[f]!;
        }
      }
    }

    this._backwardCache = { x, H, src: srcNodes, dst: dstNodes, attention, dropScale, slope, numNodes };

    const outputTensor = new Tensor(output, [numNodes, outputDim]);
    return input.withFeatures(outputTensor);
  }

  /**
   * Trainable parameters as autograd Variables, in the order
   * [weight, att_src, att_dst, bias]. The same Variable objects are returned on every
   * call and share memory with the layer's parameters.
   */
  getTrainableVariables(): Variable[] {
    return this._ownTrainableVariables();
  }

  /**
   * Backward pass for the most recent forward() call.
   *
   * For head h and edge e = (j -> i), with H = X W:
   *   s_e   = a_src . H_j + a_dst . H_i
   *   l_e   = LeakyReLU(s_e)
   *   att_e = softmax of l over the edges that end at i
   *   out_i = sum over those edges of (att_e * dropScale_e) H_j     (+ bias)
   * and the heads are concatenated, or averaged when concat = false.
   *
   * Given dOut = dLoss/dOut this adds dLoss/dW, dLoss/da_src, dLoss/da_dst and
   * dLoss/dbias to the Variables' gradients and returns dLoss/dX. Both paths to H are
   * followed: through the messages and through the attention scores (softmax and
   * LeakyReLU included). Attention dropout uses the mask of the forward pass.
   * Sums are accumulated in double precision.
   *
   * @param gradOutput dLoss/dOut, shape [numNodes, outputDim]
   * @returns dLoss/dX, shape [numNodes, inChannels]
   */
  backward(gradOutput: Tensor): Tensor {
    const cache = this._backwardCache;
    if (!cache) {
      throw new Error('GATConv.backward: call forward() before backward()');
    }
    const { x, H, src, dst, attention, dropScale, slope, numNodes } = cache;
    const heads = this.heads;
    const C = this.outChannels;
    const HC = heads * C;
    const inC = this.inChannels;
    const outputDim = this.concat ? HC : C;
    if (gradOutput.shape[0] !== numNodes || gradOutput.shape[1] !== outputDim) {
      throw new Error(
        `GATConv.backward: expected gradient of shape [${numNodes}, ${outputDim}], got [${gradOutput.shape.join(', ')}]`
      );
    }

    const dOut = gradOutput.data;
    const weight = this._parameters.get('weight')!.tensor.data;
    const attSrc = this._parameters.get('att_src')!.tensor.data;
    const attDst = this._parameters.get('att_dst')!.tensor.data;
    const numEdges = src.length;

    // Gradient reaching each head's aggregated output: G[i, h, f]
    const headGrad = (i: number, h: number, f: number): number =>
      this.concat ? dOut[i * HC + h * C + f]! : dOut[i * C + f]! / heads;

    const dH = new Float64Array(numNodes * HC);
    // dLoss / d(attention after dropout), per edge and head
    const dAtt = new Float64Array(numEdges * heads);

    for (let e = 0; e < numEdges; e++) {
      const s = src[e]!;
      const t = dst[e]!;
      for (let h = 0; h < heads; h++) {
        const k = e * heads + h;
        const used = attention[k]! * (dropScale ? dropScale[k]! : 1);
        let acc = 0;
        for (let f = 0; f < C; f++) {
          const g = headGrad(t, h, f);
          // message path: out_t += used * H_s
          dH[s * HC + h * C + f]! += used * g;
          acc += H.data[s * HC + h * C + f]! * g;
        }
        dAtt[k] = dropScale ? acc * dropScale[k]! : acc;
      }
    }

    // Softmax over the edges of each target node: dl_e = att_e (dAtt_e - sum_e' att_e' dAtt_e')
    const weighted = new Float64Array(numNodes * heads);
    for (let e = 0; e < numEdges; e++) {
      const t = dst[e]!;
      for (let h = 0; h < heads; h++) {
        weighted[t * heads + h]! += attention[e * heads + h]! * dAtt[e * heads + h]!;
      }
    }

    const dAttSrc = new Float64Array(HC);
    const dAttDst = new Float64Array(HC);
    for (let e = 0; e < numEdges; e++) {
      const s = src[e]!;
      const t = dst[e]!;
      for (let h = 0; h < heads; h++) {
        const k = e * heads + h;
        // through the softmax, then LeakyReLU
        const dScore = attention[k]! * (dAtt[k]! - weighted[t * heads + h]!) * slope[k]!;
        if (dScore === 0) continue;
        for (let f = 0; f < C; f++) {
          const hf = h * C + f;
          dAttSrc[hf]! += dScore * H.data[s * HC + hf]!;
          dAttDst[hf]! += dScore * H.data[t * HC + hf]!;
          // score path: s_e = a_src . H_s + a_dst . H_t
          dH[s * HC + hf]! += dScore * attSrc[hf]!;
          dH[t * HC + hf]! += dScore * attDst[hf]!;
        }
      }
    }

    // H = X W: dW = X^T dH and dX = dH W^T
    const dW = new Float64Array(inC * HC);
    const dX = new Float64Array(numNodes * inC);
    for (let n = 0; n < numNodes; n++) {
      for (let i = 0; i < inC; i++) {
        const xv = x.data[n * inC + i]!;
        let acc = 0;
        for (let o = 0; o < HC; o++) {
          const g = dH[n * HC + o]!;
          dW[i * HC + o]! += xv * g;
          acc += g * weight[i * HC + o]!;
        }
        dX[n * inC + i] = acc;
      }
    }

    for (const variable of this.getTrainableVariables()) {
      if (variable.name === 'weight') {
        variable.accumulateGrad(new Tensor(Float32Array.from(dW), [inC, HC]));
      } else if (variable.name === 'att_src') {
        variable.accumulateGrad(new Tensor(Float32Array.from(dAttSrc), [heads, C]));
      } else if (variable.name === 'att_dst') {
        variable.accumulateGrad(new Tensor(Float32Array.from(dAttDst), [heads, C]));
      } else if (variable.name === 'bias') {
        const db = new Float64Array(outputDim);
        for (let n = 0; n < numNodes; n++) {
          for (let o = 0; o < outputDim; o++) {
            db[o]! += dOut[n * outputDim + o]!;
          }
        }
        variable.accumulateGrad(new Tensor(Float32Array.from(db), [outputDim]));
      }
    }

    return new Tensor(Float32Array.from(dX), [numNodes, inC]);
  }

  /**
   * Reset parameters
   */
  resetParameters(): void {
    const stdv = Math.sqrt(2.0 / (this.inChannels + this.outChannels));

    const weight = this._parameters.get('weight')!.tensor;
    for (let i = 0; i < weight.size; i++) {
      const u1 = Math.random();
      const u2 = Math.random();
      weight.data[i] = stdv * Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    }

    const attStdv = Math.sqrt(2.0 / (2 * this.outChannels));
    const attSrc = this._parameters.get('att_src')!.tensor;
    const attDst = this._parameters.get('att_dst')!.tensor;

    for (let i = 0; i < attSrc.size; i++) {
      const u1 = Math.random();
      const u2 = Math.random();
      attSrc.data[i] = attStdv * Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    }
    for (let i = 0; i < attDst.size; i++) {
      const u1 = Math.random();
      const u2 = Math.random();
      attDst.data[i] = attStdv * Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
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
    return `GATConv(${this.inChannels} -> ${this.outChannels}, heads=${this.heads}, concat=${this.concat})`;
  }
}
