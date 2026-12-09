/**
 * BrowserGNN by Dr. Lee
 * GraphConv Layer (Relational Graph Convolution / R-GCN)
 *
 * Implementation of Relational Graph Convolution from:
 * "Modeling Relational Data with Graph Convolutional Networks"
 * by Schlichtkrull et al. (2018)
 *
 * Formula: x_i' = Θ_0 x_i + Σ_{r∈R} Σ_{j∈N_r(i)} (1/c_{i,r}) Θ_r x_j
 *
 * where:
 * - R is the set of relation types
 * - N_r(i) is the neighbors of node i under relation r
 * - c_{i,r} is a normalization constant (e.g., |N_r(i)|)
 * - Θ_r is the weight matrix for relation r
 *
 * This layer supports multiple relation types and can optionally use
 * basis decomposition for parameter efficiency.
 */

import { Tensor } from '../core/tensor';
import { GraphData } from '../core/graph';
import { MessagePassing } from '../core/sparse';
import { GPUTensor, isGPUAvailable } from '../core/gpu-sparse';
import { Module } from '../nn/module';

export interface GraphConvConfig {
  inChannels: number;
  outChannels: number;
  numRelations: number;          // Number of relation/edge types
  numBases?: number;             // Number of basis matrices for decomposition (optional)
  aggr?: 'mean' | 'sum' | 'max'; // Aggregation function (default: 'mean')
  rootWeight?: boolean;          // Use separate weight for root/self (default: true)
  bias?: boolean;                // Use bias (default: true)
}

/**
 * Relational Graph Convolution Layer
 *
 * Extends standard GCN to handle heterogeneous edge types.
 * Supports basis decomposition for parameter efficiency when
 * the number of relations is large.
 *
 * Example usage:
 * ```typescript
 * const conv = new GraphConv({
 *   inChannels: 64,
 *   outChannels: 32,
 *   numRelations: 5,
 *   numBases: 3  // Use basis decomposition with 3 bases
 * });
 *
 * // edgeType array specifies relation type for each edge
 * const output = conv.forward(graphData, edgeType);
 * ```
 */
export class GraphConv extends Module {
  readonly inChannels: number;
  readonly outChannels: number;
  readonly numRelations: number;
  readonly numBases: number | null;
  readonly aggr: 'mean' | 'sum' | 'max';
  readonly rootWeight: boolean;
  readonly useBias: boolean;

  constructor(config: GraphConvConfig) {
    super();

    this.inChannels = config.inChannels;
    this.outChannels = config.outChannels;
    this.numRelations = config.numRelations;
    this.numBases = config.numBases ?? null;
    this.aggr = config.aggr ?? 'mean';
    this.rootWeight = config.rootWeight ?? true;
    this.useBias = config.bias ?? true;

    const stdv = Math.sqrt(2.0 / (this.inChannels + this.outChannels));

    if (this.numBases !== null && this.numBases > 0) {
      // Basis decomposition: W_r = Σ_b a_{rb} B_b
      // B: [numBases, inChannels, outChannels] - basis matrices
      // a: [numRelations, numBases] - combination coefficients

      const basisData = new Float32Array(this.numBases * this.inChannels * this.outChannels);
      for (let i = 0; i < basisData.length; i++) {
        const u1 = Math.random();
        const u2 = Math.random();
        basisData[i] = stdv * Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
      }
      const basis = new Tensor(basisData, [this.numBases, this.inChannels, this.outChannels]);
      this.registerParameter('basis', basis);

      // Combination coefficients initialized uniformly
      const coeffData = new Float32Array(this.numRelations * this.numBases);
      for (let i = 0; i < coeffData.length; i++) {
        coeffData[i] = 1.0 / this.numBases;
      }
      const coeff = new Tensor(coeffData, [this.numRelations, this.numBases]);
      this.registerParameter('coeff', coeff);
    } else {
      // Direct weight matrices: one per relation
      // weight: [numRelations, inChannels, outChannels]
      const weightData = new Float32Array(this.numRelations * this.inChannels * this.outChannels);
      for (let i = 0; i < weightData.length; i++) {
        const u1 = Math.random();
        const u2 = Math.random();
        weightData[i] = stdv * Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
      }
      const weight = new Tensor(weightData, [this.numRelations, this.inChannels, this.outChannels]);
      this.registerParameter('weight', weight);
    }

    // Root (self-loop) weight
    if (this.rootWeight) {
      const rootData = new Float32Array(this.inChannels * this.outChannels);
      for (let i = 0; i < rootData.length; i++) {
        const u1 = Math.random();
        const u2 = Math.random();
        rootData[i] = stdv * Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
      }
      const root = new Tensor(rootData, [this.inChannels, this.outChannels]);
      this.registerParameter('root', root);
    }

    // Bias
    if (this.useBias) {
      const bias = Tensor.zeros([this.outChannels]);
      this.registerParameter('bias', bias);
    }
  }

  /**
   * Get the weight matrix for a specific relation
   */
  private getRelationWeight(relation: number): Tensor {
    if (this.numBases !== null && this.numBases > 0) {
      // Compute weight from basis decomposition
      const basis = this._parameters.get('basis')!.tensor;
      const coeff = this._parameters.get('coeff')!.tensor;

      // W_r = Σ_b a_{rb} B_b
      const weightData = new Float32Array(this.inChannels * this.outChannels);

      for (let b = 0; b < this.numBases; b++) {
        const a = coeff.data[relation * this.numBases + b] ?? 0;
        for (let i = 0; i < this.inChannels; i++) {
          for (let j = 0; j < this.outChannels; j++) {
            const basisIdx = b * this.inChannels * this.outChannels + i * this.outChannels + j;
            const wIdx = i * this.outChannels + j;
            const basisVal = basis.data[basisIdx] ?? 0;
            const currentVal = weightData[wIdx] ?? 0;
            weightData[wIdx] = currentVal + a * basisVal;
          }
        }
      }

      return new Tensor(weightData, [this.inChannels, this.outChannels]);
    } else {
      // Extract weight for this relation directly
      const weight = this._parameters.get('weight')!.tensor;
      const weightData = new Float32Array(this.inChannels * this.outChannels);

      const offset = relation * this.inChannels * this.outChannels;
      for (let i = 0; i < this.inChannels * this.outChannels; i++) {
        weightData[i] = weight.data[offset + i]!;
      }

      return new Tensor(weightData, [this.inChannels, this.outChannels]);
    }
  }

  /**
   * Forward pass
   *
   * @param input GraphData with node features
   * @param edgeType Array specifying the relation type for each edge (0 to numRelations-1)
   * @returns GraphData with updated node features
   */
  forward(input: GraphData, edgeType?: Uint32Array | number[]): GraphData {
    const { x, edgeIndex, numEdges, numNodes } = input;

    // Validate input dimensions
    if (x.shape[1] !== this.inChannels) {
      throw new Error(
        `GraphConv: Expected ${this.inChannels} input channels, got ${x.shape[1]}`
      );
    }

    // Default to relation 0 if edgeType not provided (homogeneous graph)
    const types = edgeType ?? new Array(numEdges).fill(0);

    if (types.length !== numEdges) {
      throw new Error('GraphConv: edgeType length must match number of edges');
    }

    const srcIndices = edgeIndex.slice(0, numEdges);
    const tgtIndices = edgeIndex.slice(numEdges);

    // Initialize output with root transformation
    let output: Float32Array;
    if (this.rootWeight) {
      const root = this._parameters.get('root')!.tensor;
      const rootOut = x.matmul(root);
      output = new Float32Array(rootOut.data);
    } else {
      output = new Float32Array(numNodes * this.outChannels);
    }

    // Count edges per relation for normalization
    const relationCounts = new Float32Array(this.numRelations * numNodes);
    for (let e = 0; e < numEdges; e++) {
      const r = types[e] ?? 0;
      const tgt = tgtIndices[e] ?? 0;
      const countIdx = r * numNodes + tgt;
      const currentCount = relationCounts[countIdx] ?? 0;
      relationCounts[countIdx] = currentCount + 1;
    }

    // Process each relation type
    for (let r = 0; r < this.numRelations; r++) {
      const W_r = this.getRelationWeight(r);

      // Find edges of this relation type
      const relationEdges: number[] = [];
      for (let e = 0; e < numEdges; e++) {
        if (types[e] === r) {
          relationEdges.push(e);
        }
      }

      if (relationEdges.length === 0) continue;

      // Transform source features
      const transformed = x.matmul(W_r);

      // Gather source features for this relation's edges
      const srcFeatures = new Float32Array(relationEdges.length * this.outChannels);
      for (let i = 0; i < relationEdges.length; i++) {
        const srcIdx = srcIndices[relationEdges[i]!]!;
        for (let f = 0; f < this.outChannels; f++) {
          srcFeatures[i * this.outChannels + f] = transformed.data[srcIdx * this.outChannels + f]!;
        }
      }

      // Scatter to target nodes
      if (this.aggr === 'sum') {
        for (let i = 0; i < relationEdges.length; i++) {
          const edgeIdx = relationEdges[i] ?? 0;
          const tgtIdx = tgtIndices[edgeIdx] ?? 0;
          for (let f = 0; f < this.outChannels; f++) {
            const outIdx = tgtIdx * this.outChannels + f;
            const srcVal = srcFeatures[i * this.outChannels + f] ?? 0;
            const currVal = output[outIdx] ?? 0;
            output[outIdx] = currVal + srcVal;
          }
        }
      } else if (this.aggr === 'mean') {
        // Sum first, then normalize
        const tempSum = new Float32Array(numNodes * this.outChannels);
        for (let i = 0; i < relationEdges.length; i++) {
          const edgeIdx = relationEdges[i] ?? 0;
          const tgtIdx = tgtIndices[edgeIdx] ?? 0;
          for (let f = 0; f < this.outChannels; f++) {
            const tempIdx = tgtIdx * this.outChannels + f;
            const srcVal = srcFeatures[i * this.outChannels + f] ?? 0;
            const currVal = tempSum[tempIdx] ?? 0;
            tempSum[tempIdx] = currVal + srcVal;
          }
        }
        // Normalize by count
        for (let n = 0; n < numNodes; n++) {
          const count = relationCounts[r * numNodes + n] ?? 0;
          if (count > 0) {
            for (let f = 0; f < this.outChannels; f++) {
              const outIdx = n * this.outChannels + f;
              const sumVal = tempSum[outIdx] ?? 0;
              const outVal = output[outIdx] ?? 0;
              output[outIdx] = outVal + sumVal / count;
            }
          }
        }
      } else if (this.aggr === 'max') {
        const tempMax = new Float32Array(numNodes * this.outChannels).fill(-Infinity);
        const hasValue = new Uint8Array(numNodes);

        for (let i = 0; i < relationEdges.length; i++) {
          const tgtIdx = tgtIndices[relationEdges[i]!]!;
          hasValue[tgtIdx] = 1;
          for (let f = 0; f < this.outChannels; f++) {
            const val = srcFeatures[i * this.outChannels + f] ?? 0;
            const idx = tgtIdx * this.outChannels + f;
            const maxVal = tempMax[idx] ?? -Infinity;
            if (val > maxVal) {
              tempMax[idx] = val;
            }
          }
        }

        for (let n = 0; n < numNodes; n++) {
          if (hasValue[n]) {
            for (let f = 0; f < this.outChannels; f++) {
              const outIdx = n * this.outChannels + f;
              const maxVal = tempMax[outIdx] ?? 0;
              const outVal = output[outIdx] ?? 0;
              output[outIdx] = outVal + maxVal;
            }
          }
        }
      }
    }

    // Add bias
    if (this.useBias) {
      const bias = this._parameters.get('bias')!.tensor;
      const biasData = bias.data as Float32Array;
      for (let i = 0; i < numNodes; i++) {
        for (let f = 0; f < this.outChannels; f++) {
          const outIdx = i * this.outChannels + f;
          const outVal = output[outIdx] ?? 0;
          const biasVal = biasData[f] ?? 0;
          output[outIdx] = outVal + biasVal;
        }
      }
    }

    const outputTensor = new Tensor(output, [numNodes, this.outChannels]);
    return input.withFeatures(outputTensor);
  }

  /**
   * Async forward pass with GPU acceleration
   */
  async forwardAsync(input: GraphData, edgeType?: Uint32Array | number[]): Promise<GraphData> {
    // For now, use CPU path - GPU optimization can be added later
    // The main bottleneck is the per-relation processing
    if (!isGPUAvailable()) {
      return this.forward(input, edgeType);
    }

    const { x, edgeIndex, numEdges, numNodes } = input;

    if (x.shape[1] !== this.inChannels) {
      throw new Error(
        `GraphConv: Expected ${this.inChannels} input channels, got ${x.shape[1]}`
      );
    }

    const types = edgeType ?? new Array(numEdges).fill(0);

    if (types.length !== numEdges) {
      throw new Error('GraphConv: edgeType length must match number of edges');
    }

    // Initialize output with GPU-accelerated root transformation
    let output: Float32Array;
    if (this.rootWeight) {
      const root = this._parameters.get('root')!.tensor;
      const rootOut = await GPUTensor.matmul(x, root);
      output = new Float32Array(rootOut.data);
    } else {
      output = new Float32Array(numNodes * this.outChannels);
    }

    const srcIndices = edgeIndex.slice(0, numEdges);
    const tgtIndices = edgeIndex.slice(numEdges);

    // Count edges per relation
    const relationCounts = new Float32Array(this.numRelations * numNodes);
    for (let e = 0; e < numEdges; e++) {
      const r = types[e] ?? 0;
      const tgt = tgtIndices[e] ?? 0;
      const countIdx = r * numNodes + tgt;
      const currentCount = relationCounts[countIdx] ?? 0;
      relationCounts[countIdx] = currentCount + 1;
    }

    // Process each relation with GPU-accelerated matrix multiplication
    for (let r = 0; r < this.numRelations; r++) {
      const W_r = this.getRelationWeight(r);

      const relationEdges: number[] = [];
      for (let e = 0; e < numEdges; e++) {
        if (types[e] === r) {
          relationEdges.push(e);
        }
      }

      if (relationEdges.length === 0) continue;

      // GPU-accelerated feature transformation
      const transformed = await GPUTensor.matmul(x, W_r);
      const transformedData = transformed.data as Float32Array;

      // Gather and scatter (CPU for now due to sparse access pattern)
      const srcFeatures = new Float32Array(relationEdges.length * this.outChannels);
      for (let i = 0; i < relationEdges.length; i++) {
        const edgeIdx = relationEdges[i] ?? 0;
        const srcIdx = srcIndices[edgeIdx] ?? 0;
        for (let f = 0; f < this.outChannels; f++) {
          srcFeatures[i * this.outChannels + f] = transformedData[srcIdx * this.outChannels + f] ?? 0;
        }
      }

      // Aggregate based on aggr type
      if (this.aggr === 'mean') {
        const tempSum = new Float32Array(numNodes * this.outChannels);
        for (let i = 0; i < relationEdges.length; i++) {
          const edgeIdx = relationEdges[i] ?? 0;
          const tgtIdx = tgtIndices[edgeIdx] ?? 0;
          for (let f = 0; f < this.outChannels; f++) {
            const sumIdx = tgtIdx * this.outChannels + f;
            const srcVal = srcFeatures[i * this.outChannels + f] ?? 0;
            const currentSum = tempSum[sumIdx] ?? 0;
            tempSum[sumIdx] = currentSum + srcVal;
          }
        }
        for (let n = 0; n < numNodes; n++) {
          const count = relationCounts[r * numNodes + n] ?? 0;
          if (count > 0) {
            for (let f = 0; f < this.outChannels; f++) {
              const outIdx = n * this.outChannels + f;
              const sumVal = tempSum[outIdx] ?? 0;
              const outVal = output[outIdx] ?? 0;
              output[outIdx] = outVal + sumVal / count;
            }
          }
        }
      } else if (this.aggr === 'sum') {
        for (let i = 0; i < relationEdges.length; i++) {
          const edgeIdx = relationEdges[i] ?? 0;
          const tgtIdx = tgtIndices[edgeIdx] ?? 0;
          for (let f = 0; f < this.outChannels; f++) {
            const outIdx = tgtIdx * this.outChannels + f;
            const srcVal = srcFeatures[i * this.outChannels + f] ?? 0;
            const outVal = output[outIdx] ?? 0;
            output[outIdx] = outVal + srcVal;
          }
        }
      } else {
        // Max aggregation
        const tempMax = new Float32Array(numNodes * this.outChannels).fill(-Infinity);
        const hasValue = new Uint8Array(numNodes);

        for (let i = 0; i < relationEdges.length; i++) {
          const edgeIdx = relationEdges[i] ?? 0;
          const tgtIdx = tgtIndices[edgeIdx] ?? 0;
          hasValue[tgtIdx] = 1;
          for (let f = 0; f < this.outChannels; f++) {
            const val = srcFeatures[i * this.outChannels + f] ?? 0;
            const idx = tgtIdx * this.outChannels + f;
            const maxVal = tempMax[idx] ?? -Infinity;
            if (val > maxVal) {
              tempMax[idx] = val;
            }
          }
        }

        for (let n = 0; n < numNodes; n++) {
          if (hasValue[n]) {
            for (let f = 0; f < this.outChannels; f++) {
              const outIdx = n * this.outChannels + f;
              const maxVal = tempMax[outIdx] ?? 0;
              const outVal = output[outIdx] ?? 0;
              output[outIdx] = outVal + maxVal;
            }
          }
        }
      }
    }

    if (this.useBias) {
      const bias = this._parameters.get('bias')!.tensor;
      const biasData = bias.data as Float32Array;
      for (let i = 0; i < numNodes; i++) {
        for (let f = 0; f < this.outChannels; f++) {
          const outIdx = i * this.outChannels + f;
          const outVal = output[outIdx] ?? 0;
          const biasVal = biasData[f] ?? 0;
          output[outIdx] = outVal + biasVal;
        }
      }
    }

    const outputTensor = new Tensor(output, [numNodes, this.outChannels]);
    return input.withFeatures(outputTensor);
  }

  /**
   * Reset parameters
   */
  resetParameters(): void {
    const stdv = Math.sqrt(2.0 / (this.inChannels + this.outChannels));

    if (this.numBases !== null && this.numBases > 0) {
      const basis = this._parameters.get('basis')!.tensor;
      for (let i = 0; i < basis.size; i++) {
        const u1 = Math.random();
        const u2 = Math.random();
        basis.data[i] = stdv * Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
      }

      const coeff = this._parameters.get('coeff')!.tensor;
      for (let i = 0; i < coeff.size; i++) {
        coeff.data[i] = 1.0 / this.numBases;
      }
    } else {
      const weight = this._parameters.get('weight')!.tensor;
      for (let i = 0; i < weight.size; i++) {
        const u1 = Math.random();
        const u2 = Math.random();
        weight.data[i] = stdv * Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
      }
    }

    if (this.rootWeight) {
      const root = this._parameters.get('root')!.tensor;
      for (let i = 0; i < root.size; i++) {
        const u1 = Math.random();
        const u2 = Math.random();
        root.data[i] = stdv * Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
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
    const basisStr = this.numBases ? `, numBases=${this.numBases}` : '';
    return `GraphConv(${this.inChannels} -> ${this.outChannels}, relations=${this.numRelations}${basisStr}, aggr=${this.aggr})`;
  }
}
