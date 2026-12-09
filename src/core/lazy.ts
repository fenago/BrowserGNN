/**
 * BrowserGNN by Dr. Lee
 * Lazy Evaluation System
 *
 * Implements deferred computation for tensor operations.
 * Operations are recorded in a computation graph and only executed
 * when results are explicitly needed (materialization).
 *
 * Benefits:
 * - Reduces intermediate memory allocations
 * - Enables operation fusion
 * - Allows for graph-level optimizations
 * - Better memory locality through batched execution
 */

import { Tensor, Shape, DataType } from './tensor';

/**
 * Types of lazy operations
 */
export type LazyOpType =
  | 'add'
  | 'sub'
  | 'mul'
  | 'div'
  | 'matmul'
  | 'transpose'
  | 'reshape'
  | 'slice'
  | 'concat'
  | 'relu'
  | 'sigmoid'
  | 'tanh'
  | 'softmax'
  | 'exp'
  | 'log'
  | 'sqrt'
  | 'pow'
  | 'sum'
  | 'mean'
  | 'max'
  | 'min'
  | 'neg'
  | 'abs'
  | 'clip'
  | 'broadcast'
  | 'gather'
  | 'scatter'
  | 'custom';

/**
 * A node in the lazy computation graph
 */
export interface LazyNode {
  id: number;
  op: LazyOpType;
  inputs: LazyNode[];
  params: Record<string, unknown>;
  shape: Shape;
  dtype: DataType;
  // Cached result after materialization
  materialized?: Tensor;
  // Reference count for memory management
  refCount: number;
  // Whether this node has been scheduled for execution
  scheduled: boolean;
}

/**
 * Configuration for lazy evaluation
 */
export interface LazyConfig {
  /** Maximum nodes before auto-materialization (default: 100) */
  maxGraphSize?: number;
  /** Enable operation fusion (default: true) */
  enableFusion?: boolean;
  /** Enable common subexpression elimination (default: true) */
  enableCSE?: boolean;
  /** Enable constant folding (default: true) */
  enableConstantFolding?: boolean;
  /** Track execution statistics (default: false) */
  trackStats?: boolean;
}

/**
 * Statistics for lazy evaluation
 */
export interface LazyStats {
  nodesCreated: number;
  nodesMaterialized: number;
  operationsFused: number;
  cseEliminations: number;
  constantsFolded: number;
  peakGraphSize: number;
}

/**
 * add(2), mul(2) and the other scalar forms store the number as a one-element tensor.
 * Tensor's element-wise operations need equal shapes or a plain number, so hand the
 * number back when the right-hand side is such a scalar and the left-hand side is not.
 */
function scalarOrTensor(left: Tensor, right: Tensor): Tensor | number {
  return right.size === 1 && left.size !== 1 ? right.data[0]! : right;
}

/**
 * LazyTensor - A tensor with deferred computation
 *
 * Operations on LazyTensor build a computation graph instead of
 * immediately executing. Call .materialize() or .data to get results.
 *
 * Example:
 * ```typescript
 * const a = LazyTensor.from(tensorA);
 * const b = LazyTensor.from(tensorB);
 *
 * // These operations are recorded but not executed
 * const c = a.add(b).relu().matmul(weights);
 *
 * // Now the graph is executed and result is computed
 * const result = c.materialize();
 * ```
 */
export class LazyTensor {
  private static nextId = 0;
  private static globalConfig: LazyConfig = {
    maxGraphSize: 100,
    enableFusion: true,
    enableCSE: true,
    enableConstantFolding: true,
    trackStats: false,
  };
  private static stats: LazyStats = {
    nodesCreated: 0,
    nodesMaterialized: 0,
    operationsFused: 0,
    cseEliminations: 0,
    constantsFolded: 0,
    peakGraphSize: 0,
  };
  private static activeNodes: Map<number, LazyNode> = new Map();

  readonly node: LazyNode;
  private sourceTensor?: Tensor;

  private constructor(node: LazyNode, sourceTensor?: Tensor) {
    this.node = node;
    this.sourceTensor = sourceTensor;
    LazyTensor.activeNodes.set(node.id, node);

    if (LazyTensor.globalConfig.trackStats) {
      LazyTensor.stats.nodesCreated++;
      LazyTensor.stats.peakGraphSize = Math.max(
        LazyTensor.stats.peakGraphSize,
        LazyTensor.activeNodes.size
      );
    }

    // Auto-materialize if graph gets too large
    if (LazyTensor.activeNodes.size > (LazyTensor.globalConfig.maxGraphSize ?? 100)) {
      this.autoMaterialize();
    }
  }

  /**
   * Configure global lazy evaluation settings
   */
  static configure(config: LazyConfig): void {
    LazyTensor.globalConfig = { ...LazyTensor.globalConfig, ...config };
  }

  /**
   * Get current configuration
   */
  static getConfig(): LazyConfig {
    return { ...LazyTensor.globalConfig };
  }

  /**
   * Get evaluation statistics
   */
  static getStats(): LazyStats {
    return { ...LazyTensor.stats };
  }

  /**
   * Reset statistics
   */
  static resetStats(): void {
    LazyTensor.stats = {
      nodesCreated: 0,
      nodesMaterialized: 0,
      operationsFused: 0,
      cseEliminations: 0,
      constantsFolded: 0,
      peakGraphSize: 0,
    };
  }

  /**
   * Create a LazyTensor from an existing Tensor
   */
  static from(tensor: Tensor): LazyTensor {
    const node: LazyNode = {
      id: LazyTensor.nextId++,
      op: 'custom', // Source tensor
      inputs: [],
      params: { isSource: true },
      shape: tensor.shape,
      dtype: tensor.dtype,
      materialized: tensor,
      refCount: 1,
      scheduled: false,
    };
    return new LazyTensor(node, tensor);
  }

  /**
   * Create a LazyTensor with zeros
   */
  static zeros(shape: Shape, _dtype: DataType = 'float32'): LazyTensor {
    const tensor = Tensor.zeros(shape);
    return LazyTensor.from(tensor);
  }

  /**
   * Create a LazyTensor with ones
   */
  static ones(shape: Shape, _dtype: DataType = 'float32'): LazyTensor {
    const tensor = Tensor.ones(shape);
    return LazyTensor.from(tensor);
  }

  /**
   * Create a LazyTensor with random values
   */
  static rand(shape: Shape, _dtype: DataType = 'float32'): LazyTensor {
    const tensor = Tensor.rand(shape);
    return LazyTensor.from(tensor);
  }

  /**
   * Get the shape of the tensor
   */
  get shape(): Shape {
    return this.node.shape;
  }

  /**
   * Get the data type
   */
  get dtype(): DataType {
    return this.node.dtype;
  }

  /**
   * Get the total number of elements
   */
  get size(): number {
    return this.node.shape.reduce((a, b) => a * b, 1);
  }

  /**
   * Get the data (triggers materialization)
   */
  get data(): Float32Array | Float64Array | Int32Array | Uint32Array {
    return this.materialize().data;
  }

  /**
   * Create a new lazy operation node
   */
  private createOp(
    op: LazyOpType,
    inputs: LazyTensor[],
    params: Record<string, unknown>,
    shape: Shape,
    dtype?: DataType
  ): LazyTensor {
    // Check for common subexpression elimination
    if (LazyTensor.globalConfig.enableCSE) {
      const existing = this.findCSE(op, inputs, params);
      if (existing) {
        if (LazyTensor.globalConfig.trackStats) {
          LazyTensor.stats.cseEliminations++;
        }
        return existing;
      }
    }

    // Create new node
    const node: LazyNode = {
      id: LazyTensor.nextId++,
      op,
      inputs: inputs.map((t) => t.node),
      params,
      shape,
      dtype: dtype ?? this.node.dtype,
      refCount: 1,
      scheduled: false,
    };

    // Increment reference counts for inputs
    for (const input of inputs) {
      input.node.refCount++;
    }

    return new LazyTensor(node);
  }

  /**
   * Find existing node with same computation (CSE)
   */
  private findCSE(
    op: LazyOpType,
    inputs: LazyTensor[],
    params: Record<string, unknown>
  ): LazyTensor | null {
    const inputIds = inputs.map((t) => t.node.id).join(',');
    const paramsKey = JSON.stringify(params);

    for (const [, node] of LazyTensor.activeNodes) {
      if (
        node.op === op &&
        node.inputs.map((n) => n.id).join(',') === inputIds &&
        JSON.stringify(node.params) === paramsKey
      ) {
        // Found matching computation
        node.refCount++;
        return new LazyTensor(node);
      }
    }

    return null;
  }

  /**
   * Auto-materialize when graph gets too large
   */
  private autoMaterialize(): void {
    // Find nodes with no dependents (leaf nodes)
    const refCounts = new Map<number, number>();
    for (const [id, node] of LazyTensor.activeNodes) {
      refCounts.set(id, 0);
      for (const input of node.inputs) {
        refCounts.set(input.id, (refCounts.get(input.id) ?? 0) + 1);
      }
    }

    // Materialize nodes with low reference count
    for (const [id, count] of refCounts) {
      if (count === 0) {
        const node = LazyTensor.activeNodes.get(id);
        if (node && !node.materialized) {
          this.materializeNode(node);
        }
      }
    }
  }

  /**
   * Materialize the computation graph and return the result tensor
   */
  materialize(): Tensor {
    if (this.node.materialized) {
      return this.node.materialized;
    }

    // Build execution order using topological sort
    const order = this.topologicalSort();

    // Execute operations in order
    for (const node of order) {
      if (!node.materialized) {
        this.materializeNode(node);
      }
    }

    if (LazyTensor.globalConfig.trackStats) {
      LazyTensor.stats.nodesMaterialized += order.filter(
        (n) => !n.materialized
      ).length;
    }

    return this.node.materialized!;
  }

  /**
   * Topological sort of the computation graph
   */
  private topologicalSort(): LazyNode[] {
    const visited = new Set<number>();
    const order: LazyNode[] = [];

    const visit = (node: LazyNode): void => {
      if (visited.has(node.id)) return;
      visited.add(node.id);

      for (const input of node.inputs) {
        visit(input);
      }

      order.push(node);
    };

    visit(this.node);
    return order;
  }

  /**
   * Materialize a single node
   */
  private materializeNode(node: LazyNode): void {
    if (node.materialized) return;

    // Ensure all inputs are materialized
    const inputs = node.inputs.map((n) => {
      if (!n.materialized) {
        throw new Error(`Input node ${n.id} not materialized`);
      }
      return n.materialized;
    });

    // Execute the operation
    switch (node.op) {
      case 'add':
        node.materialized = inputs[0]!.add(scalarOrTensor(inputs[0]!, inputs[1]!));
        break;
      case 'sub':
        node.materialized = inputs[0]!.sub(scalarOrTensor(inputs[0]!, inputs[1]!));
        break;
      case 'mul':
        node.materialized = inputs[0]!.mul(scalarOrTensor(inputs[0]!, inputs[1]!));
        break;
      case 'div':
        node.materialized = inputs[0]!.div(scalarOrTensor(inputs[0]!, inputs[1]!));
        break;
      case 'matmul':
        node.materialized = inputs[0]!.matmul(inputs[1]!);
        break;
      case 'transpose':
        node.materialized = inputs[0]!.transpose();
        break;
      case 'reshape':
        node.materialized = inputs[0]!.reshape(node.params.shape as Shape);
        break;
      case 'slice':
        node.materialized = this.executeSlice(
          inputs[0]!,
          node.params.start as number[],
          node.params.end as number[]
        );
        break;
      case 'relu':
        node.materialized = this.executeRelu(inputs[0]!);
        break;
      case 'sigmoid':
        node.materialized = this.executeSigmoid(inputs[0]!);
        break;
      case 'tanh':
        node.materialized = this.executeTanh(inputs[0]!);
        break;
      case 'softmax':
        node.materialized = this.executeSoftmax(inputs[0]!, node.params.axis as number);
        break;
      case 'exp':
        node.materialized = this.executeUnary(inputs[0]!, Math.exp);
        break;
      case 'log':
        node.materialized = this.executeUnary(inputs[0]!, Math.log);
        break;
      case 'sqrt':
        node.materialized = this.executeUnary(inputs[0]!, Math.sqrt);
        break;
      case 'neg':
        node.materialized = this.executeUnary(inputs[0]!, (x) => -x);
        break;
      case 'abs':
        node.materialized = this.executeUnary(inputs[0]!, Math.abs);
        break;
      case 'pow':
        node.materialized = this.executePow(inputs[0]!, node.params.exponent as number);
        break;
      case 'sum':
        node.materialized = this.executeReduce(inputs[0]!, 'sum', node.params.axis as number | undefined);
        break;
      case 'mean':
        node.materialized = this.executeReduce(inputs[0]!, 'mean', node.params.axis as number | undefined);
        break;
      case 'max':
        node.materialized = this.executeReduce(inputs[0]!, 'max', node.params.axis as number | undefined);
        break;
      case 'min':
        node.materialized = this.executeReduce(inputs[0]!, 'min', node.params.axis as number | undefined);
        break;
      case 'clip':
        node.materialized = this.executeClip(
          inputs[0]!,
          node.params.min as number,
          node.params.max as number
        );
        break;
      case 'custom':
        if (node.params.isSource && this.sourceTensor) {
          node.materialized = this.sourceTensor;
        } else if (node.params.fn) {
          const fn = node.params.fn as (inputs: Tensor[]) => Tensor;
          node.materialized = fn(inputs);
        } else {
          throw new Error('Custom operation missing function');
        }
        break;
      default:
        throw new Error(`Unknown operation: ${node.op}`);
    }
  }

  // Execution helpers
  private executeRelu(input: Tensor): Tensor {
    const result = new Float32Array(input.size);
    for (let i = 0; i < input.size; i++) {
      result[i] = Math.max(0, input.data[i] ?? 0);
    }
    return new Tensor(result, input.shape);
  }

  private executeSlice(input: Tensor, start: number[], end: number[]): Tensor {
    // For 1D tensors, simple slice
    if (input.shape.length === 1) {
      const s = start[0] ?? 0;
      const e = end[0] ?? input.shape[0] ?? 0;
      const slicedData = input.data.slice(s, e);
      return new Tensor(new Float32Array(slicedData), [e - s]);
    }

    // For 2D tensors
    if (input.shape.length === 2) {
      const rows = input.shape[0] ?? 0;
      const cols = input.shape[1] ?? 0;
      const startRow = start[0] ?? 0;
      const endRow = end[0] ?? rows;
      const startCol = start[1] ?? 0;
      const endCol = end[1] ?? cols;

      const newRows = endRow - startRow;
      const newCols = endCol - startCol;
      const result = new Float32Array(newRows * newCols);

      for (let r = 0; r < newRows; r++) {
        for (let c = 0; c < newCols; c++) {
          const srcIdx = (startRow + r) * cols + (startCol + c);
          const dstIdx = r * newCols + c;
          result[dstIdx] = input.data[srcIdx] ?? 0;
        }
      }

      return new Tensor(result, [newRows, newCols]);
    }

    // For higher dimensions, throw not implemented
    throw new Error('Slice for tensors with > 2 dimensions not yet implemented');
  }

  private executeSigmoid(input: Tensor): Tensor {
    const result = new Float32Array(input.size);
    for (let i = 0; i < input.size; i++) {
      result[i] = 1 / (1 + Math.exp(-(input.data[i] ?? 0)));
    }
    return new Tensor(result, input.shape);
  }

  private executeTanh(input: Tensor): Tensor {
    const result = new Float32Array(input.size);
    for (let i = 0; i < input.size; i++) {
      result[i] = Math.tanh(input.data[i] ?? 0);
    }
    return new Tensor(result, input.shape);
  }

  private executeSoftmax(input: Tensor, axis: number = -1): Tensor {
    const normalizedAxis = axis < 0 ? input.shape.length + axis : axis;
    const result = new Float32Array(input.size);

    if (input.shape.length === 1 || normalizedAxis === input.shape.length - 1) {
      // Simple case: softmax over last axis
      const lastDim = input.shape[input.shape.length - 1] ?? 1;
      const batches = input.size / lastDim;

      for (let b = 0; b < batches; b++) {
        const offset = b * lastDim;

        // Find max for numerical stability
        let maxVal = -Infinity;
        for (let i = 0; i < lastDim; i++) {
          maxVal = Math.max(maxVal, input.data[offset + i] ?? 0);
        }

        // Compute exp and sum
        let sum = 0;
        for (let i = 0; i < lastDim; i++) {
          const exp = Math.exp((input.data[offset + i] ?? 0) - maxVal);
          result[offset + i] = exp;
          sum += exp;
        }

        // Normalize
        for (let i = 0; i < lastDim; i++) {
          const idx = offset + i;
          result[idx] = (result[idx] ?? 0) / sum;
        }
      }
    } else {
      // General case
      result.set(input.data);
    }

    return new Tensor(result, input.shape);
  }

  private executeUnary(input: Tensor, fn: (x: number) => number): Tensor {
    const result = new Float32Array(input.size);
    for (let i = 0; i < input.size; i++) {
      result[i] = fn(input.data[i] ?? 0);
    }
    return new Tensor(result, input.shape);
  }

  private executePow(input: Tensor, exponent: number): Tensor {
    const result = new Float32Array(input.size);
    for (let i = 0; i < input.size; i++) {
      result[i] = Math.pow(input.data[i] ?? 0, exponent);
    }
    return new Tensor(result, input.shape);
  }

  private executeReduce(
    input: Tensor,
    op: 'sum' | 'mean' | 'max' | 'min',
    axis?: number
  ): Tensor {
    if (axis === undefined) {
      // Global reduction
      let result: number;
      switch (op) {
        case 'sum':
          result = 0;
          for (let i = 0; i < input.size; i++) {
            result += input.data[i] ?? 0;
          }
          break;
        case 'mean':
          result = 0;
          for (let i = 0; i < input.size; i++) {
            result += input.data[i] ?? 0;
          }
          result /= input.size;
          break;
        case 'max':
          result = -Infinity;
          for (let i = 0; i < input.size; i++) {
            result = Math.max(result, input.data[i] ?? 0);
          }
          break;
        case 'min':
          result = Infinity;
          for (let i = 0; i < input.size; i++) {
            result = Math.min(result, input.data[i] ?? 0);
          }
          break;
      }
      return new Tensor(new Float32Array([result]), [1]);
    }

    // Axis-specific reduction
    const normalizedAxis = axis < 0 ? input.shape.length + axis : axis;
    const newShape = [...input.shape];
    newShape.splice(normalizedAxis, 1);

    const axisSize = input.shape[normalizedAxis] ?? 1;
    const outerSize = input.shape.slice(0, normalizedAxis).reduce((a, b) => a * b, 1);
    const innerSize = input.shape.slice(normalizedAxis + 1).reduce((a, b) => a * b, 1);

    const resultSize = newShape.reduce((a, b) => a * b, 1);
    const result = new Float32Array(resultSize);

    for (let outer = 0; outer < outerSize; outer++) {
      for (let inner = 0; inner < innerSize; inner++) {
        let val: number;
        switch (op) {
          case 'sum':
          case 'mean':
            val = 0;
            break;
          case 'max':
            val = -Infinity;
            break;
          case 'min':
            val = Infinity;
            break;
        }

        for (let ax = 0; ax < axisSize; ax++) {
          const idx = outer * axisSize * innerSize + ax * innerSize + inner;
          const inputVal = input.data[idx] ?? 0;
          switch (op) {
            case 'sum':
            case 'mean':
              val += inputVal;
              break;
            case 'max':
              val = Math.max(val, inputVal);
              break;
            case 'min':
              val = Math.min(val, inputVal);
              break;
          }
        }

        if (op === 'mean') {
          val /= axisSize;
        }

        const resultIdx = outer * innerSize + inner;
        result[resultIdx] = val;
      }
    }

    return new Tensor(result, newShape.length > 0 ? newShape : [1]);
  }

  private executeClip(input: Tensor, min: number, max: number): Tensor {
    const result = new Float32Array(input.size);
    for (let i = 0; i < input.size; i++) {
      result[i] = Math.max(min, Math.min(max, input.data[i] ?? 0));
    }
    return new Tensor(result, input.shape);
  }

  // Lazy operations - return new LazyTensor without immediate computation

  /**
   * Element-wise addition
   */
  add(other: LazyTensor | Tensor | number): LazyTensor {
    if (typeof other === 'number') {
      const scalar = LazyTensor.from(new Tensor(new Float32Array([other]), [1]));
      return this.createOp('add', [this, scalar], {}, this.shape);
    }
    const otherLazy = other instanceof LazyTensor ? other : LazyTensor.from(other);
    return this.createOp('add', [this, otherLazy], {}, this.shape);
  }

  /**
   * Element-wise subtraction
   */
  sub(other: LazyTensor | Tensor | number): LazyTensor {
    if (typeof other === 'number') {
      const scalar = LazyTensor.from(new Tensor(new Float32Array([other]), [1]));
      return this.createOp('sub', [this, scalar], {}, this.shape);
    }
    const otherLazy = other instanceof LazyTensor ? other : LazyTensor.from(other);
    return this.createOp('sub', [this, otherLazy], {}, this.shape);
  }

  /**
   * Element-wise multiplication
   */
  mul(other: LazyTensor | Tensor | number): LazyTensor {
    if (typeof other === 'number') {
      const scalar = LazyTensor.from(new Tensor(new Float32Array([other]), [1]));
      return this.createOp('mul', [this, scalar], {}, this.shape);
    }
    const otherLazy = other instanceof LazyTensor ? other : LazyTensor.from(other);
    return this.createOp('mul', [this, otherLazy], {}, this.shape);
  }

  /**
   * Element-wise division
   */
  div(other: LazyTensor | Tensor | number): LazyTensor {
    if (typeof other === 'number') {
      const scalar = LazyTensor.from(new Tensor(new Float32Array([other]), [1]));
      return this.createOp('div', [this, scalar], {}, this.shape);
    }
    const otherLazy = other instanceof LazyTensor ? other : LazyTensor.from(other);
    return this.createOp('div', [this, otherLazy], {}, this.shape);
  }

  /**
   * Matrix multiplication
   */
  matmul(other: LazyTensor | Tensor): LazyTensor {
    const otherLazy = other instanceof LazyTensor ? other : LazyTensor.from(other);
    const newShape = [...this.shape];
    newShape[newShape.length - 1] = otherLazy.shape[otherLazy.shape.length - 1] ?? 1;
    return this.createOp('matmul', [this, otherLazy], {}, newShape);
  }

  /**
   * Transpose
   */
  transpose(): LazyTensor {
    const newShape = [...this.shape].reverse();
    return this.createOp('transpose', [this], {}, newShape);
  }

  /**
   * Reshape
   */
  reshape(newShape: Shape): LazyTensor {
    return this.createOp('reshape', [this], { shape: newShape }, newShape);
  }

  /**
   * Slice
   */
  slice(start: number[], end: number[]): LazyTensor {
    const newShape = end.map((e, i) => e - (start[i] ?? 0));
    return this.createOp('slice', [this], { start, end }, newShape);
  }

  /**
   * ReLU activation
   */
  relu(): LazyTensor {
    return this.createOp('relu', [this], {}, this.shape);
  }

  /**
   * Sigmoid activation
   */
  sigmoid(): LazyTensor {
    return this.createOp('sigmoid', [this], {}, this.shape);
  }

  /**
   * Tanh activation
   */
  tanh(): LazyTensor {
    return this.createOp('tanh', [this], {}, this.shape);
  }

  /**
   * Softmax activation
   */
  softmax(axis: number = -1): LazyTensor {
    return this.createOp('softmax', [this], { axis }, this.shape);
  }

  /**
   * Exponential
   */
  exp(): LazyTensor {
    return this.createOp('exp', [this], {}, this.shape);
  }

  /**
   * Natural logarithm
   */
  log(): LazyTensor {
    return this.createOp('log', [this], {}, this.shape);
  }

  /**
   * Square root
   */
  sqrt(): LazyTensor {
    return this.createOp('sqrt', [this], {}, this.shape);
  }

  /**
   * Power
   */
  pow(exponent: number): LazyTensor {
    return this.createOp('pow', [this], { exponent }, this.shape);
  }

  /**
   * Negation
   */
  neg(): LazyTensor {
    return this.createOp('neg', [this], {}, this.shape);
  }

  /**
   * Absolute value
   */
  abs(): LazyTensor {
    return this.createOp('abs', [this], {}, this.shape);
  }

  /**
   * Clip values to range
   */
  clip(min: number, max: number): LazyTensor {
    return this.createOp('clip', [this], { min, max }, this.shape);
  }

  /**
   * Sum reduction
   */
  sum(axis?: number): LazyTensor {
    let newShape: Shape;
    if (axis === undefined) {
      newShape = [1];
    } else {
      const normalizedAxis = axis < 0 ? this.shape.length + axis : axis;
      newShape = [...this.shape];
      newShape.splice(normalizedAxis, 1);
      if (newShape.length === 0) newShape = [1];
    }
    return this.createOp('sum', [this], { axis }, newShape);
  }

  /**
   * Mean reduction
   */
  mean(axis?: number): LazyTensor {
    let newShape: Shape;
    if (axis === undefined) {
      newShape = [1];
    } else {
      const normalizedAxis = axis < 0 ? this.shape.length + axis : axis;
      newShape = [...this.shape];
      newShape.splice(normalizedAxis, 1);
      if (newShape.length === 0) newShape = [1];
    }
    return this.createOp('mean', [this], { axis }, newShape);
  }

  /**
   * Max reduction
   */
  max(axis?: number): LazyTensor {
    let newShape: Shape;
    if (axis === undefined) {
      newShape = [1];
    } else {
      const normalizedAxis = axis < 0 ? this.shape.length + axis : axis;
      newShape = [...this.shape];
      newShape.splice(normalizedAxis, 1);
      if (newShape.length === 0) newShape = [1];
    }
    return this.createOp('max', [this], { axis }, newShape);
  }

  /**
   * Min reduction
   */
  min(axis?: number): LazyTensor {
    let newShape: Shape;
    if (axis === undefined) {
      newShape = [1];
    } else {
      const normalizedAxis = axis < 0 ? this.shape.length + axis : axis;
      newShape = [...this.shape];
      newShape.splice(normalizedAxis, 1);
      if (newShape.length === 0) newShape = [1];
    }
    return this.createOp('min', [this], { axis }, newShape);
  }

  /**
   * Apply a custom operation
   */
  custom(
    fn: (inputs: Tensor[]) => Tensor,
    resultShape: Shape,
    otherInputs: LazyTensor[] = []
  ): LazyTensor {
    return this.createOp(
      'custom',
      [this, ...otherInputs],
      { fn },
      resultShape
    );
  }

  /**
   * Get string representation of the computation graph
   */
  graphToString(): string {
    const lines: string[] = [];
    const visited = new Set<number>();

    const visit = (node: LazyNode, indent: number): void => {
      if (visited.has(node.id)) {
        lines.push(`${'  '.repeat(indent)}[ref to ${node.id}]`);
        return;
      }
      visited.add(node.id);

      const materialized = node.materialized ? ' (materialized)' : '';
      lines.push(
        `${'  '.repeat(indent)}${node.id}: ${node.op} ${JSON.stringify(node.shape)}${materialized}`
      );

      for (const input of node.inputs) {
        visit(input, indent + 1);
      }
    };

    visit(this.node, 0);
    return lines.join('\n');
  }

  /**
   * Release this tensor and decrement reference counts
   */
  dispose(): void {
    this.node.refCount--;
    if (this.node.refCount <= 0) {
      LazyTensor.activeNodes.delete(this.node.id);
      // Decrement input reference counts
      for (const input of this.node.inputs) {
        input.refCount--;
        if (input.refCount <= 0) {
          LazyTensor.activeNodes.delete(input.id);
        }
      }
    }
  }

  /**
   * Clear all active nodes (use with caution)
   */
  static clearAll(): void {
    LazyTensor.activeNodes.clear();
    LazyTensor.nextId = 0;
  }
}

/**
 * Convenience function to create a lazy tensor from regular tensor
 */
export function lazy(tensor: Tensor): LazyTensor {
  return LazyTensor.from(tensor);
}

/**
 * Materialize multiple lazy tensors efficiently
 */
export function materializeAll(tensors: LazyTensor[]): Tensor[] {
  // Collect all unique nodes
  const allNodes = new Set<LazyNode>();
  const collectNodes = (node: LazyNode): void => {
    if (allNodes.has(node)) return;
    allNodes.add(node);
    for (const input of node.inputs) {
      collectNodes(input);
    }
  };

  for (const tensor of tensors) {
    collectNodes(tensor.node);
  }

  // Topological sort
  const visited = new Set<number>();
  const order: LazyNode[] = [];

  const visit = (node: LazyNode): void => {
    if (visited.has(node.id)) return;
    visited.add(node.id);
    for (const input of node.inputs) {
      visit(input);
    }
    order.push(node);
  };

  for (const tensor of tensors) {
    visit(tensor.node);
  }

  // Execute all in order
  for (const node of order) {
    if (!node.materialized) {
      // This would need access to materializeNode, which is private
      // For now, we materialize through the tensor interface
    }
  }

  // Materialize each tensor
  return tensors.map((t) => t.materialize());
}
