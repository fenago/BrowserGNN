/**
 * BrowserGNN by Dr. Lee
 * Trainer Module - High-level Training API
 */

import { Tensor } from '../core/tensor';
import { GraphData } from '../core/graph';
import { Variable } from './variable';
import { Optimizer } from './optim';

/**
 * Training metrics for a single epoch
 */
export interface TrainingMetrics {
  epoch: number;
  loss: number;
  accuracy?: number;
  valLoss?: number;
  valAccuracy?: number;
  learningRate: number;
  duration: number; // ms
  timestamp: number;
}

/**
 * Callback for training events
 */
export type TrainingCallback = (metrics: TrainingMetrics) => void | Promise<void>;

/**
 * Trainer configuration
 */
export interface TrainerConfig {
  optimizer: Optimizer;
  /**
   * Loss on the masked nodes (mean over them). Default 'cross_entropy'.
   *  - 'cross_entropy': the model outputs one logit per class; labels are class indices.
   *  - 'bce_with_logits': the model outputs ONE logit per node ([numNodes, 1]); labels are
   *    targets in [0, 1] (0 or 1, or a share such as 0.75). The probability is
   *    sigmoid(output). Numerically stable for any logit.
   *  - 'bce': the model ends with a Sigmoid layer and outputs one probability per node;
   *    labels as above. Probabilities are clamped to [1e-7, 1 - 1e-7] inside the loss.
   * 'mse' and 'nll' are not implemented and throw.
   */
  lossFunction?: 'cross_entropy' | 'bce_with_logits' | 'bce' | 'mse' | 'nll';
  maxEpochs?: number;
  patience?: number; // Early stopping patience
  minDelta?: number; // Minimum improvement for early stopping
  logEvery?: number; // Log every N epochs
  evalEvery?: number; // Evaluate every N epochs
  callbacks?: TrainingCallback[];
}

/**
 * A layer that can be placed in a GNNModel.
 *
 * Any layer with a synchronous `forward(GraphData): GraphData` can be added and used
 * for inference. To be trained, a layer must also implement:
 *  - `backward(gradOutput)`: given dLoss/dOutput for the most recent forward pass,
 *    add each parameter's gradient to its Variable (`accumulateGrad`) and return
 *    dLoss/dInput, and
 *  - `getTrainableVariables()` if it has parameters: the same Variable objects on
 *    every call, sharing memory with the weights used by forward().
 *
 * GCNConv, GATConv, SAGEConv, GINConv, ReLU, Sigmoid and Dropout implement both. The
 * other activations and Linear do not have a backward pass; training a model that
 * contains one throws an error.
 */
export interface TrainableLayer {
  forward(input: GraphData): GraphData;
  getTrainableVariables?(): Variable[];
  backward?(gradOutput: Tensor): Tensor;
  /** Switch between training and evaluation behaviour (dropout). Every Module has it. */
  train?(mode?: boolean): unknown;
}

type LossKind = NonNullable<TrainerConfig['lossFunction']>;

const IMPLEMENTED_LOSSES: LossKind[] = ['cross_entropy', 'bce_with_logits', 'bce'];
const BCE_EPS = 1e-7;

/**
 * Mean loss over the rows listed in `indices`, and (when `wantGrad`) its gradient with
 * respect to the whole output: zero on every other row. Computed in double precision.
 */
function maskedLoss(
  kind: LossKind,
  output: Tensor,
  labels: Uint32Array | number[],
  indices: number[],
  wantGrad: boolean
): { loss: number; grad: Tensor | null } {
  const width = output.shape[1]!;
  const out = output.data;
  const count = indices.length;
  const grad = wantGrad ? new Float32Array(out.length) : null;
  let loss = 0;

  if (kind === 'cross_entropy') {
    for (const i of indices) {
      const y = labels[i]!;
      if (!Number.isInteger(y) || y < 0 || y >= width) {
        throw new Error(
          `Trainer: label ${y} of node ${i} is not a class index in [0, ${width}) ` +
            `(the model outputs ${width} values per node)`
        );
      }
      let max = -Infinity;
      for (let c = 0; c < width; c++) max = Math.max(max, out[i * width + c]!);
      let sum = 0;
      for (let c = 0; c < width; c++) sum += Math.exp(out[i * width + c]! - max);
      loss += max + Math.log(sum) - out[i * width + y]!;
      if (grad) {
        for (let c = 0; c < width; c++) {
          grad[i * width + c] = (Math.exp(out[i * width + c]! - max) / sum - (c === y ? 1 : 0)) / count;
        }
      }
    }
  } else {
    if (width !== 1) {
      throw new Error(
        `Trainer: lossFunction '${kind}' needs one output value per node, but the model outputs ${width}. ` +
          `Use outChannels = 1, or 'cross_entropy' with one output per class.`
      );
    }
    for (const i of indices) {
      const y = labels[i]!;
      if (!(y >= 0 && y <= 1)) {
        throw new Error(`Trainer: lossFunction '${kind}' needs targets in [0, 1]; node ${i} has ${y}`);
      }
      const v = out[i]!;
      if (kind === 'bce_with_logits') {
        // softplus(z) - y z, written so that exp() never overflows
        loss += Math.max(v, 0) + Math.log1p(Math.exp(-Math.abs(v))) - y * v;
        if (grad) grad[i] = (1 / (1 + Math.exp(-v)) - y) / count;
      } else {
        if (!(v >= 0 && v <= 1)) {
          throw new Error(
            `Trainer: lossFunction 'bce' needs probabilities in [0, 1], but node ${i} outputs ${v}. ` +
              `End the model with a Sigmoid layer, or use 'bce_with_logits'.`
          );
        }
        const p = Math.min(1 - BCE_EPS, Math.max(BCE_EPS, v));
        loss += -y * Math.log(p) - (1 - y) * Math.log(1 - p);
        if (grad) grad[i] = (p - y) / (p * (1 - p)) / count;
      }
    }
  }

  return { loss: loss / count, grad: grad ? new Tensor(grad, output.shape) : null };
}

/** Layers of this library that implement backward(), for error messages. */
const TRAINABLE_LAYERS = 'GCNConv, GATConv, SAGEConv, GINConv, ReLU, Sigmoid, Dropout';

function layerName(layer: TrainableLayer): string {
  return (layer as object).constructor?.name || 'layer';
}

/**
 * Simple GNN model wrapper for training
 */
export class GNNModel {
  private layers: TrainableLayer[] = [];
  private _variables: Variable[] = [];
  private _training = true;

  constructor() {}

  /**
   * Add a layer to the model
   */
  addLayer(layer: TrainableLayer): this {
    this.layers.push(layer);
    if (typeof layer.train === 'function') layer.train(this._training);
    if (typeof layer.getTrainableVariables === 'function') {
      this._variables.push(...layer.getTrainableVariables());
    }
    return this;
  }

  /**
   * Forward pass through all layers
   */
  forward(input: GraphData): GraphData {
    let output = input;
    for (const layer of this.layers) {
      output = layer.forward(output);
    }
    return output;
  }

  /**
   * Backward pass through all layers, last to first.
   *
   * Must follow a forward() call on the same input. Adds every parameter's gradient
   * to its Variable (gradients accumulate: zero them first) and returns the gradient
   * with respect to the model's input features.
   *
   * @param gradOutput dLoss/dOutput, same shape as the model output features
   * @returns dLoss/dInput features
   */
  backward(gradOutput: Tensor): Tensor {
    this.assertTrainable();
    let grad = gradOutput;
    for (let i = this.layers.length - 1; i >= 0; i--) {
      grad = this.layers[i]!.backward!(grad);
    }
    return grad;
  }

  /**
   * Put every layer in training mode (or evaluation mode with `false`). This matters
   * only for layers that behave differently in the two: Dropout, and GATConv with
   * dropout > 0. Like the layers themselves, a model starts in training mode.
   * Trainer switches modes itself: training steps run in training mode, evaluate() in
   * evaluation mode, and the model's own mode is restored afterwards.
   */
  train(mode: boolean = true): this {
    this._training = mode;
    for (const layer of this.layers) {
      if (typeof layer.train === 'function') layer.train(mode);
    }
    return this;
  }

  /**
   * Put every layer in evaluation mode (no dropout). Call before forward() for inference.
   */
  eval(): this {
    return this.train(false);
  }

  /**
   * Whether the model is in training mode.
   */
  get training(): boolean {
    return this._training;
  }

  /**
   * Throw a descriptive error if this model cannot be trained.
   */
  assertTrainable(): void {
    for (const layer of this.layers) {
      if (typeof layer.backward !== 'function') {
        throw new Error(
          `${layerName(layer)} has no backward pass, so a model that contains it cannot be trained ` +
            `(its weights would never change). Layers with a backward pass: ${TRAINABLE_LAYERS}.`
        );
      }
    }
    if (this._variables.length === 0) {
      throw new Error(`GNNModel has no trainable variables: add at least one layer with weights (${TRAINABLE_LAYERS}).`);
    }
  }

  /**
   * Get all trainable variables
   */
  getVariables(): Variable[] {
    return this._variables;
  }

  /**
   * Get number of parameters
   */
  numParameters(): number {
    return this._variables.reduce((sum, v) => sum + v.size, 0);
  }
}

/**
 * High-level Trainer class
 *
 * Provides training loop, metrics tracking, and callbacks for GNN models.
 */
export class Trainer {
  private config: Required<TrainerConfig>;
  private history: TrainingMetrics[] = [];
  private bestLoss = Infinity;
  private patienceCounter = 0;
  private _isTraining = false;
  private _stopRequested = false;

  constructor(config: TrainerConfig) {
    this.config = {
      optimizer: config.optimizer,
      lossFunction: config.lossFunction ?? 'cross_entropy',
      maxEpochs: config.maxEpochs ?? 100,
      patience: config.patience ?? 10,
      minDelta: config.minDelta ?? 1e-4,
      logEvery: config.logEvery ?? 1,
      evalEvery: config.evalEvery ?? 1,
      callbacks: config.callbacks ?? [],
    };
  }

  /**
   * Get training history
   */
  getHistory(): TrainingMetrics[] {
    return [...this.history];
  }

  /**
   * Check if currently training
   */
  get isTraining(): boolean {
    return this._isTraining;
  }

  /**
   * Request training to stop
   */
  stop(): void {
    this._stopRequested = true;
  }

  /**
   * Train a model on node classification task
   *
   * @param model The model to train
   * @param graph The graph data
   * @param labels Node labels (class indices)
   * @param trainMask Boolean mask for training nodes
   * @param valMask Optional boolean mask for validation nodes
   */
  async train(
    model: GNNModel,
    graph: GraphData,
    labels: Uint32Array | number[],
    trainMask: boolean[],
    valMask?: boolean[]
  ): Promise<TrainingMetrics[]> {
    this._isTraining = true;
    this._stopRequested = false;
    this.history = [];
    this.bestLoss = Infinity;
    this.patienceCounter = 0;

    try {
      this._assertCanTrain(model);
    } catch (error) {
      this._isTraining = false;
      throw error;
    }

    for (let epoch = 0; epoch < this.config.maxEpochs; epoch++) {
      if (this._stopRequested) {
        console.log(`Training stopped at epoch ${epoch}`);
        break;
      }

      const startTime = performance.now();

      // Zero gradients, forward, masked loss, backward through every layer
      const { output, loss: lossValue } = this._forwardBackward(model, graph, labels, trainMask);

      // Optimizer step
      this.config.optimizer.stepOptimizer();

      // Compute metrics
      const accuracy = this._computeAccuracy(output.x, labels, trainMask);

      let valLoss: number | undefined;
      let valAccuracy: number | undefined;

      if (valMask && epoch % this.config.evalEvery === 0) {
        // Validation
        const valIndices = valMask
          .map((m, i) => (m ? i : -1))
          .filter(i => i >= 0);

        if (valIndices.length > 0) {
          // Uses the output of this epoch's training-mode forward pass (no second pass).
          // With dropout in the model these numbers include dropout noise; call
          // evaluate() for a clean evaluation-mode figure.
          valLoss = maskedLoss(this.config.lossFunction, output.x, labels, valIndices, false).loss;
          valAccuracy = this._computeAccuracy(output.x, labels, valMask);
        }
      }

      const duration = performance.now() - startTime;

      const metrics: TrainingMetrics = {
        epoch,
        loss: lossValue,
        accuracy,
        valLoss,
        valAccuracy,
        learningRate: this._getCurrentLr(),
        duration,
        timestamp: Date.now(),
      };

      this.history.push(metrics);

      // Callbacks
      for (const callback of this.config.callbacks) {
        await callback(metrics);
      }

      // Early stopping check
      const checkLoss = valLoss ?? lossValue;
      if (checkLoss < this.bestLoss - this.config.minDelta) {
        this.bestLoss = checkLoss;
        this.patienceCounter = 0;
      } else {
        this.patienceCounter++;
        if (this.patienceCounter >= this.config.patience) {
          console.log(`Early stopping at epoch ${epoch} (patience ${this.config.patience})`);
          break;
        }
      }

      // Allow UI to update
      await new Promise(resolve => setTimeout(resolve, 0));
    }

    this._isTraining = false;
    return this.history;
  }

  /**
   * Single training step (for manual training loops)
   */
  trainStep(
    model: GNNModel,
    graph: GraphData,
    labels: Uint32Array | number[],
    trainMask: boolean[]
  ): { loss: number; accuracy: number } {
    this._assertCanTrain(model);

    // Zero gradients, forward, masked loss, backward through every layer
    const { output, loss: lossValue } = this._forwardBackward(model, graph, labels, trainMask);

    // Optimizer step
    this.config.optimizer.stepOptimizer();

    const accuracy = this._computeAccuracy(output.x, labels, trainMask);

    return { loss: lossValue, accuracy };
  }

  /**
   * Evaluate model on masked nodes
   */
  evaluate(
    model: GNNModel,
    graph: GraphData,
    labels: Uint32Array | number[],
    mask: boolean[]
  ): { loss: number; accuracy: number } {
    this._assertLossSupported();

    // Forward pass in evaluation mode (no dropout, no gradients); the model's own mode
    // is restored afterwards.
    const wasTraining = model.training;
    model.eval();
    let output: GraphData;
    try {
      output = model.forward(graph);
    } finally {
      model.train(wasTraining);
    }

    const indices = mask.map((m, i) => (m ? i : -1)).filter(i => i >= 0);
    if (indices.length === 0) {
      throw new Error('Trainer: mask selects no nodes, so there is nothing to evaluate');
    }

    const { loss } = maskedLoss(this.config.lossFunction, output.x, labels, indices, false);
    const accuracy = this._computeAccuracy(output.x, labels, mask);

    return { loss, accuracy };
  }

  /**
   * Helper: Compute accuracy
   */
  private _computeAccuracy(
    output: Tensor,
    labels: Uint32Array | number[],
    mask: boolean[]
  ): number {
    const numClasses = output.shape[1]!;
    let correct = 0;
    let total = 0;

    // Binary losses: one value per node. Predicted "1" when the logit is above 0
    // ('bce_with_logits') or the probability is above 0.5 ('bce'); a target counts as
    // "1" when it is at least 0.5.
    const kind = this.config.lossFunction;
    if (kind === 'bce_with_logits' || kind === 'bce') {
      const threshold = kind === 'bce' ? 0.5 : 0;
      for (let i = 0; i < mask.length; i++) {
        if (!mask[i]) continue;
        const predicted = output.data[i * numClasses]! > threshold ? 1 : 0;
        if (predicted === (labels[i]! >= 0.5 ? 1 : 0)) correct++;
        total++;
      }
      return total > 0 ? correct / total : 0;
    }

    for (let i = 0; i < mask.length; i++) {
      if (!mask[i]) continue;

      // Get predicted class (argmax)
      let maxVal = -Infinity;
      let maxIdx = 0;
      for (let c = 0; c < numClasses; c++) {
        const val = output.data[i * numClasses + c]!;
        if (val > maxVal) {
          maxVal = val;
          maxIdx = c;
        }
      }

      if (maxIdx === labels[i]) {
        correct++;
      }
      total++;
    }

    return total > 0 ? correct / total : 0;
  }

  /**
   * Helper: Get current learning rate
   */
  private _getCurrentLr(): number {
    const opt = this.config.optimizer as unknown as { defaults: Record<string, number> };
    return opt.defaults.lr ?? 0.01;
  }

  /**
   * Helper: one forward and backward pass.
   *
   * Zeroes the gradients, runs the model, computes the configured loss on the masked
   * nodes together with dLoss/dOutput (zero on unmasked nodes), and backpropagates
   * through every layer via model.backward(), which leaves dLoss/dParameter in each
   * Variable's `grad`. Does not step the optimizer.
   */
  private _forwardBackward(
    model: GNNModel,
    graph: GraphData,
    labels: Uint32Array | number[],
    trainMask: boolean[]
  ): { output: GraphData; loss: number } {
    // Zero the optimizer's gradients and the model's (they are the same Variables
    // when the Trainer is set up correctly; _assertCanTrain checks that).
    this.config.optimizer.zeroGrad();
    for (const v of model.getVariables()) {
      v.zeroGrad();
    }

    const trainIndices = trainMask
      .map((m, i) => (m ? i : -1))
      .filter(i => i >= 0);
    if (trainIndices.length === 0) {
      throw new Error('Trainer: trainMask selects no nodes, so there is nothing to learn from');
    }

    // Forward and backward in training mode (dropout active); the model's own mode is
    // restored afterwards.
    const wasTraining = model.training;
    model.train(true);
    try {
      const output = model.forward(graph);

      // Loss on the training nodes and dLoss/dOutput (zero on every other node)
      const { loss, grad } = maskedLoss(this.config.lossFunction, output.x, labels, trainIndices, true);

      // Backward through the layers: fills each model Variable's grad
      model.backward(grad!);

      return { output, loss };
    } finally {
      model.train(wasTraining);
    }
  }

  /**
   * Helper: refuse to train when nothing would be learned.
   */
  private _assertCanTrain(model: GNNModel): void {
    this._assertLossSupported();
    model.assertTrainable();

    const optimized = new Set(this.config.optimizer.getParams());
    for (const v of model.getVariables()) {
      if (!optimized.has(v)) {
        throw new Error(
          'Trainer: the optimizer does not hold all of the model\'s variables, so some weights would ' +
            'never be updated. Create the optimizer from model.getVariables() after adding every layer.'
        );
      }
    }
  }

  /**
   * Helper: cross-entropy and the two binary cross-entropy forms are implemented.
   * 'mse' and 'nll' are not (they used to be silently treated as cross-entropy).
   */
  private _assertLossSupported(): void {
    if (!IMPLEMENTED_LOSSES.includes(this.config.lossFunction)) {
      throw new Error(
        `Trainer: lossFunction '${this.config.lossFunction}' is not implemented; use one of ` +
          `${IMPLEMENTED_LOSSES.map(l => `'${l}'`).join(', ')}.`
      );
    }
  }
}

/**
 * Create a simple training callback that logs to console
 */
export function consoleLogger(logEvery = 1): TrainingCallback {
  return (metrics: TrainingMetrics) => {
    if (metrics.epoch % logEvery === 0) {
      let msg = `Epoch ${metrics.epoch}: loss=${metrics.loss.toFixed(4)}`;
      if (metrics.accuracy !== undefined) {
        msg += `, acc=${(metrics.accuracy * 100).toFixed(1)}%`;
      }
      if (metrics.valLoss !== undefined) {
        msg += `, val_loss=${metrics.valLoss.toFixed(4)}`;
      }
      if (metrics.valAccuracy !== undefined) {
        msg += `, val_acc=${(metrics.valAccuracy * 100).toFixed(1)}%`;
      }
      msg += ` (${metrics.duration.toFixed(1)}ms)`;
      console.log(msg);
    }
  };
}

/**
 * Early stopping callback
 */
export function earlyStoppingCallback(
  patience: number,
  minDelta = 1e-4,
  monitor: 'loss' | 'valLoss' = 'loss'
): TrainingCallback & { shouldStop: () => boolean } {
  let bestValue = Infinity;
  let counter = 0;
  let stopFlag = false;

  const callback: TrainingCallback & { shouldStop: () => boolean } = (metrics: TrainingMetrics) => {
    const value = monitor === 'valLoss' ? (metrics.valLoss ?? metrics.loss) : metrics.loss;

    if (value < bestValue - minDelta) {
      bestValue = value;
      counter = 0;
    } else {
      counter++;
      if (counter >= patience) {
        stopFlag = true;
      }
    }
  };

  callback.shouldStop = () => stopFlag;

  return callback;
}

/**
 * Metrics collector callback
 */
export function metricsCollector(): TrainingCallback & { getMetrics: () => TrainingMetrics[] } {
  const metrics: TrainingMetrics[] = [];

  const callback: TrainingCallback & { getMetrics: () => TrainingMetrics[] } = (m: TrainingMetrics) => {
    metrics.push({ ...m });
  };

  callback.getMetrics = () => [...metrics];

  return callback;
}
