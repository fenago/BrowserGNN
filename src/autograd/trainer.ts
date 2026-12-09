/**
 * BrowserGNN by Dr. Lee
 * Trainer Module - High-level Training API
 */

import { Tensor } from '../core/tensor';
import { GraphData } from '../core/graph';
import { Variable } from './variable';
import { Optimizer } from './optim';
import { crossEntropyLoss } from './loss';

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
  lossFunction?: 'cross_entropy' | 'mse' | 'nll';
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
 * GCNConv, GATConv, SAGEConv, GINConv and ReLU implement both. The other activations
 * and Linear do not have a backward pass; training a model that contains one throws
 * an error.
 */
export interface TrainableLayer {
  forward(input: GraphData): GraphData;
  getTrainableVariables?(): Variable[];
  backward?(gradOutput: Tensor): Tensor;
}

/** Layers of this library that implement backward(), for error messages. */
const TRAINABLE_LAYERS = 'GCNConv, GATConv, SAGEConv, GINConv, ReLU';

function layerName(layer: TrainableLayer): string {
  return (layer as object).constructor?.name || 'layer';
}

/**
 * Simple GNN model wrapper for training
 */
export class GNNModel {
  private layers: TrainableLayer[] = [];
  private _variables: Variable[] = [];

  constructor() {}

  /**
   * Add a layer to the model
   */
  addLayer(layer: TrainableLayer): this {
    this.layers.push(layer);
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
          const valLogitsVar = this._gatherRows(
            new Variable(output.x, { requiresGrad: false }),
            valIndices
          );
          const valLabelsArr = valIndices.map(i => labels[i]!);
          const valLossVar = crossEntropyLoss(valLogitsVar, valLabelsArr);
          valLoss = valLossVar.data.data[0]!;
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

    // Forward pass (no gradients)
    const output = model.forward(graph);

    const indices = mask.map((m, i) => (m ? i : -1)).filter(i => i >= 0);

    const logitsVar = this._gatherRows(
      new Variable(output.x, { requiresGrad: false }),
      indices
    );
    const labelsArr = indices.map(i => labels[i]!);

    const loss = crossEntropyLoss(logitsVar, labelsArr);
    const accuracy = this._computeAccuracy(output.x, labels, mask);

    return {
      loss: loss.data.data[0]!,
      accuracy,
    };
  }

  /**
   * Helper: Gather rows from a variable.
   * The result stays connected to `variable`: on backward, each gathered row's
   * gradient is written back to its source row and every other row gets zero.
   */
  private _gatherRows(variable: Variable, indices: number[]): Variable {
    const numFeatures = variable.shape[1]!;
    const gathered = new Float32Array(indices.length * numFeatures);

    for (let i = 0; i < indices.length; i++) {
      const srcIdx = indices[i]!;
      for (let f = 0; f < numFeatures; f++) {
        gathered[i * numFeatures + f] = variable.data.data[srcIdx * numFeatures + f]!;
      }
    }

    return new Variable(new Tensor(gathered, [indices.length, numFeatures]), {
      requiresGrad: variable.requiresGrad,
      gradNode: variable.requiresGrad
        ? {
            inputs: [variable],
            backward: (grad: Tensor) => {
              const full = new Float32Array(variable.size);
              for (let i = 0; i < indices.length; i++) {
                const srcIdx = indices[i]!;
                for (let f = 0; f < numFeatures; f++) {
                  full[srcIdx * numFeatures + f]! += grad.data[i * numFeatures + f]!;
                }
              }
              return [new Tensor(full, variable.shape)];
            },
            name: 'gather_rows',
          }
        : null,
    });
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
   * Zeroes the gradients, runs the model, computes the cross-entropy loss on the
   * masked nodes, and backpropagates: first through the loss to get dLoss/dOutput
   * (zero on unmasked nodes), then through every layer via model.backward(), which
   * leaves dLoss/dParameter in each Variable's `grad`. Does not step the optimizer.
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

    // Forward pass
    const output = model.forward(graph);
    const outputVar = new Variable(output.x, { requiresGrad: true });

    // Loss on training nodes
    const trainIndices = trainMask
      .map((m, i) => (m ? i : -1))
      .filter(i => i >= 0);
    if (trainIndices.length === 0) {
      throw new Error('Trainer: trainMask selects no nodes, so there is nothing to learn from');
    }

    const trainLogits = this._gatherRows(outputVar, trainIndices);
    const trainLabels = trainIndices.map(i => labels[i]!);
    const loss = crossEntropyLoss(trainLogits, trainLabels);

    // Backward through the loss: fills outputVar.grad with dLoss/dOutput
    loss.backward();

    // Backward through the layers: fills each model Variable's grad
    model.backward(outputVar.grad!);

    return { output, loss: loss.data.data[0]! };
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
   * Helper: only cross-entropy is implemented. Other values used to be silently
   * treated as cross-entropy.
   */
  private _assertLossSupported(): void {
    if (this.config.lossFunction !== 'cross_entropy') {
      throw new Error(
        `Trainer: lossFunction '${this.config.lossFunction}' is not implemented; use 'cross_entropy'.`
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
