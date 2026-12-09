/**
 * BrowserGNN by Dr. Lee
 * Transfer Learning API
 *
 * Utilities for transfer learning, fine-tuning, and domain adaptation
 * with graph neural networks.
 */

import { Module } from '../nn/module';
import { Tensor } from '../core/tensor';
import { Linear } from '../nn/linear';
import type { StateDict } from './serialization';

/**
 * Transfer learning configuration
 */
export interface TransferConfig {
  /** Freeze encoder layers during fine-tuning */
  freezeEncoder?: boolean;
  /** Number of encoder layers to freeze (from beginning) */
  freezeLayers?: number;
  /** Pattern to match layers to freeze */
  freezePattern?: string | RegExp;
  /** Learning rate multiplier for frozen layers when unfreezing */
  frozenLrMultiplier?: number;
}

/**
 * Domain adaptation configuration
 */
export interface DomainAdaptationConfig {
  /** Source domain identifier */
  sourceDomain: string;
  /** Target domain identifier */
  targetDomain: string;
  /** Whether to use adversarial domain adaptation */
  adversarial?: boolean;
  /** Domain adaptation loss weight */
  adaptationWeight?: number;
}

/**
 * Fine-tuning result
 */
export interface FineTuneResult {
  /** Number of frozen parameters */
  frozenParams: number;
  /** Number of trainable parameters */
  trainableParams: number;
  /** Names of frozen layers */
  frozenLayers: string[];
  /** Names of trainable layers */
  trainableLayers: string[];
}

/**
 * Prepare a model for transfer learning by freezing specified layers
 *
 * @param model The model to prepare for transfer learning
 * @param config Transfer learning configuration
 * @returns Information about frozen/trainable parameters
 *
 * @example
 * ```typescript
 * const model = new GCNClassifier(...);
 * await loadStateDict(model, pretrainedWeights);
 *
 * const result = prepareForTransfer(model, {
 *   freezeEncoder: true,
 *   freezeLayers: 2  // Freeze first 2 layers
 * });
 *
 * console.log(`Frozen: ${result.frozenParams}, Trainable: ${result.trainableParams}`);
 * ```
 */
export function prepareForTransfer(model: Module, config: TransferConfig = {}): FineTuneResult {
  const {
    freezeEncoder = true,
    freezeLayers,
    freezePattern,
  } = config;

  const frozenLayers: string[] = [];
  const trainableLayers: string[] = [];

  // Get all named parameters before freezing
  const namedParams = model.namedParameters();

  if (freezePattern) {
    // Freeze by pattern
    model.freezeByName(freezePattern);

    for (const [name, param] of namedParams) {
      if (!param.requiresGrad) {
        frozenLayers.push(name);
      } else {
        trainableLayers.push(name);
      }
    }
  } else if (typeof freezeLayers === 'number') {
    // Freeze specific number of layers
    // Find layer patterns (0, 1, 2, etc.)
    const layerNumbers = new Set<number>();
    for (const name of namedParams.keys()) {
      const match = name.match(/^(\d+)\./);
      if (match) {
        layerNumbers.add(parseInt(match[1]!, 10));
      }
    }

    const sortedLayers = Array.from(layerNumbers).sort((a, b) => a - b);
    const layersToFreeze = sortedLayers.slice(0, freezeLayers);

    for (const layerNum of layersToFreeze) {
      model.freezeByName(new RegExp(`^${layerNum}\\.`));
    }

    // Categorize layers
    for (const [name, param] of namedParams) {
      if (!param.requiresGrad) {
        frozenLayers.push(name);
      } else {
        trainableLayers.push(name);
      }
    }
  } else if (freezeEncoder) {
    // Freeze everything except layers matching common classifier patterns
    const classifierPatterns = [
      /classifier/i,
      /head/i,
      /output/i,
      /fc\d*$/i,
      /linear\d*$/i,
    ];

    // First freeze all
    model.freeze();
    frozenLayers.push(...Array.from(namedParams.keys()));

    // Then unfreeze classifier layers
    for (const pattern of classifierPatterns) {
      model.unfreezeByName(pattern);
    }

    // Re-categorize after unfreezing
    frozenLayers.length = 0;
    const updatedParams = model.namedParameters();
    for (const [name, param] of updatedParams) {
      if (!param.requiresGrad) {
        frozenLayers.push(name);
      } else {
        trainableLayers.push(name);
      }
    }
  }

  return {
    frozenParams: model.numParameters() - model.numTrainableParameters(),
    trainableParams: model.numTrainableParameters(),
    frozenLayers,
    trainableLayers,
  };
}

/**
 * Gradually unfreeze layers for progressive fine-tuning
 *
 * @param model The model being fine-tuned
 * @param layerPattern Pattern to match layers to unfreeze
 * @returns Updated parameter counts
 *
 * @example
 * ```typescript
 * // After some epochs, unfreeze more layers
 * if (epoch > 5) {
 *   unfreezeLayer(model, /^1\./);  // Unfreeze layer 1
 * }
 * if (epoch > 10) {
 *   unfreezeLayer(model, /^0\./);  // Unfreeze layer 0
 * }
 * ```
 */
export function unfreezeLayer(model: Module, layerPattern: string | RegExp): FineTuneResult {
  model.unfreezeByName(layerPattern);

  const namedParams = model.namedParameters();
  const frozenLayers: string[] = [];
  const trainableLayers: string[] = [];

  for (const [name, param] of namedParams) {
    if (!param.requiresGrad) {
      frozenLayers.push(name);
    } else {
      trainableLayers.push(name);
    }
  }

  return {
    frozenParams: model.numParameters() - model.numTrainableParameters(),
    trainableParams: model.numTrainableParameters(),
    frozenLayers,
    trainableLayers,
  };
}

/**
 * Replace the classifier head of a model for a new task
 *
 * @param model The pre-trained model
 * @param newHead The new classifier head module
 * @param headName Name of the head attribute in the model (default: 'classifier')
 *
 * @example
 * ```typescript
 * const pretrained = await loadModel('pretrained-gcn');
 *
 * // Replace 7-class classifier with 3-class
 * const newClassifier = new Linear({ inFeatures: 64, outFeatures: 3 });
 * replaceHead(pretrained, newClassifier);
 * ```
 */
export function replaceHead(
  model: Module,
  newHead: Module,
  headName: string = 'classifier'
): void {
  // Access protected _modules map through any cast
  const modelAny = model as unknown as { _modules: Map<string, Module> };

  if (!modelAny._modules.has(headName)) {
    // Try common alternatives
    const alternatives = ['head', 'output', 'fc', 'linear', 'classifier'];
    let found = false;

    for (const alt of alternatives) {
      if (modelAny._modules.has(alt)) {
        modelAny._modules.set(alt, newHead);
        found = true;
        break;
      }
    }

    if (!found) {
      // Add as new module
      modelAny._modules.set(headName, newHead);
    }
  } else {
    modelAny._modules.set(headName, newHead);
  }
}

/**
 * Extract features from a model without the classifier head
 * Useful for feature extraction in transfer learning
 *
 * @param model The model to extract features from
 * @param input Input tensor or graph data
 * @param layerName Name of layer to extract features from (default: last before head)
 * @returns Extracted features tensor
 */
export function extractFeatures(
  model: Module,
  _layerName?: string
): { forward: (input: Tensor) => Tensor } {
  // Create a feature extractor wrapper
  return {
    forward: (_input: Tensor) => {
      // This would require instrumenting the model to capture intermediate outputs
      // For now, return a placeholder that users can customize
      throw new Error(
        'Feature extraction requires model instrumentation. ' +
        'Consider using forward hooks or a custom forward method.'
      );
    }
  };
}

/**
 * Create a feature extraction wrapper that captures intermediate outputs
 */
export class FeatureExtractor {
  private model: Module;
  private capturedFeatures: Map<string, Tensor> = new Map();
  private hooks: Array<() => void> = [];

  constructor(model: Module) {
    this.model = model;
  }

  /**
   * Get the underlying model
   */
  getModel(): Module {
    return this.model;
  }

  /**
   * Get captured features for a layer
   */
  getFeatures(layerName: string): Tensor | undefined {
    return this.capturedFeatures.get(layerName);
  }

  /**
   * Get all captured features
   */
  getAllFeatures(): Map<string, Tensor> {
    return new Map(this.capturedFeatures);
  }

  /**
   * Clear captured features
   */
  clearFeatures(): void {
    this.capturedFeatures.clear();
  }
}

/**
 * Compute feature similarity between source and target domains
 * Useful for domain adaptation analysis
 *
 * @param sourceFeatures Features from source domain [N, D]
 * @param targetFeatures Features from target domain [M, D]
 * @returns Cosine similarity statistics
 */
export function computeDomainSimilarity(
  sourceFeatures: Tensor,
  targetFeatures: Tensor
): {
  meanSimilarity: number;
  minSimilarity: number;
  maxSimilarity: number;
  stdSimilarity: number;
} {
  const numSource = sourceFeatures.shape[0]!;
  const numTarget = targetFeatures.shape[0]!;
  const dim = sourceFeatures.shape[1]!;

  // Compute L2 norms
  const sourceNorms = new Float32Array(numSource);
  const targetNorms = new Float32Array(numTarget);

  for (let i = 0; i < numSource; i++) {
    let norm = 0;
    for (let d = 0; d < dim; d++) {
      const val = sourceFeatures.data[i * dim + d]!;
      norm += val * val;
    }
    sourceNorms[i] = Math.sqrt(norm);
  }

  for (let j = 0; j < numTarget; j++) {
    let norm = 0;
    for (let d = 0; d < dim; d++) {
      const val = targetFeatures.data[j * dim + d]!;
      norm += val * val;
    }
    targetNorms[j] = Math.sqrt(norm);
  }

  // Compute all pairwise cosine similarities
  const similarities: number[] = [];

  for (let i = 0; i < numSource; i++) {
    for (let j = 0; j < numTarget; j++) {
      let dot = 0;
      for (let d = 0; d < dim; d++) {
        dot += sourceFeatures.data[i * dim + d]! * targetFeatures.data[j * dim + d]!;
      }

      const normProd = sourceNorms[i]! * targetNorms[j]!;
      if (normProd > 1e-8) {
        similarities.push(dot / normProd);
      }
    }
  }

  if (similarities.length === 0) {
    return { meanSimilarity: 0, minSimilarity: 0, maxSimilarity: 0, stdSimilarity: 0 };
  }

  // Compute statistics
  let sum = 0;
  let min = Infinity;
  let max = -Infinity;

  for (const sim of similarities) {
    sum += sim;
    min = Math.min(min, sim);
    max = Math.max(max, sim);
  }

  const mean = sum / similarities.length;

  let variance = 0;
  for (const sim of similarities) {
    variance += (sim - mean) * (sim - mean);
  }
  variance /= similarities.length;

  return {
    meanSimilarity: mean,
    minSimilarity: min,
    maxSimilarity: max,
    stdSimilarity: Math.sqrt(variance),
  };
}

/**
 * Maximum Mean Discrepancy (MMD) for domain adaptation
 * Measures distribution difference between source and target features
 *
 * @param sourceFeatures Features from source domain [N, D]
 * @param targetFeatures Features from target domain [M, D]
 * @param kernel Kernel type ('rbf' or 'linear')
 * @param gamma RBF kernel bandwidth (default: 1.0)
 * @returns MMD value (lower means more similar distributions)
 */
export function computeMMD(
  sourceFeatures: Tensor,
  targetFeatures: Tensor,
  kernel: 'rbf' | 'linear' = 'rbf',
  gamma: number = 1.0
): number {
  const numSource = sourceFeatures.shape[0]!;
  const numTarget = targetFeatures.shape[0]!;
  const dim = sourceFeatures.shape[1]!;

  // Kernel function
  const kernelFn = kernel === 'rbf'
    ? (x: Float32Array, xOffset: number, y: Float32Array, yOffset: number) => {
        let sqDist = 0;
        for (let d = 0; d < dim; d++) {
          const diff = x[xOffset + d]! - y[yOffset + d]!;
          sqDist += diff * diff;
        }
        return Math.exp(-gamma * sqDist);
      }
    : (x: Float32Array, xOffset: number, y: Float32Array, yOffset: number) => {
        let dot = 0;
        for (let d = 0; d < dim; d++) {
          dot += x[xOffset + d]! * y[yOffset + d]!;
        }
        return dot;
      };

  // K(Xs, Xs)
  let kss = 0;
  for (let i = 0; i < numSource; i++) {
    for (let j = 0; j < numSource; j++) {
      if (i !== j) {
        kss += kernelFn(sourceFeatures.data, i * dim, sourceFeatures.data, j * dim);
      }
    }
  }
  kss /= Math.max(1, numSource * (numSource - 1));

  // K(Xt, Xt)
  let ktt = 0;
  for (let i = 0; i < numTarget; i++) {
    for (let j = 0; j < numTarget; j++) {
      if (i !== j) {
        ktt += kernelFn(targetFeatures.data, i * dim, targetFeatures.data, j * dim);
      }
    }
  }
  ktt /= Math.max(1, numTarget * (numTarget - 1));

  // K(Xs, Xt)
  let kst = 0;
  for (let i = 0; i < numSource; i++) {
    for (let j = 0; j < numTarget; j++) {
      kst += kernelFn(sourceFeatures.data, i * dim, targetFeatures.data, j * dim);
    }
  }
  kst /= Math.max(1, numSource * numTarget);

  // MMD^2 = K(Xs, Xs) + K(Xt, Xt) - 2 * K(Xs, Xt)
  return Math.max(0, kss + ktt - 2 * kst);
}

/**
 * Adapter layer for parameter-efficient fine-tuning
 * Implements a simple bottleneck adapter
 */
export class Adapter extends Module {
  private downProject: Linear;
  private upProject: Linear;
  private scale: number;

  constructor(config: {
    inputDim: number;
    bottleneckDim?: number;
    scale?: number;
  }) {
    super();

    const { inputDim, bottleneckDim = Math.floor(inputDim / 4), scale = 0.1 } = config;

    this.downProject = new Linear({ inFeatures: inputDim, outFeatures: bottleneckDim });
    this.upProject = new Linear({ inFeatures: bottleneckDim, outFeatures: inputDim });
    this.scale = scale;

    this.registerModule('down', this.downProject);
    this.registerModule('up', this.upProject);
  }

  forward(input: Tensor): Tensor {
    // Residual connection with scaled adapter output
    const down = this.downProject.forward(input);
    const downRelu = down.relu();
    const up = this.upProject.forward(downRelu);

    // Scale and add residual - multiply each element by the scale
    const scaleData = new Float32Array(up.size).fill(this.scale);
    const scaleTensor = new Tensor(scaleData, up.shape);
    const scaled = up.mul(scaleTensor);
    return input.add(scaled);
  }
}

/**
 * Load weights from a state dict with flexible name matching
 * Useful when loading pre-trained weights that may have different naming conventions
 *
 * @param model Target model
 * @param stateDict Pre-trained state dict
 * @param strict If true, all parameters must match (default: false)
 * @returns List of matched and unmatched parameters
 */
export function loadPretrainedWeights(
  model: Module,
  stateDict: StateDict,
  options: {
    strict?: boolean;
    nameMapping?: Record<string, string>;
  } = {}
): {
  matched: string[];
  unmatchedModel: string[];
  unmatchedSource: string[];
} {
  const { strict = false, nameMapping = {} } = options;

  const modelParams = model.namedParameters();
  const matched: string[] = [];
  const unmatchedModel: string[] = [];
  const unmatchedSource = new Set(stateDict.keys());

  for (const [name, param] of modelParams) {
    // Try direct name match
    let sourceName = nameMapping[name] || name;

    if (!stateDict.has(sourceName)) {
      // Try common transformations
      const transforms = [
        (n: string) => n.replace(/^module\./, ''),  // Remove DataParallel wrapper
        (n: string) => n.replace(/\./g, '_'),       // Dots to underscores
        (n: string) => n.replace(/_/g, '.'),        // Underscores to dots
        (n: string) => `module.${n}`,              // Add DataParallel wrapper
      ];

      for (const transform of transforms) {
        const transformed = transform(sourceName);
        if (stateDict.has(transformed)) {
          sourceName = transformed;
          break;
        }
      }
    }

    if (stateDict.has(sourceName)) {
      const sourceEntry = stateDict.get(sourceName);
      if (sourceEntry && sourceEntry.tensor) {
        const sourceTensor = sourceEntry.tensor;
        // Verify shape compatibility
        const shapeMatch = param.tensor.shape.every(
          (d, i) => d === sourceTensor.shape[i]
        );

        if (shapeMatch) {
          // Copy weights
          param.tensor.data.set(new Float32Array(sourceTensor.data));
          matched.push(name);
          unmatchedSource.delete(sourceName);
        } else if (strict) {
          throw new Error(
            `Shape mismatch for ${name}: model has [${param.tensor.shape}], ` +
            `source has [${sourceTensor.shape}]`
          );
        } else {
          unmatchedModel.push(name);
        }
      }
    } else {
      unmatchedModel.push(name);
    }
  }

  if (strict && (unmatchedModel.length > 0 || unmatchedSource.size > 0)) {
    throw new Error(
      `Strict mode: ${unmatchedModel.length} model params and ` +
      `${unmatchedSource.size} source params unmatched`
    );
  }

  return {
    matched,
    unmatchedModel,
    unmatchedSource: Array.from(unmatchedSource),
  };
}
