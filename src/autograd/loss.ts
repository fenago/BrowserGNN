/**
 * BrowserGNN by Dr. Lee
 * Loss Functions for Training
 */

import { Tensor } from '../core/tensor';
import { Variable } from './variable';

/**
 * Cross-Entropy Loss
 *
 * For classification tasks. Combines log-softmax and NLL loss.
 * loss = -sum(target * log(softmax(input)))
 */
export function crossEntropyLoss(
  input: Variable,
  target: Uint32Array | number[],
  options: { reduction?: 'mean' | 'sum' | 'none' } = {}
): Variable {
  const reduction = options.reduction ?? 'mean';
  const [batchSize, numClasses] = input.shape.length === 2
    ? input.shape as [number, number]
    : [1, input.shape[0]!];

  // Compute log-softmax for numerical stability
  const logProbs = input.logSoftmax();

  // Gather the log probabilities of the target classes
  const lossData = new Float32Array(batchSize);
  for (let i = 0; i < batchSize; i++) {
    const targetClass = target[i]!;
    lossData[i] = -logProbs.data.data[i * numClasses + targetClass]!;
  }

  // Create loss variable with gradient tracking
  let lossValue: number;
  if (reduction === 'mean') {
    lossValue = lossData.reduce((a, b) => a + b, 0) / batchSize;
  } else if (reduction === 'sum') {
    lossValue = lossData.reduce((a, b) => a + b, 0);
  } else {
    // Return unreduced loss
    const lossTensor = new Tensor(lossData, [batchSize]);
    return new Variable(lossTensor, {
      requiresGrad: input.requiresGrad,
      gradNode: input.requiresGrad
        ? {
            inputs: [logProbs],
            backward: (grad: Tensor) => {
              const gradData = new Float32Array(input.size);
              const softmax = new Float32Array(input.size);

              // Compute softmax from log-softmax
              for (let i = 0; i < input.size; i++) {
                softmax[i] = Math.exp(logProbs.data.data[i]!);
              }

              // Gradient: softmax - one_hot(target)
              for (let i = 0; i < batchSize; i++) {
                for (let j = 0; j < numClasses; j++) {
                  const idx = i * numClasses + j;
                  gradData[idx] = grad.data[i]! * softmax[idx]!;
                  if (j === target[i]) {
                    gradData[idx] -= grad.data[i]!;
                  }
                }
              }

              return [new Tensor(gradData, input.shape)];
            },
            name: 'cross_entropy_none',
          }
        : null,
    });
  }

  const lossTensor = new Tensor(new Float32Array([lossValue]), [1]);

  return new Variable(lossTensor, {
    requiresGrad: input.requiresGrad,
    gradNode: input.requiresGrad
      ? {
          inputs: [logProbs],
          backward: (_grad: Tensor) => {
            const gradData = new Float32Array(input.size);
            const softmax = new Float32Array(input.size);

            // Compute softmax from log-softmax
            for (let i = 0; i < input.size; i++) {
              softmax[i] = Math.exp(logProbs.data.data[i]!);
            }

            // Gradient: (softmax - one_hot(target)) / batch_size (for mean)
            const scale = reduction === 'mean' ? 1 / batchSize : 1;
            for (let i = 0; i < batchSize; i++) {
              for (let j = 0; j < numClasses; j++) {
                const idx = i * numClasses + j;
                gradData[idx] = scale * softmax[idx]!;
                if (j === target[i]) {
                  gradData[idx] -= scale;
                }
              }
            }

            return [new Tensor(gradData, input.shape)];
          },
          name: 'cross_entropy',
        }
      : null,
  });
}

/**
 * Mean Squared Error Loss
 *
 * For regression tasks.
 * loss = mean((input - target)^2)
 */
export function mseLoss(
  input: Variable,
  target: Variable,
  options: { reduction?: 'mean' | 'sum' | 'none' } = {}
): Variable {
  const reduction = options.reduction ?? 'mean';

  // Compute squared differences
  const diff = input.sub(target);
  const squared = diff.mul(diff);

  if (reduction === 'mean') {
    return squared.mean();
  } else if (reduction === 'sum') {
    return squared.sum();
  } else {
    return squared;
  }
}

/**
 * Binary Cross-Entropy Loss
 *
 * For binary classification with sigmoid output.
 * loss = -mean(target * log(input) + (1 - target) * log(1 - input))
 */
export function binaryCrossEntropyLoss(
  input: Variable,
  target: Variable,
  options: { reduction?: 'mean' | 'sum' | 'none'; eps?: number } = {}
): Variable {
  const reduction = options.reduction ?? 'mean';
  const eps = options.eps ?? 1e-7;

  // Clamp input for numerical stability
  const clampedData = new Float32Array(input.size);
  for (let i = 0; i < input.size; i++) {
    clampedData[i] = Math.max(eps, Math.min(1 - eps, input.data.data[i]!));
  }
  const clamped = new Tensor(clampedData, input.shape);

  // Compute BCE: -target * log(input) - (1 - target) * log(1 - input)
  const lossData = new Float32Array(input.size);
  for (let i = 0; i < input.size; i++) {
    const p = clampedData[i]!;
    const t = target.data.data[i]!;
    lossData[i] = -t * Math.log(p) - (1 - t) * Math.log(1 - p);
  }

  let lossValue: number;
  if (reduction === 'mean') {
    lossValue = lossData.reduce((a, b) => a + b, 0) / input.size;
  } else if (reduction === 'sum') {
    lossValue = lossData.reduce((a, b) => a + b, 0);
  } else {
    return new Variable(new Tensor(lossData, input.shape), {
      requiresGrad: input.requiresGrad,
      gradNode: input.requiresGrad
        ? {
            inputs: [input],
            backward: (grad: Tensor) => {
              const gradData = new Float32Array(input.size);
              for (let i = 0; i < input.size; i++) {
                const p = clampedData[i]!;
                const t = target.data.data[i]!;
                gradData[i] = grad.data[i]! * (-t / p + (1 - t) / (1 - p));
              }
              return [new Tensor(gradData, input.shape)];
            },
            name: 'bce_none',
          }
        : null,
    });
  }

  const lossTensor = new Tensor(new Float32Array([lossValue]), [1]);
  const scale = reduction === 'mean' ? 1 / input.size : 1;

  return new Variable(lossTensor, {
    requiresGrad: input.requiresGrad,
    gradNode: input.requiresGrad
      ? {
          inputs: [input],
          backward: (_grad: Tensor) => {
            const gradData = new Float32Array(input.size);
            for (let i = 0; i < input.size; i++) {
              const p = clampedData[i]!;
              const t = target.data.data[i]!;
              gradData[i] = scale * (-t / p + (1 - t) / (1 - p));
            }
            return [new Tensor(gradData, input.shape)];
          },
          name: 'bce',
        }
      : null,
  });
}

/**
 * Negative Log Likelihood Loss
 *
 * Use after log_softmax for classification.
 */
export function nllLoss(
  input: Variable,
  target: Uint32Array | number[],
  options: { reduction?: 'mean' | 'sum' | 'none' } = {}
): Variable {
  const reduction = options.reduction ?? 'mean';
  const [batchSize, numClasses] = input.shape.length === 2
    ? input.shape as [number, number]
    : [1, input.shape[0]!];

  // Gather the log probabilities of the target classes
  const lossData = new Float32Array(batchSize);
  for (let i = 0; i < batchSize; i++) {
    const targetClass = target[i]!;
    lossData[i] = -input.data.data[i * numClasses + targetClass]!;
  }

  let lossValue: number;
  if (reduction === 'mean') {
    lossValue = lossData.reduce((a, b) => a + b, 0) / batchSize;
  } else if (reduction === 'sum') {
    lossValue = lossData.reduce((a, b) => a + b, 0);
  } else {
    return new Variable(new Tensor(lossData, [batchSize]), {
      requiresGrad: input.requiresGrad,
      gradNode: input.requiresGrad
        ? {
            inputs: [input],
            backward: (grad: Tensor) => {
              const gradData = new Float32Array(input.size);
              for (let i = 0; i < batchSize; i++) {
                const targetClass = target[i]!;
                gradData[i * numClasses + targetClass] = -grad.data[i]!;
              }
              return [new Tensor(gradData, input.shape)];
            },
            name: 'nll_none',
          }
        : null,
    });
  }

  const lossTensor = new Tensor(new Float32Array([lossValue]), [1]);
  const scale = reduction === 'mean' ? 1 / batchSize : 1;

  return new Variable(lossTensor, {
    requiresGrad: input.requiresGrad,
    gradNode: input.requiresGrad
      ? {
          inputs: [input],
          backward: (_grad: Tensor) => {
            const gradData = new Float32Array(input.size);
            for (let i = 0; i < batchSize; i++) {
              const targetClass = target[i]!;
              gradData[i * numClasses + targetClass] = -scale;
            }
            return [new Tensor(gradData, input.shape)];
          },
          name: 'nll',
        }
      : null,
  });
}

/**
 * L1 Loss (Mean Absolute Error)
 */
export function l1Loss(
  input: Variable,
  target: Variable,
  options: { reduction?: 'mean' | 'sum' | 'none' } = {}
): Variable {
  const reduction = options.reduction ?? 'mean';

  const diffData = new Float32Array(input.size);
  const absData = new Float32Array(input.size);
  for (let i = 0; i < input.size; i++) {
    diffData[i] = input.data.data[i]! - target.data.data[i]!;
    absData[i] = Math.abs(diffData[i]!);
  }

  let lossValue: number;
  if (reduction === 'mean') {
    lossValue = absData.reduce((a, b) => a + b, 0) / input.size;
  } else if (reduction === 'sum') {
    lossValue = absData.reduce((a, b) => a + b, 0);
  } else {
    return new Variable(new Tensor(absData, input.shape), {
      requiresGrad: input.requiresGrad,
      gradNode: input.requiresGrad
        ? {
            inputs: [input],
            backward: (grad: Tensor) => {
              const gradData = new Float32Array(input.size);
              for (let i = 0; i < input.size; i++) {
                gradData[i] = grad.data[i]! * Math.sign(diffData[i]!);
              }
              return [new Tensor(gradData, input.shape)];
            },
            name: 'l1_none',
          }
        : null,
    });
  }

  const lossTensor = new Tensor(new Float32Array([lossValue]), [1]);
  const scale = reduction === 'mean' ? 1 / input.size : 1;

  return new Variable(lossTensor, {
    requiresGrad: input.requiresGrad,
    gradNode: input.requiresGrad
      ? {
          inputs: [input],
          backward: (_grad: Tensor) => {
            const gradData = new Float32Array(input.size);
            for (let i = 0; i < input.size; i++) {
              gradData[i] = scale * Math.sign(diffData[i]!);
            }
            return [new Tensor(gradData, input.shape)];
          },
          name: 'l1',
        }
      : null,
  });
}

/**
 * Smooth L1 Loss (Huber Loss)
 *
 * Less sensitive to outliers than MSE.
 */
export function smoothL1Loss(
  input: Variable,
  target: Variable,
  options: { reduction?: 'mean' | 'sum' | 'none'; beta?: number } = {}
): Variable {
  const reduction = options.reduction ?? 'mean';
  const beta = options.beta ?? 1.0;

  const lossData = new Float32Array(input.size);
  const diffData = new Float32Array(input.size);

  for (let i = 0; i < input.size; i++) {
    const diff = input.data.data[i]! - target.data.data[i]!;
    diffData[i] = diff;
    const absDiff = Math.abs(diff);
    if (absDiff < beta) {
      lossData[i] = 0.5 * diff * diff / beta;
    } else {
      lossData[i] = absDiff - 0.5 * beta;
    }
  }

  let lossValue: number;
  if (reduction === 'mean') {
    lossValue = lossData.reduce((a, b) => a + b, 0) / input.size;
  } else if (reduction === 'sum') {
    lossValue = lossData.reduce((a, b) => a + b, 0);
  } else {
    return new Variable(new Tensor(lossData, input.shape), {
      requiresGrad: input.requiresGrad,
      gradNode: input.requiresGrad
        ? {
            inputs: [input],
            backward: (grad: Tensor) => {
              const gradData = new Float32Array(input.size);
              for (let i = 0; i < input.size; i++) {
                const diff = diffData[i]!;
                const absDiff = Math.abs(diff);
                if (absDiff < beta) {
                  gradData[i] = grad.data[i]! * diff / beta;
                } else {
                  gradData[i] = grad.data[i]! * Math.sign(diff);
                }
              }
              return [new Tensor(gradData, input.shape)];
            },
            name: 'smooth_l1_none',
          }
        : null,
    });
  }

  const lossTensor = new Tensor(new Float32Array([lossValue]), [1]);
  const scale = reduction === 'mean' ? 1 / input.size : 1;

  return new Variable(lossTensor, {
    requiresGrad: input.requiresGrad,
    gradNode: input.requiresGrad
      ? {
          inputs: [input],
          backward: (_grad: Tensor) => {
            const gradData = new Float32Array(input.size);
            for (let i = 0; i < input.size; i++) {
              const diff = diffData[i]!;
              const absDiff = Math.abs(diff);
              if (absDiff < beta) {
                gradData[i] = scale * diff / beta;
              } else {
                gradData[i] = scale * Math.sign(diff);
              }
            }
            return [new Tensor(gradData, input.shape)];
          },
          name: 'smooth_l1',
        }
      : null,
  });
}

/**
 * Contrastive Loss
 *
 * For self-supervised learning and similarity learning tasks.
 * Pulls similar pairs together and pushes dissimilar pairs apart.
 *
 * L = (1-y) * 0.5 * d^2 + y * 0.5 * max(margin - d, 0)^2
 *
 * where:
 * - y = 0 for similar pairs (positive), 1 for dissimilar pairs (negative)
 * - d = Euclidean distance between embeddings
 * - margin = minimum distance for dissimilar pairs
 *
 * @param anchor First embedding [batchSize, embeddingDim]
 * @param other Second embedding [batchSize, embeddingDim]
 * @param labels 0 for similar pairs, 1 for dissimilar pairs [batchSize]
 * @param options.margin Margin for dissimilar pairs (default: 1.0)
 * @param options.reduction 'mean' | 'sum' | 'none' (default: 'mean')
 */
export function contrastiveLoss(
  anchor: Variable,
  other: Variable,
  labels: Uint8Array | number[],
  options: { margin?: number; reduction?: 'mean' | 'sum' | 'none' } = {}
): Variable {
  const margin = options.margin ?? 1.0;
  const reduction = options.reduction ?? 'mean';

  // Validate shapes
  if (anchor.shape.length !== 2 || other.shape.length !== 2) {
    throw new Error('Contrastive loss expects 2D inputs [batchSize, embeddingDim]');
  }

  const batchSize = anchor.shape[0]!;
  const embeddingDim = anchor.shape[1]!;

  if (other.shape[0] !== batchSize || other.shape[1] !== embeddingDim) {
    throw new Error('Anchor and other must have the same shape');
  }

  if (labels.length !== batchSize) {
    throw new Error('Labels length must match batch size');
  }

  // Compute Euclidean distances for each pair
  const distances = new Float32Array(batchSize);
  const lossData = new Float32Array(batchSize);

  for (let i = 0; i < batchSize; i++) {
    let sumSq = 0;
    for (let j = 0; j < embeddingDim; j++) {
      const diff = anchor.data.data[i * embeddingDim + j]! - other.data.data[i * embeddingDim + j]!;
      sumSq += diff * diff;
    }
    distances[i] = Math.sqrt(sumSq + 1e-8); // Small epsilon for numerical stability

    const y = labels[i]!;
    const d = distances[i]!;

    if (y === 0) {
      // Similar pair: minimize distance
      lossData[i] = 0.5 * d * d;
    } else {
      // Dissimilar pair: push apart (up to margin)
      const marginDiff = Math.max(margin - d, 0);
      lossData[i] = 0.5 * marginDiff * marginDiff;
    }
  }

  let lossValue: number;
  if (reduction === 'mean') {
    lossValue = lossData.reduce((a, b) => a + b, 0) / batchSize;
  } else if (reduction === 'sum') {
    lossValue = lossData.reduce((a, b) => a + b, 0);
  } else {
    // No reduction - return per-sample losses
    return new Variable(new Tensor(lossData, [batchSize]), {
      requiresGrad: anchor.requiresGrad || other.requiresGrad,
      gradNode: (anchor.requiresGrad || other.requiresGrad)
        ? {
            inputs: [anchor, other],
            backward: (grad: Tensor) => {
              const anchorGrad = new Float32Array(batchSize * embeddingDim);
              const otherGrad = new Float32Array(batchSize * embeddingDim);

              for (let i = 0; i < batchSize; i++) {
                const y = labels[i]!;
                const d = distances[i]!;
                const g = grad.data[i]!;

                for (let j = 0; j < embeddingDim; j++) {
                  const idx = i * embeddingDim + j;
                  const diff = anchor.data.data[idx]! - other.data.data[idx]!;

                  if (y === 0) {
                    // Similar pair: gradient = diff
                    anchorGrad[idx] = g * diff;
                    otherGrad[idx] = -g * diff;
                  } else {
                    // Dissimilar pair: gradient only if d < margin
                    if (d < margin && d > 1e-8) {
                      const scale = -(margin - d) / d;
                      anchorGrad[idx] = g * scale * diff;
                      otherGrad[idx] = -g * scale * diff;
                    }
                  }
                }
              }

              return [
                new Tensor(anchorGrad, anchor.shape),
                new Tensor(otherGrad, other.shape),
              ];
            },
            name: 'contrastive_none',
          }
        : null,
    });
  }

  const lossTensor = new Tensor(new Float32Array([lossValue]), [1]);
  const scale = reduction === 'mean' ? 1 / batchSize : 1;

  return new Variable(lossTensor, {
    requiresGrad: anchor.requiresGrad || other.requiresGrad,
    gradNode: (anchor.requiresGrad || other.requiresGrad)
      ? {
          inputs: [anchor, other],
          backward: (_grad: Tensor) => {
            const anchorGrad = new Float32Array(batchSize * embeddingDim);
            const otherGrad = new Float32Array(batchSize * embeddingDim);

            for (let i = 0; i < batchSize; i++) {
              const y = labels[i]!;
              const d = distances[i]!;

              for (let j = 0; j < embeddingDim; j++) {
                const idx = i * embeddingDim + j;
                const diff = anchor.data.data[idx]! - other.data.data[idx]!;

                if (y === 0) {
                  // Similar pair: gradient = scale * diff
                  anchorGrad[idx] = scale * diff;
                  otherGrad[idx] = -scale * diff;
                } else {
                  // Dissimilar pair: gradient only if d < margin
                  if (d < margin && d > 1e-8) {
                    const gradScale = -scale * (margin - d) / d;
                    anchorGrad[idx] = gradScale * diff;
                    otherGrad[idx] = -gradScale * diff;
                  }
                }
              }
            }

            return [
              new Tensor(anchorGrad, anchor.shape),
              new Tensor(otherGrad, other.shape),
            ];
          },
          name: 'contrastive',
        }
      : null,
  });
}

/**
 * Triplet Margin Loss
 *
 * For metric learning with triplets (anchor, positive, negative).
 * L = max(d(anchor, positive) - d(anchor, negative) + margin, 0)
 *
 * @param anchor Anchor embedding [batchSize, embeddingDim]
 * @param positive Positive embedding [batchSize, embeddingDim]
 * @param negative Negative embedding [batchSize, embeddingDim]
 * @param options.margin Margin value (default: 1.0)
 * @param options.p Distance norm (1 or 2, default: 2)
 * @param options.reduction 'mean' | 'sum' | 'none' (default: 'mean')
 */
export function tripletMarginLoss(
  anchor: Variable,
  positive: Variable,
  negative: Variable,
  options: { margin?: number; p?: 1 | 2; reduction?: 'mean' | 'sum' | 'none' } = {}
): Variable {
  const margin = options.margin ?? 1.0;
  const p = options.p ?? 2;
  const reduction = options.reduction ?? 'mean';

  if (anchor.shape.length !== 2) {
    throw new Error('Triplet loss expects 2D inputs [batchSize, embeddingDim]');
  }

  const batchSize = anchor.shape[0]!;
  const embeddingDim = anchor.shape[1]!;

  // Compute distances
  const dPos = new Float32Array(batchSize);
  const dNeg = new Float32Array(batchSize);
  const lossData = new Float32Array(batchSize);

  for (let i = 0; i < batchSize; i++) {
    let sumPos = 0;
    let sumNeg = 0;

    for (let j = 0; j < embeddingDim; j++) {
      const idx = i * embeddingDim + j;
      const diffPos = anchor.data.data[idx]! - positive.data.data[idx]!;
      const diffNeg = anchor.data.data[idx]! - negative.data.data[idx]!;

      if (p === 1) {
        sumPos += Math.abs(diffPos);
        sumNeg += Math.abs(diffNeg);
      } else {
        sumPos += diffPos * diffPos;
        sumNeg += diffNeg * diffNeg;
      }
    }

    dPos[i] = p === 1 ? sumPos : Math.sqrt(sumPos + 1e-8);
    dNeg[i] = p === 1 ? sumNeg : Math.sqrt(sumNeg + 1e-8);
    lossData[i] = Math.max(dPos[i]! - dNeg[i]! + margin, 0);
  }

  let lossValue: number;
  if (reduction === 'mean') {
    lossValue = lossData.reduce((a, b) => a + b, 0) / batchSize;
  } else if (reduction === 'sum') {
    lossValue = lossData.reduce((a, b) => a + b, 0);
  } else {
    return new Variable(new Tensor(lossData, [batchSize]), {
      requiresGrad: anchor.requiresGrad || positive.requiresGrad || negative.requiresGrad,
      gradNode: (anchor.requiresGrad || positive.requiresGrad || negative.requiresGrad)
        ? {
            inputs: [anchor, positive, negative],
            backward: (grad: Tensor) => {
              const anchorGrad = new Float32Array(batchSize * embeddingDim);
              const positiveGrad = new Float32Array(batchSize * embeddingDim);
              const negativeGrad = new Float32Array(batchSize * embeddingDim);

              for (let i = 0; i < batchSize; i++) {
                // Only compute gradient if loss > 0 (margin not satisfied)
                if (lossData[i]! <= 0) continue;

                const g = grad.data[i]!;

                for (let j = 0; j < embeddingDim; j++) {
                  const idx = i * embeddingDim + j;
                  const diffPos = anchor.data.data[idx]! - positive.data.data[idx]!;
                  const diffNeg = anchor.data.data[idx]! - negative.data.data[idx]!;

                  let gradPos: number;
                  let gradNeg: number;

                  if (p === 1) {
                    gradPos = Math.sign(diffPos);
                    gradNeg = -Math.sign(diffNeg);
                  } else {
                    gradPos = dPos[i]! > 1e-8 ? diffPos / dPos[i]! : 0;
                    gradNeg = dNeg[i]! > 1e-8 ? -diffNeg / dNeg[i]! : 0;
                  }

                  anchorGrad[idx] = g * (gradPos + gradNeg);
                  positiveGrad[idx] = -g * gradPos;
                  negativeGrad[idx] = -g * gradNeg;
                }
              }

              return [
                new Tensor(anchorGrad, anchor.shape),
                new Tensor(positiveGrad, positive.shape),
                new Tensor(negativeGrad, negative.shape),
              ];
            },
            name: 'triplet_none',
          }
        : null,
    });
  }

  const lossTensor = new Tensor(new Float32Array([lossValue]), [1]);
  const scale = reduction === 'mean' ? 1 / batchSize : 1;

  return new Variable(lossTensor, {
    requiresGrad: anchor.requiresGrad || positive.requiresGrad || negative.requiresGrad,
    gradNode: (anchor.requiresGrad || positive.requiresGrad || negative.requiresGrad)
      ? {
          inputs: [anchor, positive, negative],
          backward: (_grad: Tensor) => {
            const anchorGrad = new Float32Array(batchSize * embeddingDim);
            const positiveGrad = new Float32Array(batchSize * embeddingDim);
            const negativeGrad = new Float32Array(batchSize * embeddingDim);

            for (let i = 0; i < batchSize; i++) {
              if (lossData[i]! <= 0) continue;

              for (let j = 0; j < embeddingDim; j++) {
                const idx = i * embeddingDim + j;
                const diffPos = anchor.data.data[idx]! - positive.data.data[idx]!;
                const diffNeg = anchor.data.data[idx]! - negative.data.data[idx]!;

                let gradPos: number;
                let gradNeg: number;

                if (p === 1) {
                  gradPos = Math.sign(diffPos);
                  gradNeg = -Math.sign(diffNeg);
                } else {
                  gradPos = dPos[i]! > 1e-8 ? diffPos / dPos[i]! : 0;
                  gradNeg = dNeg[i]! > 1e-8 ? -diffNeg / dNeg[i]! : 0;
                }

                anchorGrad[idx] = scale * (gradPos + gradNeg);
                positiveGrad[idx] = -scale * gradPos;
                negativeGrad[idx] = -scale * gradNeg;
              }
            }

            return [
              new Tensor(anchorGrad, anchor.shape),
              new Tensor(positiveGrad, positive.shape),
              new Tensor(negativeGrad, negative.shape),
            ];
          },
          name: 'triplet',
        }
      : null,
  });
}

/**
 * InfoNCE Loss (Noise Contrastive Estimation)
 *
 * Used in self-supervised learning (SimCLR, MoCo, etc.)
 * L = -log(exp(sim(anchor, positive)/τ) / Σ exp(sim(anchor, negative_i)/τ))
 *
 * @param anchor Anchor embedding [batchSize, embeddingDim]
 * @param positive Positive embedding [batchSize, embeddingDim]
 * @param negatives Negative embeddings [numNegatives, embeddingDim] or [batchSize, numNegatives, embeddingDim]
 * @param options.temperature Temperature scaling (default: 0.07)
 * @param options.reduction 'mean' | 'sum' | 'none' (default: 'mean')
 */
export function infoNCELoss(
  anchor: Variable,
  positive: Variable,
  negatives: Variable,
  options: { temperature?: number; reduction?: 'mean' | 'sum' | 'none' } = {}
): Variable {
  const temperature = options.temperature ?? 0.07;
  const reduction = options.reduction ?? 'mean';

  if (anchor.shape.length !== 2) {
    throw new Error('InfoNCE loss expects 2D anchor [batchSize, embeddingDim]');
  }

  const batchSize = anchor.shape[0]!;
  const embeddingDim = anchor.shape[1]!;

  // Normalize embeddings (cosine similarity)
  const anchorNorm = normalizeEmbeddings(anchor.data.data, batchSize, embeddingDim);
  const positiveNorm = normalizeEmbeddings(positive.data.data, batchSize, embeddingDim);

  // Handle negatives - can be [numNegatives, embeddingDim] or [batchSize, numNegatives, embeddingDim]
  let numNegatives: number;
  let negativesNorm: Float32Array;
  let sharedNegatives: boolean;

  if (negatives.shape.length === 2) {
    // Shared negatives across batch
    numNegatives = negatives.shape[0]!;
    negativesNorm = normalizeEmbeddings(negatives.data.data, numNegatives, embeddingDim);
    sharedNegatives = true;
  } else if (negatives.shape.length === 3) {
    // Per-sample negatives
    numNegatives = negatives.shape[1]!;
    negativesNorm = new Float32Array(batchSize * numNegatives * embeddingDim);
    for (let b = 0; b < batchSize; b++) {
      const start = b * numNegatives * embeddingDim;
      const slice = negatives.data.data.slice(start, start + numNegatives * embeddingDim);
      const normalized = normalizeEmbeddings(slice, numNegatives, embeddingDim);
      negativesNorm.set(normalized, start);
    }
    sharedNegatives = false;
  } else {
    throw new Error('Negatives must be 2D or 3D tensor');
  }

  const lossData = new Float32Array(batchSize);
  const positiveSims = new Float32Array(batchSize);
  const negativeSims = new Float32Array(batchSize * numNegatives);
  const softmaxDenoms = new Float32Array(batchSize);

  for (let i = 0; i < batchSize; i++) {
    // Compute positive similarity
    let posSim = 0;
    for (let j = 0; j < embeddingDim; j++) {
      posSim += anchorNorm[i * embeddingDim + j]! * positiveNorm[i * embeddingDim + j]!;
    }
    positiveSims[i] = posSim / temperature;

    // Compute negative similarities
    let maxSim = positiveSims[i]!;
    for (let k = 0; k < numNegatives; k++) {
      let negSim = 0;
      const negOffset = sharedNegatives ? k * embeddingDim : (i * numNegatives + k) * embeddingDim;
      for (let j = 0; j < embeddingDim; j++) {
        negSim += anchorNorm[i * embeddingDim + j]! * negativesNorm[negOffset + j]!;
      }
      negativeSims[i * numNegatives + k] = negSim / temperature;
      maxSim = Math.max(maxSim, negativeSims[i * numNegatives + k]!);
    }

    // Compute log-sum-exp for numerical stability
    let sumExp = Math.exp(positiveSims[i]! - maxSim);
    for (let k = 0; k < numNegatives; k++) {
      sumExp += Math.exp(negativeSims[i * numNegatives + k]! - maxSim);
    }
    softmaxDenoms[i] = sumExp;

    // Loss = -log(exp(pos_sim) / sum_exp) = -pos_sim + log(sum_exp) + maxSim
    lossData[i] = -positiveSims[i]! + Math.log(sumExp) + maxSim;
  }

  const needsGrad = anchor.requiresGrad || positive.requiresGrad || negatives.requiresGrad;

  // Backward pass shared by all three reductions. `weight(i)` is dTotal/dLoss_i.
  //
  // The loss is a function of the unit vectors â = a/|a|, p̂, n̂. With q the softmax over
  // [positive, negatives] for sample i:
  //   dL_i/dâ_i = ((q_pos - 1) p̂_i + Σ_k q_k n̂_k) / τ
  //   dL_i/dp̂_i = (q_pos - 1) â_i / τ
  //   dL_i/dn̂_k = q_k â_i / τ
  // and each is then taken through the normalization v -> v/|v|, whose Jacobian is
  // (I - v̂ v̂ᵀ)/|v|. Leaving that step out gives the gradient for the unit vectors, not
  // for the inputs.
  const backwardWith = (weight: (i: number) => number): Tensor[] => {
    const anchorGrad = new Float32Array(batchSize * embeddingDim);
    const positiveGrad = new Float32Array(batchSize * embeddingDim);
    const negativesGrad = new Float32Array(negatives.size);

    for (let i = 0; i < batchSize; i++) {
      const w = weight(i) / temperature;
      if (w === 0) continue;

      let maxSim = positiveSims[i]!;
      for (let k = 0; k < numNegatives; k++) {
        maxSim = Math.max(maxSim, negativeSims[i * numNegatives + k]!);
      }
      const expPos = Math.exp(positiveSims[i]! - maxSim);
      let sumExp = expPos;
      for (let k = 0; k < numNegatives; k++) {
        sumExp += Math.exp(negativeSims[i * numNegatives + k]! - maxSim);
      }
      const probPos = expPos / sumExp;

      for (let j = 0; j < embeddingDim; j++) {
        const idx = i * embeddingDim + j;
        anchorGrad[idx] = (anchorGrad[idx] ?? 0) + w * (probPos - 1) * positiveNorm[idx]!;
        positiveGrad[idx] = (positiveGrad[idx] ?? 0) + w * (probPos - 1) * anchorNorm[idx]!;
      }

      for (let k = 0; k < numNegatives; k++) {
        const probNeg = Math.exp(negativeSims[i * numNegatives + k]! - maxSim) / sumExp;
        const negOffset = sharedNegatives ? k * embeddingDim : (i * numNegatives + k) * embeddingDim;
        for (let j = 0; j < embeddingDim; j++) {
          const idx = i * embeddingDim + j;
          anchorGrad[idx] = (anchorGrad[idx] ?? 0) + w * probNeg * negativesNorm[negOffset + j]!;
          negativesGrad[negOffset + j] = (negativesGrad[negOffset + j] ?? 0) + w * probNeg * anchorNorm[idx]!;
        }
      }
    }

    return [
      new Tensor(throughNormalization(anchorGrad, anchorNorm, anchor.data.data, embeddingDim), anchor.shape),
      new Tensor(throughNormalization(positiveGrad, positiveNorm, positive.data.data, embeddingDim), positive.shape),
      new Tensor(throughNormalization(negativesGrad, negativesNorm, negatives.data.data, embeddingDim), negatives.shape),
    ];
  };

  if (reduction === 'none') {
    return new Variable(new Tensor(lossData, [batchSize]), {
      requiresGrad: needsGrad,
      gradNode: needsGrad
        ? {
            inputs: [anchor, positive, negatives],
            backward: (grad: Tensor) => backwardWith(i => grad.data[i] ?? 0),
            name: 'infonce_none',
          }
        : null,
    });
  }

  const total = lossData.reduce((a, b) => a + b, 0);
  const scale = reduction === 'mean' ? 1 / batchSize : 1;
  const lossTensor = new Tensor(new Float32Array([total * scale]), [1]);

  return new Variable(lossTensor, {
    requiresGrad: needsGrad,
    gradNode: needsGrad
      ? {
          inputs: [anchor, positive, negatives],
          backward: (_grad: Tensor) => backwardWith(() => scale),
          name: 'infonce',
        }
      : null,
  });
}

/**
 * Take a gradient with respect to unit vectors back to the vectors they were made from.
 * For v̂ = v/|v|: dL/dv = (g - (g·v̂) v̂) / |v|, with |v| as used by normalizeEmbeddings.
 */
function throughNormalization(
  gradUnit: Float32Array,
  unit: Float32Array,
  raw: Float32Array,
  dim: number
): Float32Array {
  const out = new Float32Array(gradUnit.length);
  const numVectors = gradUnit.length / dim;

  for (let i = 0; i < numVectors; i++) {
    let normSq = 0;
    let dot = 0;
    for (let j = 0; j < dim; j++) {
      const v = raw[i * dim + j]!;
      normSq += v * v;
      dot += gradUnit[i * dim + j]! * unit[i * dim + j]!;
    }
    const norm = Math.sqrt(normSq + 1e-8);
    for (let j = 0; j < dim; j++) {
      out[i * dim + j] = (gradUnit[i * dim + j]! - dot * unit[i * dim + j]!) / norm;
    }
  }

  return out;
}

/**
 * Helper function to L2 normalize embeddings
 */
function normalizeEmbeddings(data: Float32Array, numVectors: number, dim: number): Float32Array {
  const normalized = new Float32Array(numVectors * dim);

  for (let i = 0; i < numVectors; i++) {
    let norm = 0;
    for (let j = 0; j < dim; j++) {
      const val = data[i * dim + j]!;
      norm += val * val;
    }
    norm = Math.sqrt(norm + 1e-8);

    for (let j = 0; j < dim; j++) {
      normalized[i * dim + j] = data[i * dim + j]! / norm;
    }
  }

  return normalized;
}
