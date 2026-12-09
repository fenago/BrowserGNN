/**
 * BrowserGNN by Dr. Lee
 * Activation Functions
 *
 * Common activation functions as Module wrappers.
 */

import { Tensor } from '../core/tensor';
import { GraphData } from '../core/graph';
import { Module } from './module';

/**
 * ReLU activation: max(0, x)
 */
export class ReLU extends Module {
  // Input of the last forward pass, kept for backward()
  private _lastInput: Tensor | null = null;

  forward(input: GraphData): GraphData;
  forward(input: Tensor): Tensor;
  forward(input: Tensor | GraphData): Tensor | GraphData;
  forward(input: Tensor | GraphData): Tensor | GraphData {
    if (input instanceof GraphData) {
      this._lastInput = input.x;
      const newX = input.x.relu();
      return input.withFeatures(newX);
    }
    this._lastInput = input;
    return input.relu();
  }

  /**
   * ReLU has no parameters; present so it can sit between layers in a trained model.
   */
  getTrainableVariables(): [] {
    return [];
  }

  /**
   * Backward pass for the most recent forward() call: the gradient passes where the
   * input was positive and is zero elsewhere (including exactly at zero).
   */
  backward(gradOutput: Tensor): Tensor {
    const input = this._lastInput;
    if (!input) {
      throw new Error('ReLU.backward: call forward() before backward()');
    }
    if (gradOutput.size !== input.size) {
      throw new Error(
        `ReLU.backward: expected gradient with ${input.size} values, got ${gradOutput.size}`
      );
    }
    const out = new Float32Array(gradOutput.size);
    for (let i = 0; i < out.length; i++) {
      out[i] = input.data[i]! > 0 ? gradOutput.data[i]! : 0;
    }
    return new Tensor(out, gradOutput.shape);
  }
}

/**
 * Leaky ReLU activation: max(negative_slope * x, x)
 */
export class LeakyReLU extends Module {
  private negativeSlope: number;

  constructor(negativeSlope: number = 0.01) {
    super();
    this.negativeSlope = negativeSlope;
  }

  forward(input: Tensor | GraphData): Tensor | GraphData {
    if (input instanceof GraphData) {
      const newX = input.x.leakyRelu(this.negativeSlope);
      return input.withFeatures(newX);
    }
    return input.leakyRelu(this.negativeSlope);
  }
}

/**
 * ELU activation: x if x > 0, alpha * (exp(x) - 1) otherwise
 */
export class ELU extends Module {
  private alpha: number;

  constructor(alpha: number = 1.0) {
    super();
    this.alpha = alpha;
  }

  forward(input: Tensor | GraphData): Tensor | GraphData {
    const applyELU = (tensor: Tensor): Tensor => {
      const result = new Float32Array(tensor.size);
      for (let i = 0; i < tensor.size; i++) {
        const x = tensor.data[i]!;
        result[i] = x > 0 ? x : this.alpha * (Math.exp(x) - 1);
      }
      return new Tensor(result, tensor.shape);
    };

    if (input instanceof GraphData) {
      return input.withFeatures(applyELU(input.x));
    }
    return applyELU(input);
  }
}

/**
 * Sigmoid activation: 1 / (1 + exp(-x))
 */
export class Sigmoid extends Module {
  // Output of the last forward pass, kept for backward()
  private _lastOutput: Tensor | null = null;

  forward(input: GraphData): GraphData;
  forward(input: Tensor): Tensor;
  forward(input: Tensor | GraphData): Tensor | GraphData;
  forward(input: Tensor | GraphData): Tensor | GraphData {
    if (input instanceof GraphData) {
      const newX = input.x.sigmoid();
      this._lastOutput = newX;
      return input.withFeatures(newX);
    }
    const out = input.sigmoid();
    this._lastOutput = out;
    return out;
  }

  /**
   * Sigmoid has no parameters; present so it can end a trained model.
   */
  getTrainableVariables(): [] {
    return [];
  }

  /**
   * Backward pass for the most recent forward() call: with s = sigmoid(x),
   * dLoss/dx = dLoss/ds * s (1 - s).
   */
  backward(gradOutput: Tensor): Tensor {
    const s = this._lastOutput;
    if (!s) {
      throw new Error('Sigmoid.backward: call forward() before backward()');
    }
    if (gradOutput.size !== s.size) {
      throw new Error(
        `Sigmoid.backward: expected gradient with ${s.size} values, got ${gradOutput.size}`
      );
    }
    const out = new Float32Array(gradOutput.size);
    for (let i = 0; i < out.length; i++) {
      const v = s.data[i]!;
      out[i] = gradOutput.data[i]! * v * (1 - v);
    }
    return new Tensor(out, gradOutput.shape);
  }
}

/**
 * Tanh activation
 */
export class Tanh extends Module {
  forward(input: Tensor | GraphData): Tensor | GraphData {
    if (input instanceof GraphData) {
      const newX = input.x.tanh();
      return input.withFeatures(newX);
    }
    return input.tanh();
  }
}

/**
 * Softmax activation (along last axis)
 */
export class Softmax extends Module {
  forward(input: Tensor | GraphData): Tensor | GraphData {
    if (input instanceof GraphData) {
      const newX = input.x.softmax();
      return input.withFeatures(newX);
    }
    return input.softmax();
  }
}

/**
 * Log Softmax activation (along last axis)
 */
export class LogSoftmax extends Module {
  forward(input: Tensor | GraphData): Tensor | GraphData {
    if (input instanceof GraphData) {
      const newX = input.x.logSoftmax();
      return input.withFeatures(newX);
    }
    return input.logSoftmax();
  }
}

/**
 * GELU activation: x * Φ(x) where Φ is the CDF of standard normal
 * Approximation: 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x^3)))
 */
export class GELU extends Module {
  forward(input: Tensor | GraphData): Tensor | GraphData {
    const applyGELU = (tensor: Tensor): Tensor => {
      const result = new Float32Array(tensor.size);
      const sqrt2OverPi = Math.sqrt(2 / Math.PI);

      for (let i = 0; i < tensor.size; i++) {
        const x = tensor.data[i]!;
        const inner = sqrt2OverPi * (x + 0.044715 * x * x * x);
        result[i] = 0.5 * x * (1 + Math.tanh(inner));
      }
      return new Tensor(result, tensor.shape);
    };

    if (input instanceof GraphData) {
      return input.withFeatures(applyGELU(input.x));
    }
    return applyGELU(input);
  }
}

/**
 * SiLU/Swish activation: x * sigmoid(x)
 */
export class SiLU extends Module {
  forward(input: Tensor | GraphData): Tensor | GraphData {
    const applySiLU = (tensor: Tensor): Tensor => {
      const result = new Float32Array(tensor.size);
      for (let i = 0; i < tensor.size; i++) {
        const x = tensor.data[i]!;
        result[i] = x / (1 + Math.exp(-x));
      }
      return new Tensor(result, tensor.shape);
    };

    if (input instanceof GraphData) {
      return input.withFeatures(applySiLU(input.x));
    }
    return applySiLU(input);
  }
}

/**
 * PReLU activation: max(0, x) + a * min(0, x)
 * Learnable parameter 'a'
 */
export class PReLU extends Module {
  constructor(numParameters: number = 1, init: number = 0.25) {
    super();
    const weight = new Tensor(new Float32Array(numParameters).fill(init), [numParameters]);
    this.registerParameter('weight', weight);
  }

  forward(input: Tensor | GraphData): Tensor | GraphData {
    const weight = this._parameters.get('weight')!.tensor;

    const applyPReLU = (tensor: Tensor): Tensor => {
      const result = new Float32Array(tensor.size);
      const numParams = weight.size;

      for (let i = 0; i < tensor.size; i++) {
        const x = tensor.data[i]!;
        const a = numParams === 1 ? weight.data[0]! : weight.data[i % numParams]!;
        result[i] = x > 0 ? x : a * x;
      }
      return new Tensor(result, tensor.shape);
    };

    if (input instanceof GraphData) {
      return input.withFeatures(applyPReLU(input.x));
    }
    return applyPReLU(input);
  }
}

/**
 * Dropout layer
 */
export class Dropout extends Module {
  private p: number;
  // Factor each value was multiplied by in the last forward pass (0 or 1 / (1 - p)),
  // or null when that pass applied no dropout. Kept for backward().
  private _lastScale: Float32Array | null = null;
  private _forwardDone = false;

  constructor(p: number = 0.5) {
    super();
    if (p < 0 || p > 1) {
      throw new Error('Dropout probability must be between 0 and 1');
    }
    this.p = p;
  }

  forward(input: GraphData): GraphData;
  forward(input: Tensor): Tensor;
  forward(input: Tensor | GraphData): Tensor | GraphData;
  forward(input: Tensor | GraphData): Tensor | GraphData {
    this._forwardDone = true;

    // Only apply dropout during training
    if (!this._training || this.p === 0) {
      this._lastScale = null;
      return input;
    }

    const tensor = input instanceof GraphData ? input.x : input;
    const result = new Float32Array(tensor.size);
    const scale = new Float32Array(tensor.size);
    const keep = 1 / (1 - this.p);

    for (let i = 0; i < tensor.size; i++) {
      if (Math.random() > this.p) {
        scale[i] = keep;
        result[i] = tensor.data[i]! * keep;
      }
    }
    this._lastScale = scale;

    const dropped = new Tensor(result, tensor.shape);
    return input instanceof GraphData ? input.withFeatures(dropped) : dropped;
  }

  /**
   * Dropout has no parameters; present so it can sit between layers in a trained model.
   */
  getTrainableVariables(): [] {
    return [];
  }

  /**
   * Backward pass for the most recent forward() call: the gradient is multiplied by the
   * same factors as the values were (0 where a value was dropped, 1 / (1 - p) where it
   * was kept). In evaluation mode, or with p = 0, the gradient passes unchanged.
   */
  backward(gradOutput: Tensor): Tensor {
    if (!this._forwardDone) {
      throw new Error('Dropout.backward: call forward() before backward()');
    }
    const scale = this._lastScale;
    if (!scale) {
      return gradOutput;
    }
    if (gradOutput.size !== scale.length) {
      throw new Error(
        `Dropout.backward: expected gradient with ${scale.length} values, got ${gradOutput.size}`
      );
    }
    const out = new Float32Array(gradOutput.size);
    for (let i = 0; i < out.length; i++) {
      out[i] = gradOutput.data[i]! * scale[i]!;
    }
    return new Tensor(out, gradOutput.shape);
  }
}
