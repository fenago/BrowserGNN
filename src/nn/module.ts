/**
 * BrowserGNN by Dr. Lee
 * Neural Network Module Base
 *
 * Base class for all neural network modules in BrowserGNN.
 */

import { Tensor } from '../core/tensor';
import { GraphData } from '../core/graph';
import { Variable } from '../autograd/variable';

/**
 * Parameter storage for modules
 */
export interface Parameter {
  name: string;
  tensor: Tensor;
  requiresGrad: boolean;
}

/**
 * Base class for all neural network modules
 */
export abstract class Module {
  protected _training: boolean = true;
  protected _frozen: boolean = false;
  protected _parameters: Map<string, Parameter> = new Map();
  protected _modules: Map<string, Module> = new Map();
  protected _buffers: Map<string, Tensor> = new Map();
  // Trainable views of this module's own parameters, created on first use
  private _trainableVariableCache: Map<string, Variable> = new Map();

  /**
   * Forward pass - must be implemented by subclasses
   * The signature is loose because layers differ: most take a Tensor or GraphData, the
   * heterogeneous, temporal and hypergraph layers take other arguments. The return type
   * is `any`, not `unknown`, so that code written against 0.6.0, where this was
   * `Tensor | GraphData | Promise<Tensor | GraphData>`, still compiles.
   */
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  abstract forward(...args: any[]): any;

  /**
   * Register a parameter
   */
  protected registerParameter(name: string, tensor: Tensor, requiresGrad: boolean = true): void {
    this._parameters.set(name, { name, tensor, requiresGrad });
  }

  /**
   * Register a submodule
   */
  protected registerModule(name: string, module: Module): void {
    this._modules.set(name, module);
  }

  /**
   * Register a buffer (non-trainable tensor)
   */
  protected registerBuffer(name: string, tensor: Tensor): void {
    this._buffers.set(name, tensor);
  }

  /**
   * This module's own parameters as autograd Variables, in registration order.
   *
   * Each Variable wraps the same Tensor as the parameter, so an optimizer that updates
   * the Variable updates the module. The same Variable objects are returned on every
   * call, so they can be handed to an optimizer once. Parameters registered with
   * requiresGrad = false are left out. Layers that implement backward() expose this
   * through a public getTrainableVariables().
   */
  protected _ownTrainableVariables(): Variable[] {
    const variables: Variable[] = [];
    for (const [name, param] of this._parameters) {
      if (!param.requiresGrad) continue;
      let variable = this._trainableVariableCache.get(name);
      if (!variable || variable.data !== param.tensor) {
        variable = new Variable(param.tensor, { requiresGrad: true, name });
        this._trainableVariableCache.set(name, variable);
      }
      variables.push(variable);
    }
    return variables;
  }

  /**
   * Get all parameters (including from submodules)
   */
  parameters(): Parameter[] {
    const params: Parameter[] = Array.from(this._parameters.values());

    for (const module of this._modules.values()) {
      params.push(...module.parameters());
    }

    return params;
  }

  /**
   * Get named parameters
   */
  namedParameters(prefix: string = ''): Map<string, Parameter> {
    const params = new Map<string, Parameter>();

    for (const [name, param] of this._parameters) {
      const fullName = prefix ? `${prefix}.${name}` : name;
      params.set(fullName, param);
    }

    for (const [name, module] of this._modules) {
      const subPrefix = prefix ? `${prefix}.${name}` : name;
      for (const [subName, param] of module.namedParameters(subPrefix)) {
        params.set(subName, param);
      }
    }

    return params;
  }

  /**
   * Set training mode
   */
  train(mode: boolean = true): this {
    this._training = mode;
    for (const module of this._modules.values()) {
      module.train(mode);
    }
    return this;
  }

  /**
   * Set evaluation mode
   */
  eval(): this {
    return this.train(false);
  }

  /**
   * Check if in training mode
   */
  get training(): boolean {
    return this._training;
  }

  /**
   * Check if module is frozen
   */
  get frozen(): boolean {
    return this._frozen;
  }

  /**
   * Freeze all parameters in this module and submodules
   * Frozen parameters will not be updated during training
   */
  freeze(): this {
    this._frozen = true;
    // Set all parameters to not require gradients
    for (const param of this._parameters.values()) {
      param.requiresGrad = false;
    }
    // Recursively freeze submodules
    for (const module of this._modules.values()) {
      module.freeze();
    }
    return this;
  }

  /**
   * Unfreeze all parameters in this module and submodules
   */
  unfreeze(): this {
    this._frozen = false;
    // Set all parameters to require gradients
    for (const param of this._parameters.values()) {
      param.requiresGrad = true;
    }
    // Recursively unfreeze submodules
    for (const module of this._modules.values()) {
      module.unfreeze();
    }
    return this;
  }

  /**
   * Freeze specific layers by name pattern
   * @param pattern Regular expression or string pattern to match layer names
   */
  freezeByName(pattern: string | RegExp): this {
    const regex = typeof pattern === 'string' ? new RegExp(pattern) : pattern;

    for (const [name, param] of this._parameters) {
      if (regex.test(name)) {
        param.requiresGrad = false;
      }
    }

    for (const [name, module] of this._modules) {
      if (regex.test(name)) {
        module.freeze();
      } else {
        module.freezeByName(pattern);
      }
    }

    return this;
  }

  /**
   * Unfreeze specific layers by name pattern
   * @param pattern Regular expression or string pattern to match layer names
   */
  unfreezeByName(pattern: string | RegExp): this {
    const regex = typeof pattern === 'string' ? new RegExp(pattern) : pattern;

    for (const [name, param] of this._parameters) {
      if (regex.test(name)) {
        param.requiresGrad = true;
      }
    }

    for (const [name, module] of this._modules) {
      if (regex.test(name)) {
        module.unfreeze();
      } else {
        module.unfreezeByName(pattern);
      }
    }

    return this;
  }

  /**
   * Get trainable parameters only (excludes frozen parameters)
   */
  trainableParameters(): Parameter[] {
    const params: Parameter[] = [];

    for (const param of this._parameters.values()) {
      if (param.requiresGrad) {
        params.push(param);
      }
    }

    for (const module of this._modules.values()) {
      params.push(...module.trainableParameters());
    }

    return params;
  }

  /**
   * Count trainable parameters only
   */
  numTrainableParameters(): number {
    return this.trainableParameters().reduce((sum, p) => sum + p.tensor.size, 0);
  }

  /**
   * Count total parameters
   */
  numParameters(): number {
    return this.parameters().reduce((sum, p) => sum + p.tensor.size, 0);
  }

  /**
   * Get module summary
   */
  summary(): string {
    const lines: string[] = [];
    const frozenStatus = this._frozen ? ' (frozen)' : '';
    lines.push(`${this.constructor.name}${frozenStatus}`);
    lines.push(`  Total parameters: ${this.numParameters().toLocaleString()}`);
    lines.push(`  Trainable parameters: ${this.numTrainableParameters().toLocaleString()}`);

    for (const [name, param] of this._parameters) {
      const trainable = param.requiresGrad ? '' : ' (frozen)';
      lines.push(`  ${name}: [${param.tensor.shape.join(', ')}]${trainable}`);
    }

    for (const [name, module] of this._modules) {
      const moduleFrozen = module.frozen ? ' (frozen)' : '';
      lines.push(`  ${name}: ${module.constructor.name}${moduleFrozen}`);
    }

    return lines.join('\n');
  }
}

/**
 * Sequential container - runs modules in sequence
 */
export class Sequential extends Module {
  private modules: Module[];

  constructor(modules: Module[]) {
    super();
    this.modules = modules;
    modules.forEach((m, i) => this.registerModule(`${i}`, m));
  }

  async forward(input: Tensor | GraphData): Promise<Tensor | GraphData> {
    let output: unknown = input;

    for (const module of this.modules) {
      output = await module.forward(output);
    }

    return output as Tensor | GraphData;
  }

  /**
   * Add a module to the end
   */
  add(module: Module): void {
    const idx = this.modules.length;
    this.modules.push(module);
    this.registerModule(`${idx}`, module);
  }

  /**
   * Get number of modules
   */
  get length(): number {
    return this.modules.length;
  }
}
