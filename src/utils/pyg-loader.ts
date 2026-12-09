/**
 * BrowserGNN by Dr. Lee
 * PyTorch Geometric Weight Loader
 *
 * Enables loading pre-trained weights from PyTorch Geometric models.
 * Supports multiple formats:
 * - JSON exported state dict
 * - SafeTensors format
 * - NumPy array format (via conversion)
 */

import { Tensor } from '../core';
import { Module, type Parameter } from '../nn';

/**
 * PyG layer name mapping to BrowserGNN
 */
export interface PyGLayerMapping {
  /** PyG layer name pattern (regex) */
  pattern: string | RegExp;
  /** BrowserGNN layer type */
  targetType: string;
  /** Parameter name mapping */
  paramMapping?: Record<string, string>;
}

/**
 * Default mappings from PyG layer names to BrowserGNN
 */
export const DEFAULT_PYG_MAPPINGS: PyGLayerMapping[] = [
  // GCNConv
  {
    pattern: /GCNConv|gcn_conv|gcn\d*/i,
    targetType: 'GCNConv',
    paramMapping: {
      'lin.weight': 'weight.data',
      'bias': 'bias.data',
      'weight': 'weight.data',
    },
  },
  // GATConv
  {
    pattern: /GATConv|gat_conv|gat\d*/i,
    targetType: 'GATConv',
    paramMapping: {
      'lin_src.weight': 'lin.weight.data',
      'lin_dst.weight': 'lin.weight.data',
      'att_src': 'att.data',
      'att_dst': 'att.data',
      'att': 'att.data',
      'bias': 'bias.data',
    },
  },
  // SAGEConv
  {
    pattern: /SAGEConv|sage_conv|sage\d*/i,
    targetType: 'SAGEConv',
    paramMapping: {
      'lin_l.weight': 'linL.weight.data',
      'lin_r.weight': 'linR.weight.data',
      'lin.weight': 'lin.weight.data',
      'bias': 'bias.data',
    },
  },
  // GINConv
  {
    pattern: /GINConv|gin_conv|gin\d*/i,
    targetType: 'GINConv',
    paramMapping: {
      'nn.0.weight': 'nn.layers.0.weight.data',
      'nn.0.bias': 'nn.layers.0.bias.data',
      'nn.2.weight': 'nn.layers.1.weight.data',
      'nn.2.bias': 'nn.layers.1.bias.data',
      'eps': 'eps',
    },
  },
  // Linear layers
  {
    pattern: /Linear|lin\d*|fc\d*|classifier/i,
    targetType: 'Linear',
    paramMapping: {
      'weight': 'weight.data',
      'bias': 'bias.data',
    },
  },
  // BatchNorm
  {
    pattern: /BatchNorm|bn\d*/i,
    targetType: 'BatchNorm',
    paramMapping: {
      'weight': 'weight.data',
      'bias': 'bias.data',
      'running_mean': 'runningMean',
      'running_var': 'runningVar',
    },
  },
];

/**
 * Configuration for PyG weight loading
 */
export interface PyGLoaderConfig {
  /** Custom layer mappings (merged with defaults) */
  customMappings?: PyGLayerMapping[];
  /** Strict mode - throw on missing/extra keys */
  strict?: boolean;
  /** Verbose logging */
  verbose?: boolean;
  /** Whether to transpose weight matrices (PyTorch uses [out, in], we use [in, out]) */
  transposeWeights?: boolean;
  /** Key prefix to strip from PyG state dict */
  stripPrefix?: string;
}

/**
 * Result of weight loading operation
 */
export interface PyGLoadResult {
  /** Successfully loaded parameters */
  loaded: string[];
  /** Parameters that couldn't be mapped */
  unmapped: string[];
  /** Parameters in model but not in checkpoint */
  missing: string[];
  /** Any warnings generated */
  warnings: string[];
}

/**
 * Parsed state dict from various formats
 */
export interface ParsedStateDict {
  [key: string]: Float32Array | number[];
}

/**
 * PyG Weight Loader
 *
 * Loads pre-trained weights from PyTorch Geometric models into BrowserGNN.
 *
 * Example usage:
 * ```typescript
 * // Load from JSON exported state dict
 * const loader = new PyGLoader();
 * const result = await loader.loadFromJSON(model, './pyg_weights.json');
 *
 * // Load with custom mappings
 * const loader = new PyGLoader({
 *   customMappings: [{
 *     pattern: /my_custom_layer/,
 *     targetType: 'GCNConv',
 *     paramMapping: { 'w': 'weight.data' }
 *   }]
 * });
 * ```
 */
export class PyGLoader {
  private config: Required<PyGLoaderConfig>;
  private mappings: PyGLayerMapping[];

  constructor(config: PyGLoaderConfig = {}) {
    this.config = {
      customMappings: config.customMappings ?? [],
      strict: config.strict ?? false,
      verbose: config.verbose ?? false,
      transposeWeights: config.transposeWeights ?? true,
      stripPrefix: config.stripPrefix ?? '',
    };

    // Merge custom mappings with defaults (custom takes precedence)
    this.mappings = [...this.config.customMappings, ...DEFAULT_PYG_MAPPINGS];
  }

  /**
   * Load weights from a JSON-exported PyG state dict
   *
   * @param model The BrowserGNN model to load weights into
   * @param jsonPath Path to JSON file or URL
   * @returns Loading result with statistics
   */
  async loadFromJSON(model: Module, jsonPath: string): Promise<PyGLoadResult> {
    const response = await fetch(jsonPath);
    if (!response.ok) {
      throw new Error(`Failed to fetch weights: ${response.statusText}`);
    }

    const stateDict = await response.json() as ParsedStateDict;
    return this.loadStateDict(model, stateDict);
  }

  /**
   * Load weights from a parsed state dict object
   *
   * @param model The BrowserGNN model to load weights into
   * @param stateDict The state dict with parameter values
   * @returns Loading result with statistics
   */
  loadStateDict(model: Module, stateDict: ParsedStateDict): PyGLoadResult {
    const result: PyGLoadResult = {
      loaded: [],
      unmapped: [],
      missing: [],
      warnings: [],
    };

    // Get all model parameters
    const modelParams = new Map<string, Parameter>();
    this.collectParameters(model, '', modelParams);

    // Process each key in the state dict
    const processedKeys = new Set<string>();

    for (const [key, value] of Object.entries(stateDict)) {
      // Strip prefix if configured
      const cleanKey = this.config.stripPrefix
        ? key.replace(new RegExp(`^${this.config.stripPrefix}`), '')
        : key;

      // Try to map this parameter
      const mapping = this.mapParameter(cleanKey, modelParams);

      if (mapping) {
        try {
          this.loadParameter(mapping.param, value, mapping.transpose);
          result.loaded.push(key);
          processedKeys.add(mapping.modelKey);

          if (this.config.verbose) {
            console.log(`Loaded: ${key} -> ${mapping.modelKey}`);
          }
        } catch (err) {
          result.warnings.push(
            `Failed to load ${key}: ${err instanceof Error ? err.message : 'unknown error'}`
          );
        }
      } else {
        result.unmapped.push(key);
        if (this.config.verbose) {
          console.warn(`Unmapped: ${key}`);
        }
      }
    }

    // Check for missing parameters
    for (const [key] of modelParams) {
      if (!processedKeys.has(key)) {
        result.missing.push(key);
        if (this.config.verbose) {
          console.warn(`Missing in checkpoint: ${key}`);
        }
      }
    }

    // Strict mode validation
    if (this.config.strict) {
      if (result.unmapped.length > 0) {
        throw new Error(
          `Strict mode: unmapped keys in checkpoint: ${result.unmapped.join(', ')}`
        );
      }
      if (result.missing.length > 0) {
        throw new Error(
          `Strict mode: missing keys in checkpoint: ${result.missing.join(', ')}`
        );
      }
    }

    return result;
  }

  /**
   * Load weights from SafeTensors format
   *
   * SafeTensors is a safer and faster alternative to pickle for tensor storage.
   * See: https://github.com/huggingface/safetensors
   *
   * @param model The BrowserGNN model
   * @param buffer ArrayBuffer containing SafeTensors data
   * @returns Loading result
   */
  loadFromSafeTensors(model: Module, buffer: ArrayBuffer): PyGLoadResult {
    const stateDict = this.parseSafeTensors(buffer);
    return this.loadStateDict(model, stateDict);
  }

  /**
   * Parse SafeTensors format
   *
   * SafeTensors format:
   * - 8 bytes: header size (u64 little endian)
   * - N bytes: JSON header containing tensor metadata
   * - remaining: raw tensor data
   */
  private parseSafeTensors(buffer: ArrayBuffer): ParsedStateDict {
    const view = new DataView(buffer);
    const headerSize = Number(view.getBigUint64(0, true));

    // Parse JSON header
    const headerBytes = new Uint8Array(buffer, 8, headerSize);
    const headerStr = new TextDecoder().decode(headerBytes);
    const header = JSON.parse(headerStr) as Record<
      string,
      {
        dtype: string;
        shape: number[];
        data_offsets: [number, number];
      }
    >;

    const dataOffset = 8 + headerSize;
    const stateDict: ParsedStateDict = {};

    for (const [name, info] of Object.entries(header)) {
      // Skip metadata entry
      if (name === '__metadata__') continue;

      const [start, end] = info.data_offsets;
      const tensorData = new Uint8Array(buffer, dataOffset + start, end - start);

      // Convert to Float32Array based on dtype
      let values: Float32Array;
      switch (info.dtype) {
        case 'F32':
          values = new Float32Array(tensorData.buffer, tensorData.byteOffset, tensorData.byteLength / 4);
          break;
        case 'F16':
          // Convert float16 to float32
          values = this.float16ToFloat32(tensorData);
          break;
        case 'BF16':
          // Convert bfloat16 to float32
          values = this.bfloat16ToFloat32(tensorData);
          break;
        case 'F64':
          const f64 = new Float64Array(tensorData.buffer, tensorData.byteOffset, tensorData.byteLength / 8);
          values = new Float32Array(f64);
          break;
        default:
          console.warn(`Unsupported dtype ${info.dtype} for tensor ${name}, skipping`);
          continue;
      }

      stateDict[name] = values;
    }

    return stateDict;
  }

  /**
   * Convert Float16 to Float32
   */
  private float16ToFloat32(data: Uint8Array): Float32Array {
    const float16View = new DataView(data.buffer, data.byteOffset, data.byteLength);
    const numElements = data.byteLength / 2;
    const result = new Float32Array(numElements);

    for (let i = 0; i < numElements; i++) {
      const h = float16View.getUint16(i * 2, true);
      result[i] = this.float16BitsToFloat32(h);
    }

    return result;
  }

  /**
   * Convert BFloat16 to Float32
   */
  private bfloat16ToFloat32(data: Uint8Array): Float32Array {
    const bfloat16View = new DataView(data.buffer, data.byteOffset, data.byteLength);
    const numElements = data.byteLength / 2;
    const result = new Float32Array(numElements);

    for (let i = 0; i < numElements; i++) {
      // BFloat16 is just the upper 16 bits of float32
      const bf16 = bfloat16View.getUint16(i * 2, true);
      const f32Bits = bf16 << 16;
      const f32View = new DataView(new ArrayBuffer(4));
      f32View.setUint32(0, f32Bits, true);
      result[i] = f32View.getFloat32(0, true);
    }

    return result;
  }

  /**
   * Convert float16 bits to float32 value
   */
  private float16BitsToFloat32(h: number): number {
    const sign = (h >>> 15) & 0x1;
    const exponent = (h >>> 10) & 0x1f;
    const mantissa = h & 0x3ff;

    if (exponent === 0) {
      // Subnormal or zero
      if (mantissa === 0) {
        return sign ? -0 : 0;
      }
      // Subnormal
      const f = mantissa / 1024;
      return (sign ? -1 : 1) * f * Math.pow(2, -14);
    } else if (exponent === 31) {
      // Infinity or NaN
      if (mantissa === 0) {
        return sign ? -Infinity : Infinity;
      }
      return NaN;
    }

    // Normal number
    const f = 1 + mantissa / 1024;
    const exp = exponent - 15;
    return (sign ? -1 : 1) * f * Math.pow(2, exp);
  }

  /**
   * Collect all parameters from a model recursively
   */
  private collectParameters(
    module: Module,
    prefix: string,
    params: Map<string, Parameter>
  ): void {
    // Use namedParameters which already handles recursive collection
    const namedParams = module.namedParameters(prefix);
    for (const [key, param] of namedParams) {
      params.set(key, param);
    }
  }

  /**
   * Try to map a PyG parameter key to a model parameter
   */
  private mapParameter(
    key: string,
    modelParams: Map<string, Parameter>
  ): { param: Parameter; modelKey: string; transpose: boolean } | null {
    // First try direct match
    const directMatch = modelParams.get(key);
    if (directMatch) {
      return {
        param: directMatch,
        modelKey: key,
        transpose: this.config.transposeWeights && key.includes('weight'),
      };
    }

    // Try to find a matching pattern
    for (const mapping of this.mappings) {
      const pattern =
        typeof mapping.pattern === 'string'
          ? new RegExp(mapping.pattern, 'i')
          : mapping.pattern;

      // Check if key matches pattern
      const match = key.match(pattern);
      if (!match) continue;

      // Try parameter mappings
      if (mapping.paramMapping) {
        for (const [pygParam, browserParam] of Object.entries(mapping.paramMapping)) {
          if (key.endsWith(pygParam)) {
            // Build potential model key
            const layerPrefix = key.slice(0, -pygParam.length - 1); // Remove .pygParam
            const potentialKey = layerPrefix
              ? `${layerPrefix}.${browserParam}`
              : browserParam;

            // Try variations of the key
            const variations = [
              potentialKey,
              potentialKey.replace('.data', ''),
              key.replace(pygParam, browserParam),
            ];

            for (const variant of variations) {
              const param = modelParams.get(variant);
              if (param) {
                return {
                  param,
                  modelKey: variant,
                  transpose:
                    this.config.transposeWeights &&
                    (pygParam.includes('weight') || browserParam.includes('weight')),
                };
              }
            }
          }
        }
      }
    }

    // Try fuzzy matching as last resort
    return this.fuzzyMatch(key, modelParams);
  }

  /**
   * Fuzzy match parameter names
   */
  private fuzzyMatch(
    key: string,
    modelParams: Map<string, Parameter>
  ): { param: Parameter; modelKey: string; transpose: boolean } | null {
    const keyParts = key.toLowerCase().split('.');

    for (const [modelKey, param] of modelParams) {
      const modelParts = modelKey.toLowerCase().split('.');

      // Check if all significant parts match
      let matches = 0;
      for (const keyPart of keyParts) {
        for (const modelPart of modelParts) {
          if (
            keyPart === modelPart ||
            keyPart.includes(modelPart) ||
            modelPart.includes(keyPart)
          ) {
            matches++;
            break;
          }
        }
      }

      // Require at least 50% match
      if (matches >= keyParts.length * 0.5) {
        return {
          param,
          modelKey,
          transpose: this.config.transposeWeights && key.includes('weight'),
        };
      }
    }

    return null;
  }

  /**
   * Load values into a parameter
   */
  private loadParameter(
    param: Parameter,
    values: Float32Array | number[],
    transpose: boolean
  ): void {
    const data = values instanceof Float32Array ? values : new Float32Array(values);

    // Get expected shape
    const expectedSize = param.tensor.data.length;

    if (data.length !== expectedSize) {
      // Check if this is a transpose issue
      if (transpose) {
        const shape = param.tensor.shape;
        if (shape.length === 2) {
          const [rows, cols] = shape;
          if (rows !== undefined && cols !== undefined && data.length === rows * cols) {
            // Transpose the data
            const transposed = new Float32Array(data.length);
            for (let i = 0; i < rows; i++) {
              for (let j = 0; j < cols; j++) {
                transposed[i * cols + j] = data[j * rows + i] ?? 0;
              }
            }
            param.tensor.data.set(transposed);
            return;
          }
        }
      }

      throw new Error(
        `Shape mismatch: expected ${expectedSize} elements, got ${data.length}`
      );
    }

    // Direct copy
    param.tensor.data.set(data);
  }
}

/**
 * Load PyG weights from a URL or file path
 *
 * @param model The BrowserGNN model
 * @param source URL or path to weights file
 * @param config Loader configuration
 * @returns Loading result
 */
export async function loadPyGWeights(
  model: Module,
  source: string,
  config?: PyGLoaderConfig
): Promise<PyGLoadResult> {
  const loader = new PyGLoader(config);
  return loader.loadFromJSON(model, source);
}

/**
 * Load PyG weights from a SafeTensors buffer
 *
 * @param model The BrowserGNN model
 * @param buffer SafeTensors ArrayBuffer
 * @param config Loader configuration
 * @returns Loading result
 */
export function loadPyGWeightsFromSafeTensors(
  model: Module,
  buffer: ArrayBuffer,
  config?: PyGLoaderConfig
): PyGLoadResult {
  const loader = new PyGLoader(config);
  return loader.loadFromSafeTensors(model, buffer);
}

/**
 * Create a state dict exporter for PyG compatibility
 *
 * This exports model weights in a format that can be loaded by PyG.
 *
 * @param model The BrowserGNN model
 * @returns State dict compatible with PyG
 */
export function exportToPyGFormat(
  model: Module
): Record<string, number[]> {
  const stateDict: Record<string, number[]> = {};

  // Use namedParameters which already handles recursive collection
  const namedParams = model.namedParameters('');
  for (const [key, param] of namedParams) {
    stateDict[key] = Array.from(param.tensor.data);
  }

  return stateDict;
}

/**
 * Convert ONNX weights to BrowserGNN format
 *
 * ONNX is a popular format for exchanging neural network models.
 * This function extracts initializers (weights) from an ONNX model.
 *
 * @param model The BrowserGNN model
 * @param onnxBuffer ArrayBuffer containing ONNX model
 * @param config Loader configuration
 * @returns Loading result
 */
export async function loadFromONNX(
  model: Module,
  onnxBuffer: ArrayBuffer,
  config?: PyGLoaderConfig
): Promise<PyGLoadResult> {
  // Parse ONNX protobuf
  const stateDict = parseONNXWeights(onnxBuffer);

  const loader = new PyGLoader(config);
  return loader.loadStateDict(model, stateDict);
}

/**
 * Parse ONNX weights (simplified parser for weight extraction)
 */
function parseONNXWeights(buffer: ArrayBuffer): ParsedStateDict {
  // ONNX uses protobuf format
  // This is a simplified parser that handles the common case
  const stateDict: ParsedStateDict = {};

  // Read the protobuf message
  // ONNX ModelProto structure:
  // - graph: GraphProto
  //   - initializer: TensorProto[]

  const view = new DataView(buffer);
  const bytes = new Uint8Array(buffer);

  // Find initializers by scanning for float data patterns
  // This is a heuristic approach for common ONNX files
  let offset = 0;

  while (offset < bytes.length - 4) {
    // Look for tensor data (field 5 in TensorProto is float_data)
    const byte = bytes[offset];
    if (byte !== undefined && (byte & 0x07) === 2) {
      // Length-delimited field
      const fieldNum = byte >> 3;

      // Read length (varint)
      offset++;
      let length = 0;
      let shift = 0;
      while (offset < bytes.length) {
        const b = bytes[offset];
        if (b === undefined) break;
        offset++;
        length |= (b & 0x7f) << shift;
        if ((b & 0x80) === 0) break;
        shift += 7;
      }

      // Check if this looks like tensor data
      if (length > 8 && length % 4 === 0 && offset + length <= bytes.length) {
        // Try to read as float32 array
        try {
          const floatData = new Float32Array(
            buffer.slice(offset, offset + length)
          );

          // Check if values look reasonable (not all zeros, not all NaN)
          let validCount = 0;
          for (let i = 0; i < Math.min(floatData.length, 100); i++) {
            const val = floatData[i];
            if (val !== undefined && !isNaN(val) && Math.abs(val) < 1e10) {
              validCount++;
            }
          }

          if (validCount > floatData.length * 0.5) {
            // This looks like valid tensor data
            stateDict[`tensor_${Object.keys(stateDict).length}`] = floatData;
          }
        } catch {
          // Not valid float data, skip
        }
      }

      offset += length;
    } else {
      offset++;
    }
  }

  return stateDict;
}

/**
 * Verify weight loading by comparing outputs
 *
 * This utility function helps verify that weights were loaded correctly
 * by comparing model outputs with expected values.
 *
 * @param model The loaded model
 * @param testInput Test input tensor
 * @param expectedOutput Expected output values
 * @param tolerance Numerical tolerance
 * @returns Whether outputs match within tolerance
 */
export function verifyWeights(
  model: Module,
  testInput: Tensor,
  expectedOutput: Float32Array | number[],
  tolerance: number = 1e-5
): { match: boolean; maxDiff: number; avgDiff: number } {
  const output = model.forward(testInput);

  if (!(output instanceof Tensor)) {
    throw new Error('Model output is not a Tensor');
  }

  const expected =
    expectedOutput instanceof Float32Array
      ? expectedOutput
      : new Float32Array(expectedOutput);

  if (output.data.length !== expected.length) {
    return { match: false, maxDiff: Infinity, avgDiff: Infinity };
  }

  let maxDiff = 0;
  let sumDiff = 0;

  for (let i = 0; i < expected.length; i++) {
    const diff = Math.abs((output.data[i] ?? 0) - (expected[i] ?? 0));
    maxDiff = Math.max(maxDiff, diff);
    sumDiff += diff;
  }

  const avgDiff = sumDiff / expected.length;

  return {
    match: maxDiff <= tolerance,
    maxDiff,
    avgDiff,
  };
}
