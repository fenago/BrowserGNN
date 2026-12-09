/**
 * BrowserGNN by Dr. Lee
 * Utilities
 *
 * Export all utility functions.
 */

export {
  // Serialization
  serializeModel,
  deserializeModel,
  getStateDict,
  loadStateDict,
  saveModelToJSON,
  loadModelFromJSON,
  downloadModel,
  saveModelToStorage,
  loadModelFromStorage,
  listSavedModels,
  deleteSavedModel,
  getModelSize,
  type SerializedModel,
  type SerializedParameter,
  type StateDict,
} from './serialization';

export {
  // Transfer Learning
  prepareForTransfer,
  unfreezeLayer,
  replaceHead,
  extractFeatures,
  FeatureExtractor,
  computeDomainSimilarity,
  computeMMD,
  Adapter,
  loadPretrainedWeights,
  type TransferConfig,
  type DomainAdaptationConfig,
  type FineTuneResult,
} from './transfer';

export {
  // PyTorch Geometric Weight Loading
  PyGLoader,
  loadPyGWeights,
  loadPyGWeightsFromSafeTensors,
  exportToPyGFormat,
  loadFromONNX,
  verifyWeights,
  DEFAULT_PYG_MAPPINGS,
  type PyGLayerMapping,
  type PyGLoaderConfig,
  type PyGLoadResult,
  type ParsedStateDict,
} from './pyg-loader';
