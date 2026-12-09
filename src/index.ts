/**
 * BrowserGNN by Dr. Lee
 *
 * One of the first comprehensive Graph Neural Network libraries for the browser.
 * Enables client-side graph learning with WebGPU acceleration and WASM fallback.
 *
 * @packageDocumentation
 */

// Version
export const VERSION = '0.7.0';
export const AUTHOR = 'Dr. Lee';

// Core data structures
export {
  // Tensor operations
  Tensor,
  concat,
  stack,
  type Shape,
  type DataType,
  type TypedArray,
  // Graph data
  GraphData,
  batchGraphs,
  fromEdgeList,
  randomGraph,
  type GraphDataConfig,
  // Sparse operations
  SparseCOO,
  SparseCSR,
  MessagePassing,
  computeGCNNorm,
  // GPU-accelerated operations
  GPUSparse,
  GPUTensor,
  isGPUAvailable,
  getGPUStats,
  // Mini-batch training and sampling
  NeighborSampler,
  MiniBatchLoader,
  ClusterSampler,
  subgraphToGraphData,
  type NeighborSamplerConfig,
  type MiniBatchConfig,
  type SampledSubgraph,
  // Memory management
  MemoryPool,
  getGlobalPool,
  resetGlobalPool,
  acquireBuffer,
  releaseBuffer,
  type MemoryPoolConfig,
  type PooledTypedArray,
  // Lazy evaluation
  LazyTensor,
  lazy,
  materializeAll,
  type LazyNode,
  type LazyOpType,
  type LazyConfig,
  type LazyStats,
  // Streaming inference
  StreamingInference,
  createStreamingInference,
  streamProcess,
  type StreamingConfig,
  type StreamingChunkResult,
  type StreamingResult,
  type NodeEvent,
  // Graph compression
  GraphCompressor,
  compressGraph,
  quantizeGraphFeatures,
  graphToBinary,
  binaryToGraph,
  type CompressionConfig,
  type CompressionResult,
  type CompressionStats,
  type QuantizedTensor,
  type DeltaEncodedGraph,
  type BinaryGraph,
  // Heterogeneous graphs
  HeteroGraphData,
  edgeTypeToStr,
  strToEdgeType,
  createHeteroGraph,
  createBipartiteGraph,
  mergeHeteroGraphs,
  type NodeType,
  type EdgeType,
  type EdgeTypeStr,
  type NodeStore,
  type EdgeStore,
  type HeteroGraphConfig,
  // Temporal graphs
  TemporalGraphData,
  createTemporalGraph,
  randomTemporalGraph,
  type TemporalEdge,
  type TemporalNodeEvent,
  type TemporalGraphConfig,
  type TemporalSnapshot,
  type TemporalNeighborhood,
  // Hypergraphs
  HypergraphData,
  createHypergraph,
  randomHypergraph,
  randomKUniformHypergraph,
  type Hyperedge,
  type HypergraphConfig,
  type IncidenceMatrix,
  // Graph generation
  GraphGenerator,
  erdosRenyi,
  barabasiAlbert,
  wattsStrogatz,
  stochasticBlockModel,
  latticeGraph,
  treeGraph,
  completeGraph,
  cycleGraph,
  bipartiteGraph,
  type ErdosRenyiConfig,
  type BarabasiAlbertConfig,
  type WattsStrogatzConfig,
  type StochasticBlockModelConfig,
  type LatticeGraphConfig,
  type TreeConfig,
  type CompleteGraphConfig,
  type CycleGraphConfig,
  type BipartiteGraphConfig,
} from './core';

// Neural network primitives
export {
  Module,
  Sequential,
  type Parameter,
  Linear,
  type LinearConfig,
  // Activation functions
  ReLU,
  LeakyReLU,
  ELU,
  Sigmoid,
  Tanh,
  Softmax,
  LogSoftmax,
  GELU,
  SiLU,
  PReLU,
  Dropout,
} from './nn';

// GNN layers
export {
  GCNConv,
  type GCNConvConfig,
  GATConv,
  type GATConvConfig,
  SAGEConv,
  type SAGEConvConfig,
  type SAGEAggregator,
  GINConv,
  type GINConvConfig,
  EdgeConv,
  type EdgeConvConfig,
  ChebConv,
  type ChebConvConfig,
  GraphConv,
  type GraphConvConfig,
  TAGConv,
  type TAGConvConfig,
  TopKPool,
  type TopKPoolConfig,
  type PoolingResult,
  GlobalPool,
  // Heterogeneous GNN layers
  HeteroConv,
  type HeteroConvConfig,
  HeteroLinear,
  type HeteroLinearConfig,
  RGCNConv,
  type RGCNConfig,
  // Temporal GNN layers
  TGAT,
  type TGATConfig,
  TGNMemory,
  type TGNMemoryConfig,
  TGN,
  type TGNConfig,
  // Hypergraph GNN layers
  HGNNConv,
  type HGNNConvConfig,
  HyperGCN,
  type HyperGCNConfig,
  AllSetConv,
  type AllSetConfig,
  UniGNNConv,
  type UniGNNConfig,
} from './layers';

// Dataset loaders
export {
  Planetoid,
  CoraDataset,
  CiteseerDataset,
  PubMedDataset,
  KarateClub,
  type DatasetInfo,
  type CitationNetworkData,
} from './datasets';

// Backend management
export {
  initBrowserGNN,
  getBackend,
  checkCapabilities,
  getBackendInfo,
  type BackendType,
  type BackendCapabilities,
  type BackendConfig,
} from './backend';

// Benchmarks
export {
  benchmarkGCN,
  benchmarkSAGE,
  benchmarkGAT,
  runAllBenchmarks,
  quickBenchmark,
  formatBenchmarkTable,
  type BenchmarkResult,
  type BenchmarkConfig,
} from './benchmarks';

// Autograd and Training
export {
  // Variable with gradient tracking
  Variable,
  type BackwardFn,
  type GradNode,
  // Loss functions
  crossEntropyLoss,
  mseLoss,
  binaryCrossEntropyLoss,
  nllLoss,
  l1Loss,
  smoothL1Loss,
  contrastiveLoss,
  tripletMarginLoss,
  infoNCELoss,
  // Optimizers
  Optimizer,
  SGD,
  Adam,
  Adagrad,
  RMSprop,
  // Learning rate schedulers
  LRScheduler,
  StepLR,
  ExponentialLR,
  CosineAnnealingLR,
  type ParamGroup,
  // Trainer
  Trainer,
  GNNModel,
  type TrainerConfig,
  type TrainingMetrics,
  type TrainableLayer,
} from './autograd';

// Utilities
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
} from './utils';

// Model Zoo - Pre-built models for common tasks
export {
  // Education-focused models
  StudentMasteryPredictor,
  type StudentMasteryPredictorConfig,
  LearningPathRecommender,
  type LearningPathRecommenderConfig,
  ConceptPrerequisiteMapper,
  type ConceptPrerequisiteMapperConfig,
} from './models';

// Convenience function to create and initialize BrowserGNN
export async function createBrowserGNN(config?: {
  preferredBackend?: 'webgpu' | 'wasm' | 'cpu';
  enableProfiling?: boolean;
}): Promise<{
  backend: string;
  info: string;
}> {
  const { initBrowserGNN, getBackendInfo } = await import('./backend');
  const backend = await initBrowserGNN(config);
  return {
    backend,
    info: getBackendInfo(),
  };
}

// Default export for convenient imports
export default {
  VERSION,
  AUTHOR,
  createBrowserGNN,
};
