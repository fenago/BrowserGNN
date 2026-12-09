/**
 * BrowserGNN by Dr. Lee
 * Core Data Structures
 *
 * Export all core data structures and utilities.
 */

export { Tensor, concat, stack, type Shape, type DataType, type TypedArray } from './tensor';

export {
  GraphData,
  batchGraphs,
  fromEdgeList,
  randomGraph,
  type GraphDataConfig,
} from './graph';

export {
  SparseCOO,
  SparseCSR,
  MessagePassing,
  computeGCNNorm,
} from './sparse';

export {
  GPUSparse,
  GPUTensor,
  isGPUAvailable,
  getGPUStats,
} from './gpu-sparse';

export {
  NeighborSampler,
  MiniBatchLoader,
  ClusterSampler,
  subgraphToGraphData,
  type NeighborSamplerConfig,
  type MiniBatchConfig,
  type SampledSubgraph,
} from './sampling';

export {
  MemoryPool,
  getGlobalPool,
  resetGlobalPool,
  acquireBuffer,
  releaseBuffer,
  type MemoryPoolConfig,
  type PooledTypedArray,
} from './memory-pool';

export {
  LazyTensor,
  lazy,
  materializeAll,
  type LazyNode,
  type LazyOpType,
  type LazyConfig,
  type LazyStats,
} from './lazy';

export {
  StreamingInference,
  createStreamingInference,
  streamProcess,
  type StreamingConfig,
  type StreamingChunkResult,
  type StreamingResult,
  type NodeEvent,
} from './streaming';

export {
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
} from './compression';

export {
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
} from './hetero-graph';

export {
  TemporalGraphData,
  createTemporalGraph,
  randomTemporalGraph,
  type TemporalEdge,
  type TemporalNodeEvent,
  type TemporalGraphConfig,
  type TemporalSnapshot,
  type TemporalNeighborhood,
} from './temporal-graph';

export {
  HypergraphData,
  createHypergraph,
  randomHypergraph,
  randomKUniformHypergraph,
  type Hyperedge,
  type HypergraphConfig,
  type IncidenceMatrix,
} from './hypergraph';

export {
  // Graph generators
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
  // Config types
  type ErdosRenyiConfig,
  type BarabasiAlbertConfig,
  type WattsStrogatzConfig,
  type StochasticBlockModelConfig,
  type LatticeGraphConfig,
  type TreeConfig,
  type CompleteGraphConfig,
  type CycleGraphConfig,
  type BipartiteGraphConfig,
} from './graph-generation';
