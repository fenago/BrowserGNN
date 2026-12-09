/**
 * BrowserGNN by Dr. Lee
 * Planetoid Dataset Loaders (Cora, Citeseer, PubMed)
 *
 * Citation network datasets from:
 * "Revisiting Semi-Supervised Learning with Graph Embeddings"
 * by Yang et al. (2016)
 *
 * Datasets:
 * - Cora: 2708 nodes, 5429 edges, 7 classes, 1433 features
 * - Citeseer: 3327 nodes, 4732 edges, 6 classes, 3703 features
 * - PubMed: 19717 nodes, 44338 edges, 3 classes, 500 features
 *
 * IMPORTANT: this module does NOT contain or download the real datasets.
 * `load()` and `generateSynthetic()` build a RANDOM graph of a similar size: random
 * class labels, random bag-of-words-style features that do not depend on the label,
 * and edges that favour nodes of the same class. The result is marked with
 * `info.synthetic === true` and a name ending in `_synthetic`. It is useful for demos
 * and for exercising code offline. A number measured on it is not a result "on Cora",
 * "on Citeseer" or "on PubMed" and must not be reported as one.
 *
 * `info()` and `getInfo()` return the published statistics of the real datasets.
 * Nothing here uses the network.
 */

import { GraphData } from '../core/graph';

export interface DatasetInfo {
  name: string;
  /** True when the data was generated, not loaded from the real dataset. */
  synthetic: boolean;
  numNodes: number;
  numEdges: number;
  numFeatures: number;
  numClasses: number;
  trainMask: boolean[];
  valMask: boolean[];
  testMask: boolean[];
}

export interface CitationNetworkData {
  graph: GraphData;
  labels: Uint32Array;
  info: DatasetInfo;
}

/**
 * Dataset configuration for Planetoid datasets
 */
interface PlanetoidConfig {
  numNodes: number;
  numEdges: number;
  numFeatures: number;
  numClasses: number;
  trainRatio: number;
  valRatio: number;
}

const DATASET_CONFIGS: Record<string, PlanetoidConfig> = {
  cora: {
    numNodes: 2708,
    numEdges: 5429,
    numFeatures: 1433,
    numClasses: 7,
    trainRatio: 0.052,  // ~140 nodes
    valRatio: 0.185,    // ~500 nodes
  },
  citeseer: {
    numNodes: 3327,
    numEdges: 4732,
    numFeatures: 3703,
    numClasses: 6,
    trainRatio: 0.036,  // ~120 nodes
    valRatio: 0.150,    // ~500 nodes
  },
  pubmed: {
    numNodes: 19717,
    numEdges: 44338,
    numFeatures: 500,
    numClasses: 3,
    trainRatio: 0.003,  // ~60 nodes
    valRatio: 0.025,    // ~500 nodes
  },
};

/**
 * Planetoid Dataset Base Class
 *
 * Provides synthetic data generation and dataset loading utilities
 * for citation network datasets.
 */
export class Planetoid {
  private config: PlanetoidConfig;
  private datasetName: string;

  constructor(name: 'cora' | 'citeseer' | 'pubmed') {
    this.datasetName = name;
    this.config = DATASET_CONFIGS[name]!;
  }

  /**
   * Generate a synthetic, random dataset of a similar size. This is not the real
   * dataset (see the note at the top of this file). No network access.
   *
   * @param scale Fraction of the real node and edge counts (at least 100 nodes, 200 edges)
   * @param seed  Fixed seed for a reproducible graph; without it Math.random is used
   */
  generateSynthetic(
    scale: number = 1.0,
    seed?: number
  ): CitationNetworkData {
    // Apply scale to reduce size for testing
    const numNodes = Math.max(100, Math.floor(this.config.numNodes * scale));
    const numEdges = Math.max(200, Math.floor(this.config.numEdges * scale));
    const numFeatures = Math.min(this.config.numFeatures, Math.floor(128 * scale) + 32);
    const numClasses = this.config.numClasses;

    // Seed random number generator
    const random = seed !== undefined ? this.seededRandom(seed) : Math.random;

    // Generate node features (sparse bag-of-words style)
    const features = new Float32Array(numNodes * numFeatures);
    for (let i = 0; i < numNodes; i++) {
      // Each node has a few non-zero features (sparse)
      const numNonZero = Math.floor(random() * 20) + 5;
      for (let j = 0; j < numNonZero; j++) {
        const featureIdx = Math.floor(random() * numFeatures);
        features[i * numFeatures + featureIdx] = 1;
      }
    }

    // Generate labels with class imbalance
    const labels = new Uint32Array(numNodes);
    for (let i = 0; i < numNodes; i++) {
      labels[i] = Math.floor(random() * numClasses);
    }

    // Generate edges (preferential attachment + homophily)
    // Nodes of same class are more likely to connect
    const srcEdges: number[] = [];
    const tgtEdges: number[] = [];
    const edgeSet = new Set<string>();

    // Initial connections
    for (let i = 1; i < Math.min(numNodes, 10); i++) {
      const j = Math.floor(random() * i);
      srcEdges.push(i, j);
      tgtEdges.push(j, i);
      edgeSet.add(`${i}-${j}`);
      edgeSet.add(`${j}-${i}`);
    }

    // Add remaining edges with homophily
    const targetEdges = numEdges * 2; // Bidirectional
    let attempts = 0;
    while (srcEdges.length < targetEdges && attempts < targetEdges * 10) {
      attempts++;
      const i = Math.floor(random() * numNodes);
      let j: number;

      // 70% chance to connect to same-class node (homophily)
      if (random() < 0.7) {
        // Find a node with same label
        const sameClass = [];
        for (let k = 0; k < numNodes; k++) {
          if (k !== i && labels[k] === labels[i]) {
            sameClass.push(k);
          }
        }
        if (sameClass.length > 0) {
          j = sameClass[Math.floor(random() * sameClass.length)]!;
        } else {
          j = Math.floor(random() * numNodes);
        }
      } else {
        j = Math.floor(random() * numNodes);
      }

      const key = `${i}-${j}`;
      if (i !== j && !edgeSet.has(key)) {
        srcEdges.push(i, j);
        tgtEdges.push(j, i);
        edgeSet.add(key);
        edgeSet.add(`${j}-${i}`);
      }
    }

    const edgeIndex = new Uint32Array([...srcEdges, ...tgtEdges]);

    // Create train/val/test masks
    const trainMask = new Array(numNodes).fill(false);
    const valMask = new Array(numNodes).fill(false);
    const testMask = new Array(numNodes).fill(false);

    const indices = Array.from({ length: numNodes }, (_, i) => i);
    // Shuffle
    for (let i = indices.length - 1; i > 0; i--) {
      const j = Math.floor(random() * (i + 1));
      [indices[i], indices[j]] = [indices[j]!, indices[i]!];
    }

    const trainEnd = Math.floor(numNodes * this.config.trainRatio);
    const valEnd = trainEnd + Math.floor(numNodes * this.config.valRatio);

    for (let i = 0; i < trainEnd; i++) {
      trainMask[indices[i]!] = true;
    }
    for (let i = trainEnd; i < valEnd; i++) {
      valMask[indices[i]!] = true;
    }
    for (let i = valEnd; i < numNodes; i++) {
      testMask[indices[i]!] = true;
    }

    const graph = new GraphData({
      x: features,
      numNodes,
      numFeatures,
      edgeIndex,
      numEdges: srcEdges.length,
    });

    return {
      graph,
      labels,
      info: {
        name: `${this.datasetName}_synthetic`,
        synthetic: true,
        numNodes,
        numEdges: srcEdges.length,
        numFeatures,
        numClasses,
        trainMask,
        valMask,
        testMask,
      },
    };
  }

  /**
   * Seeded random number generator (mulberry32)
   */
  private seededRandom(seed: number): () => number {
    return () => {
      seed |= 0;
      seed = (seed + 0x6d2b79f5) | 0;
      let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  /**
   * Get dataset metadata
   */
  getInfo(): {
    name: string;
    numNodes: number;
    numEdges: number;
    numFeatures: number;
    numClasses: number;
  } {
    return {
      name: this.datasetName,
      ...this.config,
    };
  }
}

/**
 * Cora Dataset
 *
 * Citation network of machine learning papers.
 * - 2708 scientific publications (nodes)
 * - 5429 citation links (edges)
 * - 7 classes (Neural Networks, Rule Learning, etc.)
 * - 1433 unique words (features, bag-of-words)
 */
export class CoraDataset extends Planetoid {
  constructor() {
    super('cora');
  }

  /**
   * Generate a synthetic Cora-sized random graph (NOT the real Cora data;
   * `info.synthetic` is true). Works offline.
   */
  static load(scale: number = 1.0, seed?: number): CitationNetworkData {
    const dataset = new CoraDataset();
    return dataset.generateSynthetic(scale, seed);
  }

  /**
   * Published statistics of the real Cora dataset
   */
  static info(): { numNodes: number; numEdges: number; numFeatures: number; numClasses: number } {
    return {
      numNodes: 2708,
      numEdges: 5429,
      numFeatures: 1433,
      numClasses: 7,
    };
  }
}

/**
 * Citeseer Dataset
 *
 * Citation network of computer science papers.
 * - 3327 scientific publications (nodes)
 * - 4732 citation links (edges)
 * - 6 classes (Agents, AI, DB, IR, ML, HCI)
 * - 3703 unique words (features, bag-of-words)
 */
export class CiteseerDataset extends Planetoid {
  constructor() {
    super('citeseer');
  }

  /**
   * Generate a synthetic Citeseer-sized random graph (NOT the real Citeseer data;
   * `info.synthetic` is true). Works offline.
   */
  static load(scale: number = 1.0, seed?: number): CitationNetworkData {
    const dataset = new CiteseerDataset();
    return dataset.generateSynthetic(scale, seed);
  }

  /**
   * Published statistics of the real Citeseer dataset
   */
  static info(): { numNodes: number; numEdges: number; numFeatures: number; numClasses: number } {
    return {
      numNodes: 3327,
      numEdges: 4732,
      numFeatures: 3703,
      numClasses: 6,
    };
  }
}

/**
 * PubMed Dataset
 *
 * Citation network of diabetes-related publications.
 * - 19717 scientific publications (nodes)
 * - 44338 citation links (edges)
 * - 3 classes (Diabetes Mellitus Type 1, Type 2, Experimental)
 * - 500 TF-IDF weighted words (features)
 */
export class PubMedDataset extends Planetoid {
  constructor() {
    super('pubmed');
  }

  /**
   * Generate a synthetic PubMed-sized random graph (NOT the real PubMed data;
   * `info.synthetic` is true). Works offline.
   */
  static load(scale: number = 1.0, seed?: number): CitationNetworkData {
    const dataset = new PubMedDataset();
    return dataset.generateSynthetic(scale, seed);
  }

  /**
   * Published statistics of the real PubMed dataset
   */
  static info(): { numNodes: number; numEdges: number; numFeatures: number; numClasses: number } {
    return {
      numNodes: 19717,
      numEdges: 44338,
      numFeatures: 500,
      numClasses: 3,
    };
  }
}
