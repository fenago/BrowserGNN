/**
 * BrowserGNN by Dr. Lee
 * Karate Club Dataset
 *
 * Zachary's Karate Club network from:
 * "An Information Flow Model for Conflict and Fission in Small Groups"
 * by Wayne W. Zachary (1977)
 *
 * Dataset:
 * - 34 members (nodes)
 * - 78 edges (bidirectional friendships)
 * - 2 classes (the club each member joined after the split, 17 and 17)
 * - Famous benchmark for community detection
 */

import { GraphData } from '../core/graph';

export interface KarateClubData {
  graph: GraphData;
  labels: Uint32Array;
  numClasses: number;
  nodeNames: string[];
}

/**
 * Karate Club Dataset
 *
 * Classic social network dataset showing the social ties
 * between members of a university karate club.
 *
 * The club eventually split into two factions:
 * - Faction 0: Members loyal to Mr. Hi (instructor)
 * - Faction 1: Members loyal to John A. (administrator)
 */
export class KarateClub {
  /**
   * Load the Karate Club dataset
   *
   * The network itself (34 members, 78 friendships, the club each joined) is the real,
   * published data and is bundled: no network access.
   *
   * @param numFeatures Number of features per node (default: 34, one-hot identity
   *   features that carry no label information). With any other value the features are
   *   random numbers GENERATED FROM THE LABELS: a model can read the label straight
   *   from them, so accuracy measured with such features says nothing about the model.
   *   Use them for demos only.
   * @returns KarateClubData with graph, labels, and metadata
   */
  static load(numFeatures: number = 34): KarateClubData {
    // Node labels: the club each member joined after the split
    // (0 = Mr. Hi's, 1 = John A.'s), 17 members each. Member 8 supported John A. but
    // joined Mr. Hi's club; the standard labels (NetworkX "club") record the club joined.
    const labels = new Uint32Array([
      0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    ]);

    // Edge list (0-indexed)
    const edges: [number, number][] = [
      [0, 1], [0, 2], [0, 3], [0, 4], [0, 5], [0, 6], [0, 7], [0, 8], [0, 10], [0, 11], [0, 12], [0, 13], [0, 17], [0, 19], [0, 21], [0, 31],
      [1, 2], [1, 3], [1, 7], [1, 13], [1, 17], [1, 19], [1, 21], [1, 30],
      [2, 3], [2, 7], [2, 8], [2, 9], [2, 13], [2, 27], [2, 28], [2, 32],
      [3, 7], [3, 12], [3, 13],
      [4, 6], [4, 10],
      [5, 6], [5, 10], [5, 16],
      [6, 16],
      [8, 30], [8, 32], [8, 33],
      [9, 33],
      [13, 33],
      [14, 32], [14, 33],
      [15, 32], [15, 33],
      [18, 32], [18, 33],
      [19, 33],
      [20, 32], [20, 33],
      [22, 32], [22, 33],
      [23, 25], [23, 27], [23, 29], [23, 32], [23, 33],
      [24, 25], [24, 27], [24, 31],
      [25, 31],
      [26, 29], [26, 33],
      [27, 33],
      [28, 31], [28, 33],
      [29, 32], [29, 33],
      [30, 32], [30, 33],
      [31, 32], [31, 33],
      [32, 33],
    ];

    const numNodes = 34;
    const numEdges = edges.length;

    // Create bidirectional edge index
    const srcEdges: number[] = [];
    const tgtEdges: number[] = [];
    for (const [src, tgt] of edges) {
      srcEdges.push(src, tgt);
      tgtEdges.push(tgt, src);
    }
    const edgeIndex = new Uint32Array([...srcEdges, ...tgtEdges]);

    // Generate node features
    // Option 1: One-hot encoding (each node has unique feature)
    // Option 2: Random features
    const features = new Float32Array(numNodes * numFeatures);

    if (numFeatures === numNodes) {
      // One-hot encoding
      for (let i = 0; i < numNodes; i++) {
        features[i * numFeatures + i] = 1;
      }
    } else {
      // Random features with label information
      for (let i = 0; i < numNodes; i++) {
        for (let f = 0; f < numFeatures; f++) {
          // Add some structure based on label
          if (f < numFeatures / 2) {
            features[i * numFeatures + f] = labels[i] === 0 ? Math.random() * 0.5 + 0.5 : Math.random() * 0.5;
          } else {
            features[i * numFeatures + f] = labels[i] === 1 ? Math.random() * 0.5 + 0.5 : Math.random() * 0.5;
          }
        }
      }
    }

    const graph = new GraphData({
      x: features,
      numNodes,
      numFeatures,
      edgeIndex,
      numEdges: srcEdges.length,
    });

    // Node names
    const nodeNames = [
      'Mr. Hi', 'Actor 2', 'Actor 3', 'Actor 4', 'Actor 5',
      'Actor 6', 'Actor 7', 'Actor 8', 'Actor 9', 'Actor 10',
      'Actor 11', 'Actor 12', 'Actor 13', 'Actor 14', 'Actor 15',
      'Actor 16', 'Actor 17', 'Actor 18', 'Actor 19', 'Actor 20',
      'Actor 21', 'Actor 22', 'Actor 23', 'Actor 24', 'Actor 25',
      'Actor 26', 'Actor 27', 'Actor 28', 'Actor 29', 'Actor 30',
      'Actor 31', 'Actor 32', 'Actor 33', 'John A.',
    ];

    return {
      graph,
      labels,
      numClasses: 2,
      nodeNames,
    };
  }

  /**
   * Get dataset statistics
   */
  static info(): {
    numNodes: number;
    numEdges: number;
    numClasses: number;
    description: string;
  } {
    return {
      numNodes: 34,
      numEdges: 78,
      numClasses: 2,
      description: "Zachary's Karate Club social network (1977)",
    };
  }
}
