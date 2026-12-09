/**
 * Zachary's Karate Club: 34 members, 78 undirected friendships, two factions.
 * Labels: 0 = instructor's faction, 1 = officer's faction (the standard "club" split).
 */
import { GraphData } from '../../src/core/graph';

export const KARATE_EDGES: [number, number][] = [
  [0,1],[0,2],[0,3],[0,4],[0,5],[0,6],[0,7],[0,8],[0,10],[0,11],[0,12],[0,13],[0,17],[0,19],[0,21],[0,31],
  [1,2],[1,3],[1,7],[1,13],[1,17],[1,19],[1,21],[1,30],[2,3],[2,7],[2,8],[2,9],[2,13],[2,27],[2,28],[2,32],
  [3,7],[3,12],[3,13],[4,6],[4,10],[5,6],[5,10],[5,16],[6,16],[8,30],[8,32],[8,33],[9,33],[13,33],[14,32],
  [14,33],[15,32],[15,33],[18,32],[18,33],[19,33],[20,32],[20,33],[22,32],[22,33],[23,25],[23,27],[23,29],
  [23,32],[23,33],[24,25],[24,27],[24,31],[25,31],[26,29],[26,33],[27,33],[28,31],[28,33],[29,32],[29,33],
  [30,32],[30,33],[31,32],[31,33],[32,33],
];

export const KARATE_LABELS = [
  0,0,0,0,0,0,0,0,0,1,0,0,0,0,1,1,0,0,1,0,1,0,1,1,1,1,1,1,1,1,1,1,1,1,
];

export const KARATE_N = 34;

/** Karate Club with one-hot node features (identity matrix), edges in both directions. */
export function karateGraph(): GraphData {
  const src: number[] = [];
  const dst: number[] = [];
  for (const [a, b] of KARATE_EDGES) {
    src.push(a, b);
    dst.push(b, a);
  }
  const x = new Float32Array(KARATE_N * KARATE_N);
  for (let i = 0; i < KARATE_N; i++) x[i * KARATE_N + i] = 1;
  return new GraphData({
    x,
    numNodes: KARATE_N,
    numFeatures: KARATE_N,
    edgeIndex: [...src, ...dst],
    numEdges: src.length,
  });
}
