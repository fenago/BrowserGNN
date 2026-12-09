/**
 * Value tests: forward pass of every layer variant against golden values.
 *
 * Inputs and weights are fixed (tests/fixtures/forward_golden.json). The expected
 * outputs were computed in float64 by tests/fixtures/make_forward_golden.py, a NumPy
 * implementation of PyTorch Geometric's documented semantics for each layer.
 *
 * Graphs (6 nodes, 4 features, directed):
 *  - base:         8 edges; node 5 has no incoming edge
 *  - partialLoops: the same plus one existing self-loop on node 2
 */
import { describe, it, expect } from 'vitest';
import { GraphData, GCNConv, GATConv, SAGEConv, GINConv } from '../src';
import type { Module } from '../src';
import { loadGolden, goldenGraph, setParams, maxAbsDiff, type GoldenCase } from './value-helpers';

const TOL = 1e-6; // Float32 against float64, outputs of order 1

const golden = loadGolden();

function buildLayer(c: GoldenCase): Module & { forward(g: GraphData): GraphData } {
  const inChannels = golden.F;
  const outChannels = 3;
  if (c.name.startsWith('gcn')) return new GCNConv({ inChannels, outChannels });
  if (c.name.startsWith('gat')) {
    return new GATConv({
      inChannels,
      outChannels,
      heads: c.params.att_src!.shape[0]!,
      concat: c.name !== 'gat_mean',
    });
  }
  if (c.name.startsWith('sage_')) {
    return new SAGEConv({ inChannels, outChannels, aggregator: c.name.slice(5) as 'mean' | 'max' | 'sum' | 'pool' });
  }
  if (c.name === 'gin') return new GINConv({ inChannels, outChannels, hiddenChannels: 5, epsilon: 0.3 });
  throw new Error(`Unknown golden case ${c.name}`);
}

describe('Forward pass golden values (feature scale 1)', () => {
  const cases = golden.cases.filter(c => c.xScale === 1);

  it('covers all 8 layer variants on both graphs', () => {
    const variants = ['gcn', 'gat_concat', 'gat_mean', 'sage_mean', 'sage_max', 'sage_sum', 'sage_pool', 'gin'];
    for (const graph of ['base', 'partialLoops']) {
      for (const v of variants) {
        expect(cases.some(c => c.name === v && c.graph === graph), `${v} on ${graph}`).toBe(true);
      }
    }
    expect(cases.some(c => c.name === 'gcn_bias')).toBe(true);
  });

  for (const c of cases) {
    it(`${c.name} on ${c.graph}`, () => {
      const layer = buildLayer(c);
      layer.eval();
      setParams(layer, c.params);
      const out = layer.forward(goldenGraph(golden, c)).x;
      expect(out.shape).toEqual(c.shape);
      expect(maxAbsDiff(out.data, c.expected)).toBeLessThan(TOL);
    });
  }
});

describe('Forward pass edge cases (hand-computed)', () => {
  it('GCN: an isolated node keeps only its own features', () => {
    // Nodes 0 and 1 are connected; node 2 has no edges. W = [[1, 2]], b = [0.5, -1].
    const g = new GraphData({ x: [1, 3, 5], numNodes: 3, numFeatures: 1, edgeIndex: [0, 1, 1, 0], numEdges: 2 });
    const layer = new GCNConv({ inChannels: 1, outChannels: 2 });
    setParams(layer, { weight: { shape: [1, 2], data: [1, 2] }, bias: { shape: [2], data: [0.5, -1] } });
    // degrees with self-loops: [2, 2, 1]; nodes 0 and 1 both aggregate (1 + 3) / 2 = 2; node 2 aggregates 5
    const expected = [2 * 1 + 0.5, 2 * 2 - 1, 2 * 1 + 0.5, 2 * 2 - 1, 5 * 1 + 0.5, 5 * 2 - 1];
    expect(maxAbsDiff(layer.forward(g).x.data, expected)).toBeLessThan(TOL);
  });

  it('GCN: a graph with no edges at all is a per-node linear map', () => {
    const g = new GraphData({ x: [1, -2, 0.5, 4], numNodes: 2, numFeatures: 2, edgeIndex: [], numEdges: 0 });
    const layer = new GCNConv({ inChannels: 2, outChannels: 1 });
    setParams(layer, { weight: { shape: [2, 1], data: [3, -1] }, bias: { shape: [1], data: [0.25] } });
    expect(maxAbsDiff(layer.forward(g).x.data, [1 * 3 + 2 + 0.25, 0.5 * 3 - 4 + 0.25])).toBeLessThan(TOL);
  });

  it('GCN: normalize=false sums neighbors and self without scaling', () => {
    const g = new GraphData({ x: [1, 3, 5], numNodes: 3, numFeatures: 1, edgeIndex: [0, 1, 1, 2, 1, 0, 2, 1], numEdges: 4 });
    const layer = new GCNConv({ inChannels: 1, outChannels: 1, normalize: false, bias: false });
    setParams(layer, { weight: { shape: [1, 1], data: [2] } });
    // path 0 - 1 - 2: sums are (1 + 3), (1 + 3 + 5), (3 + 5), times the weight 2
    expect(maxAbsDiff(layer.forward(g).x.data, [8, 18, 16])).toBeLessThan(TOL);
  });
});
