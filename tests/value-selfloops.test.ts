/**
 * Value tests: self-loop handling (GCNConv, GATConv, GraphData.addSelfLoops).
 *
 * PyTorch Geometric's GCNConv uses add_remaining_self_loops: a node that already has a
 * self-loop keeps one, and every other node gets one. A graph with a single existing
 * self-loop must therefore give the same result as if every node had one.
 */
import { describe, it, expect } from 'vitest';
import { GraphData, GCNConv, GATConv } from '../src';
import { loadGolden, goldenGraph, setParams, maxAbsDiff } from './value-helpers';

const TOL = 1e-5; // Float32 layer output against a float64 reference, values of order 1

// Path graph 0 - 1 - 2 (both directions) with ONE existing self-loop, on node 1.
function pathWithOneLoop(): GraphData {
  return new GraphData({
    x: [1, 2, 4],
    numNodes: 3,
    numFeatures: 1,
    edgeIndex: [0, 1, 1, 2, 1, /* dst */ 1, 0, 2, 1, 1],
    numEdges: 5,
  });
}

describe('GraphData.addSelfLoops', () => {
  it('adds exactly the missing self-loops and keeps existing edges', () => {
    const g = pathWithOneLoop().addSelfLoops();
    expect(g.numEdges).toBe(7);
    const pairs: string[] = [];
    for (let e = 0; e < g.numEdges; e++) pairs.push(`${g.edgeIndex[e]}>${g.edgeIndex[g.numEdges + e]}`);
    expect(pairs.slice(0, 5)).toEqual(['0>1', '1>0', '1>2', '2>1', '1>1']);
    expect(pairs.slice(5).sort()).toEqual(['0>0', '2>2']);
  });

  it('is idempotent', () => {
    const once = pathWithOneLoop().addSelfLoops();
    const twice = once.addSelfLoops();
    expect(twice.numEdges).toBe(once.numEdges);
    expect(Array.from(twice.edgeIndex)).toEqual(Array.from(once.edgeIndex));
  });
});

describe('GraphData.getNormalizedAdjacency with one existing self-loop', () => {
  it('equals D^-1/2 (A + I) D^-1/2 with a loop on every node', () => {
    const a = pathWithOneLoop().getNormalizedAdjacency().data;
    const r6 = 1 / Math.sqrt(6);
    // degrees with all self-loops: [2, 3, 2]
    const expected = [1 / 2, r6, 0, r6, 1 / 3, r6, 0, r6, 1 / 2];
    expect(maxAbsDiff(a, expected)).toBeLessThan(TOL);
  });
});

describe('GCNConv with one existing self-loop', () => {
  it('matches the hand-computed normalized sum', () => {
    const layer = new GCNConv({ inChannels: 1, outChannels: 1 });
    setParams(layer, { weight: { shape: [1, 1], data: [1] }, bias: { shape: [1], data: [0] } });
    const y = layer.forward(pathWithOneLoop()).x.data;
    // With a self-loop on every node the degrees are [2, 3, 2].
    const r6 = Math.sqrt(6);
    const expected = [1 / 2 + 2 / r6, 1 / r6 + 2 / 3 + 4 / r6, 2 / r6 + 4 / 2];
    expect(maxAbsDiff(y, expected)).toBeLessThan(TOL);
  });

  it('matches the reference on the 6-node graph with a loop on node 2', () => {
    const golden = loadGolden();
    const c = golden.cases.find(k => k.name === 'gcn' && k.graph === 'partialLoops')!;
    const layer = new GCNConv({ inChannels: golden.F, outChannels: 3 });
    setParams(layer, c.params);
    const y = layer.forward(goldenGraph(golden, c)).x.data;
    expect(maxAbsDiff(y, c.expected)).toBeLessThan(TOL);
  });
});

describe('GATConv with one existing self-loop', () => {
  it('with zero attention vectors averages over neighbors and self', () => {
    const layer = new GATConv({ inChannels: 1, outChannels: 1, heads: 1 });
    layer.eval();
    setParams(layer, {
      weight: { shape: [1, 1], data: [1] },
      att_src: { shape: [1, 1], data: [0] },
      att_dst: { shape: [1, 1], data: [0] },
      bias: { shape: [1], data: [0] },
    });
    const y = layer.forward(pathWithOneLoop()).x.data;
    // node 0: mean(x0, x1); node 1: mean(x0, x1, x2); node 2: mean(x1, x2)
    expect(maxAbsDiff(y, [1.5, 7 / 3, 3])).toBeLessThan(TOL);
  });

  for (const name of ['gat_concat', 'gat_mean']) {
    it(`${name} matches the reference on the 6-node graph with a loop on node 2`, () => {
      const golden = loadGolden();
      const c = golden.cases.find(k => k.name === name && k.graph === 'partialLoops' && k.xScale === 1)!;
      const layer = new GATConv({ inChannels: golden.F, outChannels: 3, heads: 2, concat: name === 'gat_concat' });
      layer.eval();
      setParams(layer, c.params);
      const y = layer.forward(goldenGraph(golden, c)).x.data;
      expect(maxAbsDiff(y, c.expected)).toBeLessThan(TOL);
    });
  }
});
