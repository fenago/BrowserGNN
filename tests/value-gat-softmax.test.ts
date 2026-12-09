/**
 * Value tests: GAT attention softmax must be finite and correct at any feature scale.
 *
 * The softmax over a node's incoming edges has to subtract that node's own maximum
 * score before exponentiating. Subtracting a constant overflows Float32 once a score
 * passes about 98 and underflows to an all-zero row for very negative scores.
 */
import { describe, it, expect } from 'vitest';
import { GraphData, GATConv } from '../src';
import { loadGolden, goldenGraph, setParams, maxRelDiff } from './value-helpers';

// Float32 output against a float64 reference, relative to max(1, |expected|).
// At scale 1000 the attention scores are of order 1e3 to 1e4, where one Float32 rounding
// step is about 1e-3 and shifts an unsaturated softmax weight by a similar relative
// amount, so the tolerance is one decade looser there (measured worst case: 9.9e-6).
const REL_TOL = 1e-5;
const relTol = (scale: number) => (scale >= 1000 ? 1e-4 : REL_TOL);
const SCALES = [1, 50, 1000];

describe('GATConv softmax: hand-computed 3-node cycle', () => {
  // Edges 0->1, 1->2, 2->0 (self-loops are added by the layer).
  // W = I and att_src = att_dst = [1, 1], so score(src -> dst) = sum(x_src) + sum(x_dst).
  // x0 = [s, 0], x1 = [0, s], x2 = [s, s]  =>  row sums s, s, 2s. All scores are positive.
  //   node 0: from 2 (3s) and self (2s)  -> weights [sig(s), 1 - sig(s)] -> [s, s * sig(s)]
  //   node 1: from 0 (2s) and self (2s)  -> weights [1/2, 1/2]           -> [s/2, s/2]
  //   node 2: from 1 (3s) and self (4s)  -> weights [1 - sig(s), sig(s)] -> [s * sig(s), s]
  for (const s of SCALES) {
    it(`feature scale ${s}`, () => {
      const g = new GraphData({
        x: [s, 0, 0, s, s, s],
        numNodes: 3,
        numFeatures: 2,
        edgeIndex: [0, 1, 2, /* dst */ 1, 2, 0],
        numEdges: 3,
      });
      const layer = new GATConv({ inChannels: 2, outChannels: 2, heads: 1 });
      layer.eval();
      setParams(layer, {
        weight: { shape: [2, 2], data: [1, 0, 0, 1] },
        att_src: { shape: [1, 2], data: [1, 1] },
        att_dst: { shape: [1, 2], data: [1, 1] },
        bias: { shape: [2], data: [0, 0] },
      });
      const y = Array.from(layer.forward(g).x.data);
      const sig = 1 / (1 + Math.exp(-s));
      const expected = [s, s * sig, s / 2, s / 2, s * sig, s];
      expect(y.every(Number.isFinite)).toBe(true);
      expect(maxRelDiff(y, expected)).toBeLessThan(relTol(s));
    });
  }

  it('large negative scores do not underflow to a zero row', () => {
    // Same graph with att = [-1, -1]: scores are -2s..-4s before LeakyReLU(0.2).
    // The weights are the same softmax with the sign flipped and scaled by 0.2:
    //   node 0: from 2 (-0.6s) and self (-0.4s) -> self gets sig(0.2s)
    //   node 1: tie                             -> [s/2, s/2]
    //   node 2: from 1 (-0.6s) and self (-0.8s) -> neighbor gets sig(0.2s)
    const s = 5000;
    const g = new GraphData({
      x: [s, 0, 0, s, s, s],
      numNodes: 3,
      numFeatures: 2,
      edgeIndex: [0, 1, 2, 1, 2, 0],
      numEdges: 3,
    });
    const layer = new GATConv({ inChannels: 2, outChannels: 2, heads: 1 });
    layer.eval();
    setParams(layer, {
      weight: { shape: [2, 2], data: [1, 0, 0, 1] },
      att_src: { shape: [1, 2], data: [-1, -1] },
      att_dst: { shape: [1, 2], data: [-1, -1] },
      bias: { shape: [2], data: [0, 0] },
    });
    const y = Array.from(layer.forward(g).x.data);
    // sig(0.2 * 5000) is 1 to double precision
    const expected = [s, 0, s / 2, s / 2, 0, s];
    expect(maxRelDiff(y, expected)).toBeLessThan(REL_TOL);
  });
});

describe('GATConv softmax: reference values at feature scales 1, 50 and 1000', () => {
  const golden = loadGolden();
  const cases = golden.cases.filter(c => c.name.startsWith('gat') && c.graph === 'base');
  for (const c of cases) {
    it(`${c.name} x${c.xScale}`, () => {
      const heads = c.params.att_src!.shape[0]!;
      const layer = new GATConv({
        inChannels: golden.F,
        outChannels: 3,
        heads,
        concat: c.name !== 'gat_mean',
      });
      layer.eval();
      setParams(layer, c.params);
      const y = Array.from(layer.forward(goldenGraph(golden, c)).x.data);
      expect(y.every(Number.isFinite)).toBe(true);
      expect(maxRelDiff(y, c.expected)).toBeLessThan(relTol(c.xScale));
    });
  }

  it('covers every scale', () => {
    for (const s of SCALES) {
      expect(cases.filter(c => c.xScale === s).length).toBeGreaterThanOrEqual(3);
    }
  });
});
