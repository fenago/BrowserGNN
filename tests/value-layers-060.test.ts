/**
 * Value tests for the layers and pooling operators that arrived with the 0.6.0 work:
 * ChebConv, EdgeConv, TAGConv, GraphConv (R-GCN), TopKPool and GlobalPool.
 *
 * Inputs and parameters are fixed (tests/fixtures/layers_060_golden.json). The expected
 * outputs were computed in float64 by tests/fixtures/make_layers_060_golden.py, a NumPy
 * implementation written from the papers and PyTorch Geometric's documented semantics,
 * not by this library.
 *
 * Graphs (6 nodes, 4 features):
 *  - sym:          undirected 6-ring with one chord (14 directed edges)
 *  - base:         8 directed edges; node 5 has no incoming edge
 *  - partialLoops: the same plus one existing self-loop on node 2
 *
 * None of these layers has a backward pass: the last block checks that training a model
 * that contains one fails with a clear error instead of running without learning.
 */
import { describe, it, expect } from 'vitest';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import {
  GraphData, Tensor, ChebConv, EdgeConv, TAGConv, GraphConv, TopKPool, GlobalPool,
  GCNConv, GNNModel, Trainer, Adam,
} from '../src';
import type { Module } from '../src';
import { setParams, maxAbsDiff } from './value-helpers';

const TOL = 1e-5; // Float32 against float64; outputs of order 1 to 10, up to 4 chained products

interface Packed { shape: number[]; data: number[] }
interface LayerCase {
  name: string;
  graph: string;
  config: Record<string, unknown>;
  params: Record<string, Packed>;
  expected: Packed;
  edgeType?: number[];
}
interface PoolCase {
  name: string; graph: string; ratio: number; nonlinearity: 'tanh' | 'sigmoid';
  proj: Packed; scores: number[]; perm: number[]; x: Packed; src: number[]; dst: number[];
}
interface ReadoutCase {
  name: string; kind: 'mean' | 'max' | 'sum' | 'attention'; batched: boolean;
  batch: number[]; gate: number[]; expected: Packed;
}
interface Golden {
  N: number; F: number; x: number[];
  graphs: Record<string, [number[], number[]]>;
  cases: LayerCase[]; pools: PoolCase[]; readouts: ReadoutCase[];
}

const golden = JSON.parse(
  readFileSync(fileURLToPath(new URL('./fixtures/layers_060_golden.json', import.meta.url)), 'utf8')
) as Golden;

function graph(name: string): GraphData {
  const [src, dst] = golden.graphs[name]!;
  return new GraphData({
    x: golden.x, numNodes: golden.N, numFeatures: golden.F,
    edgeIndex: [...src, ...dst], numEdges: src.length,
  });
}

const dims = { inChannels: golden.F, outChannels: 3 };

function run(c: LayerCase): Tensor {
  let layer: Module;
  let out: GraphData;
  if (c.name.startsWith('cheb')) {
    const l = new ChebConv({ ...dims, ...(c.config as object) });
    layer = l; setParams(l, c.params); out = l.forward(graph(c.graph));
  } else if (c.name.startsWith('edge')) {
    const l = new EdgeConv({ ...dims, ...(c.config as object) });
    layer = l; setParams(l, c.params); out = l.forward(graph(c.graph));
  } else if (c.name.startsWith('tag')) {
    const l = new TAGConv({ ...dims, ...(c.config as object) });
    layer = l; setParams(l, c.params); out = l.forward(graph(c.graph));
  } else if (c.name.startsWith('rgcn')) {
    const l = new GraphConv({ ...dims, numRelations: 1, ...(c.config as object) });
    layer = l; setParams(l, c.params); out = l.forward(graph(c.graph), c.edgeType!);
  } else {
    throw new Error(`Unknown case ${c.name}`);
  }
  expect(layer.numParameters()).toBe(Object.values(c.params).reduce((n, p) => n + p.data.length, 0));
  return out.x;
}

describe('0.6.0 layers: forward pass against the float64 reference', () => {
  it('covers every layer on all three graphs', () => {
    for (const g of ['sym', 'base', 'partialLoops']) {
      for (const prefix of ['cheb_K1_sym', 'cheb_K3_sym', 'cheb_K4_sym', 'cheb_K3_rw', 'edge_max', 'edge_mean',
        'edge_sum', 'tag_K2_norm', 'tag_K2_raw', 'rgcn_mean', 'rgcn_sum', 'rgcn_max', 'rgcn_basis']) {
        expect(golden.cases.some(c => c.graph === g && c.name.startsWith(prefix)), `${prefix} on ${g}`).toBe(true);
      }
    }
    expect(golden.cases.length).toBe(39);
  });

  for (const c of golden.cases) {
    it(`${c.name} on ${c.graph}`, () => {
      const out = run(c);
      expect(out.shape).toEqual(c.expected.shape);
      expect(maxAbsDiff(out.data, c.expected.data)).toBeLessThan(TOL);
    });
  }
});

describe('ChebConv: properties that follow from the definition', () => {
  it('K = 1 ignores the graph: output is X W_0 + b', () => {
    const c = golden.cases.find(k => k.name.startsWith('cheb_K1') && k.graph === 'sym')!;
    const a = run(c);
    const b = run({ ...c, graph: 'base' });
    expect(maxAbsDiff(a.data, b.data)).toBe(0);
  });

  it('an existing self-loop does not change the output (the Laplacian is defined without them)', () => {
    const c = golden.cases.find(k => k.name.startsWith('cheb_K3_sym') && k.graph === 'base')!;
    const without = run(c);
    const withLoop = run({ ...c, graph: 'partialLoops' });
    expect(maxAbsDiff(without.data, withLoop.data)).toBeLessThan(1e-7);
  });

  it("normalization 'rw' differs from 'sym' on a graph with unequal degrees", () => {
    const c = golden.cases.find(k => k.name.startsWith('cheb_K3_rw') && k.graph === 'sym')!;
    const rw = run(c);
    const sym = run({ ...c, config: { ...c.config, normalization: 'sym' } });
    expect(maxAbsDiff(rw.data, sym.data)).toBeGreaterThan(1e-2);
  });
});

describe('TAGConv: one existing self-loop', () => {
  it('every node gets a self-loop, not only when the graph has none', () => {
    // With normalize = false and K = 1, W_0 = 0, W_1 = I, b = 0 the output is (A + I) X:
    // row i is x_i plus the features of the nodes that point at i.
    const layer = new TAGConv({ inChannels: golden.F, outChannels: golden.F, K: 1, normalize: false, bias: false });
    const eye = new Array(golden.F * golden.F).fill(0).map((_, i) => (i % (golden.F + 1) === 0 ? 1 : 0));
    setParams(layer, {
      weight_0: { shape: [golden.F, golden.F], data: new Array(golden.F * golden.F).fill(0) },
      weight_1: { shape: [golden.F, golden.F], data: eye },
    });
    const out = layer.forward(graph('partialLoops')).x;
    // node 5 has no incoming edge and no self-loop in the input: expected row is x_5 itself
    const x5 = golden.x.slice(5 * golden.F, 6 * golden.F);
    expect(maxAbsDiff(out.data.slice(5 * golden.F, 6 * golden.F), x5)).toBeLessThan(1e-7);
    // node 2 already has a self-loop and one incoming edge (1 -> 2): x_2 + x_1, the loop counted once
    const x2 = golden.x.slice(2 * golden.F, 3 * golden.F).map((v, f) => v + golden.x[1 * golden.F + f]!);
    expect(maxAbsDiff(out.data.slice(2 * golden.F, 3 * golden.F), x2)).toBeLessThan(1e-6);
  });
});

describe('TopKPool against the float64 reference', () => {
  for (const c of golden.pools) {
    it(`${c.name} on ${c.graph}`, () => {
      const pool = new TopKPool({ inChannels: golden.F, ratio: c.ratio, nonlinearity: c.nonlinearity });
      setParams(pool, { proj: c.proj });
      const r = pool.pool(graph(c.graph));
      expect(maxAbsDiff(r.scores, c.scores)).toBeLessThan(1e-6);
      expect(Array.from(r.perm)).toEqual(c.perm);
      expect(r.selectedIndices).toEqual(c.perm);
      expect(r.graph.numNodes).toBe(c.perm.length);
      expect(maxAbsDiff(r.graph.x.data, c.x.data)).toBeLessThan(1e-6);
      expect(r.graph.numEdges).toBe(c.src.length);
      expect(Array.from(r.graph.edgeIndex)).toEqual([...c.src, ...c.dst]);
      // forward() returns the same pooled graph
      expect(maxAbsDiff(pool.forward(graph(c.graph)).x.data, c.x.data)).toBeLessThan(1e-6);
    });
  }

  it('unpool puts the kept rows back and leaves the others at zero', () => {
    const c = golden.pools[0]!;
    const pool = new TopKPool({ inChannels: golden.F, ratio: c.ratio, nonlinearity: c.nonlinearity });
    setParams(pool, { proj: c.proj });
    const r = pool.pool(graph(c.graph));
    const back = pool.unpool(r.graph.x, r.perm, golden.N);
    const expected = new Array(golden.N * golden.F).fill(0);
    c.perm.forEach((node, i) => {
      for (let f = 0; f < golden.F; f++) expected[node * golden.F + f] = c.x.data[i * golden.F + f]!;
    });
    expect(maxAbsDiff(back.data, expected)).toBeLessThan(1e-6);
  });
});

describe('GlobalPool against the float64 reference', () => {
  const x = new Tensor(new Float32Array(golden.x), [golden.N, golden.F]);
  for (const c of golden.readouts) {
    it(c.name, () => {
      const batch = c.batched ? new Uint32Array(c.batch) : undefined;
      const out = c.kind === 'attention'
        ? GlobalPool.attention(x, new Tensor(new Float32Array(c.gate), [golden.N, 1]), batch)
        : GlobalPool[c.kind](x, batch);
      expect(out.shape).toEqual(c.expected.shape);
      expect(maxAbsDiff(out.data, c.expected.data)).toBeLessThan(1e-6);
    });
  }

  it('a large batch: 300,000 nodes in 3 graphs', () => {
    // node i has the single feature i % 7 and belongs to graph i % 3
    const n = 300_000;
    const data = new Float32Array(n);
    const batch = new Uint32Array(n);
    for (let i = 0; i < n; i++) { data[i] = i % 7; batch[i] = i % 3; }
    const big = new Tensor(data, [n, 1]);
    let s0 = 0;
    for (let i = 0; i < n; i += 3) s0 += i % 7;
    // sums stay below 2^24, so Float32 accumulation is exact
    expect(GlobalPool.sum(big, batch).data[0]).toBe(s0);
    expect(GlobalPool.mean(big, batch).data[0]).toBeCloseTo(s0 / 100_000, 5);
    expect(Array.from(GlobalPool.max(big, batch).data)).toEqual([6, 6, 6]);
  });
});

describe('0.6.0 layers have no backward pass: training fails loudly', () => {
  const layers: Array<[string, () => Module]> = [
    ['ChebConv', () => new ChebConv({ inChannels: 4, outChannels: 2 })],
    ['EdgeConv', () => new EdgeConv({ inChannels: 4, outChannels: 2 })],
    ['TAGConv', () => new TAGConv({ inChannels: 4, outChannels: 2 })],
    ['GraphConv', () => new GraphConv({ inChannels: 4, outChannels: 2, numRelations: 1 })],
    ['TopKPool', () => new TopKPool({ inChannels: 4 })],
  ];
  for (const [name, make] of layers) {
    it(`${name} in a GNNModel: train() throws and names the layer`, async () => {
      const model = new GNNModel()
        .addLayer(new GCNConv({ inChannels: 4, outChannels: 4 }))
        .addLayer(make() as never);
      const trainer = new Trainer({ optimizer: new Adam(model.getVariables(), { lr: 0.01 }), maxEpochs: 2 });
      const labels = [0, 1, 0, 1, 0, 1];
      const mask = new Array<boolean>(6).fill(true);
      await expect(trainer.train(model, graph('sym'), labels, mask)).rejects.toThrow(
        new RegExp(`${name} has no backward pass`)
      );
    });
  }
});
