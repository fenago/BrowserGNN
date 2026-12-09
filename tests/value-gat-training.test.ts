/**
 * Value tests: training GATConv through the library Trainer.
 *
 *  - every analytic gradient (weight, both attention vectors, bias, input) equals the
 *    finite difference of a float64 reference loss, on a directed graph and on an
 *    undirected graph with one existing self-loop
 *  - attention dropout: the backward pass uses the mask of the forward pass
 *  - loss on Karate Club falls by at least half in 100 epochs
 */
import { describe, it, expect, vi, afterEach } from 'vitest';
import { GATConv, ReLU, Adam, Trainer, GNNModel, Tensor, GraphData } from '../src';
import { lcg, seedParameters } from './value-helpers';
import { karateGraph, KARATE_LABELS, KARATE_N } from './fixtures/karate';
import {
  type Problem, type GraphKind, type LayerSpec,
  testGraph, filler, pickProblems, checkGradients, newCheck, describeCheck, withSelfLoops, refLoss,
  REL_TOL, ABS_TOL, MIN_MARGIN,
} from './value-layer-reference';

const CLASSES = 3;
const F = 5;

type Variant = 'two-heads' | 'one-head-no-loops' | 'dropout';

function gatSpec(
  fill: (count: number, scale: number) => number[],
  o: { inC: number; outC: number; heads: number; concat: boolean; negativeSlope?: number; addSelfLoops?: boolean; bias?: boolean; dropout?: number }
): Extract<LayerSpec, { kind: 'gat' }> {
  const bias = o.bias ?? true;
  const params: Record<string, number[]> = {
    weight: fill(o.inC * o.heads * o.outC, 0.8),
    att_src: fill(o.heads * o.outC, 0.8),
    att_dst: fill(o.heads * o.outC, 0.8),
  };
  if (bias) params.bias = fill(o.concat ? o.heads * o.outC : o.outC, 0.5);
  return {
    kind: 'gat', inC: o.inC, outC: o.outC, heads: o.heads, concat: o.concat,
    negativeSlope: o.negativeSlope ?? 0.2, addSelfLoops: o.addSelfLoops ?? true, bias, dropout: o.dropout, params,
  };
}

function makeProblem(kind: GraphKind, variant: Variant, seed: number): Problem {
  const g = testGraph(kind);
  const fill = filler(seed);
  const rnd = lcg(seed + 1000);
  let layers: LayerSpec[];
  if (variant === 'two-heads') {
    // 2 heads concatenated, then 2 heads averaged
    layers = [
      gatSpec(fill, { inC: F, outC: 4, heads: 2, concat: true }),
      { kind: 'relu', params: {} },
      gatSpec(fill, { inC: 8, outC: CLASSES, heads: 2, concat: false }),
    ];
  } else if (variant === 'one-head-no-loops') {
    // other options: one head, no bias, slope 0.1, no added self-loops; then 3 heads averaged
    layers = [
      gatSpec(fill, { inC: F, outC: 4, heads: 1, concat: true, negativeSlope: 0.1, addSelfLoops: false, bias: false }),
      { kind: 'relu', params: {} },
      gatSpec(fill, { inC: 4, outC: CLASSES, heads: 3, concat: false, negativeSlope: 0.3 }),
    ];
  } else {
    layers = [
      gatSpec(fill, { inC: F, outC: 4, heads: 2, concat: true, dropout: 0.3 }),
      { kind: 'relu', params: {} },
      gatSpec(fill, { inC: 8, outC: CLASSES, heads: 2, concat: false, dropout: 0.3 }),
    ];
  }
  return {
    ...g, f: F,
    x: fill(g.n * F, 1),
    labels: Array.from({ length: g.n }, () => Math.floor(rnd() * CLASSES)),
    mask: Array.from({ length: g.n }, (_, i) => i % 5 !== 4 && i !== 2), // 7 of 10 nodes carry loss
    loss: 'cross_entropy',
    layers,
  };
}

// Entries per problem: weight + att_src + att_dst + bias of both layers, plus 50 inputs.
const ENTRIES: Record<Variant, number> = {
  'two-heads': (40 + 8 + 8 + 8) + (48 + 6 + 6 + 3) + 50,
  'one-head-no-loops': (20 + 4 + 4) + (36 + 9 + 9 + 3) + 50,
  'dropout': (40 + 8 + 8 + 8) + (48 + 6 + 6 + 3) + 50,
};

describe('GAT gradient check (analytic vs float64 finite differences)', () => {
  for (const kind of ['undirected-one-loop', 'directed'] as const) {
    for (const variant of ['two-heads', 'one-head-no-loops'] as const) {
      it(`${kind}, ${variant}: every parameter and input entry, 5 seeded problems`, () => {
        const { seeds, problems } = pickProblems(seed => makeProblem(kind, variant, seed), 5);
        const total = newCheck();
        for (const p of problems) checkGradients(p, total);
        console.log(describeCheck(`GAT ${kind} ${variant}`, seeds, total));
        expect(seeds.length).toBe(5);
        expect(total.entries).toBe(5 * ENTRIES[variant]);
        expect(total.relChecked).toBeGreaterThanOrEqual(300);
        expect(total.worstLossDiff).toBeLessThan(1e-6);
        expect(total.worstAbsSmall).toBeLessThan(ABS_TOL);
        expect(total.worstRel).toBeLessThan(REL_TOL);
      });
    }
  }
});

describe('GAT attention dropout', () => {
  afterEach(() => { vi.restoreAllMocks(); });

  it('backward uses the dropout mask of the forward pass (Math.random replaced by a seeded generator)', () => {
    const kind: GraphKind = 'undirected-one-loop';
    const DROP = 0.3;
    const total = newCheck();
    const used: number[] = [];
    let dropped = 0;
    let kept = 0;

    for (let seed = 1; used.length < 5 && seed <= 400; seed++) {
      const p = makeProblem(kind, 'dropout', seed);
      // The library draws one number per (edge, head), layer by layer, in edge order
      // (self-loops appended). Draw the same numbers here to give the reference its mask.
      const draw = lcg(seed + 2000);
      const edges = withSelfLoops(p.n, p.src, p.dst).src.length;
      for (const spec of p.layers) {
        if (spec.kind !== 'gat') continue;
        spec.dropScale = Array.from({ length: edges * spec.heads }, () => (draw() < DROP ? 0 : 1 / (1 - DROP)));
      }
      // Same rule as pickProblems: away from every kink, decided before comparing.
      if (refLoss(p).margin <= MIN_MARGIN) continue;
      used.push(seed);
      for (const spec of p.layers) if (spec.kind === 'gat') for (const v of spec.dropScale!) v === 0 ? dropped++ : kept++;

      let gen = lcg(seed + 2000);
      vi.spyOn(Math, 'random').mockImplementation(() => gen());
      checkGradients(p, total, () => { gen = lcg(seed + 2000); });
      vi.restoreAllMocks();
    }

    console.log(describeCheck(`GAT ${kind} dropout=0.3`, used, total) + ` dropped=${dropped} kept=${kept}`);
    expect(used.length).toBe(5);
    expect(total.entries).toBe(5 * ENTRIES.dropout);
    expect(dropped).toBeGreaterThan(100); // the mask really removed coefficients
    expect(total.worstLossDiff).toBeLessThan(1e-6);
    expect(total.worstAbsSmall).toBeLessThan(ABS_TOL);
    expect(total.worstRel).toBeLessThan(REL_TOL);
  });

  it('in eval mode no coefficient is dropped: output equals the dropout = 0 layer', () => {
    const g = testGraph('directed');
    const fill = filler(3);
    const x = fill(g.n * F, 1);
    const graph = new GraphData({ x, numNodes: g.n, numFeatures: F, edgeIndex: [...g.src, ...g.dst], numEdges: g.src.length });
    const plain = new GATConv({ inChannels: F, outChannels: 3, heads: 2 });
    const withDropout = new GATConv({ inChannels: F, outChannels: 3, heads: 2, dropout: 0.5 });
    for (const [name, p] of plain.namedParameters()) withDropout.namedParameters().get(name)!.tensor.data.set(p.tensor.data);
    withDropout.eval();
    expect(Array.from(withDropout.forward(graph).x.data)).toEqual(Array.from(plain.forward(graph).x.data));
  });
});

describe('GATConv.backward basics', () => {
  it('exposes weight, att_src, att_dst and bias as trainable variables that share memory with the layer', () => {
    const layer = new GATConv({ inChannels: 5, outChannels: 3, heads: 2 });
    const model = new GNNModel().addLayer(layer);
    const vars = model.getVariables();
    expect(vars.map(v => v.name)).toEqual(['weight', 'att_src', 'att_dst', 'bias']);
    expect(vars.map(v => v.shape)).toEqual([[5, 6], [2, 3], [2, 3], [6]]);
    expect(layer.getTrainableVariables()[1]).toBe(vars[1]);
    vars[1]!.data.data[0] = 7.25;
    expect(layer.namedParameters().get('att_src')!.tensor.data[0]).toBe(7.25);
  });

  it('backward before forward throws', () => {
    const layer = new GATConv({ inChannels: 1, outChannels: 1 });
    expect(() => layer.backward(new Tensor(new Float32Array([1]), [1, 1]))).toThrow(/forward\(\) before backward/);
  });

  it('a gradient of the wrong shape is rejected', () => {
    const layer = new GATConv({ inChannels: 2, outChannels: 2, heads: 2 });
    layer.forward(new GraphData({ x: [1, 0, 0, 1], numNodes: 2, numFeatures: 2, edgeIndex: [0, 1], numEdges: 1 }));
    expect(() => layer.backward(new Tensor(new Float32Array(4), [2, 2]))).toThrow(/expected gradient of shape \[2, 4\]/);
  });
});

describe('Karate Club with GATConv through the library Trainer', () => {
  const trainMask = KARATE_LABELS.map((_, i) => i % 2 === 0);
  const testMask = trainMask.map(m => !m);

  async function run(seed: number) {
    const l1 = new GATConv({ inChannels: KARATE_N, outChannels: 8, heads: 2 });
    const l2 = new GATConv({ inChannels: 16, outChannels: 2, heads: 1 });
    seedParameters([l1, l2], lcg(seed));
    const model = new GNNModel().addLayer(l1).addLayer(new ReLU()).addLayer(l2);
    const before = model.getVariables().map(v => Float32Array.from(v.data.data));
    const trainer = new Trainer({ optimizer: new Adam(model.getVariables(), { lr: 0.01 }), maxEpochs: 100, patience: 1000 });
    const graph = karateGraph();
    const history = await trainer.train(model, graph, KARATE_LABELS, trainMask);
    const moved = model.getVariables().map((v, k) => {
      let m = 0;
      for (let i = 0; i < v.size; i++) m = Math.max(m, Math.abs(v.data.data[i]! - before[k]![i]!));
      return m;
    });
    return {
      epochs: history.length,
      first: history[0]!.loss,
      last: history[history.length - 1]!.loss,
      testAcc: trainer.evaluate(model, graph, KARATE_LABELS, testMask).accuracy,
      moved,
    };
  }

  it('seeds 1 to 10: every run halves the loss, every parameter tensor moves, held-out accuracy beats the 53% majority class', async () => {
    const runs = [];
    for (let seed = 1; seed <= 10; seed++) runs.push(await run(seed));
    const ratio = runs.map(r => r.last / r.first);
    const acc = runs.map(r => r.testAcc);
    const mean = (a: number[]) => a.reduce((s, v) => s + v, 0) / a.length;
    const sd = (a: number[]) => Math.sqrt(mean(a.map(v => (v - mean(a)) ** 2)));
    console.log(
      `karate GAT seed 1: first=${runs[0]!.first.toFixed(4)} last=${runs[0]!.last.toFixed(4)}; 10 seeds: ` +
        `last/first mean=${mean(ratio).toFixed(3)} max=${Math.max(...ratio).toFixed(3)}; ` +
        `testAcc mean=${mean(acc).toFixed(3)} sd=${sd(acc).toFixed(3)} min=${Math.min(...acc).toFixed(3)} max=${Math.max(...acc).toFixed(3)}`
    );
    for (const r of runs) {
      expect(r.epochs).toBe(100);
      // weight, att_src, att_dst and bias of both layers all changed
      expect(r.moved.length).toBe(8);
      for (const m of r.moved) expect(m, `moved: ${r.moved.map(v => v.toExponential(1)).join(' ')}`).toBeGreaterThan(1e-3);
    }
    expect(Math.max(...ratio)).toBeLessThan(0.5);
    expect(mean(acc)).toBeGreaterThan(0.8);
  });
});
