/**
 * Value tests: training SAGEConv through the library Trainer.
 *
 *  - every analytic gradient equals the finite difference of a float64 reference loss,
 *    for all four aggregators (mean, sum, max, pool), with and without the root weight,
 *    bias and L2 normalization, on a directed graph and on an undirected graph with one
 *    existing self-loop
 *  - hand-computed gradients on a three-node graph
 *  - loss on Karate Club falls by at least half in 100 epochs
 */
import { describe, it, expect } from 'vitest';
import { SAGEConv, ReLU, Adam, Trainer, GNNModel, Tensor, GraphData, type SAGEAggregator } from '../src';
import { lcg, seedParameters } from './value-helpers';
import { karateGraph, KARATE_LABELS, KARATE_N } from './fixtures/karate';
import {
  type Problem, type GraphKind, type LayerSpec,
  testGraph, filler, pickProblems, checkGradients, newCheck, describeCheck, entryCount,
  REL_TOL, ABS_TOL,
} from './value-layer-reference';

const CLASSES = 3;
const F = 5;

function sageSpec(
  fill: (count: number, scale: number) => number[],
  o: { inC: number; outC: number; aggregator: SAGEAggregator; rootWeight: boolean; normalize: boolean; bias: boolean }
): Extract<LayerSpec, { kind: 'sage' }> {
  const params: Record<string, number[]> = { lin_neighbor: fill(o.inC * o.outC, 0.8) };
  if (o.rootWeight) params.lin_self = fill(o.inC * o.outC, 0.8);
  if (o.bias) params.bias = fill(o.outC, 0.5);
  if (o.aggregator === 'pool') {
    params.pool_weight = fill(o.inC * o.inC, 0.8);
    params.pool_bias = fill(o.inC, 0.5);
  }
  return { kind: 'sage', ...o, params };
}

type Variant = 'root-then-normalized' | 'normalized-then-root';

function makeProblem(kind: GraphKind, aggregator: SAGEAggregator, variant: Variant, seed: number): Problem {
  const g = testGraph(kind);
  const fill = filler(seed);
  const rnd = lcg(seed + 1000);
  const first = variant === 'root-then-normalized'
    ? { rootWeight: true, normalize: false, bias: true }
    : { rootWeight: false, normalize: true, bias: false };
  const second = variant === 'root-then-normalized'
    ? { rootWeight: false, normalize: true, bias: true }
    : { rootWeight: true, normalize: false, bias: true };
  return {
    ...g, f: F,
    x: fill(g.n * F, 1),
    labels: Array.from({ length: g.n }, () => Math.floor(rnd() * CLASSES)),
    mask: Array.from({ length: g.n }, (_, i) => i % 5 !== 4 && i !== 2),
    loss: 'cross_entropy',
    layers: [
      sageSpec(fill, { inC: F, outC: 4, aggregator, ...first }),
      { kind: 'relu', params: {} },
      sageSpec(fill, { inC: 4, outC: CLASSES, aggregator, ...second }),
    ],
  };
}

describe('GraphSAGE gradient check (analytic vs float64 finite differences)', () => {
  for (const kind of ['undirected-one-loop', 'directed'] as const) {
    for (const aggregator of ['mean', 'sum', 'max', 'pool'] as const) {
      for (const variant of ['root-then-normalized', 'normalized-then-root'] as const) {
        it(`${kind}, ${aggregator}, ${variant}: every parameter and input entry, 5 seeded problems`, () => {
          const { seeds, problems } = pickProblems(seed => makeProblem(kind, aggregator, variant, seed), 5);
          const total = newCheck();
          for (const p of problems) checkGradients(p, total);
          console.log(describeCheck(`SAGE ${kind} ${aggregator} ${variant}`, seeds, total));
          expect(seeds.length).toBe(5);
          expect(total.entries).toBe(5 * entryCount(problems[0]!));
          expect(total.relChecked).toBeGreaterThanOrEqual(150);
          expect(total.worstLossDiff).toBeLessThan(1e-6);
          expect(total.worstAbsSmall).toBeLessThan(ABS_TOL);
          expect(total.worstRel).toBeLessThan(REL_TOL);
        });
      }
    }
  }
});

describe('SAGEConv.backward hand-computed', () => {
  // Edges 0 -> 2 and 1 -> 2; one feature; x = [1, 3, 5]; dOut = [1, 1, 1].
  const graph = () => new GraphData({ x: [1, 3, 5], numNodes: 3, numFeatures: 1, edgeIndex: [0, 1, 2, 2], numEdges: 2 });
  const ones = () => new Tensor(new Float32Array([1, 1, 1]), [3, 1]);
  const make = (aggregator: SAGEAggregator) => {
    const layer = new SAGEConv({ inChannels: 1, outChannels: 1, aggregator, bias: false });
    layer.namedParameters().get('lin_neighbor')!.tensor.data.set([2]);
    layer.namedParameters().get('lin_self')!.tensor.data.set([10]);
    return layer;
  };
  const grads = (layer: SAGEConv) => Object.fromEntries(layer.getTrainableVariables().map(v => [v.name, Array.from(v.grad!.data)]));

  it('mean: out = 10 x + 2 mean(neighbours)', () => {
    const layer = make('mean');
    expect(Array.from(layer.forward(graph()).x.data)).toEqual([10, 30, 54]); // node 2: 50 + 2 * (1 + 3) / 2
    const dX = layer.backward(ones());
    expect(Array.from(dX.data)).toEqual([11, 11, 10]); // 10 from self, plus 2 * 1/2 for the two sources
    expect(grads(layer)).toEqual({ lin_neighbor: [2], lin_self: [9] }); // agg = [0, 0, 2]; x sums to 9
  });

  it('sum: out = 10 x + 2 sum(neighbours)', () => {
    const layer = make('sum');
    expect(Array.from(layer.forward(graph()).x.data)).toEqual([10, 30, 58]);
    expect(Array.from(layer.backward(ones()).data)).toEqual([12, 12, 10]);
    expect(grads(layer)).toEqual({ lin_neighbor: [4], lin_self: [9] });
  });

  it('max: only the largest neighbour receives the neighbour gradient', () => {
    const layer = make('max');
    expect(Array.from(layer.forward(graph()).x.data)).toEqual([10, 30, 56]); // 50 + 2 * max(1, 3)
    expect(Array.from(layer.backward(ones()).data)).toEqual([10, 12, 10]);
    expect(grads(layer)).toEqual({ lin_neighbor: [3], lin_self: [9] });
  });

  it('pool: through the max, the ReLU and the projection', () => {
    const layer = make('pool');
    layer.namedParameters().get('pool_weight')!.tensor.data.set([-1]);
    layer.namedParameters().get('pool_bias')!.tensor.data.set([2]);
    // projections: relu(2 - 1) = 1 for node 0, relu(2 - 3) = 0 for node 1; max = 1
    expect(Array.from(layer.forward(graph()).x.data)).toEqual([10, 30, 52]);
    // neighbour gradient 2 reaches node 0 through pool_weight = -1
    expect(Array.from(layer.backward(ones()).data)).toEqual([8, 10, 10]);
    expect(grads(layer)).toEqual({ lin_neighbor: [1], lin_self: [9], pool_weight: [2], pool_bias: [2] });
  });

  it('normalize: a unit-length output has no gradient along itself', () => {
    const layer = new SAGEConv({ inChannels: 1, outChannels: 2, aggregator: 'sum', rootWeight: false, bias: false, normalize: true });
    layer.namedParameters().get('lin_neighbor')!.tensor.data.set([3, 4]);
    const out = layer.forward(graph()).x.data; // node 2: z = 4 * [3, 4] = [12, 16], |z| = 20
    expect(out[4]).toBeCloseTo(0.6, 6);
    expect(out[5]).toBeCloseTo(0.8, 6);
    // dOut for node 2 = [1, 0]: dz = ([1, 0] - [0.6, 0.8] * 0.6) / 20 = [0.032, -0.024]
    layer.backward(new Tensor(new Float32Array([0, 0, 0, 0, 1, 0]), [3, 2]));
    const g = layer.getTrainableVariables()[0]!.grad!.data; // agg = 4, so dW = 4 * dz
    expect(g[0]).toBeCloseTo(0.128, 6);
    expect(g[1]).toBeCloseTo(-0.096, 6);
  });

  it('backward before forward throws', () => {
    const layer = new SAGEConv({ inChannels: 1, outChannels: 1 });
    expect(() => layer.backward(ones())).toThrow(/forward\(\) before backward/);
  });

  it('trainable variables follow the configuration and share memory with the layer', () => {
    const names = (c: object) => new SAGEConv({ inChannels: 3, outChannels: 2, ...c }).getTrainableVariables().map(v => v.name);
    expect(names({})).toEqual(['lin_neighbor', 'lin_self', 'bias']);
    expect(names({ rootWeight: false, bias: false })).toEqual(['lin_neighbor']);
    expect(names({ aggregator: 'pool' })).toEqual(['lin_neighbor', 'lin_self', 'bias', 'pool_weight', 'pool_bias']);
    const layer = new SAGEConv({ inChannels: 3, outChannels: 2 });
    const v = layer.getTrainableVariables()[0]!;
    expect(layer.getTrainableVariables()[0]).toBe(v);
    v.data.data[0] = -4.5;
    expect(layer.namedParameters().get('lin_neighbor')!.tensor.data[0]).toBe(-4.5);
  });
});

describe('Karate Club with SAGEConv through the library Trainer', () => {
  const trainMask = KARATE_LABELS.map((_, i) => i % 2 === 0);
  const testMask = trainMask.map(m => !m);
  const mean = (a: number[]) => a.reduce((s, v) => s + v, 0) / a.length;
  const sd = (a: number[]) => Math.sqrt(mean(a.map(v => (v - mean(a)) ** 2)));

  async function run(aggregator: SAGEAggregator, seed: number) {
    const l1 = new SAGEConv({ inChannels: KARATE_N, outChannels: 16, aggregator });
    const l2 = new SAGEConv({ inChannels: 16, outChannels: 2, aggregator });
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

  for (const aggregator of ['mean', 'sum', 'max', 'pool'] as const) {
    it(`${aggregator}, seeds 1 to 10: every run halves the loss and every parameter tensor moves`, async () => {
      const runs = [];
      for (let seed = 1; seed <= 10; seed++) runs.push(await run(aggregator, seed));
      const ratio = runs.map(r => r.last / r.first);
      const acc = runs.map(r => r.testAcc);
      console.log(
        `karate SAGE ${aggregator} seed 1: first=${runs[0]!.first.toFixed(4)} last=${runs[0]!.last.toFixed(4)}; 10 seeds: ` +
          `last/first mean=${mean(ratio).toFixed(3)} max=${Math.max(...ratio).toFixed(3)}; ` +
          `testAcc mean=${mean(acc).toFixed(3)} sd=${sd(acc).toFixed(3)} min=${Math.min(...acc).toFixed(3)} max=${Math.max(...acc).toFixed(3)}`
      );
      for (const r of runs) {
        expect(r.epochs).toBe(100);
        // Every tensor must have moved. The smallest movement seen is the 2-value output
        // bias with the pool aggregator (9.9e-4, seed 8): its gradient is the sum of
        // (softmax - onehot) over balanced classes, which is small.
        for (const m of r.moved) expect(m, `moved: ${r.moved.map(v => v.toExponential(1)).join(' ')}`).toBeGreaterThan(1e-4);
      }
      expect(Math.max(...ratio)).toBeLessThan(0.5);
      // Held-out accuracy is reported, and must beat the 53% majority class on average.
      expect(mean(acc)).toBeGreaterThan(0.53);
    });
  }
});
