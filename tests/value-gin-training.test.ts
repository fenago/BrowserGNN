/**
 * Value tests: training GINConv through the library Trainer.
 *
 *  - every analytic gradient (both MLP weights and biases, epsilon, input) equals the
 *    finite difference of a float64 reference loss, on a directed graph and on an
 *    undirected graph with one existing self-loop
 *  - hand-computed gradients on a three-node graph
 *  - loss on Karate Club falls by at least half in 100 epochs
 */
import { describe, it, expect } from 'vitest';
import { GINConv, ReLU, Adam, Trainer, GNNModel, Tensor, GraphData } from '../src';
import { lcg, seedParameters } from './value-helpers';
import { karateGraph, KARATE_LABELS, KARATE_N } from './fixtures/karate';
import {
  type Problem, type GraphKind, type LayerSpec,
  testGraph, filler, pickProblems, checkGradients, newCheck, describeCheck, entryCount,
  REL_TOL, ABS_TOL,
} from './value-layer-reference';

const CLASSES = 3;
const F = 5;

function ginSpec(
  fill: (count: number, scale: number) => number[],
  o: { inC: number; outC: number; hidden: number; epsilon: number; trainEpsilon: boolean; bias: boolean }
): Extract<LayerSpec, { kind: 'gin' }> {
  const params: Record<string, number[]> = {};
  if (o.trainEpsilon) params.epsilon = [o.epsilon];
  params.mlp_weight1 = fill(o.inC * o.hidden, 0.6);
  if (o.bias) params.mlp_bias1 = fill(o.hidden, 0.5);
  params.mlp_weight2 = fill(o.hidden * o.outC, 0.6);
  if (o.bias) params.mlp_bias2 = fill(o.outC, 0.5);
  return { kind: 'gin', ...o, params };
}

type Variant = 'trainable-epsilon' | 'fixed-epsilon-no-bias';

function makeProblem(kind: GraphKind, variant: Variant, seed: number): Problem {
  const g = testGraph(kind);
  const fill = filler(seed);
  const rnd = lcg(seed + 1000);
  const layers: LayerSpec[] = variant === 'trainable-epsilon'
    ? [
        // epsilon trainable in both layers, away from its default of 0
        ginSpec(fill, { inC: F, outC: 4, hidden: 6, epsilon: 0.3, trainEpsilon: true, bias: true }),
        { kind: 'relu', params: {} },
        ginSpec(fill, { inC: 4, outC: CLASSES, hidden: 5, epsilon: -0.2, trainEpsilon: true, bias: true }),
      ]
    : [
        // epsilon fixed (a buffer, not trained) and no biases, then the default layer
        ginSpec(fill, { inC: F, outC: 4, hidden: 6, epsilon: 0.5, trainEpsilon: false, bias: false }),
        { kind: 'relu', params: {} },
        ginSpec(fill, { inC: 4, outC: CLASSES, hidden: CLASSES, epsilon: 0, trainEpsilon: true, bias: true }),
      ];
  return {
    ...g, f: F,
    x: fill(g.n * F, 1),
    labels: Array.from({ length: g.n }, () => Math.floor(rnd() * CLASSES)),
    mask: Array.from({ length: g.n }, (_, i) => i % 5 !== 4 && i !== 2),
    loss: 'cross_entropy',
    layers,
  };
}

describe('GIN gradient check (analytic vs float64 finite differences)', () => {
  for (const kind of ['undirected-one-loop', 'directed'] as const) {
    for (const variant of ['trainable-epsilon', 'fixed-epsilon-no-bias'] as const) {
      it(`${kind}, ${variant}: every parameter and input entry, 5 seeded problems`, () => {
        const { seeds, problems } = pickProblems(seed => makeProblem(kind, variant, seed), 5);
        const total = newCheck();
        for (const p of problems) checkGradients(p, total);
        console.log(describeCheck(`GIN ${kind} ${variant}`, seeds, total));
        expect(seeds.length).toBe(5);
        expect(total.entries).toBe(5 * entryCount(problems[0]!));
        // epsilon is checked wherever it is trainable: 2 layers or 1 layer, 5 problems
        expect(total.perParam['gin.epsilon']).toBe(variant === 'trainable-epsilon' ? 10 : 5);
        expect(total.relChecked).toBeGreaterThanOrEqual(300);
        expect(total.worstLossDiff).toBeLessThan(1e-6);
        expect(total.worstAbsSmall).toBeLessThan(ABS_TOL);
        expect(total.worstRel).toBeLessThan(REL_TOL);
      });
    }
  }
});

describe('GINConv.backward hand-computed', () => {
  // Edges 0 -> 2 and 1 -> 2; one feature; x = [1, 3, 5]; eps = 0.5.
  // combined = 1.5 x + neighbours = [1.5, 4.5, 11.5]
  // hidden   = relu(combined * [1, -1]) = [[1.5, 0], [4.5, 0], [11.5, 0]]
  // out      = hidden . [2, 7] = [3, 9, 23]
  function make(trainEpsilon: boolean) {
    const layer = new GINConv({ inChannels: 1, outChannels: 1, hiddenChannels: 2, epsilon: 0.5, trainEpsilon, bias: false });
    layer.namedParameters().get('mlp_weight1')!.tensor.data.set([1, -1]);
    layer.namedParameters().get('mlp_weight2')!.tensor.data.set([2, 7]);
    return layer;
  }
  const graph = () => new GraphData({ x: [1, 3, 5], numNodes: 3, numFeatures: 1, edgeIndex: [0, 1, 2, 2], numEdges: 2 });
  const ones = () => new Tensor(new Float32Array([1, 1, 1]), [3, 1]);

  it('trainable epsilon: gradients of both weights, epsilon and the input', () => {
    const layer = make(true);
    expect(Array.from(layer.forward(graph()).x.data)).toEqual([3, 9, 23]);
    const dX = layer.backward(ones());
    const g = Object.fromEntries(layer.getTrainableVariables().map(v => [v.name, Array.from(v.grad!.data)]));
    // dW2 = column sums of hidden; the second hidden unit is clipped, so it gets nothing
    expect(g.mlp_weight2).toEqual([17.5, 0]);
    // dpre = [2, 0] per node; dW1 = sum of combined * dpre
    expect(g.mlp_weight1).toEqual([35, 0]);
    // dcombined = 2 per node; deps = sum of 2 * x = 18
    expect(g.epsilon).toEqual([18]);
    // dX = 1.5 * 2 for itself, plus 2 from node 2 for each of its two sources
    expect(Array.from(dX.data)).toEqual([5, 5, 3]);
  });

  it('fixed epsilon is not a trainable variable and is not changed by training', () => {
    const layer = make(false);
    expect(layer.getTrainableVariables().map(v => v.name)).toEqual(['mlp_weight1', 'mlp_weight2']);
    expect(Array.from(layer.forward(graph()).x.data)).toEqual([3, 9, 23]);
    expect(Array.from(layer.backward(ones()).data)).toEqual([5, 5, 3]);
  });

  it('default layer exposes epsilon, both weights and both biases, sharing memory with the layer', () => {
    const layer = new GINConv({ inChannels: 3, outChannels: 2 });
    const vars = layer.getTrainableVariables();
    expect(vars.map(v => v.name)).toEqual(['epsilon', 'mlp_weight1', 'mlp_bias1', 'mlp_weight2', 'mlp_bias2']);
    expect(layer.getTrainableVariables()[0]).toBe(vars[0]);
    vars[0]!.data.data[0] = 0.75;
    expect(layer.namedParameters().get('epsilon')!.tensor.data[0]).toBe(0.75);
  });

  it('backward before forward throws', () => {
    const layer = new GINConv({ inChannels: 1, outChannels: 1 });
    expect(() => layer.backward(ones())).toThrow(/forward\(\) before backward/);
  });
});

describe('Karate Club with GINConv through the library Trainer', () => {
  const trainMask = KARATE_LABELS.map((_, i) => i % 2 === 0);
  const testMask = trainMask.map(m => !m);
  const mean = (a: number[]) => a.reduce((s, v) => s + v, 0) / a.length;
  const sd = (a: number[]) => Math.sqrt(mean(a.map(v => (v - mean(a)) ** 2)));

  // The second layer's MLP gets 16 hidden units. With the default (hiddenChannels =
  // outChannels = 2) the only path to the output is two ReLU units, and at some
  // initializations both are off for every node: see the last test.
  async function run(seed: number, hidden2 = 16) {
    const l1 = new GINConv({ inChannels: KARATE_N, outChannels: 16 });
    const l2 = new GINConv({ inChannels: 16, outChannels: 2, hiddenChannels: hidden2 });
    seedParameters([l1, l2], lcg(seed)); // 1-D parameters (biases and epsilon) start at 0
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
      epsilon: [l1, l2].map(l => l.namedParameters().get('epsilon')!.tensor.data[0]!),
    };
  }

  it('seeds 1 to 10: every run halves the loss, every parameter tensor (epsilon included) moves', async () => {
    const runs = [];
    for (let seed = 1; seed <= 10; seed++) runs.push(await run(seed));
    const ratio = runs.map(r => r.last / r.first);
    const acc = runs.map(r => r.testAcc);
    console.log(
      `karate GIN seed 1: first=${runs[0]!.first.toFixed(4)} last=${runs[0]!.last.toFixed(4)} ` +
        `epsilon=[${runs[0]!.epsilon.map(v => v.toFixed(3)).join(', ')}]; 10 seeds: ` +
        `last/first mean=${mean(ratio).toFixed(3)} max=${Math.max(...ratio).toFixed(3)}; ` +
        `testAcc mean=${mean(acc).toFixed(3)} sd=${sd(acc).toFixed(3)} min=${Math.min(...acc).toFixed(3)} max=${Math.max(...acc).toFixed(3)}`
    );
    for (const r of runs) {
      expect(r.epochs).toBe(100);
      expect(r.moved.length).toBe(10);
      for (const m of r.moved) expect(m, `moved: ${r.moved.map(v => v.toExponential(1)).join(' ')}`).toBeGreaterThan(1e-4);
    }
    expect(Math.max(...ratio)).toBeLessThan(0.5);
    // Held-out accuracy is reported, and must beat the 53% majority class on average.
    expect(mean(acc)).toBeGreaterThan(0.53);
  });

  it('default hidden width of 2 in the output layer: most seeds learn, some do not (a 2-unit ReLU bottleneck can start dead)', async () => {
    const runs = [];
    for (let seed = 1; seed <= 10; seed++) runs.push(await run(seed, 2));
    const ratio = runs.map(r => r.last / r.first);
    const dead = runs.filter(r => r.moved.slice(0, 9).every(m => m === 0)).length;
    console.log(
      `karate GIN, default hiddenChannels=2 in the output layer: last/first per seed=[${ratio.map(v => v.toFixed(3)).join(', ')}]; ` +
        `${ratio.filter(v => v < 0.5).length}/10 seeds halve the loss; ${dead} start with both hidden units off for every node ` +
        `(zero gradient everywhere except the output bias)`
    );
    // Measured: 8 of 10 seeds halve the loss; seed 2 is dead from the start (ratio 0.998)
    // and seed 6 learns slowly (0.573). The gradients are the same ones the gradient
    // check verifies; the cause is the 2-unit bottleneck, so only a loose floor is pinned.
    expect(ratio.filter(v => v < 0.5).length).toBeGreaterThanOrEqual(7);
    expect(dead).toBeLessThanOrEqual(2);
  });
});
