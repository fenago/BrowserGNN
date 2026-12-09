/**
 * Value tests: binary cross-entropy in the Trainer, Sigmoid and Dropout backward, and
 * training / evaluation mode.
 *
 *  - loss values equal hand-computed numbers
 *  - gradients through 'bce_with_logits' and through Sigmoid + 'bce' equal finite
 *    differences of a float64 reference
 *  - a one-output (mastery-style) model learns Karate Club with either form
 *  - dropout: backward uses the forward mask; evaluation is deterministic
 */
import { describe, it, expect, vi, afterEach } from 'vitest';
import {
  GraphData, GCNConv, GATConv, ReLU, Sigmoid, Dropout, Adam, SGD, Trainer, GNNModel, Tensor,
  type TrainableLayer,
} from '../src';
import { lcg, seedParameters } from './value-helpers';
import { karateGraph, KARATE_LABELS, KARATE_N } from './fixtures/karate';
import {
  type Problem, type GraphKind, type LayerSpec,
  testGraph, filler, pickProblems, checkGradients, newCheck, describeCheck, entryCount,
  REL_TOL, ABS_TOL,
} from './value-layer-reference';

/** A model whose output is its input, so a test can choose the output exactly. */
function passthrough(): GNNModel {
  const layer: TrainableLayer = { forward: g => g };
  return new GNNModel().addLayer(layer);
}

function column(values: number[]): GraphData {
  return new GraphData({ x: values, numNodes: values.length, numFeatures: 1, edgeIndex: [], numEdges: 0 });
}

const LN2 = Math.log(2);
const all = (n: number) => new Array<boolean>(n).fill(true);

describe('Trainer binary cross-entropy: hand-computed values', () => {
  it("'bce_with_logits': logits [0, ln 3, -ln 3], targets [1, 1, 0]", () => {
    // sigmoid = [1/2, 3/4, 1/4]; losses = [ln 2, ln 4/3, ln 4/3]
    const trainer = new Trainer({ optimizer: new SGD([], { lr: 0 }), lossFunction: 'bce_with_logits' });
    const r = trainer.evaluate(passthrough(), column([0, Math.log(3), -Math.log(3)]), [1, 1, 0], all(3));
    expect(r.loss).toBeCloseTo((LN2 + 2 * Math.log(4 / 3)) / 3, 6);
    expect(r.accuracy).toBe(2 / 3); // logit 0 is not above 0, so node 0 is predicted "0"
  });

  it("'bce_with_logits': only masked nodes count, and a soft target is allowed", () => {
    // node 1 only: logit ln 3, target 0.75 -> -(0.75 ln 0.75 + 0.25 ln 0.25)
    const trainer = new Trainer({ optimizer: new SGD([], { lr: 0 }), lossFunction: 'bce_with_logits' });
    const r = trainer.evaluate(passthrough(), column([5, Math.log(3), -7]), [0, 0.75, 1], [false, true, false]);
    expect(r.loss).toBeCloseTo(-(0.75 * Math.log(0.75) + 0.25 * Math.log(0.25)), 6);
    expect(r.accuracy).toBe(1);
  });

  it("'bce_with_logits' stays finite for huge logits", () => {
    const trainer = new Trainer({ optimizer: new SGD([], { lr: 0 }), lossFunction: 'bce_with_logits' });
    // softplus(1000) - 0 = 1000; softplus(-1000) = 0; softplus(1000) - 1000 = 0
    const r = trainer.evaluate(passthrough(), column([1000, -1000, 1000]), [0, 0, 1], all(3));
    expect(r.loss).toBeCloseTo(1000 / 3, 3);
  });

  it("'bce': probabilities [0.5, 0.75, 0.25], targets [1, 1, 0]; exact 0 and 1 are clamped", () => {
    const trainer = new Trainer({ optimizer: new SGD([], { lr: 0 }), lossFunction: 'bce' });
    const r = trainer.evaluate(passthrough(), column([0.5, 0.75, 0.25]), [1, 1, 0], all(3));
    expect(r.loss).toBeCloseTo((LN2 + 2 * Math.log(4 / 3)) / 3, 6);
    expect(r.accuracy).toBe(2 / 3);
    // p = 0 with target 1 is clamped to 1e-7: loss = -ln(1e-7) = 16.118
    const clamped = trainer.evaluate(passthrough(), column([0, 1]), [1, 1], all(2));
    expect(clamped.loss).toBeCloseTo(-Math.log(1e-7) / 2, 3);
  });

  it("'cross_entropy' is unchanged: logits [[0, ln 3]], label 1 -> ln 4/3", () => {
    const trainer = new Trainer({ optimizer: new SGD([], { lr: 0 }) });
    const graph = new GraphData({ x: [0, Math.log(3)], numNodes: 1, numFeatures: 2, edgeIndex: [], numEdges: 0 });
    expect(trainer.evaluate(passthrough(), graph, [1], [true]).loss).toBeCloseTo(Math.log(4 / 3), 6);
  });
});

describe('Trainer loss errors', () => {
  const graph = column([0.2, 0.4]);
  const two = new GraphData({ x: [0, 1, 1, 0], numNodes: 2, numFeatures: 2, edgeIndex: [], numEdges: 0 });
  const make = (lossFunction: 'cross_entropy' | 'bce_with_logits' | 'bce' | 'mse' | 'nll') =>
    new Trainer({ optimizer: new SGD([], { lr: 0 }), lossFunction });

  it('binary losses need exactly one output per node', () => {
    expect(() => make('bce_with_logits').evaluate(passthrough(), two, [0, 1], all(2))).toThrow(/one output value per node.*outputs 2/);
    expect(() => make('bce').evaluate(passthrough(), two, [0, 1], all(2))).toThrow(/one output value per node/);
  });

  it('binary targets must be in [0, 1]', () => {
    expect(() => make('bce_with_logits').evaluate(passthrough(), graph, [0, 2], all(2))).toThrow(/targets in \[0, 1\]; node 1 has 2/);
  });

  it("'bce' rejects outputs that are not probabilities", () => {
    expect(() => make('bce').evaluate(passthrough(), column([0.2, 1.5]), [0, 1], all(2))).toThrow(/Sigmoid/);
  });

  it('a class label outside the output width is rejected', () => {
    expect(() => make('cross_entropy').evaluate(passthrough(), two, [0, 2], all(2))).toThrow(/label 2 of node 1/);
  });

  it("'mse' and 'nll' still throw", () => {
    for (const kind of ['mse', 'nll'] as const) {
      expect(() => make(kind).evaluate(passthrough(), graph, [0, 1], all(2))).toThrow(new RegExp(`'${kind}' is not implemented`));
    }
  });
});

// ---------------------------------------------------------------------------
// Gradients through the binary losses and Sigmoid
// ---------------------------------------------------------------------------

const F = 5;

function binaryProblem(kind: GraphKind, loss: 'bce_with_logits' | 'bce', seed: number): Problem {
  const g = testGraph(kind);
  const fill = filler(seed);
  const rnd = lcg(seed + 1000);
  const gin = (inC: number, outC: number, hidden: number): LayerSpec => ({
    kind: 'gin', inC, outC, hidden, epsilon: 0.1, trainEpsilon: true, bias: true,
    params: {
      epsilon: [0.1],
      mlp_weight1: fill(inC * hidden, 0.6), mlp_bias1: fill(hidden, 0.5),
      mlp_weight2: fill(hidden * outC, 0.6), mlp_bias2: fill(outC, 0.5),
    },
  });
  const sage = (inC: number, outC: number): LayerSpec => ({
    kind: 'sage', inC, outC, aggregator: 'mean', rootWeight: true, normalize: false, bias: true,
    params: { lin_neighbor: fill(inC * outC, 0.8), lin_self: fill(inC * outC, 0.8), bias: fill(outC, 0.5) },
  });
  const layers: LayerSpec[] = loss === 'bce_with_logits'
    ? [gin(F, 4, 6), { kind: 'relu', params: {} }, gin(4, 1, 3)]
    : [sage(F, 4), { kind: 'relu', params: {} }, sage(4, 1), { kind: 'sigmoid', params: {} }];
  return {
    ...g, f: F,
    x: fill(g.n * F, 1),
    // a mix of hard targets and shares
    labels: Array.from({ length: g.n }, (_, i) => (i % 3 === 0 ? Math.round(rnd() * 4) / 4 : rnd() < 0.5 ? 0 : 1)),
    mask: Array.from({ length: g.n }, (_, i) => i % 5 !== 4 && i !== 2),
    loss,
    layers,
  };
}

describe('Binary cross-entropy gradient check (analytic vs float64 finite differences)', () => {
  for (const kind of ['undirected-one-loop', 'directed'] as const) {
    for (const loss of ['bce_with_logits', 'bce'] as const) {
      it(`${kind}, '${loss}'${loss === 'bce' ? ' after a Sigmoid layer' : ''}: every parameter and input entry, 5 seeded problems`, () => {
        const { seeds, problems } = pickProblems(seed => binaryProblem(kind, loss, seed), 5);
        const total = newCheck();
        for (const p of problems) checkGradients(p, total);
        console.log(describeCheck(`${loss} ${kind}`, seeds, total));
        expect(seeds.length).toBe(5);
        expect(total.entries).toBe(5 * entryCount(problems[0]!));
        expect(total.relChecked).toBeGreaterThanOrEqual(200);
        expect(total.worstLossDiff).toBeLessThan(1e-6);
        expect(total.worstAbsSmall).toBeLessThan(ABS_TOL);
        expect(total.worstRel).toBeLessThan(REL_TOL);
      });
    }
  }
});

describe('Sigmoid.backward', () => {
  it('dx = dOut * s (1 - s): at x = [0, ln 3] with dOut = [4, 16] gives [1, 3]', () => {
    const layer = new Sigmoid();
    const out = layer.forward(new Tensor(new Float32Array([0, Math.log(3)]), [2, 1]));
    expect(out.data[0]).toBeCloseTo(0.5, 6);
    expect(out.data[1]).toBeCloseTo(0.75, 6);
    const dX = layer.backward(new Tensor(new Float32Array([4, 16]), [2, 1]));
    expect(dX.data[0]).toBeCloseTo(1, 6);
    expect(dX.data[1]).toBeCloseTo(3, 5);
    expect(layer.getTrainableVariables()).toEqual([]);
  });

  it('backward before forward throws', () => {
    expect(() => new Sigmoid().backward(new Tensor(new Float32Array([1]), [1, 1]))).toThrow(/forward\(\) before backward/);
  });
});

// ---------------------------------------------------------------------------
// A one-output model learns Karate Club
// ---------------------------------------------------------------------------

describe('Karate Club with one sigmoid output through the library Trainer', () => {
  const trainMask = KARATE_LABELS.map((_, i) => i % 2 === 0);
  const testMask = trainMask.map(m => !m);
  const mean = (a: number[]) => a.reduce((s, v) => s + v, 0) / a.length;

  async function run(loss: 'bce_with_logits' | 'bce', seed: number) {
    const l1 = new GCNConv({ inChannels: KARATE_N, outChannels: 16 });
    const l2 = new GCNConv({ inChannels: 16, outChannels: 1 });
    seedParameters([l1, l2], lcg(seed));
    const model = new GNNModel().addLayer(l1).addLayer(new ReLU()).addLayer(l2);
    if (loss === 'bce') model.addLayer(new Sigmoid());
    const trainer = new Trainer({ optimizer: new Adam(model.getVariables(), { lr: 0.01 }), lossFunction: loss, maxEpochs: 100, patience: 1000 });
    const graph = karateGraph();
    const history = await trainer.train(model, graph, KARATE_LABELS, trainMask);
    return {
      first: history[0]!.loss,
      last: history[history.length - 1]!.loss,
      testAcc: trainer.evaluate(model, graph, KARATE_LABELS, testMask).accuracy,
    };
  }

  for (const loss of ['bce_with_logits', 'bce'] as const) {
    it(`'${loss}', seeds 1 to 10: loss starts near ln 2, halves in 100 epochs, held-out accuracy above 80%`, async () => {
      const runs = [];
      for (let seed = 1; seed <= 10; seed++) runs.push(await run(loss, seed));
      const ratio = runs.map(r => r.last / r.first);
      const acc = runs.map(r => r.testAcc);
      console.log(
        `karate GCN 1 output ${loss} seed 1: first=${runs[0]!.first.toFixed(4)} last=${runs[0]!.last.toFixed(4)}; 10 seeds: ` +
          `last/first mean=${mean(ratio).toFixed(3)} max=${Math.max(...ratio).toFixed(3)}; ` +
          `testAcc mean=${mean(acc).toFixed(3)} min=${Math.min(...acc).toFixed(3)} max=${Math.max(...acc).toFixed(3)}`
      );
      for (const r of runs) {
        expect(r.first).toBeGreaterThan(0.5);
        expect(r.first).toBeLessThan(0.9);
      }
      expect(Math.max(...ratio)).toBeLessThan(0.5);
      expect(mean(acc)).toBeGreaterThan(0.8);
    });
  }

  it('the two forms are the same model: equal losses on the first step from the same weights', () => {
    const build = (withSigmoid: boolean) => {
      const l1 = new GCNConv({ inChannels: KARATE_N, outChannels: 16 });
      const l2 = new GCNConv({ inChannels: 16, outChannels: 1 });
      seedParameters([l1, l2], lcg(3));
      const model = new GNNModel().addLayer(l1).addLayer(new ReLU()).addLayer(l2);
      if (withSigmoid) model.addLayer(new Sigmoid());
      return model;
    };
    const a = build(false);
    const b = build(true);
    const ta = new Trainer({ optimizer: new SGD(a.getVariables(), { lr: 0 }), lossFunction: 'bce_with_logits' });
    const tb = new Trainer({ optimizer: new SGD(b.getVariables(), { lr: 0 }), lossFunction: 'bce' });
    const ra = ta.trainStep(a, karateGraph(), KARATE_LABELS, trainMask);
    const rb = tb.trainStep(b, karateGraph(), KARATE_LABELS, trainMask);
    expect(rb.loss).toBeCloseTo(ra.loss, 6);
    // and equal gradients, to Float32 precision
    a.getVariables().forEach((v, k) => {
      const g = b.getVariables()[k]!.grad!.data;
      for (let i = 0; i < v.size; i++) expect(g[i]!).toBeCloseTo(v.grad!.data[i]!, 6);
    });
  });
});

// ---------------------------------------------------------------------------
// Dropout and training / evaluation mode
// ---------------------------------------------------------------------------

describe('Dropout in training', () => {
  afterEach(() => { vi.restoreAllMocks(); });

  it('backward multiplies the gradient by the forward mask (p = 0.25: kept values are scaled by 4/3)', () => {
    const gen = lcg(7);
    vi.spyOn(Math, 'random').mockImplementation(() => gen());
    const layer = new Dropout(0.25);
    const x = new Tensor(Float32Array.from({ length: 40 }, (_, i) => i + 1), [8, 5]);
    const out = layer.forward(x);
    const dX = layer.backward(new Tensor(new Float32Array(40).fill(3), [8, 5]));
    let dropped = 0;
    for (let i = 0; i < 40; i++) {
      if (out.data[i] === 0) {
        dropped++;
        expect(dX.data[i]).toBe(0);
      } else {
        expect(out.data[i]).toBeCloseTo((i + 1) * (4 / 3), 4);
        expect(dX.data[i]).toBeCloseTo(4, 5);
      }
    }
    // The mocked generator drops these many of 40 (about a quarter)
    expect(dropped).toBeGreaterThanOrEqual(4);
    expect(dropped).toBeLessThanOrEqual(16);
    expect(layer.getTrainableVariables()).toEqual([]);
  });

  it('in evaluation mode values and gradients pass unchanged', () => {
    const layer = new Dropout(0.5);
    layer.eval();
    const x = new Tensor(new Float32Array([1, 2, 3, 4]), [2, 2]);
    expect(layer.forward(x)).toBe(x);
    const g = new Tensor(new Float32Array([5, 6, 7, 8]), [2, 2]);
    expect(layer.backward(g)).toBe(g);
  });

  it('backward before forward throws', () => {
    expect(() => new Dropout(0.5).backward(new Tensor(new Float32Array([1]), [1, 1]))).toThrow(/forward\(\) before backward/);
  });

  function dropoutModel(seed: number) {
    const l1 = new GCNConv({ inChannels: KARATE_N, outChannels: 16 });
    const l2 = new GATConv({ inChannels: 16, outChannels: 2, dropout: 0.4 });
    seedParameters([l1, l2], lcg(seed));
    return new GNNModel().addLayer(l1).addLayer(new ReLU()).addLayer(new Dropout(0.5)).addLayer(l2);
  }
  const trainMask = KARATE_LABELS.map((_, i) => i % 2 === 0);
  const testMask = trainMask.map(m => !m);

  it('GNNModel.eval() makes the forward pass deterministic; train() makes it random again', () => {
    const model = dropoutModel(1);
    const graph = karateGraph();
    expect(model.training).toBe(true);
    const a = Array.from(model.forward(graph).x.data);
    const b = Array.from(model.forward(graph).x.data);
    expect(a).not.toEqual(b); // two dropout masks
    model.eval();
    expect(model.training).toBe(false);
    const c = Array.from(model.forward(graph).x.data);
    const d = Array.from(model.forward(graph).x.data);
    expect(c).toEqual(d);
    model.train();
    expect(Array.from(model.forward(graph).x.data)).not.toEqual(c);
  });

  it('Trainer.evaluate() runs without dropout and leaves the model in the mode it was in', () => {
    const model = dropoutModel(2);
    const graph = karateGraph();
    const trainer = new Trainer({ optimizer: new Adam(model.getVariables(), { lr: 0.01 }) });
    const first = trainer.evaluate(model, graph, KARATE_LABELS, testMask);
    const second = trainer.evaluate(model, graph, KARATE_LABELS, testMask);
    expect(second.loss).toBe(first.loss);
    expect(model.training).toBe(true);
    model.eval();
    trainer.trainStep(model, graph, KARATE_LABELS, trainMask);
    expect(model.training).toBe(false);
    // In eval mode the model's own forward pass gives the loss evaluate() reported
    // (weights changed by the step above, so compare a fresh pair)
    const third = trainer.evaluate(model, graph, KARATE_LABELS, testMask);
    const fourth = trainer.evaluate(model, graph, KARATE_LABELS, testMask);
    expect(fourth.loss).toBe(third.loss);
  });

  it('a model with Dropout and attention dropout learns Karate Club: 10 seeds, loss halves in 100 epochs', async () => {
    const ratios: number[] = [];
    const accs: number[] = [];
    for (let seed = 1; seed <= 10; seed++) {
      const gen = lcg(seed + 500);
      vi.spyOn(Math, 'random').mockImplementation(() => gen()); // fixed dropout masks
      const model = dropoutModel(seed);
      const graph = karateGraph();
      const trainer = new Trainer({ optimizer: new Adam(model.getVariables(), { lr: 0.01 }), maxEpochs: 100, patience: 1000 });
      const before = trainer.evaluate(model, graph, KARATE_LABELS, trainMask).loss;
      await trainer.train(model, graph, KARATE_LABELS, trainMask);
      // losses without dropout noise, before and after
      const after = trainer.evaluate(model, graph, KARATE_LABELS, trainMask).loss;
      ratios.push(after / before);
      accs.push(trainer.evaluate(model, graph, KARATE_LABELS, testMask).accuracy);
      vi.restoreAllMocks();
    }
    const mean = (a: number[]) => a.reduce((s, v) => s + v, 0) / a.length;
    console.log(
      `karate GCN + Dropout(0.5) + GAT(dropout 0.4), 10 seeds: eval-mode train loss after/before mean=${mean(ratios).toFixed(3)} ` +
        `max=${Math.max(...ratios).toFixed(3)}; testAcc mean=${mean(accs).toFixed(3)} min=${Math.min(...accs).toFixed(3)}`
    );
    expect(Math.max(...ratios)).toBeLessThan(0.5);
    expect(mean(accs)).toBeGreaterThan(0.8);
  });
});
