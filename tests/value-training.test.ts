/**
 * Value tests: training a GCN through the library Trainer.
 *
 *  - the analytic gradients equal finite differences of the loss
 *  - one Adam step moves each weight by the expected amount
 *  - loss on Karate Club falls by at least half in 100 epochs
 *  - layers with no backward pass fail loudly instead of silently not learning
 */
import { describe, it, expect } from 'vitest';
import { GraphData, GCNConv, GATConv, SAGEConv, GINConv, ReLU, Sigmoid, Adam, SGD, Trainer, GNNModel, Tensor } from '../src';
import { lcg, seedParameters } from './value-helpers';
import { karateGraph, KARATE_LABELS, KARATE_N } from './fixtures/karate';

// ---------------------------------------------------------------------------
// Float64 reference: 2-layer GCN + ReLU + masked mean cross-entropy, written with
// dense matrices and plain numbers, independent of the library's code path.
// ---------------------------------------------------------------------------

interface Problem {
  n: number;
  f: number;
  hidden: number;
  classes: number;
  src: number[];
  dst: number[];
  labels: number[];
  mask: boolean[];
  x: number[]; // n * f
  w1: number[]; // f * hidden
  b1: number[];
  w2: number[]; // hidden * classes
  b2: number[];
}

/** Dense A_hat[target][source] = 1 / sqrt(deg(source) deg(target)), one self-loop per node. */
function denseNormAdj(n: number, src: number[], dst: number[]): number[][] {
  const hasLoop = new Array<boolean>(n).fill(false);
  const s = [...src];
  const t = [...dst];
  for (let e = 0; e < src.length; e++) if (src[e] === dst[e]) hasLoop[src[e]!] = true;
  for (let i = 0; i < n; i++) if (!hasLoop[i]) { s.push(i); t.push(i); }
  const deg = new Array<number>(n).fill(0);
  for (const v of t) deg[v]!++;
  const a = Array.from({ length: n }, () => new Array<number>(n).fill(0));
  for (let e = 0; e < s.length; e++) a[t[e]!]![s[e]!]! += 1 / Math.sqrt(deg[s[e]!]! * deg[t[e]!]!);
  return a;
}

function refForward(p: Problem): { loss: number; minAbsPreact: number } {
  const a = denseNormAdj(p.n, p.src, p.dst);
  const layer = (inp: number[], inDim: number, w: number[], b: number[], outDim: number): number[] => {
    const xw = new Array<number>(p.n * outDim).fill(0);
    for (let i = 0; i < p.n; i++)
      for (let k = 0; k < inDim; k++)
        for (let o = 0; o < outDim; o++) xw[i * outDim + o]! += inp[i * inDim + k]! * w[k * outDim + o]!;
    const out = new Array<number>(p.n * outDim).fill(0);
    for (let i = 0; i < p.n; i++)
      for (let j = 0; j < p.n; j++) {
        const aij = a[i]![j]!;
        if (aij === 0) continue;
        for (let o = 0; o < outDim; o++) out[i * outDim + o]! += aij * xw[j * outDim + o]!;
      }
    for (let i = 0; i < p.n; i++) for (let o = 0; o < outDim; o++) out[i * outDim + o]! += b[o]!;
    return out;
  };
  const h1 = layer(p.x, p.f, p.w1, p.b1, p.hidden);
  const minAbsPreact = Math.min(...h1.map(Math.abs));
  const r = h1.map(v => Math.max(0, v));
  const z = layer(r, p.hidden, p.w2, p.b2, p.classes);
  let loss = 0;
  let count = 0;
  for (let i = 0; i < p.n; i++) {
    if (!p.mask[i]) continue;
    const row = z.slice(i * p.classes, (i + 1) * p.classes);
    const m = Math.max(...row);
    const lse = m + Math.log(row.reduce((acc, v) => acc + Math.exp(v - m), 0));
    loss += lse - row[p.labels[i]!]!;
    count++;
  }
  return { loss: loss / count, minAbsPreact };
}

/** Central finite difference of the reference loss with respect to one entry of one array. */
function fd(p: Problem, key: 'x' | 'w1' | 'b1' | 'w2' | 'b2', i: number, h = 1e-5): number {
  const arr = p[key];
  const old = arr[i]!;
  arr[i] = old + h;
  const lp = refForward(p).loss;
  arr[i] = old - h;
  const lm = refForward(p).loss;
  arr[i] = old;
  return (lp - lm) / (2 * h);
}

function makeProblem(kind: 'undirected-one-loop' | 'directed', seed: number): Problem {
  const rnd = lcg(seed);
  const n = 10, f = 5, hidden = 4, classes = 3;
  const src: number[] = [];
  const dst: number[] = [];
  if (kind === 'undirected-one-loop') {
    const pairs = [[0,1],[1,2],[2,3],[3,4],[4,5],[5,6],[6,7],[7,8],[8,9],[9,0],[0,5],[2,7],[3,8],[1,6]];
    for (const [a, b] of pairs) { src.push(a!, b!); dst.push(b!, a!); }
    src.push(3); dst.push(3); // the one existing self-loop
  } else {
    // Asymmetric: A_hat differs from its transpose, so a backward pass that forgets
    // the transpose fails here. Node 9 has no incoming edge.
    const arcs = [[0,1],[0,2],[1,2],[2,3],[3,1],[4,3],[4,5],[5,6],[6,4],[7,6],[7,8],[8,0],[9,8],[9,7],[2,5],[5,0]];
    for (const [a, b] of arcs) { src.push(a!); dst.push(b!); }
  }
  const u = (scale: number) => (rnd() * 2 - 1) * scale;
  return {
    n, f, hidden, classes, src, dst,
    labels: Array.from({ length: n }, () => Math.floor(rnd() * classes)),
    mask: Array.from({ length: n }, (_, i) => i % 5 !== 4 && i !== 2), // 7 of 10 nodes carry loss
    x: Array.from({ length: n * f }, () => u(1)),
    w1: Array.from({ length: f * hidden }, () => u(0.8)),
    b1: Array.from({ length: hidden }, () => u(0.5)),
    w2: Array.from({ length: hidden * classes }, () => u(0.8)),
    b2: Array.from({ length: classes }, () => u(0.5)),
  };
}

function buildModel(p: Problem) {
  const graph = new GraphData({
    x: p.x, numNodes: p.n, numFeatures: p.f, edgeIndex: [...p.src, ...p.dst], numEdges: p.src.length,
  });
  const l1 = new GCNConv({ inChannels: p.f, outChannels: p.hidden });
  const l2 = new GCNConv({ inChannels: p.hidden, outChannels: p.classes });
  l1.namedParameters().get('weight')!.tensor.data.set(p.w1);
  l1.namedParameters().get('bias')!.tensor.data.set(p.b1);
  l2.namedParameters().get('weight')!.tensor.data.set(p.w2);
  l2.namedParameters().get('bias')!.tensor.data.set(p.b2);
  const model = new GNNModel().addLayer(l1).addLayer(new ReLU()).addLayer(l2);
  return { graph, model, l1, l2 };
}

// Float32 limits what a relative comparison can resolve. The analytic gradients are
// stored in Float32 and carry an absolute error of a few 1e-8 (measured), so:
//  - every entry must agree with the float64 finite difference to 1e-7 absolute, and
//  - every entry of magnitude >= 1e-3 must also agree to 1e-4 relative.
// Entries below 1e-3 are still checked, by the absolute bound.
const REL_TOL = 1e-4;
const ABS_TOL = 1e-7;
const REL_FLOOR = 1e-3;

interface CheckResult { entries: number; relChecked: number; worstRel: number; worstAbs: number }

function compare(analytic: ArrayLike<number>, numeric: number[], into: CheckResult): void {
  for (let i = 0; i < numeric.length; i++) {
    const an = analytic[i]!;
    const num = numeric[i]!;
    const scale = Math.max(Math.abs(an), Math.abs(num));
    into.entries++;
    into.worstAbs = Math.max(into.worstAbs, Math.abs(an - num));
    if (scale < REL_FLOOR) continue;
    into.relChecked++;
    into.worstRel = Math.max(into.worstRel, Math.abs(an - num) / scale);
  }
}

describe('GNNModel accepts library layers', () => {
  it('addLayer(new GCNConv(...)) exposes weight and bias as trainable variables', () => {
    const layer = new GCNConv({ inChannels: 5, outChannels: 3 });
    const model = new GNNModel().addLayer(layer);
    const vars = model.getVariables();
    expect(vars.map(v => v.shape)).toEqual([[5, 3], [3]]);
    expect(model.numParameters()).toBe(18);
    // The variables share memory with the layer's parameters.
    vars[0]!.data.data[0] = 123.5;
    expect(layer.namedParameters().get('weight')!.tensor.data[0]).toBe(123.5);
  });
});

describe('GCN gradient check (analytic vs float64 finite differences)', () => {
  for (const kind of ['undirected-one-loop', 'directed'] as const) {
    it(`${kind}: every weight, bias and input entry, 5 seeded problems`, () => {
      const total: CheckResult = { entries: 0, relChecked: 0, worstRel: 0, worstAbs: 0 };
      let worstLossDiff = 0;
      const used: number[] = [];

      for (let seed = 1; used.length < 5 && seed <= 40; seed++) {
        const p = makeProblem(kind, seed);
        const ref = refForward(p);
        // Finite differences are only valid away from the ReLU kink. Seeds are chosen by
        // this rule alone (decided before any gradient is compared).
        if (ref.minAbsPreact <= 1e-3) continue;
        used.push(seed);

        // (1) Parameter gradients as the Trainer computes them. SGD with lr = 0 runs the
        // full step (forward, masked loss, backward) and leaves the weights untouched.
        const { graph, model } = buildModel(p);
        const vars = model.getVariables();
        const trainer = new Trainer({ optimizer: new SGD(vars, { lr: 0 }) });
        const { loss } = trainer.trainStep(model, graph, p.labels, p.mask);
        worstLossDiff = Math.max(worstLossDiff, Math.abs(loss - ref.loss));

        const keys = ['w1', 'b1', 'w2', 'b2'] as const;
        keys.forEach((key, k) => {
          const numeric = p[key].map((_, i) => fd(p, key, i));
          compare(vars[k]!.grad!.data, numeric, total);
        });

        // (2) Gradient with respect to the input features, returned by model.backward().
        // dLoss/dLogits = (softmax - onehot) / count on masked rows, zero elsewhere.
        const logits = model.forward(graph).x.data;
        const count = p.mask.filter(Boolean).length;
        const dOut = new Float32Array(p.n * p.classes);
        for (let i = 0; i < p.n; i++) {
          if (!p.mask[i]) continue;
          const row = Array.from(logits.slice(i * p.classes, (i + 1) * p.classes));
          const m = Math.max(...row);
          const z = row.reduce((acc, v) => acc + Math.exp(v - m), 0);
          for (let c = 0; c < p.classes; c++) {
            dOut[i * p.classes + c] = (Math.exp(row[c]! - m) / z - (c === p.labels[i] ? 1 : 0)) / count;
          }
        }
        const dX = model.backward(new Tensor(dOut, [p.n, p.classes]));
        expect(dX.shape).toEqual([p.n, p.f]);
        compare(dX.data, p.x.map((_, i) => fd(p, 'x', i)), total);
      }

      console.log(
        `gradcheck ${kind}: seeds=${used.join(',')} entries=${total.entries} ` +
          `worstAbs=${total.worstAbs.toExponential(2)} (all entries) ` +
          `worstRel=${total.worstRel.toExponential(2)} (${total.relChecked} entries with |grad| >= ${REL_FLOOR}) ` +
          `worst |loss - ref|=${worstLossDiff.toExponential(2)}`
      );
      expect(used.length).toBe(5);
      expect(total.entries).toBe(5 * 89); // 20 + 4 + 12 + 3 parameters and 50 inputs per problem
      expect(total.relChecked).toBeGreaterThanOrEqual(200);
      expect(worstLossDiff).toBeLessThan(1e-6);
      expect(total.worstAbs).toBeLessThan(ABS_TOL);
      expect(total.worstRel).toBeLessThan(REL_TOL);
    });
  }
});

describe('GCNConv.backward hand-computed (normalize=false, bias=false)', () => {
  it('path 0 - 1 - 2 with dOut = 1 everywhere', () => {
    const g = new GraphData({ x: [1, 3, 5], numNodes: 3, numFeatures: 1, edgeIndex: [0, 1, 1, 2, 1, 0, 2, 1], numEdges: 4 });
    const layer = new GCNConv({ inChannels: 1, outChannels: 1, normalize: false, bias: false });
    layer.namedParameters().get('weight')!.tensor.data.set([2]);
    const vars = layer.getTrainableVariables();
    expect(vars.length).toBe(1);
    layer.forward(g);
    const dX = layer.backward(new Tensor(new Float32Array([1, 1, 1]), [3, 1]));
    // out = (A + I) x w, so dOut/dx_j = w * (column sum of A + I) = 2 * [2, 3, 2]
    expect(Array.from(dX.data)).toEqual([4, 6, 4]);
    // dW = sum_j x_j * (column sum j) = 1*2 + 3*3 + 5*2
    expect(Array.from(vars[0]!.grad!.data)).toEqual([21]);
  });

  it('backward before forward throws', () => {
    const layer = new GCNConv({ inChannels: 1, outChannels: 1 });
    expect(() => layer.backward(new Tensor(new Float32Array([1]), [1, 1]))).toThrow(/forward\(\) before backward/);
  });
});

describe('Trainer updates the weights', () => {
  it('first Adam step moves every weight by lr against the sign of its gradient', () => {
    const p = makeProblem('undirected-one-loop', 6);
    const { graph, model } = buildModel(p);
    const vars = model.getVariables();
    const before = vars.map(v => Float32Array.from(v.data.data));
    const lr = 0.01;
    const trainer = new Trainer({ optimizer: new Adam(vars, { lr }) });
    trainer.trainStep(model, graph, p.labels, p.mask);
    // Adam's first step is lr * g / (|g| + eps): exactly lr in size when |g| >> eps = 1e-8.
    let compared = 0;
    vars.forEach((v, k) => {
      for (let i = 0; i < v.size; i++) {
        const g = v.grad!.data[i]!;
        if (Math.abs(g) < 1e-4) continue;
        compared++;
        expect(v.data.data[i]! - before[k]![i]!).toBeCloseTo(-lr * Math.sign(g), 5);
      }
    });
    expect(compared).toBeGreaterThanOrEqual(30);
  });
});

describe('Karate Club through the library Trainer', () => {
  const trainMask = KARATE_LABELS.map((_, i) => i % 2 === 0);
  const testMask = trainMask.map(m => !m);

  async function run(seed: number) {
    const l1 = new GCNConv({ inChannels: KARATE_N, outChannels: 16 });
    const l2 = new GCNConv({ inChannels: 16, outChannels: 2 });
    seedParameters([l1, l2], lcg(seed));
    const model = new GNNModel().addLayer(l1).addLayer(new ReLU()).addLayer(l2);
    const w0 = Float32Array.from(l1.namedParameters().get('weight')!.tensor.data);
    const trainer = new Trainer({
      optimizer: new Adam(model.getVariables(), { lr: 0.01 }),
      maxEpochs: 100,
      patience: 1000,
    });
    const graph = karateGraph();
    const history = await trainer.train(model, graph, KARATE_LABELS, trainMask);
    const w1 = l1.namedParameters().get('weight')!.tensor.data;
    let maxChange = 0;
    for (let i = 0; i < w0.length; i++) maxChange = Math.max(maxChange, Math.abs(w1[i]! - w0[i]!));
    const test = trainer.evaluate(model, graph, KARATE_LABELS, testMask);
    return {
      epochs: history.length,
      first: history[0]!.loss,
      last: history[history.length - 1]!.loss,
      trainAcc: history[history.length - 1]!.accuracy!,
      testAcc: test.accuracy,
      maxChange,
    };
  }

  it('seed 1: loss falls by at least 50% in 100 epochs and the weights move', async () => {
    const r = await run(1);
    console.log(`karate seed=1: first=${r.first.toFixed(4)} last=${r.last.toFixed(4)} trainAcc=${r.trainAcc.toFixed(3)} testAcc=${r.testAcc.toFixed(3)} maxWeightChange=${r.maxChange.toFixed(3)}`);
    expect(r.epochs).toBe(100);
    expect(r.first).toBeGreaterThan(0.5); // starts near ln 2 = 0.693
    expect(r.first).toBeLessThan(0.9);
    expect(r.last).toBeLessThan(0.5 * r.first);
    expect(r.maxChange).toBeGreaterThan(0.05);
  });

  it('seeds 1 to 10: every run halves the loss; mean held-out accuracy beats the 53% majority class', async () => {
    const runs = [];
    for (let seed = 1; seed <= 10; seed++) runs.push(await run(seed));
    const ratio = runs.map(r => r.last / r.first);
    const acc = runs.map(r => r.testAcc);
    const mean = (a: number[]) => a.reduce((s, v) => s + v, 0) / a.length;
    const sd = (a: number[]) => Math.sqrt(mean(a.map(v => (v - mean(a)) ** 2)));
    console.log(
      `karate 10 seeds: last/first mean=${mean(ratio).toFixed(3)} max=${Math.max(...ratio).toFixed(3)}; ` +
        `testAcc mean=${mean(acc).toFixed(3)} sd=${sd(acc).toFixed(3)} min=${Math.min(...acc).toFixed(3)} max=${Math.max(...acc).toFixed(3)}`
    );
    expect(Math.max(...ratio)).toBeLessThan(0.5);
    expect(mean(acc)).toBeGreaterThan(0.8);
  });
});

describe('Layers without a backward pass fail loudly in training', () => {
  const graph = new GraphData({
    x: [1, 0, 0, 1, 1, 1], numNodes: 3, numFeatures: 2, edgeIndex: [0, 1, 2, 1, 2, 0], numEdges: 3,
  });
  const labels = [0, 1, 0];
  const mask = [true, true, true];
  const untrainable = {
    GATConv: () => new GATConv({ inChannels: 2, outChannels: 2 }),
    SAGEConv: () => new SAGEConv({ inChannels: 2, outChannels: 2 }),
    GINConv: () => new GINConv({ inChannels: 2, outChannels: 2 }),
  };

  for (const [name, make] of Object.entries(untrainable)) {
    it(`${name}: forward works, trainStep and train throw a clear error`, async () => {
      const model = new GNNModel().addLayer(make());
      expect(model.forward(graph).x.shape).toEqual([3, 2]);
      const trainer = new Trainer({ optimizer: new Adam(model.getVariables(), { lr: 0.01 }) });
      const pattern = new RegExp(`${name}.*no backward pass`);
      expect(() => trainer.trainStep(model, graph, labels, mask)).toThrow(pattern);
      await expect(trainer.train(model, graph, labels, mask)).rejects.toThrow(pattern);
    });
  }

  it('an activation without a backward pass is named in the error', () => {
    const model = new GNNModel()
      .addLayer(new GCNConv({ inChannels: 2, outChannels: 2 }))
      .addLayer(new Sigmoid() as never);
    const trainer = new Trainer({ optimizer: new Adam(model.getVariables(), { lr: 0.01 }) });
    expect(() => trainer.trainStep(model, graph, labels, mask)).toThrow(/Sigmoid.*no backward pass/);
  });

  it('an optimizer that does not hold the model variables is rejected', () => {
    const model = new GNNModel().addLayer(new GCNConv({ inChannels: 2, outChannels: 2 }));
    const other = new GNNModel().addLayer(new GCNConv({ inChannels: 2, outChannels: 2 }));
    const trainer = new Trainer({ optimizer: new Adam(other.getVariables(), { lr: 0.01 }) });
    expect(() => trainer.trainStep(model, graph, labels, mask)).toThrow(/optimizer/i);
  });
});
