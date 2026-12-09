/**
 * Value test: knowledge tracing on a 12-skill prerequisite graph.
 *
 * Simulated learners master skills along a prerequisite DAG. About 40% of each learner's
 * skills are assessed; the model must predict mastery of the skills that were NOT assessed.
 * A GCN trained through the library Trainer is compared, on the same split, with
 *   - the per-skill baseline: predict each skill's majority outcome in the training set
 *   - the same network with no prerequisite edges (each skill sees only itself)
 *
 * The data generator is seeded (LCG, seed 42), so the learners and the baseline are fixed.
 * Model weights are seeded too; several seeds are run and all must clear the bar.
 */
import { describe, it, expect } from 'vitest';
import { GraphData, GCNConv, ReLU, Adam, Trainer, GNNModel } from '../src';
import { lcg, seedParameters } from './value-helpers';

// parent -> child
const PRE: [number, number][] = [
  [0,2],[1,2],[0,3],[2,4],[3,4],[2,5],[4,6],[5,6],[4,7],[6,8],[7,8],[3,9],[9,10],[8,11],[10,11],
];
const S = 12;
const F = 4;
const DEPTH = [0, 0, 1, 1, 2, 2, 3, 3, 4, 2, 3, 5];

interface Student { m: number[]; observed: number[]; x: number[] }

function makeStudents(): { train: Student[]; test: Student[] } {
  const rnd = lcg(42);
  const parents = (k: number) => PRE.filter(([, b]) => b === k).map(([a]) => a);
  const student = (): Student => {
    const ability = rnd();
    const m = new Array<number>(S).fill(0);
    for (let k = 0; k < S; k++) { // index order is a topological order
      const parentsOk = parents(k).every(p => m[p] === 1);
      const pMaster = parentsOk ? 1 / (1 + Math.exp(-(ability * 8 - DEPTH[k]! * 1.4 - 0.5))) : 0.05;
      m[k] = rnd() < pMaster ? 1 : 0;
    }
    const observed = new Array<number>(S).fill(0).map(() => (rnd() < 0.4 ? 1 : 0));
    // features per skill: [assessed?, assessed & mastered, assessed & not mastered, depth / 5]
    const x: number[] = [];
    for (let k = 0; k < S; k++) x.push(observed[k]!, observed[k]! * m[k]!, observed[k]! * (1 - m[k]!), DEPTH[k]! / 5);
    return { m, observed, x };
  };
  const train = Array.from({ length: 300 }, student);
  const test = Array.from({ length: 200 }, student);
  return { train, test };
}

const hiddenMask = (st: Student) => st.observed.map(o => o === 0);

function fit(train: Student[], test: Student[], useGraph: boolean, seed: number): { acc: number; ms: number } {
  const src: number[] = [];
  const dst: number[] = [];
  if (useGraph) for (const [a, b] of PRE) { src.push(a, b); dst.push(b, a); }
  const graphFor = (st: Student) =>
    new GraphData({ x: st.x, numNodes: S, numFeatures: F, edgeIndex: [...src, ...dst], numEdges: src.length });

  const l1 = new GCNConv({ inChannels: F, outChannels: 16 });
  const l2 = new GCNConv({ inChannels: 16, outChannels: 2 });
  seedParameters([l1, l2], lcg(seed));
  const model = new GNNModel().addLayer(l1).addLayer(new ReLU()).addLayer(l2);
  const trainer = new Trainer({ optimizer: new Adam(model.getVariables(), { lr: 0.01 }) });

  const t0 = performance.now();
  for (let epoch = 0; epoch < 40; epoch++) {
    for (const st of train) {
      const mask = hiddenMask(st);
      if (!mask.some(Boolean)) continue;
      trainer.trainStep(model, graphFor(st), st.m, mask);
    }
  }
  const ms = performance.now() - t0;

  let correct = 0;
  let total = 0;
  for (const st of test) {
    const out = model.forward(graphFor(st)).x.data;
    st.observed.forEach((o, k) => {
      if (o) return;
      total++;
      if ((out[k * 2 + 1]! > out[k * 2]! ? 1 : 0) === st.m[k]) correct++;
    });
  }
  return { acc: correct / total, ms };
}

describe('12-skill mastery toy through the library Trainer', () => {
  const { train, test } = makeStudents();

  // Per-skill baseline: majority outcome of each skill in the training set
  const rate = new Array<number>(S).fill(0);
  for (const st of train) st.m.forEach((v, k) => (rate[k]! += v / train.length));
  let baseCorrect = 0;
  let hiddenTotal = 0;
  for (const st of test) {
    st.observed.forEach((o, k) => {
      if (o) return;
      hiddenTotal++;
      if ((rate[k]! > 0.5 ? 1 : 0) === st.m[k]) baseCorrect++;
    });
  }
  const baseline = baseCorrect / hiddenTotal;

  it('the seeded data set and its per-skill baseline are the known ones', () => {
    expect(hiddenTotal).toBe(1423);
    expect(baseCorrect).toBe(959);
    expect(baseline).toBeCloseTo(0.674, 3);
  });

  it('GCN with prerequisite edges reaches at least 75% on hidden skills and beats both baselines', () => {
    const seeds = [1, 2, 3, 4, 5];
    const withGraph = seeds.map(seed => fit(train, test, true, seed));
    const noGraph = seeds.map(seed => fit(train, test, false, seed));
    const mean = (a: number[]) => a.reduce((s, v) => s + v, 0) / a.length;
    const fmt = (a: number[]) => a.map(v => v.toFixed(3)).join(', ');
    const g = withGraph.map(r => r.acc);
    const n = noGraph.map(r => r.acc);
    console.log(
      `mastery toy (1423 hidden-skill predictions, seeds ${seeds.join(',')}): ` +
        `GCN=[${fmt(g)}] mean=${mean(g).toFixed(3)}; no-edges=[${fmt(n)}] mean=${mean(n).toFixed(3)}; ` +
        `per-skill baseline=${baseline.toFixed(3)}; train time per fit=${mean(withGraph.map(r => r.ms)).toFixed(0)} ms`
    );
    for (const acc of g) {
      expect(acc).toBeGreaterThanOrEqual(0.75);
      expect(acc - baseline).toBeGreaterThan(0.05);
    }
    // The gain must come from the prerequisite edges, not from the network alone.
    expect(Math.min(...g) - Math.max(...n)).toBeGreaterThan(0.03);
  }, 120_000);
});
