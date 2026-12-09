/**
 * Value test of the LIBRARY: a GCN trained through the Trainer learns a 12-skill task and
 * messages do travel along the edges.
 *
 * THIS IS NOT EVIDENCE THAT PREREQUISITE LINKS IMPROVE ESTIMATES OF WHAT A LEARNER KNOWS.
 * The GCN with edges (about 78%) beats the per-skill baseline and the same network without
 * edges (about 68%) only because those two know nothing about the learner: in this toy the
 * edges are the only route by which a learner's other answers reach a hidden skill, so they
 * carry the learner's overall level, not prerequisite structure. The third and fourth tests
 * below pin that down on the same split: an item-response model with no links scores 80.5%,
 * and the no-edges network given one learner-level input scores about 80.7%. Both are above
 * the GCN with edges. See experiments/links-matter/ (README.md, VAL_REVIEW.md section 4).
 *
 * Simulated learners master skills along a prerequisite DAG. About 40% of each learner's
 * skills are assessed; the model must predict mastery of the skills that were NOT assessed.
 * Compared on the same split:
 *   - the per-skill baseline: predict each skill's majority outcome in the training set
 *   - the GCN with no prerequisite edges (each skill sees only itself)
 *   - the GCN with prerequisite edges
 *   - an item-response model (1PL: learner level plus skill difficulty), no links
 *   - the GCN with no edges plus one input: the share of the learner's assessed skills mastered
 *
 * The data generator is seeded (LCG, seed 42), so the learners and the baseline are fixed.
 * Model weights are seeded too; several seeds are run and all must clear the bar.
 */
import { describe, it, expect } from 'vitest';
import { GraphData, GCNConv, ReLU, Adam, Trainer, GNNModel } from '../src';
import { lcg, seedParameters } from './value-helpers';
import { fitIrt, predictIrt } from '../experiments/links-matter/baselines';
import type { Answer, Learner } from '../experiments/links-matter/sim';

// parent -> child
const PRE: [number, number][] = [
  [0,2],[1,2],[0,3],[2,4],[3,4],[2,5],[4,6],[5,6],[4,7],[6,8],[7,8],[3,9],[9,10],[8,11],[10,11],
];
const S = 12;
const IRT_CORRECT = 1146; // of 1,423 hidden skills = 0.8053 (reproduces experiments/links-matter/VAL_REVIEW.md section 4)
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

function fit(train: Student[], test: Student[], useGraph: boolean, seed: number, learnerInput = false): { acc: number; ms: number } {
  const src: number[] = [];
  const dst: number[] = [];
  if (useGraph) for (const [a, b] of PRE) { src.push(a, b); dst.push(b, a); }
  const F = learnerInput ? 5 : 4;
  const graphFor = (st: Student) => {
    let x = st.x;
    if (learnerInput) {
      // one learner-level number, the same on every skill: share of assessed skills mastered, scaled to [-1, 1]
      const nObs = st.observed.reduce((s, v) => s + v, 0);
      const share = nObs ? st.observed.reduce((s, o, k) => s + o * st.m[k]!, 0) / nObs : 0.5;
      x = [];
      for (let k = 0; k < S; k++) x.push(...st.x.slice(k * 4, k * 4 + 4), 2 * share - 1);
    }
    return new GraphData({ x, numNodes: S, numFeatures: F, edgeIndex: [...src, ...dst], numEdges: src.length });
  };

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

describe('12-skill toy through the library Trainer (a library test, not evidence that links help)', () => {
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

  it('GCN with edges reaches at least 75% and beats the two baselines that know nothing about the learner', () => {
    const seeds = [1, 2, 3, 4, 5];
    const withGraph = seeds.map(seed => fit(train, test, true, seed));
    const noGraph = seeds.map(seed => fit(train, test, false, seed));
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
    // Messages travel along the edges: without them this network cannot see the learner's other answers.
    // (What travels is the learner's overall level; see the next two tests.)
    expect(Math.min(...g) - Math.max(...n)).toBeGreaterThan(0.03);
    gcnWithEdges = g;
  }, 120_000);

  let gcnWithEdges: number[] = [];
  const mean = (a: number[]) => a.reduce((s, v) => s + v, 0) / a.length;

  it('an item-response model with no links scores 80.5% on the same hidden skills, above the GCN with edges', () => {
    // fitted on the 300 training students (each skill answered once), predicting from the assessed skills only
    const asLearner = (st: Student): Learner => ({ answers: st.m.map((v, k) => ({ skill: k, correct: v })), mAt: [], heldOut: new Map(), ability: NaN });
    const model = fitIrt(S, train.map(asLearner), '1pl', 300);
    let correct = 0;
    for (const st of test) {
      const assessed: Answer[] = st.observed.flatMap((o, k) => (o ? [{ skill: k, correct: st.m[k]! }] : []));
      const p = predictIrt(model, assessed, 1);
      st.observed.forEach((o, k) => { if (!o && (p[k]! > 0.5 ? 1 : 0) === st.m[k]) correct++; });
    }
    const acc = correct / hiddenTotal;
    console.log(`mastery toy: item-response 1PL, no links: ${correct} of ${hiddenTotal} = ${acc.toFixed(4)}; GCN with edges mean=${mean(gcnWithEdges).toFixed(3)}`);
    expect(correct).toBe(IRT_CORRECT);
    expect(acc).toBeCloseTo(0.805, 3);
    expect(gcnWithEdges.length).toBe(5);
    expect(acc).toBeGreaterThan(Math.max(...gcnWithEdges));
  });

  it('the GCN with NO edges, given the learner\'s share of assessed skills mastered, matches or beats the GCN with edges', () => {
    const seeds = [1, 2, 3, 4, 5];
    const a = seeds.map(seed => fit(train, test, false, seed, true).acc);
    console.log(`mastery toy: no-edges GCN + learner share: [${a.map(v => v.toFixed(3)).join(', ')}] mean=${mean(a).toFixed(3)}`);
    expect(mean(a)).toBeCloseTo(0.807, 2);
    for (const acc of a) expect(acc).toBeGreaterThanOrEqual(0.79);
    expect(mean(a)).toBeGreaterThan(mean(gcnWithEdges));
  }, 120_000);
});
