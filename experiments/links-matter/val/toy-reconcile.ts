/**
 * Val: why did links help on the 12-skill toy (tests/value-mastery-toy.test.ts, GCN 78%
 * against 68% without edges) and not in links-matter? The toy's data are rebuilt exactly
 * (LCG seed 42, 300 training and 200 test students, 1,423 hidden-skill predictions; the
 * per-skill baseline must come out at 959 correct). Then on the same split:
 *   - the toy's own GCN with and without edges (same code, seeds 1 to 5)
 *   - the same two networks given one learner-level input: the share of this learner's
 *     assessed skills that are mastered (the same number on every skill)
 *   - the links-matter item-response model (1PL and 2PL with asymptotes) fitted on the
 *     300 training students, predicting from the assessed skills only
 *   - exact inference that knows the rule (oracle.ts, S1 = the toy's rule)
 *
 *   npx vite-node experiments/links-matter/val/toy-reconcile.ts
 */
import { GraphData, GCNConv, ReLU, Adam, Trainer, GNNModel } from '../../../src';
import { lcg, seedParameters } from '../../../tests/value-helpers';
import { fitIrt, predictIrt } from '../baselines';
import { predictOracle } from '../oracle';
import { makeGraph, rng, type Answer, type Learner } from '../sim';

const PRE: [number, number][] = [[0,2],[1,2],[0,3],[2,4],[3,4],[2,5],[4,6],[5,6],[4,7],[6,8],[7,8],[3,9],[9,10],[8,11],[10,11]];
const S = 12;
const DEPTH = [0, 0, 1, 1, 2, 2, 3, 3, 4, 2, 3, 5];
interface Student { m: number[]; observed: number[] }

function makeStudents(): { train: Student[]; test: Student[] } {
  const rnd = lcg(42);
  const parents = (k: number) => PRE.filter(([, b]) => b === k).map(([a]) => a);
  const student = (): Student => {
    const ability = rnd();
    const m = new Array<number>(S).fill(0);
    for (let k = 0; k < S; k++) {
      const ok = parents(k).every(p => m[p] === 1);
      const pm = ok ? 1 / (1 + Math.exp(-(ability * 8 - DEPTH[k]! * 1.4 - 0.5))) : 0.05;
      m[k] = rnd() < pm ? 1 : 0;
    }
    const observed = new Array<number>(S).fill(0).map(() => (rnd() < 0.4 ? 1 : 0));
    return { m, observed };
  };
  return { train: Array.from({ length: 300 }, student), test: Array.from({ length: 200 }, student) };
}

const { train, test } = makeStudents();
const hidden: { st: Student; k: number }[] = [];
for (const st of test) st.observed.forEach((o, k) => { if (!o) hidden.push({ st, k }); });

// per-skill baseline, exactly as in the toy test
const rate = new Array<number>(S).fill(0);
for (const st of train) st.m.forEach((v, k) => (rate[k]! += v / train.length));
const baseCorrect = hidden.filter(({ st, k }) => (rate[k]! > 0.5 ? 1 : 0) === st.m[k]).length;
console.log(`data check: hidden ${hidden.length} (expect 1423), per-skill baseline correct ${baseCorrect} (expect 959) = ${(baseCorrect / hidden.length).toFixed(3)}`);

function fitGcn(useGraph: boolean, learnerInput: boolean, seed: number): number {
  const F = learnerInput ? 5 : 4;
  const src: number[] = [], dst: number[] = [];
  if (useGraph) for (const [a, b] of PRE) { src.push(a, b); dst.push(b, a); }
  const graphFor = (st: Student) => {
    const nObs = st.observed.reduce((s, v) => s + v, 0);
    const share = nObs ? st.observed.reduce((s, o, k) => s + o * st.m[k]!, 0) / nObs : 0.5;
    const x: number[] = [];
    for (let k = 0; k < S; k++) {
      x.push(st.observed[k]!, st.observed[k]! * st.m[k]!, st.observed[k]! * (1 - st.m[k]!), DEPTH[k]! / 5);
      if (learnerInput) x.push(2 * share - 1);
    }
    return new GraphData({ x, numNodes: S, numFeatures: F, edgeIndex: [...src, ...dst], numEdges: src.length });
  };
  const l1 = new GCNConv({ inChannels: F, outChannels: 16 });
  const l2 = new GCNConv({ inChannels: 16, outChannels: 2 });
  seedParameters([l1, l2], lcg(seed));
  const model = new GNNModel().addLayer(l1).addLayer(new ReLU()).addLayer(l2);
  const trainer = new Trainer({ optimizer: new Adam(model.getVariables(), { lr: 0.01 }) });
  for (let e = 0; e < 40; e++) for (const st of train) {
    const mask = st.observed.map(o => o === 0);
    if (mask.some(Boolean)) trainer.trainStep(model, graphFor(st), st.m, mask);
  }
  let ok = 0;
  for (const st of test) {
    const out = model.forward(graphFor(st)).x.data;
    st.observed.forEach((o, k) => { if (!o && (out[k * 2 + 1]! > out[k * 2]! ? 1 : 0) === st.m[k]) ok++; });
  }
  return ok / hidden.length;
}

const seeds = [1, 2, 3, 4, 5];
const fmt = (a: number[]) => `mean ${(a.reduce((s, v) => s + v, 0) / a.length).toFixed(3)} [${a.map(v => v.toFixed(3)).join(', ')}]`;
console.log(`GCN with edges (toy input)                 ${fmt(seeds.map(s => fitGcn(true, false, s)))}`);
console.log(`GCN no edges (toy input)                   ${fmt(seeds.map(s => fitGcn(false, false, s)))}`);
console.log(`GCN with edges + learner's share mastered  ${fmt(seeds.map(s => fitGcn(true, true, s)))}`);
console.log(`GCN no edges + learner's share mastered    ${fmt(seeds.map(s => fitGcn(false, true, s)))}`);

// item-response model: fitted on the 300 training students' full mastery (each skill answered once),
// predicting a test student's hidden skills from the assessed skills only
const asLearner = (st: Student): Learner => ({ answers: st.m.map((v, k) => ({ skill: k, correct: v })), mAt: [], heldOut: new Map(), ability: NaN });
const assessed = (st: Student): Answer[] => st.observed.flatMap((o, k) => (o ? [{ skill: k, correct: st.m[k]! }] : []));
const scoreFn = (pred: (st: Student) => number[]) => {
  let ok = 0;
  const cache = new Map<Student, number[]>();
  for (const { st, k } of hidden) {
    if (!cache.has(st)) cache.set(st, pred(st));
    if ((cache.get(st)![k]! > 0.5 ? 1 : 0) === st.m[k]) ok++;
  }
  return ok / hidden.length;
};
for (const v of ['1pl', '2pl', '2pl-asym'] as const) {
  const model = fitIrt(S, train.map(asLearner), v, 300);
  console.log(`item-response model ${v.padEnd(9)}             ${scoreFn(st => predictIrt(model, assessed(st), 1)).toFixed(3)}`);
}
const g = makeGraph(12, 0);
const orng = rng(12345);
console.log(`exact inference that knows the rule        ${scoreFn(st => predictOracle('S1', g, DEPTH, assessed(st), orng, { burn: 100, sweeps: 600 })).toFixed(3)}`);
