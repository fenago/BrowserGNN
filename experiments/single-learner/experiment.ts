/**
 * Single-learner knowledge tracing experiment.
 *
 * Question: with only ONE learner's first N answers, does a GCN over the prerequisite
 * graph predict that learner's later answers better than simple counting?
 *
 * Everything here is simulated and seeded. See README.md for the design, the numbers
 * and what they do and do not show.
 */
import { GraphData, GCNConv, ReLU, Adam, GNNModel, Tensor } from '../../src';

// ---------------------------------------------------------------------------
// Random numbers
// ---------------------------------------------------------------------------

/** mulberry32: deterministic generator, values in [0, 1). */
export function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---------------------------------------------------------------------------
// Skill graphs
// ---------------------------------------------------------------------------

export interface SkillGraph {
  S: number;
  /** parents[k] = prerequisites of skill k. Index order is a topological order. */
  parents: number[][];
  /** parents and children of each skill */
  neighbors: number[][];
  /** depth on the 0..5 scale used by the mastery rule */
  depth: number[];
  /** prerequisite links in both directions, [sources..., targets...] */
  edgeIndex: number[];
  numEdges: number;
}

function finishGraph(S: number, pre: [number, number][], depth: number[]): SkillGraph {
  const parents: number[][] = Array.from({ length: S }, () => []);
  const neighbors: number[][] = Array.from({ length: S }, () => []);
  const src: number[] = [];
  const dst: number[] = [];
  for (const [a, b] of pre) {
    parents[b]!.push(a);
    neighbors[a]!.push(b);
    neighbors[b]!.push(a);
    src.push(a, b);
    dst.push(b, a);
  }
  return { S, parents, neighbors, depth, edgeIndex: [...src, ...dst], numEdges: src.length };
}

/** The 12-skill graph of tests/value-mastery-toy.test.ts, unchanged. */
export function toyGraph(): SkillGraph {
  const pre: [number, number][] = [
    [0, 2], [1, 2], [0, 3], [2, 4], [3, 4], [2, 5], [4, 6], [5, 6], [4, 7], [6, 8], [7, 8], [3, 9], [9, 10], [8, 11], [10, 11],
  ];
  return finishGraph(12, pre, [0, 0, 1, 1, 2, 2, 3, 3, 4, 2, 3, 5]);
}

/**
 * A larger graph with the same shape as the toy: six levels (depth 0..5), equal-sized,
 * every skill below the top level has one or two prerequisites in the level above it.
 */
export function layeredGraph(S: number, rnd: () => number): SkillGraph {
  const LEVELS = 6;
  const level = (k: number) => Math.floor((k * LEVELS) / S);
  const byLevel: number[][] = Array.from({ length: LEVELS }, () => []);
  for (let k = 0; k < S; k++) byLevel[level(k)]!.push(k);
  const pre: [number, number][] = [];
  for (let k = 0; k < S; k++) {
    const L = level(k);
    if (L === 0) continue;
    const above = byLevel[L - 1]!;
    const first = above[Math.floor(rnd() * above.length)]!;
    pre.push([first, k]);
    if (rnd() < 0.5 && above.length > 1) {
      let second = first;
      while (second === first) second = above[Math.floor(rnd() * above.length)]!;
      pre.push([second, k]);
    }
  }
  return finishGraph(S, pre, Array.from({ length: S }, (_, k) => level(k)));
}

export function makeGraph(S: number, seed: number): SkillGraph {
  return S === 12 ? toyGraph() : layeredGraph(S, rng(1000 + seed));
}

// ---------------------------------------------------------------------------
// Learners
// ---------------------------------------------------------------------------

export interface Answer { skill: number; correct: number }

export interface Learner {
  /** true mastery per skill, 0 or 1 (hidden from every method) */
  m: number[];
  /** the learner's first N_MAX answers, in time order */
  answers: Answer[];
  /** later answers used only for scoring: HELD_OUT_PER_SKILL per skill */
  heldOut: Answer[];
}

export const N_MAX = 160;
export const HELD_OUT_PER_SKILL = 2;
/** P(correct | mastered) and P(correct | not mastered): answers are noisy. */
export const P_CORRECT_MASTERED = 0.9;
export const P_CORRECT_UNMASTERED = 0.2;

export type Order = 'random' | 'curriculum';

/**
 * Mastery follows the mastery-toy rule exactly: a skill can be mastered only if all its
 * prerequisites are (5% exception), with probability falling with depth and rising with
 * the learner's ability. Mastery is fixed for the whole sequence (no learning or
 * forgetting inside one simulated sequence).
 *
 * Which skill each answer is on:
 *  - 'random': any skill, uniformly.
 *  - 'curriculum': answer t is on a skill drawn uniformly from the first
 *    max(2, ceil(S (t+1) / N_MAX)) skills in prerequisite order, so early answers are on
 *    early skills and the skills not yet seen are the later, deeper ones.
 */
export function makeLearner(g: SkillGraph, order: Order, rnd: () => number): Learner {
  const ability = rnd();
  const m = new Array<number>(g.S).fill(0);
  for (let k = 0; k < g.S; k++) {
    const parentsOk = g.parents[k]!.every(p => m[p] === 1);
    const pMaster = parentsOk ? 1 / (1 + Math.exp(-(ability * 8 - g.depth[k]! * 1.4 - 0.5))) : 0.05;
    m[k] = rnd() < pMaster ? 1 : 0;
  }
  const answer = (skill: number): Answer => ({
    skill,
    correct: rnd() < (m[skill] === 1 ? P_CORRECT_MASTERED : P_CORRECT_UNMASTERED) ? 1 : 0,
  });
  const answers: Answer[] = [];
  for (let t = 0; t < N_MAX; t++) {
    const open = order === 'random' ? g.S : Math.max(2, Math.ceil((g.S * (t + 1)) / N_MAX));
    answers.push(answer(Math.floor(rnd() * open)));
  }
  const heldOut: Answer[] = [];
  for (let k = 0; k < g.S; k++) for (let r = 0; r < HELD_OUT_PER_SKILL; r++) heldOut.push(answer(k));
  return { m, answers, heldOut };
}

// ---------------------------------------------------------------------------
// Counting methods (no learning)
// ---------------------------------------------------------------------------

function counts(S: number, answers: Answer[]): { n: number[]; c: number[]; N: number; C: number } {
  const n = new Array<number>(S).fill(0);
  const c = new Array<number>(S).fill(0);
  let C = 0;
  for (const a of answers) { n[a.skill]!++; c[a.skill]! += a.correct; C += a.correct; }
  return { n, c, N: answers.length, C };
}

export const PRIOR_STRENGTH = 2;
export const NEIGHBOR_WEIGHT = 0.5;

/**
 * (i) Per-skill Bayesian average: p_k = (c_k + a g) / (n_k + a), with a = 2 pseudo-answers
 * at the learner's own overall rate g = (C + 1) / (N + 2). An unseen skill gets g.
 */
export function predictBayes(g: SkillGraph, answers: Answer[]): number[] {
  const { n, c, N, C } = counts(g.S, answers);
  const overall = (C + 1) / (N + 2);
  return n.map((nk, k) => (c[k]! + PRIOR_STRENGTH * overall) / (nk + PRIOR_STRENGTH));
}

/**
 * (ii) The same, blended along prerequisite links with no learning: each answer on a
 * neighbouring skill (prerequisite or dependent) counts as half an answer on this skill.
 */
export function predictSmoothed(g: SkillGraph, answers: Answer[]): number[] {
  const { n, c, N, C } = counts(g.S, answers);
  const overall = (C + 1) / (N + 2);
  return n.map((nk, k) => {
    let nn = nk;
    let cc = c[k]!;
    for (const j of g.neighbors[k]!) { nn += NEIGHBOR_WEIGHT * n[j]!; cc += NEIGHBOR_WEIGHT * c[j]!; }
    return (cc + PRIOR_STRENGTH * overall) / (nn + PRIOR_STRENGTH);
  });
}

// ---------------------------------------------------------------------------
// GCN
// ---------------------------------------------------------------------------

/**
 * Features per skill, built only from the answers given. Five of the architecture's
 * nine (the simulation has no confidence ratings, clock or Bloom levels):
 *   0 attempts                       min(n, 5) / 5
 *   1 share correct                  2 c / n - 1, or 0 with no attempts
 *   2 share correct in the last 5    same scale
 *   3 difficulty                     depth / 5
 *   4 prerequisites mastered         number of prerequisites with n > 0 and share >= 0.6, / 2
 */
export const F = 5;

export function features(g: SkillGraph, answers: Answer[]): Float32Array {
  const { n, c } = counts(g.S, answers);
  const last: number[][] = Array.from({ length: g.S }, () => []);
  for (const a of answers) last[a.skill]!.push(a.correct);
  const x = new Float32Array(g.S * F);
  for (let k = 0; k < g.S; k++) {
    const nk = n[k]!;
    const recent = last[k]!.slice(-5);
    let mastered = 0;
    for (const p of g.parents[k]!) if (n[p]! > 0 && c[p]! / n[p]! >= 0.6) mastered++;
    x[k * F] = Math.min(nk, 5) / 5;
    x[k * F + 1] = nk > 0 ? (2 * c[k]!) / nk - 1 : 0;
    x[k * F + 2] = recent.length > 0 ? (2 * recent.reduce((s, v) => s + v, 0)) / recent.length - 1 : 0;
    x[k * F + 3] = g.depth[k]! / 5;
    x[k * F + 4] = mastered / 2;
  }
  return x;
}

export const HIDDEN = 32;

export interface Net { model: GNNModel; g: SkillGraph; useEdges: boolean }

/** 2-layer GCN, 32 hidden units, one output logit per skill (sigmoid = P(next answer correct)). */
export function makeNet(g: SkillGraph, useEdges: boolean, rnd: () => number): Net {
  const l1 = new GCNConv({ inChannels: F, outChannels: HIDDEN });
  const l2 = new GCNConv({ inChannels: HIDDEN, outChannels: 1 });
  const model = new GNNModel().addLayer(l1).addLayer(new ReLU()).addLayer(l2);
  for (const v of model.getVariables()) {
    const t = v.data;
    if (t.shape.length === 2) {
      const limit = Math.sqrt(6 / (t.shape[0]! + t.shape[1]!));
      for (let i = 0; i < t.size; i++) t.data[i] = (rnd() * 2 - 1) * limit;
    } else {
      t.data.fill(0);
    }
  }
  return { model, g, useEdges };
}

export function getWeights(net: Net): Float32Array[] {
  return net.model.getVariables().map(v => Float32Array.from(v.data.data));
}

export function setWeights(net: Net, w: Float32Array[]): void {
  net.model.getVariables().forEach((v, i) => v.data.data.set(w[i]!));
}

function graphData(net: Net, x: Float32Array): GraphData {
  const { g } = net;
  return new GraphData({
    x,
    numNodes: g.S,
    numFeatures: F,
    edgeIndex: net.useEdges ? g.edgeIndex : [],
    numEdges: net.useEdges ? g.numEdges : 0,
  });
}

const sigmoid = (z: number) => 1 / (1 + Math.exp(-z));

export function predictNet(net: Net, answers: Answer[]): number[] {
  const out = net.model.forward(graphData(net, features(net.g, answers))).x.data;
  return Array.from(out, sigmoid);
}

/**
 * One training step on one learner's answers. The answers are split at random: a share
 * between 30% and 90% is "evidence" (it builds the features), the rest are "targets".
 * Loss: binary cross-entropy between sigmoid(logit of the target's skill) and whether
 * the target answer was correct, averaged over target answers. Returns the loss, or
 * null if the split left no evidence or no targets.
 */
export function trainStep(net: Net, optimizer: Adam, answers: Answer[], rnd: () => number): number | null {
  const share = 0.3 + 0.6 * rnd();
  const evidence: Answer[] = [];
  const targets: Answer[] = [];
  for (const a of answers) (rnd() < share ? evidence : targets).push(a);
  if (evidence.length === 0 || targets.length === 0) return null;

  const S = net.g.S;
  const { n, c, N } = counts(S, targets);
  optimizer.zeroGrad();
  const z = net.model.forward(graphData(net, features(net.g, evidence))).x.data;
  const dz = new Float32Array(S);
  let loss = 0;
  for (let k = 0; k < S; k++) {
    if (n[k] === 0) continue;
    const zk = z[k]!;
    const softplus = Math.max(zk, 0) + Math.log1p(Math.exp(-Math.abs(zk)));
    loss += (n[k]! * softplus - c[k]! * zk) / N;
    dz[k] = (n[k]! * sigmoid(zk) - c[k]!) / N;
  }
  net.model.backward(new Tensor(dz, [S, 1]));
  optimizer.stepOptimizer();
  return loss;
}

// Training budgets, fixed before any result was seen.
export const LR = 0.01;
export const SINGLE_EPOCHS = 200;
export const PRETRAIN_LEARNERS = 200;
export const PRETRAIN_EPOCHS = 30;
export const FINETUNE_EPOCHS = 30;
export const FINETUNE_LR = 0.003;
export const N_VALUES = [10, 20, 40, 80, 160];

/** (iii) Train from scratch on this learner's answers only. Returns training time in ms. */
export function trainSingle(net: Net, answers: Answer[], rnd: () => number, epochs = SINGLE_EPOCHS, lr = LR): number {
  const optimizer = new Adam(net.model.getVariables(), { lr });
  const t0 = performance.now();
  for (let e = 0; e < epochs; e++) trainStep(net, optimizer, answers, rnd);
  return performance.now() - t0;
}

/** Pre-train on other simulated learners (same graph, same generator). */
export function pretrain(net: Net, others: Learner[], rnd: () => number): void {
  const optimizer = new Adam(net.model.getVariables(), { lr: LR });
  for (let e = 0; e < PRETRAIN_EPOCHS; e++) {
    for (const other of others) {
      const n = N_VALUES[Math.floor(rnd() * N_VALUES.length)]!;
      trainStep(net, optimizer, other.answers.slice(0, n), rnd);
    }
  }
}

// ---------------------------------------------------------------------------
// Scoring
// ---------------------------------------------------------------------------

/** Area under the ROC curve (ties get half credit). NaN if only one class is present. */
export function auc(scores: number[], labels: number[]): number {
  const idx = scores.map((_, i) => i).sort((a, b) => scores[a]! - scores[b]!);
  let pos = 0;
  let rankSum = 0;
  for (let i = 0; i < idx.length; ) {
    let j = i;
    while (j < idx.length && scores[idx[j]!] === scores[idx[i]!]) j++;
    const avgRank = (i + j + 1) / 2; // ranks are 1-based: i+1 .. j
    for (let k = i; k < j; k++) if (labels[idx[k]!] === 1) { pos++; rankSum += avgRank; }
    i = j;
  }
  const neg = labels.length - pos;
  if (pos === 0 || neg === 0) return NaN;
  return (rankSum - (pos * (pos + 1)) / 2) / (pos * neg);
}

export const METHODS = ['bayes', 'smoothed', 'gcnSingle', 'noEdgesSingle', 'gcnPretrained', 'gcnFinetuned', 'noEdgesFinetuned'] as const;
export type Method = (typeof METHODS)[number];

interface Pool { scores: number[]; labels: number[] }
const emptyPool = (): Pool => ({ scores: [], labels: [] });

export interface Cell { acc: number; auc: number; count: number }

function score(pool: Pool): Cell {
  const count = pool.labels.length;
  if (count === 0) return { acc: NaN, auc: NaN, count };
  let correct = 0;
  for (let i = 0; i < count; i++) if ((pool.scores[i]! > 0.5 ? 1 : 0) === pool.labels[i]) correct++;
  return { acc: correct / count, auc: auc(pool.scores, pool.labels), count };
}

export interface SeedResult {
  seed: number;
  /** result[N][method] = { seen, unseen } pooled over this seed's learners */
  byN: Record<number, Record<Method, { seen: Cell; unseen: Cell }>>;
  /** share of held-out answers that are correct, seen and unseen, per N */
  baseRate: Record<number, { seen: number; unseen: number }>;
  /** mean ms to train one learner's model */
  msSingle: Record<number, number>;
  msFinetune: Record<number, number>;
  msPretrain: number;
}

export interface RunConfig {
  S: number;
  order: Order;
  seed: number;
  learners: number;
  nValues?: number[];
  methods?: Method[];
}

/** One seed: a graph, its learners, and every method on every learner at every N. */
export function runSeed(cfg: RunConfig): SeedResult {
  const nValues = cfg.nValues ?? N_VALUES;
  const methods = cfg.methods ?? [...METHODS];
  const want = (m: Method) => methods.includes(m);
  const g = makeGraph(cfg.S, cfg.seed);
  const learnerRnd = rng(2000 + cfg.seed);
  const learners = Array.from({ length: cfg.learners }, () => makeLearner(g, cfg.order, learnerRnd));
  const initRnd = rng(3000 + cfg.seed);
  const splitRnd = rng(4000 + cfg.seed);

  // Pre-training uses a separate set of simulated learners.
  let pretrained: Float32Array[] | null = null;
  let msPretrain = 0;
  const preNet = makeNet(g, true, initRnd);
  if (want('gcnPretrained') || want('gcnFinetuned')) {
    const otherRnd = rng(5000 + cfg.seed);
    const others = Array.from({ length: PRETRAIN_LEARNERS }, () => makeLearner(g, cfg.order, otherRnd));
    const t0 = performance.now();
    pretrain(preNet, others, splitRnd);
    msPretrain = performance.now() - t0;
    pretrained = getWeights(preNet);
  }

  // Control for (iv): the same pre-training and fine-tuning with no edges. It draws from
  // its own generators so that adding it leaves every other method's numbers unchanged.
  let pretrainedNoEdges: Float32Array[] | null = null;
  const controlRnd = rng(7000 + cfg.seed);
  const preNetNoEdges = makeNet(g, false, rng(6000 + cfg.seed));
  if (want('noEdgesFinetuned')) {
    const otherRnd = rng(5000 + cfg.seed);
    const others = Array.from({ length: PRETRAIN_LEARNERS }, () => makeLearner(g, cfg.order, otherRnd));
    pretrain(preNetNoEdges, others, controlRnd);
    pretrainedNoEdges = getWeights(preNetNoEdges);
  }

  const result: SeedResult = { seed: cfg.seed, byN: {}, baseRate: {}, msSingle: {}, msFinetune: {}, msPretrain };

  for (const N of nValues) {
    const pools = {} as Record<Method, { seen: Pool; unseen: Pool }>;
    for (const m of methods) pools[m] = { seen: emptyPool(), unseen: emptyPool() };
    let msSingle = 0;
    let msFinetune = 0;
    const base = { seen: [0, 0], unseen: [0, 0] };

    for (const learner of learners) {
      const answers = learner.answers.slice(0, N);
      const seen = new Array<boolean>(g.S).fill(false);
      for (const a of answers) seen[a.skill] = true;

      const preds = {} as Record<Method, number[]>;
      if (want('bayes')) preds.bayes = predictBayes(g, answers);
      if (want('smoothed')) preds.smoothed = predictSmoothed(g, answers);
      if (want('gcnSingle')) {
        const net = makeNet(g, true, initRnd);
        msSingle += trainSingle(net, answers, splitRnd);
        preds.gcnSingle = predictNet(net, answers);
      }
      if (want('noEdgesSingle')) {
        const net = makeNet(g, false, initRnd);
        trainSingle(net, answers, splitRnd);
        preds.noEdgesSingle = predictNet(net, answers);
      }
      if (want('gcnPretrained')) {
        setWeights(preNet, pretrained!);
        preds.gcnPretrained = predictNet(preNet, answers);
      }
      if (want('gcnFinetuned')) {
        setWeights(preNet, pretrained!);
        msFinetune += trainSingle(preNet, answers, splitRnd, FINETUNE_EPOCHS, FINETUNE_LR);
        preds.gcnFinetuned = predictNet(preNet, answers);
      }
      if (want('noEdgesFinetuned')) {
        setWeights(preNetNoEdges, pretrainedNoEdges!);
        trainSingle(preNetNoEdges, answers, controlRnd, FINETUNE_EPOCHS, FINETUNE_LR);
        preds.noEdgesFinetuned = predictNet(preNetNoEdges, answers);
      }

      for (const h of learner.heldOut) {
        const where = seen[h.skill] ? 'seen' : 'unseen';
        base[where][0]! += h.correct;
        base[where][1]!++;
        for (const m of methods) {
          pools[m][where].scores.push(preds[m]![h.skill]!);
          pools[m][where].labels.push(h.correct);
        }
      }
    }

    const row = {} as Record<Method, { seen: Cell; unseen: Cell }>;
    for (const m of methods) row[m] = { seen: score(pools[m].seen), unseen: score(pools[m].unseen) };
    result.byN[N] = row;
    result.baseRate[N] = { seen: base.seen[0]! / base.seen[1]!, unseen: base.unseen[0]! / base.unseen[1]! };
    result.msSingle[N] = msSingle / learners.length;
    result.msFinetune[N] = msFinetune / learners.length;
  }
  return result;
}

// ---------------------------------------------------------------------------
// Summaries across seeds
// ---------------------------------------------------------------------------

export function mean(a: number[]): number {
  return a.reduce((s, v) => s + v, 0) / a.length;
}

/** Sample standard deviation (n - 1). */
export function sd(a: number[]): number {
  if (a.length < 2) return NaN;
  const m = mean(a);
  return Math.sqrt(a.reduce((s, v) => s + (v - m) ** 2, 0) / (a.length - 1));
}

/** Two-sided 95% critical values of Student's t, by degrees of freedom. */
const T95: Record<number, number> = { 1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262 };

export interface Paired { mean: number; sd: number; t: number; n: number; beats: boolean; loses: boolean }

/**
 * Paired comparison across seeds: a minus b, seed by seed. "Beats by more than the noise"
 * means the mean difference is positive and exceeds the two-sided 95% t interval of the
 * seed-level differences. Seeds where either value is undefined are dropped.
 */
export function paired(a: number[], b: number[]): Paired {
  const d: number[] = [];
  for (let i = 0; i < a.length; i++) if (Number.isFinite(a[i]!) && Number.isFinite(b[i]!)) d.push(a[i]! - b[i]!);
  const n = d.length;
  if (n < 2) return { mean: n === 1 ? d[0]! : NaN, sd: NaN, t: NaN, n, beats: false, loses: false };
  const m = mean(d);
  const s = sd(d);
  const t = s === 0 ? (m === 0 ? 0 : Math.sign(m) * Infinity) : m / (s / Math.sqrt(n));
  const crit = T95[n - 1] ?? 1.96;
  return { mean: m, sd: s, t, n, beats: t > crit, loses: t < -crit };
}
