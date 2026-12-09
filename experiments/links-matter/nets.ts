/**
 * Graph models for the links-matter experiment, built from BrowserGNN's own layers.
 * Every architecture is run on three link sets (real, none, rewired) with identical
 * inputs. No input feature is derived from the links: what a model knows about the
 * prerequisite structure it knows only through message passing.
 */
import { GraphData, GCNConv, GATConv, SAGEConv, GINConv, ReLU, Adam, GNNModel, Tensor } from '../../src';
import type { Variable } from '../../src';
import { counts } from './baselines';
import { N_VALUES, pCorrect, pairs, type Answer, type Learner, type Sim, type SkillGraph } from './sim';

export const ARCHS = ['gcn', 'gat', 'sage', 'gin', 'dirsage', 'dirgat'] as const;
export type Arch = (typeof ARCHS)[number];
export const LINKS = ['real', 'none', 'rewired'] as const;
export type Links = (typeof LINKS)[number];

export interface NetSettings { hidden: number; layers: number; heads: number }
export interface TrainSettings { preLearners: number; preEpochs: number; preLr: number; ftEpochs: number; ftLr: number }

/**
 * Inputs per skill, the same for every network and every link set:
 *   0 attempts on this skill               min(n, 5) / 5
 *   1 share correct on this skill          2 c / n - 1, or 0 with no attempts
 *   2 share correct in the last 5          same scale
 *   3 the learner's overall rate           2 (C + 1) / (N + 2) - 1   (same value on every skill)
 *   4 how many answers so far              log(1 + N) / 6             (same value on every skill)
 *   5 class average for this skill         2 avg - 1                  (from other learners' answers)
 */
export const F = 6;

export function features(S: number, answers: Answer[], classAvg: number[]): Float32Array {
  const { n, c, N, C } = counts(S, answers);
  const last: number[][] = Array.from({ length: S }, () => []);
  for (const a of answers) last[a.skill]!.push(a.correct);
  const overall = (2 * (C + 1)) / (N + 2) - 1;
  const howMany = Math.log(1 + N) / 6;
  const x = new Float32Array(S * F);
  for (let k = 0; k < S; k++) {
    const nk = n[k]!;
    const recent = last[k]!.slice(-5);
    x[k * F] = Math.min(nk, 5) / 5;
    x[k * F + 1] = nk > 0 ? (2 * c[k]!) / nk - 1 : 0;
    x[k * F + 2] = recent.length > 0 ? (2 * recent.reduce((s, v) => s + v, 0)) / recent.length - 1 : 0;
    x[k * F + 3] = overall;
    x[k * F + 4] = howMany;
    x[k * F + 5] = 2 * classAvg[k]! - 1;
  }
  return x;
}

interface Layer {
  forward(input: GraphData): GraphData;
  backward(g: Tensor): Tensor;
  getTrainableVariables(): Variable[];
}

/**
 * Direction-aware layer: one library layer over parent -> child links (with the skill's
 * own term) plus a second library layer over child -> parent links (no own term), summed.
 * A skill therefore has separate weights for its prerequisites and for its dependents.
 */
export class DirectedPair implements Layer {
  constructor(
    private down: Layer, private up: Layer,
    private downEdges: Uint32Array, private upEdges: Uint32Array,
  ) {}
  private sub(input: GraphData, edges: Uint32Array): GraphData {
    return new GraphData({ x: input.x.data, numNodes: input.numNodes, numFeatures: input.x.shape[1]!, edgeIndex: edges, numEdges: edges.length / 2 });
  }
  forward(input: GraphData): GraphData {
    const a = this.down.forward(this.sub(input, this.downEdges)).x;
    const b = this.up.forward(this.sub(input, this.upEdges)).x;
    const out = new Float32Array(a.size);
    for (let i = 0; i < out.length; i++) out[i] = a.data[i]! + b.data[i]!;
    return new GraphData({ x: out, numNodes: input.numNodes, numFeatures: a.shape[1]!, edgeIndex: input.edgeIndex, numEdges: input.numEdges });
  }
  backward(g: Tensor): Tensor {
    const a = this.down.backward(g);
    const b = this.up.backward(g);
    const out = new Float32Array(a.size);
    for (let i = 0; i < out.length; i++) out[i] = a.data[i]! + b.data[i]!;
    return new Tensor(out, a.shape);
  }
  getTrainableVariables(): Variable[] {
    return [...this.down.getTrainableVariables(), ...this.up.getTrainableVariables()];
  }
}

export interface Net {
  arch: Arch;
  model: GNNModel;
  S: number;
  /** undirected link list handed to the model: prerequisite links in both directions */
  edges: Uint32Array;
  numEdges: number;
}

/** `lg` is the link set the model may use (real, rewired, or none). */
export function makeNet(arch: Arch, lg: SkillGraph, s: NetSettings, rnd: () => number): Net {
  const pr = pairs(lg);
  const down = Uint32Array.from([...pr.map(p => p[0]), ...pr.map(p => p[1])]);
  const up = Uint32Array.from([...pr.map(p => p[1]), ...pr.map(p => p[0])]);
  const model = new GNNModel();
  // The layers draw their initial weights from Math.random (the library's own
  // initialisers). Seed it for the duration of construction so that runs repeat exactly.
  const systemRandom = Math.random;
  Math.random = () => Math.max(rnd(), 1e-12);
  try {
    build();
  } finally {
    Math.random = systemRandom;
  }
  function build(): void {
  for (let l = 0; l < s.layers; l++) {
    const last = l === s.layers - 1;
    const inC = l === 0 ? F : s.hidden;
    const outC = last ? 1 : s.hidden;
    const gat = (selfLoops: boolean) => last
      ? new GATConv({ inChannels: inC, outChannels: 1, heads: 1, addSelfLoops: selfLoops })
      : new GATConv({ inChannels: inC, outChannels: s.hidden / s.heads, heads: s.heads, concat: true, addSelfLoops: selfLoops });
    let layer: Layer;
    switch (arch) {
      case 'gcn': layer = new GCNConv({ inChannels: inC, outChannels: outC }) as unknown as Layer; break;
      case 'gat': layer = gat(true) as unknown as Layer; break;
      case 'sage': layer = new SAGEConv({ inChannels: inC, outChannels: outC, aggregator: 'mean' }) as unknown as Layer; break;
      case 'gin': layer = new GINConv({ inChannels: inC, outChannels: outC, hiddenChannels: s.hidden }) as unknown as Layer; break;
      case 'dirsage': layer = new DirectedPair(
        new SAGEConv({ inChannels: inC, outChannels: outC, aggregator: 'mean' }) as unknown as Layer,
        new SAGEConv({ inChannels: inC, outChannels: outC, aggregator: 'mean', rootWeight: false }) as unknown as Layer,
        down, up); break;
      case 'dirgat': layer = new DirectedPair(gat(true) as unknown as Layer, gat(false) as unknown as Layer, down, up); break;
    }
    model.addLayer(layer);
    if (!last) model.addLayer(new ReLU());
  }
  }
  model.eval(); // no dropout anywhere; evaluation mode keeps every layer deterministic
  return { arch, model, S: lg.S, edges: Uint32Array.from(lg.edgeIndex), numEdges: lg.numEdges };
}

export function getWeights(net: Net): Float32Array[] {
  return net.model.getVariables().map(v => Float32Array.from(v.data.data));
}
export function setWeights(net: Net, w: Float32Array[]): void {
  net.model.getVariables().forEach((v, i) => v.data.data.set(w[i]!));
}

function graphData(net: Net, x: Float32Array): GraphData {
  return new GraphData({ x, numNodes: net.S, numFeatures: F, edgeIndex: net.edges, numEdges: net.numEdges });
}

const sig = (z: number) => 1 / (1 + Math.exp(-z));

export function predictNet(net: Net, answers: Answer[], classAvg: number[]): number[] {
  const out = net.model.forward(graphData(net, features(net.S, answers, classAvg))).x.data;
  return Array.from(out, sig);
}

/** One Adam step on binary cross-entropy against (possibly soft) targets y with weights w per skill. */
function step(net: Net, opt: Adam, x: Float32Array, y: Float64Array, w: Float64Array): number {
  const S = net.S;
  let W = 0;
  for (let k = 0; k < S; k++) W += w[k]!;
  if (W === 0) return NaN;
  opt.zeroGrad();
  const z = net.model.forward(graphData(net, x)).x.data;
  const dz = new Float32Array(S);
  let loss = 0;
  for (let k = 0; k < S; k++) {
    if (w[k] === 0) continue;
    const zk = z[k]!;
    loss += (w[k]! * (Math.max(zk, 0) + Math.log1p(Math.exp(-Math.abs(zk))) - y[k]! * zk)) / W;
    dz[k] = (w[k]! * (sig(zk) - y[k]!)) / W;
  }
  net.model.backward(new Tensor(dz, [S, 1]));
  opt.stepOptimizer();
  return loss;
}

/** What a pre-training step is asked to predict after a prefix of N answers: a target and a weight per skill. */
export type Target = (l: Learner, N: number, y: Float64Array, w: Float64Array) => void;

/** Simulated class: the chance of a correct answer on every skill given the learner's simulated mastery after the prefix. */
export function simTarget(sim: Sim): Target {
  return (l, N, y, w) => {
    const m = l.mAt[Math.min(N, l.answers.length)]!;
    for (let k = 0; k < y.length; k++) { y[k] = pCorrect(sim, m[k]!); w[k] = 1; }
  };
}

/**
 * Pre-training on other learners over the same skills. Each step: one learner, a prefix
 * of their answers as input (length drawn half the time from N_VALUES, half the time
 * uniformly from 0..T), and the target given by `target`.
 */
export function pretrain(net: Net, target: Target, cls: Learner[], classAvg: number[], t: TrainSettings, rnd: () => number): number {
  const opt = new Adam(net.model.getVariables(), { lr: t.preLr });
  const y = new Float64Array(net.S), w = new Float64Array(net.S);
  let last = NaN;
  for (let e = 0; e < t.preEpochs; e++) {
    let sum = 0, steps = 0;
    for (const l of cls.slice(0, t.preLearners)) {
      const T = l.answers.length;
      const N = rnd() < 0.5 ? N_VALUES[Math.floor(rnd() * N_VALUES.length)]! : Math.floor(rnd() * (T + 1));
      target(l, N, y, w);
      const loss = step(net, opt, features(net.S, l.answers.slice(0, N), classAvg), y, w);
      if (Number.isFinite(loss)) { sum += loss; steps++; }
    }
    last = sum / Math.max(1, steps);
  }
  return last;
}

/**
 * Fine-tuning on one learner's own answers only: each step splits them at random into
 * evidence (30% to 90%, builds the inputs) and targets (the loss).
 */
export function finetune(net: Net, answers: Answer[], classAvg: number[], t: TrainSettings, rnd: () => number): void {
  if (t.ftEpochs === 0) return;
  const opt = new Adam(net.model.getVariables(), { lr: t.ftLr });
  for (let e = 0; e < t.ftEpochs; e++) {
    const share = 0.3 + 0.6 * rnd();
    const evidence: Answer[] = [], targets: Answer[] = [];
    for (const a of answers) (rnd() < share ? evidence : targets).push(a);
    if (targets.length === 0) continue;
    const { n, c } = counts(net.S, targets);
    const y = Float64Array.from(n, (nk, k) => (nk > 0 ? c[k]! / nk : 0));
    step(net, opt, features(net.S, evidence, classAvg), y, n);
  }
}
