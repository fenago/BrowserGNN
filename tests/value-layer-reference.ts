/**
 * Float64 reference implementations of GATConv, SAGEConv and GINConv, and a gradient
 * checker built on them.
 *
 * The references are written with plain numbers and per-node loops over incoming edges,
 * independently of the library's code path. A model is a list of layer specs; the
 * reference computes its loss in double precision, and the central finite difference
 * of that loss is the "known answer" each analytic gradient is compared with.
 *
 * Finite differences are only valid away from non-smooth points (ReLU and LeakyReLU at
 * zero, a tie in a max). `margin` reports the distance to the nearest such point so a
 * test can refuse problems that sit on one.
 */
import {
  GraphData, GATConv, SAGEConv, GINConv, ReLU, Sigmoid, SGD, Trainer, GNNModel, Tensor,
  type SAGEAggregator, type TrainableLayer,
} from '../src';
import { lcg } from './value-helpers';

export type Params = Record<string, number[]>;

export type LayerSpec =
  | { kind: 'gat'; inC: number; outC: number; heads: number; concat: boolean; negativeSlope: number; addSelfLoops: boolean; bias: boolean; dropout?: number; dropScale?: number[]; params: Params }
  | { kind: 'sage'; inC: number; outC: number; aggregator: SAGEAggregator; rootWeight: boolean; normalize: boolean; bias: boolean; params: Params }
  | { kind: 'gin'; inC: number; outC: number; hidden: number; epsilon: number; trainEpsilon: boolean; bias: boolean; params: Params }
  | { kind: 'relu'; params: Params }
  | { kind: 'sigmoid'; params: Params };

export type LossKind = 'cross_entropy' | 'bce_with_logits' | 'bce';

export interface Problem {
  n: number;
  f: number;
  src: number[];
  dst: number[];
  x: number[];
  /** class index for cross-entropy; a target in [0, 1] for the binary losses */
  labels: number[];
  mask: boolean[];
  loss: LossKind;
  layers: LayerSpec[];
}

interface Ctx { n: number; src: number[]; dst: number[]; margin: number }

/** Incoming edges of each node, as edge indices in order. */
function incoming(n: number, dst: number[]): number[][] {
  const inc: number[][] = Array.from({ length: n }, () => []);
  dst.forEach((t, e) => inc[t]!.push(e));
  return inc;
}

/** Edge list with a self-loop appended, in node order, for every node that has none. */
export function withSelfLoops(n: number, src: number[], dst: number[]): { src: number[]; dst: number[] } {
  const has = new Array<boolean>(n).fill(false);
  for (let e = 0; e < src.length; e++) if (src[e] === dst[e]) has[src[e]!] = true;
  const s = [...src];
  const t = [...dst];
  for (let i = 0; i < n; i++) if (!has[i]) { s.push(i); t.push(i); }
  return { src: s, dst: t };
}

function refGAT(spec: Extract<LayerSpec, { kind: 'gat' }>, x: number[], ctx: Ctx): number[] {
  const { inC, outC: C, heads } = spec;
  const { n } = ctx;
  const edges = spec.addSelfLoops ? withSelfLoops(n, ctx.src, ctx.dst) : { src: ctx.src, dst: ctx.dst };
  const inc = incoming(n, edges.dst);
  const W = spec.params.weight!;
  // h[i][head][c]
  const hOf = (i: number, head: number, c: number): number => {
    let v = 0;
    for (let k = 0; k < inC; k++) v += x[i * inC + k]! * W[k * heads * C + head * C + c]!;
    return v;
  };
  const outDim = spec.concat ? heads * C : C;
  const out = new Array<number>(n * outDim).fill(0);
  for (let i = 0; i < n; i++) {
    for (let head = 0; head < heads; head++) {
      const logits: number[] = [];
      for (const e of inc[i]!) {
        const j = edges.src[e]!;
        let s = 0;
        for (let c = 0; c < C; c++) {
          s += spec.params.att_src![head * C + c]! * hOf(j, head, c) + spec.params.att_dst![head * C + c]! * hOf(i, head, c);
        }
        // exact zero = structural (both endpoints have all-zero features), see 'relu' below
        if (s !== 0) ctx.margin = Math.min(ctx.margin, Math.abs(s));
        logits.push(s < 0 ? s * spec.negativeSlope : s);
      }
      const top = Math.max(...logits);
      const z = logits.reduce((acc, v) => acc + Math.exp(v - top), 0);
      inc[i]!.forEach((e, idx) => {
        let a = Math.exp(logits[idx]! - top) / z;
        if (spec.dropScale) a *= spec.dropScale[e * heads + head]!;
        const j = edges.src[e]!;
        for (let c = 0; c < C; c++) {
          if (spec.concat) out[i * outDim + head * C + c]! += a * hOf(j, head, c);
          else out[i * outDim + c]! += (a * hOf(j, head, c)) / heads;
        }
      });
    }
    if (spec.bias) for (let o = 0; o < outDim; o++) out[i * outDim + o]! += spec.params.bias![o]!;
  }
  return out;
}

function refSAGE(spec: Extract<LayerSpec, { kind: 'sage' }>, x: number[], ctx: Ctx): number[] {
  const { inC, outC } = spec;
  const { n } = ctx;
  const inc = incoming(n, ctx.dst);
  const out = new Array<number>(n * outC).fill(0);
  for (let i = 0; i < n; i++) {
    const agg = new Array<number>(inC).fill(0);
    const edges = inc[i]!;
    for (let k = 0; k < inC; k++) {
      // the value each incoming edge offers for feature k
      const offered = edges.map(e => {
        const j = ctx.src[e]!;
        if (spec.aggregator !== 'pool') return x[j * inC + k]!;
        let pre = spec.params.pool_bias![k]!;
        for (let q = 0; q < inC; q++) pre += x[j * inC + q]! * spec.params.pool_weight![q * inC + k]!;
        ctx.margin = Math.min(ctx.margin, Math.abs(pre));
        return Math.max(0, pre);
      });
      if (offered.length === 0) continue; // no neighbours: 0
      if (spec.aggregator === 'sum') agg[k] = offered.reduce((a, b) => a + b, 0);
      else if (spec.aggregator === 'mean') agg[k] = offered.reduce((a, b) => a + b, 0) / offered.length;
      else {
        const sorted = [...offered].sort((a, b) => b - a);
        agg[k] = sorted[0]!;
        // A near-tie for the maximum is a kink. Two exact zeros are not: they are values a
        // ReLU clipped (the pool ReLU, or the activation before this layer), they stay
        // zero under a small perturbation, and no gradient passes through either.
        if (sorted.length > 1 && !(sorted[0] === 0 && sorted[1] === 0)) {
          ctx.margin = Math.min(ctx.margin, sorted[0]! - sorted[1]!);
        }
      }
    }
    const row = new Array<number>(outC).fill(0);
    for (let o = 0; o < outC; o++) {
      let v = spec.bias ? spec.params.bias![o]! : 0;
      for (let k = 0; k < inC; k++) {
        v += agg[k]! * spec.params.lin_neighbor![k * outC + o]!;
        if (spec.rootWeight) v += x[i * inC + k]! * spec.params.lin_self![k * outC + o]!;
      }
      row[o] = v;
    }
    if (spec.normalize) {
      const norm = Math.sqrt(row.reduce((a, v) => a + v * v, 0));
      // exact zero = structural (no neighbours, no root weight, no bias): stays zero
      if (norm !== 0) ctx.margin = Math.min(ctx.margin, norm);
      if (norm > 0) for (let o = 0; o < outC; o++) row[o] = row[o]! / norm;
    }
    for (let o = 0; o < outC; o++) out[i * outC + o] = row[o]!;
  }
  return out;
}

function refGIN(spec: Extract<LayerSpec, { kind: 'gin' }>, x: number[], ctx: Ctx): number[] {
  const { inC, outC, hidden } = spec;
  const { n } = ctx;
  const inc = incoming(n, ctx.dst);
  const eps = spec.trainEpsilon ? spec.params.epsilon![0]! : spec.epsilon;
  const out = new Array<number>(n * outC).fill(0);
  for (let i = 0; i < n; i++) {
    const comb = new Array<number>(inC).fill(0);
    for (let k = 0; k < inC; k++) {
      comb[k] = (1 + eps) * x[i * inC + k]!;
      for (const e of inc[i]!) comb[k]! += x[ctx.src[e]! * inC + k]!;
    }
    const hid = new Array<number>(hidden).fill(0);
    for (let q = 0; q < hidden; q++) {
      let pre = spec.bias ? spec.params.mlp_bias1![q]! : 0;
      for (let k = 0; k < inC; k++) pre += comb[k]! * spec.params.mlp_weight1![k * hidden + q]!;
      ctx.margin = Math.min(ctx.margin, Math.abs(pre));
      hid[q] = Math.max(0, pre);
    }
    for (let o = 0; o < outC; o++) {
      let v = spec.bias ? spec.params.mlp_bias2![o]! : 0;
      for (let q = 0; q < hidden; q++) v += hid[q]! * spec.params.mlp_weight2![q * outC + o]!;
      out[i * outC + o] = v;
    }
  }
  return out;
}

/** Reference forward pass: the model output (flat, row-major) and the distance to the nearest kink. */
export function refOutput(p: Problem): { out: number[]; width: number; margin: number } {
  const ctx: Ctx = { n: p.n, src: p.src, dst: p.dst, margin: Infinity };
  let h = p.x;
  for (const spec of p.layers) {
    if (spec.kind === 'gat') h = refGAT(spec, h, ctx);
    else if (spec.kind === 'sage') h = refSAGE(spec, h, ctx);
    else if (spec.kind === 'gin') h = refGIN(spec, h, ctx);
    else if (spec.kind === 'relu') {
      // An exact zero here is structural (a node with no incoming edge, no self-loop and
      // no bias outputs 0 whatever the parameters are), not a kink: the output stays 0
      // under any perturbation, so the finite difference and ReLU's zero gradient agree.
      for (const v of h) if (v !== 0) ctx.margin = Math.min(ctx.margin, Math.abs(v));
      h = h.map(v => Math.max(0, v));
    } else h = h.map(v => 1 / (1 + Math.exp(-v)));
  }
  return { out: h, width: h.length / p.n, margin: ctx.margin };
}

/** Reference loss: mean over the masked nodes. */
export function refLoss(p: Problem): { loss: number; margin: number } {
  const { out, width, margin } = refOutput(p);
  let loss = 0;
  let count = 0;
  for (let i = 0; i < p.n; i++) {
    if (!p.mask[i]) continue;
    count++;
    const y = p.labels[i]!;
    if (p.loss === 'cross_entropy') {
      const row = out.slice(i * width, (i + 1) * width);
      const m = Math.max(...row);
      loss += m + Math.log(row.reduce((acc, v) => acc + Math.exp(v - m), 0)) - row[y]!;
    } else if (p.loss === 'bce_with_logits') {
      const z = out[i]!;
      loss += Math.max(z, 0) + Math.log1p(Math.exp(-Math.abs(z))) - y * z;
    } else {
      const q = out[i]!;
      loss += -y * Math.log(q) - (1 - y) * Math.log(1 - q);
    }
  }
  return { loss: loss / count, margin };
}

/** Central finite difference of the reference loss with respect to one entry of an array. */
export function fd(p: Problem, arr: number[], i: number, h = 1e-5): number {
  const old = arr[i]!;
  arr[i] = old + h;
  const lp = refLoss(p).loss;
  arr[i] = old - h;
  const lm = refLoss(p).loss;
  arr[i] = old;
  return (lp - lm) / (2 * h);
}

// ---------------------------------------------------------------------------
// Building the same model in the library
// ---------------------------------------------------------------------------

export function buildLayer(spec: LayerSpec): TrainableLayer {
  let layer: TrainableLayer;
  if (spec.kind === 'gat') {
    layer = new GATConv({
      inChannels: spec.inC, outChannels: spec.outC, heads: spec.heads, concat: spec.concat,
      negativeSlope: spec.negativeSlope, addSelfLoops: spec.addSelfLoops, bias: spec.bias, dropout: spec.dropout ?? 0,
    });
  } else if (spec.kind === 'sage') {
    layer = new SAGEConv({
      inChannels: spec.inC, outChannels: spec.outC, aggregator: spec.aggregator,
      rootWeight: spec.rootWeight, normalize: spec.normalize, bias: spec.bias,
    });
  } else if (spec.kind === 'gin') {
    layer = new GINConv({
      inChannels: spec.inC, outChannels: spec.outC, hiddenChannels: spec.hidden,
      epsilon: spec.epsilon, trainEpsilon: spec.trainEpsilon, bias: spec.bias,
    });
  } else if (spec.kind === 'relu') {
    return new ReLU();
  } else {
    return new Sigmoid() as unknown as TrainableLayer;
  }
  const named = (layer as unknown as { namedParameters(): Map<string, { tensor: Tensor }> }).namedParameters();
  const names = [...named.keys()].sort();
  const given = Object.keys(spec.params).sort();
  if (names.join() !== given.join()) {
    throw new Error(`${spec.kind}: layer has parameters [${names}] but the spec gives [${given}]`);
  }
  for (const [name, values] of Object.entries(spec.params)) {
    const t = named.get(name)!.tensor;
    if (t.size !== values.length) throw new Error(`${spec.kind}.${name}: expected ${t.size} values, got ${values.length}`);
    t.data.set(values);
  }
  return layer;
}

export function buildModel(p: Problem): { model: GNNModel; graph: GraphData; layers: TrainableLayer[] } {
  const graph = new GraphData({ x: p.x, numNodes: p.n, numFeatures: p.f, edgeIndex: [...p.src, ...p.dst], numEdges: p.src.length });
  const layers = p.layers.map(buildLayer);
  const model = new GNNModel();
  for (const layer of layers) model.addLayer(layer);
  return { model, graph, layers };
}

// ---------------------------------------------------------------------------
// The check
// ---------------------------------------------------------------------------

// Float32 limits what a relative comparison can resolve (see value-training.test.ts).
// The analytic gradients are stored in Float32, so their error grows with their size:
//  - every entry of size >= REL_FLOOR must agree with the finite difference to REL_TOL
//    (relative), and
//  - every smaller entry must agree to ABS_TOL (absolute).
// The largest absolute difference over all entries is reported as well.
export const REL_TOL = 1e-4;
export const ABS_TOL = 1e-7;
export const REL_FLOOR = 1e-3;

export interface CheckResult {
  entries: number;
  relChecked: number;
  worstRel: number;
  /** largest absolute difference over all entries (reported) */
  worstAbs: number;
  /** largest absolute difference over the entries too small for a relative check */
  worstAbsSmall: number;
  worstLossDiff: number;
  /** entries per parameter name ('x' for the input), summed over problems */
  perParam: Record<string, number>;
}

export function newCheck(): CheckResult {
  return { entries: 0, relChecked: 0, worstRel: 0, worstAbs: 0, worstAbsSmall: 0, worstLossDiff: 0, perParam: {} };
}

function compare(name: string, analytic: ArrayLike<number>, numeric: number[], into: CheckResult): void {
  if (analytic.length !== numeric.length) throw new Error(`${name}: ${analytic.length} analytic vs ${numeric.length} numeric entries`);
  into.perParam[name] = (into.perParam[name] ?? 0) + numeric.length;
  for (let i = 0; i < numeric.length; i++) {
    const an = analytic[i]!;
    const num = numeric[i]!;
    const scale = Math.max(Math.abs(an), Math.abs(num));
    const diff = Math.abs(an - num);
    into.entries++;
    into.worstAbs = Number.isNaN(diff) ? Infinity : Math.max(into.worstAbs, diff);
    if (!(scale >= REL_FLOOR)) {
      into.worstAbsSmall = Number.isNaN(diff) ? Infinity : Math.max(into.worstAbsSmall, diff);
      continue;
    }
    into.relChecked++;
    into.worstRel = Math.max(into.worstRel, diff / scale);
  }
}

/**
 * Compare every analytic gradient of one problem with finite differences of the
 * reference loss: every entry of every parameter (as left in the Variables by
 * Trainer.trainStep) and every entry of the input features (as returned by
 * model.backward).
 *
 * `beforeForward` runs before each library forward pass (used to rewind a mocked
 * Math.random so that attention dropout draws the same mask every time).
 */
export function checkGradients(p: Problem, into: CheckResult, beforeForward: () => void = () => {}): void {
  const ref = refLoss(p);
  const { model, graph, layers } = buildModel(p);
  const vars = model.getVariables();

  // (1) Parameter gradients as the Trainer computes them. SGD with lr = 0 runs the full
  // step (forward, masked loss, backward) and leaves the weights untouched.
  const trainer = new Trainer({ optimizer: new SGD(vars, { lr: 0 }), lossFunction: p.loss });
  beforeForward();
  const { loss } = trainer.trainStep(model, graph, p.labels, p.mask);
  into.worstLossDiff = Math.max(into.worstLossDiff, Math.abs(loss - ref.loss));

  layers.forEach((layer, li) => {
    const spec = p.layers[li]!;
    const layerVars = layer.getTrainableVariables?.() ?? [];
    const expected = Object.keys(spec.params).sort();
    const got = layerVars.map(v => v.name!).sort();
    if (expected.join() !== got.join()) {
      throw new Error(`layer ${li} (${spec.kind}): trainable variables [${got}] but parameters [${expected}]`);
    }
    for (const v of layerVars) {
      const arr = spec.params[v.name!]!;
      const numeric = arr.map((_, i) => fd(p, arr, i));
      if (!v.grad) throw new Error(`layer ${li} (${spec.kind}): no gradient reached '${v.name}'`);
      compare(`${spec.kind}.${v.name}`, v.grad.data, numeric, into);
    }
  });

  // (2) Gradient with respect to the input features, returned by model.backward().
  // dLoss/dOutput is computed here in double precision from the library's own output.
  beforeForward();
  const out = model.forward(graph).x;
  const width = out.shape[1]!;
  const count = p.mask.filter(Boolean).length;
  const dOut = new Float32Array(p.n * width);
  for (let i = 0; i < p.n; i++) {
    if (!p.mask[i]) continue;
    const y = p.labels[i]!;
    if (p.loss === 'cross_entropy') {
      const row = Array.from(out.data.slice(i * width, (i + 1) * width));
      const m = Math.max(...row);
      const z = row.reduce((acc, v) => acc + Math.exp(v - m), 0);
      for (let c = 0; c < width; c++) dOut[i * width + c] = (Math.exp(row[c]! - m) / z - (c === y ? 1 : 0)) / count;
    } else if (p.loss === 'bce_with_logits') {
      dOut[i] = (1 / (1 + Math.exp(-out.data[i]!)) - y) / count;
    } else {
      const q = out.data[i]!;
      dOut[i] = (q - y) / (q * (1 - q)) / count;
    }
  }
  const dX = model.backward(new Tensor(dOut, [p.n, width]));
  compare('x', dX.data, p.x.map((_, i) => fd(p, p.x, i)), into);
}

export function describeCheck(label: string, seeds: number[], r: CheckResult): string {
  const per = Object.entries(r.perParam).map(([k, v]) => `${k}=${v}`).join(' ');
  return (
    `gradcheck ${label}: seeds=${seeds.join(',')} entries=${r.entries} [${per}] ` +
    `worstRel=${r.worstRel.toExponential(2)} (${r.relChecked} entries with |grad| >= ${REL_FLOOR}) ` +
    `worstAbs=${r.worstAbsSmall.toExponential(2)} (${r.entries - r.relChecked} smaller entries; ${r.worstAbs.toExponential(2)} over all) ` +
    `worst |loss - ref|=${r.worstLossDiff.toExponential(2)}`
  );
}

// ---------------------------------------------------------------------------
// Problems
// ---------------------------------------------------------------------------

export type GraphKind = 'undirected-one-loop' | 'directed';

/** The two graphs of the GCN gradient check: 10 nodes, 5 features. */
export function testGraph(kind: GraphKind): { n: number; src: number[]; dst: number[] } {
  const src: number[] = [];
  const dst: number[] = [];
  if (kind === 'undirected-one-loop') {
    const pairs = [[0,1],[1,2],[2,3],[3,4],[4,5],[5,6],[6,7],[7,8],[8,9],[9,0],[0,5],[2,7],[3,8],[1,6]];
    for (const [a, b] of pairs) { src.push(a!, b!); dst.push(b!, a!); }
    src.push(3); dst.push(3); // the one existing self-loop
  } else {
    // Asymmetric: a backward pass that confuses sources and targets fails here.
    // Node 9 has no incoming edge.
    const arcs = [[0,1],[0,2],[1,2],[2,3],[3,1],[4,3],[4,5],[5,6],[6,4],[7,6],[7,8],[8,0],[9,8],[9,7],[2,5],[5,0]];
    for (const [a, b] of arcs) { src.push(a!); dst.push(b!); }
  }
  return { n: 10, src, dst };
}

/** Uniform values in (-scale, scale) from a seeded generator. */
export function filler(seed: number): (count: number, scale: number) => number[] {
  const rnd = lcg(seed);
  return (count, scale) => Array.from({ length: count }, () => (rnd() * 2 - 1) * scale);
}

/**
 * The first `want` seeds whose problem is at least MIN_MARGIN away from every kink.
 * Seeds are accepted or rejected by that rule alone, before any gradient is compared.
 */
export const MIN_MARGIN = 1e-3;

/** Number of gradient entries one problem has: every parameter value plus every input value. */
export function entryCount(p: Problem): number {
  let count = p.x.length;
  for (const spec of p.layers) for (const values of Object.values(spec.params)) count += values.length;
  return count;
}

export function pickProblems(make: (seed: number) => Problem, want: number, maxSeed = 400): { seeds: number[]; problems: Problem[] } {
  const seeds: number[] = [];
  const problems: Problem[] = [];
  for (let seed = 1; seeds.length < want && seed <= maxSeed; seed++) {
    const p = make(seed);
    if (refLoss(p).margin <= MIN_MARGIN) continue;
    seeds.push(seed);
    problems.push(p);
  }
  return { seeds, problems };
}
