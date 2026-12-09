/**
 * Methods that do no graph learning: three without links (per-skill Bayesian average,
 * class average, item-response model) and one with links (prerequisite smoothing).
 * Their settings are tuned on development seeds like the networks' (see settings).
 */
import { sigmoid, type Answer, type Learner, type SkillGraph } from './sim';

export interface Counts { n: Float64Array; c: Float64Array; N: number; C: number }

export function counts(S: number, answers: Answer[]): Counts {
  const n = new Float64Array(S), c = new Float64Array(S);
  let C = 0;
  for (const a of answers) { n[a.skill]!++; c[a.skill]! += a.correct; C += a.correct; }
  return { n, c, N: answers.length, C };
}

/** Per-skill Bayesian average: (c_k + a g) / (n_k + a), g = the learner's own overall rate (C + 1) / (N + 2). */
export function predictBayes(S: number, answers: Answer[], prior: number): number[] {
  const { n, c, N, C } = counts(S, answers);
  const g = (C + 1) / (N + 2);
  return Array.from(n, (nk, k) => (c[k]! + prior * g) / (nk + prior));
}

/** Class average per skill from other learners' answers: (correct + 1) / (answers + 2). */
export function classAverage(S: number, cls: Learner[]): number[] {
  const n = new Float64Array(S), c = new Float64Array(S);
  for (const l of cls) for (const a of l.answers) { n[a.skill]!++; c[a.skill]! += a.correct; }
  return Array.from(n, (nk, k) => (c[k]! + 1) / (nk + 2));
}

/** Class average, updated by the learner's own answers on that skill: (c_k + a avg_k) / (n_k + a). */
export function predictClass(classAvg: number[], answers: Answer[], prior: number): number[] {
  const { n, c } = counts(classAvg.length, answers);
  return classAvg.map((avg, k) => (c[k]! + prior * avg) / (n[k]! + prior));
}

/**
 * Prerequisite smoothing, no learning: each answer on a skill within `hops` links counts
 * as weight^distance of an answer on this skill. Prior mean: the learner's overall rate.
 */
export function predictSmoothed(g: SkillGraph, answers: Answer[], prior: number, weight: number, hops: number): number[] {
  const { n, c, N, C } = counts(g.S, answers);
  const overall = (C + 1) / (N + 2);
  const out: number[] = [];
  for (let k = 0; k < g.S; k++) {
    let nn = n[k]!, cc = c[k]!;
    const dist = new Map<number, number>([[k, 0]]);
    let frontier = [k];
    for (let h = 1; h <= hops; h++) {
      const next: number[] = [];
      for (const u of frontier) for (const v of g.neighbors[u]!) if (!dist.has(v)) { dist.set(v, h); next.push(v); }
      const w = weight ** h;
      for (const v of next) { nn += w * n[v]!; cc += w * c[v]!; }
      frontier = next;
    }
    out.push((cc + prior * overall) / (nn + prior));
  }
  return out;
}

// ---------------------------------------------------------------------------
// Item-response model
// ---------------------------------------------------------------------------

export type IrtVariant = '1pl' | '2pl' | '2pl-asym';

export interface IrtModel {
  /** discrimination per skill */
  a: Float64Array;
  /** difficulty per skill */
  b: Float64Array;
  /** lower asymptote (guessing) and 1 - upper asymptote (slipping); 0 unless variant is '2pl-asym' */
  guess: number;
  slip: number;
}

export function irtP(m: IrtModel, k: number, theta: number): number {
  return m.guess + (1 - m.guess - m.slip) * sigmoid(m.a[k]! * (theta - m.b[k]!));
}

/**
 * Fit by joint maximum a posteriori on the class's answers: P(correct) =
 * guess + (1 - guess - slip) sigmoid(a_k (theta_j - b_k)), theta_j ~ N(0, 1),
 * log a_k ~ N(0, 1), b_k ~ N(0, 3^2). Full-batch Adam on counts per (learner, skill).
 */
export function fitIrt(S: number, cls: Learner[], variant: IrtVariant, iters: number): IrtModel {
  const J = cls.length;
  const rows: { j: number; k: number; n: number; c: number }[] = [];
  cls.forEach((l, j) => {
    const { n, c } = counts(S, l.answers);
    for (let k = 0; k < S; k++) if (n[k]! > 0) rows.push({ j, k, n: n[k]!, c: c[k]! });
  });
  // parameters: theta[J], b[S], loga[S], u (guess logit), v (slip logit)
  const P = J + 2 * S + 2;
  const w = new Float64Array(P);
  w[P - 2] = -3; w[P - 1] = -3;
  const mAdam = new Float64Array(P), vAdam = new Float64Array(P), grad = new Float64Array(P);
  const lr = 0.05, b1 = 0.9, b2 = 0.999;
  const asym = variant === '2pl-asym';
  const total = rows.reduce((s, r) => s + r.n, 0);
  for (let it = 1; it <= iters; it++) {
    grad.fill(0);
    const guess = asym ? 0.5 * sigmoid(w[P - 2]!) : 0;
    const slip = asym ? 0.5 * sigmoid(w[P - 1]!) : 0;
    const R = 1 - guess - slip;
    for (const r of rows) {
      const th = w[r.j]!, b = w[J + r.k]!, a = variant === '1pl' ? 1 : Math.exp(w[J + S + r.k]!);
      const z = a * (th - b);
      const q = sigmoid(z);
      const p = Math.min(1 - 1e-6, Math.max(1e-6, guess + R * q));
      const dP = (r.c / p - (r.n - r.c) / (1 - p)) / total; // d logLik / dP
      const dz = dP * R * q * (1 - q);
      grad[r.j]! += dz * a;
      grad[J + r.k]! -= dz * a;
      if (variant !== '1pl') grad[J + S + r.k]! += dz * z;
      if (asym) {
        const su = sigmoid(w[P - 2]!), sv = sigmoid(w[P - 1]!);
        grad[P - 2]! += dP * (1 - q) * 0.5 * su * (1 - su);
        grad[P - 1]! += dP * -q * 0.5 * sv * (1 - sv);
      }
    }
    // priors (scaled like the likelihood)
    for (let j = 0; j < J; j++) grad[j]! -= w[j]! / total;
    for (let k = 0; k < S; k++) { grad[J + k]! -= w[J + k]! / 9 / total; grad[J + S + k]! -= w[J + S + k]! / total; }
    for (let i = 0; i < P; i++) {
      const gi = -grad[i]!; // minimise the negative log posterior
      mAdam[i] = b1 * mAdam[i]! + (1 - b1) * gi;
      vAdam[i] = b2 * vAdam[i]! + (1 - b2) * gi * gi;
      w[i]! -= (lr * (mAdam[i]! / (1 - b1 ** it))) / (Math.sqrt(vAdam[i]! / (1 - b2 ** it)) + 1e-8);
    }
  }
  const a = new Float64Array(S), b = new Float64Array(S);
  for (let k = 0; k < S; k++) { a[k] = variant === '1pl' ? 1 : Math.exp(w[J + S + k]!); b[k] = w[J + k]!; }
  return { a, b, guess: asym ? 0.5 * sigmoid(w[P - 2]!) : 0, slip: asym ? 0.5 * sigmoid(w[P - 1]!) : 0 };
}

export const THETA_GRID = Array.from({ length: 81 }, (_, i) => -4 + i * 0.1);

/** Posterior over the ability grid given the learner's answers (prior N(0, 1)). */
export function irtPosterior(m: IrtModel, answers: Answer[]): number[] {
  const logp = THETA_GRID.map(th => -0.5 * th * th);
  for (const a of answers) {
    for (let i = 0; i < THETA_GRID.length; i++) {
      const p = Math.min(1 - 1e-6, Math.max(1e-6, irtP(m, a.skill, THETA_GRID[i]!)));
      logp[i]! += Math.log(a.correct ? p : 1 - p);
    }
  }
  const mx = Math.max(...logp);
  const post = logp.map(v => Math.exp(v - mx));
  const z = post.reduce((s, v) => s + v, 0);
  return post.map(v => v / z);
}

/**
 * Item-response prediction: the posterior-mean chance of a correct answer per skill,
 * then updated by the learner's own answers on that skill: (c_k + a p_k) / (n_k + a).
 * A skill with no answers gets the pure model prediction p_k.
 */
export function predictIrt(m: IrtModel, answers: Answer[], prior: number): number[] {
  const S = m.b.length;
  const post = irtPosterior(m, answers);
  const { n, c } = counts(S, answers);
  const out: number[] = [];
  for (let k = 0; k < S; k++) {
    let p = 0;
    for (let i = 0; i < THETA_GRID.length; i++) p += post[i]! * irtP(m, k, THETA_GRID[i]!);
    out.push((c[k]! + prior * p) / (n[k]! + prior));
  }
  return out;
}
