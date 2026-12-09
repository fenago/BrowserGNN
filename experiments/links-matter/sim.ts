/**
 * Simulators for the pre-registered links-matter experiment (see PREREGISTRATION.md and
 * CHOICES.md). Everything is seeded; no wall-clock or Math.random anywhere.
 */
import { rng, makeGraph, type SkillGraph } from '../single-learner/experiment';

export { rng, makeGraph, type SkillGraph };

export type Sim = 'S1' | 'S2' | 'S3' | 'S4' | 'S5';
export const SIMS: Sim[] = ['S1', 'S2', 'S3', 'S4', 'S5'];
export const SIZES = [12, 50, 200];
export const N_VALUES = [10, 20, 40, 80];
export const DEV_SEEDS = Array.from({ length: 20 }, (_, i) => i + 1);
export const TEST_SEEDS = Array.from({ length: 30 }, (_, i) => i + 101);

/** Independent random stream per (seed, purpose). Streams of different seeds never coincide. */
export const STREAMS = { graph: 0, test: 1, cls: 2, init: 3, train: 4, rewire: 5, perm: 6, place: 7, shuffle: 8 } as const;
export function stream(seed: number, sim: Sim, S: number, purpose: keyof typeof STREAMS, salt = 0): () => number {
  const simIx = SIMS.indexOf(sim);
  const sizeIx = SIZES.indexOf(S) >= 0 ? SIZES.indexOf(S) : 3;
  if (!(seed >= 0 && seed < 1000 && salt >= 0 && salt < 64)) throw new Error('stream: seed or salt out of range');
  // seed < 1000, simIx < 5, size index < 4, purpose < 16, salt < 64: the packing is injective and < 2^32.
  return rng((((seed * 5 + simIx) * 4 + sizeIx) * 16 + STREAMS[purpose]) * 64 + salt + 0x10000000);
}

export const sigmoid = (z: number) => 1 / (1 + Math.exp(-z));

// Simulator constants (fixed before any run; see CHOICES.md)
export const GATE_LEAK = 0.05; // S1, S3, S4: chance of mastering a skill with a missing prerequisite
export const SOFT_FACTOR = 0.5; // S2: each missing prerequisite multiplies the chance by this
export const SLIP = 0.1; // S3
export const GUESS = 0.2; // S3
export const S4_LEARN = 0.3; // S4: chance an answered, unmastered skill with all prerequisites mastered becomes mastered
export const S4_LEARN_BLOCKED = 0.05; // S4: same, when a prerequisite is missing
export const S4_FORGET = 0.003; // S4: chance per answer step that each mastered skill is lost

/** P(mastered) of a skill with every prerequisite mastered: depends on ability and difficulty only. */
export function baseP(ability: number, difficulty: number): number {
  return sigmoid(8 * ability - 1.4 * difficulty - 0.5);
}

/** P(skill k mastered | ability, number of its prerequisites that are missing), per simulator. */
export function masteryP(sim: Sim, ability: number, difficulty: number, missing: number): number {
  const b = baseP(ability, difficulty);
  switch (sim) {
    case 'S1': case 'S3': case 'S4': return missing === 0 ? b : GATE_LEAK;
    case 'S2': return b * SOFT_FACTOR ** missing;
    case 'S5': return b; // null: prerequisites are ignored
  }
}

/** P(answer correct | mastered?) per simulator. Only S3 has noisy answers. */
export function pCorrect(sim: Sim, mastered: number): number {
  if (sim === 'S3') return mastered ? 1 - SLIP : GUESS;
  return mastered ? 1 : 0;
}

/**
 * Per-skill difficulty. S1 to S4: the skill's depth in the graph. S5 (null): the depths
 * shuffled across skills, so that difficulty is unrelated to the links as well.
 */
export function difficulties(sim: Sim, g: SkillGraph, seed: number): number[] {
  if (sim !== 'S5') return g.depth.slice();
  const rnd = stream(seed, sim, g.S, 'perm');
  const d = g.depth.slice();
  for (let i = d.length - 1; i > 0; i--) {
    const j = Math.floor(rnd() * (i + 1));
    [d[i], d[j]] = [d[j]!, d[i]!];
  }
  return d;
}

export interface Answer { skill: number; correct: number }

/** A simulated learner whose state can be advanced one question at a time. */
export class LearnerState {
  readonly m: Uint8Array;
  readonly ability: number;
  constructor(readonly sim: Sim, readonly g: SkillGraph, readonly difficulty: number[], private rnd: () => number) {
    this.ability = rnd();
    this.m = new Uint8Array(g.S);
    for (let k = 0; k < g.S; k++) {
      let missing = 0;
      for (const p of g.parents[k]!) if (!this.m[p]) missing++;
      this.m[k] = rnd() < masteryP(sim, this.ability, difficulty[k]!, missing) ? 1 : 0;
    }
  }
  /** An answer drawn from the current state, with no effect on the state (used for scoring). */
  probe(skill: number): Answer {
    const p = pCorrect(this.sim, this.m[skill]!);
    return { skill, correct: (p === 1 ? true : p === 0 ? false : this.rnd() < p) ? 1 : 0 };
  }
  /** Ask a question: returns the answer, then (S4 only) applies learning and forgetting. */
  ask(skill: number): Answer {
    const a = this.probe(skill);
    if (this.sim === 'S4') {
      const { m, g } = this;
      if (!m[skill]) {
        const ok = g.parents[skill]!.every(p => m[p] === 1);
        if (this.rnd() < (ok ? S4_LEARN : S4_LEARN_BLOCKED)) m[skill] = 1;
      }
      for (let k = 0; k < g.S; k++) if (k !== skill && m[k] && this.rnd() < S4_FORGET) m[k] = 0;
    }
    return a;
  }
}

export const HELD_OUT_PER_SKILL = 2;

export interface Learner {
  /** answers in time order, random skill each time */
  answers: Answer[];
  /** mAt[t] = mastery after t answers, t = 0..T (S4 changes; the others share one array) */
  mAt: Uint8Array[];
  /** held-out answers drawn from the state after N answers, for each N in snapshots */
  heldOut: Map<number, Answer[]>;
  ability: number;
}

/**
 * A learner who answers T questions on uniformly random skills. The mastery state is
 * recorded after every answer, and at each t in `snapshots` HELD_OUT_PER_SKILL scoring answers per skill are drawn
 * from it (scoring answers do not change the state).
 */
export function makeLearner(sim: Sim, g: SkillGraph, difficulty: number[], T: number, snapshots: number[], rnd: () => number): Learner {
  const st = new LearnerState(sim, g, difficulty, rnd);
  const answers: Answer[] = [];
  const mAt: Uint8Array[] = [];
  const heldOut = new Map<number, Answer[]>();
  const fixed = sim === 'S4' ? null : Uint8Array.from(st.m);
  const snap = (t: number) => {
    mAt.push(fixed ?? Uint8Array.from(st.m));
    if (!snapshots.includes(t)) return;
    const h: Answer[] = [];
    for (let k = 0; k < g.S; k++) for (let r = 0; r < HELD_OUT_PER_SKILL; r++) h.push(st.probe(k));
    heldOut.set(t, h);
  };
  snap(0);
  for (let t = 1; t <= T; t++) {
    answers.push(st.ask(Math.floor(rnd() * g.S)));
    snap(t);
  }
  return { answers, mAt, heldOut, ability: st.ability };
}

/** Fingerprint of a learner's data, used to assert that no test learner is in the training set. */
export function fingerprint(l: Learner): string {
  let h1 = 0x811c9dc5, h2 = 0x1234567;
  const mix = (v: number) => { h1 = Math.imul(h1 ^ v, 16777619) >>> 0; h2 = Math.imul(h2 + v + 1, 0x9e3779b1) >>> 0; };
  mix(Math.floor(l.ability * 2 ** 30));
  for (const a of l.answers) mix(a.skill * 2 + a.correct);
  for (const t of [0, l.mAt.length - 1]) for (const v of l.mAt[t]!) mix(v);
  return `${h1.toString(16)}-${h2.toString(16)}-${l.answers.length}`;
}

/**
 * Randomly rewired links: the same number of prerequisite links, between uniformly random
 * pairs of distinct skills (no duplicates), each pointing from the lower to the higher
 * index so the result is still acyclic. Nothing else about the graph object is kept from
 * the real links except size and depth (depth is not given to any model).
 */
export function rewire(g: SkillGraph, rnd: () => number): SkillGraph {
  const E = g.numEdges / 2;
  const seen = new Set<number>();
  const pre: [number, number][] = [];
  const maxPairs = (g.S * (g.S - 1)) / 2;
  while (pre.length < Math.min(E, maxPairs)) {
    let a = Math.floor(rnd() * g.S), b = Math.floor(rnd() * g.S);
    if (a === b) continue;
    if (a > b) [a, b] = [b, a];
    if (seen.has(a * g.S + b)) continue;
    seen.add(a * g.S + b);
    pre.push([a, b]);
  }
  return fromPairs(g.S, pre, g.depth);
}

export function fromPairs(S: number, pre: [number, number][], depth: number[]): SkillGraph {
  const parents: number[][] = Array.from({ length: S }, () => []);
  const neighbors: number[][] = Array.from({ length: S }, () => []);
  const src: number[] = [], dst: number[] = [];
  for (const [a, b] of pre) {
    parents[b]!.push(a); neighbors[a]!.push(b); neighbors[b]!.push(a);
    src.push(a, b); dst.push(b, a);
  }
  return { S, parents, neighbors, depth, edgeIndex: [...src, ...dst], numEdges: src.length };
}

/** The same skills with no links at all. */
export function noLinks(g: SkillGraph): SkillGraph {
  return fromPairs(g.S, [], g.depth);
}

/** Prerequisite pairs [parent, child] of a graph. */
export function pairs(g: SkillGraph): [number, number][] {
  const out: [number, number][] = [];
  for (let k = 0; k < g.S; k++) for (const p of g.parents[k]!) out.push([p, k]);
  return out;
}
