/**
 * Val's review helpers (exploratory, NOT part of the pre-registered result).
 * Reuses the experiment's own fitMethods and scoreCell so that every probe runs the same
 * pipeline as the frozen test, only on different simulated learners.
 */
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { classAverage } from '../baselines';
import type { Target } from '../nets';
import { fitMethods, scoreCell, type Cell, type Settings } from '../unit';
import { type Answer, type Learner, type SkillGraph } from '../sim';

const here = dirname(fileURLToPath(import.meta.url));
export const FROZEN: Settings = (JSON.parse(readFileSync(join(here, '..', 'settings.frozen.json'), 'utf8')) as { settings: Settings }).settings;

export const BASE_METHODS = ['bayes', 'class', 'irt', 'smooth'];
export const NETS = ['gcn', 'gat', 'sage', 'gin', 'dirsage', 'dirgat'].flatMap(a => ['real', 'none', 'rewired'].map(l => `${a}-${l}`));

/** A learner whose mastery never changes: answers on chosen skills, exact or noisy. */
export function staticLearner(
  m: Uint8Array, T: number, snapshots: number[], rnd: () => number,
  chooseSkill: (t: number) => number, pc: (mastered: number) => number,
): Learner {
  const answers: Answer[] = [];
  const draw = (k: number): Answer => {
    const p = pc(m[k]!);
    return { skill: k, correct: (p === 1 ? 1 : p === 0 ? 0 : rnd() < p ? 1 : 0) };
  };
  for (let t = 0; t < T; t++) answers.push(draw(chooseSkill(t)));
  const heldOut = new Map<number, Answer[]>();
  for (const N of snapshots) {
    const h: Answer[] = [];
    for (let k = 0; k < m.length; k++) for (let r = 0; r < 2; r++) h.push(draw(k));
    heldOut.set(N, h);
  }
  const mAt = Array.from({ length: T + 1 }, () => m);
  return { answers, mAt, heldOut, ability: NaN };
}

export interface ProbeResult { byN: Record<number, Record<string, Cell>>; fitMs: number }

/** Fit every method on the class, score unanswered skills of the test learners at each N. */
export function runProbe(
  g: SkillGraph, cls: Learner[], tests: Learner[], Ns: number[], methods: string[], target: Target,
  rnd: (purpose: 'init' | 'train' | 'rewire', salt: number) => () => number,
  settings: Settings = FROZEN, oracle?: (a: Answer[]) => number[],
): ProbeResult {
  const S = g.S;
  const t0 = performance.now();
  const fit = fitMethods({ g, cls, classAvg: classAverage(S, cls), settings, methods, target, rnd, oracle });
  const fitMs = performance.now() - t0;
  const byN: ProbeResult['byN'] = {};
  for (const N of Ns) {
    const pools: Record<string, [number[], number[]]> = {};
    for (const m of Object.keys(fit.predictors)) pools[m] = [[], []];
    tests.forEach((l, ix) => {
      const answers = l.answers.slice(0, N);
      const seen = new Uint8Array(S);
      for (const a of answers) seen[a.skill] = 1;
      const held = l.heldOut.get(N)!;
      for (const m of Object.keys(fit.predictors)) {
        const p = fit.predictors[m]!(answers, ix, true);
        for (const h of held) if (!seen[h.skill]) { pools[m]![0].push(p[h.skill]!); pools[m]![1].push(h.correct); }
      }
    });
    byN[N] = Object.fromEntries(Object.entries(pools).map(([m, [s, y]]) => [m, scoreCell(s, y)]));
  }
  return { byN, fitMs };
}

/** Target for pre-training on a static simulator with exact or noisy answers. */
export const staticTarget = (pc: (m: number) => number): Target => (l, N, y, w) => {
  const m = l.mAt[Math.min(N, l.answers.length)]!;
  for (let k = 0; k < y.length; k++) { y[k] = pc(m[k]!); w[k] = 1; }
};

export const mean = (a: number[]) => a.reduce((s, v) => s + v, 0) / a.length;
export { paired, tCrit } from '../stats';
