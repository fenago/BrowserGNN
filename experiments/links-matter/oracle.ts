/**
 * Diagnostic only, not one of the pre-registered methods and never counted as a "graph
 * model" or a "method without links": the estimate of someone who knows the simulator's
 * own rule (the links, every skill's difficulty, the answer noise) and does exact Bayesian
 * updating by Gibbs sampling. It shows how much there is to gain from the links at all.
 * Static simulators only (S1, S2, S3, S5); S4's changing mastery is not modelled.
 */
import { counts } from './baselines';
import { masteryP, pCorrect, type Answer, type Sim, type SkillGraph } from './sim';

export const ORACLE_GRID = Array.from({ length: 50 }, (_, i) => (i + 0.5) / 50); // ability is uniform on (0, 1)

export interface OracleOptions { burn: number; sweeps: number }

export function predictOracle(
  sim: Sim, g: SkillGraph, difficulty: number[], answers: Answer[], rnd: () => number,
  opt: OracleOptions = { burn: 60, sweeps: 240 },
): number[] {
  if (sim === 'S4') throw new Error('the oracle does not model changing mastery (S4)');
  const S = g.S;
  const children: number[][] = Array.from({ length: S }, () => []);
  for (let k = 0; k < S; k++) for (const p of g.parents[k]!) children[p]!.push(k);
  const { n, c } = counts(S, answers);
  // likelihood of the observed answers on k given m_k = 0 or 1
  const lik = (k: number, v: number) => {
    const p = pCorrect(sim, v);
    return p ** c[k]! * (1 - p) ** (n[k]! - c[k]!);
  };
  const lik0 = Float64Array.from({ length: S }, (_, k) => lik(k, 0));
  const lik1 = Float64Array.from({ length: S }, (_, k) => lik(k, 1));
  // start from a state the observations allow
  const m = new Uint8Array(S);
  for (let k = 0; k < S; k++) m[k] = lik1[k]! >= lik0[k]! && n[k]! > 0 ? 1 : 0;
  let ability = 0.5;
  const missing = (k: number) => { let x = 0; for (const p of g.parents[k]!) if (!m[p]) x++; return x; };
  const pm = (k: number, a: number) => { const p = masteryP(sim, a, difficulty[k]!, missing(k)); return m[k] ? p : 1 - p; };
  const sum = new Float64Array(S);
  const logw = new Float64Array(ORACLE_GRID.length);
  for (let sweep = 0; sweep < opt.burn + opt.sweeps; sweep++) {
    for (let k = 0; k < S; k++) {
      const p1 = masteryP(sim, ability, difficulty[k]!, missing(k));
      let w1 = p1 * lik1[k]!, w0 = (1 - p1) * lik0[k]!;
      m[k] = 1; for (const ch of children[k]!) w1 *= pm(ch, ability);
      m[k] = 0; for (const ch of children[k]!) w0 *= pm(ch, ability);
      const post = w1 + w0 > 0 ? w1 / (w1 + w0) : 0;
      m[k] = rnd() < post ? 1 : 0;
      if (sweep >= opt.burn) sum[k]! += post;
    }
    let mx = -Infinity;
    for (let i = 0; i < ORACLE_GRID.length; i++) {
      let lp = 0;
      for (let k = 0; k < S; k++) lp += Math.log(Math.max(pm(k, ORACLE_GRID[i]!), 1e-300));
      logw[i] = lp; if (lp > mx) mx = lp;
    }
    let z = 0;
    for (let i = 0; i < logw.length; i++) { logw[i] = Math.exp(logw[i]! - mx); z += logw[i]!; }
    let u = rnd() * z, pick = 0;
    for (let i = 0; i < logw.length; i++) { u -= logw[i]!; if (u <= 0) { pick = i; break; } pick = i; }
    ability = ORACLE_GRID[pick]!;
  }
  const g0 = pCorrect(sim, 0), g1 = pCorrect(sim, 1);
  return Array.from(sum, s => g0 + (g1 - g0) * (s / opt.sweeps));
}
