/**
 * Val exploratory: on the strand simulator, can a model WITHOUT links learn the same
 * structure from the class's answers? Dense per-skill logistic regression: for each skill
 * k, P(mastered) from [1, logit of the learner's overall rate, and for every skill j: +1
 * answered right / -1 answered wrong / 0 not answered]. Trained on the 200 class learners
 * (5 prefixes each, lengths 10, 20, 40 and two uniform in 0..T), L2 0.01, 400 full-batch
 * gradient steps. The same learners as probe.ts strands (same streams, same order).
 *
 *   npx vite-node experiments/links-matter/val/dense.ts -- <rho> <S> <seedFrom> <seedTo> <out.jsonl>
 */
import { appendFileSync } from 'node:fs';
import { sigmoid, stream } from '../sim';
import { scoreCell } from '../unit';
import { staticLearner } from './common';

const [rhoA, sA, fA, tA, out] = process.argv.slice(2).filter(a => a !== '--');
const rho = Number(rhoA), S = Number(sA), L = 5;
const gauss = (rnd: () => number) => Math.sqrt(-2 * Math.log(Math.max(rnd(), 1e-12))) * Math.cos(2 * Math.PI * rnd());
const learner = (rnd: () => number, T: number, snaps: number[]) => {
  const gen = gauss(rnd);
  const m = new Uint8Array(S);
  for (let s0 = 0; s0 < S; s0 += L) {
    const z = Math.sqrt(rho) * gen + Math.sqrt(1 - rho) * gauss(rnd);
    for (let d = 0; d < L; d++) { const k = s0 + d; m[k] = rnd() < (d > 0 && !m[k - 1] ? 0.05 : sigmoid(3 * z - 1.4 * d + 2)) ? 1 : 0; }
  }
  return { l: staticLearner(m, T, snaps, rnd, () => Math.floor(rnd() * S), v => v), m };
};
const feat = (answers: { skill: number; correct: number }[]) => {
  const x = new Float64Array(S + 2); x[0] = 1;
  let C = 0;
  for (const a of answers) { x[2 + a.skill] = a.correct ? 1 : -1; C += a.correct; }
  const r = (C + 1) / (answers.length + 2); x[1] = Math.log(r / (1 - r));
  return x;
};
for (let seed = Number(fA); seed <= Number(tA); seed++) {
  const cr = stream(seed, 'S2', S, 'cls', Math.round(rho * 20)), tr = stream(seed, 'S2', S, 'test', Math.round(rho * 20));
  const cls = Array.from({ length: 200 }, () => learner(cr, Math.max(80, 2 * S), []));
  const tests = Array.from({ length: 30 }, () => learner(tr, 80, [10, 20, 40]));
  const pr = stream(seed, 'S2', S, 'perm', 1);
  const X: Float64Array[] = [], Y: Uint8Array[] = [];
  for (const { l, m } of cls) for (const N of [10, 20, 40, Math.floor(pr() * 81), Math.floor(pr() * 81)]) { X.push(feat(l.answers.slice(0, N))); Y.push(m); }
  const D = S + 2, W = Array.from({ length: S }, () => new Float64Array(D));
  for (let it = 0; it < 400; it++) for (let k = 0; k < S; k++) {
    const g = new Float64Array(D), w = W[k]!;
    for (let i = 0; i < X.length; i++) { const x = X[i]!; let z = 0; for (let d = 0; d < D; d++) z += w[d]! * x[d]!; const e = sigmoid(z) - Y[i]![k]!; for (let d = 0; d < D; d++) g[d]! += e * x[d]!; }
    for (let d = 0; d < D; d++) w[d]! -= 0.5 * (g[d]! / X.length + 0.01 * w[d]!);
  }
  const byN: Record<number, Record<string, unknown>> = {};
  for (const N of [10, 20, 40]) {
    const s: number[] = [], y: number[] = [];
    for (const { l } of tests) {
      const a = l.answers.slice(0, N), seen = new Set(a.map(q => q.skill)), x = feat(a);
      for (const h of l.heldOut.get(N)!) if (!seen.has(h.skill)) { const w = W[h.skill]!; let z = 0; for (let d = 0; d < D; d++) z += w[d]! * x[d]!; s.push(sigmoid(z)); y.push(h.correct); }
    }
    byN[N] = { dense: scoreCell(s, y) };
  }
  appendFileSync(out!, JSON.stringify({ rho, S, seed, byN }) + '\n');
  console.log(`dense rho ${rho} seed ${seed}`);
}
