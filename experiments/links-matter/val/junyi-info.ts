/**
 * Val exploratory probe on Junyi (NOT part of the pre-registered result; evaluation only,
 * aggregate numbers only; the data stay outside the repository).
 *
 * How much do the 191 expert prerequisite links tell about an unanswered exercise beyond
 * the item-response prediction? Same folds and frozen item-response settings as
 * real-eval.ts. For each test learner at N answers and each exercise not yet answered
 * that the learner later tries, record: the item-response prediction p, the label (first
 * later answer), and the evidence from the links among the first N answers:
 *   parent: none answered / every answered parent right / some answered parent wrong
 *   child:  the same for the exercises that have this one as a prerequisite
 * Then:
 *   1. coverage: share of predictions with any linked evidence
 *   2. conditional mutual information I(label; evidence | p decile), in bits, and its
 *      chance level from 200 within-decile shuffles
 *   3. logistic recalibration: label ~ logit(p) against label ~ logit(p) + evidence
 *      indicators, fitted on folds 1 to 10, scored on folds 11 to 30 (accuracy, AUC,
 *      log-loss; paired by fold, 95% t interval)
 *
 *   npx vite-node experiments/links-matter/val/junyi-info.ts -- <prepared.json> [N]
 */
import { readFileSync } from 'node:fs';
import { fitIrt, predictIrt } from '../baselines';
import { auc } from '../../single-learner/experiment';
import { rng, type Learner } from '../sim';
import { FROZEN, mean, paired } from './common';

const args = process.argv.slice(2).filter(a => a !== '--');
const file = args[0]!;
const N = Number(args[1] ?? 20);
const data = JSON.parse(readFileSync(file, 'utf8')) as { skills: string[]; pairs: [number, number][]; learners: [number, number][][] };
const S = data.skills.length;
const parents: number[][] = Array.from({ length: S }, () => []), children: number[][] = Array.from({ length: S }, () => []);
for (const [a, b] of data.pairs) { parents[b]!.push(a); children[a]!.push(b); }
const toLearner = (seq: [number, number][]): Learner => ({ answers: seq.map(([skill, correct]) => ({ skill, correct })), mAt: [], heldOut: new Map(), ability: NaN });

interface Rec { fold: number; p: number; y: number; par: number; chi: number } // 0 none, 1 all right, 2 some wrong
const recs: Rec[] = [];
for (let fold = 1; fold <= 30; fold++) {
  const start = (fold - 1) * 230;
  const cls = data.learners.slice(start, start + 200).map(toLearner);
  const test = data.learners.slice(start + 200, start + 230).map(toLearner);
  const model = fitIrt(S, cls, FROZEN.irt.variant, FROZEN.irt.iters);
  for (const l of test) {
    const answers = l.answers.slice(0, N);
    const right = new Uint8Array(S), wrong = new Uint8Array(S);
    for (const a of answers) (a.correct ? right : wrong)[a.skill] = 1;
    const p = predictIrt(model, answers, FROZEN.irt.prior);
    const done = new Uint8Array(S);
    for (let i = N; i < l.answers.length; i++) {
      const a = l.answers[i]!;
      if (done[a.skill] || right[a.skill] || wrong[a.skill]) continue;
      done[a.skill] = 1;
      const ev = (ns: number[]) => (ns.some(q => wrong[q]) ? 2 : ns.some(q => right[q]) ? 1 : 0);
      recs.push({ fold, p: p[a.skill]!, y: a.correct, par: ev(parents[a.skill]!), chi: ev(children[a.skill]!) });
    }
  }
}

// 1. coverage
const share = (f: (r: Rec) => boolean) => recs.filter(f).length / recs.length;
console.log(`Junyi, N = ${N}: ${recs.length} scored predictions (30 folds x 30 test learners), base rate ${mean(recs.map(r => r.y)).toFixed(3)}`);
console.log(`coverage: a parent answered ${(100 * share(r => r.par > 0)).toFixed(1)}%  (some parent wrong ${(100 * share(r => r.par === 2)).toFixed(1)}%); a child answered ${(100 * share(r => r.chi > 0)).toFixed(1)}%; either ${(100 * share(r => r.par > 0 || r.chi > 0)).toFixed(1)}%`);
for (const [name, key] of [['parent', 'par'], ['child', 'chi']] as const) {
  for (const v of [0, 1, 2]) {
    const sub = recs.filter(r => r[key] === v);
    if (!sub.length) continue;
    console.log(`  ${name} evidence ${['none', 'all right', 'some wrong'][v]!.padEnd(10)} n=${String(sub.length).padStart(5)}  share correct ${mean(sub.map(r => r.y)).toFixed(3)}  mean IRT p ${mean(sub.map(r => r.p)).toFixed(3)}`);
  }
}

// 2. conditional mutual information given the p decile
const sorted = recs.map(r => r.p).sort((a, b) => a - b);
const cuts = Array.from({ length: 9 }, (_, i) => sorted[Math.floor(((i + 1) * sorted.length) / 10)]!);
const dec = (p: number) => cuts.filter(c => p >= c).length;
function cmi(ev: number[]): number {
  const cnt = new Map<string, number>();
  const add = (k: string) => cnt.set(k, (cnt.get(k) ?? 0) + 1);
  recs.forEach((r, i) => { const d = dec(r.p); add(`${d}|${ev[i]}|${r.y}`); add(`${d}|${ev[i]}|*`); add(`${d}|*|${r.y}`); add(`${d}|*|*`); });
  let I = 0;
  for (const [k, n] of cnt) {
    const [d, e, y] = k.split('|');
    if (e === '*' || y === '*') continue;
    I += (n / recs.length) * Math.log2((n * cnt.get(`${d}|*|*`)!) / (cnt.get(`${d}|${e}|*`)! * cnt.get(`${d}|*|${y}`)!));
  }
  return I;
}
const ev = recs.map(r => r.par * 3 + r.chi);
const Hy = (() => { const q = mean(recs.map(r => r.y)); return -(q * Math.log2(q) + (1 - q) * Math.log2(1 - q)); })();
const I0 = cmi(ev);
const shuffled: number[] = [];
const r = rng(4242);
for (let t = 0; t < 200; t++) {
  const byDec = new Map<number, number[]>();
  recs.forEach((x, i) => { const d = dec(x.p); (byDec.get(d) ?? byDec.set(d, []).get(d)!).push(i); });
  const e2 = ev.slice();
  for (const ix of byDec.values()) {
    const vals = ix.map(i => ev[i]!);
    for (let i = vals.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [vals[i], vals[j]] = [vals[j]!, vals[i]!]; }
    ix.forEach((i, j) => (e2[i] = vals[j]!));
  }
  shuffled.push(cmi(e2));
}
shuffled.sort((a, b) => a - b);
console.log(`conditional mutual information I(label; link evidence | IRT decile) = ${(1000 * I0).toFixed(2)} millibits (label entropy ${(1000 * Hy).toFixed(0)} millibits, i.e. ${(100 * I0 / Hy).toFixed(2)}%); shuffled: median ${(1000 * shuffled[100]!).toFixed(2)}, 95th pct ${(1000 * shuffled[190]!).toFixed(2)}`);

// 3. logistic recalibration with and without link evidence
const logit = (p: number) => Math.log(Math.max(1e-6, p) / Math.max(1e-6, 1 - p));
const featA = (x: Rec) => [1, logit(x.p)];
const featB = (x: Rec) => [1, logit(x.p), x.par === 1 ? 1 : 0, x.par === 2 ? 1 : 0, x.chi === 1 ? 1 : 0, x.chi === 2 ? 1 : 0];
function fitLogistic(rows: Rec[], f: (x: Rec) => number[]): number[] {
  const D = f(rows[0]!).length;
  let w = new Array<number>(D).fill(0);
  for (let it = 0; it < 50; it++) {
    const g = new Array<number>(D).fill(0);
    const H = Array.from({ length: D }, () => new Array<number>(D).fill(0));
    for (const x of rows) {
      const v = f(x); const z = v.reduce((s, vi, i) => s + vi * w[i]!, 0); const q = 1 / (1 + Math.exp(-z));
      for (let i = 0; i < D; i++) { g[i]! += (x.y - q) * v[i]!; for (let j = 0; j < D; j++) H[i]![j]! += q * (1 - q) * v[i]! * v[j]!; }
    }
    for (let i = 0; i < D; i++) H[i]![i]! += 1e-6;
    // solve H d = g (Gaussian elimination)
    const A = H.map((row, i) => [...row, g[i]!]);
    for (let c = 0; c < D; c++) {
      let piv = c; for (let rr = c + 1; rr < D; rr++) if (Math.abs(A[rr]![c]!) > Math.abs(A[piv]![c]!)) piv = rr;
      [A[c], A[piv]] = [A[piv]!, A[c]!];
      for (let rr = 0; rr < D; rr++) if (rr !== c) { const fct = A[rr]![c]! / A[c]![c]!; for (let k = c; k <= D; k++) A[rr]![k]! -= fct * A[c]![k]!; }
    }
    const d = A.map((row, i) => row[D]! / row[i]!);
    w = w.map((wi, i) => wi + d[i]!);
  }
  return w;
}
const trainRows = recs.filter(x => x.fold <= 10);
const wA = fitLogistic(trainRows, featA), wB = fitLogistic(trainRows, featB);
console.log(`fitted on folds 1-10 (${trainRows.length} rows): without links [${wA.map(v => v.toFixed(3)).join(', ')}]; with link evidence [${wB.map(v => v.toFixed(3)).join(', ')}] (intercept, logit p, parent all right, parent some wrong, child all right, child some wrong)`);
const pred = (w: number[], f: (x: Rec) => number[], x: Rec) => 1 / (1 + Math.exp(-f(x).reduce((s, v, i) => s + v * w[i]!, 0)));
const perFold = (fn: (rows: Rec[]) => number) => Array.from({ length: 20 }, (_, i) => fn(recs.filter(x => x.fold === i + 11)));
const acc = (w: number[], f: (x: Rec) => number[]) => (rows: Rec[]) => mean(rows.map(x => ((pred(w, f, x) > 0.5 ? 1 : 0) === x.y ? 1 : 0)));
const ll = (w: number[], f: (x: Rec) => number[]) => (rows: Rec[]) => mean(rows.map(x => { const q = pred(w, f, x); return -(x.y ? Math.log(q) : Math.log(1 - q)); }));
const au = (w: number[], f: (x: Rec) => number[]) => (rows: Rec[]) => auc(rows.map(x => pred(w, f, x)), rows.map(x => x.y));
const irtAcc = (rows: Rec[]) => mean(rows.map(x => ((x.p > 0.5 ? 1 : 0) === x.y ? 1 : 0)));
const fmt = (d: ReturnType<typeof paired>, s = 100, dp = 2) => `${(s * d.mean).toFixed(dp)} [${(s * d.lo).toFixed(dp)}, ${(s * d.hi).toFixed(dp)}]`;
const aA = perFold(acc(wA, featA)), aB = perFold(acc(wB, featB)), uA = perFold(au(wA, featA)), uB = perFold(au(wB, featB)), lA = perFold(ll(wA, featA)), lB = perFold(ll(wB, featB));
console.log(`folds 11-30 (${recs.filter(x => x.fold > 10).length} rows): IRT raw accuracy ${mean(perFold(irtAcc)).toFixed(4)}; recalibrated ${mean(aA).toFixed(4)}; + link evidence ${mean(aB).toFixed(4)}`);
console.log(`  gain from link evidence: accuracy ${fmt(paired(aB, aA))} points; AUC ${fmt(paired(uB, uA), 1, 4)}; log-loss ${fmt(paired(lB, lA), 1, 4)} nats (negative is better)`);
// subset where links have something to say
const cov = (fn: (rows: Rec[]) => number) => (rows: Rec[]) => fn(rows.filter(x => x.par > 0 || x.chi > 0));
console.log(`  on the covered subset only: accuracy ${fmt(paired(perFold(cov(acc(wB, featB))), perFold(cov(acc(wA, featA)))))} points; log-loss ${fmt(paired(perFold(cov(ll(wB, featB))), perFold(cov(ll(wA, featA)))), 1, 4)}`);
