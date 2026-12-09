/**
 * Real-data evaluation on the prepared Junyi file (see REAL_DATA_PLAN.md). Frozen
 * settings only; 30 folds on worker threads; writes aggregate scores, never the data.
 *
 *   npx esbuild experiments/links-matter/real-eval.ts --bundle --platform=node --format=esm --outfile=experiments/links-matter/.build/real-eval.mjs
 *   node experiments/links-matter/.build/real-eval.mjs <prepared.json>
 */
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import { appendFileSync, existsSync, readFileSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { cpus } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { classAverage } from './baselines';
import type { Target } from './nets';
import { N_VALUES, fromPairs, stream, type Answer, type Learner } from './sim';
import { ALL_METHODS, fitMethods, scoreCell, type Cell, type Settings } from './unit';

const here = join(dirname(fileURLToPath(import.meta.url)), '..');
export const FOLDS = 30, CLASS = 200, TEST = 30;

interface Prepared { skills: string[]; pairs: [number, number][]; stats: Record<string, number>; learners: [number, number][][] }

const toLearner = (seq: [number, number][]): Learner => ({ answers: seq.map(([skill, correct]) => ({ skill, correct })), mAt: [], heldOut: new Map(), ability: NaN });

/** y, w per skill: the learner's first answer at position >= N on that skill, where there is one. */
export const firstLaterAnswer: Target = (l, N, y, w) => {
  y.fill(0); w.fill(0);
  for (let i = N; i < l.answers.length; i++) {
    const a = l.answers[i]!;
    if (w[a.skill] === 0) { w[a.skill] = 1; y[a.skill] = a.correct; }
  }
};

export function runFold(data: Prepared, fold: number, settings: Settings) {
  const S = data.skills.length;
  const g = fromPairs(S, data.pairs, new Array<number>(S).fill(0));
  const start = (fold - 1) * (CLASS + TEST);
  const cls = data.learners.slice(start, start + CLASS).map(toLearner);
  const test = data.learners.slice(start + CLASS, start + CLASS + TEST).map(toLearner);
  const print = (l: Learner) => l.answers.map(a => a.skill * 2 + a.correct).join(',');
  const clsPrints = new Set(cls.map(print));
  const overlap = test.filter(l => clsPrints.has(print(l))).length;
  if (overlap > 0) throw new Error(`leak: ${overlap} test learners of fold ${fold} have a class learner's exact answer sequence`);

  const methods = ALL_METHODS.filter(m => m !== 'oracle');
  const fit = fitMethods({
    g, cls, classAvg: classAverage(S, cls), settings, methods, target: firstLaterAnswer,
    rnd: (purpose, salt) => stream(fold, 'S1', 0, purpose, salt), // size 0 is not a simulated size: these streams are used nowhere else
  });
  const byN: Record<number, Record<string, { unseen: Cell; seen: Cell }>> = {};
  const baseRate: Record<number, number> = {};
  const y = new Float64Array(S), w = new Float64Array(S);
  for (const N of N_VALUES) {
    const pools: Record<string, { seen: [number[], number[]]; unseen: [number[], number[]] }> = {};
    for (const m of methods) pools[m] = { seen: [[], []], unseen: [[], []] };
    let pos = 0, tot = 0;
    test.forEach((l, ix) => {
      const answers: Answer[] = l.answers.slice(0, N);
      const seen = new Uint8Array(S);
      for (const a of answers) seen[a.skill] = 1;
      firstLaterAnswer(l, N, y, w);
      for (const m of methods) {
        const p = fit.predictors[m]!(answers, ix, true);
        for (let k = 0; k < S; k++) {
          if (w[k] === 0) continue;
          const where = seen[k] ? 'seen' : 'unseen';
          pools[m]![where][0].push(p[k]!); pools[m]![where][1].push(y[k]!);
        }
      }
      for (let k = 0; k < S; k++) if (w[k] && !seen[k]) { pos += y[k]!; tot++; }
    });
    byN[N] = Object.fromEntries(methods.map(m => [m, { unseen: scoreCell(...pools[m]!.unseen), seen: scoreCell(...pools[m]!.seen) }]));
    baseRate[N] = pos / tot;
  }
  return { sim: 'JUNYI', S, seed: fold, phase: 'real', byN, baseRate, placement: {}, placementCap: 0, preMs: fit.preMs, ftMs: fit.ftMs, leakCheck: { classLearners: cls.length, testLearners: test.length, overlap } };
}

if (!isMainThread) {
  const { file, settings } = workerData as { file: string; settings: Settings };
  const data = JSON.parse(readFileSync(file, 'utf8')) as Prepared;
  parentPort!.on('message', (fold: number) => {
    try { parentPort!.postMessage({ ok: true, result: runFold(data, fold, settings) }); }
    catch (e) { parentPort!.postMessage({ ok: false, error: String((e as Error).stack ?? e) }); }
  });
} else if (process.argv[1] && process.argv[1].endsWith('real-eval.mjs')) {
  const file = process.argv[2];
  if (!file) throw new Error('usage: real-eval.mjs <prepared.json>');
  const out = join(here, 'real-runs.jsonl');
  if (existsSync(out)) throw new Error(`${out} exists: move it aside to rerun`);
  const settingsText = readFileSync(join(here, 'settings.frozen.json'), 'utf8');
  const settings = (JSON.parse(settingsText) as { settings: Settings }).settings;
  const data = JSON.parse(readFileSync(file, 'utf8')) as Prepared;
  if (data.learners.length < FOLDS * (CLASS + TEST)) throw new Error('not enough learners in the prepared file');
  writeFileSync(out, JSON.stringify({
    header: true, phase: 'real', settingsHash: createHash('sha256').update(settingsText).digest('hex').slice(0, 16),
    preparedSha256: createHash('sha256').update(readFileSync(file)).digest('hex'), stats: data.stats, skills: data.skills.length, links: data.pairs.length,
  }) + '\n');
  const folds = Array.from({ length: FOLDS }, (_, i) => i + 1);
  const t0 = Date.now();
  let done = 0;
  await Promise.all(Array.from({ length: Math.min(FOLDS, Math.max(1, cpus().length - 2)) }, () => new Promise<void>((resolve, reject) => {
    const wk = new Worker(fileURLToPath(import.meta.url), { workerData: { file, settings } });
    const next = () => { const f = folds.shift(); if (f === undefined) { void wk.terminate(); resolve(); } else wk.postMessage(f); };
    wk.on('message', (msg: { ok: boolean; result?: unknown; error?: string }) => {
      if (!msg.ok) { reject(new Error(msg.error)); return; }
      appendFileSync(out, JSON.stringify(msg.result) + '\n');
      console.log(`${++done}/${FOLDS} folds, ${((Date.now() - t0) / 1000).toFixed(0)} s`);
      next();
    });
    wk.on('error', reject);
    next();
  })));
  appendFileSync(out, JSON.stringify({ footer: true, units: done, seconds: (Date.now() - t0) / 1000 }) + '\n');
}
