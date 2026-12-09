/**
 * Runs units of the links-matter experiment on worker threads and writes one JSON line
 * per unit.
 *
 *   npx esbuild experiments/links-matter/run.ts --bundle --platform=node --format=esm --outfile=experiments/links-matter/.build/run.mjs
 *   node experiments/links-matter/.build/run.mjs --phase dev  --settings <file> --out <file> [--seeds 1-6] [--sims S1,S2] [--sizes 12,50] [--methods a,b] [--no-placement]
 *   node experiments/links-matter/.build/run.mjs --phase test          # frozen settings, seeds 101 to 130, everything, once
 *
 * The test phase takes no options that could change what is run, reads only
 * settings.frozen.json, and refuses to start if its output file already exists.
 */
import { Worker, isMainThread, parentPort } from 'node:worker_threads';
import { appendFileSync, existsSync, readFileSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { cpus } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { DEV_SEEDS, SIMS, SIZES, TEST_SEEDS, type Sim } from './sim';
import { runUnit, type Settings, type UnitConfig, type UnitResult } from './unit';

const here = join(dirname(fileURLToPath(import.meta.url)), '..');

if (!isMainThread) {
  parentPort!.on('message', (cfg: UnitConfig) => {
    try {
      parentPort!.postMessage({ ok: true, result: runUnit(cfg) });
    } catch (e) {
      parentPort!.postMessage({ ok: false, error: String((e as Error).stack ?? e), cfg: { sim: cfg.sim, S: cfg.S, seed: cfg.seed } });
    }
  });
} else {
  const arg = (name: string) => { const i = process.argv.indexOf(`--${name}`); return i >= 0 ? process.argv[i + 1] : undefined; };
  const flag = (name: string) => process.argv.includes(`--${name}`);
  const phase = arg('phase') as 'dev' | 'test' | undefined;
  if (phase !== 'dev' && phase !== 'test') throw new Error('--phase dev|test is required');

  let settingsFile: string, out: string, seeds: number[], sims: Sim[], sizes: number[], methods: string[] | undefined, skipPlacement = false;
  if (phase === 'test') {
    for (const o of ['settings', 'out', 'seeds', 'sims', 'sizes', 'methods']) if (arg(o) !== undefined) throw new Error(`--${o} is not allowed in the test phase`);
    if (flag('no-placement')) throw new Error('--no-placement is not allowed in the test phase');
    settingsFile = join(here, 'settings.frozen.json');
    out = join(here, 'test-runs.jsonl');
    if (existsSync(out)) throw new Error(`${out} exists: the test seeds are run once. To check a rerun, move the file aside and compare.`);
    seeds = TEST_SEEDS; sims = SIMS; sizes = SIZES;
  } else {
    settingsFile = arg('settings') ?? (() => { throw new Error('--settings is required'); })();
    out = arg('out') ?? (() => { throw new Error('--out is required'); })();
    const [a, b] = (arg('seeds') ?? '1-20').split('-').map(Number);
    seeds = DEV_SEEDS.filter(s => s >= a! && s <= (b ?? a!));
    sims = (arg('sims')?.split(',') as Sim[] | undefined) ?? SIMS;
    sizes = arg('sizes')?.split(',').map(Number) ?? SIZES;
    methods = arg('methods')?.split(',');
    skipPlacement = flag('no-placement');
    if (seeds.some(s => TEST_SEEDS.includes(s))) throw new Error('test seeds in a development run');
  }
  const settingsText = readFileSync(settingsFile, 'utf8');
  const parsed = JSON.parse(settingsText) as { settings: Settings };
  const settings = parsed.settings;
  const settingsHash = createHash('sha256').update(settingsText).digest('hex').slice(0, 16);

  const tasks: UnitConfig[] = [];
  for (const S of [...sizes].sort((x, y) => y - x)) for (const sim of sims) for (const seed of seeds) tasks.push({ sim, S, seed, phase, settings, methods, skipPlacement });
  const total = tasks.length;
  const results: UnitResult[] = [];
  const nWorkers = Math.min(Number(arg('workers') ?? Math.max(1, cpus().length - 2)), total);
  const t0 = Date.now();
  writeFileSync(out, JSON.stringify({ header: true, phase, settingsFile: settingsFile.replace(here, '.'), settingsHash, seeds, sims, sizes, methods: methods ?? 'all', skipPlacement, started: new Date(t0).toISOString() }) + '\n');
  let done = 0, failed = false;
  await Promise.all(Array.from({ length: nWorkers }, () => new Promise<void>((resolve, reject) => {
    const w = new Worker(fileURLToPath(import.meta.url));
    const next = () => { const t = tasks.shift(); if (!t || failed) { void w.terminate(); resolve(); } else w.postMessage(t); };
    w.on('message', (msg: { ok: boolean; result?: UnitResult; error?: string; cfg?: unknown }) => {
      if (!msg.ok) { failed = true; reject(new Error(`unit failed ${JSON.stringify(msg.cfg)}: ${msg.error}`)); return; }
      results.push(msg.result!);
      appendFileSync(out, JSON.stringify(msg.result) + '\n');
      done++;
      if (done % 10 === 0 || done === total) console.log(`${done}/${total} units, ${((Date.now() - t0) / 1000).toFixed(0)} s`);
      next();
    });
    w.on('error', reject);
    next();
  })));
  if (results.length !== total) throw new Error(`expected ${total} units, got ${results.length}`);
  appendFileSync(out, JSON.stringify({ footer: true, units: results.length, seconds: (Date.now() - t0) / 1000 }) + '\n');
  console.log(`wrote ${out}: ${results.length} units in ${((Date.now() - t0) / 1000).toFixed(0)} s on ${nWorkers} workers`);
}
