/**
 * Development phase, last step: from the full development run (seeds 1 to 20), choose the
 * best methods per simulator and size and write settings.frozen.json.
 *
 *   npx vite-node experiments/links-matter/freeze.ts -- <tuned-settings.json> <dev-run.jsonl>
 */
import { readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { DEV_SEEDS, SIMS, SIZES } from './sim';
import { loadRuns } from './load';
import { chooseBest } from './select-best';

const [settingsFile, runFile] = process.argv.filter(a => a.endsWith('.json') || a.endsWith('.jsonl'));
const { settings } = JSON.parse(readFileSync(settingsFile!, 'utf8')) as { settings: unknown };
const { units, header } = loadRuns(runFile!);
const seeds = [...new Set(units.map(u => u.seed))].sort((a, b) => a - b);
if (seeds.join() !== DEV_SEEDS.join()) throw new Error(`the choice needs all development seeds and only those; got ${seeds.join()}`);
if (units.length !== SIMS.length * SIZES.length * DEV_SEEDS.length) throw new Error(`expected ${SIMS.length * SIZES.length * DEV_SEEDS.length} units, got ${units.length}`);
const best = chooseBest(units);
const out = join(dirname(fileURLToPath(import.meta.url)), 'settings.frozen.json');
writeFileSync(out, JSON.stringify({
  note: 'Frozen before any test-seed run. settings: tuned on development seeds 1 to 20 (see dev-log.md). best: chosen per simulator and size on development seeds 1 to 20.',
  devRunSettingsHash: header.settingsHash, settings, best,
}, null, 2) + '\n');
console.log(`wrote ${out}`);
for (const [k, b] of Object.entries(best)) console.log(k.padEnd(8), JSON.stringify(b));
