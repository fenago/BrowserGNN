/** Val: recompute the frozen "best" choices from the development run and compare. Prints only. */
import { readFileSync } from 'node:fs';
import { loadRuns } from '../load';
import { chooseBest } from '../select-best';
const [devRun, frozen] = process.argv.slice(2).filter(a => a !== '--');
const { units, header } = loadRuns(devRun!);
const seeds = [...new Set(units.map(u => u.seed))].sort((a, b) => a - b);
const f = JSON.parse(readFileSync(frozen!, 'utf8')) as { best: Record<string, unknown>; devRunSettingsHash: string };
const best = chooseBest(units);
console.log(`dev run: ${units.length} units, seeds ${seeds[0]}..${seeds.at(-1)} (${seeds.length}), settings hash ${header.settingsHash} (frozen file says ${f.devRunSettingsHash})`);
console.log(`recomputed best equals frozen best: ${JSON.stringify(best) === JSON.stringify(f.best)}`);
