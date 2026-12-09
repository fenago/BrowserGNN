/**
 * Generates results.md and results.json from the committed run log and the frozen settings.
 * Nothing in the results files is typed by hand.
 *
 *   npx vite-node experiments/links-matter/analyze.ts            # test-runs.jsonl -> results.md, results.json
 *   npx vite-node experiments/links-matter/analyze.ts -- --dev <dev-run.jsonl> <out.md>   # same tables for a development run
 */
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { ARCHS } from './nets';
import { N_VALUES, SIMS, SIZES, TEST_SEEDS, type Sim } from './sim';
import { column, finiteMean, loadRuns, placementColumn, type Metric } from './load';
import { excludesZero, paired, sd, type Paired } from './stats';
import { GRAPH_MODELS, NO_LINK_METHODS, argBest, primaryScore, type Best } from './select-best';
import { ALL_METHODS, type UnitResult } from './unit';

const here = dirname(fileURLToPath(import.meta.url));
const args = process.argv.slice(2).filter(a => a !== '--');
const dev = args[0] === '--dev';
const runFile = dev ? args[1]! : join(here, 'test-runs.jsonl');
const outMd = dev ? args[2]! : join(here, 'results.md');
const frozen = JSON.parse(readFileSync(join(here, 'settings.frozen.json'), 'utf8')) as { best: Record<string, Best> };
const { units, header } = loadRuns(runFile);
const seeds = [...new Set(units.map(u => u.seed))].sort((a, b) => a - b);
if (!dev) {
  if (seeds.join() !== TEST_SEEDS.join()) throw new Error('results need exactly the 30 test seeds');
  if (units.length !== SIMS.length * SIZES.length * TEST_SEEDS.length) throw new Error(`expected 450 units, got ${units.length}`);
}

const f3 = (v: number) => (Number.isFinite(v) ? v.toFixed(3) : 'n/a');
const pts = (v: number) => (Number.isFinite(v) ? `${v >= 0 ? '+' : ''}${(v * 100).toFixed(1)}` : 'n/a');
const ci = (p: Paired, scale = 100, digits = 1) => (Number.isFinite(p.lo) ? `${p.mean >= 0 ? '+' : ''}${(p.mean * scale).toFixed(digits)} [${(p.lo * scale).toFixed(digits)}, ${(p.hi * scale).toFixed(digits)}]` : 'n/a');
const ci3 = (p: Paired) => (Number.isFinite(p.lo) ? `${p.mean >= 0 ? '+' : ''}${p.mean.toFixed(3)} [${p.lo.toFixed(3)}, ${p.hi.toFixed(3)}]` : 'n/a');
const col = (sim: Sim, S: number, m: string, metric: Metric, N = 20) => column(units, sim, S, N, m, metric);
const mu = (sim: Sim, S: number, m: string, metric: Metric, N = 20) => finiteMean(col(sim, S, m, metric, N));
const place = (sim: Sim, S: number, m: string) => placementColumn(units, sim, S, m);
const archOf = (m: string) => m.split('-')[0]!;

const lines: string[] = [];
const say = (s = '') => lines.push(s);
const json: Record<string, unknown> = { runFile: runFile.split('/').pop(), header, seeds };

interface CellEval {
  sim: Sim; S: number; graph: string; noLinks: string;
  gainAcc: Paired; gainAuc: Paired; rewAcc: Paired; rewAuc: Paired; linkAcc: Paired; linkAuc: Paired;
  c1: boolean; c2: boolean | null;
}
const cells: CellEval[] = [];
for (const sim of SIMS) for (const S of SIZES) {
  const b = frozen.best[`${sim}-${S}`]!;
  const a = archOf(b.graph);
  const gainAcc = paired(col(sim, S, b.graph, 'acc'), col(sim, S, b.noLinks, 'acc'));
  const gainAuc = paired(col(sim, S, b.graph, 'auc'), col(sim, S, b.noLinks, 'auc'));
  const rewAcc = paired(col(sim, S, `${a}-rewired`, 'acc'), col(sim, S, b.noLinks, 'acc'));
  const rewAuc = paired(col(sim, S, `${a}-rewired`, 'auc'), col(sim, S, b.noLinks, 'auc'));
  const linkAcc = paired(col(sim, S, b.graph, 'acc'), col(sim, S, `${a}-none`, 'acc'));
  const linkAuc = paired(col(sim, S, b.graph, 'auc'), col(sim, S, `${a}-none`, 'auc'));
  const c1 = gainAcc.mean >= 0.05 && gainAuc.mean >= 0.03 && gainAcc.lo > 0 && gainAuc.lo > 0;
  const c2 = gainAcc.mean > 0 && gainAuc.mean > 0 ? rewAcc.mean <= 0.5 * gainAcc.mean && rewAuc.mean <= 0.5 * gainAuc.mean : null;
  cells.push({ sim, S, graph: b.graph, noLinks: b.noLinks, gainAcc, gainAuc, rewAcc, rewAuc, linkAcc, linkAuc, c1, c2 });
}
const cell = (sim: Sim, S: number) => cells.find(c => c.sim === sim && c.S === S)!;
const MAIN: Sim[] = ['S1', 'S2', 'S3', 'S4'];
const BIG = [50, 200];

// Criterion 1
const c1Sims = MAIN.filter(sim => BIG.every(S => cell(sim, S).c1));
const c1 = c1Sims.length >= 3;
// Criterion 2: only where there is a gain to lose
const c1Cells = cells.filter(c => MAIN.includes(c.sim) && BIG.includes(c.S) && c.c1);
const c2 = c1Cells.length > 0 && c1Cells.every(c => c.c2 === true);
// Criterion 3
const nullCells = SIZES.map(S => cell('S5', S));
const within = (p: Paired) => !excludesZero(p) || Math.abs(p.mean) < 0.01;
const c3 = nullCells.every(c => within(c.linkAcc) && within(c.linkAuc));
// Criterion 4
interface PlaceEval { sim: Sim; S: number; graph: string; noLinks: string; g: number; n: number; ratio: number; diff: Paired; pass: boolean; c1Model: string; c1ModelMean: number }
const places: PlaceEval[] = [];
for (const sim of SIMS) for (const S of SIZES) {
  const b = frozen.best[`${sim}-${S}`]!;
  const g = finiteMean(place(sim, S, b.placeGraph)), n = finiteMean(place(sim, S, b.placeNoLinks));
  const diff = paired(place(sim, S, b.placeGraph), place(sim, S, b.placeNoLinks));
  places.push({ sim, S, graph: b.placeGraph, noLinks: b.placeNoLinks, g, n, ratio: g / n, diff, pass: g <= 0.75 * n && diff.hi < 0, c1Model: b.graph, c1ModelMean: finiteMean(place(sim, S, b.graph)) });
}
const c4Sims = MAIN.filter(sim => BIG.every(S => places.find(p => p.sim === sim && p.S === S)!.pass));
const c4 = c4Sims.length >= 3;

const yes = (b: boolean) => (b ? 'PASS' : 'FAIL');
say(`# Do prerequisite links help? Results on the ${dev ? 'development' : 'test'} seeds`);
say();
say(`Generated by \`analyze.ts\` from \`${runFile.split('/').pop()}\` (${units.length} units, seeds ${seeds[0]} to ${seeds[seeds.length - 1]}, settings hash ${String(header.settingsHash)}). Simulated learners. Every interval is a two-sided 95% t interval of seed-by-seed differences. "Best" methods were chosen on development seeds and frozen (\`settings.frozen.json\`).`);
say();
say('## The four criteria');
say();
say(`1. **${yes(c1)}**: best graph model with real links beats the best method without links by at least 5 points of accuracy and 0.03 AUC at 20 answers, interval excluding zero, on both 50 and 200 skills, in at least three of S1 to S4. Simulators that pass on both sizes: ${c1Sims.length ? c1Sims.join(', ') : 'none'} (${c1Sims.length} of 4). Cells that pass: ${c1Cells.length} of 8.`);
say(`2. **${c1Cells.length === 0 ? 'FAIL (nothing to test)' : yes(c2)}**: the same model with rewired links loses at least half the gain. ${c1Cells.length === 0 ? 'No cell has a gain that meets criterion 1, so there is no gain for rewiring to remove.' : ''}`);
say(`3. **${yes(c3)}**: on the null simulator S5, real links minus no links for the chosen graph model is within noise of zero (interval includes zero, or smaller than 0.01), accuracy and AUC, all three sizes.`);
say(`4. **${yes(c4)}**: placement needs at least 25% fewer questions than the best method without links, on both 50 and 200 skills, in at least three of S1 to S4. Simulators that pass on both sizes: ${c4Sims.length ? c4Sims.join(', ') : 'none'} (${c4Sims.length} of 4).`);
say();
say(`**Breakthrough (all four): ${c1 && c2 && c3 && c4 ? 'yes' : 'no'}.**${!c1 ? ' In the pre-registered words: links do not help at this size with these models.' : !c2 ? ' In the pre-registered words: the model helps, the links are not shown to be the reason.' : ''}`);
say();

say('## Best graph model against best method without links, unanswered skills at 20 answers');
say();
say('Accuracy / AUC, mean over seeds. "Gain" = graph model with real links minus best method without links, in points of accuracy and in AUC, with its interval. "Exact" is the diagnostic that knows the simulator (not a method).');
say();
say('| Sim | Skills | Graph model | real links | no links | rewired | Best without links | its score | Gain, accuracy (points) | Gain, AUC | Rewired minus best without links (points / AUC) | Exact inference | C1 |');
say('|---|---|---|---|---|---|---|---|---|---|---|---|---|');
for (const c of cells) {
  const a = archOf(c.graph);
  const sc = (m: string) => `${f3(mu(c.sim, c.S, m, 'acc'))} / ${f3(mu(c.sim, c.S, m, 'auc'))}`;
  say(`| ${c.sim} | ${c.S} | ${a} | ${sc(c.graph)} | ${sc(`${a}-none`)} | ${sc(`${a}-rewired`)} | ${c.noLinks} | ${sc(c.noLinks)} | ${ci(c.gainAcc)} | ${ci3(c.gainAuc)} | ${pts(c.rewAcc.mean)} / ${c.rewAuc.mean >= 0 ? '+' : ''}${f3(c.rewAuc.mean)} | ${c.sim === 'S4' ? 'n/a' : sc('oracle')} | ${c.sim === 'S5' ? 'null' : BIG.includes(c.S) ? (c.c1 ? 'pass' : 'fail') : 'not counted'} |`);
}
say();
say('### How much the links could add at most (exact inference minus best method without links)');
say();
say('| Sim | Skills | Accuracy (points) | AUC |');
say('|---|---|---|---|');
for (const c of cells) if (c.sim !== 'S4') say(`| ${c.sim} | ${c.S} | ${ci(paired(col(c.sim, c.S, 'oracle', 'acc'), col(c.sim, c.S, c.noLinks, 'acc')))} | ${ci3(paired(col(c.sim, c.S, 'oracle', 'auc'), col(c.sim, c.S, c.noLinks, 'auc')))} |`);
say();

say('## Real links against no links, same architecture, every architecture (unanswered skills, 20 answers)');
say();
say('Accuracy points [interval] / AUC [interval]. This isolates message passing over the links: same network, same inputs, same training.');
say();
say(`| Sim | Skills | ${ARCHS.join(' | ')} |`);
say(`|---|---|${ARCHS.map(() => '---').join('|')}|`);
for (const sim of SIMS) for (const S of SIZES) {
  say(`| ${sim} | ${S} | ${ARCHS.map(a => `${ci(paired(col(sim, S, `${a}-real`, 'acc'), col(sim, S, `${a}-none`, 'acc')))} / ${ci3(paired(col(sim, S, `${a}-real`, 'auc'), col(sim, S, `${a}-none`, 'auc')))}`).join(' | ')} |`);
}
say();

say('## Null simulator S5 (criterion 3)');
say();
say('| Skills | Graph model | Real minus no links, accuracy (points) | Real minus no links, AUC | Within noise |');
say('|---|---|---|---|---|');
for (const c of nullCells) say(`| ${c.S} | ${archOf(c.graph)} | ${ci(c.linkAcc)} | ${ci3(c.linkAuc)} | ${within(c.linkAcc) && within(c.linkAuc) ? 'yes' : 'NO'} |`);
say();

say('## Placement: questions needed until 90% of skills are estimated correctly (criterion 4)');
say();
say('Mean questions over 10 learners per seed; the cap is twice the number of skills and counts as the cap when never reached. Difference = graph model minus best method without links (negative is fewer questions).');
say();
say('| Sim | Skills | Best graph model for placement | questions | Best without links | questions | Ratio | Difference [interval] | 25% fewer | Criterion-1 graph model, questions |');
say('|---|---|---|---|---|---|---|---|---|---|');
for (const p of places) say(`| ${p.sim} | ${p.S} | ${p.graph} | ${p.g.toFixed(1)} | ${p.noLinks} | ${p.n.toFixed(1)} | ${p.ratio.toFixed(2)} | ${ci(p.diff, 1, 1)} | ${p.sim === 'S5' ? 'null' : BIG.includes(p.S) ? (p.pass ? 'pass' : 'fail') : 'not counted'} | ${p.c1Model} ${p.c1ModelMean.toFixed(1)} |`);
say();
say('### Placement, every method (mean questions)');
say();
const placeMethods = ALL_METHODS.filter(m => m !== 'oracle');
say(`| Sim | Skills | ${placeMethods.join(' | ')} |`);
say(`|---|---|${placeMethods.map(() => '---').join('|')}|`);
for (const sim of SIMS) for (const S of SIZES) say(`| ${sim} | ${S} | ${placeMethods.map(m => finiteMean(place(sim, S, m)).toFixed(1)).join(' | ')} |`);
say();

say('## For information: if the best of each side were picked on these seeds instead');
say();
say('Picking winners on the same seeds that score them flatters both sides; shown only to check that the frozen choice did not hide a better graph model.');
say();
say('| Sim | Skills | Best graph model here | Best without links here | Gain, accuracy (points) | Gain, AUC |');
say('|---|---|---|---|---|---|');
for (const sim of SIMS) for (const S of SIZES) {
  const g = argBest(GRAPH_MODELS, m => primaryScore(units, sim, S, m)), n = argBest(NO_LINK_METHODS, m => primaryScore(units, sim, S, m));
  say(`| ${sim} | ${S} | ${g} | ${n} | ${ci(paired(col(sim, S, g, 'acc'), col(sim, S, n, 'acc')))} | ${ci3(paired(col(sim, S, g, 'auc'), col(sim, S, n, 'auc')))} |`);
}
say();

say('## Every method, unanswered skills');
for (const metric of ['acc', 'auc', 'ece'] as Metric[]) {
  say();
  say(`### ${metric === 'acc' ? 'Accuracy' : metric === 'auc' ? 'AUC' : 'Expected calibration error (lower is better)'}: mean over seeds${metric === 'ece' ? ', 20 answers only' : ' at 10 / 20 / 40 / 80 answers'}`);
  say();
  const cellsHere = SIMS.flatMap(sim => SIZES.map(S => ({ sim, S })));
  say(`| Method | ${cellsHere.map(c => `${c.sim} ${c.S}`).join(' | ')} |`);
  say(`|---|${cellsHere.map(() => '---').join('|')}|`);
  for (const m of ALL_METHODS) {
    say(`| ${m} | ${cellsHere.map(c => (metric === 'ece' ? f3(mu(c.sim, c.S, m, 'ece')) : N_VALUES.map(N => { const v = mu(c.sim, c.S, m, metric, N); return Number.isFinite(v) ? v.toFixed(2).replace(/^0/, '') : '-'; }).join(' '))).join(' | ')} |`);
  }
}
say();
say('Spread across seeds (standard deviation of the per-seed value, 20 answers), for the methods in the main table:');
say();
say('| Sim | Skills | Graph model accuracy sd | AUC sd | Best without links accuracy sd | AUC sd | Predictions per seed |');
say('|---|---|---|---|---|---|---|');
for (const c of cells) {
  const cnt = finiteMean(units.filter(u => u.sim === c.sim && u.S === c.S).map(u => u.byN[20]![c.graph]!.unseen.count));
  say(`| ${c.sim} | ${c.S} | ${f3(sd(col(c.sim, c.S, c.graph, 'acc')))} | ${f3(sd(col(c.sim, c.S, c.graph, 'auc')))} | ${f3(sd(col(c.sim, c.S, c.noLinks, 'acc')))} | ${f3(sd(col(c.sim, c.S, c.noLinks, 'auc')))} | ${cnt.toFixed(0)} |`);
}
say();

say('## Time in Node on this machine (not a browser), 200 skills');
say();
say('| Method | Pre-training, once per graph (ms) | Fine-tuning, per learner (ms) |');
say('|---|---|---|');
const u200 = units.filter(u => u.S === 200);
for (const m of ['irt', ...ARCHS.flatMap(a => [`${a}-real`, `${a}-none`])]) say(`| ${m} | ${finiteMean(u200.map(u => u.preMs[m] ?? NaN)).toFixed(0)} | ${m === 'irt' ? 'none' : finiteMean(u200.map(u => u.ftMs[m] ?? NaN)).toFixed(1)} |`);
say();
say('Measured while 14 workers shared the machine, so these are upper estimates.');
say();
say(`Leak guard: ${units.reduce((s, u) => s + u.leakCheck.overlap, 0)} test learners shared with a class across ${units.length} units (the run throws if this is not zero).`);

json.criteria = { c1, c2: c1Cells.length === 0 ? false : c2, c3, c4, c1Sims, c4Sims, c1CellsPassing: c1Cells.length };
json.cells = cells;
json.placement = places;

// Real data, if it was run
const realFile = join(here, 'real-runs.jsonl');
if (!dev && existsSync(realFile)) {
  const real = loadRuns(realFile);
  const ru = real.units as UnitResult[];
  const rcol = (m: string, metric: Metric, N: number, folds: (f: number) => boolean) => ru.filter(u => folds(u.seed)).map(u => u.byN[N]?.[m]?.unseen[metric] ?? NaN);
  const choose = (f: number) => f <= 10, score = (f: number) => f > 10;
  const sc = (m: string) => (finiteMean(rcol(m, 'acc', 20, choose)) + finiteMean(rcol(m, 'auc', 20, choose))) / 2;
  const g = argBest(GRAPH_MODELS, sc), n = argBest(NO_LINK_METHODS, sc), a = archOf(g);
  const gainAcc = paired(rcol(g, 'acc', 20, score), rcol(n, 'acc', 20, score)), gainAuc = paired(rcol(g, 'auc', 20, score), rcol(n, 'auc', 20, score));
  const rewAcc = paired(rcol(`${a}-rewired`, 'acc', 20, score), rcol(n, 'acc', 20, score)), rewAuc = paired(rcol(`${a}-rewired`, 'auc', 20, score), rcol(n, 'auc', 20, score));
  const linkAcc = paired(rcol(g, 'acc', 20, score), rcol(`${a}-none`, 'acc', 20, score)), linkAuc = paired(rcol(g, 'auc', 20, score), rcol(`${a}-none`, 'auc', 20, score));
  say();
  say('## Real data: Junyi Academy (evaluation only, non-commercial terms)');
  say();
  say(`Data: Junyi Academy Math Practicing Log. Haw-Shiuan Chang, Hwai-Jung Hsu and Kuan-Ta Chen, "Modeling Exercise Relationships in E-Learning: A Unified Approach," International Conference on Educational Data Mining (EDM), 2015. The data set has no named licence; its README says "Any form of commercial usage is not allowed!" and asks for this citation. Used for non-commercial research evaluation only. The data is not redistributed here: only aggregate scores are. Source and how to obtain it: README.md, "Real data: source, citation and terms".`);
  say();
  say(`Generated from \`real-runs.jsonl\` (${ru.length} folds of 200 class learners and 30 test learners; ${String(real.header.skills)} exercises, ${String(real.header.links)} prerequisite links among them; frozen settings ${String(real.header.settingsHash)}, no tuning on this data). Task: from a learner's first N answers, predict the first later answer on each exercise not yet answered. See REAL_DATA_PLAN.md for what differs from the simulation.`);
  say();
  say(`Chosen on folds 1 to 10: graph model **${g}**, method without links **${n}**. Scored on folds 11 to 30, at 20 answers:`);
  say();
  say('| Comparison | Accuracy (points) | AUC |');
  say('|---|---|---|');
  say(`| ${g} minus ${n} (criterion 1 direction) | ${ci(gainAcc)} | ${ci3(gainAuc)} |`);
  say(`| ${a}-rewired minus ${n} | ${ci(rewAcc)} | ${ci3(rewAuc)} |`);
  say(`| ${g} minus ${a}-none (same network, links removed) | ${ci(linkAcc)} | ${ci3(linkAuc)} |`);
  say();
  const dir = gainAcc.mean > 0 && gainAuc.mean > 0;
  say(`Direction of criterion 1 on real data: **${dir ? (gainAcc.lo > 0 && gainAuc.lo > 0 ? 'holds (positive, interval excludes zero)' : 'positive but inside the noise') : 'does not hold'}**; size against the 5-point and 0.03 bars: accuracy ${gainAcc.mean >= 0.05 ? 'meets' : 'below'}, AUC ${gainAuc.mean >= 0.03 ? 'meets' : 'below'}. Criterion 4 (placement) cannot be tested on a fixed log.`);
  say();
  say('### Every method on all 30 folds, unanswered exercises: accuracy / AUC / calibration error at 20 answers, and accuracy at 10 / 20 / 40 / 80');
  say();
  say('| Method | Accuracy | AUC | ECE | Accuracy by answers | AUC by answers |');
  say('|---|---|---|---|---|---|');
  const all = () => true;
  for (const m of ALL_METHODS.filter(x => x !== 'oracle')) {
    say(`| ${m} | ${f3(finiteMean(rcol(m, 'acc', 20, all)))} | ${f3(finiteMean(rcol(m, 'auc', 20, all)))} | ${f3(finiteMean(rcol(m, 'ece', 20, all)))} | ${N_VALUES.map(N => f3(finiteMean(rcol(m, 'acc', N, all)))).join(' ')} | ${N_VALUES.map(N => f3(finiteMean(rcol(m, 'auc', N, all)))).join(' ')} |`);
  }
  say();
  say('### Real links against no links and against rewired links, same architecture, all 30 folds, 20 answers');
  say();
  say('| Architecture | Real minus none, accuracy (points) | AUC | Real minus rewired, accuracy (points) | AUC |');
  say('|---|---|---|---|---|');
  for (const ar of ARCHS) say(`| ${ar} | ${ci(paired(rcol(`${ar}-real`, 'acc', 20, all), rcol(`${ar}-none`, 'acc', 20, all)))} | ${ci3(paired(rcol(`${ar}-real`, 'auc', 20, all), rcol(`${ar}-none`, 'auc', 20, all)))} | ${ci(paired(rcol(`${ar}-real`, 'acc', 20, all), rcol(`${ar}-rewired`, 'acc', 20, all)))} | ${ci3(paired(rcol(`${ar}-real`, 'auc', 20, all), rcol(`${ar}-rewired`, 'auc', 20, all)))} |`);
  say();
  say(`Share of scored answers that are correct at 20 answers: ${f3(finiteMean(ru.map(u => u.baseRate[20]!)))}. Scored predictions per fold at 20 answers: ${finiteMean(ru.map(u => u.byN[20]![g]!.unseen.count)).toFixed(0)}.`);
  json.real = { header: real.header, graph: g, noLinks: n, gainAcc, gainAuc, rewAcc, rewAuc, linkAcc, linkAuc };
}

writeFileSync(outMd, lines.join('\n') + '\n');
if (!dev) writeFileSync(join(here, 'results.json'), JSON.stringify(json, null, 2) + '\n');
console.log(lines.slice(0, 14).join('\n'));
console.log(`\nwrote ${outMd}`);
