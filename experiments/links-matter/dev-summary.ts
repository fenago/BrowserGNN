/**
 * Development-phase helper: prints, for each run log given, the mean over simulators and
 * sizes of accuracy, AUC and calibration error on unanswered skills, per method.
 *   npx vite-node experiments/links-matter/dev-summary.ts -- [--n 20] [--place] file1.jsonl file2.jsonl ...
 */
import { SIMS, SIZES } from './sim';
import { column, finiteMean, loadRuns, placementColumn } from './load';

const args = process.argv.slice(2).filter(a => a !== '--');
const nIx = args.indexOf('--n');
const N = nIx >= 0 ? Number(args[nIx + 1]) : 20;
const place = args.includes('--place');
const bySize = args.includes('--by-size');
const files = args.filter(a => a.endsWith(".jsonl"));
for (const f of files) {
  const { units } = loadRuns(f);
  const methods = [...new Set(units.flatMap(u => Object.keys(u.byN[N] ?? {})))];
  const seeds = new Set(units.map(u => u.seed)).size;
  console.log(`\n${f.split('/').pop()}  (${units.length} units, ${seeds} seeds, N=${N})`);
  for (const m of methods) {
    const groups = bySize ? SIZES.map(S => [S]) : [SIZES];
    const parts = groups.map(sz => {
      const cells = SIMS.flatMap(sim => sz.map(S => ({ sim, S }))).filter(c => units.some(u => u.sim === c.sim && u.S === c.S && u.byN[N]?.[m]));
      const acc = finiteMean(cells.map(c => finiteMean(column(units, c.sim, c.S, N, m, 'acc'))));
      const auc = finiteMean(cells.map(c => finiteMean(column(units, c.sim, c.S, N, m, 'auc'))));
      const ece = finiteMean(cells.map(c => finiteMean(column(units, c.sim, c.S, N, m, 'ece'))));
      const pl = place ? finiteMean(cells.map(c => finiteMean(placementColumn(units, c.sim, c.S, m)) / (2 * c.S))) : NaN;
      return `acc ${acc.toFixed(4)} auc ${auc.toFixed(4)} mean ${((acc + auc) / 2).toFixed(4)} ece ${ece.toFixed(4)}${place ? ` place/cap ${pl.toFixed(3)}` : ''}`;
    });
    console.log(`  ${m.padEnd(16)} ${parts.join('  |  ')}`);
  }
}
