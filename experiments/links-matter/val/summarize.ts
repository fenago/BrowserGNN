/**
 * Val: summarise probe runs. For each file and N: every method's mean accuracy / AUC, and
 * paired differences (by seed, 95% t interval) for
 *   best graph model (real links) minus best method without links (IRT or any no-links network)
 *   the same architecture, real minus none (for the best graph model)
 *   exact inference minus best method without links (curriculum only)
 * "Best" is picked on the same seeds that score it (exploratory; this flatters both sides).
 *
 *   npx vite-node experiments/links-matter/val/summarize.ts -- <file.jsonl> ...
 */
import { readFileSync } from 'node:fs';
import { mean, paired } from './common';

const files = process.argv.slice(2).filter(a => a !== '--');
const ARCH = ['gcn', 'gat', 'sage', 'gin', 'dirsage', 'dirgat'];
const NOLINK = ['bayes', 'class', 'irt', ...ARCH.map(a => `${a}-none`)];
const pts = (d: ReturnType<typeof paired>) => `${d.mean >= 0 ? '+' : ''}${(100 * d.mean).toFixed(1)} [${(100 * d.lo).toFixed(1)}, ${(100 * d.hi).toFixed(1)}]`;
const a3 = (d: ReturnType<typeof paired>) => `${d.mean >= 0 ? '+' : ''}${d.mean.toFixed(3)} [${d.lo.toFixed(3)}, ${d.hi.toFixed(3)}]`;
for (const f of files) {
  const units = readFileSync(f, 'utf8').split('\n').filter(Boolean).map(l => JSON.parse(l) as { seed: number; byN: Record<string, Record<string, { acc: number; auc: number }>> });
  units.sort((a, b) => a.seed - b.seed);
  console.log(`\n## ${f.split('/').pop()} (${units.length} seeds x 30 test learners)`);
  for (const N of ['10', '20', '40']) {
    const col = (m: string, k: 'acc' | 'auc') => units.map(u => u.byN[N]?.[m]?.[k] ?? NaN);
    const score = (m: string) => (mean(col(m, 'acc')) + mean(col(m, 'auc'))) / 2;
    const arg = (c: string[]) => c.filter(m => Number.isFinite(score(m))).sort((a, b) => score(b) - score(a))[0]!;
    const g = arg(ARCH.map(a => `${a}-real`)), n = arg(NOLINK);
    const arch = g.replace('-real', '');
    const line = [`N=${N}: best graph ${g} ${mean(col(g, 'acc')).toFixed(3)}/${mean(col(g, 'auc')).toFixed(3)}`, `best no-links ${n} ${mean(col(n, 'acc')).toFixed(3)}/${mean(col(n, 'auc')).toFixed(3)}`,
      `irt ${mean(col('irt', 'acc')).toFixed(3)}`, `gain ${pts(paired(col(g, 'acc'), col(n, 'acc')))} pts, AUC ${a3(paired(col(g, 'auc'), col(n, 'auc')))}`,
      `${arch} real-none ${pts(paired(col(g, 'acc'), col(`${arch}-none`, 'acc')))}`, `${arch} rewired-none ${pts(paired(col(`${arch}-rewired`, 'acc'), col(`${arch}-none`, 'acc')))}`];
    if (Number.isFinite(mean(col('oracle', 'acc')))) line.push(`exact ${mean(col('oracle', 'acc')).toFixed(3)}, exact-best no-links ${pts(paired(col('oracle', 'acc'), col(n, 'acc')))}`);
    console.log(line.join(' | '));
  }
  const N = '20';
  const all = Object.keys(units[0]!.byN[N]!);
  console.log(`N=20 every method (acc/auc): ${all.map(m => `${m} ${mean(units.map(u => u.byN[N]![m]!.acc)).toFixed(3)}/${mean(units.map(u => u.byN[N]![m]!.auc)).toFixed(3)}`).join('; ')}`);
}
