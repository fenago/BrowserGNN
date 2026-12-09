/**
 * Runs the single-learner experiment and prints the tables in README.md.
 *
 *   npx vite-node experiments/single-learner/run.ts            # full run
 *   npx vite-node experiments/single-learner/run.ts -- --quick # 2 seeds, 12 and 50 skills
 *
 * Writes results.json next to this file.
 */
import { writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import {
  METHODS, N_VALUES, runSeed, mean, sd, paired,
  type Method, type Order, type SeedResult,
} from './experiment';

const quick = process.argv.includes('--quick');
const SIZES = quick ? [12, 50] : [12, 50, 200];
const ORDERS: Order[] = ['random', 'curriculum'];
const SEEDS = quick ? [1, 2] : [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
const LEARNERS = 30;

const LABEL: Record<Method, string> = {
  bayes: '(i) per-skill Bayesian average',
  smoothed: '(ii) + prerequisite smoothing',
  gcnSingle: '(iii) GCN, this learner only',
  noEdgesSingle: 'same network, no edges',
  gcnPretrained: 'GCN pre-trained, not fine-tuned',
  gcnFinetuned: '(iv) GCN pre-trained + fine-tuned',
  noEdgesFinetuned: 'same as (iv), no edges',
};

const fmt = (m: number, s: number) => (Number.isFinite(m) ? `${m.toFixed(3)} ± ${Number.isFinite(s) ? s.toFixed(3) : 'n/a'}` : 'n/a');

type Where = 'seen' | 'unseen';
type Metric = 'acc' | 'auc';

const all: Record<string, SeedResult[]> = {};
const lines: string[] = [];
const say = (s = '') => { lines.push(s); console.log(s); };

const t0 = performance.now();
for (const S of SIZES) {
  for (const order of ORDERS) {
    const key = `${S}-${order}`;
    const seeds = SEEDS.map(seed => runSeed({ S, order, seed, learners: LEARNERS }));
    all[key] = seeds;
    const col = (m: Method, N: number, where: Where, metric: Metric) => seeds.map(r => r.byN[N]![m][where][metric]);
    const enough = (N: number, where: Where) => mean(seeds.map(r => r.byN[N]!.bayes[where].count)) >= 60;

    say(`\n## ${S} skills, ${order} order (${LEARNERS} learners x ${SEEDS.length} seeds; mean ± sd across seeds)`);
    for (const where of ['seen', 'unseen'] as Where[]) {
      for (const metric of ['acc', 'auc'] as Metric[]) {
        say(`\n**${where} skills, ${metric === 'acc' ? 'accuracy' : 'AUC'}**\n`);
        say(`| method | ${N_VALUES.map(N => `N=${N}`).join(' | ')} |`);
        say(`|---|${N_VALUES.map(() => '---').join('|')}|`);
        for (const m of METHODS) {
          const cells = N_VALUES.map(N => (enough(N, where) ? fmt(mean(col(m, N, where, metric)), sd(col(m, N, where, metric))) : 'n/a'));
          say(`| ${LABEL[m]} | ${cells.join(' | ')} |`);
        }
        if (metric === 'acc') {
          const cells = N_VALUES.map(N => (enough(N, where) ? mean(seeds.map(r => r.baseRate[N]![where])).toFixed(3) : 'n/a'));
          say(`| share of held-out answers correct | ${cells.join(' | ')} |`);
          const counts = N_VALUES.map(N => Math.round(mean(seeds.map(r => r.byN[N]!.bayes[where].count))));
          say(`| predictions per seed | ${counts.join(' | ')} |`);
        }
      }
    }

    say(`\n**Paired differences across seeds (accuracy, then AUC). "+" beats, "-" loses, "=" inside the noise (two-sided 95% t interval)**\n`);
    say(`| comparison | where | ${N_VALUES.map(N => `N=${N}`).join(' | ')} |`);
    say(`|---|---|${N_VALUES.map(() => '---').join('|')}|`);
    const comparisons: [Method, Method][] = [
      ['smoothed', 'bayes'],
      ['gcnSingle', 'bayes'], ['gcnSingle', 'smoothed'], ['gcnSingle', 'noEdgesSingle'],
      ['gcnPretrained', 'bayes'], ['gcnPretrained', 'smoothed'],
      ['gcnFinetuned', 'bayes'], ['gcnFinetuned', 'smoothed'], ['gcnFinetuned', 'gcnPretrained'],
      ['gcnFinetuned', 'noEdgesFinetuned'], ['noEdgesSingle', 'bayes'], ['noEdgesSingle', 'smoothed'],
    ];
    for (const [a, b] of comparisons) {
      for (const where of ['seen', 'unseen'] as Where[]) {
        const cells = N_VALUES.map(N => {
          if (!enough(N, where)) return 'n/a';
          return (['acc', 'auc'] as Metric[]).map(metric => {
            const p = paired(col(a, N, where, metric), col(b, N, where, metric));
            if (!Number.isFinite(p.mean)) return 'n/a';
            const mark = p.beats ? '+' : p.loses ? '-' : '=';
            return `${p.mean >= 0 ? '+' : ''}${p.mean.toFixed(3)}${mark}`;
          }).join(' / ');
        });
        say(`| ${a} - ${b} | ${where} | ${cells.join(' | ')} |`);
      }
    }

    say(`\n**Training time per learner in Node (ms, mean)**\n`);
    say(`| | ${N_VALUES.map(N => `N=${N}`).join(' | ')} |`);
    say(`|---|${N_VALUES.map(() => '---').join('|')}|`);
    say(`| (iii) from scratch, 200 epochs | ${N_VALUES.map(N => mean(seeds.map(r => r.msSingle[N]!)).toFixed(1)).join(' | ')} |`);
    say(`| (iv) fine-tune, 30 epochs | ${N_VALUES.map(N => mean(seeds.map(r => r.msFinetune[N]!)).toFixed(1)).join(' | ')} |`);
    say(`\nPre-training once (200 simulated learners x 30 epochs): ${mean(seeds.map(r => r.msPretrain)).toFixed(0)} ms.`);
  }
}
say(`\nTotal run time: ${((performance.now() - t0) / 1000).toFixed(0)} s.`);

if (!quick) {
  const dir = fileURLToPath(new URL('.', import.meta.url));
  writeFileSync(`${dir}results.json`, JSON.stringify({ seeds: SEEDS, learners: LEARNERS, results: all }, null, 1));
  writeFileSync(`${dir}results.md`, lines.join('\n') + '\n');
}
