/**
 * Val sanity case: a simulator in which the links trivially determine the answer.
 * Skills form stars (one root, four children). The root is mastered with chance 0.5,
 * independently of everything else; a child is mastered if and only if its root is.
 * There is no learner ability. Answers show mastery exactly.
 * If the pipeline is sound, graph models with real links must beat the same networks
 * with no links (and the item-response model) by a wide margin. Seeds 901 to 905.
 *
 * Also checks: (1) the three link sets reach the model as different edge tensors;
 * (2) flipping the answer on a hidden skill's root changes that skill's prediction with
 * real links and not with none; (3) pre-training loss falls.
 *
 *   npx vite-node experiments/links-matter/val/sanity.ts
 */
import { fromPairs, rewire, rng, stream, noLinks, type Answer, type Learner } from '../sim';
import { makeNet, pretrain, predictNet, getWeights, setWeights } from '../nets';
import { classAverage } from '../baselines';
import { BASE_METHODS, FROZEN, NETS, mean, paired, runProbe, staticLearner, staticTarget } from './common';

const pc = (m: number) => m;
const STAR = 5;

function starGraph(S: number) {
  const pre: [number, number][] = [];
  const depth: number[] = [];
  for (let k = 0; k < S; k++) {
    const root = k - (k % STAR);
    depth.push(k === root ? 0 : 1);
    if (k !== root) pre.push([root, k]);
  }
  return fromPairs(S, pre, depth);
}

function starLearner(S: number, T: number, rnd: () => number, snapshots: number[]): Learner {
  const m = new Uint8Array(S);
  for (let r = 0; r < S; r += STAR) { const v = rnd() < 0.5 ? 1 : 0; for (let k = r; k < r + STAR; k++) m[k] = v; }
  return staticLearner(m, T, snapshots, rnd, () => Math.floor(rnd() * S), pc);
}

const out: Record<string, unknown> = {};
for (const S of [50, 200]) {
  const g = starGraph(S);
  const rows: Record<string, number[]> = {};
  const aucs: Record<string, number[]> = {};
  for (const seed of [901, 902, 903, 904, 905]) {
    const cr = stream(seed, 'S5', S, 'cls'), tr = stream(seed, 'S5', S, 'test');
    const T = Math.max(80, 2 * S);
    const cls = Array.from({ length: 200 }, () => starLearner(S, T, cr, []));
    const tests = Array.from({ length: 30 }, () => starLearner(S, 80, tr, [20]));
    const res = runProbe(g, cls, tests, [20], [...BASE_METHODS, ...NETS], staticTarget(pc), (p, salt) => stream(seed, 'S5', S, p, salt));
    for (const [m, c] of Object.entries(res.byN[20]!)) { (rows[m] ??= []).push(c.acc); (aucs[m] ??= []).push(c.auc); }
  }
  const table: Record<string, string> = {};
  for (const m of Object.keys(rows)) table[m] = `${mean(rows[m]!).toFixed(3)} / ${mean(aucs[m]!).toFixed(3)}`;
  const gaps: Record<string, string> = {};
  for (const a of ['gcn', 'gat', 'sage', 'gin', 'dirsage', 'dirgat']) {
    const d = paired(rows[`${a}-real`]!, rows[`${a}-none`]!);
    gaps[a] = `${(100 * d.mean).toFixed(1)} [${(100 * d.lo).toFixed(1)}, ${(100 * d.hi).toFixed(1)}]`;
  }
  const best = paired(rows['dirsage-real']!, rows['irt']!);
  out[`S=${S}`] = { accAuc: table, realMinusNone_points: gaps, dirsageRealMinusIrt_points: `${(100 * best.mean).toFixed(1)} [${(100 * best.lo).toFixed(1)}, ${(100 * best.hi).toFixed(1)}]` };
  console.log(`\n=== star sanity, ${S} skills, 5 seeds x 30 learners, unanswered skills at 20 answers (accuracy / AUC)`);
  console.log(JSON.stringify(out[`S=${S}`], null, 1));
}

// ---- tensor-level and sensitivity checks on one 50-skill unit
{
  const S = 50, seed = 901, g = starGraph(S);
  const sets = { real: g, none: noLinks(g), rewired: rewire(g, stream(seed, 'S5', S, 'rewire', 0)) };
  const cr = stream(seed, 'S5', S, 'cls');
  const cls = Array.from({ length: 200 }, () => starLearner(S, 100, cr, []));
  const classAvg = classAverage(S, cls);
  console.log('\n=== edge tensors handed to the models (50 skills)');
  for (const [k, lg] of Object.entries(sets)) {
    const net = makeNet('gcn', lg, FROZEN.nets.gcn, rng(1));
    const E = net.numEdges, src = net.edges.slice(0, E), dst = net.edges.slice(E);
    const key = new Set(Array.from(src, (s, i) => `${s}-${dst[i]}`));
    const realKey = new Set(Array.from(g.edgeIndex.slice(0, g.numEdges), (s, i) => `${s}-${g.edgeIndex[g.numEdges + i]}`));
    const overlap = [...key].filter(x => realKey.has(x)).length;
    const sym = [...key].every(x => { const [a, b] = x.split('-'); return key.has(`${b}-${a}`); });
    console.log(`${k.padEnd(8)} directed edges ${E}, overlap with real ${overlap}, symmetric ${sym}, self-loops in list ${[...key].filter(x => x.split('-')[0] === x.split('-')[1]).length}`);
  }
  console.log('\n=== loss curve (mean BCE per epoch, 1 pass = 200 class learners) and sensitivity to the root answer');
  for (const arch of ['gcn', 'gat', 'sage', 'dirsage'] as const) for (const links of ['real', 'none'] as const) {
    const net = makeNet(arch, sets[links], FROZEN.nets[arch], stream(seed, 'S5', S, 'init', 0));
    const trnd = stream(seed, 'S5', S, 'train', 0);
    const curve: string[] = [];
    // the frozen schedule (30 passes) done one pass at a time; Adam restarts each pass, which only slows it
    for (let e = 0; e < FROZEN.train.preEpochs; e++) {
      const l = pretrain(net, staticTarget(pc), cls, classAvg, { ...FROZEN.train, preEpochs: 1 }, trnd);
      if ([0, 1, 4, 9, 19, 29].includes(e)) curve.push(l.toFixed(3));
    }
    // sensitivity: skill 1 is a child of root 0; answers: one answer on the root, plus 10 on far skills
    const far: Answer[] = Array.from({ length: 10 }, (_, i) => ({ skill: 25 + i, correct: i % 2 }));
    const w = getWeights(net);
    const pRight = predictNet(net, [{ skill: 0, correct: 1 }, ...far], classAvg)[1]!;
    setWeights(net, w);
    const pWrong = predictNet(net, [{ skill: 0, correct: 0 }, ...far], classAvg)[1]!;
    const pFarRight = predictNet(net, [{ skill: 40, correct: 1 }, ...far], classAvg)[1]!;
    const pFarWrong = predictNet(net, [{ skill: 40, correct: 0 }, ...far], classAvg)[1]!;
    console.log(`${arch}-${links}`.padEnd(14), `loss after pass 1,2,5,10,20,30: ${curve.join(' ')} | P(child right) root right ${pRight.toFixed(3)} / root wrong ${pWrong.toFixed(3)} | unrelated skill right ${pFarRight.toFixed(3)} / wrong ${pFarWrong.toFixed(3)}`);
  }
}
