/**
 * Val exploratory probes (NOT part of the pre-registered result). One unit per call
 * line; writes one JSON line per unit.
 *
 *   npx vite-node experiments/links-matter/val/probe.ts -- curriculum <S1|S2|S3|S4|S5> <50|200> <seedFrom> <seedTo> <out.jsonl>
 *   npx vite-node experiments/links-matter/val/probe.ts -- strands <rho> <50|200> <seedFrom> <seedTo> <out.jsonl>
 *
 * curriculum: the links-matter simulators unchanged, but every learner (class and test)
 *   answers in curriculum order: answer t is on a skill drawn uniformly from the first
 *   min(S, max(2, ceil(S (t + 1) / 80))) skills in prerequisite order (the single-learner
 *   experiment's rule with an 80-answer horizon). Unanswered skills are then mostly deeper.
 * strands: S / 5 independent chains of 5 skills (depth 0 to 4). Each learner has a general
 *   ability g and one ability per strand, z_s = sqrt(rho) g + sqrt(1 - rho) e_s (all
 *   standard normal), so rho is the correlation between strands. A skill whose
 *   prerequisite is mastered is mastered with chance sigmoid(3 z_s - 1.4 depth + 2);
 *   with its prerequisite missing, 0.05. Answers show mastery exactly. Random order.
 *   rho = 1 is one ability (like S1); rho = 0 is fully independent strands.
 */
import { appendFileSync } from 'node:fs';
import { predictOracle } from '../oracle';
import {
  LearnerState, difficulties, fromPairs, makeGraph, pCorrect, sigmoid, stream,
  type Answer, type Learner, type Sim, type SkillGraph,
} from '../sim';
import { simTarget } from '../nets';
import { BASE_METHODS, NETS, runProbe, staticLearner, staticTarget } from './common';

const args = process.argv.slice(2).filter(a => a !== '--');
const [mode, p1, sizeArg, fromArg, toArg, out] = args;
const S = Number(sizeArg);
const seeds = Array.from({ length: Number(toArg) - Number(fromArg) + 1 }, (_, i) => Number(fromArg) + i);
const Ns = [10, 20, 40];

/** links-matter learner with a chosen order of skills */
function orderedLearner(sim: Sim, g: SkillGraph, difficulty: number[], T: number, snapshots: number[], rnd: () => number, choose: (t: number) => number): Learner {
  const st = new LearnerState(sim, g, difficulty, rnd);
  const answers: Answer[] = [], mAt: Uint8Array[] = [], heldOut = new Map<number, Answer[]>();
  const fixed = sim === 'S4' ? null : Uint8Array.from(st.m);
  const snap = (t: number) => {
    mAt.push(fixed ?? Uint8Array.from(st.m));
    if (!snapshots.includes(t)) return;
    const h: Answer[] = [];
    for (let k = 0; k < g.S; k++) for (let r = 0; r < 2; r++) h.push(st.probe(k));
    heldOut.set(t, h);
  };
  snap(0);
  for (let t = 1; t <= T; t++) { answers.push(st.ask(choose(t - 1))); snap(t); }
  return { answers, mAt, heldOut, ability: st.ability };
}

function gauss(rnd: () => number): number {
  return Math.sqrt(-2 * Math.log(Math.max(rnd(), 1e-12))) * Math.cos(2 * Math.PI * rnd());
}

for (const seed of seeds) {
  const t0 = Date.now();
  let res;
  if (mode === 'curriculum') {
    const sim = p1 as Sim;
    const g = makeGraph(S, seed);
    const difficulty = difficulties(sim, g, seed);
    const T = Math.max(80, 2 * S);
    const cr = stream(seed, sim, S, 'cls'), tr = stream(seed, sim, S, 'test');
    const chooser = (rnd: () => number) => (t: number) => Math.floor(rnd() * Math.min(S, Math.max(2, Math.ceil((S * (t + 1)) / 80))));
    const cls = Array.from({ length: 200 }, () => orderedLearner(sim, g, difficulty, T, [], cr, chooser(cr)));
    const tests = Array.from({ length: 30 }, () => orderedLearner(sim, g, difficulty, 80, Ns, tr, chooser(tr)));
    const orng = stream(seed, sim, S, 'train', 63);
    res = runProbe(g, cls, tests, Ns, [...BASE_METHODS, 'oracle', ...NETS], simTarget(sim), (p, salt) => stream(seed, sim, S, p, salt),
      undefined, sim === 'S4' ? undefined : a => predictOracle(sim, g, difficulty, a, orng));
  } else if (mode === 'strands') {
    const rho = Number(p1);
    const L = 5;
    const pre: [number, number][] = [];
    const depth: number[] = [];
    for (let k = 0; k < S; k++) { depth.push(k % L); if (k % L) pre.push([k - 1, k]); }
    const g = fromPairs(S, pre, depth);
    const learner = (rnd: () => number, T: number, snaps: number[]) => {
      const gen = gauss(rnd);
      const m = new Uint8Array(S);
      for (let s0 = 0; s0 < S; s0 += L) {
        const z = Math.sqrt(rho) * gen + Math.sqrt(1 - rho) * gauss(rnd);
        for (let d = 0; d < L; d++) {
          const k = s0 + d;
          const p = d > 0 && !m[k - 1] ? 0.05 : sigmoid(3 * z - 1.4 * d + 2);
          m[k] = rnd() < p ? 1 : 0;
        }
      }
      return staticLearner(m, T, snaps, rnd, () => Math.floor(rnd() * S), v => v);
    };
    // seeds 600+ and simulator label S2 only to get independent streams; nothing of S2 is used
    const cr = stream(seed, 'S2', S, 'cls', Math.round(rho * 20)), tr = stream(seed, 'S2', S, 'test', Math.round(rho * 20));
    const cls = Array.from({ length: 200 }, () => learner(cr, Math.max(80, 2 * S), []));
    const tests = Array.from({ length: 30 }, () => learner(tr, 80, Ns));
    res = runProbe(g, cls, tests, Ns, [...BASE_METHODS, ...NETS], staticTarget(v => pCorrect('S1', v)), (p, salt) => stream(seed, 'S2', S, p, salt));
  } else throw new Error('mode: curriculum | strands');
  appendFileSync(out!, JSON.stringify({ mode, p: p1, S, seed, byN: res.byN, seconds: (Date.now() - t0) / 1000 }) + '\n');
  console.log(`${mode} ${p1} ${S} seed ${seed} done in ${((Date.now() - t0) / 1000).toFixed(0)} s`);
}
