/**
 * Value tests for experiments/links-matter: every simulator, baseline, measure and the
 * placement procedure is checked against a number worked out independently.
 */
import { describe, it, expect } from 'vitest';
import { Tensor, GraphData, SAGEConv, GATConv } from '../src';
import {
  LearnerState, baseP, difficulties, fingerprint, fromPairs, makeGraph, makeLearner, masteryP, pairs, rewire, rng, stream,
  GATE_LEAK, S4_FORGET, S4_LEARN, type Answer, type Sim, type SkillGraph,
} from '../experiments/links-matter/sim';
import { classAverage, fitIrt, irtP, irtPosterior, predictBayes, predictClass, predictIrt, predictSmoothed, THETA_GRID } from '../experiments/links-matter/baselines';
import { DirectedPair, F, features, makeNet, predictNet, pretrain, simTarget } from '../experiments/links-matter/nets';
import { predictOracle } from '../experiments/links-matter/oracle';
import { DEFAULT_SETTINGS, assertSeedAllowed, ece, mostUncertain, placeLearner, runUnit, scoreCell, shareRight } from '../experiments/links-matter/unit';
import { paired, tCrit } from '../experiments/links-matter/stats';

/** a random stream whose first draw (the learner's ability) is fixed */
const withAbility = (ability: number, rnd: () => number) => { let first = true; return () => (first ? ((first = false), ability) : rnd()); };

/** Empirical P(m_k = 1 | no prerequisite missing) and P(m_k = 1 | at least one missing) at a fixed ability, skills of one depth. */
function conditional(sim: Sim, g: SkillGraph, diff: number[], ability: number, depth: number, n: number, seed: number) {
  const rnd = rng(seed);
  const ok = [0, 0], miss = [0, 0];
  for (let i = 0; i < n; i++) {
    const st = new LearnerState(sim, g, diff, withAbility(ability, rnd));
    for (let k = 0; k < g.S; k++) {
      if (diff[k] !== depth || g.parents[k]!.length === 0) continue;
      const t = g.parents[k]!.every(p => st.m[p] === 1) ? ok : miss;
      t[0]! += st.m[k]!; t[1]!++;
    }
  }
  return { ok: ok[0]! / ok[1]!, miss: miss[0]! / miss[1]!, nOk: ok[1]!, nMiss: miss[1]! };
}
const se = (p: number, n: number) => Math.sqrt((p * (1 - p)) / n);

describe('links-matter simulators', () => {
  const g = makeGraph(50, 950);

  it('S5 (null): a skill is as likely mastered with its prerequisites missing as with them in place', () => {
    const diff = difficulties('S5', g, 950);
    for (const depth of [1, 2, 3]) {
      const expected = baseP(0.5, depth);
      const r = conditional('S5', g, diff, 0.5, depth, 4000, 7);
      expect(r.nOk).toBeGreaterThan(1000); expect(r.nMiss).toBeGreaterThan(1000);
      expect(Math.abs(r.ok - expected)).toBeLessThan(4 * se(expected, r.nOk));
      expect(Math.abs(r.miss - expected)).toBeLessThan(4 * se(expected, r.nMiss));
    }
    // exact, by the rule itself
    expect(masteryP('S5', 0.5, 2, 0)).toBe(masteryP('S5', 0.5, 2, 2));
  });

  it('S5 difficulty is a permutation of the depths and is not the depth', () => {
    const diff = difficulties('S5', g, 950);
    expect([...diff].sort()).toEqual([...g.depth].sort());
    expect(diff.filter((d, k) => d !== g.depth[k]).length).toBeGreaterThan(20);
    expect(difficulties('S1', g, 950)).toEqual(g.depth);
  });

  it('S1 hard gate: 0.05 with a prerequisite missing, the ability rule otherwise', () => {
    const r = conditional('S1', g, g.depth, 0.5, 2, 4000, 8);
    expect(Math.abs(r.miss - GATE_LEAK)).toBeLessThan(4 * se(GATE_LEAK, r.nMiss));
    expect(Math.abs(r.ok - baseP(0.5, 2))).toBeLessThan(4 * se(baseP(0.5, 2), r.nOk));
    expect(baseP(0.5, 2)).toBeCloseTo(1 / (1 + Math.exp(-(4 - 2.8 - 0.5))), 12); // 0.668
  });

  it('S2 soft: each missing prerequisite halves the chance', () => {
    expect(masteryP('S2', 0.5, 2, 0)).toBeCloseTo(0.66819, 4);
    expect(masteryP('S2', 0.5, 2, 1)).toBeCloseTo(0.33409, 4);
    expect(masteryP('S2', 0.5, 2, 2)).toBeCloseTo(0.16705, 4);
    const r = conditional('S2', g, g.depth, 0.5, 2, 4000, 9);
    expect(r.miss).toBeGreaterThan(0.15); expect(r.miss).toBeLessThan(0.36); // between two missing and one missing
  });

  it('S3 answers: 0.90 correct when mastered, 0.20 when not; S1 answers show mastery exactly', () => {
    const rnd = rng(3);
    const hit = [[0, 0], [0, 0]];
    for (let i = 0; i < 400; i++) {
      const st = new LearnerState('S3', g, g.depth, rnd);
      for (let k = 0; k < g.S; k++) { const a = st.ask(k); hit[st.m[k]!]![0]! += a.correct; hit[st.m[k]!]![1]!++; }
    }
    expect(Math.abs(hit[1]![0]! / hit[1]![1]! - 0.9)).toBeLessThan(4 * se(0.9, hit[1]![1]!));
    expect(Math.abs(hit[0]![0]! / hit[0]![1]! - 0.2)).toBeLessThan(4 * se(0.2, hit[0]![1]!));
    const st = new LearnerState('S1', g, g.depth, rng(4));
    for (let k = 0; k < g.S; k++) expect(st.ask(k).correct).toBe(st.m[k]);
  });

  it('S4: mastery changes at the stated rates; S1 mastery never changes', () => {
    const rnd = rng(5);
    let lost = 0, atRisk = 0, learned = 0, tries = 0;
    for (let i = 0; i < 300; i++) {
      const st = new LearnerState('S4', g, g.depth, rnd);
      for (let t = 0; t < 40; t++) {
        const k = Math.floor(rnd() * g.S);
        const before = Uint8Array.from(st.m);
        const eligible = !before[k] && g.parents[k]!.every(p => before[p] === 1);
        st.ask(k);
        for (let j = 0; j < g.S; j++) if (j !== k && before[j]) { atRisk++; if (!st.m[j]) lost++; }
        if (eligible) { tries++; learned += st.m[k]!; }
      }
    }
    expect(Math.abs(lost / atRisk - S4_FORGET)).toBeLessThan(4 * se(S4_FORGET, atRisk));
    expect(Math.abs(learned / tries - S4_LEARN)).toBeLessThan(4 * se(S4_LEARN, tries));
    const l = makeLearner('S1', g, g.depth, 80, [20, 80], rng(6));
    expect(l.mAt[0]).toBe(l.mAt[80]);
    const l4 = makeLearner('S4', g, g.depth, 80, [20, 80], rng(6));
    expect(Array.from(l4.mAt[0]!)).not.toEqual(Array.from(l4.mAt[80]!));
    expect(l4.heldOut.get(80)!.every(h => h.correct === l4.mAt[80]![h.skill])).toBe(true);
  });

  it('rewiring keeps the number of links, stays acyclic, has no duplicates and moves most links', () => {
    const r = rewire(g, rng(11));
    const pr = pairs(r), real = new Set(pairs(g).map(p => p.join('>')));
    expect(pr.length).toBe(pairs(g).length);
    expect(r.numEdges).toBe(g.numEdges);
    expect(new Set(pr.map(p => p.join('>'))).size).toBe(pr.length);
    expect(pr.every(([a, b]) => a < b)).toBe(true);
    expect(pr.filter(p => real.has(p.join('>'))).length).toBeLessThan(pr.length * 0.2);
  });
});

describe('links-matter baselines, by hand', () => {
  const ans: Answer[] = [{ skill: 0, correct: 1 }, { skill: 0, correct: 1 }, { skill: 1, correct: 0 }];
  it('Bayesian average', () => {
    // g = (2 + 1) / (3 + 2) = 0.6; skill 0: (2 + 1.2) / 4; skill 1: 1.2 / 3; skill 2: 0.6
    const p = predictBayes(3, ans, 2);
    expect(p[0]).toBeCloseTo(0.8, 12); expect(p[1]).toBeCloseTo(0.4, 12); expect(p[2]).toBeCloseTo(0.6, 12);
  });
  it('class average and its update', () => {
    const cls = [{ answers: [{ skill: 0, correct: 1 }, { skill: 1, correct: 0 }] }, { answers: [{ skill: 0, correct: 1 }, { skill: 0, correct: 0 }] }] as never;
    const avg = classAverage(3, cls);
    expect(avg[0]).toBeCloseTo(3 / 5, 12); expect(avg[1]).toBeCloseTo(1 / 3, 12); expect(avg[2]).toBeCloseTo(0.5, 12);
    const p = predictClass(avg, ans, 2);
    expect(p[0]).toBeCloseTo((2 + 1.2) / 4, 12); expect(p[1]).toBeCloseTo((2 / 3) / 3, 12); expect(p[2]).toBeCloseTo(0.5, 12);
  });
  it('prerequisite smoothing over one and two hops', () => {
    const chain = fromPairs(3, [[0, 1], [1, 2]], [0, 1, 2]);
    const one = predictSmoothed(chain, ans, 2, 0.5, 1);
    // skill 2: neighbour 1 has n = 1, c = 0 at weight 0.5 -> (0 + 1.2) / (0.5 + 2)
    expect(one[2]).toBeCloseTo(1.2 / 2.5, 12);
    // skill 1: own (1, 0) + 0.5 * skill 0 (2, 2) -> (1 + 1.2) / (2 + 2)
    expect(one[1]).toBeCloseTo(2.2 / 4, 12);
    const two = predictSmoothed(chain, ans, 2, 0.5, 2);
    // skill 2: + 0.25 * skill 0 (2, 2) -> (0.5 + 1.2) / (0.5 + 0.5 + 2)
    expect(two[2]).toBeCloseTo(1.7 / 3, 12);
  });
  it('item-response curve, posterior and prediction', () => {
    const m = { a: Float64Array.from([1, 2]), b: Float64Array.from([0, 1]), guess: 0.1, slip: 0.2 };
    expect(irtP(m, 1, 1.5)).toBeCloseTo(0.1 + 0.7 / (1 + Math.exp(-1)), 12);
    // independent numeric posterior after one correct answer on skill 0
    const w = THETA_GRID.map(t => Math.exp(-0.5 * t * t) * (0.1 + 0.7 / (1 + Math.exp(-t))));
    const z = w.reduce((s, v) => s + v, 0);
    const post = irtPosterior(m, [{ skill: 0, correct: 1 }]);
    post.forEach((v, i) => expect(v).toBeCloseTo(w[i]! / z, 10));
    const expected1 = THETA_GRID.reduce((s, t, i) => s + (w[i]! / z) * (0.1 + 0.7 / (1 + Math.exp(-2 * (t - 1)))), 0);
    const p = predictIrt(m, [{ skill: 0, correct: 1 }], 2);
    expect(p[1]).toBeCloseTo(expected1, 10);
    const expected0 = THETA_GRID.reduce((s, t, i) => s + (w[i]! / z) * (0.1 + 0.7 / (1 + Math.exp(-t))), 0);
    expect(p[0]).toBeCloseTo((1 + 2 * expected0) / 3, 10);
  });
  it('item-response fit recovers known difficulties', () => {
    const trueB = [-1.5, -0.5, 0, 0.5, 1.5];
    const rnd = rng(21);
    const gauss = () => Math.sqrt(-2 * Math.log(Math.max(rnd(), 1e-12))) * Math.cos(2 * Math.PI * rnd());
    const cls = Array.from({ length: 600 }, () => {
      const th = gauss();
      const answers: Answer[] = [];
      for (let r = 0; r < 4; r++) trueB.forEach((b, k) => answers.push({ skill: k, correct: rnd() < 1 / (1 + Math.exp(-(th - b))) ? 1 : 0 }));
      return { answers };
    }) as never;
    const m = fitIrt(5, cls, '1pl', 400);
    trueB.forEach((b, k) => expect(Math.abs(m.b[k]! - b)).toBeLessThan(0.2));
    expect(m.guess).toBe(0);
  });
});

describe('links-matter measures and placement, by hand', () => {
  it('calibration error', () => {
    // bins [0.2, 0.3) holds 0.2, 0.2 (labels 0, 1): |0.4 - 1| ; bin [0.9, 1] holds 0.9, 1.0 (labels 1, 1): |1.9 - 2|
    expect(ece([0.2, 0.2, 0.9, 1.0], [0, 1, 1, 1])).toBeCloseTo((0.6 + 0.1) / 4, 12);
    expect(ece([0.25, 0.75], [0, 1])).toBeCloseTo(0.25, 12);
  });
  it('a cell needs 60 predictions; accuracy and AUC on a known case', () => {
    expect(scoreCell([0.9], [1]).acc).toBeNaN();
    const scores = Array.from({ length: 100 }, (_, i) => (i < 50 ? 0.2 : 0.8));
    const labels = Array.from({ length: 100 }, (_, i) => (i < 40 || (i >= 50 && i < 60) ? 0 : 1));
    const c = scoreCell(scores, labels); // low group: 40 zeros, 10 ones; high group: 10 zeros, 40 ones
    expect(c.acc).toBeCloseTo(0.8, 12);
    expect(c.auc).toBeCloseTo((40 * 40 + 0.5 * (40 * 10 + 10 * 40)) / 2500, 12); // 0.8
    expect(c.ece).toBeCloseTo(0, 12);
  });
  it('most uncertain skill and its tie-breaks', () => {
    expect(mostUncertain([0.9, 0.45, 0.6], [0, 0, 0], false)).toBe(1);
    expect(mostUncertain([0.4, 0.6, 0.6], [1, 1, 0], false)).toBe(2);
    expect(mostUncertain([0.4, 0.6, 0.9], [1, 1, 0], true)).toBe(2);
    expect(shareRight([0.9, 0.2, 0.7, 0.1], Uint8Array.from([1, 0, 0, 0]))).toBe(0.75);
  });
  it('placement counts questions until 90% of skills are right', () => {
    // 10 unlinked skills, the learner has mastered exactly skills 0, 1, 2 (ability draw fixed, then a scripted stream).
    const g = fromPairs(10, [], new Array(10).fill(0));
    const script = [0.5, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1].map(v => Math.min(v, 0.999999));
    let i = 0;
    const st = new LearnerState('S1', g, new Array(10).fill(10), () => script[i++] ?? 0.5);
    expect(Array.from(st.m)).toEqual([1, 1, 1, 0, 0, 0, 0, 0, 0, 0]);
    // A method that knows only what it has asked and otherwise says 0.4: starts 70% right,
    // asks skills 0, 1 in order (all equally uncertain), and is 90% right after two questions.
    const known = (a: Answer[]) => { const p = new Array<number>(10).fill(0.4); for (const x of a) p[x.skill] = x.correct; return p; };
    expect(placeLearner(st, known, 20, false)).toBe(2);
    // A method that is right from the start needs no questions; one that never learns hits the cap.
    expect(placeLearner(st, () => Array.from(st.m), 20, false)).toBe(0);
    expect(placeLearner(st, () => new Array<number>(10).fill(0.4), 20, false)).toBe(20);
  });
  it('paired interval', () => {
    // differences 1, 2, 3, 4: mean 2.5, sd 1.29099, se 0.64550, t(3) = 3.182 -> half-width 2.05398
    const r = paired([2, 4, 6, 8], [1, 2, 3, 4]);
    expect(r.mean).toBeCloseTo(2.5, 12); expect(r.lo).toBeCloseTo(2.5 - 2.05398, 3); expect(r.hi).toBeCloseTo(2.5 + 2.05398, 3);
    expect(tCrit(29)).toBeCloseTo(2.045, 3); expect(tCrit(19)).toBeCloseTo(2.093, 3);
    expect(paired([1, NaN, 3], [0, 5, 1]).n).toBe(2);
  });
});

describe('links-matter networks', () => {
  const g = fromPairs(5, [[0, 1], [0, 2], [1, 3], [2, 3], [3, 4]], [0, 1, 1, 2, 3]);
  const avg = [0.8, 0.6, 0.6, 0.4, 0.2];
  const s = { hidden: 8, layers: 2, heads: 2 };
  const a1: Answer[] = [{ skill: 0, correct: 1 }, { skill: 3, correct: 0 }];
  const a2: Answer[] = [{ skill: 0, correct: 1 }, { skill: 3, correct: 0 }, { skill: 1, correct: 1 }, { skill: 1, correct: 0 }];

  it('features, by hand', () => {
    const x = features(5, a2, avg); // N = 4, C = 2
    expect(Array.from(x.slice(F, 2 * F)).map(v => +v.toFixed(5))).toEqual([0.4, 0, 0, 0, +(Math.log(5) / 6).toFixed(5), 0.2]);
    expect(x[0]).toBeCloseTo(0.2, 6); expect(x[1]).toBe(1); expect(x[3 * F + 1]).toBe(-1); expect(x[4 * F]).toBe(0);
  });

  it('with no links a skill ignores other skills; with links it does not', () => {
    // a1 and a2 differ only in skill 1's own answers; their overall rate is equal (2/4 and 3/6) but
    // the answer count differs, so compare inputs where only skill 1's own columns change.
    const xa = features(5, a2, avg), xb = Float32Array.from(xa);
    xb[F] = 1; xb[F + 1] = -1; xb[F + 2] = 1;
    for (const arch of ['gcn', 'gat', 'sage', 'gin', 'dirsage', 'dirgat'] as const) {
      const out = (links: SkillGraph, x: Float32Array) => {
        const net = makeNet(arch, links, s, rng(31));
        return Array.from(net.model.forward(new GraphData({ x, numNodes: 5, numFeatures: F, edgeIndex: net.edges, numEdges: net.numEdges })).x.data);
      };
      const none = fromPairs(5, [], g.depth);
      const n0 = out(none, xa), n1 = out(none, xb);
      for (const k of [0, 2, 3, 4]) expect(n1[k]).toBe(n0[k]);
      expect(n1[1]).not.toBe(n0[1]);
      const r0 = out(g, xa), r1 = out(g, xb);
      expect(Math.abs(r1[3]! - r0[3]!)).toBeGreaterThan(1e-6); // skill 3 is a dependent of skill 1
      expect(Math.abs(r1[0]! - r0[0]!)).toBeGreaterThan(1e-6); // skill 0 is its prerequisite
      expect(r0.every(Number.isFinite)).toBe(true);
    }
  });

  it('same seed, same network; prediction is a probability', () => {
    const p1 = predictNet(makeNet('dirgat', g, s, rng(5)), a1, avg), p2 = predictNet(makeNet('dirgat', g, s, rng(5)), a1, avg);
    expect(p1).toEqual(p2);
    expect(p1.every(v => v > 0 && v < 1)).toBe(true);
  });

  it('direction-aware layer: gradients match finite differences', () => {
    const pr = pairs(g);
    const down = Uint32Array.from([...pr.map(p => p[0]), ...pr.map(p => p[1])]), up = Uint32Array.from([...pr.map(p => p[1]), ...pr.map(p => p[0])]);
    const coef = Float32Array.from({ length: 5 * 3 }, (_, i) => Math.sin(i + 1));
    const x = Float32Array.from({ length: 5 * 4 }, (_, i) => Math.cos(1.7 * i));
    const cases = {
      sage: () => new DirectedPair(new SAGEConv({ inChannels: 4, outChannels: 3 }) as never, new SAGEConv({ inChannels: 4, outChannels: 3, rootWeight: false }) as never, down, up),
      gat: () => new DirectedPair(new GATConv({ inChannels: 4, outChannels: 3, heads: 1 }) as never, new GATConv({ inChannels: 4, outChannels: 3, heads: 1, addSelfLoops: false }) as never, down, up),
    };
    for (const [name, make] of Object.entries(cases)) {
      const layer = make();
      const data = () => new GraphData({ x, numNodes: 5, numFeatures: 4, edgeIndex: down, numEdges: pr.length });
      const loss = () => { const o = layer.forward(data()).x.data; let l = 0; for (let i = 0; i < o.length; i++) l += coef[i]! * o[i]!; return l; };
      const vars = layer.getTrainableVariables();
      vars.forEach(v => v.zeroGrad());
      loss();
      layer.backward(new Tensor(coef, [5, 3]));
      let checked = 0, worst = 0;
      for (const v of vars) {
        for (let i = 0; i < v.data.size; i++) {
          const analytic = v.grad!.data[i]!;
          const keep = v.data.data[i]!, h = 1e-2;
          v.data.data[i] = keep + h; const up1 = loss();
          v.data.data[i] = keep - h; const dn1 = loss();
          v.data.data[i] = keep;
          const numeric = (up1 - dn1) / (2 * h);
          if (Math.abs(analytic) < 1e-3 && Math.abs(numeric) < 1e-3) continue;
          worst = Math.max(worst, Math.abs(analytic - numeric) / Math.max(Math.abs(analytic), Math.abs(numeric)));
          checked++;
        }
      }
      expect(checked).toBeGreaterThan(20);
      // float32 forward passes and h = 1e-2: SAGE is linear in its weights, GAT is not
      expect(worst, `${name} worst relative error`).toBeLessThan(name === 'sage' ? 2e-3 : 2e-2);
    }
  });
});

describe('links-matter: the whole pipeline on a case with a known answer', () => {
  // Two skills, A -> B, simulator S1. By the rule: P(B mastered | A wrong) = 0.05 exactly,
  // and P(B mastered | A right) = integral b(a,0) b(a,1) da / integral b(a,0) da.
  const g = fromPairs(2, [[0, 1]], [0, 1]);
  let num = 0, den = 0;
  for (let i = 0; i < 20000; i++) { const a = (i + 0.5) / 20000; num += baseP(a, 0) * baseP(a, 1); den += baseP(a, 0); }
  const right = num / den; // 0.799

  it('exact-inference diagnostic recovers both numbers', () => {
    expect(right).toBeCloseTo(0.799, 3);
    const wrong = predictOracle('S1', g, [0, 1], [{ skill: 0, correct: 0 }], rng(1), { burn: 200, sweeps: 4000 });
    const ok = predictOracle('S1', g, [0, 1], [{ skill: 0, correct: 1 }], rng(2), { burn: 200, sweeps: 4000 });
    expect(wrong[1]).toBeCloseTo(0.05, 2);
    expect(Math.abs(ok[1]! - right)).toBeLessThan(0.015);
    expect(wrong[0]).toBe(0); expect(ok[0]).toBe(1);
  });

  it('exact-inference diagnostic matches brute-force enumeration on a 5-skill graph with noisy answers', () => {
    const g5 = fromPairs(5, [[0, 1], [0, 2], [1, 3], [2, 3], [3, 4]], [0, 1, 1, 2, 3]);
    const ans: Answer[] = [{ skill: 1, correct: 1 }, { skill: 3, correct: 0 }, { skill: 3, correct: 1 }, { skill: 0, correct: 1 }];
    const post = new Float64Array(5); let z = 0;
    for (let ai = 0; ai < 400; ai++) {
      const ability = (ai + 0.5) / 400;
      for (let state = 0; state < 32; state++) {
        const m = [0, 1, 2, 3, 4].map(k => (state >> k) & 1);
        let w = 1;
        for (let k = 0; k < 5; k++) {
          const p = masteryP('S3', ability, g5.depth[k]!, g5.parents[k]!.filter(q => !m[q]).length);
          w *= m[k] ? p : 1 - p;
        }
        for (const a of ans) { const pc = m[a.skill] ? 0.9 : 0.2; w *= a.correct ? pc : 1 - pc; }
        z += w; for (let k = 0; k < 5; k++) post[k]! += w * m[k]!;
      }
    }
    const got = predictOracle('S3', g5, g5.depth, ans, rng(3), { burn: 500, sweeps: 20000 });
    for (let k = 0; k < 5; k++) expect(Math.abs(got[k]! - (0.2 + 0.7 * post[k]! / z))).toBeLessThan(0.02);
  });

  // Direction-aware network: in this run the undirected ones (gcn, gat, sage, gin) did not
  // separate "my prerequisite was answered wrong" from "my dependent was answered wrong" here.
  it('a pre-trained direction-aware network with the link recovers both numbers from simulated learners alone', () => {
    const cls = Array.from({ length: 200 }, (_, i) => makeLearner('S1', g, [0, 1], 4, [], rng(5000 + i)));
    const avg = classAverage(2, cls);
    const net = makeNet('dirsage', g, { hidden: 16, layers: 2, heads: 4 }, rng(9));
    pretrain(net, simTarget('S1'), cls, avg, { preLearners: 200, preEpochs: 60, preLr: 0.01, ftEpochs: 0, ftLr: 0 }, rng(10));
    const wrong = predictNet(net, [{ skill: 0, correct: 0 }], avg)[1]!;
    const ok = predictNet(net, [{ skill: 0, correct: 1 }], avg)[1]!;
    expect(Math.abs(wrong - 0.05)).toBeLessThan(0.06);
    expect(Math.abs(ok - right)).toBeLessThan(0.08);
  }, 30000);
});

describe('links-matter: leak guards and chance level', () => {
  it('test seeds cannot be used in the development phase, and the reverse', () => {
    expect(() => assertSeedAllowed('dev', 101)).toThrow();
    expect(() => assertSeedAllowed('dev', 21)).toThrow();
    expect(() => assertSeedAllowed('test', 5)).toThrow();
    expect(() => assertSeedAllowed('sanity', 101)).toThrow();
    expect(() => assertSeedAllowed('dev', 20)).not.toThrow();
    expect(() => assertSeedAllowed('test', 130)).not.toThrow();
  });
  it('every (seed, simulator, size, purpose) has its own random stream', () => {
    const first = new Set<number>();
    let count = 0;
    for (const seed of [1, 2, 20, 101, 102, 130, 900]) for (const sim of ['S1', 'S2', 'S3', 'S4', 'S5'] as const) for (const S of [12, 50, 200])
      for (const p of ['test', 'cls', 'init', 'train', 'rewire', 'perm', 'place', 'shuffle'] as const) for (const salt of [0, 1, 17]) { first.add(stream(seed, sim, S, p, salt)()); count++; }
    expect(first.size).toBe(count);
  });
  it('a copied learner is detected by its fingerprint', () => {
    const g = makeGraph(50, 950);
    const a = makeLearner('S1', g, g.depth, 80, [20], rng(1)), b = makeLearner('S1', g, g.depth, 80, [20], rng(2)), c = makeLearner('S1', g, g.depth, 80, [20], rng(1));
    expect(fingerprint(a)).toBe(fingerprint(c));
    expect(fingerprint(a)).not.toBe(fingerprint(b));
  });
  it('shuffled labels give chance: AUC 0.5 for every method', () => {
    const cfg = { sim: 'S1' as const, S: 50, seed: 950, phase: 'sanity' as const, settings: DEFAULT_SETTINGS, methods: ['bayes', 'irt', 'smooth', 'sage-real', 'gat-real', 'gcn-none'], skipPlacement: true };
    const real = runUnit(cfg), shuffled = runUnit({ ...cfg, shuffleLabels: true });
    for (const m of cfg.methods) {
      expect(Math.abs(shuffled.byN[20]![m]!.unseen.auc - 0.5), m).toBeLessThan(0.05);
      expect(real.byN[20]![m]!.unseen.auc, m).toBeGreaterThan(0.6);
    }
    expect(real.leakCheck).toEqual({ classLearners: 200, testLearners: 30, overlap: 0 });
  }, 60000);
});
