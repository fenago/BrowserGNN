/**
 * Value test: the single-learner knowledge tracing experiment (experiments/single-learner).
 *
 * The full experiment (3 graph sizes, 2 answer orders, 10 seeds) takes minutes and is
 * run with `npx vite-node experiments/single-learner/run.ts`. This test checks the
 * building blocks against hand-computed values and pins the experiment's main
 * conclusions, loosely, on a reduced run: 50 skills, random order, 3 seeds x 30 learners.
 */
import { describe, it, expect } from 'vitest';
import {
  auc, features, makeGraph, makeLearner, paired, predictBayes, predictSmoothed, rng, runSeed, toyGraph, mean,
  type Answer, type Method, type SeedResult,
} from '../experiments/single-learner/experiment';

describe('single-learner experiment: building blocks', () => {
  const g = toyGraph(); // skill 2 has prerequisites 0 and 1; skill 4 has 2 and 3
  const answers: Answer[] = [
    { skill: 0, correct: 1 }, { skill: 0, correct: 1 }, { skill: 0, correct: 0 }, { skill: 2, correct: 1 },
  ];

  it('per-skill Bayesian average: (c + 2 g) / (n + 2) with g = (C + 1) / (N + 2)', () => {
    const p = predictBayes(g, answers);
    const overall = 4 / 6; // 3 correct of 4, plus one pseudo-answer each way
    expect(p[0]).toBeCloseTo((2 + 2 * overall) / 5, 12); // 0.6667
    expect(p[2]).toBeCloseTo((1 + 2 * overall) / 3, 12); // 0.7778
    expect(p[7]).toBeCloseTo(overall, 12); // never answered: the learner's overall rate
  });

  it('prerequisite smoothing: a neighbour answer counts as half an answer', () => {
    const p = predictSmoothed(g, answers);
    const overall = 4 / 6;
    // skill 1: no answers of its own; its only neighbour is skill 2 (1 of 1 correct)
    expect(p[1]).toBeCloseTo((0.5 * 1 + 2 * overall) / (0.5 * 1 + 2), 12);
    // skill 2: own 1 of 1; neighbours 0 (2 of 3), 1, 4, 5 (none)
    expect(p[2]).toBeCloseTo((1 + 0.5 * 2 + 2 * overall) / (1 + 0.5 * 3 + 2), 12);
    // skill 11 has no answered neighbour: same as the plain average
    expect(p[11]).toBeCloseTo(predictBayes(g, answers)[11]!, 12);
  });

  it('features: attempts, share correct, last five, difficulty, prerequisites mastered', () => {
    const x = features(g, answers);
    const row = (k: number) => Array.from(x.slice(k * 5, k * 5 + 5)).map(v => Math.round(v * 1e6) / 1e6);
    expect(row(0)).toEqual([0.6, 0.333333, 0.333333, 0, 0]); // 3 attempts, 2 of 3 correct, depth 0, no prerequisites
    expect(row(2)).toEqual([0.2, 1, 1, 0.2, 0.5]); // prerequisite 0 at 2/3 >= 0.6 counts; 1 has no answers
    expect(row(4)).toEqual([0, 0, 0, 0.4, 0.5]); // unseen; prerequisite 2 mastered, 3 unknown
    expect(row(11)).toEqual([0, 0, 0, 1, 0]);
  });

  it('AUC: known values, ties get half credit', () => {
    expect(auc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1])).toBe(0.75);
    expect(auc([0.2, 0.2, 0.2], [0, 1, 1])).toBe(0.5);
    expect(auc([0.9, 0.8, 0.1], [1, 1, 0])).toBe(1);
    expect(Number.isNaN(auc([0.3, 0.6], [1, 1]))).toBe(true);
  });

  it('paired comparison: mean, sd and the 95% t rule', () => {
    const p = paired([0.7, 0.72, 0.74, 0.71, 0.73], [0.6, 0.6, 0.6, 0.6, 0.6]);
    expect(p.mean).toBeCloseTo(0.12, 12);
    expect(p.sd).toBeCloseTo(0.0158114, 6);
    expect(p.beats).toBe(true);
    // same mean difference, but the seeds disagree: inside the noise
    expect(paired([0.9, 0.5, 0.9, 0.5, 0.8], [0.6, 0.6, 0.6, 0.6, 0.6]).beats).toBe(false);
  });

  it('the simulation is seeded: same seed, same learner; mastery respects prerequisites', () => {
    const graph = makeGraph(50, 1);
    const a = makeLearner(graph, 'random', rng(11));
    const b = makeLearner(graph, 'random', rng(11));
    expect(a).toEqual(b);
    expect(a.answers.length).toBe(160);
    expect(a.heldOut.length).toBe(100);
    // Across many learners, a skill with an unmastered prerequisite is mastered about 5% of the time.
    const rnd = rng(12);
    let blocked = 0;
    let blockedMastered = 0;
    for (let i = 0; i < 400; i++) {
      const l = makeLearner(graph, 'random', rnd);
      for (let k = 0; k < graph.S; k++) {
        if (graph.parents[k]!.length === 0 || graph.parents[k]!.every(p => l.m[p] === 1)) continue;
        blocked++;
        blockedMastered += l.m[k]!;
      }
    }
    expect(blocked).toBeGreaterThan(5000);
    expect(blockedMastered / blocked).toBeGreaterThan(0.03);
    expect(blockedMastered / blocked).toBeLessThan(0.07);
  });
});

describe('single-learner experiment: main conclusions (50 skills, random order, 3 seeds x 30 learners)', () => {
  const seeds = [1, 2, 3];
  let results: SeedResult[];
  const col = (m: Method, N: number, where: 'seen' | 'unseen') => results.map(r => r.byN[N]![m][where].acc);
  const diff = (a: Method, b: Method, N: number, where: 'seen' | 'unseen') => mean(col(a, N, where)) - mean(col(b, N, where));

  it('runs', () => {
    results = seeds.map(seed => runSeed({ S: 50, order: 'random', seed, learners: 30, nValues: [20, 80] }));
    const line = (N: number, where: 'seen' | 'unseen') =>
      (['bayes', 'smoothed', 'gcnSingle', 'noEdgesSingle', 'gcnFinetuned', 'noEdgesFinetuned'] as Method[])
        .map(m => `${m}=${mean(col(m, N, where)).toFixed(3)}`).join(' ');
    for (const N of [20, 80]) for (const where of ['seen', 'unseen'] as const) console.log(`single-learner N=${N} ${where}: ${line(N, where)}`);
    expect(results.length).toBe(3);
  }, 180_000);

  it('the counting baseline is the known one (seeded data)', () => {
    expect(results[0]!.byN[20]!.bayes.seen.count + results[0]!.byN[20]!.bayes.unseen.count).toBe(30 * 50 * 2);
    expect(mean(col('bayes', 20, 'seen'))).toBeCloseTo(BAYES_SEEN_N20, 3);
    expect(mean(col('bayes', 20, 'unseen'))).toBeCloseTo(BAYES_UNSEEN_N20, 3);
  });

  it('skills the learner has answered: a GCN trained on one learner does not beat the Bayesian average', () => {
    // 10-seed result: -0.066 at N = 20, -0.010 at N = 80
    expect(diff('gcnSingle', 'bayes', 20, 'seen')).toBeLessThan(-0.02);
    expect(diff('gcnSingle', 'bayes', 80, 'seen')).toBeLessThan(0.01);
  });

  it('skills not yet answered: the one-learner GCN beats both counting methods, but not the same network without edges', () => {
    // 10-seed result at N = 80: +0.088 over Bayesian, +0.052 over smoothing, -0.009 against no edges
    expect(diff('gcnSingle', 'bayes', 80, 'unseen')).toBeGreaterThan(0.03);
    expect(diff('gcnSingle', 'smoothed', 80, 'unseen')).toBeGreaterThan(0.015);
    expect(diff('gcnSingle', 'noEdgesSingle', 80, 'unseen')).toBeLessThan(0.02);
    // the same holds after pre-training: message passing adds nothing over the
    // "prerequisites mastered" input, which both networks see
    expect(diff('gcnFinetuned', 'noEdgesFinetuned', 80, 'unseen')).toBeLessThan(0.02);
  });

  it('pre-trained and fine-tuned GCN: beats the Bayesian average on unseen skills and stays close to it on seen skills', () => {
    // 10-seed result: unseen +0.073 (N = 20), +0.085 (N = 80); seen +0.011, +0.004
    expect(diff('gcnFinetuned', 'bayes', 20, 'unseen')).toBeGreaterThan(0.03);
    expect(diff('gcnFinetuned', 'bayes', 80, 'unseen')).toBeGreaterThan(0.03);
    expect(Math.abs(diff('gcnFinetuned', 'bayes', 20, 'seen'))).toBeLessThan(0.04);
    expect(Math.abs(diff('gcnFinetuned', 'bayes', 80, 'seen'))).toBeLessThan(0.04);
  });
});

// Mean accuracy of the Bayesian average over seeds 1 to 3 at N = 20. These depend only on
// the seeded simulation and the counting formula (no network, no training).
const BAYES_SEEN_N20 = 0.76553;
const BAYES_UNSEEN_N20 = 0.63023;
