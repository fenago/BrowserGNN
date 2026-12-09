/**
 * One unit of the experiment: one simulator, one graph size, one seed. Builds the graph,
 * the class (pre-training learners) and the test learners, fits every method, and scores
 * all of them on the same held-out answers.
 */
import { auc } from '../single-learner/experiment';
import { classAverage, fitIrt, predictBayes, predictClass, predictIrt, predictSmoothed, type IrtVariant } from './baselines';
import { predictOracle } from './oracle';
import { ARCHS, LINKS, finetune, getWeights, makeNet, predictNet, pretrain, setWeights, simTarget, type Arch, type Links, type Net, type NetSettings, type Target, type TrainSettings } from './nets';
import {
  DEV_SEEDS, LearnerState, N_VALUES, TEST_SEEDS, difficulties, fingerprint, makeGraph, makeLearner, noLinks, rewire, stream,
  type Answer, type Learner, type Sim, type SkillGraph,
} from './sim';

export interface Settings {
  bayesPrior: number;
  classPrior: number;
  irt: { variant: IrtVariant; iters: number; prior: number };
  smooth: { prior: number; weight: number; hops: number };
  nets: Record<Arch, NetSettings>;
  train: TrainSettings;
  learners: number;
  placement: { learners: number; capFactor: number; unaskedFirst: Record<string, boolean> };
}

export const DEFAULT_SETTINGS: Settings = {
  bayesPrior: 2,
  classPrior: 2,
  irt: { variant: '2pl', iters: 300, prior: 2 },
  smooth: { prior: 2, weight: 0.5, hops: 1 },
  nets: Object.fromEntries(ARCHS.map(a => [a, { hidden: 16, layers: 2, heads: 4 }])) as Record<Arch, NetSettings>,
  train: { preLearners: 200, preEpochs: 30, preLr: 0.01, ftEpochs: 30, ftLr: 0.003 },
  learners: 30,
  placement: { learners: 10, capFactor: 2, unaskedFirst: {} },
};

export const CLASS_SIZE = 200;
export const NO_LINK_BASELINES = ['bayes', 'class', 'irt'] as const;
export const netName = (a: Arch, l: Links) => `${a}-${l}`;
export const NET_METHODS = ARCHS.flatMap(a => LINKS.map(l => netName(a, l)));
/** 'oracle' is a diagnostic (see oracle.ts): reported, never eligible as best graph model or best method without links. */
export const ALL_METHODS = [...NO_LINK_BASELINES, 'smooth', 'oracle', ...NET_METHODS];

// ---------------------------------------------------------------------------
// Measures
// ---------------------------------------------------------------------------

export interface Cell { acc: number; auc: number; ece: number; count: number }

/** Expected calibration error: 10 equal-width bins, |mean prediction - share correct| weighted by bin size. */
export function ece(scores: number[], labels: number[], bins = 10): number {
  const n = new Float64Array(bins), sp = new Float64Array(bins), sy = new Float64Array(bins);
  for (let i = 0; i < scores.length; i++) {
    const b = Math.min(bins - 1, Math.floor(scores[i]! * bins));
    n[b]!++; sp[b]! += scores[i]!; sy[b]! += labels[i]!;
  }
  let e = 0;
  for (let b = 0; b < bins; b++) if (n[b]! > 0) e += Math.abs(sp[b]! - sy[b]!) / scores.length;
  return scores.length ? e : NaN;
}

export const MIN_COUNT = 60;

export function scoreCell(scores: number[], labels: number[]): Cell {
  const count = labels.length;
  if (count < MIN_COUNT) return { acc: NaN, auc: NaN, ece: NaN, count };
  let ok = 0;
  for (let i = 0; i < count; i++) if ((scores[i]! > 0.5 ? 1 : 0) === labels[i]) ok++;
  return { acc: ok / count, auc: auc(scores, labels), ece: ece(scores, labels), count };
}

// ---------------------------------------------------------------------------
// Placement
// ---------------------------------------------------------------------------

/** Share of skills whose estimate (p > 0.5) agrees with the learner's true mastery. */
export function shareRight(p: number[], m: Uint8Array): number {
  let ok = 0;
  for (let k = 0; k < m.length; k++) if ((p[k]! > 0.5 ? 1 : 0) === m[k]) ok++;
  return ok / m.length;
}

/** The method's most uncertain skill: estimate closest to 0.5; ties go to fewer answers, then lower index. */
export function mostUncertain(p: number[], asked: number[], unaskedFirst: boolean): number {
  let best = -1, bestD = Infinity, bestN = Infinity;
  const anyUnasked = unaskedFirst && asked.some(n => n === 0);
  for (let k = 0; k < p.length; k++) {
    if (anyUnasked && asked[k]! > 0) continue;
    const d = Math.round(Math.abs(p[k]! - 0.5) * 1e9);
    if (d < bestD || (d === bestD && asked[k]! < bestN)) { best = k; bestD = d; bestN = asked[k]!; }
  }
  return best;
}

/**
 * Questions needed to place a learner: ask the method's most uncertain skill, one question
 * at a time, until its estimate is right for at least 90% of skills. Returns `cap` if that
 * never happens within `cap` questions.
 */
export function placeLearner(st: LearnerState, predict: (answers: Answer[]) => number[], cap: number, unaskedFirst: boolean): number {
  const answers: Answer[] = [];
  const asked = new Array<number>(st.g.S).fill(0);
  for (let q = 0; q <= cap; q++) {
    const p = predict(answers);
    if (shareRight(p, st.m) >= 0.9) return q;
    if (q === cap) break;
    const k = mostUncertain(p, asked, unaskedFirst);
    answers.push(st.ask(k));
    asked[k]!++;
  }
  return cap;
}

// ---------------------------------------------------------------------------
// The unit
// ---------------------------------------------------------------------------

export interface UnitConfig {
  sim: Sim; S: number; seed: number;
  phase: 'dev' | 'test' | 'sanity';
  settings: Settings;
  /** subset of methods (default: all) */
  methods?: string[];
  /** sanity check: permute the scoring labels */
  shuffleLabels?: boolean;
  skipPlacement?: boolean;
}

export interface UnitResult {
  sim: Sim; S: number; seed: number; phase: string;
  /** byN[N][method] = cells on unanswered and answered skills */
  byN: Record<number, Record<string, { unseen: Cell; seen: Cell }>>;
  baseRate: Record<number, number>;
  /** placement[method] = questions needed, per placement learner */
  placement: Record<string, number[]>;
  placementCap: number;
  preMs: Record<string, number>;
  ftMs: Record<string, number>;
  leakCheck: { classLearners: number; testLearners: number; overlap: number };
}

/** Throws unless the seed belongs to the phase. Test seeds can never be used in 'dev'. */
export function assertSeedAllowed(phase: UnitConfig['phase'], seed: number): void {
  if (phase === 'dev' && !DEV_SEEDS.includes(seed)) throw new Error(`seed ${seed} is not a development seed`);
  if (phase === 'test' && !TEST_SEEDS.includes(seed)) throw new Error(`seed ${seed} is not a test seed`);
  if (phase === 'sanity' && (TEST_SEEDS.includes(seed) || seed < 900)) throw new Error(`sanity checks use seeds 900 to 999, got ${seed}`);
}

export interface Fitted {
  predictors: Record<string, (answers: Answer[], learnerIx: number, finetuned: boolean) => number[]>;
  preMs: Record<string, number>; ftMs: Record<string, number>;
}

export interface FitInput {
  g: SkillGraph;
  /** the learners the methods learn from; never a test learner */
  cls: Learner[];
  classAvg: number[];
  settings: Settings;
  methods: string[];
  target: Target;
  /** independent random streams for this unit */
  rnd: (purpose: 'init' | 'train' | 'rewire', salt: number) => () => number;
  /** exact inference for the simulator, where one exists */
  oracle?: (answers: Answer[]) => number[];
}

/** Fit every requested method on a class. Nothing here sees a test learner. */
export function fitMethods(inp: FitInput): Fitted {
  const { g, cls, classAvg, settings: s, methods } = inp;
  const S = g.S;
  const predictors: Fitted['predictors'] = {};
  const preMs: Record<string, number> = {}, ftMs: Record<string, number> = {};

  if (methods.includes('bayes')) predictors.bayes = a => predictBayes(S, a, s.bayesPrior);
  if (methods.includes('class')) predictors.class = a => predictClass(classAvg, a, s.classPrior);
  if (methods.includes('smooth')) predictors.smooth = a => predictSmoothed(g, a, s.smooth.prior, s.smooth.weight, s.smooth.hops);
  if (methods.includes('irt')) {
    const t0 = performance.now();
    const model = fitIrt(S, cls, s.irt.variant, s.irt.iters);
    preMs.irt = performance.now() - t0;
    predictors.irt = a => predictIrt(model, a, s.irt.prior);
  }
  if (methods.includes('oracle') && inp.oracle) predictors.oracle = inp.oracle;

  const linkSets: Record<Links, SkillGraph> = { real: g, none: noLinks(g), rewired: rewire(g, inp.rnd('rewire', 0)) };
  ARCHS.forEach((arch, ai) => LINKS.forEach((links, li) => {
    const name = netName(arch, links);
    if (!methods.includes(name)) return;
    const salt = ai * 3 + li;
    const net: Net = makeNet(arch, linkSets[links], s.nets[arch], inp.rnd('init', salt));
    const trainRnd = inp.rnd('train', salt);
    const t0 = performance.now();
    pretrain(net, inp.target, cls, classAvg, s.train, trainRnd);
    preMs[name] = performance.now() - t0;
    const pre = getWeights(net);
    ftMs[name] = 0;
    let ftCount = 0;
    predictors[name] = (a, _ix, ft) => {
      setWeights(net, pre);
      if (ft) {
        const t1 = performance.now();
        finetune(net, a, classAvg, s.train, trainRnd);
        ftMs[name] = (ftMs[name]! * ftCount + (performance.now() - t1)) / (ftCount + 1);
        ftCount++;
      }
      return predictNet(net, a, classAvg);
    };
  }));
  return { predictors, preMs, ftMs };
}

/** One simulated unit: its graph, its class, and every method fitted on that class. */
export function fitUnit(cfg: UnitConfig): Fitted & { g: SkillGraph; difficulty: number[]; cls: Learner[] } {
  const { sim, S, seed, settings: s } = cfg;
  const g = makeGraph(S, seed);
  const difficulty = difficulties(sim, g, seed);
  const T = Math.max(80, s.placement.capFactor * S);
  const clsRnd = stream(seed, sim, S, 'cls');
  const cls = Array.from({ length: CLASS_SIZE }, () => makeLearner(sim, g, difficulty, T, [], clsRnd));
  const oracleRnd = stream(seed, sim, S, 'train', 63);
  const fit = fitMethods({
    g, cls, classAvg: classAverage(S, cls), settings: s, methods: cfg.methods ?? ALL_METHODS, target: simTarget(sim),
    rnd: (purpose, salt) => stream(seed, sim, S, purpose, salt),
    oracle: sim === 'S4' ? undefined : a => predictOracle(sim, g, difficulty, a, oracleRnd),
  });
  return { ...fit, g, difficulty, cls };
}

export function runUnit(cfg: UnitConfig): UnitResult {
  assertSeedAllowed(cfg.phase, cfg.seed);
  const { sim, S, seed, settings: s } = cfg;
  const fit = fitUnit(cfg);
  const { g, difficulty, cls, predictors } = fit;
  const methods = Object.keys(predictors);

  const testRnd = stream(seed, sim, S, 'test');
  const learners = Array.from({ length: s.learners }, () => makeLearner(sim, g, difficulty, 80, N_VALUES, testRnd));

  // No test learner may be in the class the methods were fitted on.
  const clsPrints = new Set(cls.map(fingerprint));
  const overlap = learners.filter(l => clsPrints.has(fingerprint(l))).length;
  if (overlap > 0) throw new Error(`leak: ${overlap} test learners are also class learners (${sim}, ${S}, seed ${seed})`);

  const result: UnitResult = {
    sim, S, seed, phase: cfg.phase, byN: {}, baseRate: {}, placement: {}, placementCap: s.placement.capFactor * S,
    preMs: fit.preMs, ftMs: fit.ftMs, leakCheck: { classLearners: cls.length, testLearners: learners.length, overlap },
  };

  for (const N of N_VALUES) {
    const pools: Record<string, { seen: [number[], number[]]; unseen: [number[], number[]] }> = {};
    for (const m of methods) pools[m] = { seen: [[], []], unseen: [[], []] };
    let pos = 0, tot = 0;
    learners.forEach((l, ix) => {
      const answers = l.answers.slice(0, N);
      const seen = new Uint8Array(S);
      for (const a of answers) seen[a.skill] = 1;
      const held = l.heldOut.get(N)!;
      for (const m of methods) {
        const p = predictors[m]!(answers, ix, true);
        for (const h of held) {
          const where = seen[h.skill] ? 'seen' : 'unseen';
          pools[m]![where][0].push(p[h.skill]!);
          pools[m]![where][1].push(h.correct);
        }
      }
      for (const h of held) if (!seen[h.skill]) { pos += h.correct; tot++; }
    });
    const row: Record<string, { unseen: Cell; seen: Cell }> = {};
    for (const m of methods) {
      if (cfg.shuffleLabels) {
        for (const where of ['seen', 'unseen'] as const) {
          const lab = pools[m]![where][1];
          const r = stream(seed, sim, S, 'shuffle', 1); // the same permutation for every method
          for (let i = lab.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [lab[i], lab[j]] = [lab[j]!, lab[i]!]; }
        }
      }
      row[m] = { unseen: scoreCell(...pools[m]!.unseen), seen: scoreCell(...pools[m]!.seen) };
    }
    result.byN[N] = row;
    result.baseRate[N] = pos / tot;
  }

  if (!cfg.skipPlacement) {
    const cap = result.placementCap;
    const placed = methods.filter(m => m !== 'oracle'); // the diagnostic is too slow to re-run after every question
    for (const m of placed) result.placement[m] = [];
    for (let i = 0; i < s.placement.learners; i++) {
      for (const m of placed) {
        // The same learner (same ability and starting mastery) for every method.
        const st = new LearnerState(sim, g, difficulty, stream(seed, sim, S, 'place', i));
        result.placement[m]!.push(placeLearner(st, a => predictors[m]!(a, i, false), cap, s.placement.unaskedFirst[m] ?? false));
      }
    }
  }
  return result;
}
