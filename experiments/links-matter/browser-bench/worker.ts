/**
 * Browser timing, run inside a Web Worker: how long the methods take on a 200-skill graph.
 * Uses a sanity seed (900): this measures time, not accuracy.
 */
import { classAverage, fitIrt, predictIrt } from '../baselines';
import { ARCHS, finetune, getWeights, makeNet, predictNet, pretrain, setWeights, simTarget } from '../nets';
import { difficulties, makeGraph, makeLearner, noLinks, rng, stream } from '../sim';

interface Settings { irt: { variant: '1pl' | '2pl' | '2pl-asym'; iters: number; prior: number }; nets: Record<string, { hidden: number; layers: number; heads: number }>; train: { preLearners: number; preEpochs: number; preLr: number; ftEpochs: number; ftLr: number } }

const median = (a: number[]) => [...a].sort((x, y) => x - y)[Math.floor(a.length / 2)]!;

self.onmessage = (e: MessageEvent<{ settings: Settings; S: number; methods: string[] }>) => {
  const { settings: s, S, methods } = e.data;
  const sim = 'S1' as const, seed = 900;
  const g = makeGraph(S, seed), diff = difficulties(sim, g, seed);
  const cls = Array.from({ length: 200 }, (_, i) => makeLearner(sim, g, diff, Math.max(80, 2 * S), [], rng(77000 + i)));
  const avg = classAverage(S, cls);
  const me = makeLearner(sim, g, diff, 80, [20, 80], rng(88000));
  const out: Record<string, unknown> = { S, links: g.numEdges / 2, inWorker: typeof (self as unknown as { importScripts?: unknown }).importScripts === 'function', userAgent: navigator.userAgent };

  let t0 = performance.now();
  const irt = fitIrt(S, cls, s.irt.variant, s.irt.iters);
  const irtFit = performance.now() - t0;
  const irtPredict: number[] = [];
  for (let r = 0; r < 30; r++) { t0 = performance.now(); predictIrt(irt, me.answers.slice(0, 20 + (r % 2) * 60), s.irt.prior); irtPredict.push(performance.now() - t0); }
  out.irt = { fitOnceMs: +irtFit.toFixed(1), estimateMs: +median(irtPredict).toFixed(3) };
  (self as unknown as Worker).postMessage({ partial: out });

  for (const name of methods) {
    const [arch, links] = name.split('-') as [(typeof ARCHS)[number], string];
    const net = makeNet(arch, links === 'none' ? noLinks(g) : g, s.nets[arch]!, stream(seed, sim, S, 'init'));
    t0 = performance.now();
    pretrain(net, simTarget(sim), cls, avg, s.train, stream(seed, sim, S, 'train'));
    const pre = performance.now() - t0;
    const w = getWeights(net);
    const ft: number[] = [], fwd: number[] = [];
    const r = stream(seed, sim, S, 'train', 1);
    for (let i = 0; i < 20; i++) {
      setWeights(net, w);
      t0 = performance.now(); finetune(net, me.answers.slice(0, 20), avg, s.train, r); ft.push(performance.now() - t0);
      t0 = performance.now(); predictNet(net, me.answers.slice(0, 20), avg); fwd.push(performance.now() - t0);
    }
    out[name] = { pretrainOnceMs: +pre.toFixed(0), finetuneMs: +median(ft).toFixed(2), estimateMs: +median(fwd).toFixed(3), finetuneEpochs: s.train.ftEpochs };
    (self as unknown as Worker).postMessage({ partial: out });
  }
  (self as unknown as Worker).postMessage({ done: out });
};
