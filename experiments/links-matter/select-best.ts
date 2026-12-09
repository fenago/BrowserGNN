/**
 * How the best graph model and the best method without links are chosen per simulator
 * and graph size, for the primary measure and for placement. Used by freeze.ts on the
 * development seeds (the choice that counts) and by analyze.ts for the for-information table.
 */
import { ARCHS } from './nets';
import { SIMS, SIZES, type Sim } from './sim';
import { column, finiteMean, placementColumn } from './load';
import { NO_LINK_BASELINES } from './unit';
import type { UnitResult } from './unit';

export const GRAPH_MODELS = ARCHS.map(a => `${a}-real`);
export const NO_LINK_METHODS = [...NO_LINK_BASELINES, ...ARCHS.map(a => `${a}-none`)];

/** Primary score: mean of accuracy and AUC on unanswered skills at 20 answers, averaged over seeds. */
export function primaryScore(units: UnitResult[], sim: Sim, S: number, m: string): number {
  return (finiteMean(column(units, sim, S, 20, m, 'acc')) + finiteMean(column(units, sim, S, 20, m, 'auc'))) / 2;
}
export function argBest(cands: string[], score: (m: string) => number, lowerIsBetter = false): string {
  let best = cands[0]!, bs = score(best);
  for (const m of cands.slice(1)) { const s = score(m); if (Number.isFinite(s) && (!Number.isFinite(bs) || (lowerIsBetter ? s < bs : s > bs))) { best = m; bs = s; } }
  return best;
}
export interface Best { graph: string; noLinks: string; placeGraph: string; placeNoLinks: string }
export function chooseBest(units: UnitResult[]): Record<string, Best> {
  const best: Record<string, Best> = {};
  for (const sim of SIMS) for (const S of SIZES) {
    const place = (m: string) => finiteMean(placementColumn(units, sim, S, m));
    best[`${sim}-${S}`] = {
      graph: argBest(GRAPH_MODELS, m => primaryScore(units, sim, S, m)),
      noLinks: argBest(NO_LINK_METHODS, m => primaryScore(units, sim, S, m)),
      placeGraph: argBest(GRAPH_MODELS, place, true),
      placeNoLinks: argBest(NO_LINK_METHODS, place, true),
    };
  }
  return best;
}
