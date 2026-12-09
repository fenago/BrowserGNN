/** Reading run logs (one JSON line per unit) and pulling out per-seed columns. */
import { readFileSync } from 'node:fs';
import type { Sim } from './sim';
import type { UnitResult } from './unit';

export interface RunLog { header: Record<string, unknown>; units: UnitResult[] }

export function loadRuns(file: string): RunLog {
  const lines = readFileSync(file, 'utf8').split('\n').filter(Boolean).map(l => JSON.parse(l) as Record<string, unknown>);
  const header = lines.find(l => l.header) ?? {};
  const units = (lines.filter(l => !l.header && !l.footer) as unknown as UnitResult[])
    .sort((a, b) => a.sim.localeCompare(b.sim) || a.S - b.S || a.seed - b.seed);
  return { header, units };
}

export type Metric = 'acc' | 'auc' | 'ece';

/** One value per seed (ascending seed order) for a method in a cell. */
export function column(units: UnitResult[], sim: Sim, S: number, N: number, method: string, metric: Metric, where: 'unseen' | 'seen' = 'unseen'): number[] {
  return units.filter(u => u.sim === sim && u.S === S).map(u => u.byN[N]?.[method]?.[where][metric] ?? NaN);
}

/** Mean questions to place, one value per seed. */
export function placementColumn(units: UnitResult[], sim: Sim, S: number, method: string): number[] {
  return units.filter(u => u.sim === sim && u.S === S).map(u => {
    const p = u.placement[method];
    return p && p.length ? p.reduce((s, v) => s + v, 0) / p.length : NaN;
  });
}

export const finiteMean = (a: number[]) => { const f = a.filter(Number.isFinite); return f.length ? f.reduce((s, v) => s + v, 0) / f.length : NaN; };
