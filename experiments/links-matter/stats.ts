/** Paired statistics across seeds. */
const T975 = [NaN, 12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042];

/** Two-sided 95% critical value of Student's t. */
export function tCrit(df: number): number {
  if (df < 1) return NaN;
  return df <= 30 ? T975[df]! : 1.96 + 2.4 / df;
}

export const mean = (a: number[]) => a.reduce((s, v) => s + v, 0) / a.length;
export function sd(a: number[]): number {
  if (a.length < 2) return NaN;
  const m = mean(a);
  return Math.sqrt(a.reduce((s, v) => s + (v - m) ** 2, 0) / (a.length - 1));
}

export interface Paired { mean: number; lo: number; hi: number; n: number }

/** a minus b, seed by seed, with its two-sided 95% t interval. Seeds where either is undefined are dropped. */
export function paired(a: number[], b: number[]): Paired {
  const d: number[] = [];
  for (let i = 0; i < a.length; i++) if (Number.isFinite(a[i]!) && Number.isFinite(b[i]!)) d.push(a[i]! - b[i]!);
  if (d.length < 2) return { mean: d.length ? d[0]! : NaN, lo: NaN, hi: NaN, n: d.length };
  const m = mean(d), half = (tCrit(d.length - 1) * sd(d)) / Math.sqrt(d.length);
  return { mean: m, lo: m - half, hi: m + half, n: d.length };
}

export const excludesZero = (p: Paired) => p.lo > 0 || p.hi < 0;
