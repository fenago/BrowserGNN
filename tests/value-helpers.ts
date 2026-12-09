/**
 * Shared helpers for the value tests (tests that compare numbers against known answers).
 */
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { GraphData } from '../src/core/graph';
import type { Module } from '../src/nn/module';

export interface GoldenCase {
  name: string;
  graph: string;
  xScale: number;
  params: Record<string, { shape: number[]; data: number[] }>;
  shape: number[];
  expected: number[];
  eps?: number;
}

export interface GoldenFile {
  N: number;
  F: number;
  x: number[];
  graphs: Record<string, [number[], number[]]>;
  cases: GoldenCase[];
}

/**
 * Golden forward values. Inputs and layer parameters are fixed; `expected` was computed
 * in float64 by tests/fixtures/make_forward_golden.py (a NumPy implementation of
 * PyTorch Geometric's documented layer semantics), not by this library.
 */
export function loadGolden(): GoldenFile {
  const path = fileURLToPath(new URL('./fixtures/forward_golden.json', import.meta.url));
  return JSON.parse(readFileSync(path, 'utf8')) as GoldenFile;
}

export function goldenGraph(golden: GoldenFile, c: GoldenCase): GraphData {
  const [src, dst] = golden.graphs[c.graph]!;
  return new GraphData({
    x: golden.x.map(v => v * c.xScale),
    numNodes: golden.N,
    numFeatures: golden.F,
    edgeIndex: [...src, ...dst],
    numEdges: src.length,
  });
}

/** Overwrite a layer's parameters with fixed values. */
export function setParams(layer: Module, params: GoldenCase['params']): void {
  const named = layer.namedParameters();
  for (const [name, p] of Object.entries(params)) {
    const target = named.get(name);
    if (!target) throw new Error(`Layer has no parameter '${name}'`);
    if (target.tensor.size !== p.data.length) {
      throw new Error(`Parameter '${name}': expected ${target.tensor.size} values, got ${p.data.length}`);
    }
    target.tensor.data.set(p.data);
  }
}

/** Largest absolute difference; NaN anywhere gives Infinity so it can never pass a tolerance. */
export function maxAbsDiff(actual: ArrayLike<number>, expected: ArrayLike<number>): number {
  if (actual.length !== expected.length) return Infinity;
  let worst = 0;
  for (let i = 0; i < actual.length; i++) {
    const d = Math.abs(actual[i]! - expected[i]!);
    if (!(d <= worst)) worst = Number.isNaN(d) ? Infinity : d;
  }
  return worst;
}

/** Largest |actual - expected| / max(1, |expected|). */
export function maxRelDiff(actual: ArrayLike<number>, expected: ArrayLike<number>): number {
  if (actual.length !== expected.length) return Infinity;
  let worst = 0;
  for (let i = 0; i < actual.length; i++) {
    const d = Math.abs(actual[i]! - expected[i]!) / Math.max(1, Math.abs(expected[i]!));
    if (!(d <= worst)) worst = Number.isNaN(d) ? Infinity : d;
  }
  return worst;
}

/** Deterministic generator (same LCG as the original harness). Returns values in [0, 1). */
export function lcg(seed: number): () => number {
  let s = seed;
  return () => {
    s = (s * 1103515245 + 12345) % 2147483648;
    return s / 2147483648;
  };
}

/**
 * Deterministic parameter init for tests: Glorot-uniform weights from the given
 * generator, zero for 1-D parameters (biases). Layers draw from Math.random() by
 * default, so tests that train must overwrite the weights to be reproducible.
 */
export function seedParameters(layers: Module[], rnd: () => number): void {
  for (const layer of layers) {
    for (const p of layer.parameters()) {
      const t = p.tensor;
      if (t.shape.length === 2) {
        const limit = Math.sqrt(6 / (t.shape[0]! + t.shape[1]!));
        for (let i = 0; i < t.size; i++) t.data[i] = (rnd() * 2 - 1) * limit;
      } else {
        t.data.fill(0);
      }
    }
  }
}
