/**
 * Value tests for the losses that arrived with the 0.6.0 work: contrastiveLoss,
 * tripletMarginLoss and infoNCELoss.
 *
 * Expected values and gradients come from tests/fixtures/make_layers_060_golden.py:
 * the losses written in NumPy float64 from their definitions, and their gradients by
 * central differences (h = 1e-6) of those float64 functions. Nothing here is computed
 * by this library.
 *
 * Two gradients are checked for each loss:
 *  - reduction 'mean': d(mean loss)/d(input)
 *  - reduction 'none' with an upstream gradient w: d(sum_i w_i loss_i)/d(input)
 */
import { describe, it, expect } from 'vitest';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { Tensor, Variable, contrastiveLoss, tripletMarginLoss, infoNCELoss } from '../src';
import { maxAbsDiff } from './value-helpers';

interface Packed { shape: number[]; data: number[] }
interface LossCase {
  name: string;
  inputs: Record<string, Packed>;
  none: number[]; mean: number; sum: number;
  upstream: number[];
  gradMean: Record<string, Packed>;
  gradWeighted: Record<string, Packed>;
  labels?: number[]; margin?: number; p?: 1 | 2; temperature?: number;
}

const golden = JSON.parse(
  readFileSync(fileURLToPath(new URL('./fixtures/layers_060_golden.json', import.meta.url)), 'utf8')
) as { losses: LossCase[] };

const VALUE_TOL = 1e-5; // Float32 against float64, losses of order 1
const GRAD_TOL = 1e-4;  // absolute; gradients are of order 0.1 to 1

type Reduction = 'mean' | 'sum' | 'none';

function variables(c: LossCase): Record<string, Variable> {
  const out: Record<string, Variable> = {};
  for (const [name, p] of Object.entries(c.inputs)) {
    out[name] = new Variable(new Tensor(new Float32Array(p.data), p.shape), { requiresGrad: true, name });
  }
  return out;
}

function evaluate(c: LossCase, v: Record<string, Variable>, reduction: Reduction): Variable {
  if (c.name === 'contrastive') {
    return contrastiveLoss(v.anchor!, v.other!, c.labels!, { margin: c.margin, reduction });
  }
  if (c.name.startsWith('triplet')) {
    return tripletMarginLoss(v.anchor!, v.positive!, v.negative!, { margin: c.margin, p: c.p, reduction });
  }
  return infoNCELoss(v.anchor!, v.positive!, v.negatives!, { temperature: c.temperature, reduction });
}

for (const c of golden.losses) {
  describe(`${c.name}: values and gradients against the float64 reference`, () => {
    it("values for 'none', 'mean' and 'sum'", () => {
      expect(maxAbsDiff(evaluate(c, variables(c), 'none').data.data, c.none)).toBeLessThan(VALUE_TOL);
      expect(Math.abs(evaluate(c, variables(c), 'mean').data.data[0]! - c.mean)).toBeLessThan(VALUE_TOL);
      expect(Math.abs(evaluate(c, variables(c), 'sum').data.data[0]! - c.sum)).toBeLessThan(4 * VALUE_TOL);
    });

    it("gradient of the mean equals finite differences, for every input", () => {
      const v = variables(c);
      evaluate(c, v, 'mean').backward();
      for (const [name, expected] of Object.entries(c.gradMean)) {
        expect(v[name]!.grad, `${name} has a gradient`).not.toBeNull();
        expect(maxAbsDiff(v[name]!.grad!.data, expected.data), name).toBeLessThan(GRAD_TOL);
      }
    });

    it("reduction 'none' passes an upstream gradient through, for every input", () => {
      const v = variables(c);
      const loss = evaluate(c, v, 'none');
      loss.backward(new Tensor(new Float32Array(c.upstream), [c.upstream.length]));
      for (const [name, expected] of Object.entries(c.gradWeighted)) {
        expect(v[name]!.grad, `${name} has a gradient`).not.toBeNull();
        expect(maxAbsDiff(v[name]!.grad!.data, expected.data), name).toBeLessThan(GRAD_TOL);
      }
    });
  });
}

describe('infoNCELoss: properties that follow from the definition', () => {
  it('does not depend on the length of the embeddings, so the gradient is orthogonal to each one', () => {
    const c = golden.losses.find(l => l.name === 'infonce_shared')!;
    const v = variables(c);
    evaluate(c, v, 'mean').backward();
    for (const name of ['anchor', 'positive', 'negatives']) {
      const x = v[name]!.data.data;
      const g = v[name]!.grad!.data;
      const dim = c.inputs[name]!.shape[c.inputs[name]!.shape.length - 1]!;
      for (let row = 0; row < x.length / dim; row++) {
        let dot = 0;
        for (let j = 0; j < dim; j++) dot += x[row * dim + j]! * g[row * dim + j]!;
        expect(Math.abs(dot), `${name} row ${row}`).toBeLessThan(1e-5);
      }
    }
  });
});
