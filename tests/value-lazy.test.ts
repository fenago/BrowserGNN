/**
 * Value tests for LazyTensor (0.6.0): deferred operations give the same numbers as
 * the hand-computed result, including the scalar forms add(2), mul(2), sub(2), div(2).
 */
import { describe, it, expect } from 'vitest';
import { Tensor, lazy } from '../src';

const t = () => new Tensor(new Float32Array([-2, -1, 0, 1, 2, 3]), [2, 3]);

describe('LazyTensor', () => {
  it('tensor operands: (a + b) * a', () => {
    const b = new Tensor(new Float32Array([1, 1, 1, 1, 1, 1]), [2, 3]);
    const out = lazy(t()).add(lazy(b)).mul(lazy(t())).materialize();
    expect(out.shape).toEqual([2, 3]);
    // (-1 + 1) * -1 is -0 in floating point; adding 0 turns it into +0 for the comparison
    expect(Array.from(out.data, v => v + 0)).toEqual([2, 0, 0, 2, 6, 12]);
  });

  it('scalar operands: relu(a * 2 + 1)', () => {
    const out = lazy(t()).mul(2).add(1).relu().materialize();
    expect(out.shape).toEqual([2, 3]);
    expect(Array.from(out.data)).toEqual([0, 0, 1, 3, 5, 7]);
  });

  it('scalar operands: (a - 1) / 2', () => {
    const out = lazy(t()).sub(1).div(2).materialize();
    expect(Array.from(out.data)).toEqual([-1.5, -1, -0.5, 0, 0.5, 1]);
  });
});
