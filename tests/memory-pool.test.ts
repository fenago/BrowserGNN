/**
 * MemoryPool (0.6.0): the pool's clean-up timer must not keep a Node.js process alive,
 * and a released buffer must be the one handed out again.
 */
import { describe, it, expect } from 'vitest';
import { MemoryPool } from '../src';

describe('MemoryPool', () => {
  it('its clean-up timer is unreferenced, so a script that used a pool can exit', () => {
    const pool = new MemoryPool();
    pool.release(pool.acquire(Float32Array, 100));
    const timer = (pool as unknown as { autoReleaseTimer: { hasRef(): boolean } | null }).autoReleaseTimer;
    expect(timer).not.toBeNull();
    expect(timer!.hasRef()).toBe(false);
    pool.dispose();
  });

  it('hands a released buffer out again and counts one allocation and one reuse', () => {
    const pool = new MemoryPool({ autoReleaseMs: 0, trackStats: true });
    const a = pool.acquire(Float32Array, 100);
    expect(a.length).toBeGreaterThanOrEqual(100);
    a[0] = 7;
    expect(pool.release(a)).toBe(true);
    const b = pool.acquire(Float32Array, 100);
    expect(b.buffer).toBe(a.buffer);
    const stats = pool.getStats();
    expect(stats.allocations).toBe(1);
    expect(stats.reuses).toBe(1);
    expect(pool.getEfficiency()).toBe(0.5);
    pool.dispose();
  });
});
