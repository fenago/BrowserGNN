/**
 * BrowserGNN by Dr. Lee
 * Memory Pool for Tensor Allocations
 *
 * Implements memory pooling to reduce allocation overhead during
 * GNN operations. Pools typed arrays by size buckets for efficient reuse.
 *
 * Benefits:
 * - Reduces garbage collection pressure
 * - Improves performance for repeated operations
 * - Enables efficient batch processing
 */

export type TypedArrayConstructor =
  | Float32ArrayConstructor
  | Float64ArrayConstructor
  | Int32ArrayConstructor
  | Uint32ArrayConstructor
  | Int8ArrayConstructor
  | Uint8ArrayConstructor;

export type PooledTypedArray =
  | Float32Array
  | Float64Array
  | Int32Array
  | Uint32Array
  | Int8Array
  | Uint8Array;

interface PoolBucket {
  available: PooledTypedArray[];
  inUse: Set<PooledTypedArray>;
  minSize: number;
  maxSize: number;
}

interface PoolStats {
  allocations: number;
  reuses: number;
  deallocations: number;
  currentInUse: number;
  currentPooled: number;
  peakInUse: number;
  totalBytesPooled: number;
}

/**
 * Memory pool configuration
 */
export interface MemoryPoolConfig {
  /** Initial pool size per bucket (default: 8) */
  initialPoolSize?: number;
  /** Maximum items per bucket (default: 64) */
  maxPoolSize?: number;
  /** Size buckets for pooling (default: exponential 128 to 1M) */
  sizeBuckets?: number[];
  /** Enable statistics tracking (default: false in production) */
  trackStats?: boolean;
  /** Auto-release threshold in ms (default: 30000) */
  autoReleaseMs?: number;
}

/**
 * Default size buckets (exponential growth)
 * Covers common tensor sizes from small embeddings to large graphs
 */
const DEFAULT_SIZE_BUCKETS = [
  128,      // Tiny embeddings
  256,
  512,
  1024,     // Small features
  2048,
  4096,
  8192,     // Medium features
  16384,
  32768,
  65536,    // Large features
  131072,
  262144,
  524288,
  1048576,  // Very large (1M elements)
  2097152,
  4194304,  // 4M elements
];

/**
 * Memory Pool for typed array allocations
 *
 * Example usage:
 * ```typescript
 * const pool = new MemoryPool();
 *
 * // Acquire a buffer
 * const buffer = pool.acquire(Float32Array, 1000);
 *
 * // Use the buffer...
 * buffer[0] = 1.0;
 *
 * // Release back to pool
 * pool.release(buffer);
 *
 * // Or use the scoped API
 * pool.withBuffer(Float32Array, 1000, (buf) => {
 *   // Buffer is automatically released after this block
 * });
 * ```
 */
export class MemoryPool {
  private buckets: Map<TypedArrayConstructor, Map<number, PoolBucket>>;
  private stats: PoolStats;
  private config: Required<MemoryPoolConfig>;
  private autoReleaseTimer: ReturnType<typeof setTimeout> | null = null;
  private lastAccessTime: number = Date.now();

  constructor(config: MemoryPoolConfig = {}) {
    this.config = {
      initialPoolSize: config.initialPoolSize ?? 8,
      maxPoolSize: config.maxPoolSize ?? 64,
      sizeBuckets: config.sizeBuckets ?? DEFAULT_SIZE_BUCKETS,
      trackStats: config.trackStats ?? false,
      autoReleaseMs: config.autoReleaseMs ?? 30000,
    };

    this.buckets = new Map();
    this.stats = {
      allocations: 0,
      reuses: 0,
      deallocations: 0,
      currentInUse: 0,
      currentPooled: 0,
      peakInUse: 0,
      totalBytesPooled: 0,
    };

    // Initialize buckets for common types
    this.initializeBuckets(Float32Array);
    this.initializeBuckets(Uint32Array);
    this.initializeBuckets(Int32Array);

    // Set up auto-release
    if (this.config.autoReleaseMs > 0) {
      this.scheduleAutoRelease();
    }
  }

  /**
   * Initialize size buckets for a typed array type
   */
  private initializeBuckets(ArrayType: TypedArrayConstructor): void {
    const typeBuckets = new Map<number, PoolBucket>();

    for (let i = 0; i < this.config.sizeBuckets.length; i++) {
      const bucketSize = this.config.sizeBuckets[i]!;
      const prevSize = i > 0 ? this.config.sizeBuckets[i - 1]! : 0;

      typeBuckets.set(bucketSize, {
        available: [],
        inUse: new Set(),
        minSize: prevSize + 1,
        maxSize: bucketSize,
      });
    }

    this.buckets.set(ArrayType, typeBuckets);
  }

  /**
   * Find the appropriate bucket size for a requested size
   */
  private findBucketSize(requestedSize: number): number | null {
    for (const bucketSize of this.config.sizeBuckets) {
      if (requestedSize <= bucketSize) {
        return bucketSize;
      }
    }
    return null; // Size too large for pooling
  }

  /**
   * Acquire a typed array from the pool
   *
   * @param ArrayType Constructor for the typed array type
   * @param size Minimum size needed
   * @param zeroed If true, zero the buffer before returning (default: true)
   * @returns A typed array of at least the requested size
   */
  acquire<T extends PooledTypedArray>(
    ArrayType: new (size: number) => T,
    size: number,
    zeroed: boolean = true
  ): T {
    this.lastAccessTime = Date.now();

    const bucketSize = this.findBucketSize(size);

    // If size is too large for pooling, allocate directly
    if (bucketSize === null) {
      if (this.config.trackStats) {
        this.stats.allocations++;
        this.stats.currentInUse++;
        this.stats.peakInUse = Math.max(this.stats.peakInUse, this.stats.currentInUse);
      }
      return new ArrayType(size) as T;
    }

    // Get or create buckets for this type
    let typeBuckets = this.buckets.get(ArrayType as unknown as TypedArrayConstructor);
    if (!typeBuckets) {
      this.initializeBuckets(ArrayType as unknown as TypedArrayConstructor);
      typeBuckets = this.buckets.get(ArrayType as unknown as TypedArrayConstructor)!;
    }

    const bucket = typeBuckets.get(bucketSize);
    if (!bucket) {
      // Should not happen, but handle gracefully
      return new ArrayType(size) as T;
    }

    let buffer: T;

    if (bucket.available.length > 0) {
      // Reuse from pool
      buffer = bucket.available.pop()! as T;
      bucket.inUse.add(buffer);

      if (this.config.trackStats) {
        this.stats.reuses++;
        this.stats.currentPooled--;
      }
    } else {
      // Allocate new buffer
      buffer = new ArrayType(bucketSize) as T;
      bucket.inUse.add(buffer);

      if (this.config.trackStats) {
        this.stats.allocations++;
      }
    }

    if (this.config.trackStats) {
      this.stats.currentInUse++;
      this.stats.peakInUse = Math.max(this.stats.peakInUse, this.stats.currentInUse);
    }

    // Zero the buffer if requested
    if (zeroed) {
      buffer.fill(0);
    }

    return buffer;
  }

  /**
   * Release a typed array back to the pool
   *
   * @param buffer The buffer to release
   * @returns true if the buffer was returned to pool, false if discarded
   */
  release(buffer: PooledTypedArray): boolean {
    this.lastAccessTime = Date.now();

    const ArrayType = buffer.constructor as TypedArrayConstructor;
    const typeBuckets = this.buckets.get(ArrayType);

    if (!typeBuckets) {
      return false;
    }

    const bucketSize = this.findBucketSize(buffer.length);
    if (bucketSize === null || buffer.length !== bucketSize) {
      // Not a pooled buffer
      if (this.config.trackStats) {
        this.stats.currentInUse--;
      }
      return false;
    }

    const bucket = typeBuckets.get(bucketSize);
    if (!bucket || !bucket.inUse.has(buffer)) {
      return false;
    }

    bucket.inUse.delete(buffer);

    if (this.config.trackStats) {
      this.stats.currentInUse--;
      this.stats.deallocations++;
    }

    // Return to pool if not at max capacity
    if (bucket.available.length < this.config.maxPoolSize) {
      bucket.available.push(buffer);

      if (this.config.trackStats) {
        this.stats.currentPooled++;
        this.stats.totalBytesPooled += buffer.byteLength;
      }
      return true;
    }

    // Pool is full, let GC collect it
    return false;
  }

  /**
   * Acquire a buffer, use it in a callback, and automatically release it
   *
   * @param ArrayType Constructor for the typed array type
   * @param size Minimum size needed
   * @param callback Function to execute with the buffer
   * @returns The return value of the callback
   */
  withBuffer<T extends PooledTypedArray, R>(
    ArrayType: new (size: number) => T,
    size: number,
    callback: (buffer: T) => R
  ): R {
    const buffer = this.acquire(ArrayType, size);
    try {
      return callback(buffer);
    } finally {
      this.release(buffer);
    }
  }

  /**
   * Async version of withBuffer
   */
  async withBufferAsync<T extends PooledTypedArray, R>(
    ArrayType: new (size: number) => T,
    size: number,
    callback: (buffer: T) => Promise<R>
  ): Promise<R> {
    const buffer = this.acquire(ArrayType, size);
    try {
      return await callback(buffer);
    } finally {
      this.release(buffer);
    }
  }

  /**
   * Pre-warm the pool by allocating buffers
   *
   * @param ArrayType Constructor for the typed array type
   * @param sizes Map of size to count of buffers to pre-allocate
   */
  prewarm<T extends PooledTypedArray>(
    ArrayType: new (size: number) => T,
    sizes: Map<number, number>
  ): void {
    let typeBuckets = this.buckets.get(ArrayType as unknown as TypedArrayConstructor);
    if (!typeBuckets) {
      this.initializeBuckets(ArrayType as unknown as TypedArrayConstructor);
      typeBuckets = this.buckets.get(ArrayType as unknown as TypedArrayConstructor)!;
    }

    for (const [size, count] of sizes) {
      const bucketSize = this.findBucketSize(size);
      if (bucketSize === null) continue;

      const bucket = typeBuckets.get(bucketSize);
      if (!bucket) continue;

      const toAllocate = Math.min(
        count,
        this.config.maxPoolSize - bucket.available.length
      );

      for (let i = 0; i < toAllocate; i++) {
        const buffer = new ArrayType(bucketSize);
        bucket.available.push(buffer as PooledTypedArray);

        if (this.config.trackStats) {
          this.stats.allocations++;
          this.stats.currentPooled++;
          this.stats.totalBytesPooled += buffer.byteLength;
        }
      }
    }
  }

  /**
   * Clear all pooled buffers (but keep configuration)
   */
  clear(): void {
    for (const typeBuckets of this.buckets.values()) {
      for (const bucket of typeBuckets.values()) {
        if (this.config.trackStats) {
          this.stats.totalBytesPooled -= bucket.available.reduce(
            (sum, buf) => sum + buf.byteLength,
            0
          );
          this.stats.currentPooled -= bucket.available.length;
        }
        bucket.available.length = 0;
      }
    }
  }

  /**
   * Clear all buffers and reset statistics
   */
  reset(): void {
    for (const typeBuckets of this.buckets.values()) {
      for (const bucket of typeBuckets.values()) {
        bucket.available.length = 0;
        bucket.inUse.clear();
      }
    }

    this.stats = {
      allocations: 0,
      reuses: 0,
      deallocations: 0,
      currentInUse: 0,
      currentPooled: 0,
      peakInUse: 0,
      totalBytesPooled: 0,
    };
  }

  /**
   * Get pool statistics
   */
  getStats(): Readonly<PoolStats> {
    return { ...this.stats };
  }

  /**
   * Get detailed pool information
   */
  getPoolInfo(): {
    types: Array<{
      type: string;
      buckets: Array<{
        bucketSize: number;
        available: number;
        inUse: number;
      }>;
    }>;
  } {
    const types: Array<{
      type: string;
      buckets: Array<{
        bucketSize: number;
        available: number;
        inUse: number;
      }>;
    }> = [];

    for (const [ArrayType, typeBuckets] of this.buckets) {
      const buckets: Array<{
        bucketSize: number;
        available: number;
        inUse: number;
      }> = [];

      for (const [bucketSize, bucket] of typeBuckets) {
        buckets.push({
          bucketSize,
          available: bucket.available.length,
          inUse: bucket.inUse.size,
        });
      }

      types.push({
        type: ArrayType.name,
        buckets: buckets.sort((a, b) => a.bucketSize - b.bucketSize),
      });
    }

    return { types };
  }

  /**
   * Get memory efficiency ratio (reuses / total acquisitions)
   */
  getEfficiency(): number {
    const total = this.stats.allocations + this.stats.reuses;
    if (total === 0) return 0;
    return this.stats.reuses / total;
  }

  /**
   * Schedule auto-release of unused buffers
   */
  private scheduleAutoRelease(): void {
    if (this.autoReleaseTimer) {
      clearTimeout(this.autoReleaseTimer);
    }

    this.autoReleaseTimer = setTimeout(() => {
      const now = Date.now();
      const idleTime = now - this.lastAccessTime;

      // If pool hasn't been used for a while, release some buffers
      if (idleTime > this.config.autoReleaseMs) {
        this.trimPool(0.5); // Release 50% of pooled buffers
      }

      this.scheduleAutoRelease();
    }, this.config.autoReleaseMs);

    // In Node.js a pending timer keeps the process alive: without this, a script that
    // had used a pool never exited. Browsers return a number, which has no unref().
    const timer = this.autoReleaseTimer as unknown as { unref?: () => void };
    if (typeof timer.unref === 'function') timer.unref();
  }

  /**
   * Trim the pool by releasing a fraction of pooled buffers
   *
   * @param fraction Fraction of buffers to release (0-1)
   */
  trimPool(fraction: number): number {
    let released = 0;

    for (const typeBuckets of this.buckets.values()) {
      for (const bucket of typeBuckets.values()) {
        const toRelease = Math.floor(bucket.available.length * fraction);
        for (let i = 0; i < toRelease; i++) {
          const buffer = bucket.available.pop();
          if (buffer) {
            if (this.config.trackStats) {
              this.stats.currentPooled--;
              this.stats.totalBytesPooled -= buffer.byteLength;
            }
            released++;
          }
        }
      }
    }

    return released;
  }

  /**
   * Dispose the pool and release all resources
   */
  dispose(): void {
    if (this.autoReleaseTimer) {
      clearTimeout(this.autoReleaseTimer);
      this.autoReleaseTimer = null;
    }

    this.reset();
    this.buckets.clear();
  }
}

/**
 * Global memory pool instance (singleton)
 */
let globalPool: MemoryPool | null = null;

/**
 * Get the global memory pool instance
 *
 * @param config Configuration for the pool (only used on first call)
 */
export function getGlobalPool(config?: MemoryPoolConfig): MemoryPool {
  if (!globalPool) {
    globalPool = new MemoryPool(config);
  }
  return globalPool;
}

/**
 * Reset the global memory pool
 */
export function resetGlobalPool(): void {
  if (globalPool) {
    globalPool.dispose();
    globalPool = null;
  }
}

/**
 * Convenience function to acquire from global pool
 */
export function acquireBuffer<T extends PooledTypedArray>(
  ArrayType: new (size: number) => T,
  size: number,
  zeroed: boolean = true
): T {
  return getGlobalPool().acquire(ArrayType, size, zeroed);
}

/**
 * Convenience function to release to global pool
 */
export function releaseBuffer(buffer: PooledTypedArray): boolean {
  return getGlobalPool().release(buffer);
}
