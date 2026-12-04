### Matmul guidance

- Derive M, N, K, transposition, batching, and leading dimensions explicitly.
- Tile for data reuse, but keep register and shared-memory pressure within device limits.
- Coalesce global loads and make boundary predicates independent for M, N, and K.
- Accumulate low-precision inputs in the contractually required precision.
- Fuse epilogues only when they do not force unnecessary intermediate writes.

### MUSA matmul parameter space

- Tile: `BM in {64,128}`, `BN in {64,128}`, `BK in {16,32,64}`;
  `(BM*BK + BK*BN) * sizeof(float) <= 48 KB` per block.
- Block: `tx*ty == THREADS`, `tx*TN == BN`, `ty*TM == BM`;
  candidate shapes `(16,16)`, `(32,8)`, `(8,32)`.
- Registers: keep `TM*TN <= 64` accumulators per thread to avoid spills.
- Seed shared strides of 32 and 64 floats are both bank-conflict-prone; pad
  the inner dimension by +1 (`As[BM][BK+1]`, `Bs[BK][BN+1]`).
- Scalar `idx/BK` + `idx%BK` loads should become `float4` loads when
  `K % 4 == 0` and the row base is 16-byte aligned.
- Double buffering needs `2 * (BM*BK + BK*BN) * sizeof(float)` of shared memory;
  check the budget before enabling it.
- Hoist the `r<M && c<N` epilogue predicate when `M % BM == 0 && N % BN == 0`.
