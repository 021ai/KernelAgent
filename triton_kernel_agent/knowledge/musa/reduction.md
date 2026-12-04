### Reduction guidance

- Identify the exact reduction axes and whether they are contiguous.
- Use hierarchical block reduction rather than global atomics when practical.
- Accumulate fp16/bf16 values in fp32 when the numerical contract requires it.
- Size shared memory from the actual block configuration and guard partial tiles.
- For softmax, combine max and sum reductions carefully and preserve stability.

### MUSA reduction parameter space

- Block size: `threads in {128,256,512,1024}`; `threads * elements_per_thread`
  must cover the reduced extent in one pass, otherwise add a grid-stride loop.
- Replace the shared-memory tree (a `__syncthreads()` inside the stride loop,
  8 barriers per reduction) with warp-level `__shfl_down_sync` for the first
  5 levels plus one `__shared__` slot per warp: 1 barrier instead of 8.
- Elements per thread: unroll to a fixed `{4, 8, 16}` floats/thread and use
  `float4` loads when the reduced extent is a multiple of 4 and the row base
  is 16-byte aligned.
- Drop the whole-row shared cache (`s_row`) unless the row is re-read; a
  second pass over L2-resident global memory is usually cheaper than the
  shared-memory footprint it costs.
- fp16/bf16 inputs must accumulate in fp32; fp32 inputs must stay fp32.
- For softmax/logsumexp keep the max-subtraction pass; never fuse max and sum
  into a single pass without a two-phase scheme.
