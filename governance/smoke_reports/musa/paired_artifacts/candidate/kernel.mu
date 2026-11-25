#include <musa_runtime.h>
#include <cstdint>

__global__ void swiglu_kernel(const float* __restrict__ gate,
                              const float* __restrict__ up,
                              float* __restrict__ out,
                              int64_t n) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float x = gate[idx];
        float sigmoid = 1.0f / (1.0f + expf(-x));
        out[idx] = x * sigmoid * up[idx];
    }
}

void launch_swiglu(const float* gate, const float* up, float* out, int64_t n) {
    const int block_size = 256;
    int64_t grid_size = (n + block_size - 1) / block_size;
    swiglu_kernel<<<grid_size, block_size>>>(gate, up, out, n);
}
