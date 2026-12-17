// SPDX-License-Identifier: AGPL-3.0-only
// Packed phase P4 matrix-vector product (decode, batch 1). Layout: see src/exporter/p4.rs.
// One warp per output row; a lane reads chunk c = lane + 32 i of 16 weights (one u32 of angle nibbles, one u16 of 2-bit
// radius codes). Activations are staged once per block in shared memory, padded by 2 floats per 16 so lanes 16 floats
// apart hit different banks, and read as float2. Launch with 512 threads and (K + K/8) * 4 bytes of shared memory.
// Build: python scripts/gen_p4_ptx.py (PTX for compute_75, no CUDA headers needed).

__device__ __forceinline__ float h2f(unsigned short h) { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h)); return f; }
__device__ __forceinline__ unsigned short f2h(float f) { unsigned short h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f)); return h; }

__device__ const float CS[16] = {-1.000000000e+00f,-9.238795325e-01f,-7.071067812e-01f,-3.826834324e-01f,6.123233996e-17f,3.826834324e-01f,7.071067812e-01f,9.238795325e-01f,1.000000000e+00f,9.238795325e-01f,7.071067812e-01f,3.826834324e-01f,6.123233996e-17f,-3.826834324e-01f,-7.071067812e-01f,-9.238795325e-01f};
__device__ const float SN[16] = {-1.224646799e-16f,-3.826834324e-01f,-7.071067812e-01f,-9.238795325e-01f,-1.000000000e+00f,-9.238795325e-01f,-7.071067812e-01f,-3.826834324e-01f,0.000000000e+00f,3.826834324e-01f,7.071067812e-01f,9.238795325e-01f,1.000000000e+00f,9.238795325e-01f,7.071067812e-01f,3.826834324e-01f};

extern "C" __global__ void gemv_p4(const unsigned* ANGLE, const unsigned short* RAD, const unsigned short* CB,
                                   const unsigned short* x16, unsigned short* out16, unsigned rows, unsigned K) {
    extern __shared__ float sx[];
    __shared__ float cs[16], sn[16];
    if (threadIdx.x < 16) { cs[threadIdx.x] = CS[threadIdx.x]; sn[threadIdx.x] = SN[threadIdx.x]; }
    for (unsigned i = threadIdx.x; i < K; i += blockDim.x) sx[i + (i >> 4) * 2] = h2f(x16[i]);
    __syncthreads();
    unsigned row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (row >= rows) return;
    const unsigned* ar = ANGLE + (size_t)row * (K / 16);
    const unsigned short* rr = RAD + (size_t)row * (K / 16);
    float acc = 0.f;
    for (unsigned c = lane; c < K / 16; c += 32) {
        unsigned an = ar[c]; unsigned rd = rr[c];
        size_t flat = (size_t)row * K + (size_t)c * 16;
        const unsigned short* cb = CB + (flat >> 10) * 4;
        float r4[4] = {h2f(cb[0]), h2f(cb[1]), h2f(cb[2]), h2f(cb[3])};
        const float2* xs = (const float2*)(sx + c * 18);
        #pragma unroll
        for (int p = 0; p < 8; p++) {
            int q = (rd >> (2 * p)) & 3;
            float r = q == 0 ? r4[0] : q == 1 ? r4[1] : q == 2 ? r4[2] : r4[3];
            int j = (an >> (4 * p)) & 15;
            float2 xv = xs[p];
            acc += r * (cs[j] * xv.x + sn[j] * xv.y);
        }
    }
    for (int o = 16; o; o >>= 1) acc += __shfl_down_sync(0xffffffff, acc, o);
    if (lane == 0) out16[row] = f2h(acc);
}
