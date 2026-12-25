// SPDX-License-Identifier: AGPL-3.0-only
// CUDA kernels for the Qwen3.5 hybrid decode path (Bonsai). Build to PTX with:
//   nvcc -ptx -arch=compute_89 -O3 qwen35.cu -o qwen35.ptx
// Layer recipe derived from the PrismML llama.cpp fork (MIT); see docs/third-party.md.
#include <cuda_fp16.h>
#include <mma.h>
using namespace nvcuda;

#define WARP 32

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + __expf(-x)); }
__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + __expf(-x)); }

// y[r] = row r of a packed Q2_0 matrix (64 values per 18 bytes: f16 scale, 16 bytes of 2-bit
// codes 0,1,2 = -1,0,+1) . x. One warp per row; lane = 8*(block in quad) + word in block.
extern "C" __global__ void q2_matvec(const unsigned char* __restrict__ W, const float* __restrict__ x,
                                     float* __restrict__ y, int rows, int cols) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * (blockDim.x >> 5) + warp;
    if (r >= rows) return;
    const int nb = cols >> 6;
    const unsigned short* row = (const unsigned short*)(W + (size_t)r * nb * 18);
    const int sub = lane >> 3, w = lane & 7;
    float acc = 0.0f;
    for (int b = sub; b < nb; b += 4) {
        const unsigned short* p = row + (size_t)b * 9;
        const float d = __half2float(__ushort_as_half(p[0]));
        const unsigned int v = p[1 + w];
        const float4* xv = (const float4*)(x + b * 64 + w * 8);
        const float4 a = xv[0], c = xv[1];
        float s = a.x * (float)((int)(v & 3) - 1) + a.y * (float)((int)((v >> 2) & 3) - 1) +
                  a.z * (float)((int)((v >> 4) & 3) - 1) + a.w * (float)((int)((v >> 6) & 3) - 1) +
                  c.x * (float)((int)((v >> 8) & 3) - 1) + c.y * (float)((int)((v >> 10) & 3) - 1) +
                  c.z * (float)((int)((v >> 12) & 3) - 1) + c.w * (float)((int)((v >> 14) & 3) - 1);
        acc += d * s;
    }
    acc = warp_sum(acc);
    if (lane == 0) y[r] = acc;
}

// Same for a dense f32 matrix [rows][cols].
extern "C" __global__ void f32_matvec(const float* __restrict__ W, const float* __restrict__ x,
                                      float* __restrict__ y, int rows, int cols) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * (blockDim.x >> 5) + warp;
    if (r >= rows) return;
    float acc = 0.0f;
    for (int i = lane; i < cols; i += 32) acc += W[(size_t)r * cols + i] * x[i];
    acc = warp_sum(acc);
    if (lane == 0) y[r] = acc;
}

// Dequantizes row `token` of a packed Q2_0 matrix into out[cols] (embedding lookup).
extern "C" __global__ void q2_row(const unsigned char* __restrict__ W, float* __restrict__ out,
                                  const int* __restrict__ token, int cols) {
    const int nb = cols >> 6;
    const unsigned char* row = W + (size_t)(*token) * nb * 18;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < cols; i += gridDim.x * blockDim.x) {
        const int b = i >> 6, j = i & 63;
        const unsigned char* blk = row + (size_t)b * 18;
        const float d = __half2float(__ushort_as_half((unsigned short)(blk[0] | (blk[1] << 8))));
        out[i] = d * (float)((int)((blk[2 + (j >> 2)] >> (2 * (j & 3))) & 3) - 1);
    }
}

// Alternative "repacked" Q2_0 layout (selected with Q2Layout::Repacked): each 18-byte block is
// split at upload into an f16 scale and four aligned u32 code words (2 bits per value, codes
// 0,1,2 = -1,0,+1, element j in word j/16 at bit 2*(j%16)). One warp handles 4 rows so each
// activation load is reused 4 times. Measured 28 tok/s against 30 for the native layout on an
// RTX 4060 Ti; kept as a switchable option for other GPUs.
extern "C" __global__ void q2r_matvec(const unsigned int* __restrict__ codes,
                                      const unsigned short* __restrict__ scales,
                                      const float* __restrict__ x, float* __restrict__ y, int rows,
                                      int cols) {
    constexpr int R = 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r0 = (blockIdx.x * (blockDim.x >> 5) + warp) * R;
    if (r0 >= rows) return;
    const int nb = cols >> 6;
    const int nw = nb * 4;
    float acc[R];
    #pragma unroll
    for (int i = 0; i < R; ++i) acc[i] = 0.0f;
    for (int w = lane; w < nw; w += 32) {
        float xr[16];
        const float4* xv = (const float4*)(x + (size_t)w * 16);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float4 a = xv[k];
            xr[4 * k] = a.x; xr[4 * k + 1] = a.y; xr[4 * k + 2] = a.z; xr[4 * k + 3] = a.w;
        }
        #pragma unroll
        for (int i = 0; i < R; ++i) {
            const int r = min(r0 + i, rows - 1);
            const unsigned int v = codes[(size_t)r * nw + w];
            const float d = __half2float(__ushort_as_half(scales[(size_t)r * nb + (w >> 2)]));
            float s = 0.0f;
            #pragma unroll
            for (int e = 0; e < 16; ++e) s += xr[e] * (float)((int)((v >> (2 * e)) & 3) - 1);
            acc[i] += d * s;
        }
    }
    #pragma unroll
    for (int i = 0; i < R; ++i) {
        const float t = warp_sum(acc[i]);
        if (lane == 0 && r0 + i < rows) y[r0 + i] = t;
    }
}

// Dequantizes row `token` of a repacked Q2_0 matrix into out[cols] (embedding lookup).
extern "C" __global__ void q2r_row(const unsigned int* __restrict__ codes,
                                   const unsigned short* __restrict__ scales,
                                   float* __restrict__ out, const int* __restrict__ token,
                                   int cols) {
    const int nb = cols >> 6;
    const size_t row = (size_t)(*token);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < cols; i += gridDim.x * blockDim.x) {
        const int b = i >> 6, j = i & 63;
        const float d = __half2float(__ushort_as_half(scales[row * nb + b]));
        const unsigned int v = codes[row * nb * 4 + b * 4 + (j >> 4)];
        out[i] = d * (float)((int)((v >> (2 * (j & 15))) & 3) - 1);
    }
}

// Block Walsh-Hadamard transform (blocks of 1024, scaled 1/32) with +-1 signs applied before
// (signs_after = 0, the input of a rotated weight) or after (signs_after = 1, embedding rows).
// One CUDA block of 512 threads per 1024 values.
extern "C" __global__ void hadamard(const float* __restrict__ x, const float* __restrict__ signs,
                                    float* __restrict__ out, int signs_after, int width) {
    __shared__ float s[1024];
    const int base = blockIdx.x * 1024;
    const int sb = base % width;
    const int t = threadIdx.x;
    for (int i = t; i < 1024; i += 512) s[i] = signs_after ? x[base + i] : x[base + i] * signs[sb + i];
    __syncthreads();
    for (int h = 1; h < 1024; h <<= 1) {
        const int i = ((t / h) * 2 * h) + (t % h);
        const float a = s[i], b = s[i + h];
        s[i] = a + b;
        s[i + h] = a - b;
        __syncthreads();
    }
    for (int i = t; i < 1024; i += 512) {
        float v = s[i] * 0.03125f;
        if (signs_after) v *= signs[sb + i];
        out[base + i] = v;
    }
}

// out = rms_norm(in) * w, one block per row of `dim` values (rows addressed by strides).
extern "C" __global__ void rms_norm_rows(const float* __restrict__ in, int in_stride,
                                         const float* __restrict__ w, float* __restrict__ out,
                                         int out_stride, int dim, float eps) {
    __shared__ float red[32];
    const float* xi = in + (size_t)blockIdx.x * in_stride;
    float* xo = out + (size_t)blockIdx.x * out_stride;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) ss += xi[i] * xi[i];
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.0f;
        v = warp_sum(v);
        if (threadIdx.x == 0) red[0] = v;
    }
    __syncthreads();
    const float scale = rsqrtf(red[0] / (float)dim + eps);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) xo[i] = xi[i] * scale * w[i];
}

extern "C" __global__ void add_inplace(float* __restrict__ x, const float* __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}

extern "C" __global__ void silu_mul(float* __restrict__ g, const float* __restrict__ u, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) g[i] = silu_f(g[i]) * u[i];
}

// Depthwise causal conv (kernel ks) over [ks-1 states, current input], SiLU, state shift.
// state layout [ks-1][channels]; conv_w layout [channels][ks].
extern "C" __global__ void ssm_conv(const float* __restrict__ qkv, float* __restrict__ state,
                                    const float* __restrict__ conv_w, float* __restrict__ out,
                                    int channels, int ks) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= channels) return;
    float acc = conv_w[ch * ks + ks - 1] * qkv[ch];
    for (int k = 0; k < ks - 1; ++k) acc += conv_w[ch * ks + k] * state[k * channels + ch];
    out[ch] = silu_f(acc);
    for (int k = 0; k < ks - 2; ++k) state[k * channels + ch] = state[(k + 1) * channels + ch];
    state[(ks - 2) * channels + ch] = qkv[ch];
}

// In-place L2 normalisation of `n` consecutive vectors of length `dim` (one block each).
extern "C" __global__ void l2_norm_rows(float* __restrict__ x, int dim, float eps) {
    __shared__ float red[32];
    float* v = x + (size_t)blockIdx.x * dim;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) ss += v[i] * v[i];
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.0f;
        t = warp_sum(t);
        if (threadIdx.x == 0) red[0] = t;
    }
    __syncthreads();
    const float inv = 1.0f / fmaxf(sqrtf(red[0]), eps);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) v[i] *= inv;
}

// Gated delta-net step for one token. One block (4 warps) per value head; the state is
// [vd][kd] floats per head (row j = value dim). conv_out holds q (k_groups*kd), k, v (vh*vd).
// Writes silu(z) * rmsnorm(o) into `grouped` in the order the rotated output projection reads
// (value head h = r*k_groups + k goes to slot k*rep + r).
extern "C" __global__ void delta_step(const float* __restrict__ conv_out, const float* __restrict__ alpha,
                                      const float* __restrict__ beta, const float* __restrict__ dt_bias,
                                      const float* __restrict__ a, const float* __restrict__ z,
                                      const float* __restrict__ norm_w, float* __restrict__ state,
                                      float* __restrict__ grouped, int k_groups, int vh, int kd, int vd,
                                      float eps) {
    __shared__ float o_s[128];
    __shared__ float sq[128];  // o * o
    __shared__ float red[16];
    const int hd = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int kh = hd % k_groups;
    const float* q = conv_out + kh * kd;
    const float* k = conv_out + k_groups * kd + kh * kd;
    const float* v = conv_out + 2 * k_groups * kd + hd * vd;
    const float sp_in = alpha[hd] + dt_bias[hd];
    const float sp = sp_in > 20.0f ? sp_in : log1pf(expf(sp_in));
    const float g = expf(sp * a[hd]);
    const float b = sigmoid_f(beta[hd]);
    const float scale = rsqrtf((float)kd);
    float* S = state + (size_t)hd * vd * kd;
    // each lane owns 4 consecutive k dims (kd == 128)
    const float4 kv4 = *(const float4*)(k + lane * 4);
    const float4 qv4 = *(const float4*)(q + lane * 4);
    for (int j = warp; j < vd; j += 4) {
        float4 s4 = *(float4*)(S + (size_t)j * kd + lane * 4);
        s4.x *= g; s4.y *= g; s4.z *= g; s4.w *= g;
        float sk = warp_sum(s4.x * kv4.x + s4.y * kv4.y + s4.z * kv4.z + s4.w * kv4.w);
        const float d = (v[j] - sk) * b;
        s4.x += kv4.x * d; s4.y += kv4.y * d; s4.z += kv4.z * d; s4.w += kv4.w * d;
        *(float4*)(S + (size_t)j * kd + lane * 4) = s4;
        const float o = warp_sum(s4.x * qv4.x + s4.y * qv4.y + s4.z * qv4.z + s4.w * qv4.w) * scale;
        if (lane == 0) { o_s[j] = o; sq[j] = o * o; }
    }
    __syncthreads();
    // rms norm of o (vd = 128 values), gated by silu(z). The squares are added in the order of
    // delta_chunk, to the last bit: a verify pass has to give the tokens of plain decoding.
    if (threadIdx.x < 16) {
        const float* e = sq + threadIdx.x;
        red[threadIdx.x] = ((e[0] + e[64]) + (e[32] + e[96])) + ((e[16] + e[80]) + (e[48] + e[112]));
    }
    __syncthreads();
    float tot = 0.0f;
    for (int w = 0; w < 16; ++w) tot += red[w];
    const float inv = rsqrtf(tot / (float)vd + eps);
    const int rep = vh / k_groups;
    const int r = hd / k_groups, kk = hd % k_groups;
    float* dst = grouped + (size_t)(kk * rep + r) * vd;
    for (int i = threadIdx.x; i < vd; i += blockDim.x)
        dst[i] = silu_f(z[hd * vd + i]) * (o_s[i] * inv * norm_w[i]);
}

// Cache row of one key/value head: hd values of 8 or 4 bits, then one f16 scale per 32 of them (8.5
// or 4.5 bits per value, the sizes of GGML's q8_0 and q4_0). hd is a multiple of 32.
__device__ __forceinline__ size_t kv_row(int hd, int bits = 8) { return (size_t)(hd * bits / 8 + hd / 16); }

__device__ __forceinline__ float kv_scale(const signed char* row, int hd, int block) {
    return __half2float(((const __half*)(row + hd))[block]);
}

// Stores value v of thread t: every warp holds the 32 values that share a scale. The 16 levels of a
// 4-bit value are the odd multiples of the scale from -15 to 15.
__device__ __forceinline__ void kv_put(signed char* row, int hd, int bits, int t, float v) {
    float m = fabsf(v);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const __half h = __float2half(m / (bits == 8 ? 127.0f : 15.0f));
    const float s = __half2float(h), u = s > 0.0f ? v / s : 0.0f;
    if (bits == 8) {
        if (t < hd) row[t] = (signed char)max(-127, min(127, __float2int_rn(u)));
    } else {
        // 8 values per word: value i < 4 in the low half of byte i, value i + 4 in its high half
        const int q = max(0, min(15, __float2int_rn(0.5f * (u + 15.0f)))), up = __shfl_xor_sync(0xffffffffu, q, 4);
        if (t < hd && !(t & 4)) row[(t >> 3) * 4 + (t & 3)] = (signed char)(q | up << 4);
    }
    if (t < hd && (t & 31) == 0) ((__half*)(row + hd * bits / 8))[t >> 5] = h;
}

// Attention prep for one token: grid = heads + kv_heads blocks of head_dim threads.
// qg is [heads][2*hd] (query then gate). Writes normalised+rotated q, gate, and appends
// the rotated key and the value to the caches at `pos`. `turn` holds the rotary frequencies in turns
// per position, as 64-bit fractions.
extern "C" __global__ void attn_prep(const float* __restrict__ qg, const float* __restrict__ kk,
                                     const float* __restrict__ vv, const float* __restrict__ q_norm,
                                     const float* __restrict__ k_norm, float* __restrict__ q_out,
                                     float* __restrict__ gate_out, signed char* __restrict__ kcache,
                                     signed char* __restrict__ vcache, int heads, int kv_heads, int hd,
                                     int kbits, int vbits, int rope_dims,
                                     const unsigned long long* __restrict__ turn,
                                     float eps, const int* __restrict__ posp) {
    // blockIdx.y selects the token when a whole chunk is prepared in one launch
    const int tk = blockIdx.y;
    const int pos = posp[tk];
    qg += (size_t)tk * 2 * heads * hd;
    kk += (size_t)tk * kv_heads * hd;
    vv += (size_t)tk * kv_heads * hd;
    q_out += (size_t)tk * heads * hd;
    gate_out += (size_t)tk * heads * hd;
    __shared__ float buf[256];
    __shared__ float red[8];
    const int blk = blockIdx.x;
    const bool is_q = blk < heads;
    const float* src = is_q ? qg + (size_t)blk * 2 * hd : kk + (size_t)(blk - heads) * hd;
    const float* w = is_q ? q_norm : k_norm;
    const int t = threadIdx.x;
    float xv = t < hd ? src[t] : 0.0f;
    float ss = warp_sum(xv * xv);
    if ((t & 31) == 0) red[t >> 5] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int i = 0; i < (blockDim.x >> 5); ++i) tot += red[i];
    const float inv = rsqrtf(tot / (float)hd + eps);
    if (t < hd) buf[t] = xv * inv * w[t];
    __syncthreads();
    float outv = t < hd ? buf[t] : 0.0f;
    const int half = rope_dims / 2;
    if (t < rope_dims) {
        const int i = t < half ? t : t - half;
        // whole turns fall off the top of the product, so the angle is as exact at position 200,000
        // as at position 2
        float sn, cs;
        sincospif((float)(long long)((unsigned long long)pos * turn[i]) * 0x1p-63f, &sn, &cs);
        const float a = buf[i], b = buf[i + half];
        outv = t < half ? a * cs - b * sn : a * sn + b * cs;
    }
    if (is_q) {
        if (t < hd) {
            q_out[(size_t)blk * hd + t] = outv;
            gate_out[(size_t)blk * hd + t] = src[hd + t];
        }
    } else {
        const int kvh = blk - heads;
        const size_t at = (size_t)pos * kv_heads + kvh;
        kv_put(kcache + at * kv_row(hd, kbits), hd, kbits, t, outv);
        kv_put(vcache + at * kv_row(hd, vbits), hd, vbits, t, t < hd ? vv[(size_t)kvh * hd + t] : 0.0f);
    }
}

// Attention over positions 0..=pos for one head and token per block (hd threads), gated by sigmoid.
// grid (heads, tokens).
extern "C" __global__ void attn_decode(const float* __restrict__ q, const float* __restrict__ gate,
                                       const signed char* __restrict__ kcache, const signed char* __restrict__ vcache,
                                       float* __restrict__ out, int heads, int kv_heads, int hd, const int* __restrict__ posp) {
    const int pos = posp[blockIdx.y];
    const size_t first = (size_t)blockIdx.y * heads * hd;
    q += first;
    gate += first;
    out += first;
    extern __shared__ float sc[];
    __shared__ float red[8];
    __shared__ float qs[256];
    const int h = blockIdx.x;
    const int kvh = h / (heads / kv_heads);
    const int n = pos + 1;
    const size_t kv_dim = (size_t)kv_heads * kv_row(hd);
    const float scale = rsqrtf((float)hd);
    for (int i = threadIdx.x; i < hd; i += blockDim.x) qs[i] = q[(size_t)h * hd + i];
    __syncthreads();
    // one warp per position, lanes split the head dim
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nw = blockDim.x >> 5;
    for (int p = warp; p < n; p += nw) {
        const signed char* kp = kcache + (size_t)p * kv_dim + (size_t)kvh * kv_row(hd);
        float acc = 0.0f;
        for (int i = lane; i < hd; i += 32) acc += qs[i] * ((float)kp[i] * kv_scale(kp, hd, i >> 5));
        acc = warp_sum(acc);
        if (lane == 0) sc[p] = acc * scale;
    }
    __syncthreads();
    float m = -3.4e38f;
    for (int p = threadIdx.x; p < n; p += blockDim.x) m = fmaxf(m, sc[p]);
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) red[warp] = m;
    __syncthreads();
    m = red[0];
    for (int i = 1; i < nw; ++i) m = fmaxf(m, red[i]);
    __syncthreads();
    float sum = 0.0f;
    for (int p = threadIdx.x; p < n; p += blockDim.x) {
        const float e = __expf(sc[p] - m);
        sc[p] = e;
        sum += e;
    }
    sum = warp_sum(sum);
    __syncthreads();
    if (lane == 0) red[warp] = sum;
    __syncthreads();
    float tot = 0.0f;
    for (int i = 0; i < nw; ++i) tot += red[i];
    __syncthreads();
    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
        float acc = 0.0f;
        for (int p = 0; p < n; ++p) {
            const signed char* vp = vcache + (size_t)p * kv_dim + (size_t)kvh * kv_row(hd);
            acc += sc[p] * ((float)vp[d] * kv_scale(vp, hd, d >> 5));
        }
        out[(size_t)h * hd + d] = acc / tot * sigmoid_f(gate[(size_t)h * hd + d]);
    }
}

// Split-K decode attention (Law VI, calculus::splitk): block (h, s) handles one key chunk and writes
// its running max, sum of exp and unnormalised exp-weighted value sum; attn_merge combines them.
// Up to `thr` keys one chunk (split 0) holds everything; longer contexts cut into `splits` chunks.
extern "C" __global__ void attn_split(const float* __restrict__ q, const signed char* __restrict__ kcache,
                                      const signed char* __restrict__ vcache, float* __restrict__ pm,
                                      float* __restrict__ ps, float* __restrict__ pacc, int heads,
                                      int kv_heads, int hd, const int* __restrict__ posp, int splits, int thr) {
    const int tk = blockIdx.z;  // token of a chunk launched together
    const int n = posp[tk] + 1;
    q += (size_t)tk * heads * hd;
    pm += (size_t)tk * heads * splits;
    ps += (size_t)tk * heads * splits;
    pacc += (size_t)tk * heads * splits * hd;
    extern __shared__ float sc[];
    __shared__ float red[8];
    __shared__ float qs[256];
    const int h = blockIdx.x, s = blockIdx.y;
    const int kvh = h / (heads / kv_heads);
    const int chunk = n <= thr ? n : (n + splits - 1) / splits;
    const int lo = s * chunk;
    const int hi = min(n, lo + chunk);
    const int len = max(hi - lo, 0);
    const size_t kv_dim = (size_t)kv_heads * kv_row(hd);
    const float scale = rsqrtf((float)hd);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nw = blockDim.x >> 5;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) qs[i] = q[(size_t)h * hd + i];
    __syncthreads();
    for (int p = warp; p < len; p += nw) {
        const signed char* kp = kcache + (size_t)(lo + p) * kv_dim + (size_t)kvh * kv_row(hd);
        float acc = 0.0f;
        for (int i = lane; i < hd; i += 32) acc += qs[i] * ((float)kp[i] * kv_scale(kp, hd, i >> 5));
        acc = warp_sum(acc);
        if (lane == 0) sc[p] = acc * scale;
    }
    __syncthreads();
    float m = -3.4e38f;
    for (int p = threadIdx.x; p < len; p += blockDim.x) m = fmaxf(m, sc[p]);
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) red[warp] = m;
    __syncthreads();
    m = red[0];
    for (int i = 1; i < nw; ++i) m = fmaxf(m, red[i]);
    __syncthreads();
    float sum = 0.0f;
    for (int p = threadIdx.x; p < len; p += blockDim.x) {
        const float e = __expf(sc[p] - m);
        sc[p] = e;
        sum += e;
    }
    sum = warp_sum(sum);
    __syncthreads();
    if (lane == 0) red[warp] = sum;
    __syncthreads();
    float tot = 0.0f;
    for (int i = 0; i < nw; ++i) tot += red[i];
    const size_t slot = (size_t)h * splits + s;
    if (threadIdx.x == 0) { pm[slot] = m; ps[slot] = tot; }
    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
        float acc = 0.0f;
        for (int p = 0; p < len; ++p) {
            const signed char* vp = vcache + (size_t)(lo + p) * kv_dim + (size_t)kvh * kv_row(hd);
            acc += sc[p] * ((float)vp[d] * kv_scale(vp, hd, d >> 5));
        }
        pacc[slot * hd + d] = acc;
    }
}

// Four 8 x 8 matrices of 16-bit pairs from shared memory: matrix m comes from the 16-byte rows that
// lanes 8m..8m+7 point at. One instruction for what were four loads per lane.
__device__ __forceinline__ void ldm4(int* __restrict__ r, const void* p) {
    unsigned long long at;
    asm("cvta.to.shared.u64 %0, %1;" : "=l"(at) : "l"(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "l"(at));
}

// The same with every 8 x 8 matrix transposed.
__device__ __forceinline__ void ldm4t(int* __restrict__ r, const void* p) {
    unsigned long long at;
    asm("cvta.to.shared.u64 %0, %1;" : "=l"(at) : "l"(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "l"(at));
}

// c += a * b^T for 16 rows of a, 8 rows of b and 16 columns, half inputs and float sums.
__device__ __forceinline__ void mma_f16(float* __restrict__ c, const int* a, const int* b) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[2]), "r"(a[1]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Four int8 cache values as halves, times their scale. 0x6600 is 1536 in half, where one step of the
// last bit is 1, so adding the integer to the bits converts it without the slow int-to-float path.
__device__ __forceinline__ void kv_half4(__half2* __restrict__ out, unsigned int x, __half2 sc) {
    const unsigned int u = x ^ 0x80808080u;
    const __half2 base = __halves2half2(__float2half(1536.0f), __float2half(1536.0f));
    unsigned int lo = __byte_perm(u, 0u, 0x4140) + 0x65806580u, hi = __byte_perm(u, 0u, 0x4342) + 0x65806580u;
    out[0] = __hmul2(__hsub2(*(__half2*)&lo, base), sc);
    out[1] = __hmul2(__hsub2(*(__half2*)&hi, base), sc);
}

// Four 4-bit cache values u, given as bytes holding 2u, as (2u - 15) times their scale.
__device__ __forceinline__ void kv_half4n(__half2* __restrict__ out, unsigned int x, __half2 sc) {
    const __half2 base = __halves2half2(__float2half(1551.0f), __float2half(1551.0f));
    unsigned int lo = __byte_perm(x, 0u, 0x4140) + 0x66006600u, hi = __byte_perm(x, 0u, 0x4342) + 0x66006600u;
    out[0] = __hmul2(__hsub2(*(__half2*)&lo, base), sc);
    out[1] = __hmul2(__hsub2(*(__half2*)&hi, base), sc);
}

// Head `kvh` of `cnt` cache rows from `row` on as halves, zeros up to MK: one warp per row.
#define MT 32
#define MK 32
#define MS (256 + 8)  // values per row in shared memory, padded against bank conflicts
template <int BITS>
__device__ __forceinline__ void kv_tile(__half* __restrict__ kv, const signed char* __restrict__ row,
                                        size_t stride, int cnt, int warp, int lane) {
    #pragma unroll
    for (int p = warp; p < MK; p += 8) {
        __half2 v[4];
        v[0] = v[1] = v[2] = v[3] = __float2half2_rn(0.0f);
        if (p < cnt) {
            const signed char* r = row + (size_t)p * stride;
            const __half s = ((const __half*)(r + 32 * BITS))[lane >> 2];
            const __half2 ss = __halves2half2(s, s);
            if (BITS == 8) {
                const uint2 x = ((const uint2*)r)[lane];
                kv_half4(v, x.x, ss);
                kv_half4(v + 2, x.y, ss);
            } else {
                const unsigned int x = ((const unsigned int*)r)[lane];
                kv_half4n(v, x << 1 & 0x1e1e1e1eu, ss);
                kv_half4n(v + 2, x >> 3 & 0x1e1e1e1eu, ss);
            }
        }
        *(uint4*)(kv + p * MS + lane * 8) = *(uint4*)v;
    }
}

// Attention of `nt` consecutive tokens (positions in posp ascend) on the tensor cores, head size 256.
// The rows of a block are (token, query head) pairs that share one key/value head, so MT rows share
// each cache read; both products (scores, then weighted values) run in half precision with float
// sums. Tiles of MK keys go to the splits in turn and a row skips the keys after its own token, so
// a row's result does not depend on the other rows: a verify pass gives the bits of single steps.
// Writes the partials of attn_split.
// Block = 256 threads: warp w has rows 16 * (w / 4) .. + 16 and a quarter of the keys (scores) or
// of the value columns. In lane l both products give rows l / 4 and l / 4 + 8, so the softmax state
// of a row stays in the lanes that need it. grid (kv heads, ceil(rows / MT), splits): blocks that
// read the same part of the cache run next to each other.
template <int KBITS, int VBITS>
__device__ __forceinline__ void rows_body(const float* __restrict__ q, const signed char* __restrict__ kcache,
                                          const signed char* __restrict__ vcache, float* __restrict__ pm,
                                          float* __restrict__ ps, float* __restrict__ pacc, int heads,
                                          int kv_heads, const int* __restrict__ posp, int splits, int nt) {
    constexpr int HD = 256;
    __shared__ __align__(16) __half qs[MT][MS];
    __shared__ __align__(16) __half kv[MK * MS];  // keys, then values
    __shared__ __align__(16) __half pr[MT][MK + 8];
    __shared__ float red[MT][4];
    const int kvh = blockIdx.x, s = blockIdx.z, i0 = blockIdx.y * MT;
    const int share = heads / kv_heads;       // query heads per key/value head
    const int rn = min(MT, nt * share - i0);  // rows in use
    const int n = posp[(i0 + rn - 1) / share] + 1;
    const float scale = rsqrtf((float)HD);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, part = warp & 3;
    const int r0 = (warp >> 2) * 16 + (lane >> 2), r1 = r0 + 8, col = (lane & 3) * 2;
    const int last0 = r0 < rn ? posp[(i0 + r0) / share] : -1, last1 = r1 < rn ? posp[(i0 + r1) / share] : -1;
    // ldm4 rows of this lane, see tern_mmq
    const int mrow = (lane >> 4) * 8 + (lane & 7), mcol = ((lane >> 3) & 1) * 8;
    const int qrow = (warp >> 2) * 16 + mrow;
    for (int r = 0, t = i0 / share, g = i0 % share; r < MT; ++r) {
        qs[r][tid] = __float2half(r < rn ? q[((size_t)t * heads + kvh * share + g) * HD + tid] : 0.0f);
        if (++g == share) { g = 0; ++t; }
    }
    float acc[8][4], m0 = -3.4e38f, m1 = -3.4e38f, sum0 = 0.0f, sum1 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j)
        #pragma unroll
        for (int e = 0; e < 4; ++e) acc[j][e] = 0.0f;
    for (int b = s * MK; b < n; b += splits * MK) {
        const int cnt = min(MK, n - b);
        const size_t at = (size_t)b * kv_heads + kvh;
        kv_tile<KBITS>(kv, kcache + at * kv_row(HD, KBITS), kv_heads * kv_row(HD, KBITS), cnt, warp, lane);
        __syncthreads();
        float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll 4
        for (int k = 0; k < HD; k += 32) {
            int a0[4], a1[4], y[4];
            ldm4(a0, &qs[qrow][k + mcol]);
            ldm4(a1, &qs[qrow][k + 16 + mcol]);
            // the 8 keys of this warp, 32 dims: matrix m holds dims 8m .. 8m + 7
            ldm4(y, kv + (part * 8 + (lane & 7)) * MS + k + (lane >> 3) * 8);
            mma_f16(sc, a0, y);
            mma_f16(sc, a1, y + 2);
        }
        const float none = -__int_as_float(0x7f800000);
        float g0 = none, g1 = none;
        const int pk = part * 8 + col;
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
            const bool in = pk + e < cnt;
            sc[e] = in && b + pk + e <= last0 ? sc[e] * scale : none;
            sc[2 + e] = in && b + pk + e <= last1 ? sc[2 + e] * scale : none;
            g0 = fmaxf(g0, sc[e]);
            g1 = fmaxf(g1, sc[2 + e]);
        }
        #pragma unroll
        for (int o = 1; o < 4; o <<= 1) {
            g0 = fmaxf(g0, __shfl_xor_sync(0xffffffffu, g0, o));
            g1 = fmaxf(g1, __shfl_xor_sync(0xffffffffu, g1, o));
        }
        if ((lane & 3) == 0) { red[r0][part] = g0; red[r1][part] = g1; }
        __syncthreads();
        g0 = m0; g1 = m1;
        #pragma unroll
        for (int w = 0; w < 4; ++w) { g0 = fmaxf(g0, red[r0][w]); g1 = fmaxf(g1, red[r1][w]); }
        const float keep0 = __expf(m0 - g0), keep1 = __expf(m1 - g1);
        m0 = g0; m1 = g1;
        sum0 *= keep0; sum1 *= keep1;
        #pragma unroll
        for (int e = 0; e < 4; ++e) sc[e] = __expf(sc[e] - (e < 2 ? g0 : g1));
        sum0 += sc[0] + sc[1];
        sum1 += sc[2] + sc[3];
        *(__half2*)&pr[r0][pk] = __floats2half2_rn(sc[0], sc[1]);
        *(__half2*)&pr[r1][pk] = __floats2half2_rn(sc[2], sc[3]);
        kv_tile<VBITS>(kv, vcache + at * kv_row(HD, VBITS), kv_heads * kv_row(HD, VBITS), cnt, warp, lane);
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[j][0] *= keep0; acc[j][1] *= keep0;
            acc[j][2] *= keep1; acc[j][3] *= keep1;
        }
        #pragma unroll
        for (int k = 0; k < MK; k += 16) {
            int a[4], y[4];
            ldm4(a, &pr[qrow][k + mcol]);
            #pragma unroll
            for (int j = 0; j < 8; j += 2) {
                // matrix m: keys k + 8 (m & 1) .., value columns of tile j + m / 2
                ldm4t(y, kv + (k + mcol + (lane & 7)) * MS + part * 64 + (j + (lane >> 4)) * 8);
                mma_f16(acc[j], a, y);
                mma_f16(acc[j + 1], a, y + 2);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int o = 1; o < 4; o <<= 1) {
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, o);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, o);
    }
    if ((lane & 3) == 0) { red[r0][part] = sum0; red[r1][part] = sum1; }
    __syncthreads();
    #pragma unroll
    for (int z = 0; z < 2; ++z) {
        const int r = z ? r1 : r0;
        if (r >= rn) continue;
        const int t = (i0 + r) / share, h = kvh * share + (i0 + r) % share;
        const size_t slot = ((size_t)t * heads + h) * splits + s;
        if ((lane & 3) == 0 && part == 0) {
            pm[slot] = z ? m1 : m0;
            ps[slot] = red[r][0] + red[r][1] + red[r][2] + red[r][3];
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            *(float2*)(pacc + slot * HD + part * 64 + j * 8 + col) = make_float2(acc[j][2 * z], acc[j][2 * z + 1]);
    }
}

#define ATTN_ROWS(name, kbits, vbits)                                                                      \
    extern "C" __global__ void __launch_bounds__(256) name(                                                \
        const float* __restrict__ q, const signed char* __restrict__ kcache,                               \
        const signed char* __restrict__ vcache, float* __restrict__ pm, float* __restrict__ ps,            \
        float* __restrict__ pacc, int heads, int kv_heads, const int* __restrict__ posp, int splits, int nt) { \
        rows_body<kbits, vbits>(q, kcache, vcache, pm, ps, pacc, heads, kv_heads, posp, splits, nt);       \
    }
ATTN_ROWS(attn_rows, 8, 8)
ATTN_ROWS(attn_rows_k8v4, 8, 4)
ATTN_ROWS(attn_rows_k4v4, 4, 4)

// Log-sum-exp merge of the attn_split partials, then the sigmoid gate. One block per head.
extern "C" __global__ void attn_merge(const float* __restrict__ gate, const float* __restrict__ pm,
                                      const float* __restrict__ ps, const float* __restrict__ pacc,
                                      float* __restrict__ out, int hd, int splits) {
    const int h = blockIdx.x;
    const size_t tk = blockIdx.y;  // token of a chunk
    gate += tk * gridDim.x * hd;
    out += tk * gridDim.x * hd;
    pm += tk * gridDim.x * splits;
    ps += tk * gridDim.x * splits;
    pacc += tk * gridDim.x * splits * hd;
    float big = -3.4e38f;
    for (int s = 0; s < splits; ++s) big = fmaxf(big, pm[(size_t)h * splits + s]);
    float tot = 0.0f;
    for (int s = 0; s < splits; ++s) tot += __expf(pm[(size_t)h * splits + s] - big) * ps[(size_t)h * splits + s];
    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s < splits; ++s) {
            const size_t slot = (size_t)h * splits + s;
            acc += __expf(pm[slot] - big) * pacc[slot * hd + d];
        }
        out[(size_t)h * hd + d] = acc / tot * sigmoid_f(gate[(size_t)h * hd + d]);
    }
}

// -ln p(target) for each row of logits: one block of 1,024 threads per row.
extern "C" __global__ void nll(const float* __restrict__ x, int n, const int* __restrict__ target,
                               float* __restrict__ out) {
    constexpr int T = 1024;
    __shared__ float part[T];
    const int tid = threadIdx.x;
    x += (size_t)blockIdx.x * n;
    float best = -3.4e38f, sum = 0.0f;
    for (int i = tid; i < n; i += T) best = fmaxf(best, x[i]);
    part[tid] = best;
    __syncthreads();
    for (int s = T / 2; s > 0; s /= 2) {
        if (tid < s) part[tid] = fmaxf(part[tid], part[tid + s]);
        __syncthreads();
    }
    best = part[0];
    __syncthreads();
    for (int i = tid; i < n; i += T) sum += expf(x[i] - best);
    part[tid] = sum;
    __syncthreads();
    for (int s = T / 2; s > 0; s /= 2) {
        if (tid < s) part[tid] += part[tid + s];
        __syncthreads();
    }
    if (tid == 0) out[blockIdx.x] = logf(part[0]) + (best - x[target[blockIdx.x]]);
}

// How the next token is chosen: greedy at `temp` 0, else a draw from what the filters leave.
struct PickCfg { float temp, top_p, ln_min_p; int top_k; unsigned long long seed; };

// A candidate as one integer: the higher score is larger, then the lower token id. Never 0.
__device__ __forceinline__ unsigned long long rank_key(float v, int id) {
    if (v != v) v = __uint_as_float(0xff800000u);  // NaN ranks as minus infinity
    const unsigned u = __float_as_uint(v);
    return (unsigned long long)(u >> 31 ? ~u : u | 0x80000000u) << 32 | ~(unsigned)id;
}
__device__ __forceinline__ int key_token(unsigned long long k) { return (int)~(unsigned)k; }
__device__ __forceinline__ float key_score(unsigned long long k) {
    const unsigned u = (unsigned)(k >> 32);
    return __uint_as_float(u >> 31 ? u & 0x7fffffffu : ~u);
}

// Gumbel noise of token `id` at position `pos`: element pos * 2^32 + id of the SplitMix64 stream of
// `seed`. It depends on nothing else, so a draft and the pass that checks it draw the same numbers.
__device__ __forceinline__ float gumbel(unsigned long long seed, int pos, int id) {
    unsigned long long z = seed + (((unsigned long long)pos << 32 | (unsigned)id) + 1) * 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    z ^= z >> 31;
    // the large values come from z near 0, where z / 2^64 keeps all its digits
    return -logf(-log1pf(-((float)z * 0x1p-64f)));
}

// Sorts n (a power of two) keys in shared memory, largest first: a bitonic sort whose comparators
// all point the same way.
__device__ void sort_desc(unsigned long long* a, int n) {
    for (int size = 2; size <= n; size *= 2)
        for (int d = size / 2; d > 0; d /= 2) {
            __syncthreads();
            for (int t = threadIdx.x; t < n / 2; t += blockDim.x) {
                const int r = t & (d - 1), i = 2 * (t - r) + r;
                const int j = d == size / 2 ? i + size - 1 - 2 * r : i + d;
                const unsigned long long p = a[i], q = a[j];
                if (p < q) { a[i] = q; a[j] = p; }
            }
        }
    __syncthreads();
}

// Chooses the token after each row of logits: one block of 1,024 threads per row, `posp` holds the
// rows' own positions. Filters as in llama.cpp (top-k, top-p, min-p, then temperature); the draw is
// the largest score / temp + Gumbel noise, which follows the softmax of what the filters leave.
// shortcut: top-p without a top-k (or with one above 1,024) sees the 1,024 likeliest tokens.
extern "C" __global__ void pick(const float* __restrict__ x, int n, const int* __restrict__ posp,
                                const PickCfg* __restrict__ cfgp, int* __restrict__ out) {
    constexpr int T = 1024;
    __shared__ unsigned long long list[4 * T], top;
    __shared__ int count;
    const int tid = threadIdx.x, pos = posp[blockIdx.x] + 1;
    const PickCfg c = *cfgp;
    x += (size_t)blockIdx.x * n;
    unsigned long long k1 = 0, k2 = 0;  // this thread's best two
    for (int i = tid; i < n; i += T) {
        const unsigned long long k = rank_key(x[i], i);
        if (k > k1) { k2 = k1; k1 = k; } else if (k > k2) k2 = k;
    }
    if (tid == 0) top = 0;
    __syncthreads();
    atomicMax(&top, k1);
    __syncthreads();
    if (c.temp > 0.0f) {
        const float best = key_score(top), low = best + c.ln_min_p, inv = 1.0f / c.temp;
        unsigned long long mine = 0;
        const auto offer = [&](float l, int id) {
            const unsigned long long k = rank_key(l * inv + gumbel(c.seed, pos, id), id);
            if (k > mine) mine = k;
        };
        if (c.top_k <= 0 && c.top_p >= 1.0f) {
            for (int i = tid; i < n; i += T)
                if (x[i] >= low) offer(x[i], i);
        } else {
            // the k-th of all threads' best two bounds the k-th best token from below: only the few
            // tokens above it have to be sorted
            const int want = c.top_k > 0 && c.top_k < T ? c.top_k : T;
            list[tid] = k1;
            list[T + tid] = k2;
            sort_desc(list, 2 * T);
            const unsigned long long bound = list[want - 1];
            if (tid == 0) count = 0;
            __syncthreads();
            for (int i = tid; i < n; i += T) {
                const unsigned long long k = rank_key(x[i], i);
                if (k >= bound) {
                    const int at = atomicAdd(&count, 1);
                    if (at < 2 * T) list[2 * T + at] = k;
                }
            }
            __syncthreads();
            int got = count;
            unsigned long long* cand = list + 2 * T;
            if (got > 2 * T) {
                // more than the list holds (likely tokens crowded onto few threads): their best two
                cand = list;
                got = 2 * T;
            } else {
                int size = 2;
                while (size < got) size *= 2;
                for (int i = got + tid; i < size; i += T) cand[i] = 0;
                sort_desc(cand, size);
            }
            if (tid == 0) {
                int keep = min(want, got);
                if (c.top_p < 1.0f) {
                    double all = 0.0;
                    for (int i = 0; i < keep; ++i) all += expf(key_score(cand[i]) - best);
                    float sum = 0.0f;
                    for (int i = 0; i < keep; ++i) {
                        sum += (float)(expf(key_score(cand[i]) - best) / all);
                        if (sum >= c.top_p) keep = i + 1;
                    }
                }
                while (keep > 1 && key_score(cand[keep - 1]) < low) --keep;
                count = keep;
            }
            __syncthreads();
            for (int i = tid; i < count; i += T) offer(key_score(cand[i]), key_token(cand[i]));
        }
        __syncthreads();
        if (tid == 0) top = 0;
        __syncthreads();
        atomicMax(&top, mine);
        __syncthreads();
    }
    if (tid == 0) out[blockIdx.x] = key_token(top);
}

// Advances the device-side position counter after a decode step (kept on the device so one
// captured CUDA graph can be replayed for every token).
extern "C" __global__ void inc_pos(int* __restrict__ posp) { *posp += 1; }

// Batched ternary matmul for prompt prefill on tensor cores: y[t][r] = row r . x[t], t < nt <= 16.
// Weights are dequantized once per tile into exact f16 (f16 scale times -1/0/+1); activations are
// rounded to f16, products accumulate in f32. Block = 4 warps, each owns 16 weight rows. The
// multi-token idea follows the PrismML llama.cpp fork's mmvq-pq2_0.cuh (MIT).
extern "C" __global__ void q2_matmul(const unsigned char* __restrict__ W, const float* __restrict__ x,
                                     float* __restrict__ y, int rows, int cols, int nt) {
    constexpr int LD = 72;
    __shared__ __align__(32) __half xs[16 * LD];
    __shared__ __align__(32) __half ws[4][16 * LD];
    __shared__ __align__(32) float cs[4][256];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + warp) * 16;
    const int nb = cols >> 6;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);
    for (int b = 0; b < nb; ++b) {
        __syncthreads();
        for (int i = threadIdx.x; i < 16 * 64; i += 128) {
            const int t = i >> 6, k = i & 63;
            xs[t * LD + k] = __float2half(t < nt ? x[(size_t)t * cols + b * 64 + k] : 0.0f);
        }
        {
            const int r = lane >> 1, hf = lane & 1, gr = row0 + r;
            __half* dst = &ws[warp][r * LD + hf * 32];
            if (gr < rows) {
                const unsigned short* p = (const unsigned short*)(W + ((size_t)gr * nb + b) * 18);
                const float d = __half2float(__ushort_as_half(p[0]));
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const unsigned int v = p[1 + hf * 4 + w];
                    #pragma unroll
                    for (int e = 0; e < 8; ++e)
                        dst[w * 8 + e] = __float2half(d * (float)((int)((v >> (2 * e)) & 3) - 1));
                }
            } else {
                for (int e = 0; e < 32; ++e) dst[e] = __float2half(0.0f);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
            wmma::load_matrix_sync(fa, &ws[warp][ks * 16], LD);
            wmma::load_matrix_sync(fb, &xs[ks * 16], LD);
            wmma::mma_sync(acc, fa, fb, acc);
        }
    }
    wmma::store_matrix_sync(cs[warp], acc, 16, wmma::mem_col_major);
    __syncwarp();
    for (int idx = lane; idx < 256; idx += 32) {
        const int r = idx & 15, t = idx >> 4;
        if (t < nt && row0 + r < rows) y[(size_t)t * rows + row0 + r] = cs[warp][idx];
    }
}

// y[t][r] = row r of a packed Q4_0 matrix (32 values per 18 bytes: f16 scale, 16 bytes of nibbles,
// low nibble = value j, high nibble = value j+16, both minus 8) . x[t], for t < n <= 16. One warp
// per row (8 lanes per block, 4 blocks at a time), so the weights are read once for all n tokens
// and the activations are read in coalesced pairs. Used by the MTP block.
extern "C" __global__ void q4_matmul(const unsigned char* __restrict__ W, const float* __restrict__ x,
                                     float* __restrict__ y, int rows, int cols, int n) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * (blockDim.x >> 5) + warp;
    if (r >= rows) return;
    const int nb = cols >> 5;
    const unsigned short* row = (const unsigned short*)(W + (size_t)r * nb * 18);
    const int sub = lane >> 3, w = lane & 7;
    float acc[16];
    #pragma unroll
    for (int t = 0; t < 16; t++) acc[t] = 0.0f;
    for (int b = sub; b < nb; b += 4) {
        const unsigned short* p = row + (size_t)b * 9;
        const float d = __half2float(__ushort_as_half(p[0]));
        const unsigned int u = p[1 + w];
        const float v0 = (float)((int)(u & 15) - 8), v1 = (float)((int)((u >> 8) & 15) - 8);
        const float v2 = (float)((int)((u >> 4) & 15) - 8), v3 = (float)((int)((u >> 12) & 15) - 8);
        #pragma unroll
        for (int t = 0; t < 16; t++) {
            if (t < n) {
                const float* xs = x + (size_t)t * cols + b * 32;
                const float2 a = *(const float2*)(xs + 2 * w);
                const float2 c = *(const float2*)(xs + 16 + 2 * w);
                acc[t] += d * (v0 * a.x + v1 * a.y + v2 * c.x + v3 * c.y);
            }
        }
    }
    for (int t = 0; t < n; t++) {
        const float v = warp_sum(acc[t]);
        if (lane == 0) y[(size_t)t * rows + r] = v;
    }
}

#define ROWS_PER_WARP 2
// q2_matvec for up to 4 tokens at once, ROWS_PER_WARP rows per warp: each activation load feeds four rows and
// each weight word feeds every token, so the pass stays memory-bound (verify pass of speculative
// decoding). y[t][r] = row r . x[t].
extern "C" __global__ void q2_matvec_n(const unsigned char* __restrict__ W, const float* __restrict__ x,
                                       float* __restrict__ y, int rows, int cols, int n) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r0 = (blockIdx.x * (blockDim.x >> 5) + warp) * ROWS_PER_WARP;
    if (r0 >= rows) return;
    const int nb = cols >> 6;
    const int sub = lane >> 3, w = lane & 7;
    float acc[ROWS_PER_WARP][4];
    #pragma unroll
    for (int i = 0; i < ROWS_PER_WARP; i++)
        #pragma unroll
        for (int t = 0; t < 4; t++) acc[i][t] = 0.0f;
    for (int b = sub; b < nb; b += 4) {
        float4 xa[4], xe[4];
        #pragma unroll
        for (int t = 0; t < 4; t++) {
            if (t < n) {
                const float4* xv = (const float4*)(x + (size_t)t * cols + b * 64 + w * 8);
                xa[t] = xv[0];
                xe[t] = xv[1];
            }
        }
        #pragma unroll
        for (int i = 0; i < ROWS_PER_WARP; i++) {
            if (r0 + i < rows) {
                const unsigned short* p = (const unsigned short*)(W + (size_t)(r0 + i) * nb * 18) + (size_t)b * 9;
                const float d = __half2float(__ushort_as_half(p[0]));
                const unsigned int v = p[1 + w];
                float c[8];
                #pragma unroll
                for (int j = 0; j < 8; j++) c[j] = (float)((int)((v >> (2 * j)) & 3) - 1);
                #pragma unroll
                for (int t = 0; t < 4; t++) {
                    if (t < n)
                        acc[i][t] += d * (xa[t].x * c[0] + xa[t].y * c[1] + xa[t].z * c[2] + xa[t].w * c[3] +
                                          xe[t].x * c[4] + xe[t].y * c[5] + xe[t].z * c[6] + xe[t].w * c[7]);
                }
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < ROWS_PER_WARP; i++)
        #pragma unroll
        for (int t = 0; t < 4; t++) {
            const float s = warp_sum(acc[i][t]);
            if (lane == 0 && t < n && r0 + i < rows) y[(size_t)t * rows + r0 + i] = s;
        }
}

// Quantizes activations to int8, one scale per 64 values (the Q2_0 block): qx = round(x / s),
// sx = s, sq = sum of qx. grid (cols/64, n), block 64. `swap` writes the order tern_dp4a reads: of
// the 32 4-value words of every 128 values, word 4s + q moves to place 8q + s, so a lane finds its
// eight words side by side and a warp reads one cache line.
extern "C" __global__ void quant_act(const float* __restrict__ x, signed char* __restrict__ qx,
                                     float* __restrict__ sx, int* __restrict__ sq, int cols,
                                     int swap) {
    __shared__ float amax[2];
    __shared__ int qsum[2];
    const int t = blockIdx.y, b = blockIdx.x, i = threadIdx.x;
    const int nb = cols >> 6;
    const float v = x[(size_t)t * cols + b * 64 + i];
    float a = fabsf(v);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    if ((i & 31) == 0) amax[i >> 5] = a;
    __syncthreads();
    const float m = fmaxf(amax[0], amax[1]);
    const float scale = m > 0.0f ? m / 127.0f : 1.0f;
    int q = __float2int_rn(v / scale);
    int at = b * 64 + i;
    if (swap) at = (at & ~127) | (((at >> 2) & 3) << 5) | (((at >> 4) & 7) << 2) | (at & 3);
    qx[(size_t)t * cols + at] = (signed char)q;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
    if ((i & 31) == 0) qsum[i >> 5] = q;
    __syncthreads();
    if (i == 0) {
        sx[t * nb + b] = scale;
        sq[t * nb + b] = qsum[0] + qsum[1];
    }
}

// Spreads the four 2-bit codes of a byte into the four bytes of an int (codes 0..2).
__device__ __forceinline__ int spread2(unsigned int u8) {
    return (int)((u8 | (u8 << 6) | (u8 << 12) | (u8 << 18)) & 0x03030303u);
}

// q2_matvec on int8 activations (see quant_act) for up to 4 tokens: dp4a does four weight x
// activation products per instruction, so the pass stays memory-bound. The Q2_0 value is code-1,
// so each block contributes d * sx * (dot(code, qx) - sum(qx)).
extern "C" __global__ void q2_dp4a_n(const unsigned char* __restrict__ W, const signed char* __restrict__ qx,
                                     const float* __restrict__ sx, const int* __restrict__ sq,
                                     float* __restrict__ y, int rows, int cols, int n) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * (blockDim.x >> 5) + warp;
    if (r >= rows) return;
    const int nb = cols >> 6;
    const unsigned short* row = (const unsigned short*)(W + (size_t)r * nb * 18);
    const int sub = lane >> 3, w = lane & 7;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = sub; b < nb; b += 4) {
        const unsigned short* p = row + (size_t)b * 9;
        const float d = __half2float(__ushort_as_half(p[0]));
        const unsigned int v = p[1 + w];
        const int lo = spread2(v & 0xFF), hi = spread2(v >> 8);
        #pragma unroll
        for (int t = 0; t < 4; t++) {
            if (t < n) {
                const int2 xq = *(const int2*)(qx + (size_t)t * cols + b * 64 + w * 8);
                int dot = __dp4a(lo, xq.x, 0);
                dot = __dp4a(hi, xq.y, dot);
                if (w == 0) dot -= sq[t * nb + b];
                acc[t] += d * sx[t * nb + b] * (float)dot;
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < 4; t++) {
        const float s = warp_sum(acc[t]);
        if (lane == 0 && t < n) y[(size_t)t * rows + r] = s;
    }
}

// q2_dp4a_n for the repacked layout: codes are aligned 16-byte groups (one 64-weight block each) and
// scales sit in their own array, so every lane loads a whole block with one 128-bit read.
extern "C" __global__ void q2r_dp4a_n(const uint4* __restrict__ codes, const unsigned short* __restrict__ scales,
                                      const signed char* __restrict__ qx, const float* __restrict__ sx,
                                      const int* __restrict__ sq, float* __restrict__ y,
                                      int rows, int cols, int n) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * (blockDim.x >> 5) + warp;
    if (r >= rows) return;
    const int nb = cols >> 6;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = lane; b < nb; b += 32) {
        const uint4 c = codes[(size_t)r * nb + b];
        const float d = __half2float(__ushort_as_half(scales[(size_t)r * nb + b]));
        const unsigned int cw[4] = {c.x, c.y, c.z, c.w};
        int sp[16];
        #pragma unroll
        for (int q = 0; q < 4; q++)
            #pragma unroll
            for (int m = 0; m < 4; m++) sp[4 * q + m] = spread2((cw[q] >> (8 * m)) & 0xFF);
        #pragma unroll
        for (int t = 0; t < 4; t++) {
            if (t < n) {
                const int4* xv = (const int4*)(qx + (size_t)t * cols + (size_t)b * 64);
                int dot = 0;
                #pragma unroll
                for (int q = 0; q < 4; q++) {
                    const int4 xx = xv[q];
                    dot = __dp4a(sp[4 * q + 0], xx.x, dot);
                    dot = __dp4a(sp[4 * q + 1], xx.y, dot);
                    dot = __dp4a(sp[4 * q + 2], xx.z, dot);
                    dot = __dp4a(sp[4 * q + 3], xx.w, dot);
                }
                acc[t] += d * sx[t * nb + b] * (float)(dot - sq[t * nb + b]);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < 4; t++) {
        const float s = warp_sum(acc[t]);
        if (lane == 0 && t < n) y[(size_t)t * rows + r] = s;
    }
}

// q2_matmul for the repacked layout (16-byte aligned code groups, scales in their own array).
extern "C" __global__ void q2r_matmul(const unsigned char* __restrict__ W, const unsigned short* __restrict__ S, const float* __restrict__ x,
                                     float* __restrict__ y, int rows, int cols, int nt) {
    // nt <= 64 tokens in tiles of 16: one dequantized weight tile feeds every token tile, so the
    // dequantization and the weight reads are paid once per 64 tokens instead of once per 16.
    constexpr int LD = 72, NT = 4;
    __shared__ __align__(32) __half xs[NT * 16 * LD];
    __shared__ __align__(32) __half ws[4][16 * LD];
    __shared__ __align__(32) float cs[4][256];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + warp) * 16;
    const int nb = cols >> 6;
    const int ntile = ((nt + 15) >> 4) * 16;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[NT];
    #pragma unroll
    for (int j = 0; j < NT; j++) wmma::fill_fragment(acc[j], 0.0f);
    for (int b = 0; b < nb; ++b) {
        __syncthreads();
        for (int i = threadIdx.x; i < ntile * 64; i += 128) {
            const int t = i >> 6, k = i & 63;
            xs[t * LD + k] = __float2half(t < nt ? x[(size_t)t * cols + b * 64 + k] : 0.0f);
        }
        {
            const int r = lane >> 1, hf = lane & 1, gr = row0 + r;
            __half* dst = &ws[warp][r * LD + hf * 32];
            if (gr < rows) {
                const unsigned short* p = (const unsigned short*)(W + ((size_t)gr * nb + b) * 16);
                const float d = __half2float(__ushort_as_half(S[(size_t)gr * nb + b]));
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const unsigned int v = p[hf * 4 + w];
                    #pragma unroll
                    for (int e = 0; e < 8; ++e)
                        dst[w * 8 + e] = __float2half(d * (float)((int)((v >> (2 * e)) & 3) - 1));
                }
            } else {
                for (int e = 0; e < 32; ++e) dst[e] = __float2half(0.0f);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::load_matrix_sync(fa, &ws[warp][ks * 16], LD);
            #pragma unroll
            for (int j = 0; j < NT; j++) {
                if (j * 16 < nt) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                    wmma::load_matrix_sync(fb, &xs[j * 16 * LD + ks * 16], LD);
                    wmma::mma_sync(acc[j], fa, fb, acc[j]);
                }
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < NT; j++) {
        if (j * 16 < nt) {
            wmma::store_matrix_sync(cs[warp], acc[j], 16, wmma::mem_col_major);
            __syncwarp();
            for (int idx = lane; idx < 256; idx += 32) {
                const int r = idx & 15, t = j * 16 + (idx >> 4);
                if (t < nt && row0 + r < rows) y[(size_t)t * rows + row0 + r] = cs[warp][idx];
            }
            __syncwarp();
        }
    }
}

// Same as q2r_dp4a_n with R weight rows per warp: each activation load feeds all R rows, so the
// cache traffic per weight block drops by R (the single-row kernel is L1-bound for 3 to 4 rows).
template <int R>
__device__ __forceinline__ void q2r_dp4a_rows(const uint4* __restrict__ codes, const unsigned short* __restrict__ scales,
                                              const signed char* __restrict__ qx, const float* __restrict__ sx,
                                              const int* __restrict__ sq, float* __restrict__ y,
                                              int rows, int cols, int n) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r0 = (blockIdx.x * (blockDim.x >> 5) + warp) * R;
    if (r0 >= rows) return;
    const int nb = cols >> 6;
    float acc[R][4];
    #pragma unroll
    for (int j = 0; j < R; j++)
        #pragma unroll
        for (int t = 0; t < 4; t++) acc[j][t] = 0.0f;
    for (int b = lane; b < nb; b += 32) {
        int sp[R][16];
        float d[R];
        #pragma unroll
        for (int j = 0; j < R; j++) {
            const int r = min(r0 + j, rows - 1);
            const uint4 c = codes[(size_t)r * nb + b];
            d[j] = __half2float(__ushort_as_half(scales[(size_t)r * nb + b]));
            const unsigned int cw[4] = {c.x, c.y, c.z, c.w};
            #pragma unroll
            for (int q = 0; q < 4; q++)
                #pragma unroll
                for (int m = 0; m < 4; m++) sp[j][4 * q + m] = spread2((cw[q] >> (8 * m)) & 0xFF);
        }
        #pragma unroll
        for (int t = 0; t < 4; t++) {
            if (t < n) {
                const int4* xv = (const int4*)(qx + (size_t)t * cols + (size_t)b * 64);
                int dot[R];
                #pragma unroll
                for (int j = 0; j < R; j++) dot[j] = 0;
                #pragma unroll
                for (int q = 0; q < 4; q++) {
                    const int4 xx = xv[q];
                    #pragma unroll
                    for (int j = 0; j < R; j++) {
                        dot[j] = __dp4a(sp[j][4 * q + 0], xx.x, dot[j]);
                        dot[j] = __dp4a(sp[j][4 * q + 1], xx.y, dot[j]);
                        dot[j] = __dp4a(sp[j][4 * q + 2], xx.z, dot[j]);
                        dot[j] = __dp4a(sp[j][4 * q + 3], xx.w, dot[j]);
                    }
                }
                const float sc = sx[t * nb + b];
                const int sqt = sq[t * nb + b];
                #pragma unroll
                for (int j = 0; j < R; j++) acc[j][t] += d[j] * sc * (float)(dot[j] - sqt);
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < R; j++)
        #pragma unroll
        for (int t = 0; t < 4; t++) {
            const float s = warp_sum(acc[j][t]);
            if (lane == 0 && t < n && r0 + j < rows) y[(size_t)t * rows + r0 + j] = s;
        }
}

extern "C" __global__ void q2r_dp4a_n2(const uint4* __restrict__ codes, const unsigned short* __restrict__ scales,
                                       const signed char* __restrict__ qx, const float* __restrict__ sx,
                                       const int* __restrict__ sq, float* __restrict__ y,
                                       int rows, int cols, int n) {
    q2r_dp4a_rows<2>(codes, scales, qx, sx, sq, y, rows, cols, n);
}

extern "C" __global__ void q2r_dp4a_n4(const uint4* __restrict__ codes, const unsigned short* __restrict__ scales,
                                       const signed char* __restrict__ qx, const float* __restrict__ sx,
                                       const int* __restrict__ sq, float* __restrict__ y,
                                       int rows, int cols, int n) {
    q2r_dp4a_rows<4>(codes, scales, qx, sx, sq, y, rows, cols, n);
}

// ---- Prefill chunk kernels (n tokens per launch; same arithmetic order as the per-token kernels) ----

// ssm_conv for n consecutive tokens: one thread per channel walks the tokens in order.
extern "C" __global__ void ssm_conv_n(const float* __restrict__ qkv, float* __restrict__ state,
                                      const float* __restrict__ conv_w, float* __restrict__ out,
                                      int channels, int ks, int n) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= channels) return;
    for (int t = 0; t < n; ++t) {
        const float* in = qkv + (size_t)t * channels;
        float acc = conv_w[ch * ks + ks - 1] * in[ch];
        for (int k = 0; k < ks - 1; ++k) acc += conv_w[ch * ks + k] * state[k * channels + ch];
        out[(size_t)t * channels + ch] = silu_f(acc);
        for (int k = 0; k < ks - 2; ++k) state[k * channels + ch] = state[(k + 1) * channels + ch];
        state[(ks - 2) * channels + ch] = in[ch];
    }
}

// l2_norm_rows for n tokens: grid (rows, n), token t starts at x + t * stride.
extern "C" __global__ void l2_norm_n(float* __restrict__ x, int dim, float eps, int stride) {
    __shared__ float red[32];
    float* v = x + (size_t)blockIdx.y * stride + (size_t)blockIdx.x * dim;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) ss += v[i] * v[i];
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.0f;
        t = warp_sum(t);
        if (threadIdx.x == 0) red[0] = t;
    }
    __syncthreads();
    const float inv = 1.0f / fmaxf(sqrtf(red[0]), eps);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) v[i] *= inv;
}

// Sums of eight values over the warp in 9 shuffles instead of 40 (these were the limit of
// delta_chunk): each step swaps the half the partner lane keeps. Lane l gets the sum of a[l >> 2].
__device__ __forceinline__ float warp_sum8(const float* a, int lane) {
    const bool u4 = lane & 16, u3 = lane & 8, u2 = lane & 4;
    float w[4], x[2];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        w[i] = (u4 ? a[i + 4] : a[i]) + __shfl_xor_sync(0xffffffffu, u4 ? a[i] : a[i + 4], 16);
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        x[i] = (u3 ? w[i + 2] : w[i]) + __shfl_xor_sync(0xffffffffu, u3 ? w[i] : w[i + 2], 8);
    float y = (u2 ? x[1] : x[0]) + __shfl_xor_sync(0xffffffffu, u2 ? x[0] : x[1], 4);
    y += __shfl_xor_sync(0xffffffffu, y, 2);
    y += __shfl_xor_sync(0xffffffffu, y, 1);
    return y;
}

// delta_step for n tokens with the head state held in registers (kd == vd == 128): the state is
// read once and written once instead of once per token.
#define DW 16          // warps per head (block of 512 threads)
#define DR (128 / DW)  // state rows per warp
extern "C" __global__ void delta_chunk(const float* __restrict__ conv_out, const float* __restrict__ alpha,
                                       const float* __restrict__ beta, const float* __restrict__ dt_bias,
                                       const float* __restrict__ a, const float* __restrict__ z,
                                       const float* __restrict__ norm_w, float* __restrict__ state,
                                       float* __restrict__ grouped, int k_groups, int vh, int kd, int vd,
                                       float eps, int n, int channels, int inner, int store) {
    __shared__ float red[2][DW];
    const int hd = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int kh = hd % k_groups;
    float* Sg = state + (size_t)hd * vd * kd;
    float4 S[DR];
    #pragma unroll
    for (int i = 0; i < DR; i++) S[i] = *(float4*)(Sg + (size_t)(warp + DW * i) * kd + lane * 4);
    const int rep = vh / k_groups;
    const int r = hd / k_groups, kk = hd % k_groups;
    // this lane works out row `mine`, then every lane gets every row's step
    const int mine = warp + DW * (lane >> 2);
    const bool own = (lane & 3) == 0;
    const float scale = rsqrtf((float)kd), bias = dt_bias[hd], ah = a[hd], nw = norm_w[mine];
    float4 kv4, qv4;
    float al, be, vv, zv;
    // The inputs of token t + 1 are read before token t is worked out, so nobody waits for them.
    auto fetch = [&](int t) {
        const float* cb = conv_out + (size_t)t * channels;
        qv4 = *(const float4*)(cb + kh * kd + lane * 4);
        kv4 = *(const float4*)(cb + (k_groups + kh) * kd + lane * 4);
        vv = cb[2 * k_groups * kd + hd * vd + mine];
        al = alpha[(size_t)t * vh + hd];
        be = beta[(size_t)t * vh + hd];
        zv = z[(size_t)t * inner + hd * vd + mine];
    };
    fetch(0);
    for (int t = 0; t < n; ++t) {
        const float4 k4 = kv4, q4 = qv4;
        const float sp_in = al + bias, bt = be, v = vv, zt = zv;
        if (t + 1 < n) fetch(t + 1);
        const float sp = sp_in > 20.0f ? sp_in : log1pf(expf(sp_in));
        const float g = expf(sp * ah);
        float part[DR];
        #pragma unroll
        for (int i = 0; i < DR; i++) {
            float4& s4 = S[i];
            s4.x *= g; s4.y *= g; s4.z *= g; s4.w *= g;
            part[i] = s4.x * k4.x + s4.y * k4.y + s4.z * k4.z + s4.w * k4.w;
        }
        const float step = (v - warp_sum8(part, lane)) * sigmoid_f(bt);
        #pragma unroll
        for (int i = 0; i < DR; i++) {
            float4& s4 = S[i];
            const float d = __shfl_sync(0xffffffffu, step, 4 * i);
            s4.x += k4.x * d; s4.y += k4.y * d; s4.z += k4.z * d; s4.w += k4.w * d;
            part[i] = s4.x * q4.x + s4.y * q4.y + s4.z * q4.z + s4.w * q4.w;
        }
        const float o = warp_sum8(part, lane) * scale;
        const float ss = warp_sum(own ? o * o : 0.0f);
        // two sets of sums, used in turn: one barrier per token is enough
        if (lane == 0) red[t & 1][warp] = ss;
        __syncthreads();
        if (own) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < DW; w++) tot += red[t & 1][w];
            const float inv = rsqrtf(tot / (float)vd + eps);
            grouped[(size_t)t * inner + (size_t)(kk * rep + r) * vd + mine] = silu_f(zt) * (o * inv * nw);
        }
    }
    // a verify pass leaves the state alone: delta_commit replays the tokens that are kept
    if (!store) return;
    #pragma unroll
    for (int i = 0; i < DR; i++) *(float4*)(Sg + (size_t)(warp + DW * i) * kd + lane * 4) = S[i];
}

// The state update of delta_chunk alone, for the first `n` tokens of a verify pass.
extern "C" __global__ void delta_commit(const float* __restrict__ conv_out, const float* __restrict__ alpha,
                                        const float* __restrict__ beta, const float* __restrict__ dt_bias,
                                        const float* __restrict__ a, float* __restrict__ state, int k_groups,
                                        int vh, int kd, int vd, int n, int channels) {
    const int hd = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float* Sg = state + (size_t)hd * vd * kd;
    float4 kv[4];
    float g[4], b[4];
    #pragma unroll
    for (int t = 0; t < 4; t++) {
        if (t < n) {
            const float* k = conv_out + (size_t)t * channels + k_groups * kd + (hd % k_groups) * kd;
            kv[t] = *(const float4*)(k + lane * 4);
            const float sp_in = alpha[(size_t)t * vh + hd] + dt_bias[hd];
            g[t] = expf((sp_in > 20.0f ? sp_in : log1pf(expf(sp_in))) * a[hd]);
            b[t] = sigmoid_f(beta[(size_t)t * vh + hd]);
        }
    }
    for (int j = warp; j < vd; j += 4) {
        float4 s4 = *(float4*)(Sg + (size_t)j * kd + lane * 4);
        #pragma unroll
        for (int t = 0; t < 4; t++) {
            if (t < n) {
                const float4 kv4 = kv[t];
                const float v = conv_out[(size_t)t * channels + 2 * k_groups * kd + hd * vd + j];
                s4.x *= g[t]; s4.y *= g[t]; s4.z *= g[t]; s4.w *= g[t];
                const float sk = warp_sum(s4.x * kv4.x + s4.y * kv4.y + s4.z * kv4.z + s4.w * kv4.w);
                const float d = (v - sk) * b[t];
                s4.x += kv4.x * d; s4.y += kv4.y * d; s4.z += kv4.z * d; s4.w += kv4.w * d;
            }
        }
        *(float4*)(Sg + (size_t)j * kd + lane * 4) = s4;
    }
}

// f32_matvec for the tokens of a prompt chunk: grid.y splits them into groups of 8 so a small matrix
// still fills the GPU.
extern "C" __global__ void f32_matmul_n(const float* __restrict__ W, const float* __restrict__ x,
                                        float* __restrict__ y, int rows, int cols, int n) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * (blockDim.x >> 5) + warp;
    if (r >= rows) return;
    const int t0 = blockIdx.y * 8;
    float acc[8];
    #pragma unroll
    for (int t = 0; t < 8; t++) acc[t] = 0.0f;
    // four values per lane and load (cols is a multiple of 4)
    for (int i = lane * 4; i < cols; i += 128) {
        const float4 w = *(const float4*)(W + (size_t)r * cols + i);
        #pragma unroll
        for (int t = 0; t < 8; t++)
            if (t0 + t < n) {
                const float4 v = *(const float4*)(x + (size_t)(t0 + t) * cols + i);
                acc[t] += w.x * v.x + w.y * v.y + w.z * v.z + w.w * v.w;
            }
    }
    #pragma unroll
    for (int t = 0; t < 8; t++) {
        const float s = warp_sum(acc[t]);
        if (lane == 0 && t0 + t < n) y[(size_t)(t0 + t) * rows + r] = s;
    }
}

// Prefill matmul on int8 tensor cores (mma.sync m16n8k32), for 5..64 tokens. Weights are the ternary
// values code-1 expanded from the 2-bit codes straight into the A fragments; activations are the
// int8 values of quant_act. Each 64-column block is accumulated exactly in int32 and then scaled by
// scale[row] * sx[token, block] in f32. Block = 4 warps x 16 rows; each warp covers every token tile.
__device__ __forceinline__ int expand4(unsigned int w, int sh) {
    const unsigned int u8 = (w >> sh) & 0xFFu;
    return (int)__vsub4(spread2(u8), 0x01010101u);
}
extern "C" __global__ void q2r_imma(const uint4* __restrict__ codes, const unsigned short* __restrict__ scales,
                                    const signed char* __restrict__ qx, const float* __restrict__ sx,
                                    float* __restrict__ y, int rows, int cols, int nt) {
    __shared__ __align__(16) signed char qs[64 * 80];
    __shared__ float ss[64];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nb = cols >> 6;
    const int ra = (blockIdx.x * 4 + warp) * 16 + (lane >> 2), rb = ra + 8;
    const int sh = 8 * (lane & 3);
    float acc[8][4];
    #pragma unroll
    for (int j = 0; j < 8; j++)
        #pragma unroll
        for (int e = 0; e < 4; e++) acc[j][e] = 0.0f;
    for (int b = 0; b < nb; ++b) {
        __syncthreads();
        for (int i = threadIdx.x; i < 64 * 4; i += 128) {
            const int t = i >> 2, part = i & 3;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (t < nt) v = *(const uint4*)(qx + (size_t)t * cols + b * 64 + part * 16);
            *(uint4*)(qs + t * 80 + part * 16) = v;
        }
        if (threadIdx.x < 64) ss[threadIdx.x] = threadIdx.x < nt ? sx[threadIdx.x * nb + b] : 0.0f;
        __syncthreads();
        const uint4 ca = ra < rows ? codes[(size_t)ra * nb + b] : make_uint4(0, 0, 0, 0);
        const uint4 cb = rb < rows ? codes[(size_t)rb * nb + b] : make_uint4(0, 0, 0, 0);
        const float da = ra < rows ? __half2float(__ushort_as_half(scales[(size_t)ra * nb + b])) : 0.0f;
        const float db = rb < rows ? __half2float(__ushort_as_half(scales[(size_t)rb * nb + b])) : 0.0f;
        int ci[8][4];
        #pragma unroll
        for (int j = 0; j < 8; j++)
            #pragma unroll
            for (int e = 0; e < 4; e++) ci[j][e] = 0;
        #pragma unroll
        for (int ks = 0; ks < 2; ks++) {
            const unsigned int wa0 = ks == 0 ? ca.x : ca.z, wa1 = ks == 0 ? ca.y : ca.w;
            const unsigned int wb0 = ks == 0 ? cb.x : cb.z, wb1 = ks == 0 ? cb.y : cb.w;
            const int a0 = expand4(wa0, sh), a1 = expand4(wb0, sh);
            const int a2 = expand4(wa1, sh), a3 = expand4(wb1, sh);
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                if (j * 8 < nt) {
                    const signed char* bp = qs + (j * 8 + (lane >> 2)) * 80 + ks * 32 + (lane & 3) * 4;
                    const int b0 = *(const int*)bp, b1 = *(const int*)(bp + 16);
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+r"(ci[j][0]), "+r"(ci[j][1]), "+r"(ci[j][2]), "+r"(ci[j][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }
        }
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            if (j * 8 < nt) {
                const float s0 = ss[j * 8 + (lane & 3) * 2], s1 = ss[j * 8 + (lane & 3) * 2 + 1];
                acc[j][0] += da * s0 * (float)ci[j][0];
                acc[j][1] += da * s1 * (float)ci[j][1];
                acc[j][2] += db * s0 * (float)ci[j][2];
                acc[j][3] += db * s1 * (float)ci[j][3];
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        const int t0 = j * 8 + (lane & 3) * 2;
        if (t0 < nt && ra < rows) y[(size_t)t0 * rows + ra] = acc[j][0];
        if (t0 + 1 < nt && ra < rows) y[(size_t)(t0 + 1) * rows + ra] = acc[j][1];
        if (t0 < nt && rb < rows) y[(size_t)t0 * rows + rb] = acc[j][2];
        if (t0 + 1 < nt && rb < rows) y[(size_t)(t0 + 1) * rows + rb] = acc[j][3];
    }
}

// ---------------------------------------------------------------------------------------------
// q2r_mmq: prefill matmul in the structure of llama.cpp's MMQ (shared-memory tiles of weights and
// activations, int8 mma, per-block int32 sums scaled in f32, tiled write-back).
//
// Derived from llama.cpp (MIT, Copyright The ggml authors), ggml/src/ggml-cuda/mmq.cuh
// (mul_mat_q_process_tile), mmq-load-tiles.cuh (ggml_cuda_mmq_load_tiles_q2_0: crumbs expanded to
// int8 values in the x tile with a padded row stride) and mmq-vec-dot.cuh
// (ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma: A fragments from the x tile, B from the y tile, int sums
// times dA * dB). Derived, not clean-room; see docs/third-party.md.
//
// Permission notice of the upstream project (MIT licence): Permission is hereby granted, free of
// charge, to any person obtaining a copy of this software and associated documentation files (the
// "Software"), to deal in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software,
// and to permit persons to whom the Software is furnished to do so, subject to the following
// conditions: the above copyright notice and this permission notice shall be included in all copies
// or substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF
// ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. See LICENSES/llama.cpp-MIT.txt.
//
// Our layout, not theirs: one 64-column block per iteration (our scale granularity), weights are the
// repacked codes (code-1 expanded to int8 in the x tile), activations the int8 of quant_act with one
// scale per 64 values. Tile = MMQ_Y weight rows x MMQ_X tokens; blockIdx.y walks token tiles, so
// n > 64 only needs a larger grid.y. Results match q2r_imma (same int32 sums, same f32 scaling).
#define MMQ_Y 128
#define MMQ_X 64
#define MMQ_THREADS 256
#define MMQ_STRIDE 80  // bytes per tile row: 64 values + 16 padding, so fragment loads hit distinct banks

extern "C" __global__ void __launch_bounds__(MMQ_THREADS)
q2r_mmq(const unsigned int* __restrict__ codes, const unsigned short* __restrict__ scales,
        const signed char* __restrict__ qx, const float* __restrict__ sx,
        float* __restrict__ y, int rows, int cols, int nt) {
    __shared__ __align__(16) signed char xs[MMQ_Y * MMQ_STRIDE];
    __shared__ __align__(16) signed char ys[MMQ_X * MMQ_STRIDE];
    __shared__ float xd[MMQ_Y];
    __shared__ float yd[MMQ_X];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nb = cols >> 6;
    const int row0 = blockIdx.x * MMQ_Y, t0 = blockIdx.y * MMQ_X;
    const int ntl = min(nt - t0, MMQ_X);  // tokens in this tile
    const int la = warp * 16 + (lane >> 2), lb = la + 8;  // tile rows of this lane's fragments
    float acc[8][4];
    #pragma unroll
    for (int j = 0; j < 8; j++)
        #pragma unroll
        for (int e = 0; e < 4; e++) acc[j][e] = 0.0f;
    for (int b = 0; b < nb; ++b) {
        __syncthreads();
        // x tile: one thread per (row, code word); 16 crumbs -> 16 int8 values (code - 1)
        for (int i = threadIdx.x; i < MMQ_Y * 4; i += MMQ_THREADS) {
            const int r = i >> 2, w = i & 3;
            const unsigned int cw = row0 + r < rows ? codes[((size_t)(row0 + r) * nb + b) * 4 + w] : 0u;
            *(uint4*)(xs + r * MMQ_STRIDE + w * 16) =
                make_uint4(expand4(cw, 0), expand4(cw, 8), expand4(cw, 16), expand4(cw, 24));
        }
        if (threadIdx.x < MMQ_Y)
            xd[threadIdx.x] = row0 + threadIdx.x < rows
                ? __half2float(__ushort_as_half(scales[(size_t)(row0 + threadIdx.x) * nb + b])) : 0.0f;
        // y tile
        for (int i = threadIdx.x; i < MMQ_X * 4; i += MMQ_THREADS) {
            const int t = i >> 2, part = i & 3;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (t < ntl) v = *(const uint4*)(qx + (size_t)(t0 + t) * cols + b * 64 + part * 16);
            *(uint4*)(ys + t * MMQ_STRIDE + part * 16) = v;
        }
        if (threadIdx.x < MMQ_X) yd[threadIdx.x] = threadIdx.x < ntl ? sx[(size_t)(t0 + threadIdx.x) * nb + b] : 0.0f;
        __syncthreads();
        int ci[8][4];
        #pragma unroll
        for (int j = 0; j < 8; j++)
            #pragma unroll
            for (int e = 0; e < 4; e++) ci[j][e] = 0;
        #pragma unroll
        for (int ks = 0; ks < 2; ks++) {
            const int kb = ks * 32 + (lane & 3) * 4;
            const int a0 = *(const int*)(xs + la * MMQ_STRIDE + kb), a1 = *(const int*)(xs + lb * MMQ_STRIDE + kb);
            const int a2 = *(const int*)(xs + la * MMQ_STRIDE + kb + 16), a3 = *(const int*)(xs + lb * MMQ_STRIDE + kb + 16);
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                if (j * 8 < ntl) {
                    const signed char* bp = ys + (j * 8 + (lane >> 2)) * MMQ_STRIDE + kb;
                    const int b0 = *(const int*)bp, b1 = *(const int*)(bp + 16);
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+r"(ci[j][0]), "+r"(ci[j][1]), "+r"(ci[j][2]), "+r"(ci[j][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }
        }
        const float da = xd[la], db = xd[lb];
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            if (j * 8 < ntl) {
                const float s0 = yd[j * 8 + (lane & 3) * 2], s1 = yd[j * 8 + (lane & 3) * 2 + 1];
                acc[j][0] += da * s0 * (float)ci[j][0];
                acc[j][1] += da * s1 * (float)ci[j][1];
                acc[j][2] += db * s0 * (float)ci[j][2];
                acc[j][3] += db * s1 * (float)ci[j][3];
            }
        }
    }
    const int ra = row0 + la, rb = row0 + lb;
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        const int tl = j * 8 + (lane & 3) * 2;
        const size_t tg = (size_t)(t0 + tl);
        if (tl < ntl && ra < rows) y[tg * rows + ra] = acc[j][0];
        if (tl + 1 < ntl && ra < rows) y[(tg + 1) * rows + ra] = acc[j][1];
        if (tl < ntl && rb < rows) y[tg * rows + rb] = acc[j][2];
        if (tl + 1 < ntl && rb < rows) y[(tg + 1) * rows + rb] = acc[j][3];
    }
}

// ---------------------------------------------------------------------------------------------
// Ternary layout (src/inference/qwen35/ternary.rs): tiles of 16 weight rows. For each tile and group
// of 128 values, `a` holds 32 pairs of words, `b` 16 and `c` 8; a pair belongs to rows r and r + 8.
// One warp reads a tile: lane 4r + q gets the 4-value words 4s + q (s < 8) of rows r and r + 8,
// which is the register order of a 16 x 32 int8 tensor product.

// Codes 0..2 of one row's words 4s + q, one per byte. Bytes are fractions of 256 in base 3, so a
// digit is the carry of a multiplication by 3.
__device__ __forceinline__ void tern_codes(unsigned int a, unsigned int b, unsigned int c, int q,
                                           unsigned int* __restrict__ x) {
    const unsigned int m = 0x00FF00FFu;
    const bool odd = q & 1;
    const unsigned int skip = odd ? 27u : 1u;  // b: even q owns the first three digits, odd q the rest
    unsigned int e = a & m, o = (a >> 8) & m;
    #pragma unroll
    for (int s = 0; s < 8; s++) {
        if (s == 5) {
            e = ((b & m) * skip) & m;
            o = (((b >> 8) & m) * skip) & m;
        }
        e *= 3u;
        o *= 3u;
        x[s] = __byte_perm(e, o, 0x7351);
        e &= m;
        o &= m;
    }
    // the last word of an odd q is a byte of plain 2-bit codes
    unsigned int t = (c >> ((q >> 1) * 8)) & 0xFFu;
    t = (t * 0x1001u) & 0x000F000Fu;
    t = (t * 0x41u) & 0x03030303u;
    if (odd) x[7] = t;
}

// Codes 0..2 to weights -1..1; no byte carries into the next.
__device__ __forceinline__ unsigned int tern_sign(unsigned int s) { return (s + 0x7F7F7F7Fu) ^ 0x80808080u; }

__device__ __forceinline__ float tern_scale(unsigned int c) {
    return __half2float(__ushort_as_half((unsigned short)(c >> 16)));
}

// Dequantizes row `token` into out[cols] (embedding lookup).
extern "C" __global__ void tern_row(const uint2* __restrict__ a, const uint2* __restrict__ b,
                                    const uint2* __restrict__ c, float* __restrict__ out,
                                    const int* __restrict__ token, int cols) {
    const int row = *token, r = row & 7;
    const bool upper = row & 8;
    const size_t tile = (size_t)(row >> 4) * (cols >> 7);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < cols; i += gridDim.x * blockDim.x) {
        const size_t g = tile + (i >> 7);
        const int q = (i >> 2) & 3;
        const uint2 wa = a[g * 32 + r * 4 + q], wb = b[g * 16 + r * 2 + (q >> 1)], wc = c[g * 8 + r];
        unsigned int x[8];
        tern_codes(upper ? wa.y : wa.x, upper ? wb.y : wb.x, upper ? wc.y : wc.x, q, x);
        const int code = (x[(i >> 4) & 7] >> (8 * (i & 3))) & 3;
        out[i] = tern_scale(upper ? wc.y : wc.x) * (float)(code - 1);
    }
}

// q2_dp4a_n for the ternary layout, up to 4 tokens. Two warps share a tile and take half of its
// groups each, so enough reads are under way for a matrix with few rows too. Loads are whole cache
// lines; a group's activations are one line per token (see `swap` in quant_act). A token's sum does
// not depend on n: exact speculative decoding needs the same bits alone and in a verify pass.
// block = 256 threads = 4 tiles, grid ceil(rows / 64).
extern "C" __global__ void tern_dp4a(const uint2* __restrict__ a, const uint2* __restrict__ b,
                                     const uint2* __restrict__ c, const signed char* __restrict__ qx,
                                     const float* __restrict__ sx, const int* __restrict__ sq,
                                     float* __restrict__ y, int rows, int cols, int n) {
    __shared__ float part[8][16][4];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, q = lane & 3;
    const int ng = cols >> 7, half = warp & 1, row0 = (blockIdx.x * 4 + (warp >> 1)) * 16;
    const int g0 = half ? ng / 2 : 0, g1 = row0 >= rows ? g0 : half ? ng : ng / 2;
    const size_t tile = (size_t)(row0 >> 4) * ng;
    const uint2* pa = a + tile * 32 + lane;
    const uint2* pb = b + tile * 16 + (lane >> 1);
    const uint2* pc = c + tile * 8 + (lane >> 2);
    float acc[2][4];
    #pragma unroll
    for (int t = 0; t < 4; t++) acc[0][t] = acc[1][t] = 0.0f;
    uint2 na = make_uint2(0, 0), nb = na, nc = na;
    // the weights of the next group are read before the products of this one
    auto fetch = [&](int g) {
        if (g < g1) {
            na = pa[g * 32];
            nb = pb[g * 16];
            nc = pc[g * 8];
        }
    };
    fetch(g0);
    for (int g = g0; g < g1; g++) {
        const uint2 wa = na, wb = nb, wc = nc;
        fetch(g + 1);
        unsigned int x[2][8];
        tern_codes(wa.x, wb.x, wc.x, q, x[0]);
        tern_codes(wa.y, wb.y, wc.y, q, x[1]);
        const float d[2] = {tern_scale(wc.x), tern_scale(wc.y)};
        #pragma unroll
        for (int t = 0; t < 4; t++) {
            if (t >= n) continue;
            const int4* xv = (const int4*)(qx + (size_t)t * cols + g * 128 + q * 32);
            const int4 x0 = xv[0], x1 = xv[1];
            const int at = t * (cols >> 6) + 2 * g;
            const float2 sc = *(const float2*)(sx + at);
            // codes are weight + 1: one lane of four takes the sum of the activations off
            int2 off = make_int2(0, 0);
            if (q == 0) off = *(const int2*)(sq + at);
            #pragma unroll
            for (int r = 0; r < 2; r++) {
                const int* w = (const int*)x[r];
                int s0 = __dp4a(w[0], x0.x, -off.x), s1 = __dp4a(w[4], x1.x, -off.y);
                s0 = __dp4a(w[1], x0.y, s0);
                s1 = __dp4a(w[5], x1.y, s1);
                s0 = __dp4a(w[2], x0.z, s0);
                s1 = __dp4a(w[6], x1.z, s1);
                s0 = __dp4a(w[3], x0.w, s0);
                s1 = __dp4a(w[7], x1.w, s1);
                acc[r][t] = fmaf(d[r], fmaf(sc.y, (float)s1, sc.x * (float)s0), acc[r][t]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 2; r++)
        #pragma unroll
        for (int t = 0; t < 4; t++) {
            float v = acc[r][t];
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            if (q == 0) part[warp][r * 8 + (lane >> 2)][t] = v;
        }
    __syncthreads();
    const int row = row0 + (lane & 15);
    if (half || row >= rows) return;
    #pragma unroll
    for (int j = 0; j < 2; j++) {
        const int t = (lane >> 4) + 2 * j;
        if (t < n) y[(size_t)t * rows + row] = part[warp][lane & 15][t] + part[warp + 1][lane & 15][t];
    }
}

// y = sum of `parts` arrays of n values that follow each other in p.
extern "C" __global__ void sum_parts(const float* __restrict__ p, float* __restrict__ y, int n, int parts) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = p[i];
    for (int k = 1; k < parts; ++k) v += p[(size_t)k * n + i];
    y[i] = v;
}

// Matmul of a prompt chunk for the ternary layout. A block is 16 warps, one tile of 16 rows each,
// and TMQ_T tokens. A warp unpacks its weights straight into the registers of the tensor product;
// only the activations go through a shared tile (its fragment order follows q2r_mmq, derived from
// llama.cpp, MIT, see the notice above). Two such tiles take turns: a warp fills its share of the
// next one after its products, so there is one barrier per group and the reads overlap with work.
// blockIdx.z takes `span` groups of every row and writes its own part of y (rows * nt values), so a
// matrix with few rows still gives every SM the same amount of work; sum_parts adds the parts.
#define TMQ_THREADS 512
#define TMQ_T 128
#define TMQ_STRIDE 144  // 128 values + 16 bytes of padding against bank conflicts
extern "C" __global__ void __launch_bounds__(TMQ_THREADS, 1)
tern_mmq(const uint2* __restrict__ a, const uint2* __restrict__ b, const uint2* __restrict__ c,
         const signed char* __restrict__ qx, const float* __restrict__ sx, float* __restrict__ y,
         int rows, int cols, int nt, int span) {
    __shared__ __align__(16) signed char ys[2][TMQ_T * TMQ_STRIDE];
    // per pair of tokens: their scales of values 0..63, then of 64..127
    __shared__ __align__(16) float yd[2][TMQ_T / 2][4];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, q = lane & 3;
    const int ng = cols >> 7, g0 = blockIdx.z * span, g1 = min(ng, g0 + span);
    const int t0 = blockIdx.y * TMQ_T, ntl = min(nt - t0, TMQ_T);
    const int row = (blockIdx.x * 16 + warp) * 16 + (lane >> 2);
    const bool in0 = row < rows, in1 = row + 8 < rows;
    const size_t tile = (size_t)(row >> 4) * ng;
    const uint2* pa = a + tile * 32 + lane;
    const uint2* pb = b + tile * 16 + (lane >> 1);
    const uint2* pc = c + tile * 8 + (lane >> 2);
    y += (size_t)blockIdx.z * rows * nt + (size_t)t0 * rows;
    qx += (size_t)t0 * cols;
    sx += (size_t)(t0 + tid) * (cols >> 6);
    float acc[TMQ_T / 8][4];
    #pragma unroll
    for (int j = 0; j < TMQ_T / 8; j++)
        #pragma unroll
        for (int e = 0; e < 4; e++) acc[j][e] = 0.0f;
    uint2 wa = make_uint2(0, 0), wb = wa, wc = wa;
    auto fetch = [&](int g) {
        if (in0) {
            wa = pa[g * 32];
            wb = pb[g * 16];
            wc = pc[g * 8];
        }
    };
    // this thread's share of the activations of group g: two pieces of 16 bytes and a token's scales
    auto fill = [&](int g) {
        const int side = (g - g0) & 1;
        uint4 v[2];
        float2 sv = make_float2(0.0f, 0.0f);
        #pragma unroll
        for (int k = 0; k < 2; k++) {
            const int u = k * TMQ_THREADS + tid, t = u >> 3;
            v[k] = t < ntl ? *(const uint4*)(qx + (size_t)t * cols + g * 128 + (u & 7) * 16) : make_uint4(0, 0, 0, 0);
        }
        if (tid < ntl) sv = *(const float2*)(sx + 2 * g);
        #pragma unroll
        for (int k = 0; k < 2; k++) {
            const int u = k * TMQ_THREADS + tid;
            *(uint4*)(ys[side] + (u >> 3) * TMQ_STRIDE + (u & 7) * 16) = v[k];
        }
        if (tid < TMQ_T) {
            yd[side][tid >> 1][tid & 1] = sv.x;
            yd[side][tid >> 1][2 + (tid & 1)] = sv.y;
        }
    };
    // ldm4 row of this lane: matrices (rows 0..7, bytes 0..15), (0..7, 16..31), (8..15, 0..15), ..
    const int frag = ((lane >> 4) * 8 + (lane & 7)) * TMQ_STRIDE + ((lane >> 3) & 1) * 16;
    if (g0 < g1) {
        fetch(g0);
        fill(g0);
    }
    for (int g = g0; g < g1; g++) {
        unsigned int x[2][8];
        tern_codes(wa.x, wb.x, wc.x, q, x[0]);
        tern_codes(wa.y, wb.y, wc.y, q, x[1]);
        #pragma unroll
        for (int s = 0; s < 8; s++) {
            x[0][s] = tern_sign(x[0][s]);
            x[1][s] = tern_sign(x[1][s]);
        }
        const float d0 = tern_scale(wc.x), d1 = tern_scale(wc.y);
        if (g + 1 < g1) {
            fetch(g + 1);
            // 32 bytes of the next tile per thread: `fill` then finds them in the L1 cache
            if ((tid >> 2) < ntl) {
                unsigned int v;
                asm volatile("ld.global.u32 %0, [%1];"
                             : "=r"(v) : "l"(qx + (size_t)(tid >> 2) * cols + (g + 1) * 128 + q * 32));
            }
        }
        __syncthreads();
        const signed char* ym = ys[(g - g0) & 1] + frag;
        const float (*sd)[4] = &yd[(g - g0) & 1][q];
        #pragma unroll
        for (int j = 0; j < TMQ_T / 8; j += 2) {
            if (j * 8 >= ntl) break;
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                const unsigned int *u = &x[0][4 * h], *v = &x[1][4 * h];
                int y0[4], y1[4], ci[2][4];
                ldm4(y0, ym + j * 8 * TMQ_STRIDE + h * 64);
                ldm4(y1, ym + j * 8 * TMQ_STRIDE + h * 64 + 32);
                #pragma unroll
                for (int m = 0; m < 2; m++)
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                        : "=r"(ci[m][0]), "=r"(ci[m][1]), "=r"(ci[m][2]), "=r"(ci[m][3])
                        : "r"(u[0]), "r"(v[0]), "r"(u[1]), "r"(v[1]), "r"(y0[2 * m]), "r"(y0[2 * m + 1]), "r"(0));
                #pragma unroll
                for (int m = 0; m < 2; m++)
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+r"(ci[m][0]), "+r"(ci[m][1]), "+r"(ci[m][2]), "+r"(ci[m][3])
                        : "r"(u[2]), "r"(v[2]), "r"(u[3]), "r"(v[3]), "r"(y1[2 * m]), "r"(y1[2 * m + 1]));
                #pragma unroll
                for (int m = 0; m < 2; m++) {
                    const float2 sc = *(const float2*)&sd[(j + m) * 4][2 * h];
                    float* ac = acc[j + m];
                    ac[0] += d0 * sc.x * (float)ci[m][0];
                    ac[1] += d0 * sc.y * (float)ci[m][1];
                    ac[2] += d1 * sc.x * (float)ci[m][2];
                    ac[3] += d1 * sc.y * (float)ci[m][3];
                }
            }
        }
        if (g + 1 < g1) fill(g + 1);
    }
    #pragma unroll
    for (int j = 0; j < TMQ_T / 8; j++) {
        const int t = j * 8 + q * 2;
        float* o = y + (size_t)t * rows + row;
        if (t < ntl && in0) o[0] = acc[j][0];
        if (t < ntl && in1) o[8] = acc[j][2];
        if (t + 1 < ntl && in0) o[rows] = acc[j][1];
        if (t + 1 < ntl && in1) o[rows + 8] = acc[j][3];
    }
}
