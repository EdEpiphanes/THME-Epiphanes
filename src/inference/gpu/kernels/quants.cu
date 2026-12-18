// SPDX-License-Identifier: AGPL-3.0-only
//
// Dequantize-matvec kernels for GGML block formats: y = W x for one token, f32 activations.
// Block byte layouts and dequantization formulas follow llama.cpp ggml-common.h and
// ggml-quants.c (MIT, Copyright (c) 2023-2026 The ggml authors). Derived, not clean-room;
// see docs/third-party.md.
//
// MIT License
//
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
//
// One warp computes one output row. Lanes stride over the row's blocks, each element is
// dequantized on the fly, and a warp shuffle sums the partial dots.
// shortcut: no tiling, no shared memory, no vector loads. Correctness first; speed is not measured.
// Rebuild with scripts/build_quants_ptx.bat.

typedef unsigned char u8;

__device__ __forceinline__ unsigned ld16(const u8 *p) {
    return (unsigned)p[0] | ((unsigned)p[1] << 8);
}

__device__ __forceinline__ unsigned ld32(const u8 *p) {
    return ld16(p) | (ld16(p + 2) << 16);
}

// IEEE binary16 bits to f32 (exact, including subnormals, inf and NaN).
__device__ __forceinline__ float f16_at(const u8 *p) {
    unsigned h = ld16(p);
    unsigned s = (h >> 15) & 1u;
    unsigned e = (h >> 10) & 31u;
    unsigned m = h & 1023u;
    float v;
    if (e == 0) {
        v = ldexpf((float)m, -24);
    } else if (e == 31) {
        v = m ? __int_as_float(0x7fc00000) : __int_as_float(0x7f800000);
    } else {
        v = ldexpf((float)(m | 1024u), (int)e - 25);
    }
    return s ? -v : v;
}

// Q8_0: 32 weights, f16 d, 32 int8 quants.
__device__ __forceinline__ float deq_q8_0(const u8 *b, int j) {
    return f16_at(b) * (float)(signed char)b[2 + j];
}

// Q4_1: 32 weights, f16 d, f16 m, 16 nibble bytes; value = d * q + m.
__device__ __forceinline__ float deq_q4_1(const u8 *b, int j) {
    unsigned q = (j < 16) ? (b[4 + j] & 15u) : (b[4 + j - 16] >> 4);
    return f16_at(b) * (float)q + f16_at(b + 2);
}

// Q5_0: 32 weights, f16 d, 4 bytes high bits, 16 nibble bytes; value = d * (q - 16).
__device__ __forceinline__ float deq_q5_0(const u8 *b, int j) {
    unsigned lo = (j < 16) ? (b[6 + j] & 15u) : (b[6 + j - 16] >> 4);
    unsigned hi = (ld32(b + 2) >> j) & 1u;
    return f16_at(b) * (float)((int)(lo | (hi << 4)) - 16);
}

// Q5_1: 32 weights, f16 d, f16 m, 4 bytes high bits, 16 nibble bytes; value = d * q + m.
__device__ __forceinline__ float deq_q5_1(const u8 *b, int j) {
    unsigned lo = (j < 16) ? (b[8 + j] & 15u) : (b[8 + j - 16] >> 4);
    unsigned hi = (ld32(b + 4) >> j) & 1u;
    return f16_at(b) * (float)(lo | (hi << 4)) + f16_at(b + 2);
}

// get_scale_min_k4 from ggml-quants.c: 6-bit scale and min of sub-block j (0..7).
__device__ __forceinline__ void scale_min_k4(int j, const u8 *q, unsigned *d, unsigned *m) {
    if (j < 4) {
        *d = q[j] & 63u;
        *m = q[j + 4] & 63u;
    } else {
        *d = (q[j + 4] & 0xFu) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// Q4_K: 256 weights, f16 d, f16 dmin, 12 scale bytes, 128 nibble bytes; value = d*sc*q - dmin*m.
// Layout: d @0, dmin @2, scales @4, qs @16.
__device__ __forceinline__ float deq_q4_k(const u8 *b, int j) {
    int g = j >> 6;
    int r = j & 63;
    int is = 2 * g + (r >> 5);
    unsigned sc, mn;
    scale_min_k4(is, b + 4, &sc, &mn);
    unsigned qb = b[16 + g * 32 + (r & 31)];
    unsigned q = (r >> 5) ? (qb >> 4) : (qb & 15u);
    return f16_at(b) * (float)(sc * q) - f16_at(b + 2) * (float)mn;
}

// Q5_K: as Q4_K plus one high bit per weight. Layout: d @0, dmin @2, scales @4, qh @16, qs @48.
__device__ __forceinline__ float deq_q5_k(const u8 *b, int j) {
    int g = j >> 6;
    int r = j & 63;
    int is = 2 * g + (r >> 5);
    unsigned sc, mn;
    scale_min_k4(is, b + 4, &sc, &mn);
    unsigned qb = b[48 + g * 32 + (r & 31)];
    unsigned q = (r >> 5) ? (qb >> 4) : (qb & 15u);
    unsigned hi = (b[16 + (r & 31)] >> (2 * g + (r >> 5))) & 1u;
    return f16_at(b) * (float)(sc * (q + 16u * hi)) - f16_at(b + 2) * (float)mn;
}

// Q6_K: 256 weights, 128 low-nibble bytes, 64 high-bit bytes, 16 int8 scales, f16 d.
// Layout: ql @0, qh @128, scales @192, d @208. value = d * scale * (q - 32).
__device__ __forceinline__ float deq_q6_k(const u8 *b, int j) {
    int n = j >> 7;
    int r = j & 127;
    int quarter = r >> 5;
    int l = r & 31;
    unsigned qlb = b[n * 64 + l + 32 * (quarter & 1)];
    unsigned lo = (quarter >> 1) ? (qlb >> 4) : (qlb & 15u);
    unsigned hi = (b[128 + n * 32 + l] >> (2 * quarter)) & 3u;
    int q = (int)(lo | (hi << 4)) - 32;
    int is = n * 8 + quarter * 2 + (l >> 4);
    return f16_at(b + 208) * (float)(signed char)b[192 + is] * (float)q;
}

// Q3_K scale byte `is` (0..15), unpacked from 12 packed bytes at `s` as in dequantize_row_q3_K.
__device__ __forceinline__ int q3_scale(const u8 *s, int is) {
    unsigned a0 = ld32(s);
    unsigned a1 = ld32(s + 4);
    unsigned tmp = ld32(s + 8);
    unsigned w[4];
    w[2] = ((a0 >> 4) & 0x0f0f0f0fu) | (((tmp >> 4) & 0x03030303u) << 4);
    w[3] = ((a1 >> 4) & 0x0f0f0f0fu) | (((tmp >> 6) & 0x03030303u) << 4);
    w[0] = (a0 & 0x0f0f0f0fu) | (((tmp >> 0) & 0x03030303u) << 4);
    w[1] = (a1 & 0x0f0f0f0fu) | (((tmp >> 2) & 0x03030303u) << 4);
    return (int)(signed char)((w[is >> 2] >> (8 * (is & 3))) & 0xffu);
}

// Q3_K: 256 weights. Layout: hmask @0 (32 bytes), qs @32 (64), scales @96 (12), d @108.
// value = d * (scale - 32) * (2-bit code - (hmask bit set ? 0 : 4)).
__device__ __forceinline__ float deq_q3_k(const u8 *b, int j) {
    int n = j >> 7;
    int r = j & 127;
    int jj = r >> 5;
    int part = (r >> 4) & 1;
    int l = r & 15;
    unsigned lo = (b[32 + n * 32 + part * 16 + l] >> (2 * jj)) & 3u;
    unsigned hm = (b[part * 16 + l] >> (n * 4 + jj)) & 1u;
    int code = (int)lo - (hm ? 0 : 4);
    int is = n * 8 + jj * 2 + part;
    return f16_at(b + 108) * (float)(q3_scale(b + 96, is) - 32) * (float)code;
}

// Q2_K: 256 weights, 16 scale bytes (low nibble scale, high nibble min), 64 quant bytes,
// f16 d @80, f16 dmin @82. value = d*sc*q - dmin*m.
__device__ __forceinline__ float deq_q2_k(const u8 *b, int j) {
    int n = j >> 7;
    int r = j & 127;
    int jj = r >> 5;
    int part = (r >> 4) & 1;
    int l = r & 15;
    unsigned q = (b[16 + n * 32 + part * 16 + l] >> (2 * jj)) & 3u;
    unsigned sc = b[n * 8 + jj * 2 + part];
    return f16_at(b + 80) * (float)(sc & 15u) * (float)q - f16_at(b + 82) * (float)(sc >> 4);
}

// Plain f16 and bf16 rows: one element per block.
__device__ __forceinline__ float deq_f16(const u8 *b, int j) {
    return f16_at(b);
}

__device__ __forceinline__ float deq_bf16(const u8 *b, int j) {
    return __uint_as_float(ld16(b) << 16);
}

// One warp per row. `QK` weights and `BYTES` bytes per block; `cols` must be a multiple of QK.
#define MATVEC(NAME, QK, BYTES, DEQ)                                                  \
    extern "C" __global__ void NAME(const u8 *__restrict__ w,                         \
                                    const float *__restrict__ x,                      \
                                    float *__restrict__ y, int rows, int cols) {      \
        int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);                \
        int lane = threadIdx.x & 31;                                                  \
        if (row >= rows) return;                                                      \
        int nb = cols / (QK);                                                         \
        const u8 *wr = w + (size_t)row * (size_t)nb * (BYTES);                        \
        float acc = 0.0f;                                                             \
        for (int b = lane; b < nb; b += 32) {                                         \
            const u8 *blk = wr + (size_t)b * (BYTES);                                 \
            const float *xb = x + (size_t)b * (QK);                                   \
            float s = 0.0f;                                                           \
            for (int j = 0; j < (QK); ++j) s += DEQ(blk, j) * xb[j];                  \
            acc += s;                                                                 \
        }                                                                             \
        for (int off = 16; off > 0; off >>= 1)                                        \
            acc += __shfl_down_sync(0xffffffffu, acc, off);                           \
        if (lane == 0) y[row] = acc;                                                  \
    }

// Batched variant: `n` (<= NT) tokens per launch, token-major x (stride cols) and y (stride rows).
// Each weight is dequantized once and multiplied with every token, so weight reads and the
// dequant arithmetic are shared across the batch (verify: NT 4, prefill tiles: NT 8).
#define MATMAT(NAME, NT, QK, BYTES, DEQ)                                              \
    extern "C" __global__ void NAME(const u8 *__restrict__ w,                         \
                                    const float *__restrict__ x,                      \
                                    float *__restrict__ y, int rows, int cols,        \
                                    int n) {                                          \
        int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);                \
        int lane = threadIdx.x & 31;                                                  \
        if (row >= rows) return;                                                      \
        int nb = cols / (QK);                                                         \
        const u8 *wr = w + (size_t)row * (size_t)nb * (BYTES);                        \
        float acc[NT];                                                                \
        _Pragma("unroll") for (int t = 0; t < (NT); ++t) acc[t] = 0.0f;               \
        for (int b = lane; b < nb; b += 32) {                                         \
            const u8 *blk = wr + (size_t)b * (BYTES);                                 \
            const float *xb = x + (size_t)b * (QK);                                   \
            float s[NT];                                                              \
            _Pragma("unroll") for (int t = 0; t < (NT); ++t) s[t] = 0.0f;             \
            for (int j = 0; j < (QK); ++j) {                                          \
                float v = DEQ(blk, j);                                                \
                _Pragma("unroll") for (int t = 0; t < (NT); ++t)                      \
                    if (t < n) s[t] += v * xb[(size_t)t * (size_t)cols + j];          \
            }                                                                         \
            _Pragma("unroll") for (int t = 0; t < (NT); ++t) acc[t] += s[t];          \
        }                                                                             \
        _Pragma("unroll") for (int t = 0; t < (NT); ++t) {                            \
            float a = acc[t];                                                         \
            for (int off = 16; off > 0; off >>= 1)                                    \
                a += __shfl_down_sync(0xffffffffu, a, off);                           \
            if (lane == 0 && t < n) y[(size_t)t * (size_t)rows + row] = a;            \
        }                                                                             \
    }

// Gathers one row (token `tok[0]`) of `cols` weights into `out`, one thread per weight.
// Used for the embedding lookup of a quantized token table.
#define GATHER(NAME, QK, BYTES, DEQ)                                                  \
    extern "C" __global__ void NAME(const u8 *__restrict__ w,                         \
                                    float *__restrict__ out,                          \
                                    const int *__restrict__ tok, int cols) {          \
        int i = blockIdx.x * blockDim.x + threadIdx.x;                                \
        if (i >= cols) return;                                                        \
        size_t nb = (size_t)(cols / (QK));                                           \
        const u8 *blk = w + ((size_t)tok[0] * nb + (size_t)(i / (QK))) * (BYTES);     \
        out[i] = DEQ(blk, i % (QK));                                                  \
    }

MATVEC(matvec_q8_0, 32, 34, deq_q8_0)
MATVEC(matvec_q4_k, 256, 144, deq_q4_k)
MATVEC(matvec_q5_k, 256, 176, deq_q5_k)
MATVEC(matvec_q6_k, 256, 210, deq_q6_k)
MATVEC(matvec_q4_1, 32, 20, deq_q4_1)
MATVEC(matvec_q5_0, 32, 22, deq_q5_0)
MATVEC(matvec_q5_1, 32, 24, deq_q5_1)
MATVEC(matvec_q3_k, 256, 110, deq_q3_k)
MATVEC(matvec_q2_k, 256, 84, deq_q2_k)
MATVEC(matvec_f16, 1, 2, deq_f16)
MATVEC(matvec_bf16, 1, 2, deq_bf16)

GATHER(gather_q8_0, 32, 34, deq_q8_0)
GATHER(gather_q4_k, 256, 144, deq_q4_k)
GATHER(gather_q5_k, 256, 176, deq_q5_k)
GATHER(gather_q6_k, 256, 210, deq_q6_k)
GATHER(gather_q4_1, 32, 20, deq_q4_1)
GATHER(gather_q5_0, 32, 22, deq_q5_0)
GATHER(gather_q5_1, 32, 24, deq_q5_1)
GATHER(gather_q3_k, 256, 110, deq_q3_k)
GATHER(gather_q2_k, 256, 84, deq_q2_k)
GATHER(gather_f16, 1, 2, deq_f16)
GATHER(gather_bf16, 1, 2, deq_bf16)

MATMAT(matmat4_q8_0, 4, 32, 34, deq_q8_0)
MATMAT(matmat8_q8_0, 8, 32, 34, deq_q8_0)
MATMAT(matmat4_q4_k, 4, 256, 144, deq_q4_k)
MATMAT(matmat8_q4_k, 8, 256, 144, deq_q4_k)
MATMAT(matmat4_q5_k, 4, 256, 176, deq_q5_k)
MATMAT(matmat8_q5_k, 8, 256, 176, deq_q5_k)
MATMAT(matmat4_q6_k, 4, 256, 210, deq_q6_k)
MATMAT(matmat8_q6_k, 8, 256, 210, deq_q6_k)
MATMAT(matmat4_q4_1, 4, 32, 20, deq_q4_1)
MATMAT(matmat8_q4_1, 8, 32, 20, deq_q4_1)
MATMAT(matmat4_q5_0, 4, 32, 22, deq_q5_0)
MATMAT(matmat8_q5_0, 8, 32, 22, deq_q5_0)
MATMAT(matmat4_q5_1, 4, 32, 24, deq_q5_1)
MATMAT(matmat8_q5_1, 8, 32, 24, deq_q5_1)
MATMAT(matmat4_q3_k, 4, 256, 110, deq_q3_k)
MATMAT(matmat8_q3_k, 8, 256, 110, deq_q3_k)
MATMAT(matmat4_q2_k, 4, 256, 84, deq_q2_k)
MATMAT(matmat8_q2_k, 8, 256, 84, deq_q2_k)
MATMAT(matmat4_f16, 4, 1, 2, deq_f16)
MATMAT(matmat8_f16, 8, 1, 2, deq_f16)
MATMAT(matmat4_bf16, 4, 1, 2, deq_bf16)
MATMAT(matmat8_bf16, 8, 1, 2, deq_bf16)
