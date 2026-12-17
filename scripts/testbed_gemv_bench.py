#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Speed ceiling for a packed phase-P4 matrix-vector product (decode step, batch 1) against an f16 one, same kernel structure.
No CUDA toolkit needed: the kernels are compiled by NVRTC (shipped with PyTorch) and launched through the driver API.
P4 layout (3 bits per weight): weights in adjacent pairs; per pair a 4-bit angle index and a 2-bit radius index into a per-group
codebook of 4 f16 radii (group = 1024 consecutive weights of the flattened matrix). Angle nibbles: 8 pairs per uint32.
Radius codes: 8 pairs per uint16. Checks the output against a dequantised torch matmul, then times it with the weights cycled
through enough copies to exceed the L2 cache (a real decode streams every layer from memory).
Safety: short runs (a few seconds in total), no clock or power changes; prints GPU temperature and power before and after.
python scripts/testbed_gemv_bench.py --json out.json"""
import argparse, ctypes, json, math, os, subprocess, time
import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--json"); ap.add_argument("--p4-threads", type=int, default=512); ap.add_argument("--iters", type=int, default=300); ap.add_argument("--footprint-mb", type=int, default=256)
a = ap.parse_args()

ANG = np.arange(16) / 16 * 2 * math.pi - math.pi
SRC = r"""
__device__ __forceinline__ float h2f(unsigned short h) { float f; asm("cvt.f32.f16 %%0, %%1;" : "=f"(f) : "h"(h)); return f; }
__device__ const float CS[16] = {%s};
__device__ const float SN[16] = {%s};
extern "C" __global__ void gemv_f16(const unsigned short* W, const float* x, float* y, int rows, int K) {
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (row >= rows) return;
    const uint4* w = (const uint4*)(W + (size_t)row * K);
    float acc = 0.f;
    for (int c = lane; c < K / 8; c += 32) {
        uint4 v = w[c]; const unsigned short* h = (const unsigned short*)&v; const float* xs = x + c * 8;
        #pragma unroll
        for (int i = 0; i < 8; i++) acc += h2f(h[i]) * xs[i];
    }
    for (int o = 16; o; o >>= 1) acc += __shfl_down_sync(0xffffffff, acc, o);
    if (lane == 0) y[row] = acc;
}
extern "C" __global__ void gemv_p4(const unsigned* ANGLE, const unsigned short* RAD, const unsigned short* CB, const float* x, float* y, int rows, int K) {
    extern __shared__ float sx[];                          // activations, padded by 2 floats per 16 so lanes 16 floats apart read different banks
    __shared__ float cs[16], sn[16];
    if (threadIdx.x < 16) { cs[threadIdx.x] = CS[threadIdx.x]; sn[threadIdx.x] = SN[threadIdx.x]; }
    for (int i = threadIdx.x; i < K; i += blockDim.x) sx[i + (i >> 4) * 2] = x[i];
    __syncthreads();
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (row >= rows) return;
    const unsigned* ar = ANGLE + (size_t)row * (K / 16);  // one uint32 of angle nibbles per 16 weights
    const unsigned short* rr = RAD + (size_t)row * (K / 16);
    float acc = 0.f;
    for (int c = lane; c < K / 16; c += 32) {            // one chunk = 16 weights = 8 pairs
        unsigned an = ar[c]; unsigned rd = rr[c];
        size_t flat = (size_t)row * K + (size_t)c * 16;
        const unsigned short* cb = CB + (flat >> 10) * 4;
        float r4[4] = {h2f(cb[0]), h2f(cb[1]), h2f(cb[2]), h2f(cb[3])};
        const float2* xs = (const float2*)(sx + c * 18);
        #pragma unroll
        for (int p = 0; p < 8; p++) {
            int q = (rd >> (2 * p)) & 3; float r = q == 0 ? r4[0] : q == 1 ? r4[1] : q == 2 ? r4[2] : r4[3]; int j = (an >> (4 * p)) & 15;
            float2 xv = xs[p];
            acc += r * (cs[j] * xv.x + sn[j] * xv.y);
        }
    }
    for (int o = 16; o; o >>= 1) acc += __shfl_down_sync(0xffffffff, acc, o);
    if (lane == 0) y[row] = acc;
}
""" % (",".join(f"{v:.9e}f" for v in np.cos(ANG)), ",".join(f"{v:.9e}f" for v in np.sin(ANG)))

# ---- NVRTC + driver API through ctypes
lib = os.path.join(os.path.dirname(torch.__file__), "lib")
os.add_dll_directory(lib)
nvrtc = ctypes.CDLL(os.path.join(lib, "nvrtc64_120_0.dll")); cu = ctypes.CDLL("nvcuda.dll")
torch.zeros(1, device="cuda")  # make torch's context current
prog = ctypes.c_void_p()
nvrtc.nvrtcCreateProgram(ctypes.byref(prog), SRC.encode(), b"k.cu", 0, None, None)
inc = (r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\include").encode()
opts = (ctypes.c_char_p * 1)(b"--gpu-architecture=compute_89")
rc = nvrtc.nvrtcCompileProgram(prog, 1, opts)
n = ctypes.c_size_t(); nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(n)); log = ctypes.create_string_buffer(n.value); nvrtc.nvrtcGetProgramLog(prog, log)
assert rc == 0, log.value.decode()
nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(n)); ptx = ctypes.create_string_buffer(n.value); nvrtc.nvrtcGetPTX(prog, ptx)
mod = ctypes.c_void_p(); assert cu.cuModuleLoadData(ctypes.byref(mod), ptx) == 0, "module load failed"
fn = {}
for name in ("gemv_f16", "gemv_p4"):
    f = ctypes.c_void_p(); assert cu.cuModuleGetFunction(ctypes.byref(f), mod, name.encode()) == 0; fn[name] = f


def launch(name, args, rows, threads=128, smem=0):
    vals = [ctypes.c_void_p(v) if isinstance(v, int) else ctypes.c_int(v) for v in args]
    arr = (ctypes.c_void_p * len(vals))(*[ctypes.cast(ctypes.pointer(v), ctypes.c_void_p) for v in vals])
    blocks = (rows + threads // 32 - 1) // (threads // 32)
    stream = torch.cuda.current_stream().cuda_stream
    assert cu.cuLaunchKernel(fn[name], blocks, 1, 1, threads, 1, 1, smem, ctypes.c_void_p(stream), arr, None) == 0


def gpu_state():
    o = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,power.draw,clocks.sm", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    return o


def make_p4(rows, K, dev):
    """Random codes and codebooks; also the dequantised f16 matrix built independently in torch."""
    g = torch.Generator(device="cpu").manual_seed(1)
    n = rows * K
    ang = torch.randint(0, 16, (n // 2,), generator=g)
    rad = torch.randint(0, 4, (n // 2,), generator=g)
    cb = (torch.rand(n // 1024, 4, generator=g) * 0.05 + 0.005).half()
    # pack: chunk of 8 pairs -> one uint32 of angle nibbles and one uint16 of 2-bit radius codes
    a8, r8 = ang.view(-1, 8).long(), rad.view(-1, 8).long()
    pa = sum(a8[:, p] << (4 * p) for p in range(8)).to(torch.int64)
    pr = sum(r8[:, p] << (2 * p) for p in range(8)).to(torch.int64)
    angle = pa.numpy().astype(np.uint32).view(np.int32); radc = pr.numpy().astype(np.uint16).view(np.int16)
    # dequantised reference
    flat_pair_group = (torch.arange(n // 2) * 2) // 1024
    r = cb[flat_pair_group, rad].float()
    th = torch.from_numpy(ANG).float()[ang]
    W = torch.empty(n)
    W[0::2], W[1::2] = r * torch.cos(th), r * torch.sin(th)
    return (torch.from_numpy(angle).to(dev), torch.from_numpy(radc).to(dev), cb.to(dev), W.view(rows, K).half().to(dev))


P4T = a.p4_threads
dev = "cuda"
print("GPU before:", gpu_state(), flush=True)
results = []
for rows, K in ((1536, 576), (576, 1536), (8192, 2048), (2048, 8192), (49152, 576)):
    ang, rad, cb, W = make_p4(rows, K, dev)
    x = torch.randn(K, device=dev, dtype=torch.float32)
    y16 = torch.zeros(rows, device=dev); y4 = torch.zeros(rows, device=dev)
    launch("gemv_f16", [W.data_ptr(), x.data_ptr(), y16.data_ptr(), rows, K], rows)
    launch("gemv_p4", [ang.data_ptr(), rad.data_ptr(), cb.data_ptr(), x.data_ptr(), y4.data_ptr(), rows, K], rows, P4T, (K + K // 8) * 4)
    torch.cuda.synchronize()
    ref = (W.float() @ x)
    err16 = ((y16 - ref).abs().max() / ref.abs().max()).item(); err4 = ((y4 - ref).abs().max() / ref.abs().max()).item()
    bytes16 = rows * K * 2; bytes4 = ang.numel() * 4 + rad.numel() * 2 + cb.numel() * 2
    copies = max(2, int(a.footprint_mb * 2 ** 20 // bytes16))
    Ws = [W.clone() for _ in range(copies)]; As = [ang.clone() for _ in range(copies)]; Rs = [rad.clone() for _ in range(copies)]; Cs = [cb.clone() for _ in range(copies)]

    def one(kind, c):
        if kind == "f16":
            launch("gemv_f16", [Ws[c].data_ptr(), x.data_ptr(), y16.data_ptr(), rows, K], rows)
        else:
            launch("gemv_p4", [As[c].data_ptr(), Rs[c].data_ptr(), Cs[c].data_ptr(), x.data_ptr(), y4.data_ptr(), rows, K], rows, P4T, (K + K // 8) * 4)

    def run(kind):  # a CUDA graph of 100 launches removes the Python launch cost, so the time is the GPU's own
        n = 100
        side = torch.cuda.Stream()
        with torch.cuda.stream(side):
            for i in range(10): one(kind, i % copies)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for i in range(n): one(kind, i % copies)
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        g.replay(); torch.cuda.synchronize(); s.record()
        for _ in range(max(1, a.iters // n)): g.replay()
        e.record(); torch.cuda.synchronize()
        return s.elapsed_time(e) / (max(1, a.iters // n) * n) * 1000  # microseconds

    t16, t4 = run("f16"), run("p4")
    row = {"rows": rows, "K": K, "copies": copies, "f16_us": t16, "p4_us": t4, "speedup": t16 / t4,
           "f16_GBs": bytes16 / t16 / 1e3, "p4_GBs": bytes4 / t4 / 1e3, "bytes_ratio": bytes16 / bytes4, "rel_err_f16": err16, "rel_err_p4": err4}
    results.append(row)
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    del Ws, As, Rs, Cs
    torch.cuda.empty_cache()
print("GPU after:", gpu_state())
if a.json:
    json.dump(results, open(a.json, "w"), indent=1)
