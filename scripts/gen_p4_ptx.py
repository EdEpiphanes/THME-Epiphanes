#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Compile src/inference/gpu/kernels/p4.cu to PTX (compute_75) with the NVRTC library that ships with PyTorch, so no nvcc is needed.
python scripts/gen_p4_ptx.py   (writes p4.ptx next to p4.cu)"""
import ctypes, glob, os, sys
import torch

kernels = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "inference", "gpu", "kernels")
lib = os.path.join(os.path.dirname(torch.__file__), "lib")
if hasattr(os, "add_dll_directory"):
    os.add_dll_directory(lib)
name = sorted(glob.glob(os.path.join(lib, "nvrtc64_*_0.dll")) + glob.glob(os.path.join(lib, "libnvrtc.so*")))
nvrtc = ctypes.CDLL(name[0])
src = open(os.path.join(kernels, "p4.cu"), "rb").read()
prog = ctypes.c_void_p()
nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src, b"p4.cu", 0, None, None)
opts = (ctypes.c_char_p * 1)(b"--gpu-architecture=compute_75")
rc = nvrtc.nvrtcCompileProgram(prog, 1, opts)
n = ctypes.c_size_t()
nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(n)); log = ctypes.create_string_buffer(n.value); nvrtc.nvrtcGetProgramLog(prog, log)
if rc != 0:
    sys.exit(log.value.decode())
nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(n)); ptx = ctypes.create_string_buffer(n.value); nvrtc.nvrtcGetPTX(prog, ptx)
open(os.path.join(kernels, "p4.ptx"), "wb").write(ptx.value + b"\n")
print("wrote p4.ptx", len(ptx.value), "bytes")
