// SPDX-License-Identifier: AGPL-3.0-only
//! GPU dequantize-matvec for GGML block formats: `y = W x` for one token with f32 activations.
//! The kernels live in `kernels/quants.cu` (block layouts derived from llama.cpp, MIT; see
//! docs/third-party.md). Only correctness is covered here; no speed is claimed.

use crate::parser::gguf::GgmlType;
use anyhow::{anyhow, bail, Result};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, CudaView, CudaViewMut,
    LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::Ptx;
use std::sync::Arc;

const PTX: &str = include_str!("kernels/quants.ptx");
/// Threads per block; each warp computes one output row.
const THREADS: u32 = 256;

/// Loads `quants.ptx` once per context. Every matrix takes its functions from this module, so
/// no matrix loads the PTX again.
pub fn load_kernels(ctx: &Arc<CudaContext>) -> Result<Arc<CudaModule>> {
    ctx.load_module(Ptx::from_src(PTX))
        .map_err(|e| anyhow!("load quants.ptx: {e:?}"))
}

/// Kernel name suffix (`matvec_<base>`, `gather_<base>`) for each type with a GPU kernel.
fn kernel_base(ty: GgmlType) -> Option<&'static str> {
    Some(match ty {
        GgmlType::Q8_0 => "q8_0",
        GgmlType::Q4_K => "q4_k",
        GgmlType::Q5_K => "q5_k",
        GgmlType::Q6_K => "q6_k",
        GgmlType::Q4_1 => "q4_1",
        GgmlType::Q5_0 => "q5_0",
        GgmlType::Q5_1 => "q5_1",
        GgmlType::Q3_K => "q3_k",
        GgmlType::Q2_K => "q2_k",
        GgmlType::F16 => "f16",
        GgmlType::BF16 => "bf16",
        _ => return None,
    })
}

/// True when the GPU path has a dequantize kernel for `ty`.
pub fn supports(ty: GgmlType) -> bool {
    kernel_base(ty).is_some()
}

/// A weight matrix kept in its stored GGML block format on the device.
pub struct QuantMat {
    buf: CudaSlice<u8>,
    matvec: CudaFunction,
    matmat4: CudaFunction,
    matmat8: CudaFunction,
    gather: CudaFunction,
    rows: usize,
    cols: usize,
}

impl QuantMat {
    /// Uploads `rows * cols` weights stored as `ty` blocks (row-major, `bytes` as in the file).
    /// `module` comes from [`load_kernels`].
    pub fn upload(
        stream: &Arc<CudaStream>,
        module: &Arc<CudaModule>,
        ty: GgmlType,
        rows: usize,
        cols: usize,
        bytes: &[u8],
    ) -> Result<Self> {
        let base = kernel_base(ty)
            .ok_or_else(|| anyhow!("no GPU dequant kernel for {}", ty.type_name()))?;
        let block = ty.block_size();
        if rows == 0 || cols == 0 || !cols.is_multiple_of(block) {
            bail!(
                "{} matrix needs non-zero rows and cols that are a multiple of {block}, got {rows}x{cols}",
                ty.type_name()
            );
        }
        let expected = rows * (cols / block) * ty.type_size();
        if bytes.len() != expected {
            bail!(
                "{} matrix {rows}x{cols} needs {expected} bytes, got {}",
                ty.type_name(),
                bytes.len()
            );
        }
        let load = |prefix: &str| {
            let name = format!("{prefix}_{base}");
            module
                .load_function(&name)
                .map_err(|e| anyhow!("load {name}: {e:?}"))
        };
        let buf = stream
            .clone_htod(bytes)
            .map_err(|e| anyhow!("upload {} weights: {e:?}", ty.type_name()))?;
        Ok(Self {
            buf,
            matvec: load("matvec")?,
            matmat4: load("matmat4")?,
            matmat8: load("matmat8")?,
            gather: load("gather")?,
            rows,
            cols,
        })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Computes `y = W x` on the stream. `x` holds `cols` values and `y` at least `rows`.
    pub fn matvec(
        &self,
        stream: &Arc<CudaStream>,
        x: &CudaView<f32>,
        y: &mut CudaViewMut<f32>,
    ) -> Result<()> {
        if x.len() != self.cols || y.len() < self.rows {
            bail!(
                "matvec {}x{} got x of {} and y of {} elements",
                self.rows,
                self.cols,
                x.len(),
                y.len()
            );
        }
        let rows = i32::try_from(self.rows)?;
        let cols = i32::try_from(self.cols)?;
        let warps_per_block = THREADS / 32;
        let grid = u32::try_from(self.rows.div_ceil(warps_per_block as usize))?;
        let cfg = LaunchConfig {
            grid_dim: (grid, 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut b = stream.launch_builder(&self.matvec);
        b.arg(&self.buf).arg(x).arg(y).arg(&rows).arg(&cols);
        unsafe { b.launch(cfg) }.map_err(|e| anyhow!("quant matvec launch: {e:?}"))?;
        Ok(())
    }

    /// Computes `y[t] = W x[t]` for `n` tokens (token-major, strides `cols` and `rows`). One token
    /// uses the matvec kernel; 2 to 4 use the 4-token kernel; more run in tiles of 8 tokens, so each
    /// weight is dequantized once per tile instead of once per token.
    pub fn matmat(
        &self,
        stream: &Arc<CudaStream>,
        n: usize,
        x: &CudaView<f32>,
        y: &mut CudaViewMut<f32>,
    ) -> Result<()> {
        if x.len() < n * self.cols || y.len() < n * self.rows {
            bail!(
                "matmat {}x{} for {n} tokens got x of {} and y of {} elements",
                self.rows,
                self.cols,
                x.len(),
                y.len()
            );
        }
        let (rows, cols) = (i32::try_from(self.rows)?, i32::try_from(self.cols)?);
        let cfg = LaunchConfig {
            grid_dim: (
                u32::try_from(self.rows.div_ceil((THREADS / 32) as usize))?,
                1,
                1,
            ),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut t0 = 0;
        while t0 < n {
            let tile = (n - t0).min(8);
            let xv = x.slice(t0 * self.cols..(t0 + tile) * self.cols);
            let mut yv = y.slice_mut(t0 * self.rows..(t0 + tile) * self.rows);
            if tile == 1 {
                self.matvec(stream, &xv, &mut yv)?;
            } else {
                let nn = i32::try_from(tile)?;
                let f = if tile <= 4 {
                    &self.matmat4
                } else {
                    &self.matmat8
                };
                let mut b = stream.launch_builder(f);
                b.arg(&self.buf)
                    .arg(&xv)
                    .arg(&mut yv)
                    .arg(&rows)
                    .arg(&cols)
                    .arg(&nn);
                unsafe { b.launch(cfg) }.map_err(|e| anyhow!("quant matmat launch: {e:?}"))?;
            }
            t0 += tile;
        }
        Ok(())
    }

    /// Dequantizes row `tok[0]` (read from the device token slot) into `out`, on the stream.
    /// Used for the embedding lookup; the token stays on the device so the step stays capturable.
    pub fn gather(
        &self,
        stream: &Arc<CudaStream>,
        tok: &CudaView<i32>,
        out: &mut CudaViewMut<f32>,
    ) -> Result<()> {
        if out.len() < self.cols {
            bail!("gather of {} values into {} elements", self.cols, out.len());
        }
        let cols = i32::try_from(self.cols)?;
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(self.cols.div_ceil(THREADS as usize))?, 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut b = stream.launch_builder(&self.gather);
        b.arg(&self.buf).arg(out).arg(tok).arg(&cols);
        unsafe { b.launch(cfg) }.map_err(|e| anyhow!("quant gather launch: {e:?}"))?;
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::inference::qwen35::dequant_block;

    /// Relative tolerance; the denominator is floored at 1 so near-zero outputs are not rejected.
    const TOL: f32 = 1e-3;

    pub(crate) struct Rng(pub(crate) u64);

    impl Rng {
        pub(crate) fn byte(&mut self) -> u8 {
            // xorshift64*
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 56) as u8
        }

        pub(crate) fn unit(&mut self) -> f32 {
            f32::from(self.byte()) / 127.5 - 1.0
        }
    }

    /// Byte offsets of the f16 scale fields inside one block of `ty`.
    fn scale_offsets(ty: GgmlType) -> &'static [usize] {
        match ty {
            GgmlType::Q8_0 | GgmlType::Q5_0 => &[0],
            GgmlType::Q4_1 | GgmlType::Q5_1 | GgmlType::Q4_K | GgmlType::Q5_K => &[0, 2],
            GgmlType::Q2_K => &[80, 82],
            GgmlType::Q3_K => &[108],
            GgmlType::Q6_K => &[208],
            _ => &[],
        }
    }

    /// Hand-packs `count` random blocks of `ty`: random bytes with finite f16 scales written in.
    pub(crate) fn random_blocks(rng: &mut Rng, ty: GgmlType, count: usize) -> Vec<u8> {
        use crate::engine::minifloat::{f32_to_bf16, f32_to_f16};
        let size = ty.type_size();
        let mut out: Vec<u8> = (0..count * size).map(|_| rng.byte()).collect();
        match ty {
            GgmlType::F16 => {
                for chunk in out.chunks_exact_mut(2) {
                    chunk.copy_from_slice(&f32_to_f16(rng.unit()).to_le_bytes());
                }
            }
            GgmlType::BF16 => {
                for chunk in out.chunks_exact_mut(2) {
                    chunk.copy_from_slice(&f32_to_bf16(rng.unit()).to_le_bytes());
                }
            }
            _ => {
                for block in out.chunks_exact_mut(size) {
                    for &off in scale_offsets(ty) {
                        let bits = f32_to_f16(rng.unit() * 0.25).to_le_bytes();
                        block[off..off + 2].copy_from_slice(&bits);
                    }
                }
            }
        }
        out
    }

    /// CPU reference: the production block decoder, then a dot product.
    fn dequant_one(ty: GgmlType, blk: &[u8]) -> Result<Vec<f32>> {
        let mut out = vec![0.0_f32; ty.block_size()];
        dequant_block(ty, blk, &mut out)?;
        Ok(out)
    }

    fn cpu_matvec(
        ty: GgmlType,
        bytes: &[u8],
        rows: usize,
        cols: usize,
        x: &[f32],
    ) -> Result<Vec<f32>> {
        let block = ty.block_size();
        let size = ty.type_size();
        let per_row = cols / block;
        let mut y = vec![0.0_f32; rows];
        for (r, out) in y.iter_mut().enumerate() {
            let mut acc = 0.0_f32;
            for b in 0..per_row {
                let start = (r * per_row + b) * size;
                let vals = dequant_one(ty, &bytes[start..start + size])?;
                for (j, v) in vals.iter().enumerate() {
                    acc += v * x[b * block + j];
                }
            }
            *out = acc;
        }
        Ok(y)
    }

    fn run_case(ty: GgmlType) -> Result<()> {
        let (rows, cols) = (9, 1024);
        let ctx = CudaContext::new(0).map_err(|e| anyhow!("CUDA device 0: {e:?}"))?;
        let stream = ctx.default_stream();
        let mut rng = Rng(0x5EED_0001 + ty.type_size() as u64);
        let count = rows * cols / ty.block_size();
        let bytes = random_blocks(&mut rng, ty, count);
        let x: Vec<f32> = (0..cols).map(|_| rng.unit()).collect();
        let want = cpu_matvec(ty, &bytes, rows, cols, &x)?;

        if want.iter().all(|v| v.abs() < 1e-3) {
            bail!(
                "{} reference output is near zero; the check would prove nothing",
                ty.type_name()
            );
        }

        let module = load_kernels(&ctx)?;
        let mat = QuantMat::upload(&stream, &module, ty, rows, cols, &bytes)?;
        let xd = stream
            .clone_htod(&x)
            .map_err(|e| anyhow!("upload x: {e:?}"))?;
        let mut yd = stream
            .alloc_zeros::<f32>(rows)
            .map_err(|e| anyhow!("alloc y: {e:?}"))?;
        mat.matvec(&stream, &xd.as_view(), &mut yd.as_view_mut())?;
        let got = stream
            .clone_dtoh(&yd)
            .map_err(|e| anyhow!("download y: {e:?}"))?;

        for (r, (g, w)) in got.iter().zip(&want).enumerate() {
            let err = (g - w).abs();
            let bound = TOL * w.abs().max(1.0);
            if err > bound {
                bail!(
                    "{} row {r}: gpu {g} vs cpu {w} (|diff| {err} > {bound})",
                    ty.type_name()
                );
            }
        }
        Ok(())
    }

    /// Batched kernels for 2, 4, 5 and 11 tokens (both tile widths, partial tiles) against the CPU.
    fn run_matmat(ty: GgmlType) -> Result<()> {
        let (rows, cols) = (9, 512);
        let ctx = CudaContext::new(0).map_err(|e| anyhow!("CUDA device 0: {e:?}"))?;
        let stream = ctx.default_stream();
        let mut rng = Rng(0x3A7_0001 + ty.type_size() as u64);
        let bytes = random_blocks(&mut rng, ty, rows * cols / ty.block_size());
        let module = load_kernels(&ctx)?;
        let mat = QuantMat::upload(&stream, &module, ty, rows, cols, &bytes)?;
        for n in [2, 4, 5, 11] {
            let x: Vec<f32> = (0..n * cols).map(|_| rng.unit()).collect();
            let xd = stream
                .clone_htod(&x)
                .map_err(|e| anyhow!("upload x: {e:?}"))?;
            let mut yd = stream
                .alloc_zeros::<f32>(n * rows)
                .map_err(|e| anyhow!("alloc y: {e:?}"))?;
            mat.matmat(&stream, n, &xd.as_view(), &mut yd.as_view_mut())?;
            let got = stream
                .clone_dtoh(&yd)
                .map_err(|e| anyhow!("download y: {e:?}"))?;
            for t in 0..n {
                let want = cpu_matvec(ty, &bytes, rows, cols, &x[t * cols..(t + 1) * cols])?;
                for (r, w) in want.iter().enumerate() {
                    let g = got[t * rows + r];
                    if (g - w).abs() > TOL * w.abs().max(1.0) {
                        bail!("{} n={n} t={t} row {r}: gpu {g} vs cpu {w}", ty.type_name());
                    }
                }
            }
        }
        Ok(())
    }

    /// Gathers row `TOKEN` of a `rows x cols` matrix on the device and compares it with the CPU decode.
    fn run_gather(ty: GgmlType) -> Result<()> {
        const TOKEN: usize = 3;
        let (rows, cols) = (5, 512);
        let ctx = CudaContext::new(0).map_err(|e| anyhow!("CUDA device 0: {e:?}"))?;
        let stream = ctx.default_stream();
        let mut rng = Rng(0x6A7_0001 + ty.type_size() as u64);
        let bytes = random_blocks(&mut rng, ty, rows * cols / ty.block_size());
        let per_row = cols / ty.block_size() * ty.type_size();
        let row = &bytes[TOKEN * per_row..(TOKEN + 1) * per_row];
        let mut want = Vec::with_capacity(cols);
        for blk in row.chunks_exact(ty.type_size()) {
            want.extend(dequant_one(ty, blk)?);
        }

        let module = load_kernels(&ctx)?;
        let mat = QuantMat::upload(&stream, &module, ty, rows, cols, &bytes)?;
        let tok = stream
            .clone_htod(&[i32::try_from(TOKEN)?])
            .map_err(|e| anyhow!("upload token: {e:?}"))?;
        let mut out = stream
            .alloc_zeros::<f32>(cols)
            .map_err(|e| anyhow!("alloc out: {e:?}"))?;
        mat.gather(&stream, &tok.as_view(), &mut out.as_view_mut())?;
        let got = stream
            .clone_dtoh(&out)
            .map_err(|e| anyhow!("download out: {e:?}"))?;
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            if (g - w).abs() > TOL * w.abs().max(1.0) {
                bail!("{} gather value {i}: gpu {g} vs cpu {w}", ty.type_name());
            }
        }
        Ok(())
    }

    macro_rules! gather_case {
        ($name:ident, $ty:expr) => {
            #[test]
            #[ignore = "needs a CUDA device; run with --ignored quants"]
            fn $name() -> Result<()> {
                run_gather($ty)
            }
        };
    }

    gather_case!(quants_q8_0_gather_matches_cpu, GgmlType::Q8_0);
    gather_case!(quants_q4_k_gather_matches_cpu, GgmlType::Q4_K);
    gather_case!(quants_q5_k_gather_matches_cpu, GgmlType::Q5_K);
    gather_case!(quants_q6_k_gather_matches_cpu, GgmlType::Q6_K);
    gather_case!(quants_q4_1_gather_matches_cpu, GgmlType::Q4_1);
    gather_case!(quants_q5_0_gather_matches_cpu, GgmlType::Q5_0);
    gather_case!(quants_q5_1_gather_matches_cpu, GgmlType::Q5_1);
    gather_case!(quants_q3_k_gather_matches_cpu, GgmlType::Q3_K);
    gather_case!(quants_q2_k_gather_matches_cpu, GgmlType::Q2_K);
    gather_case!(quants_f16_gather_matches_cpu, GgmlType::F16);
    gather_case!(quants_bf16_gather_matches_cpu, GgmlType::BF16);

    macro_rules! matmat_case {
        ($name:ident, $ty:expr) => {
            #[test]
            #[ignore = "needs a CUDA device; run with --ignored quants"]
            fn $name() -> Result<()> {
                run_matmat($ty)
            }
        };
    }

    matmat_case!(quants_q8_0_matmat_matches_cpu, GgmlType::Q8_0);
    matmat_case!(quants_q4_k_matmat_matches_cpu, GgmlType::Q4_K);
    matmat_case!(quants_q5_k_matmat_matches_cpu, GgmlType::Q5_K);
    matmat_case!(quants_q6_k_matmat_matches_cpu, GgmlType::Q6_K);
    matmat_case!(quants_q4_1_matmat_matches_cpu, GgmlType::Q4_1);
    matmat_case!(quants_q5_0_matmat_matches_cpu, GgmlType::Q5_0);
    matmat_case!(quants_q5_1_matmat_matches_cpu, GgmlType::Q5_1);
    matmat_case!(quants_q3_k_matmat_matches_cpu, GgmlType::Q3_K);
    matmat_case!(quants_q2_k_matmat_matches_cpu, GgmlType::Q2_K);
    matmat_case!(quants_f16_matmat_matches_cpu, GgmlType::F16);
    matmat_case!(quants_bf16_matmat_matches_cpu, GgmlType::BF16);

    macro_rules! gpu_case {
        ($name:ident, $ty:expr) => {
            #[test]
            #[ignore = "needs a CUDA device; run with --ignored quants"]
            fn $name() -> Result<()> {
                run_case($ty)
            }
        };
    }

    gpu_case!(quants_q8_0_matvec_matches_cpu, GgmlType::Q8_0);
    gpu_case!(quants_q4_k_matvec_matches_cpu, GgmlType::Q4_K);
    gpu_case!(quants_q5_k_matvec_matches_cpu, GgmlType::Q5_K);
    gpu_case!(quants_q6_k_matvec_matches_cpu, GgmlType::Q6_K);
    gpu_case!(quants_q4_1_matvec_matches_cpu, GgmlType::Q4_1);
    gpu_case!(quants_q5_0_matvec_matches_cpu, GgmlType::Q5_0);
    gpu_case!(quants_q5_1_matvec_matches_cpu, GgmlType::Q5_1);
    gpu_case!(quants_q3_k_matvec_matches_cpu, GgmlType::Q3_K);
    gpu_case!(quants_q2_k_matvec_matches_cpu, GgmlType::Q2_K);
    gpu_case!(quants_f16_matvec_matches_cpu, GgmlType::F16);
    gpu_case!(quants_bf16_matvec_matches_cpu, GgmlType::BF16);
}
