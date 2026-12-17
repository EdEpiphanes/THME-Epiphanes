// SPDX-License-Identifier: AGPL-3.0-only
//! GPU dequantize-matvec for GGML block formats: `y = W x` for one token with f32 activations.
//! The kernels live in `kernels/quants.cu` (block layouts derived from llama.cpp, MIT; see
//! docs/third-party.md). Only correctness is covered here; no speed is claimed.

use crate::parser::gguf::GgmlType;
use anyhow::{anyhow, bail, Result};
use cudarc::driver::{CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;
use std::sync::Arc;

const PTX: &str = include_str!("kernels/quants.ptx");
/// Threads per block; each warp computes one output row.
const THREADS: u32 = 256;

fn kernel_name(ty: GgmlType) -> Option<&'static str> {
    Some(match ty {
        GgmlType::Q8_0 => "matvec_q8_0",
        GgmlType::Q4_K => "matvec_q4_k",
        GgmlType::Q5_K => "matvec_q5_k",
        GgmlType::Q6_K => "matvec_q6_k",
        GgmlType::Q4_1 => "matvec_q4_1",
        GgmlType::Q5_0 => "matvec_q5_0",
        GgmlType::Q5_1 => "matvec_q5_1",
        GgmlType::Q3_K => "matvec_q3_k",
        GgmlType::Q2_K => "matvec_q2_k",
        GgmlType::F16 => "matvec_f16",
        GgmlType::BF16 => "matvec_bf16",
        _ => return None,
    })
}

/// A weight matrix kept in its stored GGML block format on the device.
pub struct QuantMat {
    buf: CudaSlice<u8>,
    func: CudaFunction,
    rows: usize,
    cols: usize,
}

impl QuantMat {
    /// Uploads `rows * cols` weights stored as `ty` blocks (row-major, `bytes` as in the file).
    // shortcut: loads the PTX module once per upload; move the module into a shared loader
    // before many matrices are uploaded per model.
    pub fn upload(
        stream: &Arc<CudaStream>,
        ty: GgmlType,
        rows: usize,
        cols: usize,
        bytes: &[u8],
    ) -> Result<Self> {
        let name = kernel_name(ty)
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
        let module = stream
            .context()
            .load_module(Ptx::from_src(PTX))
            .map_err(|e| anyhow!("load quants.ptx: {e:?}"))?;
        let func = module
            .load_function(name)
            .map_err(|e| anyhow!("load {name}: {e:?}"))?;
        let buf = stream
            .clone_htod(bytes)
            .map_err(|e| anyhow!("upload {} weights: {e:?}", ty.type_name()))?;
        Ok(Self {
            buf,
            func,
            rows,
            cols,
        })
    }

    /// Computes `y = W x` on the stream. `x` holds `cols` values and `y` at least `rows`.
    pub fn matvec(
        &self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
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
        let mut b = stream.launch_builder(&self.func);
        b.arg(&self.buf).arg(x).arg(y).arg(&rows).arg(&cols);
        unsafe { b.launch(cfg) }.map_err(|e| anyhow!("quant matvec launch: {e:?}"))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::minifloat::{bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16};
    use crate::exporter::kquant;
    use crate::parser::gguf::GgufBlockDecoder;
    use cudarc::driver::CudaContext;

    /// Relative tolerance; the denominator is floored at 1 so near-zero outputs are not rejected.
    const TOL: f32 = 1e-3;

    struct Rng(u64);

    impl Rng {
        fn byte(&mut self) -> u8 {
            // xorshift64*
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 56) as u8
        }

        fn unit(&mut self) -> f32 {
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
    fn random_blocks(rng: &mut Rng, ty: GgmlType, count: usize) -> Vec<u8> {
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

    /// CPU reference: dequantize every block with the parser or the K-quant codecs, then dot.
    fn dequant_block(ty: GgmlType, blk: &[u8]) -> Result<Vec<f32>> {
        Ok(match ty {
            GgmlType::Q8_0 => GgufBlockDecoder::unpack_q8_0(blk)?.to_vec(),
            GgmlType::Q4_1 => GgufBlockDecoder::unpack_q4_1(blk)?.to_vec(),
            GgmlType::Q5_0 => GgufBlockDecoder::unpack_q5_0(blk)?.to_vec(),
            GgmlType::Q5_1 => GgufBlockDecoder::unpack_q5_1(blk)?.to_vec(),
            GgmlType::Q2_K => GgufBlockDecoder::unpack_q2_k(blk)?.to_vec(),
            GgmlType::Q3_K => GgufBlockDecoder::unpack_q3_k(blk)?.to_vec(),
            GgmlType::Q4_K => kquant::decode_q4_k(blk)?.to_vec(),
            GgmlType::Q5_K => kquant::decode_q5_k(blk)?.to_vec(),
            GgmlType::Q6_K => kquant::decode_q6_k(blk)?.to_vec(),
            GgmlType::F16 => blk
                .chunks_exact(2)
                .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect(),
            GgmlType::BF16 => blk
                .chunks_exact(2)
                .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect(),
            other => bail!("no CPU reference for {}", other.type_name()),
        })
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
                let vals = dequant_block(ty, &bytes[start..start + size])?;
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

        let mat = QuantMat::upload(&stream, ty, rows, cols, &bytes)?;
        let xd = stream
            .clone_htod(&x)
            .map_err(|e| anyhow!("upload x: {e:?}"))?;
        let mut yd = stream
            .alloc_zeros::<f32>(rows)
            .map_err(|e| anyhow!("alloc y: {e:?}"))?;
        mat.matvec(&stream, &xd, &mut yd)?;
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
