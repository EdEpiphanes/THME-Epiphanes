// SPDX-License-Identifier: AGPL-3.0-only
//! Reference CPU forward pass for the Qwen3.5 hybrid family (GGUF architecture `qwen35`), the
//! base of the ternary Bonsai models: gated delta-net layers mixed with gated full-attention
//! layers, a dense SwiGLU feed-forward after each, and `Q2_0` ternary weights kept packed in the
//! memory-mapped file.
//!
//! Derived from the layer recipe in the PrismML llama.cpp fork (`src/models/qwen35.cpp`,
//! `src/models/delta-net-base.cpp`, `ggml/src/ggml-quants.c`; MIT, copyright The ggml authors);
//! see `docs/third-party.md`. Correctness reference, one token at a time; not a fast runtime.

use anyhow::{bail, Context, Result};
use memmap2::Mmap;
use std::fs::File;
use std::path::Path;

use crate::inference::sampler::SamplerConfig;
use crate::ir::model::ModelMetadataValue;
use crate::ir::{ModelIR, TensorIR};
use crate::parser::gguf::{GgmlType, GgufBlockDecoder};
use crate::profiling::f16_to_f32;

#[cfg(any(target_os = "windows", target_os = "linux"))]
pub mod gpu;
pub mod ternary;

/// How Q2_0 weights are laid out on the GPU. `Ternary` packs the three values that occur without
/// loss (see [`ternary`]), the smallest and fastest measured, and falls back to `Repacked` for a
/// tensor that does not qualify; `Repacked` splits scales and aligned code words; `Native` keeps the
/// file's 18-byte blocks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Q2Layout {
    Native,
    Repacked,
    #[default]
    Ternary,
}

const Q2_BLOCK: usize = 64;
const Q2_BYTES: usize = 18;

/// Hyper-parameters read from the `qwen35.*` GGUF metadata.
#[derive(Debug, Clone)]
pub struct Qwen35Config {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rope_dims: usize,
    pub rope_base: f32,
    pub eps: f32,
    pub conv_kernel: usize,
    pub state_size: usize,
    pub k_groups: usize,
    pub v_heads: usize,
    pub inner: usize,
    pub vocab: usize,
    /// Longest text the model was made for.
    pub context: usize,
}

fn meta_num(model: &ModelIR, key: &str) -> Result<f64> {
    use ModelMetadataValue as V;
    match model.source_gguf_metadata.get(key) {
        Some(V::Uint8(v)) => Ok(f64::from(*v)),
        Some(V::Int8(v)) => Ok(f64::from(*v)),
        Some(V::Uint16(v)) => Ok(f64::from(*v)),
        Some(V::Int16(v)) => Ok(f64::from(*v)),
        Some(V::Uint32(v)) => Ok(f64::from(*v)),
        Some(V::Int32(v)) => Ok(f64::from(*v)),
        Some(V::Float32(v)) => Ok(f64::from(*v)),
        Some(V::Float64(v)) => Ok(*v),
        #[allow(clippy::cast_precision_loss)]
        Some(V::Uint64(v)) => Ok(*v as f64),
        #[allow(clippy::cast_precision_loss)]
        Some(V::Int64(v)) => Ok(*v as f64),
        _ => bail!("GGUF metadata key '{key}' is missing or not a number"),
    }
}

fn meta_usize(model: &ModelIR, key: &str) -> Result<usize> {
    let v = meta_num(model, key)?;
    if !(0.0..=1e12).contains(&v) {
        bail!("GGUF metadata key '{key}' is out of range: {v}");
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    Ok(v as usize)
}

impl Qwen35Config {
    /// Reads the configuration; fails with the missing key's name otherwise.
    pub fn from_model(model: &ModelIR) -> Result<Self> {
        let p = "qwen35.";
        let heads = meta_usize(model, &format!("{p}attention.head_count"))?;
        Ok(Self {
            hidden: meta_usize(model, &format!("{p}embedding_length"))?,
            layers: meta_usize(model, &format!("{p}block_count"))?
                - meta_usize(model, &format!("{p}nextn_predict_layers")).unwrap_or(0),
            heads,
            kv_heads: meta_usize(model, &format!("{p}attention.head_count_kv"))?,
            head_dim: meta_usize(model, &format!("{p}attention.key_length"))?,
            rope_dims: meta_usize(model, &format!("{p}rope.dimension_count"))?,
            #[allow(clippy::cast_possible_truncation)]
            rope_base: meta_num(model, &format!("{p}rope.freq_base"))? as f32,
            #[allow(clippy::cast_possible_truncation)]
            eps: meta_num(model, &format!("{p}attention.layer_norm_rms_epsilon"))? as f32,
            conv_kernel: meta_usize(model, &format!("{p}ssm.conv_kernel"))?,
            state_size: meta_usize(model, &format!("{p}ssm.state_size"))?,
            k_groups: meta_usize(model, &format!("{p}ssm.group_count"))?,
            v_heads: meta_usize(model, &format!("{p}ssm.time_step_rank"))?,
            inner: meta_usize(model, &format!("{p}ssm.inner_size"))?,
            vocab: model.vocab_size,
            context: meta_usize(model, &format!("{p}context_length")).unwrap_or(usize::MAX),
        })
    }
}

/// A weight matrix, kept packed in the stored bytes when it is quantized. `off` is a byte
/// offset into [`Weights`].
enum Mat {
    Q2 {
        off: usize,
        rows: usize,
        cols: usize,
    },
    Q4 {
        off: usize,
        rows: usize,
        cols: usize,
    },
    /// Any other GGML block type with a dequantizer (Q8_0, K-quants, F16, BF16, ...).
    Quant {
        ty: GgmlType,
        off: usize,
        rows: usize,
        cols: usize,
    },
    F32 {
        data: Vec<f32>,
        rows: usize,
        cols: usize,
    },
}

/// Stored bytes the matrices index into: the mapped GGUF file, or an owned copy of the matrix
/// payloads of a `.epiph` file.
// shortcut: .epiph matrices are copied into memory; map Identity payloads in place later.
enum Weights {
    Map(Mmap),
    Owned(Vec<u8>),
}

impl std::ops::Deref for Weights {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Weights::Map(m) => m,
            Weights::Owned(v) => v,
        }
    }
}

fn dequant_q4_0(block: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    for j in 0..16 {
        let b = block[2 + j];
        out[j] = d * (f32::from(b & 15) - 8.0);
        out[j + 16] = d * (f32::from(b >> 4) - 8.0);
    }
}

/// Dequantizes one block of `ty` (`ty.type_size()` bytes) into `out` (`ty.block_size()` values).
/// The CPU reference for every type the GPU path also dequantizes.
pub(crate) fn dequant_block(ty: GgmlType, blk: &[u8], out: &mut [f32]) -> Result<()> {
    use crate::engine::minifloat::bf16_to_f32;
    use crate::engine::nvfp4::Mxfp4Block;
    use crate::exporter::kquant;
    if out.len() != ty.block_size() || blk.len() != ty.type_size() {
        bail!(
            "{} block needs {} bytes and {} values, got {} and {}",
            ty.type_name(),
            ty.type_size(),
            ty.block_size(),
            blk.len(),
            out.len()
        );
    }
    fn put(out: &mut [f32], vals: &[f32]) {
        for (o, v) in out.iter_mut().zip(vals) {
            *o = *v;
        }
    }
    match ty {
        GgmlType::Q8_0 => put(out, &GgufBlockDecoder::unpack_q8_0(blk)?),
        GgmlType::Q4_1 => put(out, &GgufBlockDecoder::unpack_q4_1(blk)?),
        GgmlType::Q5_0 => put(out, &GgufBlockDecoder::unpack_q5_0(blk)?),
        GgmlType::Q5_1 => put(out, &GgufBlockDecoder::unpack_q5_1(blk)?),
        GgmlType::Q2_K => put(out, &GgufBlockDecoder::unpack_q2_k(blk)?),
        GgmlType::Q3_K => put(out, &GgufBlockDecoder::unpack_q3_k(blk)?),
        GgmlType::Q4_K => put(out, &kquant::decode_q4_k(blk)?),
        GgmlType::Q5_K => put(out, &kquant::decode_q5_k(blk)?),
        GgmlType::Q6_K => put(out, &kquant::decode_q6_k(blk)?),
        GgmlType::MXFP4 => put(out, &Mxfp4Block::from_bytes(blk)?.dequantize()?),
        GgmlType::F16 => put(out, &[f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]))]),
        GgmlType::BF16 => put(out, &[bf16_to_f32(u16::from_le_bytes([blk[0], blk[1]]))]),
        other => bail!("no CPU dequantizer for {}", other.type_name()),
    }
    Ok(())
}

/// Maps a stored tensor type name to a dequantizable GGML type (`None` for types handled
/// elsewhere or not supported).
fn quant_type(name: &str) -> Option<GgmlType> {
    [
        GgmlType::Q8_0,
        GgmlType::Q4_1,
        GgmlType::Q5_0,
        GgmlType::Q5_1,
        GgmlType::Q2_K,
        GgmlType::Q3_K,
        GgmlType::Q4_K,
        GgmlType::Q5_K,
        GgmlType::Q6_K,
        GgmlType::MXFP4,
        GgmlType::F16,
        GgmlType::BF16,
    ]
    .into_iter()
    .find(|t| t.type_name() == name)
}

impl Mat {
    fn rows(&self) -> usize {
        match self {
            Mat::Q2 { rows, .. }
            | Mat::Q4 { rows, .. }
            | Mat::Quant { rows, .. }
            | Mat::F32 { rows, .. } => *rows,
        }
    }

    /// `out[r] = row r of the matrix . x`, split across threads.
    fn matvec(&self, w: &Weights, x: &[f32], out: &mut [f32]) {
        let rows = self.rows();
        let threads = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1)
            .min(rows)
            .max(1);
        let per = rows.div_ceil(threads);
        std::thread::scope(|s| {
            for (ci, chunk) in out[..rows].chunks_mut(per).enumerate() {
                s.spawn(move || {
                    for (i, o) in chunk.iter_mut().enumerate() {
                        *o = self.row_dot(w, ci * per + i, x);
                    }
                });
            }
        });
    }

    fn row_dot(&self, w: &Weights, r: usize, x: &[f32]) -> f32 {
        match self {
            Mat::F32 { data, cols, .. } => data[r * cols..(r + 1) * cols]
                .iter()
                .zip(x)
                .map(|(a, b)| a * b)
                .sum(),
            Mat::Q2 { off, cols, .. } => {
                let nb = cols / Q2_BLOCK;
                let row = &w[off + r * nb * Q2_BYTES..off + (r + 1) * nb * Q2_BYTES];
                let mut acc = 0.0_f32;
                for (b, blk) in row.chunks_exact(Q2_BYTES).enumerate() {
                    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    let xs = &x[b * Q2_BLOCK..(b + 1) * Q2_BLOCK];
                    let mut s = 0.0_f32;
                    for (j, byte) in blk[2..].iter().enumerate() {
                        let xj = &xs[4 * j..4 * j + 4];
                        s += xj[0] * (f32::from(byte & 3) - 1.0)
                            + xj[1] * (f32::from((byte >> 2) & 3) - 1.0)
                            + xj[2] * (f32::from((byte >> 4) & 3) - 1.0)
                            + xj[3] * (f32::from(byte >> 6) - 1.0);
                    }
                    acc += d * s;
                }
                acc
            }
            Mat::Q4 { off, cols, .. } => {
                let nb = cols / 32;
                let row = &w[off + r * nb * 18..off + (r + 1) * nb * 18];
                let mut acc = 0.0_f32;
                let mut tmp = [0.0_f32; 32];
                for (b, blk) in row.chunks_exact(18).enumerate() {
                    dequant_q4_0(blk, &mut tmp);
                    acc += tmp
                        .iter()
                        .zip(&x[b * 32..(b + 1) * 32])
                        .map(|(a, c)| a * c)
                        .sum::<f32>();
                }
                acc
            }
            Mat::Quant { ty, off, cols, .. } => {
                let (block, size) = (ty.block_size(), ty.type_size());
                let per_row = cols / block;
                let row = &w[off + r * per_row * size..off + (r + 1) * per_row * size];
                let mut tmp = vec![0.0_f32; block];
                let mut acc = 0.0_f32;
                for (b, blk) in row.chunks_exact(size).enumerate() {
                    // shortcut: the block size is checked at load, so this arm cannot fire
                    if dequant_block(*ty, blk, &mut tmp).is_err() {
                        return f32::NAN;
                    }
                    acc += tmp
                        .iter()
                        .zip(&x[b * block..(b + 1) * block])
                        .map(|(a, c)| a * c)
                        .sum::<f32>();
                }
                acc
            }
        }
    }

    /// Copies row `r` (dequantized) into `out`.
    fn row_into(&self, w: &Weights, r: usize, out: &mut [f32]) -> Result<()> {
        match self {
            Mat::F32 { data, cols, .. } => out.copy_from_slice(&data[r * cols..(r + 1) * cols]),
            Mat::Q2 { off, cols, .. } => {
                let nb = cols / Q2_BLOCK;
                let row = &w[off + r * nb * Q2_BYTES..off + (r + 1) * nb * Q2_BYTES];
                for (b, blk) in row.chunks_exact(Q2_BYTES).enumerate() {
                    let v = GgufBlockDecoder::unpack_q2_0(blk)?;
                    out[b * Q2_BLOCK..(b + 1) * Q2_BLOCK].copy_from_slice(&v);
                }
            }
            Mat::Q4 { off, cols, .. } => {
                let nb = cols / 32;
                let row = &w[off + r * nb * 18..off + (r + 1) * nb * 18];
                for (b, blk) in row.chunks_exact(18).enumerate() {
                    dequant_q4_0(blk, &mut out[b * 32..(b + 1) * 32]);
                }
            }
            Mat::Quant { ty, off, cols, .. } => {
                let (block, size) = (ty.block_size(), ty.type_size());
                let per_row = cols / block;
                let row = &w[off + r * per_row * size..off + (r + 1) * per_row * size];
                for (blk, o) in row.chunks_exact(size).zip(out.chunks_mut(block)) {
                    dequant_block(*ty, blk, o)?;
                }
            }
        }
        Ok(())
    }
}

struct Ssm {
    qkv: Mat,
    gate: Mat,
    alpha: Mat,
    beta: Mat,
    out: Mat,
    conv: Vec<f32>, // [channels][kernel]
    dt_bias: Vec<f32>,
    a: Vec<f32>,
    norm: Vec<f32>,
}

struct Attn {
    q: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
}

enum Mixer {
    Ssm(Ssm),
    Attn(Attn),
}

struct Layer {
    attn_norm: Vec<f32>,
    post_norm: Vec<f32>,
    mixer: Mixer,
    gate: Mat,
    up: Mat,
    down: Mat,
}

/// The multi-token-prediction block (`nextn`): one gated-attention layer plus FFN, Q4_0, that
/// drafts the token after next from the main model's last hidden state. Not Hadamard-folded.
struct MtpBlock {
    eh_proj: Mat,
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    head_norm: Vec<f32>,
    attn_norm: Vec<f32>,
    post_norm: Vec<f32>,
    q: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    gate: Mat,
    up: Mat,
    down: Mat,
}

/// Byte offset where a matrix's stored bytes start: its place in the mapped GGUF file, or, when
/// `arena` is given (`.epiph`), the offset of a copy of its payload appended to `arena`.
fn place(t: &TensorIR, arena: Option<&mut Vec<u8>>) -> Result<usize> {
    match arena {
        None => {
            let src = t
                .source
                .as_ref()
                .with_context(|| format!("Tensor '{}' has no file payload", t.name))?;
            usize::try_from(src.byte_offset).map_err(Into::into)
        }
        Some(arena) => {
            let bytes = crate::inference::weights::read_tensor_bytes(t)?;
            let off = arena.len();
            arena.extend_from_slice(&bytes);
            Ok(off)
        }
    }
}

/// Loaded Qwen3.5 model.
pub struct Qwen35Model {
    pub config: Qwen35Config,
    /// The sampling filters the file recommends (`general.sampling.*`), else llama.cpp's defaults.
    pub filters: SamplerConfig,
    had: Hadamard,
    w: Weights,
    embd: Mat,
    out_norm: Vec<f32>,
    output: Mat,
    layers: Vec<Layer>,
    mtp: Option<MtpBlock>,
}

/// Recurrent and cached state for one sequence.
pub struct Qwen35State {
    pos: usize,
    conv: Vec<Vec<f32>>,   // per layer: [kernel-1][channels]
    delta: Vec<Vec<f32>>,  // per layer: [v_heads][v_dim][k_dim]
    keys: Vec<Vec<f32>>,   // per layer: [pos][kv_dim]
    values: Vec<Vec<f32>>, // per layer: [pos][kv_dim]
}

/// Hadamard rotation folded into the weights (`prism.hadamard.*` metadata): signs per input width,
/// then a normalized block Walsh-Hadamard transform. Derived from the PrismML llama.cpp fork (MIT).
struct Hadamard {
    block: usize,
    signs: Vec<(usize, Vec<f32>)>, // (width, +-1 values)
}

impl Hadamard {
    fn from_model(model: &ModelIR) -> Result<Self> {
        use ModelMetadataValue as V;
        let ints = |key: &str| -> Result<Vec<i64>> {
            match model.source_gguf_metadata.get(key) {
                Some(V::Array(a)) => a
                    .iter()
                    .map(|v| match v {
                        V::Int32(i) => Ok(i64::from(*i)),
                        V::Uint32(i) => Ok(i64::from(*i)),
                        V::Int8(i) => Ok(i64::from(*i)),
                        V::Int64(i) => Ok(*i),
                        V::Uint64(i) => i64::try_from(*i).map_err(Into::into),
                        _ => bail!("'{key}' holds a non-integer"),
                    })
                    .collect(),
                _ => bail!("GGUF metadata array '{key}' is missing"),
            }
        };
        let block = meta_usize(model, "prism.hadamard.block_size")?;
        let widths = ints("prism.hadamard.sign_widths")?;
        let values = ints("prism.hadamard.sign_values")?;
        let mut signs = Vec::new();
        let mut at = 0_usize;
        for w in widths {
            let w = usize::try_from(w)?;
            let chunk = values
                .get(at..at + w)
                .context("prism.hadamard.sign_values is shorter than sign_widths")?;
            signs.push((w, chunk.iter().map(|&v| v as f32).collect()));
            at += w;
        }
        if !block.is_power_of_two() {
            bail!("Hadamard block size {block} is not a power of two");
        }
        Ok(Self { block, signs })
    }

    fn signs_for(&self, width: usize) -> &[f32] {
        self.signs
            .iter()
            .find(|(w, _)| *w == width)
            .map_or(&[][..], |(_, s)| s.as_slice())
    }

    /// In place: scale by 1/sqrt(block) after a Walsh-Hadamard butterfly on each block.
    fn transform(&self, x: &mut [f32]) {
        let scale = 1.0 / (self.block as f32).sqrt();
        for blk in x.chunks_mut(self.block) {
            let mut h = 1;
            while h < blk.len() {
                for i in (0..blk.len()).step_by(2 * h) {
                    for j in i..i + h {
                        let (a, b) = (blk[j], blk[j + h]);
                        blk[j] = a + b;
                        blk[j + h] = a - b;
                    }
                }
                h *= 2;
            }
            for v in blk {
                *v *= scale;
            }
        }
    }

    /// Input of a rotated weight: signs, then the transform.
    fn rotate(&self, x: &[f32]) -> Vec<f32> {
        let mut y: Vec<f32> = x
            .iter()
            .zip(self.signs_for(x.len()))
            .map(|(a, b)| a * b)
            .collect();
        self.transform(&mut y);
        y
    }

    /// Undoes `rotate` (the embedding rows are stored rotated).
    fn unrotate(&self, x: &mut [f32]) {
        self.transform(x);
        let signs = self.signs_for(x.len());
        for (a, b) in x.iter_mut().zip(signs) {
            *a *= b;
        }
    }
}

fn rms_norm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let s = 1.0 / (ms + eps).sqrt();
    for ((o, v), g) in out.iter_mut().zip(x).zip(w) {
        *o = v * s * g;
    }
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

impl Qwen35Model {
    /// Opens `path` (GGUF or `.epiph`) and wires every tensor.
    pub fn load(path: &Path) -> Result<Self> {
        let model = crate::parser::ModelImporter::import(path)
            .with_context(|| format!("Failed to import {path:?}"))?;
        let config = Qwen35Config::from_model(&model)?;
        let find = |name: &str| -> Result<&TensorIR> {
            model
                .tensors
                .iter()
                .find(|t| t.name == name)
                .with_context(|| format!("Tensor '{name}' not found"))
        };
        // `.epiph` matrices are copied into `arena`; GGUF matrices stay in the mapped file.
        let mut arena = crate::epiph::is_epiph(path).then(Vec::new);
        let mut mat = |name: &str, cols: usize| -> Result<Mat> {
            let t = find(name)?;
            let src = t
                .source
                .as_ref()
                .with_context(|| format!("Tensor '{name}' has no file payload"))?;
            let rows = t.numel / cols;
            let dtype = t.original_dtype.as_str();
            if let Some(ty) = quant_type(dtype) {
                let (block, size) = (ty.block_size(), ty.type_size());
                if !cols.is_multiple_of(block) || !t.numel.is_multiple_of(cols) {
                    bail!("Tensor '{name}' ({dtype}) does not split into rows of {cols}");
                }
                let want = rows * (cols / block) * size;
                if usize::try_from(src.byte_len)? != want {
                    bail!(
                        "Tensor '{name}' ({dtype}) has {} bytes, expected {want}",
                        src.byte_len
                    );
                }
                let off = place(t, arena.as_mut())?;
                return Ok(Mat::Quant {
                    ty,
                    off,
                    rows,
                    cols,
                });
            }
            match dtype {
                "Q2_0" => Ok(Mat::Q2 {
                    off: place(t, arena.as_mut())?,
                    rows,
                    cols,
                }),
                "Q4_0" => Ok(Mat::Q4 {
                    off: place(t, arena.as_mut())?,
                    rows,
                    cols,
                }),
                "F32" => Ok(Mat::F32 {
                    data: crate::inference::weights::read_tensor_f32(t)?,
                    rows,
                    cols,
                }),
                other => bail!("Tensor '{name}' has unsupported type {other}"),
            }
        };
        let vec = |name: &str| -> Result<Vec<f32>> {
            crate::inference::weights::read_tensor_f32(find(name)?)
        };

        let c = &config;
        let embd = mat("token_embd.weight", c.hidden)?;
        let output =
            mat("output.weight", c.hidden).or_else(|_| mat("token_embd.weight", c.hidden))?;
        let ffn = find("blk.0.ffn_gate.weight")?.numel / c.hidden;
        let mut layers = Vec::with_capacity(c.layers);
        for il in 0..c.layers {
            let n = |s: &str| format!("blk.{il}.{s}");
            let mixer = if find(&n("ssm_a")).is_ok() {
                Mixer::Ssm(Ssm {
                    qkv: mat(&n("attn_qkv.weight"), c.hidden)?,
                    gate: mat(&n("attn_gate.weight"), c.hidden)?,
                    alpha: mat(&n("ssm_alpha.weight"), c.hidden)?,
                    beta: mat(&n("ssm_beta.weight"), c.hidden)?,
                    out: mat(&n("ssm_out.weight"), c.inner)?,
                    conv: vec(&n("ssm_conv1d.weight"))?,
                    dt_bias: vec(&n("ssm_dt.bias"))?,
                    a: vec(&n("ssm_a"))?,
                    norm: vec(&n("ssm_norm.weight"))?,
                })
            } else {
                Mixer::Attn(Attn {
                    q: mat(&n("attn_q.weight"), c.hidden)?,
                    k: mat(&n("attn_k.weight"), c.hidden)?,
                    v: mat(&n("attn_v.weight"), c.hidden)?,
                    o: mat(&n("attn_output.weight"), c.heads * c.head_dim)?,
                    q_norm: vec(&n("attn_q_norm.weight"))?,
                    k_norm: vec(&n("attn_k_norm.weight"))?,
                })
            };
            layers.push(Layer {
                attn_norm: vec(&n("attn_norm.weight"))?,
                post_norm: vec(&n("post_attention_norm.weight"))?,
                mixer,
                gate: mat(&n("ffn_gate.weight"), c.hidden)?,
                up: mat(&n("ffn_up.weight"), c.hidden)?,
                down: mat(&n("ffn_down.weight"), ffn)?,
            });
        }
        let ml = c.layers;
        let nm = |s: &str| format!("blk.{ml}.{s}");
        let mtp = if find(&nm("nextn.eh_proj.weight")).is_ok() {
            Some(MtpBlock {
                eh_proj: mat(&nm("nextn.eh_proj.weight"), 2 * c.hidden)?,
                enorm: vec(&nm("nextn.enorm.weight"))?,
                hnorm: vec(&nm("nextn.hnorm.weight"))?,
                head_norm: vec(&nm("nextn.shared_head_norm.weight"))?,
                attn_norm: vec(&nm("attn_norm.weight"))?,
                post_norm: vec(&nm("post_attention_norm.weight"))?,
                q: mat(&nm("attn_q.weight"), c.hidden)?,
                k: mat(&nm("attn_k.weight"), c.hidden)?,
                v: mat(&nm("attn_v.weight"), c.hidden)?,
                o: mat(&nm("attn_output.weight"), c.heads * c.head_dim)?,
                q_norm: vec(&nm("attn_q_norm.weight"))?,
                k_norm: vec(&nm("attn_k_norm.weight"))?,
                gate: mat(&nm("ffn_gate.weight"), c.hidden)?,
                up: mat(&nm("ffn_up.weight"), c.hidden)?,
                down: mat(&nm("ffn_down.weight"), ffn)?,
            })
        } else {
            None
        };
        let w = match arena {
            Some(bytes) => Weights::Owned(bytes),
            None => {
                let file = File::open(path).with_context(|| format!("Failed to open {path:?}"))?;
                // Safety: the map is read-only and the file is not modified while the model is loaded.
                Weights::Map(unsafe { Mmap::map(&file)? })
            }
        };
        #[allow(clippy::cast_possible_truncation)]
        let advice = |key: &str, other: f32| {
            meta_num(&model, &format!("general.sampling.{key}")).map_or(other, |v| v as f32)
        };
        let filters = SamplerConfig {
            top_k: meta_usize(&model, "general.sampling.top_k").unwrap_or(40),
            top_p: advice("top_p", 0.95),
            min_p: advice("min_p", 0.05),
            ..SamplerConfig::default()
        };
        Ok(Self {
            filters,
            mtp,
            had: Hadamard::from_model(&model)?,
            out_norm: vec("output_norm.weight")?,
            config,
            w,
            embd,
            output,
            layers,
        })
    }

    /// Fresh, empty state.
    pub fn new_state(&self) -> Qwen35State {
        let c = &self.config;
        let channels = c.inner + 2 * c.k_groups * c.state_size;
        let vd = c.inner / c.v_heads;
        Qwen35State {
            pos: 0,
            conv: self
                .layers
                .iter()
                .map(|l| match l.mixer {
                    Mixer::Ssm(_) => vec![0.0; (c.conv_kernel - 1) * channels],
                    Mixer::Attn(_) => Vec::new(),
                })
                .collect(),
            delta: self
                .layers
                .iter()
                .map(|l| match l.mixer {
                    Mixer::Ssm(_) => vec![0.0; c.v_heads * vd * c.state_size],
                    Mixer::Attn(_) => Vec::new(),
                })
                .collect(),
            keys: vec![Vec::new(); self.layers.len()],
            values: vec![Vec::new(); self.layers.len()],
        }
    }

    /// Feeds one token and returns the logits of the next one.
    pub fn forward(&self, st: &mut Qwen35State, token: u32) -> Result<Vec<f32>> {
        let c = &self.config;
        let t = token as usize;
        if t >= self.embd.rows() {
            bail!("Token {token} is outside the vocabulary");
        }
        let mut x = vec![0.0_f32; c.hidden];
        self.embd.row_into(&self.w, t, &mut x)?;
        self.had.unrotate(&mut x);
        let mut h = vec![0.0_f32; c.hidden];
        for (il, layer) in self.layers.iter().enumerate() {
            rms_norm(&x, &layer.attn_norm, c.eps, &mut h);
            let mixed = match &layer.mixer {
                Mixer::Ssm(s) => self.ssm_layer(s, st, il, &h),
                Mixer::Attn(a) => self.attn_layer(a, st, il, &h),
            };
            for (xi, m) in x.iter_mut().zip(&mixed) {
                *xi += m;
            }
            rms_norm(&x, &layer.post_norm, c.eps, &mut h);
            let ffn = layer.gate.rows();
            let (mut g, mut u) = (vec![0.0; ffn], vec![0.0; ffn]);
            let hr = self.had.rotate(&h);
            layer.gate.matvec(&self.w, &hr, &mut g);
            layer.up.matvec(&self.w, &hr, &mut u);
            for (gi, ui) in g.iter_mut().zip(&u) {
                *gi = silu(*gi) * ui;
            }
            let mut d = vec![0.0; c.hidden];
            layer.down.matvec(&self.w, &self.had.rotate(&g), &mut d);
            for (xi, m) in x.iter_mut().zip(&d) {
                *xi += m;
            }
        }
        st.pos += 1;
        rms_norm(&x, &self.out_norm, c.eps, &mut h);
        let mut logits = vec![0.0; self.output.rows()];
        self.output
            .matvec(&self.w, &self.had.rotate(&h), &mut logits);
        Ok(logits)
    }

    fn ssm_layer(&self, s: &Ssm, st: &mut Qwen35State, il: usize, x: &[f32]) -> Vec<f32> {
        let c = &self.config;
        let kd = c.state_size;
        let vh = c.v_heads;
        let vd = c.inner / vh;
        let channels = c.inner + 2 * c.k_groups * kd;
        let ks = c.conv_kernel;
        let (mut qkv, mut z) = (vec![0.0; channels], vec![0.0; c.inner]);
        let xr = self.had.rotate(x);
        s.qkv.matvec(&self.w, &xr, &mut qkv);
        s.gate.matvec(&self.w, &xr, &mut z);
        let (mut alpha, mut beta) = (vec![0.0; vh], vec![0.0; vh]);
        s.alpha.matvec(&self.w, x, &mut alpha);
        s.beta.matvec(&self.w, x, &mut beta);

        // depthwise causal conv over [3 previous inputs, current input], then SiLU
        let conv_state = &mut st.conv[il];
        let mut mixed = vec![0.0_f32; channels];
        for (ch, m) in mixed.iter_mut().enumerate() {
            let mut acc = s.conv[ch * ks + (ks - 1)] * qkv[ch];
            for k in 0..ks - 1 {
                acc += s.conv[ch * ks + k] * conv_state[k * channels + ch];
            }
            *m = silu(acc);
        }
        conv_state.copy_within(channels.., 0);
        conv_state[(ks - 2) * channels..].copy_from_slice(&qkv);

        let (q_all, rest) = mixed.split_at_mut(c.k_groups * kd);
        let (k_all, v_all) = rest.split_at_mut(c.k_groups * kd);
        for grp in q_all.chunks_mut(kd).chain(k_all.chunks_mut(kd)) {
            let n = grp.iter().map(|v| v * v).sum::<f32>().sqrt().max(c.eps);
            for v in grp {
                *v /= n;
            }
        }

        let scale = 1.0 / (kd as f32).sqrt();
        let state = &mut st.delta[il];
        let mut out = vec![0.0_f32; c.inner];
        for hd in 0..vh {
            let g = (softplus(alpha[hd] + s.dt_bias[hd]) * s.a[hd]).exp();
            let b = sigmoid(beta[hd]);
            let kh = hd % c.k_groups; // value heads are stored tiled over the key heads
            let q = &q_all[kh * kd..(kh + 1) * kd];
            let k = &k_all[kh * kd..(kh + 1) * kd];
            let v = &v_all[hd * vd..(hd + 1) * vd];
            let sm = &mut state[hd * vd * kd..(hd + 1) * vd * kd];
            let o = &mut out[hd * vd..(hd + 1) * vd];
            for j in 0..vd {
                let row = &mut sm[j * kd..(j + 1) * kd];
                let mut sk = 0.0;
                for (r, ki) in row.iter_mut().zip(k) {
                    *r *= g;
                    sk += *r * ki;
                }
                let d = (v[j] - sk) * b;
                let mut acc = 0.0;
                for ((r, ki), qi) in row.iter_mut().zip(k).zip(q) {
                    *r += ki * d;
                    acc += *r * qi * scale;
                }
                o[j] = acc;
            }
            // gated RMS norm: silu(z) * rmsnorm(o)
            let mut normed = vec![0.0; vd];
            rms_norm(o, &s.norm, c.eps, &mut normed);
            for (j, nv) in normed.iter().enumerate() {
                o[j] = silu(z[hd * vd + j]) * nv;
            }
        }
        let mut y = vec![0.0; c.hidden];
        // the stored output projection reads value heads in grouped order (gdn_v_grouped)
        let rep = vh / c.k_groups;
        let mut grouped = vec![0.0_f32; c.inner];
        for r in 0..rep {
            for k in 0..c.k_groups {
                let (from, to) = ((r * c.k_groups + k) * vd, (k * rep + r) * vd);
                grouped[to..to + vd].copy_from_slice(&out[from..from + vd]);
            }
        }
        s.out.matvec(&self.w, &self.had.rotate(&grouped), &mut y);
        y
    }

    fn attn_layer(&self, a: &Attn, st: &mut Qwen35State, il: usize, x: &[f32]) -> Vec<f32> {
        let c = &self.config;
        let (hd, nh, nkv) = (c.head_dim, c.heads, c.kv_heads);
        let kv_dim = nkv * hd;
        let (mut qg, mut k, mut v) = (vec![0.0; nh * hd * 2], vec![0.0; kv_dim], vec![0.0; kv_dim]);
        let xr = self.had.rotate(x);
        a.q.matvec(&self.w, &xr, &mut qg);
        a.k.matvec(&self.w, &xr, &mut k);
        a.v.matvec(&self.w, &xr, &mut v);

        let mut q = vec![0.0; nh * hd];
        let mut gate = vec![0.0; nh * hd];
        for h in 0..nh {
            rms_norm(
                &qg[h * 2 * hd..h * 2 * hd + hd],
                &a.q_norm,
                c.eps,
                &mut q[h * hd..(h + 1) * hd],
            );
            gate[h * hd..(h + 1) * hd].copy_from_slice(&qg[h * 2 * hd + hd..(h + 1) * 2 * hd]);
        }
        let mut kn = vec![0.0; kv_dim];
        for h in 0..nkv {
            rms_norm(
                &k[h * hd..(h + 1) * hd],
                &a.k_norm,
                c.eps,
                &mut kn[h * hd..(h + 1) * hd],
            );
        }
        self.rope(&mut q, nh, st.pos);
        self.rope(&mut kn, nkv, st.pos);
        st.keys[il].extend_from_slice(&kn);
        st.values[il].extend_from_slice(&v);

        let n = st.keys[il].len() / kv_dim;
        let group = nh / nkv;
        let scale = 1.0 / (hd as f32).sqrt();
        let mut ctx = vec![0.0_f32; nh * hd];
        for h in 0..nh {
            let kvh = h / group;
            let qh = &q[h * hd..(h + 1) * hd];
            let mut scores: Vec<f32> = (0..n)
                .map(|p| {
                    let kk = &st.keys[il][p * kv_dim + kvh * hd..p * kv_dim + (kvh + 1) * hd];
                    qh.iter().zip(kk).map(|(a, b)| a * b).sum::<f32>() * scale
                })
                .collect();
            let m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0;
            for s in &mut scores {
                *s = (*s - m).exp();
                sum += *s;
            }
            let o = &mut ctx[h * hd..(h + 1) * hd];
            for (p, s) in scores.iter().enumerate() {
                let vv = &st.values[il][p * kv_dim + kvh * hd..p * kv_dim + (kvh + 1) * hd];
                for (oi, vi) in o.iter_mut().zip(vv) {
                    *oi += s / sum * vi;
                }
            }
            for (oi, gi) in o.iter_mut().zip(&gate[h * hd..(h + 1) * hd]) {
                *oi *= sigmoid(*gi);
            }
        }
        let mut y = vec![0.0; c.hidden];
        a.o.matvec(&self.w, &self.had.rotate(&ctx), &mut y);
        y
    }

    /// Rotary embedding on the first `rope_dims` of each head, pairing `i` with `i + n/2`.
    /// With text-only input all three multi-rope position streams are equal, so the section
    /// split does not change the result.
    fn rope(&self, x: &mut [f32], heads: usize, pos: usize) {
        let c = &self.config;
        let n = c.rope_dims;
        for h in 0..heads {
            let base = h * c.head_dim;
            for i in 0..n / 2 {
                // f32 angles lose the fast rotations at long positions
                let theta = pos as f64 * f64::from(c.rope_base).powf(-2.0 * i as f64 / n as f64);
                let (sn, cs) = (theta.sin() as f32, theta.cos() as f32);
                let (a, b) = (x[base + i], x[base + i + n / 2]);
                x[base + i] = a * cs - b * sn;
                x[base + i + n / 2] = a * sn + b * cs;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dequant_block_decodes_mxfp4_in_gguf_layout() {
        let vals: Vec<f32> = (0..32).map(|i| (i as f32 - 15.5) * 0.1).collect();
        let blk = crate::engine::nvfp4::Mxfp4Block::quantize(&vals)
            .unwrap()
            .to_bytes();
        let mut out = [0.0_f32; 32];
        dequant_block(GgmlType::MXFP4, &blk, &mut out).unwrap();
        let max_err = vals
            .iter()
            .zip(&out)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(max_err < 0.5, "max error {max_err}");
        assert!(dequant_block(GgmlType::MXFP4, &blk[..16], &mut out).is_err());
    }

    #[test]
    fn hadamard_rotation_is_undone_by_unrotate() {
        let signs: Vec<f32> = (0..2048)
            .map(|i| if i % 3 == 0 { -1.0 } else { 1.0 })
            .collect();
        let h = Hadamard {
            block: 1024,
            signs: vec![(2048, signs)],
        };
        let x: Vec<f32> = (0..2048).map(|i| (i as f32 * 0.37).sin()).collect();
        let mut y = h.rotate(&x);
        let norm = |v: &[f32]| v.iter().map(|a| a * a).sum::<f32>();
        assert!(
            (norm(&x) - norm(&y)).abs() < 1e-2,
            "rotation keeps the norm"
        );
        h.unrotate(&mut y);
        // unrotate is H then signs; rotate is signs then H, so applying both restores x
        for (a, b) in x.iter().zip(&y) {
            assert!((a - b).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod epiph_tests {
    use super::*;
    use crate::epiph::{Encoding, PackOptions};
    use crate::ir::tensor::{SourceEncoding, TensorSource};

    /// A `.epiph` written by the repo's writer (deflated payloads) loads its matrices into the
    /// owned arena: each `place` returns the offset of the stored bytes it copied.
    #[test]
    fn epiph_matrices_are_copied_into_the_arena() {
        let dir = tempfile::tempdir().unwrap();
        let (model_dir, _) = crate::cli::evaluate::tests::synthetic_checkpoint(dir.path());
        let mut ir = crate::parser::ModelImporter::import(&model_dir).unwrap();
        // two Q8_0 matrices of 4 blocks each; a repeating pattern so the payload deflates
        let blocks: Vec<u8> = (0..34 * 4).map(|i| (i % 7) as u8).collect();
        let mut tensors = Vec::new();
        for name in ["blk.0.a.weight", "blk.0.b.weight"] {
            let path = dir.path().join(format!("{name}.raw"));
            std::fs::write(&path, &blocks).unwrap();
            let mut t = TensorIR::new(name.into(), vec![4, 32], "Q8_0".into(), blocks.len());
            t.source = Some(TensorSource {
                path,
                byte_offset: 0,
                byte_len: blocks.len() as u64,
                encoding: SourceEncoding::Identity,
            });
            tensors.push(t);
        }
        ir.tensors = tensors;
        let out = dir.path().join("model.epiph");
        let options = PackOptions {
            compress: Some(Encoding::Deflate),
            created_unix: Some(0),
            ..PackOptions::default()
        };
        crate::epiph::write(&ir, &options, &out).unwrap();

        let (back, _) = crate::epiph::read(&out).unwrap();
        let mut arena = Vec::new();
        let first = place(&back.tensors[0], Some(&mut arena)).unwrap();
        let second = place(&back.tensors[1], Some(&mut arena)).unwrap();
        assert_eq!(first, 0);
        assert_eq!(second, blocks.len());
        assert_eq!(&arena[first..first + blocks.len()], &blocks[..]);
        assert_eq!(&arena[second..], &blocks[..]);
        assert_eq!(quant_type("Q8_0"), Some(GgmlType::Q8_0));
        assert_eq!(quant_type("Q2_0"), None);
    }

    /// The dispatch-free CPU decode of a Q8_0 block matches the parser's unpacker exactly.
    #[test]
    fn cpu_block_decode_matches_the_parser() {
        let blk: Vec<u8> = (0..34).map(|i| (i * 11 % 200) as u8).collect();
        let mut out = [0.0_f32; 32];
        dequant_block(GgmlType::Q8_0, &blk, &mut out).unwrap();
        assert_eq!(out, GgufBlockDecoder::unpack_q8_0(&blk).unwrap());
        assert!(dequant_block(GgmlType::Q8_0, &blk[..33], &mut out).is_err());
    }
}
