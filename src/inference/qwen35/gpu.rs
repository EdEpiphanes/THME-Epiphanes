// SPDX-License-Identifier: AGPL-3.0-only
//! CUDA decode path for the Qwen3.5 hybrid (Bonsai): packed `Q2_0` weights stay packed in VRAM,
//! every layer op runs on the device, only the chosen token comes back to the host.

pub use super::Q2Layout;
use super::{ternary, Mat, Mixer, Qwen35Config, Qwen35Model, Weights};
use crate::inference::gpu::quants::{self, QuantMat};
use crate::inference::sampler::{MirostatMode, SamplerConfig};
use anyhow::{anyhow, bail, Context, Result};
use cudarc::driver::{
    sys as driver_sys, CudaContext, CudaFunction, CudaGraph, CudaSlice, CudaStream, CudaView,
    CudaViewMut, LaunchConfig, PinnedHostSlice, PushKernelArg,
};
use cudarc::nvrtc::Ptx;
use std::sync::Arc;

/// Most positions the KV cache can be opened with. `attn_rows` (heads of 256 values) keeps no list of
/// scores; for other sizes a split-K chunk of `limit / SPLITS` scores (32 KB) must fit in the 48 KB of
/// shared memory a block may ask for.
fn ctx_limit(c: &Qwen35Config) -> usize {
    c.context
        .min(if c.head_dim == 256 { 262_144 } else { 65_536 })
}

/// VRAM left free when the cache is sized, for captured graphs and for other programs.
const SPARE: usize = 512 << 20;

/// What the KV cache can be sized with, once everything else is on the device.
#[derive(Debug, Clone, Copy)]
pub struct Room {
    /// Most positions the model and the kernels allow.
    pub limit: usize,
    /// Positions that fit the free VRAM with each of [`KV_BITS`].
    pub fits: [usize; 3],
}

/// Bits of a cached key and of a cached value, from the most exact format to the smallest one. The
/// formats with 4 bits need heads of 256 values.
pub const KV_BITS: [[usize; 2]; 3] = [[8, 8], [8, 4], [4, 4]];
/// Positions held when the caller names no context size.
pub const DEFAULT_CTX: usize = 4096;
/// Longest context the one-block-per-head kernel can score (32 KB shared); above it split-K is
/// always used.
const SINGLE_MAX: usize = 8192;
/// Split-K attention: most key ranges per head for a prompt chunk. `attn_split` keeps up to
/// `SPLIT_MIN` keys in one range.
const SPLITS: usize = 8;
const SPLIT_MIN: usize = 512;
/// Ranges for up to `VMAX` tokens: few rows, so more ranges keep the whole GPU reading.
const SPLITS_FEW: usize = 16;
/// Rows (token, query head) that share one cache read in `attn_rows` (`MT` in the kernel).
const ATTN_ROWS: usize = 32;
/// Prompt tokens processed per weight read during prefill.
const PB: usize = 128;
/// Most tokens a verify pass scores at once.
const VMAX: usize = 4;
/// Deepest MTP draft: a verify pass of `depth + 1` tokens must fit in `VMAX`.
pub const MTP_DEPTH_MAX: usize = VMAX - 1;

enum GMat {
    /// [`GMat::Tern`] in page-locked host memory (parts `a`, `b`, `c` one after the other), for a
    /// table the GPU reads one row at a time: about 1 KB over PCIe per token, no VRAM.
    TernHost {
        /// Owns the memory; asking it for its address waits on an event, which a graph capture
        /// forbids, so `at` keeps the device addresses of `a`, `b` and `c`.
        _mem: PinnedHostSlice<u32>,
        at: [u64; 3],
        rows: usize,
        cols: usize,
    },
    /// Three-value weights in seven words per 128 values (see [`super::ternary`]).
    Tern {
        a: CudaSlice<u32>,
        b: CudaSlice<u32>,
        c: CudaSlice<u32>,
        rows: usize,
        cols: usize,
    },
    Q2R {
        codes: CudaSlice<u32>,
        scales: CudaSlice<u16>,
        rows: usize,
        cols: usize,
    },
    Q2 {
        buf: CudaSlice<u8>,
        rows: usize,
        cols: usize,
    },
    /// Q4_0 (32 values per 18 bytes): only the MTP block uses it.
    Q4 {
        buf: CudaSlice<u8>,
        rows: usize,
        cols: usize,
    },
    F32 {
        buf: CudaSlice<f32>,
        rows: usize,
        cols: usize,
    },
    /// Any other GGML block type, dequantized by its kernel (see `gpu/quants.rs`).
    Quant(QuantMat),
}

impl GMat {
    fn rows(&self) -> usize {
        match self {
            GMat::Tern { rows, .. }
            | GMat::TernHost { rows, .. }
            | GMat::Q2 { rows, .. }
            | GMat::Q2R { rows, .. }
            | GMat::Q4 { rows, .. }
            | GMat::F32 { rows, .. } => *rows,
            GMat::Quant(q) => q.rows(),
        }
    }
}

struct GSsm {
    qkv: GMat,
    gate: GMat,
    alpha: GMat,
    beta: GMat,
    out: GMat,
    conv: CudaSlice<f32>,
    dt_bias: CudaSlice<f32>,
    a: CudaSlice<f32>,
    norm: CudaSlice<f32>,
    conv_state: CudaSlice<f32>,
    delta: CudaSlice<f32>,
    /// Inputs of the last verify pass (see [`VerifyLog`]); only with an MTP block.
    log: Option<CudaSlice<f32>>,
}

struct GAttn {
    q: GMat,
    k: GMat,
    v: GMat,
    o: GMat,
    q_norm: CudaSlice<f32>,
    k_norm: CudaSlice<f32>,
    kcache: CudaSlice<i8>,
    vcache: CudaSlice<i8>,
}

enum GMixer {
    Ssm(Box<GSsm>),
    Attn(Box<GAttn>),
}

/// The multi-token-prediction block on the device: drafts the token after the next one.
struct GMtp {
    eh_proj: GMat,
    enorm: CudaSlice<f32>,
    hnorm: CudaSlice<f32>,
    head_norm: CudaSlice<f32>,
    attn_norm: CudaSlice<f32>,
    post_norm: CudaSlice<f32>,
    attn: GAttn,
    gate: GMat,
    up: GMat,
    down: GMat,
}

/// Copy of every recurrent layer's state at one position (attention KV rows below `pos` stay put).
struct Snapshot {
    pos: usize,
    /// Hidden state of the last token before `pos` (the MTP block's other input).
    hidden: CudaSlice<f32>,
    states: Vec<(Vec<f32>, Vec<f32>)>,
}

struct GLayer {
    attn_norm: CudaSlice<f32>,
    post_norm: CudaSlice<f32>,
    mixer: GMixer,
    gate: GMat,
    up: GMat,
    down: GMat,
}

struct Funcs {
    q2_matvec: CudaFunction,
    q2_matmul: CudaFunction,
    q2r_matmul: CudaFunction,
    q4_matmul: CudaFunction,
    q2_matvec_n: CudaFunction,
    quant_act: CudaFunction,
    q2_dp4a_n: CudaFunction,
    q2r_dp4a_n: CudaFunction,
    q2r_dp4a_n2: CudaFunction,
    q2r_dp4a_n4: CudaFunction,
    q2r_matvec: CudaFunction,
    q2r_row: CudaFunction,
    f32_matvec: CudaFunction,
    q2_row: CudaFunction,
    hadamard: CudaFunction,
    rms_norm_rows: CudaFunction,
    add_inplace: CudaFunction,
    silu_mul: CudaFunction,
    ssm_conv: CudaFunction,
    l2_norm_rows: CudaFunction,
    delta_step: CudaFunction,
    ssm_conv_n: CudaFunction,
    l2_norm_n: CudaFunction,
    delta_chunk: CudaFunction,
    delta_commit: CudaFunction,
    q2r_imma: CudaFunction,
    q2r_mmq: CudaFunction,
    tern_row: CudaFunction,
    tern_dp4a: CudaFunction,
    tern_mmq: CudaFunction,
    sum_parts: CudaFunction,
    f32_matmul_n: CudaFunction,
    attn_prep: CudaFunction,
    attn_decode: CudaFunction,
    attn_split: CudaFunction,
    /// In the order of [`KV_BITS`].
    attn_rows: [CudaFunction; 3],
    attn_merge: CudaFunction,
    nll: CudaFunction,
    pick: CudaFunction,
    inc_pos: CudaFunction,
}

/// Split-K partials: max and sum per (head, split), weighted values per (head, split, dim).
struct SplitBufs {
    m: CudaSlice<f32>,
    s: CudaSlice<f32>,
    acc: CudaSlice<f32>,
}

struct Scratch {
    x: CudaSlice<f32>,
    h: CudaSlice<f32>,
    hr: CudaSlice<f32>,
    qkv: CudaSlice<f32>,
    z: CudaSlice<f32>,
    alpha: CudaSlice<f32>,
    beta: CudaSlice<f32>,
    conv_out: CudaSlice<f32>,
    grouped: CudaSlice<f32>,
    grouped_r: CudaSlice<f32>,
    mixed: CudaSlice<f32>,
    g: CudaSlice<f32>,
    u: CudaSlice<f32>,
    g_r: CudaSlice<f32>,
    qg: CudaSlice<f32>,
    k: CudaSlice<f32>,
    v: CudaSlice<f32>,
    q: CudaSlice<f32>,
    gate: CudaSlice<f32>,
    ctx: CudaSlice<f32>,
    d: CudaSlice<f32>,
    logits: CudaSlice<f32>,
    token: CudaSlice<i32>,
    pos: CudaSlice<i32>,
    toks: CudaSlice<i32>,
    posv: CudaSlice<i32>,
    /// Output-normed hidden state of every token of the last pass (feeds the MTP block).
    mh: CudaSlice<f32>,
    /// Hidden state paired with each MTP input token.
    mhs: CudaSlice<f32>,
    /// Hidden state of the token before the current prompt chunk.
    ph: CudaSlice<f32>,
    /// MTP input: [embedding norm, hidden norm] per token.
    cat: CudaSlice<f32>,
    dtok: CudaSlice<i32>,
    /// Positions of the drafts of one cycle.
    dpos: CudaSlice<i32>,
    dlogits: CudaSlice<f32>,
    /// Logits of every row of a verify pass.
    vlog: CudaSlice<f32>,
    /// The token chosen after each of those rows, then the drafts of the cycle.
    vtok: CudaSlice<i32>,
    /// How tokens are chosen (`PickCfg` in the kernel file); zeros mean greedy.
    how: CudaSlice<u32>,
    sp: SplitBufs,
}

/// Qwen3.5 model resident on the GPU.
pub struct Qwen35Gpu {
    cfg: Qwen35Config,
    stream: Arc<CudaStream>,
    f: Funcs,
    embd: GMat,
    output: GMat,
    out_norm: CudaSlice<f32>,
    signs: Vec<(usize, CudaSlice<f32>)>,
    layers: Vec<GLayer>,
    s: Scratch,
    pos: usize,
    graph: Option<CudaGraph>,
    /// Captured passes of the speculative loop: MTP draft over 1..=VMAX rows (slots 0..=3), then
    /// verify over 2..=VMAX rows (slots 4..=6).
    xg: [Option<CudaGraph>; 7 + VMAX],
    snap: Option<Snapshot>,
    mtp: Option<GMtp>,
    q8: Q8,
    int8: bool,
    mtp_on: bool,
    /// Drafts per speculative cycle, 1..=`MTP_DEPTH_MAX`.
    depth: usize,
    /// Accepted drafts whose MTP cache entries are still to be written (they ride along with the
    /// next draft pass).
    owed: Vec<u32>,
    /// The next token when the host already knows it, as after a speculative cycle.
    chosen: Option<u32>,
    /// Row of `s.mh` holding the last fed token's hidden state.
    last_row: usize,
    /// Split-K FlashDecode for the attention layers (`calculus::Options::split_k_decode`).
    split_k: bool,
    /// Positions the KV cache holds.
    max_ctx: usize,
    /// Bits of a cached key and of a cached value.
    bits: [usize; 2],
    /// Rotary frequencies ([`rope_turns`]).
    turn: CudaSlice<u64>,
}

/// Int8 copy of an activation vector (one scale per 64 values) for the dp4a matvec.
struct Q8 {
    qx: CudaSlice<i8>,
    sx: CudaSlice<f32>,
    sq: CudaSlice<i32>,
    /// Partial results of a matrix split by columns (see [`mmq_parts`]).
    part: CudaSlice<f32>,
    /// `tern_mmq` blocks the GPU runs at once: one per SM.
    slots: usize,
}

/// Values [`Q8::part`] holds: 26 MB, five parts of the widest state input for [`PB`] tokens.
const PART_LEN: usize = 5 * 10_240 * PB;

/// Into how many column ranges to split a matrix of `blocks` row tiles and `groups` groups, so that
/// the last round of blocks is not mostly empty. A round costs the groups each block walks.
fn mmq_parts(blocks: usize, groups: usize, slots: usize, most: usize) -> usize {
    let cost = |s: usize| (blocks * s).div_ceil(slots) * groups.div_ceil(s);
    // a split has to pay for adding the parts up: ask for a tenth less
    (2..=most.min(groups))
        .filter(|&s| cost(s) * 10 < cost(1) * 9)
        .min_by_key(|&s| cost(s))
        .unwrap_or(1)
}

/// Splits `Q2_0` blocks (18 bytes) into four aligned code words and an f16 scale each.
fn repack_q2(q2: &[u8]) -> (Vec<u32>, Vec<u16>) {
    let nblk = q2.len() / 18;
    let mut scales = Vec::with_capacity(nblk);
    let mut codes = Vec::with_capacity(nblk * 4);
    for blk in q2.chunks_exact(18) {
        scales.push(u16::from_le_bytes([blk[0], blk[1]]));
        for q in blk[2..].chunks_exact(4) {
            codes.push(u32::from_le_bytes([q[0], q[1], q[2], q[3]]));
        }
    }
    (codes, scales)
}

/// The token table packed into page-locked host memory; `None` when it does not pack losslessly.
fn host_table(
    ctx: &Arc<CudaContext>,
    m: &Mat,
    w: &Weights,
    layout: Q2Layout,
) -> Result<Option<GMat>> {
    let Mat::Q2 { off, rows, cols } = m else {
        return Ok(None);
    };
    if layout != Q2Layout::Ternary {
        return Ok(None);
    }
    ternary::pack(&w[*off..*off + rows * (cols / 64) * 18], *cols)
        .map(|p| tern_host(ctx, &p, *rows, *cols))
        .transpose()
}

fn tern_host(
    ctx: &Arc<CudaContext>,
    p: &ternary::Packed,
    rows: usize,
    cols: usize,
) -> Result<GMat> {
    let words = p.a.len() + p.b.len() + p.c.len();
    // Safety: every word is written below before anything reads it. Not write-combined, so the
    // device address equals the host address (unified addressing).
    let mut mem =
        unsafe { ctx.alloc_pinned_with_flags::<u32>(words, driver_sys::CU_MEMHOSTALLOC_DEVICEMAP) }
            .map_err(err("token table in RAM"))?;
    let dst = mem.as_mut_slice().map_err(err("token table in RAM"))?;
    for (d, v) in dst.iter_mut().zip(p.a.iter().chain(&p.b).chain(&p.c)) {
        *d = *v;
    }
    let a = dst.as_ptr() as u64;
    let b = a + p.a.len() as u64 * 4;
    Ok(GMat::TernHost {
        at: [a, b, b + p.b.len() as u64 * 4],
        _mem: mem,
        rows,
        cols,
    })
}

impl Q8 {
    /// Room for [`PB`] rows of up to `cols` values.
    fn new(stream: &Arc<CudaStream>, cols: usize) -> Result<Self> {
        let e = || err("alloc int8 activations");
        Ok(Self {
            qx: stream.alloc_zeros(cols * PB).map_err(e())?,
            sx: stream.alloc_zeros(cols / 64 * PB + PB).map_err(e())?,
            sq: stream.alloc_zeros(cols / 64 * PB + PB).map_err(e())?,
            part: stream.alloc_zeros(PART_LEN).map_err(e())?,
            slots: usize::try_from(
                stream
                    .context()
                    .attribute(
                        driver_sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                    )
                    .map_err(err("count SMs"))?,
            )?
            .max(1),
        })
    }
}

/// What a pass over the layers is for.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Pass {
    /// Decode step, or the last chunk of a prompt: ends in the next token.
    Next,
    /// An earlier chunk of a prompt: nobody reads its logits, so the output layer is skipped.
    Fill,
    /// Speculative verify pass: the greedy token after every row.
    Verify,
}

/// Bytes of one key or value head at one position: values of 8 or 4 bits and one f16 scale per 32.
fn kv_row_bytes(head_dim: usize, bits: usize) -> Result<usize> {
    if head_dim == 0 || !head_dim.is_multiple_of(32) {
        bail!("the native engine needs a head size that is a multiple of 32, not {head_dim}");
    }
    Ok(head_dim * bits / 8 + head_dim / 16)
}

/// Rotary frequencies in turns per position, as 64-bit fractions of a turn.
fn rope_turns(c: &Qwen35Config) -> Vec<u64> {
    let turns = |i: usize| {
        let angle = f64::from(c.rope_base).powf(-2.0 * i as f64 / c.rope_dims as f64);
        (angle / std::f64::consts::TAU * 2.0_f64.powi(64)) as u64
    };
    (0..c.rope_dims / 2).map(turns).collect()
}

/// Where a layer's verify log keeps what is needed to advance its recurrent state by the accepted
/// tokens only: the convolution inputs (the state before, then one row per token), and the inputs
/// of the state update. A few hundred KB instead of a copy of the state (3 MB) per draft.
struct VerifyLog {
    channels: usize,
    conv: usize,
    alpha: usize,
    beta: usize,
    len: usize,
}

impl VerifyLog {
    fn new(c: &Qwen35Config) -> Self {
        let channels = c.inner + 2 * c.k_groups * c.state_size;
        let conv = (c.conv_kernel - 1 + VMAX) * channels;
        let alpha = conv + VMAX * channels;
        let beta = alpha + VMAX * c.v_heads;
        Self {
            channels,
            conv,
            alpha,
            beta,
            len: beta + VMAX * c.v_heads,
        }
    }
}

/// Kernel launches shared by the main pass and the MTP block.
struct Ops<'a> {
    stream: &'a Arc<CudaStream>,
    f: &'a Funcs,
    eps: f32,
    /// Quantize activations to int8 and use dp4a for Q2_0 matvecs of up to `VMAX` tokens.
    int8: bool,
    q8: &'a Q8,
}

impl Ops<'_> {
    fn hadamard(
        &self,
        bn: usize,
        src: &CudaSlice<f32>,
        sign: &CudaSlice<f32>,
        dst: &mut CudaSlice<f32>,
        width: usize,
        after: i32,
    ) -> Result<()> {
        let w32 = i32::try_from(width)?;
        let mut b = self.stream.launch_builder(&self.f.hadamard);
        b.arg(src).arg(sign).arg(dst).arg(&after).arg(&w32);
        unsafe { b.launch(cfg1(bn * width / 1024, 512)) }.map_err(err("hadamard"))?;
        Ok(())
    }

    /// Chooses the token after each of `n` rows of logits; `pos` holds the rows' positions.
    fn pick(
        &self,
        n: usize,
        logits: &CudaView<'_, f32>,
        pos: &CudaView<'_, i32>,
        how: &CudaSlice<u32>,
        out: &mut CudaViewMut<'_, i32>,
    ) -> Result<()> {
        let vocab = i32::try_from(logits.len() / n)?;
        let mut b = self.stream.launch_builder(&self.f.pick);
        b.arg(logits).arg(&vocab).arg(pos).arg(how).arg(out);
        unsafe { b.launch(cfg1(n, 1024)) }.map_err(err("pick"))?;
        Ok(())
    }

    /// y[t] = m . x[t] for t < bn; token-major buffers with stride cols / rows.
    fn mm(&self, bn: usize, m: &GMat, x: &CudaSlice<f32>, y: &mut CudaSlice<f32>) -> Result<()> {
        let (stream, f) = (self.stream, self.f);
        let (rows, cols) = match m {
            GMat::Tern { rows, cols, .. }
            | GMat::TernHost { rows, cols, .. }
            | GMat::Q2 { rows, cols, .. }
            | GMat::Q2R { rows, cols, .. }
            | GMat::Q4 { rows, cols, .. }
            | GMat::F32 { rows, cols, .. } => (*rows, *cols),
            GMat::Quant(q) => (q.rows(), q.cols()),
        };
        let (r32, c32) = (i32::try_from(rows)?, i32::try_from(cols)?);
        if let GMat::Quant(q) = m {
            let xv = x.slice(0..bn * cols);
            let mut yv = y.slice_mut(0..bn * rows);
            q.matmat(stream, bn, &xv, &mut yv)?;
            return Ok(());
        }
        if let GMat::Tern { a, b: wb, c, .. } = m {
            // int8 activations only: there is no float path for this layout
            let q8 = self.q8;
            let n32 = i32::try_from(bn)?;
            let xs = x.slice(0..bn * cols);
            let mut b = stream.launch_builder(&f.quant_act);
            let swap = i32::from(bn <= VMAX);
            b.arg(&xs)
                .arg(&q8.qx)
                .arg(&q8.sx)
                .arg(&q8.sq)
                .arg(&c32)
                .arg(&swap);
            let cfg = LaunchConfig {
                grid_dim: (u32::try_from(cols / 64)?, u32::try_from(bn)?, 1),
                block_dim: (64, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe { b.launch(cfg) }.map_err(err("quant_act"))?;
            if bn > VMAX {
                let (blocks, groups) = (rows.div_ceil(256), cols / ternary::GROUP);
                let parts = mmq_parts(blocks, groups, q8.slots, (PART_LEN / (bn * rows)).min(8));
                let span = i32::try_from(groups.div_ceil(parts))?;
                let cfg = LaunchConfig {
                    grid_dim: (
                        u32::try_from(blocks)?,
                        u32::try_from(bn.div_ceil(128))?,
                        u32::try_from(parts)?,
                    ),
                    block_dim: (512, 1, 1),
                    shared_mem_bytes: 0,
                };
                let len = bn * rows;
                let mut ys = y.slice_mut(0..len);
                let mut b = stream.launch_builder(&f.tern_mmq);
                b.arg(a).arg(wb).arg(c).arg(&q8.qx).arg(&q8.sx);
                if parts > 1 {
                    b.arg(&q8.part);
                } else {
                    b.arg(&mut ys);
                }
                b.arg(&r32).arg(&c32).arg(&n32).arg(&span);
                unsafe { b.launch(cfg) }.map_err(err("ternary matmul"))?;
                if parts > 1 {
                    let (l32, p32) = (i32::try_from(len)?, i32::try_from(parts)?);
                    let mut b = stream.launch_builder(&f.sum_parts);
                    b.arg(&q8.part).arg(&mut ys).arg(&l32).arg(&p32);
                    unsafe { b.launch(cfg1(len.div_ceil(256), 256)) }.map_err(err("sum parts"))?;
                }
                return Ok(());
            }
            let mut ys = y.slice_mut(0..bn * rows);
            let mut b = stream.launch_builder(&f.tern_dp4a);
            b.arg(a)
                .arg(wb)
                .arg(c)
                .arg(&q8.qx)
                .arg(&q8.sx)
                .arg(&q8.sq)
                .arg(&mut ys)
                .arg(&r32)
                .arg(&c32)
                .arg(&n32);
            unsafe { b.launch(cfg1(rows.div_ceil(64), 256)) }.map_err(err("ternary matmul"))?;
            return Ok(());
        }
        if let (true, GMat::Q2R { codes, scales, .. }) =
            (self.int8 && (VMAX + 1..=PB).contains(&bn) && imma_on(), m)
        {
            let q8 = self.q8;
            let n32 = i32::try_from(bn)?;
            let xs = x.slice(0..bn * cols);
            let mut b = stream.launch_builder(&f.quant_act);
            b.arg(&xs)
                .arg(&q8.qx)
                .arg(&q8.sx)
                .arg(&q8.sq)
                .arg(&c32)
                .arg(&0_i32);
            let cfg = LaunchConfig {
                grid_dim: (u32::try_from(cols / 64)?, u32::try_from(bn)?, 1),
                block_dim: (64, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe { b.launch(cfg) }.map_err(err("quant_act"))?;
            // q2r_imma takes at most 64 tokens
            if mmq_on() || bn > 64 {
                let mut b = stream.launch_builder(&f.q2r_mmq);
                b.arg(codes)
                    .arg(scales)
                    .arg(&q8.qx)
                    .arg(&q8.sx)
                    .arg(y)
                    .arg(&r32)
                    .arg(&c32)
                    .arg(&n32);
                let cfg = LaunchConfig {
                    grid_dim: (
                        u32::try_from(rows.div_ceil(128))?,
                        u32::try_from(bn.div_ceil(64))?,
                        1,
                    ),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                unsafe { b.launch(cfg) }.map_err(err("q2r_mmq"))?;
                return Ok(());
            }
            let mut b = stream.launch_builder(&f.q2r_imma);
            b.arg(codes)
                .arg(scales)
                .arg(&q8.qx)
                .arg(&q8.sx)
                .arg(y)
                .arg(&r32)
                .arg(&c32)
                .arg(&n32);
            unsafe { b.launch(cfg1(rows.div_ceil(64), 128)) }.map_err(err("q2r_imma"))?;
            return Ok(());
        }
        if let (true, GMat::Q2R { codes, scales, .. }) = (self.int8 && bn <= VMAX, m) {
            let q8 = self.q8;
            {
                let nn = bn;
                let n32 = i32::try_from(nn)?;
                let xs = x.slice(0..nn * cols);
                let mut ys = y.slice_mut(0..nn * rows);
                let mut b = stream.launch_builder(&f.quant_act);
                b.arg(&xs)
                    .arg(&q8.qx)
                    .arg(&q8.sx)
                    .arg(&q8.sq)
                    .arg(&c32)
                    .arg(&0_i32);
                let cfg = LaunchConfig {
                    grid_dim: (u32::try_from(cols / 64)?, u32::try_from(nn)?, 1),
                    block_dim: (64, 1, 1),
                    shared_mem_bytes: 0,
                };
                unsafe { b.launch(cfg) }.map_err(err("quant_act"))?;
                let rpw = rows_per_warp();
                let mut b = stream.launch_builder(match rpw {
                    2 => &f.q2r_dp4a_n2,
                    4 => &f.q2r_dp4a_n4,
                    _ => &f.q2r_dp4a_n,
                });
                b.arg(codes)
                    .arg(scales)
                    .arg(&q8.qx)
                    .arg(&q8.sx)
                    .arg(&q8.sq)
                    .arg(&mut ys)
                    .arg(&r32)
                    .arg(&c32)
                    .arg(&n32);
                unsafe { b.launch(cfg1(rows.div_ceil(8 * rpw.max(1)), 256)) }
                    .map_err(err("q2r_dp4a"))?;
            }
            return Ok(());
        }
        if let (true, GMat::Q2 { buf, .. }) = (self.int8 && bn <= VMAX, m) {
            let n32 = i32::try_from(bn)?;
            let q8 = self.q8;
            let mut b = stream.launch_builder(&f.quant_act);
            b.arg(x)
                .arg(&q8.qx)
                .arg(&q8.sx)
                .arg(&q8.sq)
                .arg(&c32)
                .arg(&0_i32);
            let cfg = LaunchConfig {
                grid_dim: (u32::try_from(cols / 64)?, u32::try_from(bn)?, 1),
                block_dim: (64, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe { b.launch(cfg) }.map_err(err("quant_act"))?;
            let mut b = stream.launch_builder(&f.q2_dp4a_n);
            b.arg(buf)
                .arg(&q8.qx)
                .arg(&q8.sx)
                .arg(&q8.sq)
                .arg(y)
                .arg(&r32)
                .arg(&c32)
                .arg(&n32);
            unsafe { b.launch(cfg1(rows.div_ceil(8), 256)) }.map_err(err("q2_dp4a"))?;
            return Ok(());
        }
        if let (true, GMat::Q2 { buf, .. }) = ((2..=VMAX).contains(&bn), m) {
            let n32 = i32::try_from(bn)?;
            let mut b = stream.launch_builder(&f.q2_matvec_n);
            b.arg(buf).arg(x).arg(y).arg(&r32).arg(&c32).arg(&n32);
            unsafe { b.launch(cfg1(rows.div_ceil(8), 128)) }.map_err(err("matvec_n"))?;
            return Ok(());
        }
        if let (true, GMat::Q2 { buf, .. }) = (bn > 1, m) {
            for t0 in (0..bn).step_by(16) {
                let n32 = i32::try_from((bn - t0).min(16))?;
                let xv = x.slice(t0 * cols..bn * cols);
                let mut yv = y.slice_mut(t0 * rows..bn * rows);
                let mut b = stream.launch_builder(&f.q2_matmul);
                b.arg(buf)
                    .arg(&xv)
                    .arg(&mut yv)
                    .arg(&r32)
                    .arg(&c32)
                    .arg(&n32);
                unsafe { b.launch(cfg1(rows.div_ceil(64), 128)) }.map_err(err("matmul"))?;
            }
            return Ok(());
        }
        if let (true, GMat::Q2R { codes, scales, .. }) = (bn > 1, m) {
            let n32 = i32::try_from(bn)?;
            let mut b = stream.launch_builder(&f.q2r_matmul);
            b.arg(codes)
                .arg(scales)
                .arg(x)
                .arg(y)
                .arg(&r32)
                .arg(&c32)
                .arg(&n32);
            unsafe { b.launch(cfg1(rows.div_ceil(64), 128)) }.map_err(err("r matmul"))?;
            return Ok(());
        }
        if let GMat::Q4 { buf, .. } = m {
            for t0 in (0..bn).step_by(16) {
                let n32 = i32::try_from((bn - t0).min(16))?;
                let xv = x.slice(t0 * cols..bn * cols);
                let mut yv = y.slice_mut(t0 * rows..bn * rows);
                let mut b = stream.launch_builder(&f.q4_matmul);
                b.arg(buf)
                    .arg(&xv)
                    .arg(&mut yv)
                    .arg(&r32)
                    .arg(&c32)
                    .arg(&n32);
                unsafe { b.launch(cfg1(rows.div_ceil(4), 128)) }.map_err(err("q4 matmul"))?;
            }
            return Ok(());
        }
        if let (true, GMat::F32 { buf, .. }) = ((VMAX + 1..=PB).contains(&bn), m) {
            let n32 = i32::try_from(bn)?;
            let mut b = stream.launch_builder(&f.f32_matmul_n);
            b.arg(buf).arg(x).arg(y).arg(&r32).arg(&c32).arg(&n32);
            let cfg = LaunchConfig {
                grid_dim: (
                    u32::try_from(rows.div_ceil(8))?,
                    u32::try_from(bn.div_ceil(8))?,
                    1,
                ),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe { b.launch(cfg) }.map_err(err("f32 matmul"))?;
            return Ok(());
        }
        let func = match m {
            GMat::Q2 { .. } => &f.q2_matvec,
            GMat::Q2R { .. } => &f.q2r_matvec,
            _ => &f.f32_matvec,
        };
        let per_block = if matches!(m, GMat::Q2R { .. }) { 32 } else { 8 };
        for t in 0..bn {
            let xv = x.slice(t * cols..(t + 1) * cols);
            let mut yv = y.slice_mut(t * rows..(t + 1) * rows);
            let mut b = stream.launch_builder(func);
            match m {
                GMat::Q2 { buf, .. } => b.arg(buf),
                GMat::Q2R { codes, scales, .. } => b.arg(codes).arg(scales),
                GMat::F32 { buf, .. } => b.arg(buf),
                GMat::Tern { .. } | GMat::TernHost { .. } | GMat::Q4 { .. } | GMat::Quant(_) => {
                    bail!("matvec kind not handled here")
                }
            };
            b.arg(&xv).arg(&mut yv).arg(&r32).arg(&c32);
            unsafe { b.launch(cfg1(rows.div_ceil(per_block), 256)) }.map_err(err("matvec"))?;
        }
        Ok(())
    }

    /// `rows` rows of `dim`, each normalized and scaled by `w` (rows follow each other).
    fn rms(
        &self,
        x: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        dim: usize,
        rows: usize,
    ) -> Result<()> {
        let xv = x.slice(0..x.len());
        let mut yv = y.slice_mut(0..y.len());
        self.rms_strided(&xv, dim, w, &mut yv, dim, dim, rows)
    }

    #[allow(clippy::too_many_arguments)]
    fn rms_strided(
        &self,
        x: &CudaView<f32>,
        in_stride: usize,
        w: &CudaSlice<f32>,
        y: &mut cudarc::driver::CudaViewMut<f32>,
        out_stride: usize,
        dim: usize,
        rows: usize,
    ) -> Result<()> {
        let (i32s, o32, d32) = (
            i32::try_from(in_stride)?,
            i32::try_from(out_stride)?,
            i32::try_from(dim)?,
        );
        let mut b = self.stream.launch_builder(&self.f.rms_norm_rows);
        b.arg(x)
            .arg(&i32s)
            .arg(w)
            .arg(y)
            .arg(&o32)
            .arg(&d32)
            .arg(&self.eps);
        unsafe { b.launch(cfg1(rows, dim.min(1024))) }.map_err(err("rms"))?;
        Ok(())
    }

    fn add(&self, x: &mut CudaSlice<f32>, y: &CudaSlice<f32>, len: usize) -> Result<()> {
        let n32 = i32::try_from(len)?;
        let mut b = self.stream.launch_builder(&self.f.add_inplace);
        b.arg(x).arg(y).arg(&n32);
        unsafe { b.launch(cfg1(len.div_ceil(256), 256)) }.map_err(err("add"))?;
        Ok(())
    }

    /// Dequantizes the embedding row of `tok` into `out`.
    fn embed(
        &self,
        embd: &GMat,
        tok: &CudaView<i32>,
        out: &mut cudarc::driver::CudaViewMut<f32>,
        hid: usize,
    ) -> Result<()> {
        match embd {
            GMat::TernHost { at, cols, .. } => {
                let c32 = i32::try_from(*cols)?;
                let mut b = self.stream.launch_builder(&self.f.tern_row);
                b.arg(&at[0]).arg(&at[1]).arg(&at[2]);
                b.arg(out).arg(tok).arg(&c32);
                unsafe { b.launch(cfg1(hid.div_ceil(256), 256)) }.map_err(err("tern_row"))?;
            }
            GMat::Tern {
                a, b: wb, c, cols, ..
            } => {
                let c32 = i32::try_from(*cols)?;
                let mut b = self.stream.launch_builder(&self.f.tern_row);
                b.arg(a).arg(wb).arg(c).arg(out).arg(tok).arg(&c32);
                unsafe { b.launch(cfg1(hid.div_ceil(256), 256)) }.map_err(err("tern_row"))?;
            }
            GMat::Q2 { buf, cols, .. } => {
                let c32 = i32::try_from(*cols)?;
                let mut b = self.stream.launch_builder(&self.f.q2_row);
                b.arg(buf).arg(out).arg(tok).arg(&c32);
                unsafe { b.launch(cfg1(hid.div_ceil(256), 256)) }.map_err(err("q2_row"))?;
            }
            GMat::Q2R {
                codes,
                scales,
                cols,
                ..
            } => {
                let c32 = i32::try_from(*cols)?;
                let mut b = self.stream.launch_builder(&self.f.q2r_row);
                b.arg(codes).arg(scales).arg(out).arg(tok).arg(&c32);
                unsafe { b.launch(cfg1(hid.div_ceil(256), 256)) }.map_err(err("q2r_row"))?;
            }
            GMat::Quant(q) => q.gather(self.stream, tok, out)?,
            _ => bail!("embedding must be Q2_0 or a GGML type with a GPU kernel"),
        }
        Ok(())
    }
}

/// Loads every kernel of the decode path from `qwen35.ptx` (one module per context).
fn load_funcs(ctx: &Arc<CudaContext>) -> Result<Funcs> {
    let module = ctx
        .load_module(Ptx::from_src(include_str!("../gpu/kernels/qwen35.ptx")))
        .map_err(err("load qwen35.ptx"))?;
    let ld = |n: &str| module.load_function(n).map_err(err(n));
    Ok(Funcs {
        q2_matvec: ld("q2_matvec")?,
        q2_matmul: ld("q2_matmul")?,
        q2r_matmul: ld("q2r_matmul")?,
        q4_matmul: ld("q4_matmul")?,
        q2_matvec_n: ld("q2_matvec_n")?,
        quant_act: ld("quant_act")?,
        q2_dp4a_n: ld("q2_dp4a_n")?,
        q2r_dp4a_n: ld("q2r_dp4a_n")?,
        q2r_dp4a_n2: ld("q2r_dp4a_n2")?,
        q2r_dp4a_n4: ld("q2r_dp4a_n4")?,
        q2r_matvec: ld("q2r_matvec")?,
        q2r_row: ld("q2r_row")?,
        f32_matvec: ld("f32_matvec")?,
        q2_row: ld("q2_row")?,
        hadamard: ld("hadamard")?,
        rms_norm_rows: ld("rms_norm_rows")?,
        add_inplace: ld("add_inplace")?,
        silu_mul: ld("silu_mul")?,
        ssm_conv: ld("ssm_conv")?,
        l2_norm_rows: ld("l2_norm_rows")?,
        delta_step: ld("delta_step")?,
        ssm_conv_n: ld("ssm_conv_n")?,
        l2_norm_n: ld("l2_norm_n")?,
        delta_chunk: ld("delta_chunk")?,
        delta_commit: ld("delta_commit")?,
        q2r_imma: ld("q2r_imma")?,
        q2r_mmq: ld("q2r_mmq")?,
        tern_row: ld("tern_row")?,
        tern_dp4a: ld("tern_dp4a")?,
        tern_mmq: ld("tern_mmq")?,
        sum_parts: ld("sum_parts")?,
        f32_matmul_n: ld("f32_matmul_n")?,
        attn_prep: ld("attn_prep")?,
        attn_decode: ld("attn_decode")?,
        attn_split: ld("attn_split")?,
        attn_rows: [
            ld("attn_rows")?,
            ld("attn_rows_k8v4")?,
            ld("attn_rows_k4v4")?,
        ],
        attn_merge: ld("attn_merge")?,
        nll: ld("nll")?,
        pick: ld("pick")?,
        inc_pos: ld("inc_pos")?,
    })
}

/// Sampling settings as the kernels read them (`PickCfg` in the kernel file).
fn pick_words(c: &SamplerConfig) -> Result<[u32; 6]> {
    c.validate()?;
    if c.mirostat != MirostatMode::Disabled {
        bail!("the CUDA decode path has no Mirostat sampler");
    }
    // below 1e-4 the noise is lost in the rounding of logit / temperature: greedy
    let temp = if c.temperature < 1e-4 {
        0.0
    } else {
        c.temperature
    };
    Ok([
        temp.to_bits(),
        c.top_p.to_bits(),
        c.min_p.ln().to_bits(),
        u32::try_from(c.top_k.min(1 << 30))?,
        c.seed as u32,
        (c.seed >> 32) as u32,
    ])
}

/// Token ids as the kernels read them.
fn to_i32(toks: &[u32]) -> Result<Vec<i32>> {
    Ok(toks
        .iter()
        .map(|&t| i32::try_from(t))
        .collect::<std::result::Result<_, _>>()?)
}

/// The positions `first..first + n` as the kernels read them.
fn positions(first: usize, n: usize) -> Result<Vec<i32>> {
    Ok((first..first + n)
        .map(i32::try_from)
        .collect::<std::result::Result<_, _>>()?)
}

/// Slot of token `t` in a pass of `n` tokens: the single device slot when decoding, else entry `t`.
fn slot<'a>(
    one: &'a CudaSlice<i32>,
    many: &'a CudaSlice<i32>,
    n: usize,
    t: usize,
) -> CudaView<'a, i32> {
    if n == 1 {
        one.slice(0..1)
    } else {
        many.slice(t..t + 1)
    }
}

/// Prints cycles, accepted drafts and milliseconds per cycle every 40 cycles when
/// `THME_SPEC_STATS` is set (a measuring aid, off by default).
fn spec_stats(depth: usize, accepted: usize, took: std::time::Duration) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("THME_SPEC_STATS").is_some()) {
        return;
    }
    static N: AtomicU64 = AtomicU64::new(0);
    static ACC: AtomicU64 = AtomicU64::new(0);
    static US: AtomicU64 = AtomicU64::new(0);
    ACC.fetch_add(accepted as u64, Relaxed);
    US.fetch_add(took.as_micros() as u64, Relaxed);
    let n = N.fetch_add(1, Relaxed) + 1;
    if n.is_multiple_of(40) {
        let (acc, us) = (ACC.swap(0, Relaxed), US.swap(0, Relaxed));
        eprintln!(
            "spec depth {depth}: 40 cycles, {:.2} drafts accepted per cycle, {:.1} ms per cycle, {:.2} tokens per cycle",
            acc as f64 / 40.0,
            us as f64 / 40_000.0,
            1.0 + acc as f64 / 40.0
        );
    }
}

/// Weight rows per warp in the repacked int8 kernel (1, 2 or 4); `THME_RPW` overrides it.
/// `THME_IMMA=0` turns the int8 tensor-core prefill matmul off (the f16 kernel takes over).
fn imma_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("THME_IMMA").map_or(true, |v| v != "0"))
}

/// `THME_MMQ=1` swaps the prefill matmul for the shared-memory tiled `q2r_mmq` (default: `q2r_imma`).
fn mmq_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("THME_MMQ").is_ok_and(|v| v == "1"))
}

fn rows_per_warp() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("THME_RPW")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(2)
    })
}

/// How many drafts the verify pass confirms: draft `j` stands while the model's own choice after
/// row `j` equals it. Rows past the first miss are discarded.
fn accepted(verified: &[u32], drafts: &[u32]) -> usize {
    drafts
        .iter()
        .zip(verified)
        .take_while(|(d, v)| d == v)
        .count()
}

/// Shared memory of one `attn_split` block: the scores of its key chunk.
fn split_shared_bytes(max_ctx: usize) -> Result<u32> {
    Ok(u32::try_from(SPLIT_MIN.max(max_ctx.div_ceil(SPLITS)) * 4)?)
}

fn err<E: std::fmt::Debug>(what: &str) -> impl FnOnce(E) -> anyhow::Error + '_ {
    move |e| anyhow!("{what}: {e:?}")
}

fn cfg1(grid: usize, block: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (u32::try_from(grid.max(1)).unwrap_or(1), 1, 1),
        block_dim: (u32::try_from(block).unwrap_or(32), 1, 1),
        shared_mem_bytes: 0,
    }
}

/// What every attention pass needs besides its buffers.
struct Heads<'a> {
    stream: &'a CudaStream,
    f: &'a Funcs,
    c: &'a Qwen35Config,
    turn: &'a CudaSlice<u64>,
    bits: [usize; 2],
    /// Partial results per key range and a merge, instead of one block per token and head.
    split: bool,
    max_ctx: usize,
}

impl Heads<'_> {
    /// Normalises and rotates the queries and keys of `n` tokens and stores their keys and values.
    fn store(
        &self,
        (qg, k, v): (&CudaView<f32>, &CudaView<f32>, &CudaView<f32>),
        (q, gate): (&mut CudaViewMut<f32>, &mut CudaViewMut<f32>),
        a: &mut GAttn,
        (n, pos): (usize, &CudaView<i32>),
    ) -> Result<()> {
        let c = self.c;
        let (h32, kv32, hd32, rd32) = (
            i32::try_from(c.heads)?,
            i32::try_from(c.kv_heads)?,
            i32::try_from(c.head_dim)?,
            i32::try_from(c.rope_dims)?,
        );
        let (kbits, vbits) = (i32::try_from(self.bits[0])?, i32::try_from(self.bits[1])?);
        let mut b = self.stream.launch_builder(&self.f.attn_prep);
        b.arg(qg).arg(k).arg(v).arg(&a.q_norm).arg(&a.k_norm);
        b.arg(q).arg(gate).arg(&mut a.kcache).arg(&mut a.vcache);
        b.arg(&h32).arg(&kv32).arg(&hd32).arg(&kbits).arg(&vbits);
        b.arg(&rd32).arg(self.turn).arg(&c.eps).arg(pos);
        let mut cfg = cfg1(c.heads + c.kv_heads, 256);
        cfg.grid_dim.1 = u32::try_from(n)?;
        unsafe { b.launch(cfg) }.map_err(err("attn_prep"))?;
        Ok(())
    }

    /// Gated attention of `n` consecutive tokens over the cache; `keys` is what the last one sees.
    /// Split passes use `attn_rows` for heads of 256 values and one `attn_split` block per token and
    /// head for other sizes. In all of them a token's bits do not depend on the other tokens, which
    /// exact speculative decoding needs.
    fn attend(
        &self,
        sp: &mut SplitBufs,
        (q, gate, out): (&CudaView<f32>, &CudaView<f32>, &mut CudaViewMut<f32>),
        a: &GAttn,
        (n, keys, pos): (usize, usize, &CudaView<i32>),
    ) -> Result<()> {
        let (c, stream, f) = (self.c, self.stream, self.f);
        let (h32, kv32, hd32, n32) = (
            i32::try_from(c.heads)?,
            i32::try_from(c.kv_heads)?,
            i32::try_from(c.head_dim)?,
            i32::try_from(n)?,
        );
        let mut per_token = cfg1(c.heads, 256);
        per_token.grid_dim.1 = u32::try_from(n)?;
        if !self.split {
            let mut cfg = per_token;
            cfg.shared_mem_bytes = u32::try_from(self.max_ctx * 4)?;
            let mut b = stream.launch_builder(&f.attn_decode);
            b.arg(q)
                .arg(gate)
                .arg(&a.kcache)
                .arg(&a.vcache)
                .arg(&mut *out);
            b.arg(&h32).arg(&kv32).arg(&hd32).arg(pos);
            unsafe { b.launch(cfg) }.map_err(err("attn_decode"))?;
            return Ok(());
        }
        let rows = c.head_dim == 256;
        let splits = match (rows, n) {
            (true, ..=VMAX) => SPLITS_FEW,
            (true, _) if keys <= 8192 => 2,
            _ => SPLITS,
        };
        let (sp32, thr32) = (i32::try_from(splits)?, i32::try_from(SPLIT_MIN)?);
        let mut cfg = cfg1(c.heads, 256);
        let mut b = stream.launch_builder(if rows {
            let format = KV_BITS.iter().position(|b| *b == self.bits);
            &f.attn_rows[format.context("unknown cache format")?]
        } else {
            &f.attn_split
        });
        b.arg(q).arg(&a.kcache).arg(&a.vcache);
        b.arg(&mut sp.m).arg(&mut sp.s).arg(&mut sp.acc);
        b.arg(&h32).arg(&kv32);
        if rows {
            cfg.grid_dim = (
                u32::try_from(c.kv_heads)?,
                u32::try_from((n * c.heads / c.kv_heads).div_ceil(ATTN_ROWS))?,
                u32::try_from(splits)?,
            );
            b.arg(pos).arg(&sp32).arg(&n32);
        } else {
            cfg.grid_dim.1 = u32::try_from(splits)?;
            cfg.grid_dim.2 = u32::try_from(n)?;
            cfg.shared_mem_bytes = split_shared_bytes(self.max_ctx)?;
            b.arg(&hd32).arg(pos).arg(&sp32).arg(&thr32);
        }
        unsafe { b.launch(cfg) }.map_err(err("attention"))?;
        let mut b = stream.launch_builder(&f.attn_merge);
        b.arg(gate).arg(&sp.m).arg(&sp.s).arg(&sp.acc);
        b.arg(&mut *out).arg(&hd32).arg(&sp32);
        unsafe { b.launch(per_token) }.map_err(err("attn_merge"))?;
        Ok(())
    }
}

impl Qwen35Gpu {
    /// Uploads every layer's weights from `model` and allocates the decode state.
    pub fn from_model(model: &Qwen35Model) -> Result<Self> {
        Self::from_model_with(model, Q2Layout::default())
    }

    /// Like [`Self::from_model`] with an explicit Q2_0 weight layout.
    pub fn from_model_with(model: &Qwen35Model, layout: Q2Layout) -> Result<Self> {
        Self::with_cache(model, layout, |_| (DEFAULT_CTX, KV_BITS[0]))
    }

    /// Like [`Self::from_model_with`]. `size` names the positions the KV cache holds and the bits of
    /// its keys and values; it is asked last, when the VRAM left over is known.
    pub fn with_cache(
        model: &Qwen35Model,
        layout: Q2Layout,
        size: impl FnOnce(Room) -> (usize, [usize; 2]),
    ) -> Result<Self> {
        let c = model.config.clone();
        let ctx = CudaContext::new(0).map_err(err("CUDA device 0"))?;
        // Safety: all buffers live on one stream, so cross-stream event tracking is not needed
        // (and its events would break graph capture).
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.new_stream().map_err(err("new stream"))?;
        let f = load_funcs(&ctx)?;
        let qmod = quants::load_kernels(&ctx)?;
        let up_f32 = |v: &[f32]| stream.clone_htod(v).map_err(err("upload f32"));
        let up_mat = |m: &Mat, w: &Weights| -> Result<GMat> {
            match m {
                Mat::Q2 { off, rows, cols } if layout != Q2Layout::Native => {
                    let packed = (layout == Q2Layout::Ternary)
                        .then(|| ternary::pack(&w[*off..*off + rows * (cols / 64) * 18], *cols))
                        .flatten();
                    if let Some(p) = packed {
                        let up = |v: &[u32]| stream.clone_htod(v).map_err(err("upload ternary"));
                        return Ok(GMat::Tern {
                            a: up(&p.a)?,
                            b: up(&p.b)?,
                            c: up(&p.c)?,
                            rows: *rows,
                            cols: *cols,
                        });
                    }
                    let (codes, scales) = repack_q2(&w[*off..*off + rows * (cols / 64) * 18]);
                    Ok(GMat::Q2R {
                        codes: stream.clone_htod(&codes).map_err(err("upload q2 codes"))?,
                        scales: stream
                            .clone_htod(&scales)
                            .map_err(err("upload q2 scales"))?,
                        rows: *rows,
                        cols: *cols,
                    })
                }
                Mat::Q2 { off, rows, cols } => {
                    let len = rows * (cols / 64) * 18;
                    Ok(GMat::Q2 {
                        buf: stream
                            .clone_htod(&w[*off..*off + len])
                            .map_err(err("upload q2"))?,
                        rows: *rows,
                        cols: *cols,
                    })
                }
                Mat::F32 { data, rows, cols } => Ok(GMat::F32 {
                    buf: up_f32(data)?,
                    rows: *rows,
                    cols: *cols,
                }),
                Mat::Q4 { off, rows, cols } => Ok(GMat::Q4 {
                    buf: stream
                        .clone_htod(&w[*off..*off + rows * (cols / 32) * 18])
                        .map_err(err("upload q4"))?,
                    rows: *rows,
                    cols: *cols,
                }),
                Mat::Quant {
                    ty,
                    off,
                    rows,
                    cols,
                } => {
                    let len = rows * (cols / ty.block_size()) * ty.type_size();
                    let bytes = w
                        .get(*off..*off + len)
                        .ok_or_else(|| anyhow!("{} tensor runs past its file", ty.type_name()))?;
                    Ok(GMat::Quant(QuantMat::upload(
                        &stream, &qmod, *ty, *rows, *cols, bytes,
                    )?))
                }
            }
        };
        let (kvd, vd) = (c.kv_heads * c.head_dim, c.inner / c.v_heads);
        let zeros = |n: usize| stream.alloc_zeros::<i8>(n).map_err(err("alloc KV cache"));
        let up_attn = |[q, k, v, o]: [&Mat; 4], q_norm: &[f32], k_norm: &[f32]| {
            Ok::<_, anyhow::Error>(GAttn {
                q: up_mat(q, &model.w)?,
                k: up_mat(k, &model.w)?,
                v: up_mat(v, &model.w)?,
                o: up_mat(o, &model.w)?,
                q_norm: up_f32(q_norm)?,
                k_norm: up_f32(k_norm)?,
                // sized below
                kcache: zeros(1)?,
                vcache: zeros(1)?,
            })
        };
        let channels = c.inner + 2 * c.k_groups * c.state_size;
        let mut layers = Vec::with_capacity(model.layers.len());
        for l in &model.layers {
            let mixer = match &l.mixer {
                Mixer::Ssm(s) => GMixer::Ssm(Box::new(GSsm {
                    qkv: up_mat(&s.qkv, &model.w)?,
                    gate: up_mat(&s.gate, &model.w)?,
                    alpha: up_mat(&s.alpha, &model.w)?,
                    beta: up_mat(&s.beta, &model.w)?,
                    out: up_mat(&s.out, &model.w)?,
                    conv: up_f32(&s.conv)?,
                    dt_bias: up_f32(&s.dt_bias)?,
                    a: up_f32(&s.a)?,
                    norm: up_f32(&s.norm)?,
                    conv_state: stream
                        .alloc_zeros((c.conv_kernel - 1) * channels)
                        .map_err(err("alloc conv"))?,
                    delta: stream
                        .alloc_zeros(c.v_heads * vd * c.state_size)
                        .map_err(err("alloc delta"))?,
                    log: match &model.mtp {
                        Some(_) => Some(
                            stream
                                .alloc_zeros(VerifyLog::new(&c).len)
                                .map_err(err("alloc verify log"))?,
                        ),
                        None => None,
                    },
                })),
                Mixer::Attn(a) => GMixer::Attn(Box::new(up_attn(
                    [&a.q, &a.k, &a.v, &a.o],
                    &a.q_norm,
                    &a.k_norm,
                )?)),
            };
            layers.push(GLayer {
                attn_norm: up_f32(&l.attn_norm)?,
                post_norm: up_f32(&l.post_norm)?,
                mixer,
                gate: up_mat(&l.gate, &model.w)?,
                up: up_mat(&l.up, &model.w)?,
                down: up_mat(&l.down, &model.w)?,
            });
        }
        let z = |n: usize| stream.alloc_zeros::<f32>(n).map_err(err("alloc scratch"));
        let ffn = layers[0].gate.rows();
        let s = Scratch {
            x: z((c.hidden) * PB)?,
            h: z((c.hidden) * PB)?,
            hr: z((c.hidden) * PB)?,
            qkv: z((channels) * PB)?,
            z: z((c.inner) * PB)?,
            alpha: z((c.v_heads) * PB)?,
            beta: z((c.v_heads) * PB)?,
            conv_out: z((channels) * PB)?,
            grouped: z((c.inner) * PB)?,
            grouped_r: z((c.inner) * PB)?,
            mixed: z((c.hidden) * PB)?,
            g: z((ffn) * PB)?,
            u: z((ffn) * PB)?,
            g_r: z((ffn) * PB)?,
            qg: z((c.heads * c.head_dim * 2) * PB)?,
            k: z((kvd) * PB)?,
            v: z((kvd) * PB)?,
            q: z((c.heads * c.head_dim) * PB)?,
            gate: z((c.heads * c.head_dim) * PB)?,
            ctx: z((c.heads * c.head_dim) * PB)?,
            d: z((c.hidden) * PB)?,
            logits: z(model.output.rows())?,
            token: stream.alloc_zeros::<i32>(1).map_err(err("alloc token"))?,
            pos: stream.alloc_zeros::<i32>(1).map_err(err("alloc pos"))?,
            toks: stream.alloc_zeros::<i32>(PB).map_err(err("alloc toks"))?,
            posv: stream.alloc_zeros::<i32>(PB).map_err(err("alloc posv"))?,
            mh: z(c.hidden * PB)?,
            mhs: z(c.hidden * PB)?,
            ph: z(c.hidden)?,
            cat: z(2 * c.hidden * PB)?,
            dtok: stream.alloc_zeros::<i32>(1).map_err(err("alloc dtok"))?,
            dpos: stream.alloc_zeros::<i32>(VMAX).map_err(err("alloc dpos"))?,
            dlogits: z(model.output.rows())?,
            vlog: z(model.output.rows() * VMAX)?,
            vtok: stream
                .alloc_zeros::<i32>(2 * VMAX)
                .map_err(err("alloc vtok"))?,
            how: stream.alloc_zeros::<u32>(6).map_err(err("alloc how"))?,
            sp: SplitBufs {
                m: z(c.heads * SPLITS * PB)?,
                s: z(c.heads * SPLITS * PB)?,
                acc: z(c.heads * SPLITS * c.head_dim * PB)?,
            },
        };
        let mut mtp = match &model.mtp {
            Some(b) => Some(GMtp {
                eh_proj: up_mat(&b.eh_proj, &model.w)?,
                enorm: up_f32(&b.enorm)?,
                hnorm: up_f32(&b.hnorm)?,
                head_norm: up_f32(&b.head_norm)?,
                attn_norm: up_f32(&b.attn_norm)?,
                post_norm: up_f32(&b.post_norm)?,
                attn: up_attn([&b.q, &b.k, &b.v, &b.o], &b.q_norm, &b.k_norm)?,
                gate: up_mat(&b.gate, &model.w)?,
                up: up_mat(&b.up, &model.w)?,
                down: up_mat(&b.down, &model.w)?,
            }),
            None => None,
        };
        let signs = model
            .had
            .signs
            .iter()
            .map(|(w, v)| Ok((*w, up_f32(v)?)))
            .collect::<Result<Vec<_>>>()?;
        let q8 = Q8::new(&stream, ffn)?;
        let turn = stream
            .clone_htod(&rope_turns(&c))
            .map_err(err("upload rotary frequencies"))?;
        let embd = match host_table(&ctx, &model.embd, &model.w, layout)? {
            Some(t) => t,
            None => up_mat(&model.embd, &model.w)?,
        };
        let (output, out_norm) = (up_mat(&model.output, &model.w)?, up_f32(&model.out_norm)?);

        let mixers = layers.iter_mut().filter_map(|l| match &mut l.mixer {
            GMixer::Attn(a) => Some(&mut **a),
            GMixer::Ssm(_) => None,
        });
        let mut caches: Vec<&mut GAttn> = mixers.chain(mtp.as_mut().map(|m| &mut m.attn)).collect();
        // bytes of one position in one cache
        let row = |bits| Ok::<_, anyhow::Error>(c.kv_heads * kv_row_bytes(c.head_dim, bits)?);
        let small = c.head_dim == 256;
        let (free, _) = ctx.mem_get_info().map_err(err("free VRAM"))?;
        let mut fits = [0; 3];
        for (n, [k, v]) in fits.iter_mut().zip(KV_BITS) {
            if small || (k, v) == (8, 8) {
                *n = free.saturating_sub(SPARE) / (caches.len() * (row(k)? + row(v)?)).max(1);
            }
        }
        let limit = ctx_limit(&c);
        let (max_ctx, bits) = size(Room { limit, fits });
        if !(1..=limit).contains(&max_ctx) {
            bail!("the native engine holds 1 to {limit} positions of this model, not {max_ctx}");
        }
        if !(bits == [8, 8] || small && KV_BITS.contains(&bits)) {
            bail!(
                "no KV cache with {bits:?} bits for heads of {} values",
                c.head_dim
            );
        }
        for a in &mut caches {
            a.kcache = zeros(max_ctx * row(bits[0])?)?;
            a.vcache = zeros(max_ctx * row(bits[1])?)?;
        }
        Ok(Self {
            embd,
            output,
            out_norm,
            signs,
            layers,
            f,
            s,
            stream,
            cfg: c,
            pos: 0,
            graph: None,
            xg: std::array::from_fn(|_| None),
            snap: None,
            mtp,
            q8,
            int8: true,
            mtp_on: false,
            depth: 1,
            owed: Vec::new(),
            chosen: None,
            last_row: 0,
            split_k: bits != [8, 8]
                || max_ctx > SINGLE_MAX
                || crate::calculus::options_from_env()
                    .unwrap_or_default()
                    .split_k_decode,
            max_ctx,
            bits,
            turn,
        })
    }

    /// Positions this instance can hold.
    pub fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    /// Positions fed so far.
    pub fn position(&self) -> usize {
        self.pos
    }

    fn has_room(&self, n: usize) -> Result<()> {
        if self.pos + n > self.max_ctx {
            bail!(
                "this session holds at most {} positions (raise it with --ctx, up to {})",
                self.max_ctx,
                ctx_limit(&self.cfg)
            );
        }
        Ok(())
    }

    /// Remembers the current state so [`Self::restore`] can return to this position later.
    pub fn snapshot(&mut self) -> Result<()> {
        let hid = self.cfg.hidden;
        let mut snap = match self.snap.take() {
            Some(s) => s,
            None => Snapshot {
                pos: 0,
                hidden: self.stream.alloc_zeros(hid).map_err(err("snapshot"))?,
                states: Vec::new(),
            },
        };
        self.stream
            .memcpy_dtod(
                &self
                    .s
                    .mh
                    .slice(self.last_row * hid..(self.last_row + 1) * hid),
                &mut snap.hidden,
            )
            .map_err(err("snapshot"))?;
        let mut i = 0;
        for l in &self.layers {
            if let GMixer::Ssm(m) = &l.mixer {
                if snap.states.len() <= i {
                    snap.states
                        .push((vec![0.0; m.conv_state.len()], vec![0.0; m.delta.len()]));
                }
                let (c, d) = &mut snap.states[i];
                self.stream
                    .memcpy_dtoh(&m.conv_state, c)
                    .map_err(err("snapshot"))?;
                self.stream
                    .memcpy_dtoh(&m.delta, d)
                    .map_err(err("snapshot"))?;
                i += 1;
            }
        }
        self.stream.synchronize().map_err(err("snapshot"))?;
        snap.pos = self.pos;
        self.snap = Some(snap);
        Ok(())
    }

    /// Returns to the last [`Self::snapshot`].
    pub fn restore(&mut self) -> Result<()> {
        let snap = self
            .snap
            .take()
            .ok_or_else(|| anyhow!("no snapshot taken"))?;
        let mut i = 0;
        for l in &mut self.layers {
            if let GMixer::Ssm(m) = &mut l.mixer {
                let (c, d) = &snap.states[i];
                self.stream
                    .memcpy_htod(c, &mut m.conv_state)
                    .map_err(err("restore"))?;
                self.stream
                    .memcpy_htod(d, &mut m.delta)
                    .map_err(err("restore"))?;
                i += 1;
            }
        }
        self.pos = snap.pos;
        self.owed.clear();
        self.chosen = None;
        self.last_row = 0;
        let mut row = self.s.mh.slice_mut(0..self.cfg.hidden);
        self.stream
            .memcpy_dtod(&snap.hidden, &mut row)
            .map_err(err("restore hidden"))?;
        self.stream
            .memcpy_htod(&[i32::try_from(snap.pos)?], &mut self.s.pos)
            .map_err(err("restore pos"))?;
        self.snap = Some(snap);
        Ok(())
    }

    /// Forgets the sequence (state is zeroed lazily by restarting positions and states).
    pub fn reset(&mut self) -> Result<()> {
        self.pos = 0;
        self.owed.clear();
        self.chosen = None;
        self.last_row = 0;
        self.stream
            .memset_zeros(&mut self.s.pos)
            .map_err(err("reset"))?;
        self.stream
            .memset_zeros(&mut self.s.mh.slice_mut(0..self.cfg.hidden))
            .map_err(err("reset"))?;
        for l in &mut self.layers {
            if let GMixer::Ssm(s) = &mut l.mixer {
                self.stream
                    .memset_zeros(&mut s.conv_state)
                    .map_err(err("reset"))?;
                self.stream
                    .memset_zeros(&mut s.delta)
                    .map_err(err("reset"))?;
            }
        }
        Ok(())
    }

    /// Feeds `token` (or, when `None`, the token the previous step chose) and leaves the
    /// next-token logits and the token chosen from them on the device.
    pub fn step(&mut self, token: Option<u32>) -> Result<()> {
        self.has_room(1)?;
        if let Some(t) = token {
            self.stream
                .memcpy_htod(&[i32::try_from(t)?], &mut self.s.token)
                .map_err(err("token"))?;
        }
        if self.graph.is_none() {
            self.stream
                .begin_capture(driver_sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
                .map_err(err("begin capture"))?;
            let rec = self.record_n(1, Pass::Next);
            let g = self
                .stream
                .end_capture(driver_sys::CUgraphInstantiate_flags(0))
                .map_err(err("end capture"))?;
            rec?;
            self.graph = Some(g.ok_or_else(|| anyhow!("capture produced no graph"))?);
        }
        if let Some(g) = &self.graph {
            g.launch().map_err(err("graph launch"))?;
        }
        // shortcut: a plain step writes no MTP cache entry (only draft quality suffers); after
        // speculative cycles the serve loop feeds single tokens only where the context ends
        self.owed.clear();
        self.chosen = None;
        self.pos += 1;
        self.last_row = 0;
        Ok(())
    }

    /// Chooses int8 activations with dp4a (default, fastest) or exact f32 for Q2_0 matvecs of up to
    /// four tokens. Takes effect on the next pass; recorded graphs are dropped.
    pub fn set_int8_activations(&mut self, on: bool) {
        self.int8 = on;
        self.graph = None;
        self.xg = std::array::from_fn(|_| None);
    }

    /// Switches the split-K attention decode (Law VI); recorded graphs are dropped. Contexts above
    /// `SINGLE_MAX` keep it on: the one-block kernel has no room for that many scores.
    pub fn set_split_k(&mut self, on: bool) {
        self.split_k = on || self.bits != [8, 8] || self.max_ctx > SINGLE_MAX;
        self.graph = None;
        self.xg = std::array::from_fn(|_| None);
    }

    /// Sets how the next tokens are chosen; [`SamplerConfig::default`] is greedy. The kernels read
    /// the settings from the device, so recorded graphs stay valid. The noise belongs to the seed
    /// and the position in the text: drafts change the speed and never the tokens.
    pub fn set_sampling(&mut self, c: &SamplerConfig) -> Result<()> {
        self.stream
            .memcpy_htod(&pick_words(c)?, &mut self.s.how)
            .map_err(err("sampling settings"))
    }

    /// True when speculative decoding can run another cycle.
    pub fn spec_ready(&self) -> bool {
        self.mtp_on && self.pos + self.depth < self.max_ctx
    }

    /// Drafts per speculative cycle (1 to [`MTP_DEPTH_MAX`]); the default is 1.
    pub fn set_mtp_depth(&mut self, depth: usize) -> Result<()> {
        if !(1..=MTP_DEPTH_MAX).contains(&depth) {
            bail!("MTP depth must be between 1 and {MTP_DEPTH_MAX}, not {depth}");
        }
        self.depth = depth;
        Ok(())
    }

    /// True when the model file carries an MTP (next-token prediction) block.
    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// Makes prefill also fill the MTP block's own key/value cache (needed before drafting).
    pub fn use_mtp(&mut self, on: bool) {
        // shortcut: the verify pass has a kernel for 128 x 128 states only (every released Qwen3.5);
        // other sizes decode one token at a time
        let c = &self.cfg;
        self.mtp_on = on && self.mtp.is_some() && c.state_size == 128 && c.inner / c.v_heads == 128;
    }

    /// Guesses the token that follows `pending` (a chosen, not yet fed token) from the hidden
    /// state of the last fed token. Writes the MTP cache entry for position `position()`.
    pub fn mtp_draft(&mut self, pending: u32) -> Result<u32> {
        self.queue_drafts(pending, 1)?;
        let got = self
            .stream
            .clone_dtoh(&self.s.dtok)
            .map_err(err("read draft"))?;
        Ok(u32::try_from(got[0])?)
    }

    /// Runs `rec` as a CUDA graph, capturing it on first use (the token and position inputs live
    /// in device slots, so one capture serves every cycle).
    fn captured(&mut self, key: usize, rec: impl FnOnce(&mut Self) -> Result<()>) -> Result<()> {
        if self.xg[key].is_none() {
            self.stream
                .begin_capture(driver_sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
                .map_err(err("begin capture"))?;
            let r = rec(self);
            let g = self
                .stream
                .end_capture(driver_sys::CUgraphInstantiate_flags(0))
                .map_err(err("end capture"))?;
            r?;
            self.xg[key] = Some(g.ok_or_else(|| anyhow!("capture produced no graph"))?);
        }
        if let Some(g) = &self.xg[key] {
            g.launch().map_err(err("graph launch"))?;
        }
        Ok(())
    }

    /// Loads the MTP block's input: tokens that end or follow the text at positions `first..`, each
    /// with the hidden state of the token before it, rows `from..` of the last pass.
    fn mtp_rows(&mut self, toks: &[u32], first: usize, from: usize) -> Result<()> {
        let (n, hid) = (toks.len(), self.cfg.hidden);
        self.stream
            .memcpy_dtod(
                &self.s.mh.slice(from * hid..(from + n) * hid),
                &mut self.s.mhs.slice_mut(0..n * hid),
            )
            .map_err(err("mtp hidden"))?;
        self.stream
            .memcpy_htod(&to_i32(toks)?, &mut self.s.toks.slice_mut(0..n))
            .map_err(err("mtp tokens"))?;
        self.stream
            .memcpy_htod(&positions(first, n)?, &mut self.s.posv.slice_mut(0..n))
            .map_err(err("mtp positions"))
    }

    /// Queues `steps` drafts after `pending`; they end in `s.vtok[VMAX..]`. The first pass feeds the
    /// owed rows and `pending` (one MTP row each, with the hidden state it pairs with); each further
    /// step feeds the last guess back with the MTP block's own hidden output. Clears `owed`.
    fn queue_drafts(&mut self, pending: u32, steps: usize) -> Result<()> {
        let hid = self.cfg.hidden;
        let mut toks = std::mem::take(&mut self.owed);
        let from = if toks.is_empty() { self.last_row } else { 0 };
        toks.push(pending);
        // the owed drafts are the accepted tokens before `pending`, so the rows end at `pos`
        let n = toks.len();
        self.mtp_rows(&toks, self.pos + 1 - n, from)?;
        self.captured(n - 1, |g| g.mtp_run(n, true))?;
        // the guesses chain on the device: no host round trip between drafts
        if steps > 1 {
            self.stream
                .memcpy_htod(
                    &positions(self.pos + 1, steps - 1)?,
                    &mut self.s.dpos.slice_mut(0..steps - 1),
                )
                .map_err(err("draft chain positions"))?;
        }
        for i in 0..steps {
            if i > 0 {
                // the guess sits at position `pos + i`; its hidden input is the block's last output
                self.stream
                    .memcpy_dtod(&self.s.h.slice(0..hid), &mut self.s.mhs.slice_mut(0..hid))
                    .map_err(err("draft chain hidden"))?;
                self.stream
                    .memcpy_dtod(&self.s.dtok, &mut self.s.toks.slice_mut(0..1))
                    .map_err(err("draft chain token"))?;
                self.stream
                    .memcpy_dtod(
                        &self.s.dpos.slice(i - 1..i),
                        &mut self.s.posv.slice_mut(0..1),
                    )
                    .map_err(err("draft chain pos"))?;
                self.captured(0, |g| g.mtp_run(1, true))?;
            }
            self.stream
                .memcpy_dtod(
                    &self.s.dtok,
                    &mut self.s.vtok.slice_mut(VMAX + i..VMAX + i + 1),
                )
                .map_err(err("draft list"))?;
        }
        Ok(())
    }

    /// One speculative decode cycle: drafts up to `depth` tokens after `pending`, feeds `pending` and
    /// the drafts in one pass, and keeps the drafts the model agrees with. Returns the tokens now
    /// fed, starting with `pending`: at least one and at most `most`. [`Self::next_token`] then
    /// gives the next, without waiting for the device.
    pub fn spec_step(&mut self, pending: u32, most: usize) -> Result<Vec<u32>> {
        let t0 = std::time::Instant::now();
        let fed = self.spec_step_inner(pending, most.max(1))?;
        spec_stats(self.depth, fed.len() - 1, t0.elapsed());
        Ok(fed)
    }

    fn spec_step_inner(&mut self, pending: u32, most: usize) -> Result<Vec<u32>> {
        let k = self.depth.min(most - 1).max(1);
        self.has_room(k + 1)?;
        self.queue_drafts(pending, k)?;
        // the drafts go straight into the verify pass: the host first looks when both are done
        let n = k + 1;
        self.stream
            .memcpy_htod(&to_i32(&[pending])?, &mut self.s.toks.slice_mut(0..1))
            .map_err(err("verify token"))?;
        self.stream
            .memcpy_dtod(
                &self.s.vtok.slice(VMAX..VMAX + k),
                &mut self.s.toks.slice_mut(1..n),
            )
            .map_err(err("verify drafts"))?;
        self.stream
            .memcpy_htod(&positions(self.pos, n)?, &mut self.s.posv.slice_mut(0..n))
            .map_err(err("verify pos"))?;
        self.captured(n + 2, |g| g.record_n(n, Pass::Verify))?;
        let got = self
            .stream
            .clone_dtoh(&self.s.vtok)
            .map_err(err("read verify"))?
            .into_iter()
            .map(u32::try_from)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let (own, drafts) = (&got[..n], &got[VMAX..VMAX + k]);
        let a = accepted(own, drafts).min(most - 1);
        // the verify pass left the recurrent state where it was: move it past rows 0..=a, the fed ones
        self.captured(7 + a, |g| g.commit(a + 1))?;
        self.pos += a + 1;
        self.last_row = a;
        self.owed = drafts[..a].to_vec();
        self.chosen = Some(own[a]);
        self.stream
            .memcpy_htod(&[i32::try_from(self.pos)?], &mut self.s.pos)
            .map_err(err("pos"))?;
        self.stream
            .memcpy_htod(&to_i32(&own[a..=a])?, &mut self.s.token)
            .map_err(err("token"))?;
        let mut fed = vec![pending];
        fed.extend_from_slice(&drafts[..a]);
        Ok(fed)
    }

    /// Advances every recurrent state by the first `n` tokens of the verify pass just run.
    fn commit(&mut self, n: usize) -> Result<()> {
        let c = &self.cfg;
        let log = VerifyLog::new(c);
        let keep = (c.conv_kernel - 1) * log.channels;
        let (kg32, vh32, kd32, vd32, n32, ch32) = (
            i32::try_from(c.k_groups)?,
            i32::try_from(c.v_heads)?,
            i32::try_from(c.state_size)?,
            i32::try_from(c.inner / c.v_heads)?,
            i32::try_from(n)?,
            i32::try_from(log.channels)?,
        );
        for l in &mut self.layers {
            let GMixer::Ssm(m) = &mut l.mixer else {
                continue;
            };
            let buf = m.log.as_ref().ok_or_else(|| anyhow!("no verify log"))?;
            self.stream
                .memcpy_dtod(
                    &buf.slice(n * log.channels..n * log.channels + keep),
                    &mut m.conv_state,
                )
                .map_err(err("commit conv"))?;
            let (conv, alpha, beta) = (
                buf.slice(log.conv..log.alpha),
                buf.slice(log.alpha..log.beta),
                buf.slice(log.beta..log.len),
            );
            let mut b = self.stream.launch_builder(&self.f.delta_commit);
            b.arg(&conv)
                .arg(&alpha)
                .arg(&beta)
                .arg(&m.dt_bias)
                .arg(&m.a)
                .arg(&mut m.delta)
                .arg(&kg32)
                .arg(&vh32)
                .arg(&kd32)
                .arg(&vd32)
                .arg(&n32)
                .arg(&ch32);
            unsafe { b.launch(cfg1(c.v_heads, 128)) }.map_err(err("delta_commit"))?;
        }
        Ok(())
    }

    /// Fills the MTP cache for a chunk just fed at positions `pos0..`: entry i pairs token i with
    /// the hidden state of token i-1, and `s.ph` is the one before the chunk.
    fn mtp_fill(&mut self, toks: &[u32], pos0: usize) -> Result<()> {
        let (n, hid) = (toks.len(), self.cfg.hidden);
        self.stream
            .memcpy_htod(&to_i32(toks)?, &mut self.s.toks.slice_mut(0..n))
            .map_err(err("mtp fill"))?;
        self.stream
            .memcpy_htod(&positions(pos0, n)?, &mut self.s.posv.slice_mut(0..n))
            .map_err(err("mtp fill"))?;
        self.stream
            .memcpy_dtod(&self.s.ph, &mut self.s.mhs.slice_mut(0..hid))
            .map_err(err("mtp fill"))?;
        if n > 1 {
            self.stream
                .memcpy_dtod(
                    &self.s.mh.slice(0..(n - 1) * hid),
                    &mut self.s.mhs.slice_mut(hid..n * hid),
                )
                .map_err(err("mtp fill"))?;
        }
        self.mtp_run(n, false)
    }

    /// Runs the MTP block over `n` (token, hidden) pairs: tokens in `s.toks`, positions in
    /// `s.posv`, hidden states in `s.mhs`. With `head`, the guessed next token lands in `s.dtok`.
    /// Recipe derived from llama.cpp's Qwen3.5 MTP graph (MIT).
    fn mtp_run(&mut self, n: usize, head: bool) -> Result<()> {
        let Self {
            cfg: c,
            stream,
            f,
            embd,
            output,
            signs,
            s,
            mtp,
            q8,
            int8,
            split_k,
            max_ctx,
            bits,
            turn,
            ..
        } = self;
        let m = mtp
            .as_mut()
            .ok_or_else(|| anyhow!("this model has no MTP block"))?;
        let heads = Heads {
            stream: &*stream,
            f: &*f,
            c: &*c,
            turn: &*turn,
            bits: *bits,
            split: *split_k,
            max_ctx: *max_ctx,
        };
        let eps = c.eps;
        let ops = Ops {
            stream: &*stream,
            f: &*f,
            eps,
            int8: *int8,
            q8: &*q8,
        };
        let (hid, ffn) = (c.hidden, m.gate.rows());
        let s5120 = signs
            .iter()
            .find(|(w, _)| *w == hid)
            .map(|(_, v)| v)
            .ok_or_else(|| anyhow!("missing sign vector"))?;
        for t in 0..n {
            let tok = s.toks.slice(t..t + 1);
            let mut out = s.h.slice_mut(t * hid..(t + 1) * hid);
            ops.embed(embd, &tok, &mut out, hid)?;
        }
        ops.hadamard(n, &s.h, s5120, &mut s.x, hid, 1)?;
        {
            let mut e = s.cat.slice_mut(0..2 * hid * n);
            let xv = s.x.slice(0..hid * n);
            ops.rms_strided(&xv, hid, &m.enorm, &mut e, 2 * hid, hid, n)?;
        }
        {
            let mut hn = s.cat.slice_mut(hid..2 * hid * n);
            let hv = s.mhs.slice(0..hid * n);
            ops.rms_strided(&hv, hid, &m.hnorm, &mut hn, 2 * hid, hid, n)?;
        }
        ops.mm(n, &m.eh_proj, &s.cat, &mut s.x)?;
        ops.rms(&s.x, &m.attn_norm, &mut s.h, hid, n)?;
        let a = &mut m.attn;
        if head {
            ops.mm(n, &a.q, &s.h, &mut s.qg)?;
        }
        ops.mm(n, &a.k, &s.h, &mut s.k)?;
        ops.mm(n, &a.v, &s.h, &mut s.v)?;
        let (qd, kvd) = (c.heads * c.head_dim, c.kv_heads * c.head_dim);
        // one launch for all rows: every key and value first, then the attention
        let pos = s.posv.slice(0..n);
        heads.store(
            (
                &s.qg.slice(0..n * 2 * qd),
                &s.k.slice(0..n * kvd),
                &s.v.slice(0..n * kvd),
            ),
            (
                &mut s.q.slice_mut(0..n * qd),
                &mut s.gate.slice_mut(0..n * qd),
            ),
            a,
            (n, &pos),
        )?;
        if !head {
            // only the cache entries were wanted: the rest of the block feeds the guess
            return Ok(());
        }
        heads.attend(
            &mut s.sp,
            (
                &s.q.slice(0..n * qd),
                &s.gate.slice(0..n * qd),
                &mut s.ctx.slice_mut(0..n * qd),
            ),
            a,
            (n, *max_ctx, &pos),
        )?;
        ops.mm(n, &a.o, &s.ctx, &mut s.mixed)?;
        ops.add(&mut s.x, &s.mixed, n * hid)?;
        ops.rms(&s.x, &m.post_norm, &mut s.h, hid, n)?;
        ops.mm(n, &m.gate, &s.h, &mut s.g)?;
        ops.mm(n, &m.up, &s.h, &mut s.u)?;
        {
            let n32 = i32::try_from(n * ffn)?;
            let mut b = stream.launch_builder(&f.silu_mul);
            b.arg(&mut s.g).arg(&s.u).arg(&n32);
            unsafe { b.launch(cfg1((n * ffn).div_ceil(256), 256)) }.map_err(err("mtp silu"))?;
        }
        ops.mm(n, &m.down, &s.g, &mut s.d)?;
        ops.add(&mut s.x, &s.d, n * hid)?;
        if head {
            let xl = s.x.slice((n - 1) * hid..n * hid);
            let mut hv = s.h.slice_mut(0..hid);
            ops.rms_strided(&xl, hid, &m.head_norm, &mut hv, hid, hid, 1)?;
            ops.hadamard(1, &s.h, s5120, &mut s.hr, hid, 0)?;
            ops.mm(1, output, &s.hr, &mut s.dlogits)?;
            let (row, at) = (s.dlogits.slice(..), s.posv.slice(n - 1..n));
            ops.pick(1, &row, &at, &s.how, &mut s.dtok.slice_mut(..))?;
        }
        Ok(())
    }

    /// Feeds a whole prompt. Chunks of up to `PB` tokens share one pass over the weights; the state
    /// afterwards matches feeding the tokens one by one through [`Self::step`].
    pub fn prefill(&mut self, toks: &[u32]) -> Result<()> {
        self.has_room(toks.len())?;
        if !self.owed.is_empty() {
            // drafts of the last cycle that have no MTP cache entry yet
            let owed = std::mem::take(&mut self.owed);
            self.mtp_rows(&owed, self.pos - owed.len(), 0)?;
            self.mtp_run(owed.len(), false)?;
        }
        let (mut left, hid) = (toks.len(), self.cfg.hidden);
        for chunk in toks.chunks(PB) {
            let n = chunk.len();
            left -= n;
            if self.mtp_on {
                let before = self.last_row * hid..(self.last_row + 1) * hid;
                self.stream
                    .memcpy_dtod(&self.s.mh.slice(before), &mut self.s.ph)
                    .map_err(err("hidden before the chunk"))?;
            }
            if let [t] = chunk {
                self.step(Some(*t))?;
            } else {
                self.stream
                    .memcpy_htod(&to_i32(chunk)?, &mut self.s.toks.slice_mut(0..n))
                    .map_err(err("toks"))?;
                self.stream
                    .memcpy_htod(&positions(self.pos, n)?, &mut self.s.posv.slice_mut(0..n))
                    .map_err(err("posv"))?;
                self.record_n(n, if left == 0 { Pass::Next } else { Pass::Fill })?;
                self.pos += n;
                self.last_row = n - 1;
                self.chosen = None;
                self.stream
                    .memcpy_htod(&[i32::try_from(self.pos)?], &mut self.s.pos)
                    .map_err(err("pos"))?;
            }
            if self.mtp_on {
                self.mtp_fill(chunk, self.pos - n)?;
            }
        }
        Ok(())
    }

    /// -ln p of each token of `toks` after the first, read as one text from the current position.
    pub fn nll(&mut self, toks: &[u32]) -> Result<Vec<f32>> {
        let hid = self.cfg.hidden;
        let mut out = Vec::with_capacity(toks.len());
        for (i, chunk) in toks.chunks(PB).enumerate() {
            self.prefill(chunk)?;
            let next = to_i32(&toks[i * PB + 1..toks.len().min((i + 1) * PB + 1)])?;
            for (j, want) in next.chunks(VMAX).enumerate() {
                let Self {
                    stream,
                    f,
                    s,
                    signs,
                    output,
                    q8,
                    int8,
                    cfg,
                    ..
                } = self;
                let ops = Ops {
                    stream: &*stream,
                    f: &*f,
                    eps: cfg.eps,
                    int8: *int8,
                    q8: &*q8,
                };
                let n = want.len();
                let sign = signs.iter().find(|(w, _)| *w == hid);
                let (_, sign) = sign.ok_or_else(|| anyhow!("missing sign vector"))?;
                stream
                    .memcpy_dtod(
                        &s.mh.slice(j * VMAX * hid..(j * VMAX + n) * hid),
                        &mut s.h.slice_mut(..n * hid),
                    )
                    .map_err(err("rows to score"))?;
                ops.hadamard(n, &s.h, sign, &mut s.hr, hid, 0)?;
                ops.mm(n, output, &s.hr, &mut s.vlog)?;
                stream
                    .memcpy_htod(want, &mut s.dpos.slice_mut(..n))
                    .map_err(err("targets"))?;
                let vocab = i32::try_from(output.rows())?;
                let mut b = stream.launch_builder(&f.nll);
                b.arg(&s.vlog).arg(&vocab).arg(&s.dpos).arg(&mut s.logits);
                unsafe { b.launch(cfg1(n, 1024)) }.map_err(err("nll"))?;
                let nll = stream.clone_dtoh(&s.logits.slice(..n));
                out.extend(nll.map_err(err("read nll"))?);
            }
        }
        Ok(out)
    }

    /// Records the kernels for `n` tokens. `n == 1` is the decode step (captured into a graph; the
    /// token and position come from device slots); `n > 1` is a prompt chunk (tokens in `s.toks`,
    /// positions in `s.posv`) whose weight matmuls read each weight once for all `n` tokens.
    fn record_n(&mut self, n: usize, pass: Pass) -> Result<()> {
        let verify = pass == Pass::Verify;
        let Self {
            cfg: c,
            stream,
            f,
            embd,
            output,
            out_norm,
            signs,
            layers,
            s,
            q8,
            int8,
            split_k,
            max_ctx,
            bits,
            turn,
            pos,
            ..
        } = self;
        let heads = Heads {
            stream: &*stream,
            f: &*f,
            c: &*c,
            turn: &*turn,
            bits: *bits,
            split: *split_k,
            max_ctx: *max_ctx,
        };
        let eps = c.eps;
        let hid = c.hidden;
        let sg = |w: usize| signs.iter().find(|(x, _)| *x == w).map(|(_, v)| v);
        let s5120 = sg(hid).ok_or_else(|| anyhow!("missing sign vector"))?;
        let s6144 = sg(c.inner).ok_or_else(|| anyhow!("missing sign vector"))?;
        let s17408 = sg(layers[0].gate.rows()).ok_or_else(|| anyhow!("missing sign vector"))?;

        let ops = Ops {
            stream: &*stream,
            f: &*f,
            eps,
            int8: *int8,
            q8: &*q8,
        };
        let hadamard =
            |bn: usize,
             src: &CudaSlice<f32>,
             sign: &CudaSlice<f32>,
             dst: &mut CudaSlice<f32>,
             width: usize,
             after: i32| ops.hadamard(bn, src, sign, dst, width, after);
        let mm =
            |bn: usize, m: &GMat, x: &CudaSlice<f32>, y: &mut CudaSlice<f32>| ops.mm(bn, m, x, y);
        let rms = |x: &CudaSlice<f32>,
                   w: &CudaSlice<f32>,
                   y: &mut CudaSlice<f32>,
                   dim: usize,
                   rows: usize| ops.rms(x, w, y, dim, rows);
        let add = |x: &mut CudaSlice<f32>, y: &CudaSlice<f32>, len: usize| ops.add(x, y, len);
        // embedding: dequantize each token's row, then undo the folded rotation
        for t in 0..n {
            let tok = slot(&s.token, &s.toks, n, t);
            let mut out = s.h.slice_mut(t * hid..(t + 1) * hid);
            ops.embed(embd, &tok, &mut out, hid)?;
        }
        hadamard(n, &s.h, s5120, &mut s.x, hid, 1)?;

        let ffn = layers[0].gate.rows();
        let (kd, vd, vh, kg) = (c.state_size, c.inner / c.v_heads, c.v_heads, c.k_groups);
        let channels = c.inner + 2 * kg * kd;
        let (qd, kvd) = (c.heads * c.head_dim, c.kv_heads * c.head_dim);
        for l in layers.iter_mut() {
            rms(&s.x, &l.attn_norm, &mut s.h, hid, n)?;
            hadamard(n, &s.h, s5120, &mut s.hr, hid, 0)?;
            match &mut l.mixer {
                GMixer::Ssm(m) => {
                    mm(n, &m.qkv, &s.hr, &mut s.qkv)?;
                    mm(n, &m.gate, &s.hr, &mut s.z)?;
                    mm(n, &m.alpha, &s.h, &mut s.alpha)?;
                    mm(n, &m.beta, &s.h, &mut s.beta)?;
                    if n > 1 && kd == 128 && vd == 128 {
                        let log = VerifyLog::new(c);
                        if verify {
                            let old = (c.conv_kernel - 1) * channels;
                            let buf = m.log.as_mut().ok_or_else(|| anyhow!("no verify log"))?;
                            stream
                                .memcpy_dtod(&m.conv_state, &mut buf.slice_mut(0..old))
                                .map_err(err("log conv state"))?;
                            stream
                                .memcpy_dtod(
                                    &s.qkv.slice(0..n * channels),
                                    &mut buf.slice_mut(old..old + n * channels),
                                )
                                .map_err(err("log conv input"))?;
                        }
                        let (ch, ks, nn) = (
                            i32::try_from(channels)?,
                            i32::try_from(c.conv_kernel)?,
                            i32::try_from(n)?,
                        );
                        let qkv = s.qkv.slice(0..n * channels);
                        let mut cout = s.conv_out.slice_mut(0..n * channels);
                        let mut b = stream.launch_builder(&f.ssm_conv_n);
                        b.arg(&qkv)
                            .arg(&mut m.conv_state)
                            .arg(&m.conv)
                            .arg(&mut cout)
                            .arg(&ch)
                            .arg(&ks)
                            .arg(&nn);
                        unsafe { b.launch(cfg1(channels.div_ceil(256), 256)) }
                            .map_err(err("ssm_conv_n"))?;
                        let (kd32, e) = (i32::try_from(kd)?, eps);
                        let mut b = stream.launch_builder(&f.l2_norm_n);
                        b.arg(&mut cout).arg(&kd32).arg(&e).arg(&ch);
                        let cfg = LaunchConfig {
                            grid_dim: (u32::try_from(2 * kg)?, u32::try_from(n)?, 1),
                            block_dim: (128, 1, 1),
                            shared_mem_bytes: 0,
                        };
                        unsafe { b.launch(cfg) }.map_err(err("l2_norm_n"))?;
                        let cout = s.conv_out.slice(0..n * channels);
                        if verify {
                            let buf = m.log.as_mut().ok_or_else(|| anyhow!("no verify log"))?;
                            for (src, at) in [
                                (&cout, log.conv),
                                (&s.alpha.slice(0..n * vh), log.alpha),
                                (&s.beta.slice(0..n * vh), log.beta),
                            ] {
                                stream
                                    .memcpy_dtod(src, &mut buf.slice_mut(at..at + src.len()))
                                    .map_err(err("log state input"))?;
                            }
                        }
                        let store = i32::from(!verify);
                        let (kg32, vh32, kd32, vd32, inner32) = (
                            i32::try_from(kg)?,
                            i32::try_from(vh)?,
                            i32::try_from(kd)?,
                            i32::try_from(vd)?,
                            i32::try_from(c.inner)?,
                        );
                        let mut grouped = s.grouped.slice_mut(0..n * c.inner);
                        let mut b = stream.launch_builder(&f.delta_chunk);
                        b.arg(&cout)
                            .arg(&s.alpha)
                            .arg(&s.beta)
                            .arg(&m.dt_bias)
                            .arg(&m.a)
                            .arg(&s.z)
                            .arg(&m.norm)
                            .arg(&mut m.delta)
                            .arg(&mut grouped)
                            .arg(&kg32)
                            .arg(&vh32)
                            .arg(&kd32)
                            .arg(&vd32)
                            .arg(&eps)
                            .arg(&nn)
                            .arg(&ch)
                            .arg(&inner32)
                            .arg(&store);
                        unsafe { b.launch(cfg1(vh, 512)) }.map_err(err("delta_chunk"))?;
                    } else {
                        for t in 0..n {
                            let qkv = s.qkv.slice(t * channels..(t + 1) * channels);
                            {
                                let mut cout =
                                    s.conv_out.slice_mut(t * channels..(t + 1) * channels);
                                let (ch, ks) =
                                    (i32::try_from(channels)?, i32::try_from(c.conv_kernel)?);
                                let mut b = stream.launch_builder(&f.ssm_conv);
                                b.arg(&qkv)
                                    .arg(&mut m.conv_state)
                                    .arg(&m.conv)
                                    .arg(&mut cout)
                                    .arg(&ch)
                                    .arg(&ks);
                                unsafe { b.launch(cfg1(channels.div_ceil(256), 256)) }
                                    .map_err(err("ssm_conv"))?;
                                let (kd32, e) = (i32::try_from(kd)?, eps);
                                let mut b = stream.launch_builder(&f.l2_norm_rows);
                                b.arg(&mut cout).arg(&kd32).arg(&e);
                                unsafe { b.launch(cfg1(2 * kg, 128)) }.map_err(err("l2"))?;
                            }
                            {
                                let cout = s.conv_out.slice(t * channels..(t + 1) * channels);
                                let (kg32, vh32, kd32, vd32) = (
                                    i32::try_from(kg)?,
                                    i32::try_from(vh)?,
                                    i32::try_from(kd)?,
                                    i32::try_from(vd)?,
                                );
                                let alpha = s.alpha.slice(t * vh..(t + 1) * vh);
                                let beta = s.beta.slice(t * vh..(t + 1) * vh);
                                let z = s.z.slice(t * c.inner..(t + 1) * c.inner);
                                let mut grouped =
                                    s.grouped.slice_mut(t * c.inner..(t + 1) * c.inner);
                                let mut b = stream.launch_builder(&f.delta_step);
                                b.arg(&cout)
                                    .arg(&alpha)
                                    .arg(&beta)
                                    .arg(&m.dt_bias)
                                    .arg(&m.a)
                                    .arg(&z)
                                    .arg(&m.norm)
                                    .arg(&mut m.delta)
                                    .arg(&mut grouped)
                                    .arg(&kg32)
                                    .arg(&vh32)
                                    .arg(&kd32)
                                    .arg(&vd32)
                                    .arg(&eps);
                                unsafe { b.launch(cfg1(vh, 128)) }.map_err(err("delta"))?;
                            }
                        }
                    }
                    hadamard(n, &s.grouped, s6144, &mut s.grouped_r, c.inner, 0)?;
                    mm(n, &m.out, &s.grouped_r, &mut s.mixed)?;
                }
                GMixer::Attn(a) => {
                    mm(n, &a.q, &s.hr, &mut s.qg)?;
                    mm(n, &a.k, &s.hr, &mut s.k)?;
                    mm(n, &a.v, &s.hr, &mut s.v)?;
                    // one launch each for the whole pass: keys and values of every token go into
                    // the cache first, then each token attends up to its own position
                    let posv = if n == 1 {
                        s.pos.slice(0..1)
                    } else {
                        s.posv.slice(0..n)
                    };
                    heads.store(
                        (
                            &s.qg.slice(0..n * 2 * qd),
                            &s.k.slice(0..n * kvd),
                            &s.v.slice(0..n * kvd),
                        ),
                        (
                            &mut s.q.slice_mut(0..n * qd),
                            &mut s.gate.slice_mut(0..n * qd),
                        ),
                        a,
                        (n, &posv),
                    )?;
                    heads.attend(
                        &mut s.sp,
                        (
                            &s.q.slice(0..n * qd),
                            &s.gate.slice(0..n * qd),
                            &mut s.ctx.slice_mut(0..n * qd),
                        ),
                        a,
                        (n, *pos + n, &posv),
                    )?;
                    hadamard(n, &s.ctx, s6144, &mut s.grouped_r, c.inner, 0)?;
                    mm(n, &a.o, &s.grouped_r, &mut s.mixed)?;
                }
            }
            add(&mut s.x, &s.mixed, n * hid)?;
            rms(&s.x, &l.post_norm, &mut s.h, hid, n)?;
            hadamard(n, &s.h, s5120, &mut s.hr, hid, 0)?;
            mm(n, &l.gate, &s.hr, &mut s.g)?;
            mm(n, &l.up, &s.hr, &mut s.u)?;
            {
                let n32 = i32::try_from(n * ffn)?;
                let mut b = stream.launch_builder(&f.silu_mul);
                b.arg(&mut s.g).arg(&s.u).arg(&n32);
                unsafe { b.launch(cfg1((n * ffn).div_ceil(256), 256)) }.map_err(err("silu"))?;
            }
            hadamard(n, &s.g, s17408, &mut s.g_r, ffn, 0)?;
            mm(n, &l.down, &s.g_r, &mut s.d)?;
            add(&mut s.x, &s.d, n * hid)?;
        }
        // hidden state of every token (the MTP block reads it); logits of the last token only
        rms(&s.x, out_norm, &mut s.mh, hid, n)?;
        if verify {
            // verify pass: the model's own choice after every row
            hadamard(n, &s.mh, s5120, &mut s.hr, hid, 0)?;
            mm(n, output, &s.hr, &mut s.vlog)?;
            let rows = s.vlog.slice(..n * output.rows());
            let at = s.posv.slice(..n);
            return ops.pick(n, &rows, &at, &s.how, &mut s.vtok.slice_mut(..n));
        }
        if pass == Pass::Fill {
            return Ok(());
        }
        stream
            .memcpy_dtod(
                &s.mh.slice((n - 1) * hid..n * hid),
                &mut s.h.slice_mut(0..hid),
            )
            .map_err(err("last hidden"))?;
        hadamard(1, &s.h, s5120, &mut s.hr, hid, 0)?;
        mm(1, output, &s.hr, &mut s.logits)?;
        let (row, at) = (s.logits.slice(..), slot(&s.pos, &s.posv, n, n - 1));
        ops.pick(1, &row, &at, &s.how, &mut s.token.slice_mut(..))?;
        if n == 1 {
            let mut b = stream.launch_builder(&f.inc_pos);
            b.arg(&mut s.pos);
            unsafe { b.launch(cfg1(1, 1)) }.map_err(err("inc_pos"))?;
        }
        Ok(())
    }

    /// The token chosen after the last one fed; blocks until the device knows it.
    pub fn next_token(&self) -> Result<u32> {
        if let Some(t) = self.chosen {
            return Ok(t);
        }
        let v = self
            .stream
            .clone_dtoh(&self.s.token)
            .map_err(err("read token"))?;
        Ok(u32::try_from(v[0])?)
    }

    /// The last step's logits on the host.
    pub fn logits(&self) -> Result<Vec<f32>> {
        self.stream
            .clone_dtoh(&self.s.logits)
            .map_err(err("read logits"))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::inference::sampler::SamplerChain;

    /// Cache rows the way `kv_put` writes them, and the values they decode to.
    fn kv_encode(v: &[f32], hd: usize, bits: usize) -> Result<(Vec<i8>, Vec<f32>)> {
        let (mut bytes, mut back) = (Vec::new(), Vec::with_capacity(v.len()));
        for head in v.chunks_exact(hd) {
            let mut scales = Vec::new();
            for b in head.chunks_exact(32) {
                let m = b.iter().fold(0.0_f32, |m, x| m.max(x.abs()));
                let h = crate::exporter::conversion::f32_to_f16(
                    m / if bits == 4 { 15.0 } else { 127.0 },
                );
                let s = crate::profiling::f16_to_f32(h);
                let units = |x: &f32| if s > 0.0 { x / s } else { 0.0 };
                if bits == 4 {
                    let code = |x: &f32| (0.5 * (units(x) + 15.0)).round_ties_even();
                    let q: Vec<u8> = b.iter().map(|x| code(x).clamp(0.0, 15.0) as u8).collect();
                    for w in q.chunks_exact(8) {
                        bytes.extend((0..4).map(|i| (w[i] | w[i + 4] << 4) as i8));
                    }
                    back.extend(q.iter().map(|&u| (2.0 * f32::from(u) - 15.0) * s));
                } else {
                    let q = b.iter().map(|x| units(x).round_ties_even());
                    let q: Vec<f32> = q.map(|q| q.clamp(-127.0, 127.0)).collect();
                    bytes.extend(q.iter().map(|&q| q as i8));
                    back.extend(q.iter().map(|q| q * s));
                }
                scales.extend(h.to_le_bytes().map(|b| b as i8));
            }
            bytes.extend(scales);
        }
        assert_eq!(bytes.len(), v.len() / hd * kv_row_bytes(hd, bits)?);
        Ok((bytes, back))
    }

    /// An attention layer without weights: only its caches and norms.
    fn attn_with(
        stream: &Arc<CudaStream>,
        (kcache, vcache): (CudaSlice<i8>, CudaSlice<i8>),
        norm: &[f32],
    ) -> Result<GAttn> {
        let up = |v: &[f32]| stream.clone_htod(v).map_err(err("upload"));
        let none = || -> Result<GMat> {
            Ok(GMat::F32 {
                buf: up(&[0.0])?,
                rows: 1,
                cols: 1,
            })
        };
        Ok(GAttn {
            q: none()?,
            k: none()?,
            v: none()?,
            o: none()?,
            q_norm: up(norm)?,
            k_norm: up(norm)?,
            kcache,
            vcache,
        })
    }

    fn test_config(head_dim: usize) -> Qwen35Config {
        Qwen35Config {
            heads: 6,
            kv_heads: 2,
            head_dim,
            hidden: 0,
            layers: 0,
            rope_dims: 64,
            rope_base: 1e7,
            eps: 1e-6,
            conv_kernel: 0,
            state_size: 0,
            k_groups: 0,
            v_heads: 0,
            inner: 0,
            vocab: 0,
            context: usize::MAX,
        }
    }

    fn worst_abs(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, |m, d| if d.is_nan() { f32::NAN } else { m.max(d) })
    }

    #[test]
    fn narrow_matrices_are_split_and_full_rounds_are_not() {
        // 34 SMs with a block each
        assert_eq!(mmq_parts(68, 40, 34, 8), 1);
        for (blocks, groups) in [(20, 136), (40, 40), (24, 40), (4, 40), (1, 8)] {
            let s = mmq_parts(blocks, groups, 34, 8);
            let cost = |s: usize| (blocks * s).div_ceil(34) * groups.div_ceil(s);
            assert!((2..=8).contains(&s) && cost(s) < cost(1), "{blocks} {s}");
        }
        assert_eq!(mmq_parts(20, 136, 34, 1), 1);
        assert_eq!(mmq_parts(20, 136, 34, 0), 1);
    }

    #[test]
    fn kv_rows_need_whole_scale_blocks() {
        assert_eq!(kv_row_bytes(256, 8).unwrap(), 272);
        assert_eq!(kv_row_bytes(256, 4).unwrap(), 144);
        assert!(kv_row_bytes(100, 8).is_err());
        assert!(kv_row_bytes(0, 4).is_err());
    }

    /// `attn_prep` must store what [`kv_encode`] stores, keys normalised and rotated like the exact
    /// angles say, also far into a text.
    #[test]
    #[ignore = "needs a CUDA device; run with --ignored attn_prep"]
    fn attn_prep_stores_the_rows_it_should() -> Result<()> {
        let c = test_config(256);
        let (hd, qd, kvd) = (256, c.heads * 256, c.kv_heads * 256);
        let ctx = CudaContext::new(0).map_err(err("CUDA device 0"))?;
        // Safety: one stream, no cross-stream events.
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.new_stream().map_err(err("new stream"))?;
        let f = load_funcs(&ctx)?;
        let turn = stream.clone_htod(&rope_turns(&c)).map_err(err("turns"))?;
        let mut rng = Rng(0x5EED_0C8E);
        let mut rand = |n: usize| (0..n).map(|_| rng.unit()).collect::<Vec<f32>>();
        let (k, v, norm) = (rand(kvd), rand(kvd), rand(hd));
        // query head h holds key head h, then an unused gate
        let qg: Vec<f32> = (0..c.heads)
            .flat_map(|h| {
                let k = &k[h % c.kv_heads * hd..][..hd];
                k.iter().copied().chain(std::iter::repeat_n(0.0, hd))
            })
            .collect();
        let up = |v: &[f32]| stream.clone_htod(v).map_err(err("upload"));
        for (bits, pos) in [([8, 8], 5_usize), ([4, 4], 5), ([8, 4], 262_143)] {
            let cache = |bits| {
                let zeros =
                    stream.alloc_zeros::<i8>((pos + 1) * kvd / hd * kv_row_bytes(hd, bits)?);
                zeros.map_err(err("alloc"))
            };
            let mut a = attn_with(&stream, (cache(bits[0])?, cache(bits[1])?), &norm)?;
            let heads = Heads {
                stream: &stream,
                f: &f,
                c: &c,
                turn: &turn,
                bits,
                split: true,
                max_ctx: pos + 1,
            };
            let (mut q, mut gate) = (up(&vec![0.0; qd])?, up(&vec![0.0; qd])?);
            let at = stream
                .clone_htod(&[i32::try_from(pos)?])
                .map_err(err("upload"))?;
            heads.store(
                (&up(&qg)?.slice(..), &up(&k)?.slice(..), &up(&v)?.slice(..)),
                (&mut q.slice_mut(..), &mut gate.slice_mut(..)),
                &mut a,
                (1, &at.slice(..)),
            )?;
            // the last position only: whole caches are large
            let last = |s: &CudaSlice<i8>| {
                let v = stream.clone_dtoh(&s.slice(s.len() / (pos + 1) * pos..));
                v.map_err(err("download"))
            };
            let turned = stream.clone_dtoh(&q).map_err(err("download"))?;
            let mut want = Vec::new();
            for h in k.chunks_exact(hd) {
                let sq: f32 = h.iter().map(|x| x * x).sum();
                let r = 1.0 / (sq / hd as f32 + c.eps).sqrt();
                let mut h: Vec<f32> = h.iter().zip(&norm).map(|(x, w)| x * r * w).collect();
                for i in 0..c.rope_dims / 2 {
                    let angle = f64::from(c.rope_base).powf(-2.0 * i as f64 / c.rope_dims as f64);
                    let (sn, cs) = (angle * pos as f64).sin_cos();
                    let (x, y) = (f64::from(h[i]), f64::from(h[i + c.rope_dims / 2]));
                    h[i] = (x * cs - y * sn) as f32;
                    h[i + c.rope_dims / 2] = (x * sn + y * cs) as f32;
                }
                want.extend(h);
            }
            let worst = worst_abs(&turned[..kvd], &want);
            assert!(worst < 2e-6, "{bits:?} {pos}: {worst}");
            assert_eq!(last(&a.kcache)?, kv_encode(&turned[..kvd], hd, bits[0])?.0);
            assert_eq!(last(&a.vcache)?, kv_encode(&v, hd, bits[1])?.0);
        }
        Ok(())
    }

    /// `delta_chunk` without store must leave the state alone and give the same output, and
    /// `delta_commit` of the first tokens must give the state those tokens alone lead to.
    #[test]
    #[ignore = "needs a CUDA device; run with --ignored delta_commit"]
    fn delta_commit_replays_the_kept_tokens() -> Result<()> {
        let (kg, vh, kd, vd) = (2_usize, 4_usize, 128_usize, 128_usize);
        let inner = vh * vd;
        let channels = inner + 2 * kg * kd;
        let ctx = CudaContext::new(0).map_err(err("CUDA device 0"))?;
        // Safety: one stream, no cross-stream events.
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.new_stream().map_err(err("new stream"))?;
        let f = load_funcs(&ctx)?;
        let mut rng = Rng(0x5EED_DE17);
        let mut rand = |n: usize, by: f32| {
            let v: Vec<f32> = (0..n).map(|_| rng.unit() * by).collect();
            stream.clone_htod(&v).map_err(err("upload"))
        };
        let (conv, z) = (rand(VMAX * channels, 0.2)?, rand(VMAX * inner, 1.0)?);
        let (alpha, beta) = (rand(VMAX * vh, 1.0)?, rand(VMAX * vh, 1.0)?);
        let (bias, a, norm) = (rand(vh, 1.0)?, rand(vh, 0.5)?, rand(vd, 1.0)?);
        let start = rand(vh * vd * kd, 0.1)?;
        let i = |n: usize| i32::try_from(n).map_err(anyhow::Error::from);
        let (kg32, vh32, kd32, vd32, ch32, inner32) =
            (i(kg)?, i(vh)?, i(kd)?, i(vd)?, i(channels)?, i(inner)?);
        let down = |s: &CudaSlice<f32>| stream.clone_dtoh(s).map_err(err("download"));
        let chunk = |n: usize, store: i32| -> Result<(Vec<f32>, Vec<f32>)> {
            let mut state = start.try_clone().map_err(err("clone"))?;
            let mut out = stream
                .alloc_zeros::<f32>(VMAX * inner)
                .map_err(err("alloc"))?;
            let n32 = i(n)?;
            let mut b = stream.launch_builder(&f.delta_chunk);
            b.arg(&conv)
                .arg(&alpha)
                .arg(&beta)
                .arg(&bias)
                .arg(&a)
                .arg(&z);
            b.arg(&norm).arg(&mut state).arg(&mut out);
            b.arg(&kg32).arg(&vh32).arg(&kd32).arg(&vd32).arg(&1e-6_f32);
            b.arg(&n32).arg(&ch32).arg(&inner32).arg(&store);
            unsafe { b.launch(cfg1(vh, 512)) }.map_err(err("delta_chunk"))?;
            Ok((down(&state)?, down(&out)?))
        };
        let (kept, seen) = chunk(VMAX, 0)?;
        assert_eq!(kept, down(&start)?, "a verify pass must not move the state");
        assert_eq!(seen, chunk(VMAX, 1)?.1);
        // speculative decoding gives the plain tokens only if both kernels agree to the last bit
        let mut state = start.try_clone().map_err(err("clone"))?;
        let mut stepped = Vec::new();
        for t in 0..VMAX {
            let mut out = stream.alloc_zeros::<f32>(inner).map_err(err("alloc"))?;
            let mut b = stream.launch_builder(&f.delta_step);
            let cv = conv.slice(t * channels..);
            let (al, be) = (alpha.slice(t * vh..), beta.slice(t * vh..));
            let zv = z.slice(t * inner..);
            b.arg(&cv).arg(&al).arg(&be).arg(&bias).arg(&a).arg(&zv);
            b.arg(&norm).arg(&mut state).arg(&mut out);
            b.arg(&kg32).arg(&vh32).arg(&kd32).arg(&vd32).arg(&1e-6_f32);
            unsafe { b.launch(cfg1(vh, 128)) }.map_err(err("delta_step"))?;
            stepped.extend(down(&out)?);
        }
        assert!(seen == stepped, "delta_chunk and delta_step differ");
        assert!(down(&state)? == chunk(VMAX, 1)?.0, "states differ");
        for n in 1..=VMAX {
            let mut state = start.try_clone().map_err(err("clone"))?;
            let n32 = i(n)?;
            let mut b = stream.launch_builder(&f.delta_commit);
            b.arg(&conv).arg(&alpha).arg(&beta).arg(&bias).arg(&a);
            b.arg(&mut state).arg(&kg32).arg(&vh32).arg(&kd32);
            b.arg(&vd32).arg(&n32).arg(&ch32);
            unsafe { b.launch(cfg1(vh, 128)) }.map_err(err("delta_commit"))?;
            let worst = worst_abs(&chunk(n, 1)?.0, &down(&state)?);
            assert!(worst < 1e-6, "n={n}: max abs diff {worst}");
        }
        Ok(())
    }

    /// The next `n` tokens after `prompt`, plain (`depth` 0) or speculative with `depth` drafts.
    fn reply_ids(g: &mut Qwen35Gpu, prompt: &[u32], depth: usize, n: usize) -> Result<Vec<u32>> {
        g.reset()?;
        g.use_mtp(depth > 0);
        g.set_mtp_depth(depth.max(1))?;
        g.prefill(prompt)?;
        let mut next = g.next_token()?;
        let mut out = Vec::new();
        while out.len() < n {
            if depth > 0 && g.spec_ready() {
                let room = n - out.len();
                let fed = g.spec_step(next, room)?;
                assert!((1..=room).contains(&fed.len()), "{} of {room}", fed.len());
                out.extend(fed);
            } else {
                out.push(next);
                g.step(None)?;
            }
            next = g.next_token()?;
        }
        Ok(out)
    }

    /// What `pick` must choose, on the host: llama.cpp's filters, then the largest of
    /// logit / temperature plus noise.
    fn pick_host(logits: &[f32], c: &SamplerConfig, pos: i32) -> Result<u32> {
        let mut c = *c;
        if c.top_p < 1.0 && (c.top_k == 0 || c.top_k > 1024) {
            c.top_k = 1024;
        }
        let mut chain = SamplerChain::new(c)?;
        if c.temperature == 0.0 {
            return Ok(chain.sample(logits)?);
        }
        let noise = |id: u32| {
            let at = ((pos as u64 + 1) << 32 | u64::from(id)) + 1;
            let mut z = c.seed.wrapping_add(at.wrapping_mul(0x9E37_79B9_7F4A_7C15));
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            -(-(-(z as f64) * 0.5_f64.powi(64)).ln_1p()).ln()
        };
        let (_, left) = chain.sample_with_probs(logits)?;
        left.iter()
            .map(|t| (f64::from(t.logit) + noise(t.id), t.id))
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, id)| id)
            .ok_or_else(|| anyhow!("no token left"))
    }

    /// Runs the kernel over rows of `n` logits at the given positions.
    fn pick_gpu(
        stream: &Arc<CudaStream>,
        f: &Funcs,
        (x, n): (&[f32], usize),
        pos: &[i32],
        c: &SamplerConfig,
    ) -> Result<Vec<u32>> {
        let up = stream.clone_htod(x).map_err(err("up"))?;
        let at = stream.clone_htod(pos).map_err(err("up"))?;
        let how = stream.clone_htod(&pick_words(c)?).map_err(err("up"))?;
        let mut out = stream.alloc_zeros::<i32>(pos.len()).map_err(err("alloc"))?;
        let mut b = stream.launch_builder(&f.pick);
        let n32 = i32::try_from(n)?;
        b.arg(&up).arg(&n32).arg(&at).arg(&how).arg(&mut out);
        unsafe { b.launch(cfg1(pos.len(), 1024)) }.map_err(err("pick"))?;
        let ids = stream.clone_dtoh(&out).map_err(err("down"))?;
        Ok(ids.into_iter().map(|t| t as u32).collect())
    }

    /// The device must choose the token llama.cpp's filters and the same noise give on the host, for
    /// peaked, flat and tied rows, vocabularies below and above one block of threads, and any filter.
    #[test]
    #[ignore = "needs a CUDA device; run with --ignored pick"]
    fn pick_matches_the_host_sampler() -> Result<()> {
        let ctx = CudaContext::new(0).map_err(err("CUDA device 0"))?;
        let stream = ctx.new_stream().map_err(err("new stream"))?;
        let f = load_funcs(&ctx)?;
        let mut rng = Rng(0x71CC_0DE5);
        let mut unit = || (0..4).fold(0.0, |s, _| s / 256.0 + rng.unit());
        let settings = [
            (0.0, 0, 1.0, 0.0),
            (1.0, 0, 1.0, 0.0),
            (0.8, 0, 1.0, 0.05),
            (1.0, 20, 0.95, 0.05),
            (0.7, 40, 0.9, 0.0),
            (1.3, 1, 1.0, 0.0),
            (1.0, 1000, 1.0, 0.0),
            (2.0, 0, 0.8, 0.0),
            (1.0, 5000, 0.99, 0.01),
        ];
        for n in [700, 5000, 248_320] {
            let rows = 6;
            for (kind, spread, step) in
                [("peaked", 9.0, 0.0), ("flat", 0.4, 0.0), ("tied", 4.0, 0.5)]
            {
                let x: Vec<f32> = (0..rows * n)
                    .map(|_| {
                        let u: f32 = unit();
                        let v = spread * u * u * u;
                        if step > 0.0 {
                            (v / step).round() * step
                        } else {
                            v
                        }
                    })
                    .collect();
                let pos: Vec<i32> = (0..rows as i32).map(|r| r * 977).collect();
                for (i, (temperature, top_k, top_p, min_p)) in settings.into_iter().enumerate() {
                    let c = SamplerConfig {
                        temperature,
                        top_k,
                        top_p,
                        min_p,
                        seed: 0xFEED_0000_0000 + i as u64,
                        ..SamplerConfig::default()
                    };
                    let got = pick_gpu(&stream, &f, (&x, n), &pos, &c)?;
                    let want = x
                        .chunks_exact(n)
                        .zip(&pos)
                        .map(|(row, p)| pick_host(row, &c, *p))
                        .collect::<Result<Vec<_>>>()?;
                    assert_eq!(got, want, "{kind}, {n} tokens, {c:?}");
                }
            }
        }
        Ok(())
    }

    /// Over many positions the drawn tokens must follow the softmax of what the filters leave.
    #[test]
    #[ignore = "needs a CUDA device; run with --ignored pick"]
    fn pick_draws_the_softmax() -> Result<()> {
        let ctx = CudaContext::new(0).map_err(err("CUDA device 0"))?;
        let stream = ctx.new_stream().map_err(err("new stream"))?;
        let f = load_funcs(&ctx)?;
        let row: Vec<f32> = (0..12)
            .map(|i| [2.0, 0.5, 1.5, -1.0][i % 4] - 0.1 * i as f32)
            .collect();
        let draws = 40_000;
        let pos: Vec<i32> = (0..draws).collect();
        let x = row.repeat(draws as usize);
        for (top_k, top_p) in [(0, 1.0), (5, 1.0), (0, 0.8)] {
            let c = SamplerConfig {
                temperature: 0.8,
                top_k,
                top_p,
                seed: 11,
                ..SamplerConfig::default()
            };
            let mut seen = vec![0_u32; row.len()];
            for t in pick_gpu(&stream, &f, (&x, row.len()), &pos, &c)? {
                seen[t as usize] += 1;
            }
            let (_, left) = SamplerChain::new(c)?.sample_with_probs(&row)?;
            for (id, count) in seen.iter().enumerate() {
                let p = left
                    .iter()
                    .find(|t| t.id as usize == id)
                    .map_or(0.0, |t| f64::from(t.p));
                let (want, sd) = (
                    p * f64::from(draws),
                    (p * (1.0 - p) * f64::from(draws)).sqrt(),
                );
                assert!(
                    (f64::from(*count) - want).abs() <= 4.0 * sd,
                    "top-k {top_k}, top-p {top_p}, token {id}: {count} draws, expected {want:.0}"
                );
            }
        }
        Ok(())
    }

    /// Every attention kernel against the same sums on the host in f64, for short and long caches
    /// and one to many tokens. A token must also get the same bits alone as next to others: a verify
    /// pass has to repeat what single steps would have said.
    #[test]
    #[ignore = "needs a CUDA device; run with --ignored attention"]
    fn attention_matches_the_host_and_ignores_other_tokens() -> Result<()> {
        let ctx = CudaContext::new(0).map_err(err("CUDA device 0"))?;
        // Safety: one stream, no cross-stream events.
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.new_stream().map_err(err("new stream"))?;
        let f = load_funcs(&ctx)?;
        // attn_rows in its formats (half precision), attn_decode, attn_split
        for (hd, split, bits, most) in [
            (256, true, [8, 8], 2e-3),
            (256, true, [8, 4], 2e-3),
            (256, true, [4, 4], 2e-3),
            (256, false, [8, 8], 1e-4),
            (128, true, [8, 8], 1e-4),
        ] {
            let c = test_config(hd);
            let top = if split { ctx_limit(&c) } else { SINGLE_MAX };
            let (qd, kvd) = (c.heads * hd, c.kv_heads * hd);
            let mut rng = Rng(0x5EED_5911);
            // queries scaled up so the softmax is peaked and the running maximum moves
            let mut rand =
                |n: usize, by: f32| (0..n).map(|_| rng.unit() * by).collect::<Vec<f32>>();
            let (q_host, gate_host) = (rand(PB * qd, 4.0), rand(PB * qd, 1.0));
            let ((kb, kh), (vb, vh)) = (
                kv_encode(&rand(top * kvd, 1.0), hd, bits[0])?,
                kv_encode(&rand(top * kvd, 1.0), hd, bits[1])?,
            );
            let up = |v: &[f32]| stream.clone_htod(v).map_err(err("upload"));
            let up8 = |v: &[i8]| stream.clone_htod(v).map_err(err("upload"));
            let (q, gate) = (up(&q_host)?, up(&gate_host)?);
            let a = attn_with(&stream, (up8(&kb)?, up8(&vb)?), &[0.0])?;
            let turn = stream.clone_htod(&rope_turns(&c)).map_err(err("turns"))?;
            let heads = Heads {
                stream: &stream,
                f: &f,
                c: &c,
                turn: &turn,
                bits,
                split,
                max_ctx: top,
            };
            let z = |n: usize| stream.alloc_zeros::<f32>(n).map_err(err("alloc"));
            let mut sp = SplitBufs {
                m: z(c.heads * SPLITS * PB)?,
                s: z(c.heads * SPLITS * PB)?,
                acc: z(c.heads * SPLITS * hd * PB)?,
            };
            // tokens `from..to` of a pass whose first token sits at position `first`
            let mut run = |first: usize, from: usize, to: usize| -> Result<Vec<f32>> {
                let posd = positions(first + from, to - from)?;
                let posd = stream.clone_htod(&posd).map_err(err("upload pos"))?;
                let mut out = z((to - from) * qd)?;
                heads.attend(
                    &mut sp,
                    (
                        &q.slice(from * qd..),
                        &gate.slice(from * qd..),
                        &mut out.slice_mut(..),
                    ),
                    &a,
                    (to - from, first + to, &posd.slice(..)),
                )?;
                stream.clone_dtoh(&out).map_err(err("download"))
            };
            let host = |keys: usize, t: usize| -> Vec<f32> {
                let mut out = Vec::with_capacity(qd);
                for h in 0..c.heads {
                    let at = |p: usize| p * kvd + h / (c.heads / c.kv_heads) * hd;
                    let i = t * qd + h * hd;
                    let sc: Vec<f64> = (0..keys)
                        .map(|p| {
                            let k = &kh[at(p)..at(p) + hd];
                            let dot = q_host[i..i + hd].iter().zip(k);
                            let dot: f64 = dot.map(|(a, b)| f64::from(*a) * f64::from(*b)).sum();
                            dot / (hd as f64).sqrt()
                        })
                        .collect();
                    let m = sc.iter().copied().fold(f64::MIN, f64::max);
                    let e: Vec<f64> = sc.iter().map(|s| (s - m).exp()).collect();
                    let mut acc = vec![0.0_f64; hd];
                    for (p, e) in e.iter().enumerate() {
                        for (a, v) in acc.iter_mut().zip(&vh[at(p)..at(p) + hd]) {
                            *a += e * f64::from(*v);
                        }
                    }
                    let tot: f64 = e.iter().sum();
                    for (a, g) in acc.iter().zip(&gate_host[i..i + hd]) {
                        out.push((a / tot / (1.0 + (-f64::from(*g)).exp())) as f32);
                    }
                }
                out
            };
            for (first, n) in [
                (0, 1),
                (0, 4),
                (0, PB),
                (60, 5),
                (SPLIT_MIN - 2, 4),
                (3000, 37),
                (SINGLE_MAX - 4, 4),
                (20_000, 3),
                (top - PB, PB),
                (top - 4, 4),
            ] {
                if first + n > top {
                    continue;
                }
                let together = run(first, 0, n)?;
                for t in [0, n - 1] {
                    let got = &together[t * qd..(t + 1) * qd];
                    let worst = worst_abs(got, &host(first + t + 1, t));
                    assert!(
                        worst < most,
                        "{hd} {split} {bits:?}: {first}+{t} of {n}: {worst}"
                    );
                }
                if n <= VMAX {
                    for t in 0..n {
                        assert!(
                            run(first, t, t + 1)? == together[t * qd..(t + 1) * qd],
                            "{hd} {split} {bits:?}: {first}+{t} differs next to {n} tokens"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    /// `q2r_mmq` must match `q2r_imma` on random repacked weights and int8 activations (ragged
    /// rows and token counts). Both sum each 64-block exactly in int32 and scale the same way.
    #[test]
    #[ignore = "needs a CUDA device; run with --ignored q2r_mmq"]
    fn q2r_mmq_matches_q2r_imma() -> Result<()> {
        let (rows, cols) = (301_usize, 256_usize);
        let nb = cols / 64;
        let ctx = CudaContext::new(0).map_err(err("CUDA device 0"))?;
        // Safety: one stream, no cross-stream events.
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.new_stream().map_err(err("new stream"))?;
        let f = load_funcs(&ctx)?;
        let mut rng = Rng(0x00A1_1CE5);
        // 16 crumbs per word, each 0..=2 (codes -1, 0, +1)
        let codes: Vec<u32> = (0..rows * nb * 4)
            .map(|_| (0..16).fold(0_u32, |w, j| w | (u32::from(rng.byte()) % 3) << (2 * j)))
            .collect();
        let scales: Vec<u16> = (0..rows * nb)
            .map(|_| 0x3000 + u16::from(rng.byte()) * 8)
            .collect();
        let cd = stream.clone_htod(&codes).map_err(err("upload"))?;
        let sd = stream.clone_htod(&scales).map_err(err("upload"))?;
        let (r32, c32) = (i32::try_from(rows)?, i32::try_from(cols)?);
        for n in [5_usize, 33, 64] {
            let qx: Vec<i8> = (0..n * cols).map(|_| rng.byte() as i8).collect();
            let sx: Vec<f32> = (0..n * nb).map(|_| rng.unit().abs() + 0.01).collect();
            let qd = stream.clone_htod(&qx).map_err(err("upload"))?;
            let xd = stream.clone_htod(&sx).map_err(err("upload"))?;
            let n32 = i32::try_from(n)?;
            let run = |mmq: bool| -> Result<Vec<f32>> {
                let mut y = stream.alloc_zeros::<f32>(n * rows).map_err(err("alloc"))?;
                let func = if mmq { &f.q2r_mmq } else { &f.q2r_imma };
                let mut b = stream.launch_builder(func);
                b.arg(&cd).arg(&sd).arg(&qd).arg(&xd).arg(&mut y);
                b.arg(&r32).arg(&c32).arg(&n32);
                let cfg = if mmq {
                    LaunchConfig {
                        grid_dim: (
                            u32::try_from(rows.div_ceil(128))?,
                            u32::try_from(n.div_ceil(64))?,
                            1,
                        ),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    }
                } else {
                    cfg1(rows.div_ceil(64), 128)
                };
                unsafe { b.launch(cfg) }.map_err(err("launch"))?;
                stream.clone_dtoh(&y).map_err(err("download"))
            };
            let (want, got) = (run(false)?, run(true)?);
            let worst = want
                .iter()
                .zip(&got)
                .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
                .fold(0.0_f32, f32::max);
            assert!(worst < 1e-5, "n={n}: max relative diff {worst}");
        }
        Ok(())
    }

    /// The ternary kernels must match the repacked ones on the same weights and activations: same
    /// integers per 64-value block, same scaling, for decode, verify and prompt widths.
    #[test]
    #[ignore = "needs a CUDA device; run with --ignored ternary_mm"]
    fn ternary_mm_matches_repacked() -> Result<()> {
        // the last tile of 16 rows is not full
        let (rows, cols) = (301_usize, 5120_usize);
        let q2 = ternary::tests::sample(rows * cols / ternary::GROUP);
        let p = ternary::pack(&q2, cols).ok_or_else(|| anyhow!("sample must pack"))?;
        let (codes, scales) = repack_q2(&q2);
        let ctx = CudaContext::new(0).map_err(err("CUDA device 0"))?;
        // Safety: one stream, no cross-stream events.
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.new_stream().map_err(err("new stream"))?;
        let f = load_funcs(&ctx)?;
        let up = |v: &[u32]| stream.clone_htod(v).map_err(err("upload"));
        let old = GMat::Q2R {
            codes: up(&codes)?,
            scales: stream.clone_htod(&scales).map_err(err("upload"))?,
            rows,
            cols,
        };
        let new = GMat::Tern {
            a: up(&p.a)?,
            b: up(&p.b)?,
            c: up(&p.c)?,
            rows,
            cols,
        };
        let q8 = Q8::new(&stream, cols)?;
        let ops = Ops {
            stream: &stream,
            f: &f,
            eps: 1e-6,
            int8: true,
            q8: &q8,
        };
        let mut rng = Rng(0x00A1_1CE5);
        for n in [1_usize, 2, 4, 5, 33, 64, 65, PB] {
            let x: Vec<f32> = (0..n * cols).map(|_| rng.unit()).collect();
            let x = stream.clone_htod(&x).map_err(err("upload"))?;
            let run = |m: &GMat| -> Result<Vec<f32>> {
                let mut y = stream.alloc_zeros::<f32>(n * rows).map_err(err("alloc"))?;
                ops.mm(n, m, &x, &mut y)?;
                stream.clone_dtoh(&y).map_err(err("download"))
            };
            let (want, got) = (run(&old)?, run(&new)?);
            let worst = want
                .iter()
                .zip(&got)
                .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
                .fold(0.0_f32, f32::max);
            assert!(worst < 1e-5, "n={n}: max relative diff {worst}");
        }
        let table = tern_host(&ctx, &p, rows, cols)?;
        for row in [0_i32, 300] {
            let tok = stream.clone_htod(&[row]).map_err(err("upload"))?;
            let run = |m: &GMat| -> Result<Vec<f32>> {
                let mut y = stream.alloc_zeros::<f32>(cols).map_err(err("alloc"))?;
                // inside a graph, as in decode: some driver calls are not allowed there
                stream
                    .begin_capture(
                        driver_sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                    )
                    .map_err(err("begin capture"))?;
                let r = ops.embed(m, &tok.slice(0..1), &mut y.slice_mut(0..cols), cols);
                let g = stream
                    .end_capture(driver_sys::CUgraphInstantiate_flags(0))
                    .map_err(err("end capture"))?
                    .ok_or_else(|| anyhow!("no graph"))?;
                r?;
                g.launch().map_err(err("launch graph"))?;
                stream.clone_dtoh(&y).map_err(err("download"))
            };
            assert_eq!(run(&old)?, run(&new)?, "row {row}");
            assert_eq!(run(&old)?, run(&table)?, "row {row} from RAM");
        }
        Ok(())
    }

    /// Prints the time of four feed-forward matrices (17408 x 5120, more than the L2 cache holds)
    /// in both layouts.
    #[test]
    #[ignore = "benchmark on a CUDA device; run with --ignored --nocapture ternary_speed"]
    fn ternary_speed() -> Result<()> {
        let ctx = CudaContext::new(0).map_err(err("CUDA device 0"))?;
        // Safety: one stream, no cross-stream events.
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.new_stream().map_err(err("new stream"))?;
        let f = load_funcs(&ctx)?;
        for (rows, cols) in [
            (4 * 17_408_usize, 5120_usize),
            (5120, 17_408),
            (10_240, 5120),
        ] {
            println!("{rows} x {cols}");
            let q2 = ternary::tests::sample(rows * cols / ternary::GROUP);
            let (codes, scales) = repack_q2(&q2);
            let old = GMat::Q2R {
                codes: stream.clone_htod(&codes).map_err(err("upload"))?,
                scales: stream.clone_htod(&scales).map_err(err("upload"))?,
                rows,
                cols,
            };
            let p = ternary::pack(&q2, cols).ok_or_else(|| anyhow!("sample must pack"))?;
            let up = |v: &[u32]| stream.clone_htod(v).map_err(err("upload"));
            let new = GMat::Tern {
                a: up(&p.a)?,
                b: up(&p.b)?,
                c: up(&p.c)?,
                rows,
                cols,
            };
            let q8 = Q8::new(&stream, cols)?;
            let ops = Ops {
                stream: &stream,
                f: &f,
                eps: 1e-6,
                int8: true,
                q8: &q8,
            };
            let mut rng = Rng(7);
            let x: Vec<f32> = (0..PB * cols).map(|_| rng.unit()).collect();
            let x = stream.clone_htod(&x).map_err(err("upload"))?;
            let mut y = stream.alloc_zeros::<f32>(PB * rows).map_err(err("alloc"))?;
            for n in [1, 4, 64, PB] {
                let mut time = |m: &GMat| -> Result<f64> {
                    let mut best = f64::MAX;
                    for _ in 0..5 {
                        stream.synchronize().map_err(err("sync"))?;
                        let t = std::time::Instant::now();
                        for _ in 0..25 {
                            ops.mm(n, m, &x, &mut y)?;
                        }
                        stream.synchronize().map_err(err("sync"))?;
                        best = best.min(t.elapsed().as_secs_f64() * 4e4);
                    }
                    Ok(best)
                };
                println!("n={n}: {:.0} us -> {:.0} us", time(&old)?, time(&new)?);
            }
        }
        Ok(())
    }

    /// The model of the tests below: they need a CUDA device, `THME_REAL_MODEL_TESTS=1` and
    /// `THME_QWEN35_GGUF` set to a Bonsai (qwen35) GGUF with an MTP block, and are skipped otherwise.
    pub(crate) fn real_model() -> Option<std::path::PathBuf> {
        let on = std::env::var_os("THME_REAL_MODEL_TESTS");
        let path = on.and_then(|_| std::env::var_os("THME_QWEN35_GGUF"));
        if path.is_none() {
            eprintln!("SKIP: set THME_REAL_MODEL_TESTS=1 and THME_QWEN35_GGUF");
        }
        path.map(Into::into)
    }

    /// A verify pass and its commit must repeat single steps to the bit, in the hidden state of
    /// every row and in the state they leave: drafts change the speed and never the text.
    #[test]
    fn verify_passes_have_the_bits_of_single_steps() -> Result<()> {
        let Some(path) = real_model() else {
            return Ok(());
        };
        let text = (0..400).fold(String::new(), |s, i| {
            s + &format!(
                "Lamp {i} was lit at {} and burned {} hours. ",
                i * 7 % 24,
                i * 13 % 97
            )
        });
        let ids = crate::text::Tokenizer::from_gguf(&path)?.encode(&text, false)?;
        let model = Qwen35Model::load(&path)?;
        let hid = model.config.hidden;
        for layout in [Q2Layout::Ternary, Q2Layout::Repacked, Q2Layout::Native] {
            let mut g = Qwen35Gpu::from_model_with(&model, layout)?;
            // one key range, several, and many tiles in each
            for len in [5, 600, 3000] {
                g.reset()?;
                g.prefill(&ids[..len])?;
                g.snapshot()?;
                let read = |g: &Qwen35Gpu, rows: usize| {
                    let v = g.stream.clone_dtoh(&g.s.mh.slice(0..rows * hid));
                    v.map_err(err("read hidden states"))
                };
                let next = &ids[len..len + 12];
                let mut single = Vec::new();
                for t in next {
                    g.step(Some(*t))?;
                    single.extend(read(&g, 1)?);
                }
                for n in 2..=VMAX {
                    g.restore()?;
                    let mut many = Vec::new();
                    for rows in next.chunks_exact(n) {
                        let toks: Vec<i32> = rows.iter().map(|t| *t as i32).collect();
                        let pos: Vec<i32> = (g.pos..g.pos + n).map(|p| p as i32).collect();
                        let mut to = g.s.toks.slice_mut(0..n);
                        g.stream.memcpy_htod(&toks, &mut to).map_err(err("toks"))?;
                        let mut to = g.s.posv.slice_mut(0..n);
                        g.stream.memcpy_htod(&pos, &mut to).map_err(err("pos"))?;
                        g.record_n(n, Pass::Verify)?;
                        many.extend(read(&g, n)?);
                        g.commit(n)?;
                        g.pos += n;
                    }
                    let off = many.iter().zip(&single).position(|(a, b)| a != b);
                    assert_eq!(
                        off.map(|i| i / hid),
                        None,
                        "{layout:?}, {len} tokens, {n} per pass: row"
                    );
                }
            }
        }
        Ok(())
    }

    /// Every MTP depth must emit the same tokens as plain decode, greedy or sampled.
    #[test]
    fn mtp_depths_match_plain_decode() -> Result<()> {
        let Some(path) = real_model() else {
            return Ok(());
        };
        let tok = crate::text::Tokenizer::from_gguf(&path)?;
        // thinking off, as the serve default
        let prompt = tok.encode(
            "<|im_start|>user\nWrite a short story about a lighthouse.<|im_end|>\n\
             <|im_start|>assistant\n<think>\n\n</think>\n\n",
            false,
        )?;
        let model = Qwen35Model::load(&path)?;
        let mut g = Qwen35Gpu::from_model_with(&model, Q2Layout::Ternary)?;
        let drawn = |top_k, seed| SamplerConfig {
            temperature: 1.0,
            top_k,
            seed,
            ..SamplerConfig::default()
        };
        let mut texts = Vec::new();
        for c in [
            SamplerConfig::default(),
            drawn(20, 1),
            drawn(20, 2),
            drawn(0, 1),
        ] {
            g.set_sampling(&c)?;
            let plain = reply_ids(&mut g, &prompt, 0, 120)?;
            for depth in 1..=MTP_DEPTH_MAX {
                assert_eq!(
                    reply_ids(&mut g, &prompt, depth, 120)?,
                    plain,
                    "depth {depth}, {c:?}"
                );
            }
            assert!(!texts.contains(&plain), "another setting, the same text");
            texts.push(plain);
        }
        Ok(())
    }

    /// Whatever follows a speculative cycle, every position gets its entry in the MTP cache: a hole
    /// would cost later drafts their context.
    #[test]
    fn the_mtp_cache_has_no_holes() -> Result<()> {
        let Some(path) = real_model() else {
            return Ok(());
        };
        let tok = crate::text::Tokenizer::from_gguf(&path)?;
        let ids = tok.encode("One, two, three, four, five, six, seven, eight,", false)?;
        let mut g = Qwen35Gpu::from_model_with(&Qwen35Model::load(&path)?, Q2Layout::Ternary)?;
        g.use_mtp(true);
        g.set_mtp_depth(MTP_DEPTH_MAX)?;
        g.prefill(&ids)?;
        for most in [4, 1, 2, 4] {
            let next = g.next_token()?;
            g.spec_step(next, most)?;
        }
        g.prefill(&ids[..3])?;
        let next = g.next_token()?;
        g.spec_step(next, 4)?;
        g.prefill(&ids[..1])?;
        let mtp = g.mtp.as_ref().ok_or_else(|| anyhow!("no MTP block"))?;
        let row = g.cfg.kv_heads * kv_row_bytes(g.cfg.head_dim, 8)?;
        let keys = g
            .stream
            .clone_dtoh(&mtp.attn.kcache)
            .map_err(err("cache"))?;
        let empty: Vec<usize> = keys
            .chunks_exact(row)
            .enumerate()
            .filter(|(_, k)| k.iter().all(|b| *b == 0))
            .map(|(at, _)| at)
            .collect();
        assert_eq!(empty, (g.position()..g.max_ctx()).collect::<Vec<_>>());
        Ok(())
    }

    #[test]
    fn accepted_counts_the_drafts_the_verify_pass_confirms() {
        assert_eq!(accepted(&[5, 6, 7], &[5, 6]), 2);
        assert_eq!(accepted(&[5, 9, 7], &[5, 6]), 1);
        assert_eq!(accepted(&[4, 6, 7], &[5, 6]), 0);
        assert_eq!(accepted(&[5, 6, 7, 8], &[5, 6, 7]), 3);
        assert_eq!(accepted(&[5], &[5]), 1);
    }

    #[test]
    fn mtp_depth_is_bounded_by_the_verify_width() {
        assert_eq!(MTP_DEPTH_MAX + 1, VMAX);
    }

    use crate::inference::gpu::quants::tests::{random_blocks, Rng};
    use crate::parser::gguf::GgmlType;

    const TYPES: [GgmlType; 11] = [
        GgmlType::Q8_0,
        GgmlType::Q4_K,
        GgmlType::Q5_K,
        GgmlType::Q6_K,
        GgmlType::Q4_1,
        GgmlType::Q5_0,
        GgmlType::Q5_1,
        GgmlType::Q3_K,
        GgmlType::Q2_K,
        GgmlType::F16,
        GgmlType::BF16,
    ];

    /// `Ops::mm` on a quantized matrix against the CPU decode of the same bytes, for `n` tokens.
    /// With `n == 1` the same launch is also recorded into a CUDA graph, as the decode step does.
    fn check_mm(ty: GgmlType, n: usize) -> Result<()> {
        let (rows, cols) = (7, 512);
        let ctx = CudaContext::new(0).map_err(err("CUDA device 0"))?;
        // Safety: as in `from_model_with`, one stream, no cross-stream events (graph capture).
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.new_stream().map_err(err("new stream"))?;
        let module = quants::load_kernels(&ctx)?;
        let f = load_funcs(&ctx)?;
        let q8 = Q8 {
            qx: stream.alloc_zeros::<i8>(1).map_err(err("alloc"))?,
            sx: stream.alloc_zeros::<f32>(1).map_err(err("alloc"))?,
            sq: stream.alloc_zeros::<i32>(1).map_err(err("alloc"))?,
            part: stream.alloc_zeros::<f32>(1).map_err(err("alloc"))?,
            slots: 1,
        };
        let ops = Ops {
            stream: &stream,
            f: &f,
            eps: 1e-6,
            int8: false,
            q8: &q8,
        };
        let mut rng = Rng(0xC0DE_0001 + ty.type_size() as u64 + 97 * n as u64);
        let bytes = random_blocks(&mut rng, ty, rows * cols / ty.block_size());
        let x: Vec<f32> = (0..n * cols).map(|_| rng.unit()).collect();

        let cpu = Mat::Quant {
            ty,
            off: 0,
            rows,
            cols,
        };
        let stored = Weights::Owned(bytes.clone());
        let mut want = vec![0.0_f32; n * rows];
        for t in 0..n {
            cpu.matvec(
                &stored,
                &x[t * cols..(t + 1) * cols],
                &mut want[t * rows..(t + 1) * rows],
            );
        }

        let gm = GMat::Quant(QuantMat::upload(&stream, &module, ty, rows, cols, &bytes)?);
        let xd = stream.clone_htod(&x).map_err(err("upload x"))?;
        let mut yd = stream
            .alloc_zeros::<f32>(n * rows)
            .map_err(err("alloc y"))?;
        ops.mm(n, &gm, &xd, &mut yd)?;
        let mut got = stream.clone_dtoh(&yd).map_err(err("download y"))?;

        if n == 1 {
            let mut yg = stream.alloc_zeros::<f32>(rows).map_err(err("alloc y"))?;
            stream
                .begin_capture(driver_sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
                .map_err(err("begin capture"))?;
            let rec = ops.mm(1, &gm, &xd, &mut yg);
            let graph = stream
                .end_capture(driver_sys::CUgraphInstantiate_flags(0))
                .map_err(err("end capture"))?;
            rec?;
            graph
                .ok_or_else(|| anyhow!("capture produced no graph"))?
                .launch()
                .map_err(err("graph launch"))?;
            got = stream.clone_dtoh(&yg).map_err(err("download graph y"))?;
        }

        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            let bound = 1e-3 * w.abs().max(1.0);
            if (g - w).abs() > bound {
                bail!(
                    "{} n={n} value {i}: gpu {g} vs cpu {w} (bound {bound})",
                    ty.type_name()
                );
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "needs a CUDA device; run with --ignored quant_mm"]
    fn quant_mm_matches_cpu_decode_for_every_type() -> Result<()> {
        for ty in TYPES {
            check_mm(ty, 1)?;
            check_mm(ty, 3)?;
        }
        Ok(())
    }
}
