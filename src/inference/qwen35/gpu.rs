// SPDX-License-Identifier: AGPL-3.0-only
//! CUDA decode path for the Qwen3.5 hybrid (Bonsai): packed `Q2_0` weights stay packed in VRAM,
//! every layer op runs on the device, only the chosen token comes back to the host.

pub use super::Q2Layout;
use super::{ternary, Mat, Mixer, Qwen35Config, Qwen35Model, Weights};
use crate::inference::gpu::quants::{self, QuantMat};
use anyhow::{anyhow, bail, Result};
use cudarc::driver::{
    sys as driver_sys, CudaContext, CudaFunction, CudaGraph, CudaSlice, CudaStream, CudaView,
    CudaViewMut, LaunchConfig, PinnedHostSlice, PushKernelArg,
};
use cudarc::nvrtc::Ptx;
use std::sync::Arc;

/// Most positions the CUDA decode path can be opened with: a split-K chunk of `MAX_CTX / SPLITS`
/// scores (32 KB) must fit in the 48 KB of shared memory a block may ask for.
pub const MAX_CTX: usize = 65536;
/// Positions held when the caller names no context size.
pub const DEFAULT_CTX: usize = 4096;
/// Longest context the one-block-per-head kernel can score (32 KB shared); above it split-K is
/// always used.
const SINGLE_MAX: usize = 8192;
/// Split-K attention: chunks per head once the context passes `SPLIT_MIN` keys (below it one chunk).
const SPLITS: usize = 8;
const SPLIT_MIN: usize = 512;
/// Prompt tokens that share one cache read in `attn_split_n` (`AT` in the kernel).
const ATTN_SHARE: usize = 8;
/// The same for `attn_mma_n` (`MT` in the kernel).
const ATTN_MMA_SHARE: usize = 32;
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
    q: GMat,
    k: GMat,
    v: GMat,
    o: GMat,
    q_norm: CudaSlice<f32>,
    k_norm: CudaSlice<f32>,
    gate: GMat,
    up: GMat,
    down: GMat,
    kcache: CudaSlice<i8>,
    vcache: CudaSlice<i8>,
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
    tern_dp4a_n1: CudaFunction,
    tern_dp4a_n2: CudaFunction,
    tern_dp4a_n4: CudaFunction,
    tern_mmq: CudaFunction,
    sum_parts: CudaFunction,
    f32_matmul_n: CudaFunction,
    attn_prep: CudaFunction,
    attn_decode: CudaFunction,
    attn_split: CudaFunction,
    attn_split_n: CudaFunction,
    attn_mma_n: CudaFunction,
    attn_merge: CudaFunction,
    argmax: CudaFunction,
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
    /// Hidden state of the token before the current chunk.
    ph: CudaSlice<f32>,
    /// MTP input: [embedding norm, hidden norm] per token.
    cat: CudaSlice<f32>,
    dtok: CudaSlice<i32>,
    /// The chained drafts of one cycle and the positions they sit at, kept on the device.
    dlist: CudaSlice<i32>,
    dpos: CudaSlice<i32>,
    dlogits: CudaSlice<f32>,
    /// Logits and greedy tokens of every row of a verify pass.
    vlog: CudaSlice<f32>,
    vtok: CudaSlice<i32>,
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
    /// Row of `s.mh` holding the last fed token's hidden state.
    last_row: usize,
    /// Split-K FlashDecode for the attention layers (`calculus::Options::split_k_decode`).
    split_k: bool,
    /// Positions the KV cache holds.
    max_ctx: usize,
}

/// Int8 copy of an activation vector (one scale per 64 values) for the dp4a matvec.
struct Q8 {
    qx: CudaSlice<i8>,
    sx: CudaSlice<f32>,
    sq: CudaSlice<i32>,
    /// Partial results of a matrix split by columns (see [`mmq_parts`]).
    part: CudaSlice<f32>,
    /// `tern_mmq` blocks the GPU runs at once.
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

/// The ternary kernels walk eight 128-value groups side by side: rows must be a multiple of this.
const TERN_COLS: usize = 8 * ternary::GROUP;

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
    if layout != Q2Layout::Ternary || cols % TERN_COLS != 0 {
        return Ok(None);
    }
    ternary::pack_parallel(&w[*off..*off + rows * (cols / 64) * 18])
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
            slots: 2 * usize::try_from(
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

/// Bytes of one key or value head at one position: int8 values and one f16 scale per 32.
fn kv_row_bytes(head_dim: usize) -> Result<usize> {
    if head_dim == 0 || !head_dim.is_multiple_of(32) {
        bail!("the native engine needs a head size that is a multiple of 32, not {head_dim}");
    }
    Ok(head_dim + head_dim / 16)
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
                let (blocks, groups) = (rows.div_ceil(128), cols / ternary::GROUP);
                let parts = mmq_parts(blocks, groups, q8.slots, (PART_LEN / (bn * rows)).min(8));
                let span = i32::try_from(groups.div_ceil(parts))?;
                let cfg = LaunchConfig {
                    grid_dim: (
                        u32::try_from(blocks)?,
                        u32::try_from(bn.div_ceil(128))?,
                        u32::try_from(parts)?,
                    ),
                    block_dim: (256, 1, 1),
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
            let (func, cfg) = match rows_per_warp() {
                1 => (&f.tern_dp4a_n1, cfg1(rows.div_ceil(32), 256)),
                4 => (&f.tern_dp4a_n4, cfg1(rows.div_ceil(128), 256)),
                _ => (&f.tern_dp4a_n2, cfg1(rows.div_ceil(64), 256)),
            };
            let mut ys = y.slice_mut(0..bn * rows);
            let mut b = stream.launch_builder(func);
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
            unsafe { b.launch(cfg) }.map_err(err("ternary matmul"))?;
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
        if let (true, GMat::Q2 { buf, .. }) = (self.int8 && (2..=VMAX).contains(&bn), m) {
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
        tern_dp4a_n1: ld("tern_dp4a_n1")?,
        tern_dp4a_n2: ld("tern_dp4a_n2")?,
        tern_dp4a_n4: ld("tern_dp4a_n4")?,
        tern_mmq: ld("tern_mmq")?,
        sum_parts: ld("sum_parts")?,
        f32_matmul_n: ld("f32_matmul_n")?,
        attn_prep: ld("attn_prep")?,
        attn_decode: ld("attn_decode")?,
        attn_split: ld("attn_split")?,
        attn_split_n: ld("attn_split_n")?,
        attn_mma_n: ld("attn_mma_n")?,
        attn_merge: ld("attn_merge")?,
        argmax: ld("argmax_f32")?,
        inc_pos: ld("inc_pos")?,
    })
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

/// How many drafts the verify pass confirms: draft `j` stands while the model's greedy token after
/// row `j` equals it. Rows past the first miss are discarded.
/// Prints cycles, accepted drafts and milliseconds per cycle every 40 cycles when
/// `THME_SPEC_STATS` is set (a measuring aid, off by default).
static DRAFT_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn spec_stats(depth: usize, accepted: usize, took: std::time::Duration) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("THME_SPEC_STATS").is_some()) {
        return;
    }
    static N: AtomicU64 = AtomicU64::new(0);
    static ACC: AtomicU64 = AtomicU64::new(0);
    static US: AtomicU64 = AtomicU64::new(0);
    static DUS: AtomicU64 = AtomicU64::new(0);
    DUS.fetch_add(DRAFT_US.load(Relaxed), Relaxed);
    ACC.fetch_add(accepted as u64, Relaxed);
    US.fetch_add(took.as_micros() as u64, Relaxed);
    let n = N.fetch_add(1, Relaxed) + 1;
    if n.is_multiple_of(40) {
        let (acc, us, dus) = (
            ACC.swap(0, Relaxed),
            US.swap(0, Relaxed),
            DUS.swap(0, Relaxed),
        );
        eprintln!(
            "spec depth {depth}: 40 cycles, {:.2} drafts accepted per cycle, {:.1} ms per cycle ({:.1} ms drafting), {:.2} tokens per cycle",
            acc as f64 / 40.0,
            us as f64 / 40_000.0,
            dus as f64 / 40_000.0,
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

/// Gated attention of token `t` over the cache. With `split` on, runs the split-K partial kernel
/// and the merge; otherwise the single-block-per-head kernel. `max_ctx` sizes the shared memory.
#[allow(clippy::too_many_arguments)]
fn attn_run(
    stream: &CudaStream,
    f: &Funcs,
    sp: &mut SplitBufs,
    (q, gate, ctx): (&CudaView<f32>, &CudaView<f32>, &mut CudaViewMut<f32>),
    kv: (&CudaSlice<i8>, &CudaSlice<i8>),
    (split, max_ctx): (bool, usize),
    c: &Qwen35Config,
    pos: &CudaView<i32>,
    what: &str,
) -> Result<()> {
    let (h32, kv32, hd32) = (
        i32::try_from(c.heads)?,
        i32::try_from(c.kv_heads)?,
        i32::try_from(c.head_dim)?,
    );
    if split {
        let (sp32, thr32) = (i32::try_from(SPLITS)?, i32::try_from(SPLIT_MIN)?);
        let mut cfg = cfg1(c.heads, 256);
        cfg.grid_dim.1 = u32::try_from(SPLITS)?;
        cfg.shared_mem_bytes = split_shared_bytes(max_ctx)?;
        let mut b = stream.launch_builder(&f.attn_split);
        b.arg(q)
            .arg(kv.0)
            .arg(kv.1)
            .arg(&mut sp.m)
            .arg(&mut sp.s)
            .arg(&mut sp.acc)
            .arg(&h32)
            .arg(&kv32)
            .arg(&hd32)
            .arg(pos)
            .arg(&sp32)
            .arg(&thr32);
        unsafe { b.launch(cfg) }.map_err(err(what))?;
        let mut b = stream.launch_builder(&f.attn_merge);
        b.arg(gate)
            .arg(&sp.m)
            .arg(&sp.s)
            .arg(&sp.acc)
            .arg(&mut *ctx)
            .arg(&hd32)
            .arg(&sp32);
        unsafe { b.launch(cfg1(c.heads, 256)) }.map_err(err(what))?;
        Ok(())
    } else {
        let mut cfg = cfg1(c.heads, 256);
        cfg.shared_mem_bytes = u32::try_from(max_ctx * 4)?;
        let mut b = stream.launch_builder(&f.attn_decode);
        b.arg(q)
            .arg(gate)
            .arg(kv.0)
            .arg(kv.1)
            .arg(&mut *ctx)
            .arg(&h32)
            .arg(&kv32)
            .arg(&hd32)
            .arg(pos);
        unsafe { b.launch(cfg) }.map_err(err(what))?;
        Ok(())
    }
}

/// Split-K attention of `n` consecutive tokens in one launch each for the partials and the merge.
/// `shared` picks `attn_split_n` (tokens share cache reads, head size 256 only) over one block per
/// token; it wins from 2 tokens up, a single token is faster through [`attn_run`]. Prompt chunks take
/// `attn_mma_n`, the same on the tensor cores.
#[allow(clippy::too_many_arguments)]
fn attn_chunk(
    stream: &CudaStream,
    f: &Funcs,
    sp: &mut SplitBufs,
    (q, gate, ctx): (&CudaView<f32>, &CudaView<f32>, &mut CudaViewMut<f32>),
    kv: (&CudaSlice<i8>, &CudaSlice<i8>),
    (n, shared, max_ctx): (usize, bool, usize),
    c: &Qwen35Config,
    pos: &CudaView<i32>,
) -> Result<()> {
    let (h32, kv32, hd32, n32) = (
        i32::try_from(c.heads)?,
        i32::try_from(c.kv_heads)?,
        i32::try_from(c.head_dim)?,
        i32::try_from(n)?,
    );
    let (sp32, thr32) = (i32::try_from(SPLITS)?, i32::try_from(SPLIT_MIN)?);
    let mut cfg = cfg1(c.heads, 256);
    cfg.grid_dim.1 = u32::try_from(SPLITS)?;
    let func = if shared && n > VMAX {
        cfg.grid_dim.1 = u32::try_from(n.div_ceil(ATTN_MMA_SHARE))?;
        cfg.grid_dim.2 = u32::try_from(SPLITS)?;
        &f.attn_mma_n
    } else if shared {
        cfg.grid_dim.2 = u32::try_from(n.div_ceil(ATTN_SHARE))?;
        &f.attn_split_n
    } else {
        cfg.grid_dim.2 = u32::try_from(n)?;
        cfg.shared_mem_bytes = split_shared_bytes(max_ctx)?;
        &f.attn_split
    };
    let mut b = stream.launch_builder(func);
    b.arg(q)
        .arg(kv.0)
        .arg(kv.1)
        .arg(&mut sp.m)
        .arg(&mut sp.s)
        .arg(&mut sp.acc)
        .arg(&h32)
        .arg(&kv32);
    if !shared {
        b.arg(&hd32);
    }
    b.arg(pos).arg(&sp32).arg(&thr32);
    if shared {
        b.arg(&n32);
    }
    unsafe { b.launch(cfg) }.map_err(err("attn_split"))?;
    let mut cfg = cfg1(c.heads, 256);
    cfg.grid_dim.1 = u32::try_from(n)?;
    let mut b = stream.launch_builder(&f.attn_merge);
    b.arg(gate)
        .arg(&sp.m)
        .arg(&sp.s)
        .arg(&sp.acc)
        .arg(&mut *ctx)
        .arg(&hd32)
        .arg(&sp32);
    unsafe { b.launch(cfg) }.map_err(err("attn_merge"))?;
    Ok(())
}

impl Qwen35Gpu {
    /// Uploads every layer's weights from `model` and allocates the decode state.
    pub fn from_model(model: &Qwen35Model) -> Result<Self> {
        Self::from_model_with(model, Q2Layout::default())
    }

    /// Like [`Self::from_model`] with an explicit Q2_0 weight layout.
    pub fn from_model_with(model: &Qwen35Model, layout: Q2Layout) -> Result<Self> {
        Self::with_ctx(model, layout, DEFAULT_CTX)
    }

    /// Like [`Self::from_model_with`], holding up to `max_ctx` positions (at most [`MAX_CTX`]).
    /// The KV cache is allocated here, 8.5 bits per value.
    pub fn with_ctx(model: &Qwen35Model, layout: Q2Layout, max_ctx: usize) -> Result<Self> {
        if !(1..=MAX_CTX).contains(&max_ctx) {
            bail!("the native engine holds 1 to {MAX_CTX} positions, not {max_ctx}");
        }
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
                    let packed = (layout == Q2Layout::Ternary && cols % TERN_COLS == 0)
                        .then(|| ternary::pack_parallel(&w[*off..*off + rows * (cols / 64) * 18]))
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
        let kv_row = c.kv_heads * kv_row_bytes(c.head_dim)?;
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
                Mixer::Attn(a) => GMixer::Attn(Box::new(GAttn {
                    q: up_mat(&a.q, &model.w)?,
                    k: up_mat(&a.k, &model.w)?,
                    v: up_mat(&a.v, &model.w)?,
                    o: up_mat(&a.o, &model.w)?,
                    q_norm: up_f32(&a.q_norm)?,
                    k_norm: up_f32(&a.k_norm)?,
                    kcache: stream
                        .alloc_zeros(max_ctx * kv_row)
                        .map_err(err("alloc k"))?,
                    vcache: stream
                        .alloc_zeros(max_ctx * kv_row)
                        .map_err(err("alloc v"))?,
                })),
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
            dlist: stream.alloc_zeros::<i32>(4).map_err(err("alloc dlist"))?,
            dpos: stream.alloc_zeros::<i32>(4).map_err(err("alloc dpos"))?,
            dlogits: z(model.output.rows())?,
            vlog: z(model.output.rows() * VMAX)?,
            vtok: stream.alloc_zeros::<i32>(VMAX).map_err(err("alloc vtok"))?,
            sp: SplitBufs {
                m: z(c.heads * SPLITS * PB)?,
                s: z(c.heads * SPLITS * PB)?,
                acc: z(c.heads * SPLITS * c.head_dim * PB)?,
            },
        };
        let mtp = match &model.mtp {
            Some(b) => Some(GMtp {
                eh_proj: up_mat(&b.eh_proj, &model.w)?,
                enorm: up_f32(&b.enorm)?,
                hnorm: up_f32(&b.hnorm)?,
                head_norm: up_f32(&b.head_norm)?,
                attn_norm: up_f32(&b.attn_norm)?,
                post_norm: up_f32(&b.post_norm)?,
                q: up_mat(&b.q, &model.w)?,
                k: up_mat(&b.k, &model.w)?,
                v: up_mat(&b.v, &model.w)?,
                o: up_mat(&b.o, &model.w)?,
                q_norm: up_f32(&b.q_norm)?,
                k_norm: up_f32(&b.k_norm)?,
                gate: up_mat(&b.gate, &model.w)?,
                up: up_mat(&b.up, &model.w)?,
                down: up_mat(&b.down, &model.w)?,
                kcache: stream
                    .alloc_zeros(max_ctx * kv_row)
                    .map_err(err("alloc mtp k"))?,
                vcache: stream
                    .alloc_zeros(max_ctx * kv_row)
                    .map_err(err("alloc mtp v"))?,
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
        Ok(Self {
            embd: match host_table(&ctx, &model.embd, &model.w, layout)? {
                Some(t) => t,
                None => up_mat(&model.embd, &model.w)?,
            },
            output: up_mat(&model.output, &model.w)?,
            out_norm: up_f32(&model.out_norm)?,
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
            last_row: 0,
            split_k: max_ctx > SINGLE_MAX
                || crate::calculus::options_from_env()
                    .unwrap_or_default()
                    .split_k_decode,
            max_ctx,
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
        self.stream
            .memcpy_dtod(&snap.hidden, &mut self.s.ph)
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
        self.stream
            .memset_zeros(&mut self.s.pos)
            .map_err(err("reset"))?;
        self.stream
            .memset_zeros(&mut self.s.ph)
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
    /// next-token logits on the device and its greedy choice in the token slot.
    pub fn step(&mut self, token: Option<u32>) -> Result<()> {
        if self.pos >= self.max_ctx {
            bail!(
                "this session holds at most {} positions (raise it with --ctx, up to {MAX_CTX})",
                self.max_ctx
            );
        }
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
        // shortcut: drafts still owed an MTP cache entry are dropped here (only draft quality
        // suffers), since the plain step after a speculative cycle never runs in the serve loop
        self.owed.clear();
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
        self.split_k = on || self.max_ctx > SINGLE_MAX;
        self.graph = None;
        self.xg = std::array::from_fn(|_| None);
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
        self.draft_chain(pending, 1)?
            .first()
            .copied()
            .ok_or_else(|| anyhow!("MTP draft gave no token"))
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

    /// Drafts `steps` tokens after `pending`. The first pass feeds the owed rows and `pending`
    /// (one MTP row each, with the hidden state it pairs with); each further step feeds the last
    /// guess back with the MTP block's own hidden output. Clears `owed`.
    fn draft_chain(&mut self, pending: u32, steps: usize) -> Result<Vec<u32>> {
        let hid = self.cfg.hidden;
        let owed = std::mem::take(&mut self.owed);
        let (from, n) = if owed.is_empty() {
            (self.last_row, 1)
        } else {
            (0, owed.len() + 1)
        };
        // the owed drafts are the accepted tokens before `pending`, so the rows end at `pos`
        let first = self.pos + 1 - n;
        let mut toks = owed
            .iter()
            .map(|&d| i32::try_from(d))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        toks.push(i32::try_from(pending)?);
        let pos = (first..first + n)
            .map(i32::try_from)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        self.stream
            .memcpy_dtod(
                &self.s.mh.slice(from * hid..(from + n) * hid),
                &mut self.s.mhs.slice_mut(0..n * hid),
            )
            .map_err(err("draft hidden"))?;
        self.stream
            .memcpy_htod(&toks, &mut self.s.toks.slice_mut(0..n))
            .map_err(err("draft token"))?;
        self.stream
            .memcpy_htod(&pos, &mut self.s.posv.slice_mut(0..n))
            .map_err(err("draft pos"))?;
        self.captured(n - 1, |g| g.mtp_run(n, true))?;
        // the guesses chain on the device: no host round trip between drafts, one read at the end
        let table = (1..steps)
            .map(|i| i32::try_from(self.pos + i))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        if !table.is_empty() {
            self.stream
                .memcpy_htod(&table, &mut self.s.dpos.slice_mut(0..table.len()))
                .map_err(err("draft chain positions"))?;
        }
        self.stream
            .memcpy_dtod(&self.s.dtok, &mut self.s.dlist.slice_mut(0..1))
            .map_err(err("draft list"))?;
        for i in 1..steps {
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
            self.stream
                .memcpy_dtod(&self.s.dtok, &mut self.s.dlist.slice_mut(i..i + 1))
                .map_err(err("draft list"))?;
        }
        let got = self
            .stream
            .clone_dtoh(&self.s.dlist.slice(0..steps))
            .map_err(err("read drafts"))?;
        let drafts = got
            .into_iter()
            .map(u32::try_from)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(drafts)
    }

    /// One speculative decode cycle: drafts `depth` tokens after `pending`, feeds `pending` and
    /// the drafts in one pass, and keeps the drafts the model agrees with. Returns the tokens now
    /// fed, starting with `pending` (one to `depth + 1`); [`Self::greedy_token`] then gives the next.
    pub fn spec_step(&mut self, pending: u32) -> Result<Vec<u32>> {
        let t0 = std::time::Instant::now();
        let fed = self.spec_step_inner(pending)?;
        spec_stats(self.depth, fed.len() - 1, t0.elapsed());
        Ok(fed)
    }

    fn spec_step_inner(&mut self, pending: u32) -> Result<Vec<u32>> {
        let k = self.depth;
        if self.pos + k + 1 > self.max_ctx {
            bail!(
                "this session holds at most {} positions (raise it with --ctx, up to {MAX_CTX})",
                self.max_ctx
            );
        }
        let td = std::time::Instant::now();
        let drafts = self.draft_chain(pending, k)?;
        DRAFT_US.store(
            td.elapsed().as_micros() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        let n = k + 1;
        let mut toks = vec![i32::try_from(pending)?];
        for d in &drafts {
            toks.push(i32::try_from(*d)?);
        }
        let pos = (self.pos..self.pos + n)
            .map(i32::try_from)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        self.stream
            .memcpy_htod(&toks, &mut self.s.toks.slice_mut(0..n))
            .map_err(err("verify toks"))?;
        self.stream
            .memcpy_htod(&pos, &mut self.s.posv.slice_mut(0..n))
            .map_err(err("verify pos"))?;
        self.captured(n + 2, |g| g.record_n(n, Pass::Verify))?;
        let v = self
            .stream
            .clone_dtoh(&self.s.vtok.slice(0..n))
            .map_err(err("read verify"))?
            .into_iter()
            .map(u32::try_from)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let a = accepted(&v, &drafts);
        // the verify pass left the recurrent state where it was: move it past rows 0..=a, the fed ones
        self.captured(7 + a, |g| g.commit(a + 1))?;
        self.pos += a + 1;
        self.last_row = a;
        self.owed = drafts[..a].to_vec();
        self.stream
            .memcpy_htod(&[i32::try_from(self.pos)?], &mut self.s.pos)
            .map_err(err("pos"))?;
        let next = v
            .get(a)
            .copied()
            .ok_or_else(|| anyhow!("no verify row {a}"))?;
        self.stream
            .memcpy_htod(&[i32::try_from(next)?], &mut self.s.token)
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
    /// the hidden state of token i-1.
    fn mtp_fill(&mut self, toks: &[u32], pos0: usize) -> Result<()> {
        let (n, hid) = (toks.len(), self.cfg.hidden);
        let mut ids = [0i32; PB];
        let mut pos = [0i32; PB];
        for (i, t) in toks.iter().enumerate() {
            ids[i] = i32::try_from(*t)?;
            pos[i] = i32::try_from(pos0 + i)?;
        }
        self.stream
            .memcpy_htod(&ids, &mut self.s.toks)
            .map_err(err("mtp fill"))?;
        self.stream
            .memcpy_htod(&pos, &mut self.s.posv)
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
        self.mtp_run(n, false)?;
        self.stream
            .memcpy_dtod(&self.s.mh.slice((n - 1) * hid..n * hid), &mut self.s.ph)
            .map_err(err("mtp fill"))?;
        Ok(())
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
            ..
        } = self;
        let m = mtp
            .as_mut()
            .ok_or_else(|| anyhow!("this model has no MTP block"))?;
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
        if head {
            ops.mm(n, &m.q, &s.h, &mut s.qg)?;
        }
        ops.mm(n, &m.k, &s.h, &mut s.k)?;
        ops.mm(n, &m.v, &s.h, &mut s.v)?;
        let (qd, kvd) = (c.heads * c.head_dim, c.kv_heads * c.head_dim);
        let (h32, kv32, hd32, rd32) = (
            i32::try_from(c.heads)?,
            i32::try_from(c.kv_heads)?,
            i32::try_from(c.head_dim)?,
            i32::try_from(c.rope_dims)?,
        );
        let base = c.rope_base;
        // several rows go in one launch: every key and value first, then the attention
        let w = if *split_k || !head { n } else { 1 };
        for t in (0..n).step_by(w) {
            let pos = s.posv.slice(t..t + w);
            let qg = s.qg.slice(t * 2 * qd..(t + w) * 2 * qd);
            let k = s.k.slice(t * kvd..(t + w) * kvd);
            let v = s.v.slice(t * kvd..(t + w) * kvd);
            {
                let mut q = s.q.slice_mut(t * qd..(t + w) * qd);
                let mut gate = s.gate.slice_mut(t * qd..(t + w) * qd);
                let mut b = stream.launch_builder(&f.attn_prep);
                b.arg(&qg)
                    .arg(&k)
                    .arg(&v)
                    .arg(&m.q_norm)
                    .arg(&m.k_norm)
                    .arg(&mut q)
                    .arg(&mut gate)
                    .arg(&mut m.kcache)
                    .arg(&mut m.vcache)
                    .arg(&h32)
                    .arg(&kv32)
                    .arg(&hd32)
                    .arg(&rd32)
                    .arg(&base)
                    .arg(&eps)
                    .arg(&pos);
                let mut cfg = cfg1(c.heads + c.kv_heads, 256);
                cfg.grid_dim.1 = u32::try_from(w)?;
                unsafe { b.launch(cfg) }.map_err(err("mtp prep"))?;
            }
            if !head {
                // only the cache entries were wanted: the rest of the block feeds the guess
                return Ok(());
            }
            {
                let qv = s.q.slice(t * qd..(t + w) * qd);
                let gv = s.gate.slice(t * qd..(t + w) * qd);
                let mut cv = s.ctx.slice_mut(t * qd..(t + w) * qd);
                if w > 1 {
                    attn_chunk(
                        stream,
                        f,
                        &mut s.sp,
                        (&qv, &gv, &mut cv),
                        (&m.kcache, &m.vcache),
                        (w, c.head_dim == 256, *max_ctx),
                        c,
                        &pos,
                    )?;
                    continue;
                }
                attn_run(
                    stream,
                    f,
                    &mut s.sp,
                    (&qv, &gv, &mut cv),
                    (&m.kcache, &m.vcache),
                    (*split_k, *max_ctx),
                    c,
                    &pos,
                    "mtp attn",
                )?;
            }
        }
        ops.mm(n, &m.o, &s.ctx, &mut s.mixed)?;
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
            let n32 = i32::try_from(s.dlogits.len())?;
            let mut b = stream.launch_builder(&f.argmax);
            b.arg(&s.dlogits).arg(&n32).arg(&mut s.dtok);
            unsafe { b.launch(cfg1(1, 1024)) }.map_err(err("mtp argmax"))?;
        }
        Ok(())
    }

    /// Feeds a whole prompt. Chunks of up to `PB` tokens share one pass over the weights; the state
    /// afterwards matches feeding the tokens one by one through [`Self::step`].
    pub fn prefill(&mut self, toks: &[u32]) -> Result<()> {
        if self.pos + toks.len() > self.max_ctx {
            bail!(
                "this session holds at most {} positions (raise it with --ctx, up to {MAX_CTX})",
                self.max_ctx
            );
        }
        let mut left = toks.len();
        for chunk in toks.chunks(PB) {
            left -= chunk.len();
            if let [t] = chunk {
                self.step(Some(*t))?;
                if self.mtp_on {
                    self.mtp_fill(chunk, self.pos - 1)?;
                }
                continue;
            }
            let mut ids = [0i32; PB];
            let mut pos = [0i32; PB];
            for (i, t) in chunk.iter().enumerate() {
                ids[i] = i32::try_from(*t)?;
                pos[i] = i32::try_from(self.pos + i)?;
            }
            self.stream
                .memcpy_htod(&ids, &mut self.s.toks)
                .map_err(err("toks"))?;
            self.stream
                .memcpy_htod(&pos, &mut self.s.posv)
                .map_err(err("posv"))?;
            self.record_n(chunk.len(), if left == 0 { Pass::Next } else { Pass::Fill })?;
            self.pos += chunk.len();
            self.last_row = chunk.len() - 1;
            self.stream
                .memcpy_htod(&[i32::try_from(self.pos)?], &mut self.s.pos)
                .map_err(err("pos"))?;
            if self.mtp_on {
                self.mtp_fill(chunk, self.pos - chunk.len())?;
            }
        }
        Ok(())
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
            ..
        } = self;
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
                    let (h32, kv32, hd32, rd32) = (
                        i32::try_from(c.heads)?,
                        i32::try_from(c.kv_heads)?,
                        i32::try_from(c.head_dim)?,
                        i32::try_from(c.rope_dims)?,
                    );
                    let base = c.rope_base;
                    if *split_k && n > 1 {
                        // one launch each for the whole chunk: keys and values of every token go
                        // into the cache first, then each token attends up to its own position
                        let posv = s.posv.slice(0..n);
                        let qg = s.qg.slice(0..n * 2 * qd);
                        let k = s.k.slice(0..n * kvd);
                        let v = s.v.slice(0..n * kvd);
                        {
                            let mut q = s.q.slice_mut(0..n * qd);
                            let mut gate = s.gate.slice_mut(0..n * qd);
                            let mut b = stream.launch_builder(&f.attn_prep);
                            b.arg(&qg)
                                .arg(&k)
                                .arg(&v)
                                .arg(&a.q_norm)
                                .arg(&a.k_norm)
                                .arg(&mut q)
                                .arg(&mut gate)
                                .arg(&mut a.kcache)
                                .arg(&mut a.vcache)
                                .arg(&h32)
                                .arg(&kv32)
                                .arg(&hd32)
                                .arg(&rd32)
                                .arg(&base)
                                .arg(&eps)
                                .arg(&posv);
                            let mut cfg = cfg1(c.heads + c.kv_heads, 256);
                            cfg.grid_dim.1 = u32::try_from(n)?;
                            unsafe { b.launch(cfg) }.map_err(err("attn_prep"))?;
                        }
                        let qv = s.q.slice(0..n * qd);
                        let gv = s.gate.slice(0..n * qd);
                        let mut cv = s.ctx.slice_mut(0..n * qd);
                        attn_chunk(
                            stream,
                            f,
                            &mut s.sp,
                            (&qv, &gv, &mut cv),
                            (&a.kcache, &a.vcache),
                            (n, c.head_dim == 256, *max_ctx),
                            c,
                            &posv,
                        )?;
                    } else {
                        for t in 0..n {
                            let pos = slot(&s.pos, &s.posv, n, t);
                            let qg = s.qg.slice(t * 2 * qd..(t + 1) * 2 * qd);
                            let k = s.k.slice(t * kvd..(t + 1) * kvd);
                            let v = s.v.slice(t * kvd..(t + 1) * kvd);
                            {
                                let mut q = s.q.slice_mut(t * qd..(t + 1) * qd);
                                let mut gate = s.gate.slice_mut(t * qd..(t + 1) * qd);
                                let mut b = stream.launch_builder(&f.attn_prep);
                                b.arg(&qg)
                                    .arg(&k)
                                    .arg(&v)
                                    .arg(&a.q_norm)
                                    .arg(&a.k_norm)
                                    .arg(&mut q)
                                    .arg(&mut gate)
                                    .arg(&mut a.kcache)
                                    .arg(&mut a.vcache)
                                    .arg(&h32)
                                    .arg(&kv32)
                                    .arg(&hd32)
                                    .arg(&rd32)
                                    .arg(&base)
                                    .arg(&eps)
                                    .arg(&pos);
                                unsafe { b.launch(cfg1(c.heads + c.kv_heads, 256)) }
                                    .map_err(err("attn_prep"))?;
                            }
                            {
                                let qv = s.q.slice(t * qd..(t + 1) * qd);
                                let gv = s.gate.slice(t * qd..(t + 1) * qd);
                                let mut cv = s.ctx.slice_mut(t * qd..(t + 1) * qd);
                                attn_run(
                                    stream,
                                    f,
                                    &mut s.sp,
                                    (&qv, &gv, &mut cv),
                                    (&a.kcache, &a.vcache),
                                    (*split_k, *max_ctx),
                                    c,
                                    &pos,
                                    "attn_decode",
                                )?;
                            }
                        }
                    }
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
            // verify pass: the greedy token after every row; the last also goes to the token slot
            let v = output.rows();
            hadamard(n, &s.mh, s5120, &mut s.hr, hid, 0)?;
            mm(n, output, &s.hr, &mut s.vlog)?;
            let n32 = i32::try_from(v)?;
            for t in 0..n {
                let row = s.vlog.slice(t * v..(t + 1) * v);
                let mut out = s.vtok.slice_mut(t..t + 1);
                let mut b = stream.launch_builder(&f.argmax);
                b.arg(&row).arg(&n32).arg(&mut out);
                unsafe { b.launch(cfg1(1, 1024)) }.map_err(err("argmax"))?;
            }
            let last = s.vlog.slice((n - 1) * v..n * v);
            let mut b = stream.launch_builder(&f.argmax);
            b.arg(&last).arg(&n32).arg(&mut s.token);
            unsafe { b.launch(cfg1(1, 1024)) }.map_err(err("argmax"))?;
            return Ok(());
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
        {
            let n32 = i32::try_from(s.logits.len())?;
            let mut b = stream.launch_builder(&f.argmax);
            b.arg(&s.logits).arg(&n32).arg(&mut s.token);
            unsafe { b.launch(cfg1(1, 1024)) }.map_err(err("argmax"))?;
        }
        if n == 1 {
            let mut b = stream.launch_builder(&f.inc_pos);
            b.arg(&mut s.pos);
            unsafe { b.launch(cfg1(1, 1)) }.map_err(err("inc_pos"))?;
        }
        Ok(())
    }

    /// Blocks until queued work is done and returns the greedy next token.
    pub fn greedy_token(&self) -> Result<u32> {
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
mod tests {
    use super::*;

    /// Cache rows the way `kv_put` writes them, and the values they decode to.
    fn kv_encode(v: &[f32], hd: usize) -> Result<(Vec<i8>, Vec<f32>)> {
        let (mut bytes, mut back) = (Vec::new(), Vec::with_capacity(v.len()));
        for head in v.chunks_exact(hd) {
            let mut scales = Vec::new();
            for b in head.chunks_exact(32) {
                let m = b.iter().fold(0.0_f32, |m, x| m.max(x.abs()));
                let h = crate::exporter::conversion::f32_to_f16(m / 127.0);
                let s = crate::profiling::f16_to_f32(h);
                for x in b {
                    let q = if s > 0.0 {
                        (x / s).round_ties_even().clamp(-127.0, 127.0)
                    } else {
                        0.0
                    };
                    bytes.push(q as i8);
                    back.push(q * s);
                }
                scales.extend(h.to_le_bytes().map(|b| b as i8));
            }
            bytes.extend(scales);
        }
        assert_eq!(bytes.len(), v.len() / hd * kv_row_bytes(hd)?);
        Ok((bytes, back))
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
        // 34 SMs with two blocks each
        assert_eq!(mmq_parts(136, 40, 68, 8), 1);
        for (blocks, groups) in [(40, 136), (80, 40), (48, 40), (8, 40), (1, 8)] {
            let s = mmq_parts(blocks, groups, 68, 8);
            let cost = |s: usize| (blocks * s).div_ceil(68) * groups.div_ceil(s);
            assert!((2..=8).contains(&s) && cost(s) < cost(1), "{blocks} {s}");
        }
        assert_eq!(mmq_parts(40, 136, 68, 1), 1);
        assert_eq!(mmq_parts(40, 136, 68, 0), 1);
    }

    #[test]
    fn kv_rows_need_whole_scale_blocks() {
        assert_eq!(kv_row_bytes(256).unwrap(), 272);
        assert!(kv_row_bytes(100).is_err());
        assert!(kv_row_bytes(0).is_err());
    }

    /// `attn_prep` must store what [`kv_encode`] stores: values as given, keys normalised and
    /// rotated exactly like a query with the same numbers.
    #[test]
    #[ignore = "needs a CUDA device; run with --ignored attn_prep"]
    fn attn_prep_stores_the_rows_it_should() -> Result<()> {
        let (heads, kvh, hd, pos) = (2_usize, 2_usize, 256_usize, 5_usize);
        let ctx = CudaContext::new(0).map_err(err("CUDA device 0"))?;
        // Safety: one stream, no cross-stream events.
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.new_stream().map_err(err("new stream"))?;
        let f = load_funcs(&ctx)?;
        let mut rng = Rng(0x5EED_0C8E);
        let mut rand = |n: usize| (0..n).map(|_| rng.unit()).collect::<Vec<f32>>();
        let (k, v, norm) = (rand(kvh * hd), rand(kvh * hd), rand(hd));
        // query head h holds key head h, then an unused gate
        let qg: Vec<f32> = k
            .chunks_exact(hd)
            .flat_map(|h| h.iter().copied().chain(std::iter::repeat_n(0.0, hd)))
            .collect();
        let up = |v: &[f32]| stream.clone_htod(v).map_err(err("upload"));
        let (qg, kd, vd, w) = (up(&qg)?, up(&k)?, up(&v)?, up(&norm)?);
        let mut q = up(&vec![0.0; heads * hd])?;
        let mut gate = up(&vec![0.0; heads * hd])?;
        let row = kvh * kv_row_bytes(hd)?;
        let z = || {
            stream
                .alloc_zeros::<i8>((pos + 1) * row)
                .map_err(err("alloc"))
        };
        let (mut kc, mut vc) = (z()?, z()?);
        let posd = stream
            .clone_htod(&[i32::try_from(pos)?])
            .map_err(err("upload"))?;
        let (h32, kv32, hd32) = (
            i32::try_from(heads)?,
            i32::try_from(kvh)?,
            i32::try_from(hd)?,
        );
        let mut b = stream.launch_builder(&f.attn_prep);
        b.arg(&qg).arg(&kd).arg(&vd).arg(&w).arg(&w);
        b.arg(&mut q).arg(&mut gate).arg(&mut kc).arg(&mut vc);
        b.arg(&h32).arg(&kv32).arg(&hd32).arg(&64_i32);
        b.arg(&1e6_f32).arg(&1e-6_f32).arg(&posd);
        unsafe { b.launch(cfg1(heads + kvh, 256)) }.map_err(err("attn_prep"))?;
        let down = |s: &CudaSlice<i8>| stream.clone_dtoh(s).map_err(err("download"));
        assert_eq!(down(&vc)?[pos * row..], kv_encode(&v, hd)?.0);
        let rotated = stream.clone_dtoh(&q).map_err(err("download"))?;
        assert_eq!(down(&kc)?[pos * row..], kv_encode(&rotated, hd)?.0);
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

    /// Greedy ids of `n` tokens after `prompt`, plain (`depth` 0) or speculative with `depth` drafts.
    fn greedy_ids(model: &Qwen35Model, prompt: &[u32], depth: usize, n: usize) -> Result<Vec<u32>> {
        let mut g = Qwen35Gpu::from_model_with(model, Q2Layout::Ternary)?;
        g.use_mtp(depth > 0);
        g.set_mtp_depth(depth.max(1))?;
        g.prefill(prompt)?;
        let mut next = g.greedy_token()?;
        let mut out = Vec::new();
        while out.len() < n {
            if depth > 0 && g.spec_ready() {
                out.extend(g.spec_step(next)?);
            } else {
                out.push(next);
                g.step(None)?;
            }
            next = g.greedy_token()?;
        }
        out.truncate(n);
        Ok(out)
    }

    /// Split-K attention must match the one-pass kernel on random data. Both run f32 with `__expf`;
    /// the merge only reorders the sums, so the tolerance is 1e-4 absolute on unit-scale output.
    #[test]
    #[ignore = "needs a CUDA device; run with --ignored split_k"]
    fn split_k_attention_matches_single_pass() -> Result<()> {
        let c = Qwen35Config {
            heads: 4,
            kv_heads: 2,
            head_dim: 256,
            hidden: 0,
            layers: 0,
            rope_dims: 64,
            rope_base: 1e6,
            eps: 1e-6,
            conv_kernel: 0,
            state_size: 0,
            k_groups: 0,
            v_heads: 0,
            inner: 0,
            vocab: 0,
        };
        let ctx = CudaContext::new(0).map_err(err("CUDA device 0"))?;
        // Safety: one stream, no cross-stream events.
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.new_stream().map_err(err("new stream"))?;
        let f = load_funcs(&ctx)?;
        let (qd, kvd) = (c.heads * c.head_dim, c.kv_heads * c.head_dim);
        let mut rng = Rng(0x5EED_5911);
        let mut rand = |n: usize| (0..n).map(|_| rng.unit()).collect::<Vec<f32>>();
        let up = |v: &[f32]| stream.clone_htod(v).map_err(err("upload"));
        let (q_host, gate_host) = (rand(qd), rand(qd));
        let (q, gate) = (up(&q_host)?, up(&gate_host)?);
        let (kh, vh) = (rand(MAX_CTX * kvd), rand(MAX_CTX * kvd));
        let ((kb, kh), (vb, vh)) = (kv_encode(&kh, c.head_dim)?, kv_encode(&vh, c.head_dim)?);
        let up8 = |v: &[i8]| stream.clone_htod(v).map_err(err("upload"));
        let (kc, vc) = (up8(&kb)?, up8(&vb)?);
        let z = |n: usize| stream.alloc_zeros::<f32>(n).map_err(err("alloc"));
        let mut sp = SplitBufs {
            m: z(c.heads * SPLITS)?,
            s: z(c.heads * SPLITS)?,
            acc: z(c.heads * SPLITS * c.head_dim)?,
        };
        // the same attention on the host in f64, the reference where the one-pass kernel cannot go
        let host = |n: usize| -> Vec<f32> {
            let hd = c.head_dim;
            let mut out = Vec::with_capacity(qd);
            for h in 0..c.heads {
                let at = |p: usize| p * kvd + h / (c.heads / c.kv_heads) * hd;
                let qh = &q_host[h * hd..(h + 1) * hd];
                let sc: Vec<f64> = (0..n)
                    .map(|p| {
                        let k = &kh[at(p)..at(p) + hd];
                        let dot: f64 = qh.iter().zip(k).map(|(a, b)| f64::from(a * b)).sum();
                        dot / (hd as f64).sqrt()
                    })
                    .collect();
                let m = sc.iter().copied().fold(f64::MIN, f64::max);
                let e: Vec<f64> = sc.iter().map(|s| (s - m).exp()).collect();
                let tot: f64 = e.iter().sum();
                for d in 0..hd {
                    let acc: f64 = (0..n).map(|p| e[p] * f64::from(vh[at(p) + d])).sum();
                    let g = 1.0 / (1.0 + (-f64::from(gate_host[h * hd + d])).exp());
                    out.push((acc / tot * g) as f32);
                }
            }
            out
        };
        // below the threshold, just above it, a ragged length, the one-pass limit, and long caches
        for n in [1, 300, SPLIT_MIN + 1, 1999, SINGLE_MAX, 20_001, MAX_CTX] {
            let posd = stream
                .clone_htod(&[i32::try_from(n - 1)?])
                .map_err(err("upload pos"))?;
            let mut run = |split: (bool, usize)| -> Result<Vec<f32>> {
                let mut out = z(qd)?;
                attn_run(
                    &stream,
                    &f,
                    &mut sp,
                    (&q.slice(..), &gate.slice(..), &mut out.slice_mut(..)),
                    (&kc, &vc),
                    split,
                    &c,
                    &posd.slice(0..1),
                    "split_k test",
                )?;
                stream.clone_dtoh(&out).map_err(err("download"))
            };
            let many = run((true, MAX_CTX))?;
            let mut refs = vec![host(n)];
            if n <= SINGLE_MAX {
                refs.push(run((false, SINGLE_MAX))?);
            }
            for one in &refs {
                let worst = one
                    .iter()
                    .zip(&many)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(worst < 1e-4, "n={n}: max abs diff {worst}");
            }
        }
        Ok(())
    }

    /// `attn_split_n` (tokens share cache reads) must match one block per token on random data, for
    /// full, ragged and single-token chunks and on both sides of the split threshold. Prints the
    /// time of both at a long context.
    #[test]
    #[ignore = "needs a CUDA device; run with --ignored attn_split_n"]
    fn attn_split_n_matches_attn_split() -> Result<()> {
        const TOP: usize = 16_384;
        let c = Qwen35Config {
            heads: 24,
            kv_heads: 4,
            head_dim: 256,
            hidden: 0,
            layers: 0,
            rope_dims: 64,
            rope_base: 1e6,
            eps: 1e-6,
            conv_kernel: 0,
            state_size: 0,
            k_groups: 0,
            v_heads: 0,
            inner: 0,
            vocab: 0,
        };
        let ctx = CudaContext::new(0).map_err(err("CUDA device 0"))?;
        // Safety: one stream, no cross-stream events.
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.new_stream().map_err(err("new stream"))?;
        let f = load_funcs(&ctx)?;
        let (qd, kvd) = (c.heads * c.head_dim, c.kv_heads * c.head_dim);
        let mut rng = Rng(0x5EED_A778);
        let mut up = |n: usize, by: f32| {
            let v: Vec<f32> = (0..n).map(|_| rng.unit() * by).collect();
            stream.clone_htod(&v).map_err(err("upload"))
        };
        // queries scaled up so the softmax is peaked and the running maximum moves
        let (q, gate) = (up(PB * qd, 4.0)?, up(PB * qd, 1.0)?);
        let mut cache = || {
            let v: Vec<f32> = (0..TOP * kvd).map(|_| rng.unit()).collect();
            stream
                .clone_htod(&kv_encode(&v, c.head_dim)?.0)
                .map_err(err("upload"))
        };
        let (kc, vc) = (cache()?, cache()?);
        let z = |n: usize| stream.alloc_zeros::<f32>(n).map_err(err("alloc"));
        let mut sp = SplitBufs {
            m: z(c.heads * SPLITS * PB)?,
            s: z(c.heads * SPLITS * PB)?,
            acc: z(c.heads * SPLITS * c.head_dim * PB)?,
        };
        for (first, n) in [
            (0, 1),
            (0, PB),
            (60, 5),
            (SPLIT_MIN - 9, 33),
            (3000, 13),
            (TOP - 1, 1),
            (TOP - 2, 2),
            (TOP - 3, 3),
            (TOP - 4, 4),
            (TOP - PB, PB),
        ] {
            let pos = (first..first + n)
                .map(i32::try_from)
                .collect::<Result<Vec<_>, _>>()?;
            let posd = stream.clone_htod(&pos).map_err(err("upload pos"))?;
            let mut run = |shared: bool| -> Result<(Vec<f32>, f64)> {
                let mut out = z(n * qd)?;
                let reps = if first + n == TOP { 10 } else { 1 };
                stream.synchronize().map_err(err("sync"))?;
                let t = std::time::Instant::now();
                for _ in 0..reps {
                    attn_chunk(
                        &stream,
                        &f,
                        &mut sp,
                        (&q.slice(..), &gate.slice(..), &mut out.slice_mut(..)),
                        (&kc, &vc),
                        (n, shared, TOP),
                        &c,
                        &posd.slice(..),
                    )?;
                }
                stream.synchronize().map_err(err("sync"))?;
                let ms = t.elapsed().as_secs_f64() * 1e3 / f64::from(reps);
                Ok((stream.clone_dtoh(&out).map_err(err("download"))?, ms))
            };
            let ((one, t1), (many, t8)) = (run(false)?, run(true)?);
            let worst = one
                .iter()
                .zip(&many)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, |m, d| if d.is_nan() { f32::NAN } else { m.max(d) });
            println!("first={first} n={n}: max abs diff {worst:e}, {t1:.2} ms -> {t8:.2} ms");
            let most = if n > VMAX { 2e-3 } else { 1e-4 };
            assert!(worst < most, "first={first} n={n}: max abs diff {worst}");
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
        // ragged rows; more than 32 groups per row so that lanes wrap
        let (rows, cols) = (301_usize, 5120_usize);
        let q2 = ternary::tests::sample(rows * cols / ternary::GROUP);
        let p = ternary::pack(&q2).ok_or_else(|| anyhow!("sample must pack"))?;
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
            let p = ternary::pack_parallel(&q2).ok_or_else(|| anyhow!("sample must pack"))?;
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

    /// Every MTP depth must emit the same 120 tokens as plain greedy decode. Real model: needs a
    /// CUDA device, `THME_REAL_MODEL_TESTS=1` and `THME_QWEN35_GGUF` set to a Bonsai (qwen35) GGUF
    /// with an MTP block. Skipped otherwise.
    #[test]
    fn mtp_depths_match_plain_greedy_decode() -> Result<()> {
        let (Some(_), Some(path)) = (
            std::env::var_os("THME_REAL_MODEL_TESTS"),
            std::env::var_os("THME_QWEN35_GGUF"),
        ) else {
            eprintln!("SKIP mtp_depths: set THME_REAL_MODEL_TESTS=1 and THME_QWEN35_GGUF");
            return Ok(());
        };
        let path = std::path::Path::new(&path);
        let tok = crate::text::Tokenizer::from_gguf(path)?;
        // thinking off, as the serve default
        let prompt = tok.encode(
            "<|im_start|>user\nWrite a short story about a lighthouse.<|im_end|>\n\
             <|im_start|>assistant\n<think>\n\n</think>\n\n",
            false,
        )?;
        let model = Qwen35Model::load(path)?;
        let plain = greedy_ids(&model, &prompt, 0, 120)?;
        for depth in 1..=MTP_DEPTH_MAX {
            assert_eq!(
                greedy_ids(&model, &prompt, depth, 120)?,
                plain,
                "depth {depth}"
            );
        }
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
