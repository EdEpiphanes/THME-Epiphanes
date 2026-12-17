// SPDX-License-Identifier: AGPL-3.0-only
//! CUDA decode path for the Qwen3.5 hybrid (Bonsai): packed `Q2_0` weights stay packed in VRAM,
//! every layer op runs on the device, only the chosen token comes back to the host.

use super::{Mat, Mixer, Qwen35Config, Qwen35Model, Weights};
use anyhow::{anyhow, bail, Result};
use cudarc::driver::{
    sys as driver_sys, CudaContext, CudaFunction, CudaGraph, CudaSlice, CudaStream, LaunchConfig,
    PushKernelArg,
};
use cudarc::nvrtc::Ptx;
use std::sync::Arc;

const MAX_CTX: usize = 4096;

/// How Q2_0 weights are laid out on the GPU. `Native` keeps the file's 18-byte blocks (fastest
/// measured on RTX 4060 Ti); `Repacked` splits scales and aligned code words for other GPUs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Q2Layout {
    #[default]
    Native,
    Repacked,
}

enum GMat {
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
    F32 {
        buf: CudaSlice<f32>,
        rows: usize,
        cols: usize,
    },
}

impl GMat {
    fn rows(&self) -> usize {
        match self {
            GMat::Q2 { rows, .. } | GMat::Q2R { rows, .. } | GMat::F32 { rows, .. } => *rows,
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
}

struct GAttn {
    q: GMat,
    k: GMat,
    v: GMat,
    o: GMat,
    q_norm: CudaSlice<f32>,
    k_norm: CudaSlice<f32>,
    kcache: CudaSlice<f32>,
    vcache: CudaSlice<f32>,
}

enum GMixer {
    Ssm(Box<GSsm>),
    Attn(Box<GAttn>),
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
    attn_prep: CudaFunction,
    attn_decode: CudaFunction,
    argmax: CudaFunction,
    inc_pos: CudaFunction,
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

impl Qwen35Gpu {
    /// Uploads every layer's weights from `model` and allocates the decode state.
    pub fn from_model(model: &Qwen35Model) -> Result<Self> {
        Self::from_model_with(model, Q2Layout::default())
    }

    /// Like [`Self::from_model`] with an explicit Q2_0 weight layout.
    pub fn from_model_with(model: &Qwen35Model, layout: Q2Layout) -> Result<Self> {
        let c = model.config.clone();
        let ctx = CudaContext::new(0).map_err(err("CUDA device 0"))?;
        // Safety: all buffers live on one stream, so cross-stream event tracking is not needed
        // (and its events would break graph capture).
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.new_stream().map_err(err("new stream"))?;
        let module = ctx
            .load_module(Ptx::from_src(include_str!("../gpu/kernels/qwen35.ptx")))
            .map_err(err("load qwen35.ptx"))?;
        let ld = |n: &str| module.load_function(n).map_err(err(n));
        let f = Funcs {
            q2_matvec: ld("q2_matvec")?,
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
            attn_prep: ld("attn_prep")?,
            attn_decode: ld("attn_decode")?,
            argmax: ld("argmax_f32")?,
            inc_pos: ld("inc_pos")?,
        };
        let up_f32 = |v: &[f32]| stream.clone_htod(v).map_err(err("upload f32"));
        let up_mat = |m: &Mat, w: &Weights| -> Result<GMat> {
            match m {
                Mat::Q2 { off, rows, cols } if layout == Q2Layout::Repacked => {
                    // split each 18-byte block into an f16 scale and four aligned code words
                    let nblk = rows * (cols / 64);
                    let raw = &w.map[*off..*off + nblk * 18];
                    let mut scales = Vec::with_capacity(nblk);
                    let mut codes = Vec::with_capacity(nblk * 4);
                    for blk in raw.chunks_exact(18) {
                        scales.push(u16::from_le_bytes([blk[0], blk[1]]));
                        for q in blk[2..].chunks_exact(4) {
                            codes.push(u32::from_le_bytes([q[0], q[1], q[2], q[3]]));
                        }
                    }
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
                            .clone_htod(&w.map[*off..*off + len])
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
                Mat::Q4 { .. } => bail!("Q4_0 weights are only in the unused MTP block"),
            }
        };
        let (kvd, vd) = (c.kv_heads * c.head_dim, c.inner / c.v_heads);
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
                })),
                Mixer::Attn(a) => GMixer::Attn(Box::new(GAttn {
                    q: up_mat(&a.q, &model.w)?,
                    k: up_mat(&a.k, &model.w)?,
                    v: up_mat(&a.v, &model.w)?,
                    o: up_mat(&a.o, &model.w)?,
                    q_norm: up_f32(&a.q_norm)?,
                    k_norm: up_f32(&a.k_norm)?,
                    kcache: stream.alloc_zeros(MAX_CTX * kvd).map_err(err("alloc k"))?,
                    vcache: stream.alloc_zeros(MAX_CTX * kvd).map_err(err("alloc v"))?,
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
            x: z(c.hidden)?,
            h: z(c.hidden)?,
            hr: z(c.hidden)?,
            qkv: z(channels)?,
            z: z(c.inner)?,
            alpha: z(c.v_heads)?,
            beta: z(c.v_heads)?,
            conv_out: z(channels)?,
            grouped: z(c.inner)?,
            grouped_r: z(c.inner)?,
            mixed: z(c.hidden)?,
            g: z(ffn)?,
            u: z(ffn)?,
            g_r: z(ffn)?,
            qg: z(c.heads * c.head_dim * 2)?,
            k: z(kvd)?,
            v: z(kvd)?,
            q: z(c.heads * c.head_dim)?,
            gate: z(c.heads * c.head_dim)?,
            ctx: z(c.heads * c.head_dim)?,
            d: z(c.hidden)?,
            logits: z(model.output.rows())?,
            token: stream.alloc_zeros::<i32>(1).map_err(err("alloc token"))?,
            pos: stream.alloc_zeros::<i32>(1).map_err(err("alloc pos"))?,
        };
        let signs = model
            .had
            .signs
            .iter()
            .map(|(w, v)| Ok((*w, up_f32(v)?)))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            embd: up_mat(&model.embd, &model.w)?,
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
        })
    }

    /// Forgets the sequence (state is zeroed lazily by restarting positions and states).
    pub fn reset(&mut self) -> Result<()> {
        self.pos = 0;
        self.stream
            .memset_zeros(&mut self.s.pos)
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
        if self.pos >= MAX_CTX {
            bail!("GPU path supports at most {MAX_CTX} positions");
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
            let rec = self.record();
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
        self.pos += 1;
        Ok(())
    }

    /// Records one decode step's kernels on the stream (captured once into a graph).
    fn record(&mut self) -> Result<()> {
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
            ..
        } = self;
        let eps = c.eps;
        let hid = c.hidden;
        let sg = |w: usize| signs.iter().find(|(x, _)| *x == w).map(|(_, v)| v);
        let s5120 = sg(hid).ok_or_else(|| anyhow!("missing sign vector"))?;
        let s6144 = sg(c.inner).ok_or_else(|| anyhow!("missing sign vector"))?;
        let s17408 = sg(layers[0].gate.rows()).ok_or_else(|| anyhow!("missing sign vector"))?;

        let hadamard = |src: &CudaSlice<f32>,
                        sign: &CudaSlice<f32>,
                        dst: &mut CudaSlice<f32>,
                        n: usize,
                        after: i32|
         -> Result<()> {
            let mut b = stream.launch_builder(&f.hadamard);
            b.arg(src).arg(sign).arg(dst).arg(&after);
            unsafe { b.launch(cfg1(n / 1024, 512)) }.map_err(err("hadamard"))?;
            Ok(())
        };
        let matvec = |m: &GMat, x: &CudaSlice<f32>, y: &mut CudaSlice<f32>| -> Result<()> {
            let (rows, cols, func) = match m {
                GMat::Q2 { rows, cols, .. } => (*rows, *cols, &f.q2_matvec),
                GMat::Q2R { rows, cols, .. } => (*rows, *cols, &f.q2r_matvec),
                GMat::F32 { rows, cols, .. } => (*rows, *cols, &f.f32_matvec),
            };
            let (r32, c32) = (i32::try_from(rows)?, i32::try_from(cols)?);
            let mut b = stream.launch_builder(func);
            match m {
                GMat::Q2 { buf, .. } => b.arg(buf),
                GMat::Q2R { codes, scales, .. } => b.arg(codes).arg(scales),
                GMat::F32 { buf, .. } => b.arg(buf),
            };
            b.arg(x).arg(y).arg(&r32).arg(&c32);
            let per_block = if matches!(m, GMat::Q2R { .. }) { 32 } else { 8 };
            unsafe { b.launch(cfg1(rows.div_ceil(per_block), 256)) }.map_err(err("matvec"))?;
            Ok(())
        };
        let rms = |x: &CudaSlice<f32>,
                   w: &CudaSlice<f32>,
                   y: &mut CudaSlice<f32>,
                   dim: usize,
                   rows: usize,
                   in_stride: usize|
         -> Result<()> {
            let (d32, is, os) = (
                i32::try_from(dim)?,
                i32::try_from(in_stride)?,
                i32::try_from(dim)?,
            );
            let mut b = stream.launch_builder(&f.rms_norm_rows);
            b.arg(x).arg(&is).arg(w).arg(y).arg(&os).arg(&d32).arg(&eps);
            unsafe { b.launch(cfg1(rows, dim.min(1024))) }.map_err(err("rms"))?;
            Ok(())
        };
        let add = |x: &mut CudaSlice<f32>, y: &CudaSlice<f32>, n: usize| -> Result<()> {
            let n32 = i32::try_from(n)?;
            let mut b = stream.launch_builder(&f.add_inplace);
            b.arg(x).arg(y).arg(&n32);
            unsafe { b.launch(cfg1(n.div_ceil(256), 256)) }.map_err(err("add"))?;
            Ok(())
        };

        // embedding: dequantize the row then undo the folded rotation
        {
            match &*embd {
                GMat::Q2 { buf, cols, .. } => {
                    let c32 = i32::try_from(*cols)?;
                    let mut b = stream.launch_builder(&f.q2_row);
                    b.arg(buf).arg(&mut s.h).arg(&s.token).arg(&c32);
                    unsafe { b.launch(cfg1(hid.div_ceil(256), 256)) }.map_err(err("q2_row"))?;
                }
                GMat::Q2R {
                    codes,
                    scales,
                    cols,
                    ..
                } => {
                    let c32 = i32::try_from(*cols)?;
                    let mut b = stream.launch_builder(&f.q2r_row);
                    b.arg(codes)
                        .arg(scales)
                        .arg(&mut s.h)
                        .arg(&s.token)
                        .arg(&c32);
                    unsafe { b.launch(cfg1(hid.div_ceil(256), 256)) }.map_err(err("q2r_row"))?;
                }
                GMat::F32 { .. } => bail!("embedding must be Q2_0"),
            }
        }
        hadamard(&s.h, s5120, &mut s.x, hid, 1)?;

        let ffn = layers[0].gate.rows();
        let (kd, vd, vh, kg) = (c.state_size, c.inner / c.v_heads, c.v_heads, c.k_groups);
        let channels = c.inner + 2 * kg * kd;
        for l in layers.iter_mut() {
            rms(&s.x, &l.attn_norm, &mut s.h, hid, 1, hid)?;
            hadamard(&s.h, s5120, &mut s.hr, hid, 0)?;
            match &mut l.mixer {
                GMixer::Ssm(m) => {
                    matvec(&m.qkv, &s.hr, &mut s.qkv)?;
                    matvec(&m.gate, &s.hr, &mut s.z)?;
                    matvec(&m.alpha, &s.h, &mut s.alpha)?;
                    matvec(&m.beta, &s.h, &mut s.beta)?;
                    {
                        let (ch, ks) = (i32::try_from(channels)?, i32::try_from(c.conv_kernel)?);
                        let mut b = stream.launch_builder(&f.ssm_conv);
                        b.arg(&s.qkv)
                            .arg(&mut m.conv_state)
                            .arg(&m.conv)
                            .arg(&mut s.conv_out)
                            .arg(&ch)
                            .arg(&ks);
                        unsafe { b.launch(cfg1(channels.div_ceil(256), 256)) }
                            .map_err(err("ssm_conv"))?;
                    }
                    {
                        let (kd32, e) = (i32::try_from(kd)?, eps);
                        let mut b = stream.launch_builder(&f.l2_norm_rows);
                        b.arg(&mut s.conv_out).arg(&kd32).arg(&e);
                        unsafe { b.launch(cfg1(2 * kg, 128)) }.map_err(err("l2"))?;
                    }
                    {
                        let (kg32, vh32, kd32, vd32) = (
                            i32::try_from(kg)?,
                            i32::try_from(vh)?,
                            i32::try_from(kd)?,
                            i32::try_from(vd)?,
                        );
                        let mut b = stream.launch_builder(&f.delta_step);
                        b.arg(&s.conv_out)
                            .arg(&s.alpha)
                            .arg(&s.beta)
                            .arg(&m.dt_bias)
                            .arg(&m.a)
                            .arg(&s.z)
                            .arg(&m.norm)
                            .arg(&mut m.delta)
                            .arg(&mut s.grouped)
                            .arg(&kg32)
                            .arg(&vh32)
                            .arg(&kd32)
                            .arg(&vd32)
                            .arg(&eps);
                        unsafe { b.launch(cfg1(vh, 128)) }.map_err(err("delta"))?;
                    }
                    hadamard(&s.grouped, s6144, &mut s.grouped_r, c.inner, 0)?;
                    matvec(&m.out, &s.grouped_r, &mut s.mixed)?;
                }
                GMixer::Attn(a) => {
                    matvec(&a.q, &s.hr, &mut s.qg)?;
                    matvec(&a.k, &s.hr, &mut s.k)?;
                    matvec(&a.v, &s.hr, &mut s.v)?;
                    {
                        let (h32, kv32, hd32, rd32) = (
                            i32::try_from(c.heads)?,
                            i32::try_from(c.kv_heads)?,
                            i32::try_from(c.head_dim)?,
                            i32::try_from(c.rope_dims)?,
                        );
                        let base = c.rope_base;
                        let mut b = stream.launch_builder(&f.attn_prep);
                        b.arg(&s.qg)
                            .arg(&s.k)
                            .arg(&s.v)
                            .arg(&a.q_norm)
                            .arg(&a.k_norm)
                            .arg(&mut s.q)
                            .arg(&mut s.gate)
                            .arg(&mut a.kcache)
                            .arg(&mut a.vcache)
                            .arg(&h32)
                            .arg(&kv32)
                            .arg(&hd32)
                            .arg(&rd32)
                            .arg(&base)
                            .arg(&eps)
                            .arg(&s.pos);
                        unsafe { b.launch(cfg1(c.heads + c.kv_heads, 256)) }
                            .map_err(err("attn_prep"))?;
                    }
                    {
                        let (h32, kv32, hd32) = (
                            i32::try_from(c.heads)?,
                            i32::try_from(c.kv_heads)?,
                            i32::try_from(c.head_dim)?,
                        );
                        let mut cfg = cfg1(c.heads, 256);
                        cfg.shared_mem_bytes = u32::try_from(MAX_CTX * 4)?;
                        let mut b = stream.launch_builder(&f.attn_decode);
                        b.arg(&s.q)
                            .arg(&s.gate)
                            .arg(&a.kcache)
                            .arg(&a.vcache)
                            .arg(&mut s.ctx)
                            .arg(&h32)
                            .arg(&kv32)
                            .arg(&hd32)
                            .arg(&s.pos);
                        unsafe { b.launch(cfg) }.map_err(err("attn_decode"))?;
                    }
                    hadamard(&s.ctx, s6144, &mut s.grouped_r, c.inner, 0)?;
                    matvec(&a.o, &s.grouped_r, &mut s.mixed)?;
                }
            }
            add(&mut s.x, &s.mixed, hid)?;
            rms(&s.x, &l.post_norm, &mut s.h, hid, 1, hid)?;
            hadamard(&s.h, s5120, &mut s.hr, hid, 0)?;
            matvec(&l.gate, &s.hr, &mut s.g)?;
            matvec(&l.up, &s.hr, &mut s.u)?;
            {
                let n32 = i32::try_from(ffn)?;
                let mut b = stream.launch_builder(&f.silu_mul);
                b.arg(&mut s.g).arg(&s.u).arg(&n32);
                unsafe { b.launch(cfg1(ffn.div_ceil(256), 256)) }.map_err(err("silu"))?;
            }
            hadamard(&s.g, s17408, &mut s.g_r, ffn, 0)?;
            matvec(&l.down, &s.g_r, &mut s.d)?;
            add(&mut s.x, &s.d, hid)?;
        }
        rms(&s.x, out_norm, &mut s.h, hid, 1, hid)?;
        hadamard(&s.h, s5120, &mut s.hr, hid, 0)?;
        matvec(output, &s.hr, &mut s.logits)?;
        {
            let n32 = i32::try_from(s.logits.len())?;
            let mut b = stream.launch_builder(&f.argmax);
            b.arg(&s.logits).arg(&n32).arg(&mut s.token);
            unsafe { b.launch(cfg1(1, 1024)) }.map_err(err("argmax"))?;
        }
        {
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
