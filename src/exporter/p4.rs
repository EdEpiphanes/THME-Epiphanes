// SPDX-License-Identifier: AGPL-3.0-only
//! Phase P4 weight codec (3.0625 bits per weight): adjacent weights form a pair (a, b) = r (cos t, sin t).
//! Each pair stores a 4-bit angle index (`t = j/16 * 2 pi - pi`) and a 2-bit index into a per-group codebook of
//! four f16 radii (a group is 1,024 consecutive weights). A chunk of 16 weights (8 pairs) is one `u32` of angle
//! nibbles (pair p in bits `4p..4p+3`) and one `u16` of radius codes (pair p in bits `2p..2p+1`), so a GPU lane
//! reads a chunk with two aligned loads. Codebooks are sorted ascending and padded with their last value.
//!
//! `pack_p4` expects weights already on the P4 grid (healed in training, `scripts/train/pretrain.py`); it refuses
//! weights that need more than four radii per group beyond a relative tolerance of 2^-10.

use anyhow::{bail, Result};
use std::f64::consts::PI;

use super::conversion::f32_to_f16;
use crate::profiling::f16_to_f32;

pub const GROUP: usize = 1024;
const CHUNK: usize = 16;
const REL_TOL: f32 = 1.0 / 1024.0;

#[derive(Debug, Clone, PartialEq)]
pub struct P4Packed {
    /// One `u32` per 16 weights.
    pub angles: Vec<u32>,
    /// One `u16` per 16 weights.
    pub radius_codes: Vec<u16>,
    /// Four f16 radii (bit patterns) per group of 1,024 weights, the last group padded.
    pub codebook: Vec<u16>,
}

fn angle_of(j: usize) -> f64 {
    j as f64 / 16.0 * 2.0 * PI - PI
}

/// Up to four f16 radii covering `radii`, ascending, padded to four; `None` if more than four are needed.
fn group_codebook(radii: &[f32]) -> Option<[u16; 4]> {
    let mut levels: Vec<f32> = radii.iter().map(|&r| f16_to_f32(f32_to_f16(r))).collect();
    levels.sort_by(f32::total_cmp);
    levels.dedup();
    let mut clusters: Vec<Vec<f32>> = Vec::new();
    for v in levels {
        match clusters.last_mut() {
            Some(c) if (v - c[0]) <= c[0] * REL_TOL => c.push(v),
            _ => clusters.push(vec![v]),
        }
    }
    if clusters.len() > 4 {
        return None;
    }
    let mut cb = [0u16; 4];
    for (k, slot) in cb.iter_mut().enumerate() {
        let c = &clusters[k.min(clusters.len() - 1)];
        *slot = f32_to_f16(c.iter().sum::<f32>() / c.len() as f32);
    }
    Some(cb)
}

/// Packs `w`, splitting whole 1,024-weight groups across threads for large tensors.
pub fn pack_p4(w: &[f32]) -> Result<P4Packed> {
    let threads = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(12);
    let groups = w.len().div_ceil(GROUP);
    if w.len() < (1 << 16) || threads == 1 || groups < threads {
        return pack_serial(w);
    }
    let per = groups.div_ceil(threads) * GROUP;
    let parts: Vec<Result<P4Packed>> = std::thread::scope(|scope| {
        let handles: Vec<_> = w
            .chunks(per)
            .map(|part| scope.spawn(move || pack_serial(part)))
            .collect();
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .unwrap_or_else(|_| bail!("P4 pack thread panicked"))
            })
            .collect()
    });
    let mut out = P4Packed {
        angles: Vec::new(),
        radius_codes: Vec::new(),
        codebook: Vec::new(),
    };
    for part in parts {
        let part = part?;
        out.angles.extend(part.angles);
        out.radius_codes.extend(part.radius_codes);
        out.codebook.extend(part.codebook);
    }
    Ok(out)
}

fn pack_serial(w: &[f32]) -> Result<P4Packed> {
    if w.is_empty() || !w.len().is_multiple_of(CHUNK) {
        bail!(
            "P4 needs a weight count that is a positive multiple of {CHUNK}, found {}",
            w.len()
        );
    }
    let pairs: Vec<(usize, f32)> = (0..w.len() / 2)
        .map(|p| {
            let (a, b) = (w[2 * p] as f64, w[2 * p + 1] as f64);
            let j =
                (((b.atan2(a) + PI) * 16.0 / (2.0 * PI)).round() as i64).rem_euclid(16) as usize;
            (j, (a * a + b * b).sqrt() as f32)
        })
        .collect();
    let mut codebook = Vec::new();
    let mut codes = vec![0u8; pairs.len()];
    for (g, group) in pairs.chunks(GROUP / 2).enumerate() {
        let radii: Vec<f32> = group.iter().map(|p| p.1).collect();
        let Some(cb) = group_codebook(&radii) else {
            bail!("P4: group {g} needs more than four radii, so the weights are not on the P4 grid (heal the model first)");
        };
        codebook.extend_from_slice(&cb);
        let level = cb.map(f16_to_f32);
        for (i, &r) in radii.iter().enumerate() {
            let mut k = 0;
            for x in 1..4 {
                if (level[x] - r).abs() < (level[k] - r).abs() {
                    k = x;
                }
            }
            codes[g * GROUP / 2 + i] = k as u8;
        }
    }
    let (mut angles, mut radius_codes) = (Vec::new(), Vec::new());
    for c in 0..pairs.len() / 8 {
        let (mut an, mut rd) = (0u32, 0u16);
        for p in 0..8 {
            an |= (pairs[c * 8 + p].0 as u32) << (4 * p);
            rd |= (codes[c * 8 + p] as u16) << (2 * p);
        }
        angles.push(an);
        radius_codes.push(rd);
    }
    Ok(P4Packed {
        angles,
        radius_codes,
        codebook,
    })
}

pub fn unpack_p4(p: &P4Packed, out: &mut [f32]) {
    for (c, (&an, &rd)) in p.angles.iter().zip(&p.radius_codes).enumerate() {
        for k in 0..8 {
            let pair = c * 8 + k;
            let cb = &p.codebook[pair / (GROUP / 2) * 4..][..4];
            let r = f16_to_f32(cb[((rd >> (2 * k)) & 3) as usize]) as f64;
            let t = angle_of(((an >> (4 * k)) & 15) as usize);
            out[2 * pair] = (r * t.cos()) as f32;
            out[2 * pair + 1] = (r * t.sin()) as f32;
        }
    }
}

/// Rounds arbitrary weights onto the P4 grid (nearest angle, four k-means radii per group), without the second-moment
/// rescale of training. For tests and tools; healed models arrive already on the grid. `w.len()` must be a multiple of 16.
pub fn quantise_p4(w: &[f32]) -> Vec<f32> {
    let pairs: Vec<(usize, f32)> = (0..w.len() / 2)
        .map(|p| {
            let (a, b) = (w[2 * p] as f64, w[2 * p + 1] as f64);
            let j =
                (((b.atan2(a) + PI) * 16.0 / (2.0 * PI)).round() as i64).rem_euclid(16) as usize;
            (j, (a * a + b * b).sqrt() as f32)
        })
        .collect();
    let mut packed = P4Packed {
        angles: vec![0; pairs.len() / 8],
        radius_codes: vec![0; pairs.len() / 8],
        codebook: Vec::new(),
    };
    for (g, group) in pairs.chunks(GROUP / 2).enumerate() {
        let mut sorted: Vec<f32> = group.iter().map(|p| p.1).collect();
        sorted.sort_by(f32::total_cmp);
        let mut levels: Vec<f32> = (0..4)
            .map(|k| sorted[(sorted.len() * (2 * k + 1) / 8).min(sorted.len() - 1)])
            .collect();
        for _ in 0..8 {
            let (mut sum, mut cnt) = ([0f32; 4], [0u32; 4]);
            for &(_, r) in group {
                let k = (0..4)
                    .min_by(|&x, &y| (levels[x] - r).abs().total_cmp(&(levels[y] - r).abs()))
                    .unwrap_or(0);
                sum[k] += r;
                cnt[k] += 1;
            }
            for k in 0..4 {
                if cnt[k] > 0 {
                    levels[k] = sum[k] / cnt[k] as f32;
                }
            }
        }
        levels.sort_by(f32::total_cmp);
        let cb: Vec<u16> = levels.iter().map(|&l| f32_to_f16(l)).collect();
        for (i, &(j, r)) in group.iter().enumerate() {
            let pair = g * GROUP / 2 + i;
            let mut k = 0;
            for x in 1..4 {
                if (f16_to_f32(cb[x]) - r).abs() < (f16_to_f32(cb[k]) - r).abs() {
                    k = x;
                }
            }
            packed.angles[pair / 8] |= (j as u32) << (4 * (pair % 8));
            packed.radius_codes[pair / 8] |= (k as u16) << (2 * (pair % 8));
        }
        packed.codebook.extend_from_slice(&cb);
    }
    let mut out = vec![0f32; w.len()];
    unpack_p4(&packed, &mut out);
    out
}
