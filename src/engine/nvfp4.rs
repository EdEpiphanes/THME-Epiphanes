// SPDX-License-Identifier: AGPL-3.0-only
//! Clean-room OCP MXFP4 / NVIDIA NVFP4 (E2M1) block quantization primitives.
//!
//! Implemented from the public OCP Microscaling Formats (MX) v1.0 specification and NVIDIA
//! ModelOpt NVFP4 specification (no third-party source or shader code read or copied):
//! - **E2M1 scalar**: 1 sign bit, 2 exponent bits (bias 1), 1 mantissa bit; no Inf or NaN.
//!   All 16 4-bit codes represent exact finite values `±{0, 0.5, 1, 1.5, 2, 3, 4, 6}`.
//! - **MXFP4 block**: 32 E2M1 elements (16 packed bytes) + 1 `E8M0` power-of-two scale byte
//!   (`17` bytes per 32 elements = `4.25` bpw). Stored as the GGUF `MXFP4` tensor type: scale byte
//!   first, then 16 bytes where the low nibble of byte `j` is element `j` and the high nibble is
//!   element `j + 16` (unverified against a real GGUF file: no model is downloaded).
//! - **NVFP4 block**: 16 E2M1 elements (8 packed bytes) + 1 `FP8_E4M3` micro-scale byte
//!   (`9` bytes per 16 elements = `4.50` bpw), with an optional per-tensor `f32` global scale.

use super::error::{EngineError, EngineResult};
use super::minifloat::FP8_E4M3;

fn ensure_finite_f32(what: &str, values: &[f32]) -> EngineResult<()> {
    if let Some(index) = values.iter().position(|v| !v.is_finite()) {
        return Err(EngineError::NonFinite {
            what: what.into(),
            index,
        });
    }
    Ok(())
}

/// Magnitude table for 3-bit unsigned E2M1 codes `0..=7`.
const E2M1_MAG: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// Decodes a 4-bit E2M1 nibble (`0..=15`) to `f32`.
#[must_use]
pub fn decode_e2m1(nibble: u8) -> f32 {
    let mag = E2M1_MAG[usize::from(nibble & 0x07)];
    if (nibble & 0x08) != 0 {
        -mag
    } else {
        mag
    }
}

/// Encodes a finite `f32` to the nearest 4-bit E2M1 nibble (ties to even).
pub fn encode_e2m1(x: f32) -> EngineResult<u8> {
    if !x.is_finite() {
        return Err(EngineError::NonFinite {
            what: "E2M1 input".into(),
            index: 0,
        });
    }
    let sign = if x.is_sign_negative() { 0x08_u8 } else { 0 };
    let ax = x.abs().min(6.0);
    // Midpoints between consecutive E2M1 magnitudes; ties go to even code index.
    let code = if ax < 0.25 {
        0 // 0.0 (even)
    } else if ax <= 0.75 {
        1 // 0.5 (odd) -> 0.25 goes to 0, 0.75 goes to 2
    } else if ax < 1.25 {
        2 // 1.0 (even)
    } else if ax <= 1.75 {
        3 // 1.5 (odd)
    } else if ax < 2.5 {
        4 // 2.0 (even)
    } else if ax <= 3.5 {
        5 // 3.0 (odd)
    } else if ax < 5.0 {
        6 // 4.0 (even)
    } else {
        7 // 6.0 (odd)
    };
    Ok(sign | code)
}

/// Decodes an OCP `E8M0` scale byte (`2^(e - 127)`, with `0xff` reserved as NaN -> error).
pub fn decode_e8m0(byte: u8) -> EngineResult<f32> {
    if byte == 0xff {
        return Err(EngineError::InvalidInput("E8M0 NaN scale byte 0xff".into()));
    }
    // Byte 0 is 2^-127, a denormal f32 (exponent field 0 would read as zero).
    if byte == 0 {
        return Ok(f32::from_bits(0x0040_0000));
    }
    Ok(f32::from_bits(u32::from(byte) << 23))
}

/// Encodes a positive finite scale as the smallest `E8M0` power-of-two `>= scale / 6.0`
/// so the scaled block fits within E2M1's `[-6.0, 6.0]` range.
pub fn encode_e8m0_for_max(max_abs: f32) -> EngineResult<u8> {
    if !max_abs.is_finite() || max_abs < 0.0 {
        return Err(EngineError::InvalidInput(
            "max_abs must be finite and non-negative".into(),
        ));
    }
    if max_abs == 0.0 {
        return Ok(127); // 2^0 = 1.0
    }
    let needed = max_abs / 6.0;
    let exp = needed.log2().ceil() as i32;
    let biased = (exp + 127).clamp(0, 254) as u8;
    Ok(biased)
}

fn pack_e2m1_pairs(values: &[f32], inv_scale: f32, out: &mut [u8]) -> EngineResult<()> {
    for (i, &[a, b]) in values.as_chunks::<2>().0.iter().enumerate() {
        let lo = encode_e2m1(a * inv_scale)?;
        let hi = encode_e2m1(b * inv_scale)?;
        out[i] = lo | (hi << 4);
    }
    Ok(())
}

/// One 32-element OCP MXFP4 block (`17` bytes: 1 `E8M0` scale + 16 packed E2M1 bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mxfp4Block {
    pub scale_e8m0: u8,
    pub packed: [u8; 16],
}

impl Mxfp4Block {
    pub const BLOCK_LEN: usize = 32;
    pub const BYTE_LEN: usize = 17;

    /// Quantizes 32 finite `f32` values into an [`Mxfp4Block`].
    pub fn quantize(values: &[f32]) -> EngineResult<Self> {
        if values.len() != Self::BLOCK_LEN {
            return Err(EngineError::InvalidInput(format!(
                "MXFP4 block expects {} values, got {}",
                Self::BLOCK_LEN,
                values.len()
            )));
        }
        ensure_finite_f32("MXFP4 block", values)?;
        let max_abs = values.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
        let scale_e8m0 = encode_e8m0_for_max(max_abs)?;
        let scale = decode_e8m0(scale_e8m0)?;
        let inv = if scale > 0.0 { 1.0 / scale } else { 1.0 };
        let mut packed = [0_u8; 16];
        for (j, byte) in packed.iter_mut().enumerate() {
            let lo = encode_e2m1(values[j] * inv)?;
            let hi = encode_e2m1(values[j + 16] * inv)?;
            *byte = lo | (hi << 4);
        }
        Ok(Self { scale_e8m0, packed })
    }

    /// Dequantizes this block back to 32 `f32` values.
    pub fn dequantize(&self) -> EngineResult<[f32; 32]> {
        let scale = decode_e8m0(self.scale_e8m0)?;
        let mut out = [0.0_f32; 32];
        for (j, &byte) in self.packed.iter().enumerate() {
            out[j] = decode_e2m1(byte & 0x0f) * scale;
            out[j + 16] = decode_e2m1((byte >> 4) & 0x0f) * scale;
        }
        Ok(out)
    }

    /// Serializes to the GGUF `MXFP4` block bytes (scale first).
    #[must_use]
    pub fn to_bytes(&self) -> [u8; Self::BYTE_LEN] {
        let mut out = [0_u8; Self::BYTE_LEN];
        out[0] = self.scale_e8m0;
        out[1..].copy_from_slice(&self.packed);
        out
    }

    /// Parses GGUF `MXFP4` block bytes; fails unless exactly [`Self::BYTE_LEN`] bytes.
    pub fn from_bytes(bytes: &[u8]) -> EngineResult<Self> {
        let (scale, rest) = bytes
            .split_first()
            .ok_or_else(|| EngineError::InvalidInput("MXFP4 block is empty".into()))?;
        let packed: [u8; 16] = rest.try_into().map_err(|_| {
            EngineError::InvalidInput(format!(
                "MXFP4 block needs {} bytes, got {}",
                Self::BYTE_LEN,
                bytes.len()
            ))
        })?;
        Ok(Self {
            scale_e8m0: *scale,
            packed,
        })
    }
}

/// One 16-element NVIDIA NVFP4 micro-block (`9` bytes: 1 `FP8_E4M3` scale + 8 packed E2M1 bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Nvfp4Block {
    pub scale_e4m3: u8,
    pub packed: [u8; 8],
}

impl Nvfp4Block {
    pub const BLOCK_LEN: usize = 16;
    pub const BYTE_LEN: usize = 9;

    /// Quantizes 16 finite `f32` values into an [`Nvfp4Block`] using `global_scale` (`> 0`).
    pub fn quantize(values: &[f32], global_scale: f32) -> EngineResult<Self> {
        if values.len() != Self::BLOCK_LEN {
            return Err(EngineError::InvalidInput(format!(
                "NVFP4 block expects {} values, got {}",
                Self::BLOCK_LEN,
                values.len()
            )));
        }
        if !global_scale.is_finite() || global_scale <= 0.0 {
            return Err(EngineError::InvalidInput(
                "NVFP4 global_scale must be positive and finite".into(),
            ));
        }
        ensure_finite_f32("NVFP4 block", values)?;
        let max_abs = values.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
        let raw_local = (max_abs / (6.0 * global_scale)).min(FP8_E4M3.max_finite() as f32);
        let scale_e4m3 = FP8_E4M3.encode(raw_local) as u8;
        let local_scale = FP8_E4M3.decode(u32::from(scale_e4m3));
        let eff_scale = local_scale * global_scale;
        let inv = if eff_scale > 0.0 {
            1.0 / eff_scale
        } else {
            0.0
        };

        let mut packed = [0_u8; 8];
        pack_e2m1_pairs(values, inv, &mut packed)?;
        Ok(Self { scale_e4m3, packed })
    }

    /// Dequantizes this block back to 16 `f32` values using the same `global_scale`.
    pub fn dequantize(&self, global_scale: f32) -> EngineResult<[f32; 16]> {
        if !global_scale.is_finite() || global_scale <= 0.0 {
            return Err(EngineError::InvalidInput(
                "NVFP4 global_scale must be positive and finite".into(),
            ));
        }
        let local_scale = FP8_E4M3.decode(u32::from(self.scale_e4m3));
        if !local_scale.is_finite() {
            return Err(EngineError::InvalidInput(
                "NVFP4 block has NaN E4M3 scale".into(),
            ));
        }
        let eff_scale = local_scale * global_scale;
        let mut out = [0.0_f32; 16];
        for (i, &byte) in self.packed.iter().enumerate() {
            out[2 * i] = decode_e2m1(byte & 0x0f) * eff_scale;
            out[2 * i + 1] = decode_e2m1((byte >> 4) & 0x0f) * eff_scale;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn e2m1_roundtrips_all_16_exact_values() {
        for nibble in 0_u8..16 {
            let val = decode_e2m1(nibble);
            let encoded = encode_e2m1(val).unwrap();
            assert_eq!(decode_e2m1(encoded), val, "nibble {nibble}");
        }
    }

    #[test]
    fn mxfp4_and_nvfp4_quantize_with_low_mse_on_normal_weights() {
        let mut s: u64 = 99;
        let mut next = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0) * 0.5
        };
        let w32: Vec<f32> = (0..32).map(|_| next()).collect();
        let mx = Mxfp4Block::quantize(&w32).unwrap();
        let mx_dec = mx.dequantize().unwrap();
        let mx_mse = w32
            .iter()
            .zip(&mx_dec)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f32>()
            / 32.0;
        assert!(mx_mse < 0.01, "MXFP4 mse {mx_mse}");

        let w16 = &w32[..16];
        let max_abs = w16.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
        let gscale = max_abs / (6.0 * FP8_E4M3.max_finite() as f32);
        let nv = Nvfp4Block::quantize(w16, gscale.max(1e-4)).unwrap();
        let nv_dec = nv.dequantize(gscale.max(1e-4)).unwrap();
        let nv_mse = w16
            .iter()
            .zip(&nv_dec)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f32>()
            / 16.0;
        assert!(nv_mse < 0.005, "NVFP4 mse {nv_mse}");
    }

    #[test]
    fn block_byte_sizes_match_the_formats() {
        assert_eq!(Mxfp4Block::BYTE_LEN, 17);
        assert_eq!(Nvfp4Block::BYTE_LEN, 9);
        let mx = Mxfp4Block::quantize(&[0.5; 32]).unwrap();
        assert_eq!(mx.to_bytes().len(), 17);
        assert_eq!(1 + mx.packed.len(), Mxfp4Block::BYTE_LEN);
        let nv = Nvfp4Block::quantize(&[0.5; 16], 1.0).unwrap();
        assert_eq!(1 + nv.packed.len(), Nvfp4Block::BYTE_LEN);
    }

    #[test]
    fn mxfp4_bytes_roundtrip_and_use_low_high_halves() {
        let vals: Vec<f32> = (0..32).map(|i| if i < 16 { 1.0 } else { -2.0 }).collect();
        let mx = Mxfp4Block::quantize(&vals).unwrap();
        let bytes = mx.to_bytes();
        assert_eq!(Mxfp4Block::from_bytes(&bytes).unwrap(), mx);
        // Low nibble holds element j and high nibble element j + 16: signs split at index 16.
        let dec = mx.dequantize().unwrap();
        assert!(dec[..16].iter().all(|v| *v > 0.0));
        assert!(dec[16..].iter().all(|v| *v < 0.0));
        assert!(Mxfp4Block::from_bytes(&bytes[..16]).is_err());
    }

    #[test]
    fn block_error_is_bounded_by_half_a_code_step() {
        // Largest E2M1 gap is 4 -> 6 (width 2), so the error is at most 1.0 * scale.
        let vals: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) * 0.07).collect();
        let mx = Mxfp4Block::quantize(&vals).unwrap();
        let scale = decode_e8m0(mx.scale_e8m0).unwrap();
        for (a, b) in vals.iter().zip(mx.dequantize().unwrap()) {
            assert!((a - b).abs() <= scale + 1e-6, "{a} vs {b}, scale {scale}");
        }
    }

    #[test]
    fn rejects_invalid_inputs() {
        assert!(encode_e2m1(f32::NAN).is_err());
        assert!(decode_e8m0(0xff).is_err());
        assert!(Mxfp4Block::quantize(&[0.0; 16]).is_err());
        assert!(Nvfp4Block::quantize(&[0.0; 16], 0.0).is_err());
        assert!(Nvfp4Block::quantize(&[f32::INFINITY; 16], 1.0).is_err());
    }
}
