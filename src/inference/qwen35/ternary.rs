// SPDX-License-Identifier: AGPL-3.0-only
//! Lossless packing of `Q2_0` weights that only use three of the four 2-bit codes.
//!
//! `Q2_0` stores 64 values in 18 bytes: an f16 scale and 2-bit codes 0, 1, 2 for -1, 0, +1. When
//! code 3 never occurs, five values fit in one byte (3^5 = 243). When both 64-value blocks of a
//! 128-value group also share their scale, a group takes 28 bytes instead of 36.
//!
//! A group is seven little-endian words. Words 0 to 5 hold 20 values each: digit `k` of byte `b`
//! is value `4k + b`, so one digit plane of a word is four consecutive values, one per byte, ready
//! for a four-way int8 dot product. Word 6 holds the last eight values in its low half (digits 0
//! and 1 of byte `b` are values `2b`, `2b + 1` of the first four; digits 2 and 3 the same of the
//! last four) and the scale in its high half.
//!
//! A byte stores `ceil(v * 256 / 243)` for the base-3 number `v`, most significant digit first, so
//! a digit is `(byte * 3) >> 8` and the next byte state is `(byte * 3) & 255`: no division on the
//! GPU. llama.cpp's `TQ1_0` uses the same fixed-point idea; no code was taken from it.

/// Values per packed group.
pub const GROUP: usize = 128;
/// Words per packed group.
pub const WORDS: usize = 7;

const Q2_BLOCK_BYTES: usize = 18;

/// The packed groups of a tensor, split by word so that each part is naturally aligned.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Packed {
    /// Words 0 to 3 of every group.
    pub a: Vec<u32>,
    /// Words 4 and 5 of every group.
    pub b: Vec<u32>,
    /// Word 6 of every group.
    pub c: Vec<u32>,
}

/// `ceil(v * 256 / 243)` for every five-digit base-3 number `v`.
const BYTE: [u8; 243] = {
    let mut t = [0; 243];
    let mut v = 0;
    while v < 243 {
        t[v] = (v * 256).div_ceil(243) as u8;
        v += 1;
    }
    t
};

/// The four 2-bit codes of a byte, one per byte of a word.
fn spread(q: u8) -> u32 {
    let q = u32::from(q);
    (q | q << 6 | q << 12 | q << 18) & 0x0303_0303
}

/// Packs `Q2_0` blocks (rows of a multiple of 128 values). `None` when the bytes are not whole
/// groups, code 3 occurs, or the two blocks of a group differ in scale: nothing is ever rounded.
pub fn pack(q2: &[u8]) -> Option<Packed> {
    if !q2.len().is_multiple_of(2 * Q2_BLOCK_BYTES) {
        return None;
    }
    let groups = q2.len() / (2 * Q2_BLOCK_BYTES);
    let mut out = Packed {
        a: Vec::with_capacity(groups * 4),
        b: Vec::with_capacity(groups * 2),
        c: Vec::with_capacity(groups),
    };
    for g in q2.chunks_exact(2 * Q2_BLOCK_BYTES) {
        let (lo, hi) = g.split_at(Q2_BLOCK_BYTES);
        if lo[..2] != hi[..2] {
            return None;
        }
        let mut codes = [0_u8; 32];
        codes[..16].copy_from_slice(&lo[2..]);
        codes[16..].copy_from_slice(&hi[2..]);
        if codes.iter().any(|q| q & (q >> 1) & 0x55 != 0) {
            return None;
        }
        // byte `k` of a 5-byte run is digit plane `k` of its word; no lane passes 242
        let word = |w: usize| {
            let v = codes[5 * w..5 * w + 5]
                .iter()
                .fold(0_u32, |v, q| v * 3 + spread(*q));
            u32::from_le_bytes(v.to_le_bytes().map(|d| BYTE[usize::from(d)]))
        };
        let (x, y) = (
            spread(codes[30]).to_le_bytes(),
            spread(codes[31]).to_le_bytes(),
        );
        let tail = |i: usize| {
            let v = [x[i], x[i + 1], y[i], y[i + 1], 0]
                .iter()
                .fold(0, |v, d| v * 3 + usize::from(*d));
            BYTE[v]
        };
        out.a.extend((0..4).map(word));
        out.b.extend((4..6).map(word));
        out.c
            .push(u32::from_le_bytes([tail(0), tail(2), lo[0], lo[1]]));
    }
    Some(out)
}

/// [`pack`] over several threads; groups are independent, so the result is the same.
pub fn pack_parallel(q2: &[u8]) -> Option<Packed> {
    let cores = std::thread::available_parallelism().map_or(1, usize::from);
    // leave a fifth of the machine free
    let part = q2
        .len()
        .div_ceil(2 * Q2_BLOCK_BYTES * (cores * 4 / 5).max(1))
        * 2
        * Q2_BLOCK_BYTES;
    if part == 0 {
        return pack(q2);
    }
    let parts: Vec<Option<Packed>> = std::thread::scope(|s| {
        let hs: Vec<_> = q2.chunks(part).map(|c| s.spawn(|| pack(c))).collect();
        hs.into_iter().map(|h| h.join().ok().flatten()).collect()
    });
    parts.into_iter().try_fold(Packed::default(), |mut all, p| {
        let p = p?;
        all.a.extend(p.a);
        all.b.extend(p.b);
        all.c.extend(p.c);
        Some(all)
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Where value `i` (0..120) of a group sits: (byte, digit).
    fn place(i: usize) -> (usize, usize) {
        let (word, j) = (i / 20, i % 20);
        (word * 4 + j % 4, j / 4)
    }

    /// Where value `120 + i` (`i` < 8) sits: (byte, digit).
    fn tail_place(i: usize) -> (usize, usize) {
        (24 + (i % 4) / 2, i / 4 * 2 + i % 2)
    }

    /// The `Q2_0` blocks a [`Packed`] was made from.
    fn unpack(p: &Packed) -> Vec<u8> {
        let mut out = Vec::with_capacity(p.c.len() * 2 * Q2_BLOCK_BYTES);
        for ((a, b), c) in p.a.chunks_exact(4).zip(p.b.chunks_exact(2)).zip(&p.c) {
            let mut bytes = [0_u8; 28];
            for (d, w) in bytes
                .chunks_exact_mut(4)
                .zip(a.iter().chain(b).chain(std::iter::once(c)))
            {
                d.copy_from_slice(&w.to_le_bytes());
            }
            let mut blocks = [[0_u8; Q2_BLOCK_BYTES]; 2];
            for b in &mut blocks {
                b[..2].copy_from_slice(&bytes[26..]);
            }
            for i in 0..GROUP {
                let (byte, digit) = if i < 120 {
                    place(i)
                } else {
                    tail_place(i - 120)
                };
                let state = (0..digit).fold(u32::from(bytes[byte]), |s, _| (s * 3) & 255);
                let code = ((state * 3) >> 8) as u8;
                blocks[i / 64][2 + (i % 64) / 4] |= code << (2 * (i % 4));
            }
            out.extend(blocks.concat());
        }
        out
    }

    /// Pseudo-random three-value blocks; both blocks of a group share the scale.
    pub fn sample(groups: usize) -> Vec<u8> {
        let mut s = 0x2545_F491_u32;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        };
        let mut out = Vec::new();
        for _ in 0..groups {
            let scale = (0x3000 + (next() % 2048) as u16).to_le_bytes();
            for _ in 0..2 {
                out.extend(scale);
                out.extend(
                    (0..16).map(|_| (0..4).fold(0, |b, i| b | ((next() % 3) as u8) << (2 * i))),
                );
            }
        }
        out
    }

    #[test]
    fn every_byte_gives_its_five_digits_back() {
        for v in 0..243_u32 {
            let d = [81, 27, 9, 3, 1].map(|p| (v / p % 3) as u8);
            let mut s = u32::from(BYTE[v as usize]);
            for want in d {
                s *= 3;
                assert_eq!(s >> 8, u32::from(want), "value {v}");
                s &= 255;
            }
        }
    }

    #[test]
    fn every_value_has_its_own_place() {
        let mut seen = std::collections::BTreeSet::new();
        for i in 0..GROUP {
            let p = if i < 120 {
                place(i)
            } else {
                tail_place(i - 120)
            };
            assert!(p.0 < 26 && p.1 < 5 && seen.insert(p), "value {i}: {p:?}");
        }
    }

    #[test]
    fn packing_is_lossless_and_a_fifth_smaller() {
        let q2 = sample(500);
        let p = pack(&q2).unwrap();
        assert_eq!(unpack(&p), q2);
        assert_eq!(pack_parallel(&q2).as_ref(), Some(&p));
        assert_eq!(pack_parallel(&[]), Some(Packed::default()));
        let words = p.a.len() + p.b.len() + p.c.len();
        assert_eq!(words, 500 * WORDS);
        assert_eq!(words * 4 * 36, q2.len() * 28);
    }

    #[test]
    fn what_cannot_be_packed_without_loss_is_refused() {
        let q2 = sample(2);
        let mut four_values = q2.clone();
        four_values[40] |= 3;
        assert_eq!(pack(&four_values), None);
        let mut two_scales = q2.clone();
        two_scales[18] ^= 1;
        assert_eq!(pack(&two_scales), None);
        assert_eq!(pack(&q2[..54]), None);
        assert_eq!(pack(&[]), Some(Packed::default()));
    }
}
