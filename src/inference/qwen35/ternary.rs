// SPDX-License-Identifier: AGPL-3.0-only
//! Lossless packing of `Q2_0` weights that only use three of the four 2-bit codes.
//!
//! `Q2_0` stores 64 values in 18 bytes: an f16 scale and 2-bit codes 0, 1, 2 for -1, 0, +1. When
//! code 3 never occurs, five values fit in one byte (3^5 = 243). When both 64-value blocks of a
//! 128-value group also share their scale, a group takes 28 bytes instead of 36.
//!
//! A group is seven little-endian words. Below, k-word `k` is the four consecutive values `4k` to
//! `4k + 3`, one per byte, ready for an int8 dot product. Digit `d` of word `q` (`q` < 4) is k-word
//! `4d + q`; words 4 and 5 hold k-words 20 to 31 except 29 and 31 (see [`REST`]), those two sit as
//! plain 2-bit codes in the low half of word 6, whose high half is the scale. So reader `q` of a
//! group needs word `q`, half of a shared word and one byte to get k-words `4s + q`, `s` < 8: the
//! operand order of an int8 tensor product.
//!
//! Rows go in tiles of [`TILE`], one tile per GPU warp: for each group of a tile come the words of
//! rows 0 to 7, each followed by the same word of the row eight below. Every load of a warp is
//! whole cache lines this way.
//!
//! A byte stores `ceil(v * 256 / 243)` for the base-3 number `v`, most significant digit first, so
//! a digit is `(byte * 3) >> 8` and the next byte state is `(byte * 3) & 255`: no division on the
//! GPU. llama.cpp's `TQ1_0` uses the same fixed-point idea; no code was taken from it.

/// Values per packed group.
pub const GROUP: usize = 128;
/// Words per packed group.
pub const WORDS: usize = 7;
/// Rows per tile; the last tile is filled up with rows of scale 0.
pub const TILE: usize = 16;

/// K-words in the digits of words 4 and 5, most significant first.
const REST: [[usize; 5]; 2] = [[20, 24, 28, 21, 25], [22, 26, 30, 23, 27]];

const Q2_BLOCK_BYTES: usize = 18;

/// The packed tiles of a matrix, split by word so that each part is naturally aligned.
#[derive(Debug, PartialEq, Eq)]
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

/// Packs `Q2_0` blocks (rows of `cols` values) on four fifths of the machine's threads. `None` when
/// the bytes are not whole rows of whole groups, code 3 occurs, or the two blocks of a group differ
/// in scale: nothing is ever rounded.
pub fn pack(q2: &[u8], cols: usize) -> Option<Packed> {
    let (groups, row) = (cols / GROUP, cols / 64 * Q2_BLOCK_BYTES);
    if groups == 0 || !cols.is_multiple_of(GROUP) || !q2.len().is_multiple_of(row) {
        return None;
    }
    let tiles = q2.len().div_ceil(row * TILE);
    let mut out = Packed {
        a: vec![0; tiles * groups * TILE * 4],
        b: vec![0; tiles * groups * TILE * 2],
        c: vec![0; tiles * groups * TILE],
    };
    let cores = std::thread::available_parallelism().map_or(1, usize::from);
    let part = tiles.div_ceil((cores * 4 / 5).max(1)).max(1); // tiles per thread
    let len = part * groups * TILE;
    let ok = std::thread::scope(|s| {
        let hs: Vec<_> = q2
            .chunks(part * TILE * row)
            .zip(out.a.chunks_mut(len * 4))
            .zip(out.b.chunks_mut(len * 2))
            .zip(out.c.chunks_mut(len))
            .map(|(((q2, a), b), c)| s.spawn(move || pack_tiles(q2, groups, a, b, c)))
            .collect();
        hs.into_iter().all(|h| h.join().is_ok_and(|p| p.is_some()))
    });
    ok.then_some(out)
}

/// [`pack`] for whole tiles.
fn pack_tiles(q2: &[u8], groups: usize, a: &mut [u32], b: &mut [u32], c: &mut [u32]) -> Option<()> {
    for (i, g) in q2.chunks_exact(2 * Q2_BLOCK_BYTES).enumerate() {
        let (lo, hi) = g.split_at(Q2_BLOCK_BYTES);
        if lo[..2] != hi[..2] {
            return None;
        }
        // a byte of `Q2_0` codes is one k-word
        let mut codes = [0_u8; 32];
        codes[..16].copy_from_slice(&lo[2..]);
        codes[16..].copy_from_slice(&hi[2..]);
        if codes.iter().any(|q| q & (q >> 1) & 0x55 != 0) {
            return None;
        }
        // no byte passes 242
        let word = |ks: [usize; 5]| {
            let v = ks.iter().fold(0_u32, |v, k| v * 3 + spread(codes[*k]));
            u32::from_le_bytes(v.to_le_bytes().map(|d| BYTE[usize::from(d)]))
        };
        let (row, group) = (i / groups, i % groups);
        // place of this group in its tile, and of row `r` among rows (0, 8, 1, 9, ..)
        let at = (row / TILE * groups + group) * TILE;
        let (pair, below) = (row % 8, row % TILE / 8);
        for q in 0..4 {
            a[at * 4 + (pair * 4 + q) * 2 + below] = word([q, 4 + q, 8 + q, 12 + q, 16 + q]);
        }
        for (h, ks) in REST.into_iter().enumerate() {
            b[at * 2 + (pair * 2 + h) * 2 + below] = word(ks);
        }
        c[at + pair * 2 + below] = u32::from_le_bytes([codes[29], codes[31], lo[0], lo[1]]);
    }
    Some(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// The `Q2_0` blocks a [`Packed`] was made from, read the way the GPU kernels do.
    fn unpack(p: &Packed, rows: usize, cols: usize) -> Vec<u8> {
        let groups = cols / GROUP;
        let digit = |word: u32, byte: usize, d: usize| {
            let s = (0..d).fold(word >> (8 * byte) & 255, |s, _| (s * 3) & 255);
            ((s * 3) >> 8) as u8
        };
        let mut out = Vec::with_capacity(rows * cols / 64 * Q2_BLOCK_BYTES);
        for i in 0..rows * groups {
            let (row, group) = (i / groups, i % groups);
            let at = (row / TILE * groups + group) * TILE;
            let (pair, below) = (row % 8, row % TILE / 8);
            let c = p.c[at + pair * 2 + below];
            let mut codes = [0_u8; 32];
            for (k, code) in codes.iter_mut().enumerate() {
                let (s, q) = (k / 4, k % 4);
                let a = p.a[at * 4 + (pair * 4 + q) * 2 + below];
                let b = p.b[at * 2 + (pair * 2 + q / 2) * 2 + below];
                *code = match (s, q % 2) {
                    (7, 1) => (c >> (q / 2 * 8)) as u8,
                    _ => (0..4).fold(0, |v, byte| {
                        let d = match (s, q % 2) {
                            (0..=4, _) => digit(a, byte, s),
                            (_, odd) => digit(b, byte, s - 5 + 3 * odd),
                        };
                        v | d << (2 * byte)
                    }),
                };
            }
            for half in codes.chunks_exact(16) {
                out.extend(&c.to_le_bytes()[2..]);
                out.extend(half);
            }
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
    fn packing_is_lossless_and_a_fifth_smaller() {
        // whole tiles, more rows than threads, and a last tile that is not full
        for (rows, cols) in [(16, 128), (1024, 640), (37, 384)] {
            let q2 = sample(rows * cols / GROUP);
            let p = pack(&q2, cols).unwrap();
            assert_eq!(unpack(&p, rows, cols), q2, "{rows} x {cols}");
            let words = p.a.len() + p.b.len() + p.c.len();
            assert_eq!(words, rows.next_multiple_of(TILE) * cols / GROUP * WORDS);
            if rows % TILE == 0 {
                assert_eq!(words * 4 * 36, q2.len() * 28);
            }
        }
    }

    #[test]
    fn what_cannot_be_packed_without_loss_is_refused() {
        let q2 = sample(2);
        let mut four_values = q2.clone();
        four_values[40] |= 3;
        assert_eq!(pack(&four_values, 128), None);
        let mut two_scales = q2.clone();
        two_scales[18] ^= 1;
        assert_eq!(pack(&two_scales, 128), None);
        assert_eq!(pack(&q2[..54], 128), None);
        assert_eq!(pack(&q2, 192), None);
        assert_eq!(pack(&q2, 0), None);
        assert!(pack(&[], 128).is_some_and(|p| p.c.is_empty()));
    }
}
