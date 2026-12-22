//! The table pass's rows by byte maps (x86-64 with AVX2): the same rows as embedding each
//! position's packs, weighting them by the folded challenges with carry-less products and reducing.
//!
//! A position's value in a group, `reduce(sum over packs q of embed(pack q) * fold[q])`, is
//! GF(2)-linear in the group's 256 instance bits, so it is a sum of one 8x8 bit matrix per (input
//! byte, output byte): byte `t` of the group's 32 bytes holds bits `8 (t % 2) ..` of pack `t / 2`,
//! and each of its bits maps to the reduced product of one unit embedding by that pack's weight.
//! A block is byte-transposed a register of positions at a time (register `b` = byte `b` of the
//! register's positions), each group then costs `32 * 16` byte maps per register, and the 16
//! output bytes are transposed back to the row's words. A byte map is one GFNI affine product, 512
//! bits wide with AVX-512BW, or without GFNI two `vpshufb` nibble lookups.
//!
//! The scheme is the table fill of hashmancer-keccak's GFNI kernels.

use core::arch::x86_64::*;

use primitives::field::gf2_64::mul_wide;
use verifier::keccak::BITS;

use crate::kernels::GROUP;
use crate::power::PowerField;
use crate::rmfe::RMFE;
use crate::witness::BLOCK_WORDS;

/// Positions per Keccak `y`-row (`5` lanes × `64` positions = `320`).
const ROW_Y_POS: usize = 320;
/// Positions per `(y, z16)` quintet tile (`5` lanes × `16` positions = `80`, `093 B1`).
const TILE_Z16_POS: usize = 80;

/// Bytes of a group of a position (16 packs of 16 bits), and of a reduced value.
const GROUP_BYTES: usize = 32;
const VALUE_BYTES: usize = 16;

/// The byte maps of one layer's fold weights: `matrices[t][o]` sends byte `t` of a group to byte `o`
/// of its value.
#[cfg(all(target_feature = "avx512f", target_feature = "avx512bw", target_feature = "avx512vbmi", target_feature = "gfni"))]
#[repr(C, align(64))]
struct PackedMats([[[u64; 8]; 2]; GROUP_BYTES]);

pub struct RowMaps {
    #[allow(dead_code)]
    matrices: [[Matrix; VALUE_BYTES]; GROUP_BYTES],
    #[cfg(all(target_feature = "avx512f", target_feature = "avx512bw", target_feature = "avx512vbmi", target_feature = "gfni"))]
    packed: PackedMats,
}

impl RowMaps {
    /// From the fold weights `fold[k][q]` (word `k` of pack `q`'s weight, in the power basis).
    pub fn new(field: &PowerField, fold: &[[u64; GROUP]; 2], target: &PowerField) -> Self {
        // The value of bit `i` of pack `q` alone, image `16 q + i`: its unit embedding times the pack's
        // weight, reduced, a row of three-word products laid out by word as the carry-less path's.
        const IMAGES: usize = 16 * GROUP;
        let mut wide = vec![0u64; 3 * IMAGES];
        for q in 0..GROUP {
            for (i, &e) in RMFE.emb.iter().enumerate() {
                for (k, w) in fold.iter().enumerate() {
                    let x = mul_wide(u64::from(e), w[q]);
                    wide[k * IMAGES + 16 * q + i] ^= x as u64;
                    wide[(k + 1) * IMAGES + 16 * q + i] ^= (x >> 64) as u64;
                }
            }
        }
        let mut images = vec![0u64; 2 * IMAGES];
        field.reduce_row(&mut images, &wide, IMAGES);
        // Each image is one unit input bit times a fold coefficient.
        // Convert the small set of images once. Linearity then puts every
        // table row in the target basis directly during the GFNI lookup.
        if !std::ptr::eq(field, target) {
            for j in (0..IMAGES).step_by(8) {
                let src: [[u64; 2]; 8] = std::array::from_fn(|k| [images[j + k], images[IMAGES + j + k]]);
                let xs = field.to_field_8(&src);
                let dst = target.to_poly_8(&xs);
                for k in 0..8 {
                    [images[j + k], images[IMAGES + j + k]] = dst[k];
                }
            }
        }
        // A byte column becomes eight GFNI matrix rows. GFNI reads the
        // row for output bit zero from the most significant byte.
        let matrices = std::array::from_fn(|t| {
            let halves: [[u64; 8]; 2] = std::array::from_fn(|limb| {
                let rows = std::array::from_fn::<_, 8, _>(|i| images[limb * IMAGES + 8 * t + i].to_le_bytes());
                let mut out = [0; 64];
                primitives::bits::bit_transpose_64bytes(rows.as_flattened().try_into().unwrap(), &mut out);
                out.as_chunks::<8>().0.try_into().map(|bytes: &[[u8; 8]; 8]| bytes.map(u64::from_be_bytes)).unwrap()
            });
            std::array::from_fn(|o| halves[o / 8][o % 8])
        });
        #[cfg(all(target_feature = "avx512f", target_feature = "avx512bw", target_feature = "avx512vbmi", target_feature = "gfni"))]
        let packed = PackedMats(std::array::from_fn(|t| {
            [
                std::array::from_fn(|o| matrices[t][o]),
                std::array::from_fn(|o| matrices[t][8 + o]),
            ]
        }));
        Self {
            matrices: matrices.map(|m| m.map(matrix)),
            #[cfg(all(target_feature = "avx512f", target_feature = "avx512bw", target_feature = "avx512vbmi", target_feature = "gfni"))]
            packed,
        }
    }
}

/// The three in-lane unpack rounds from eight byte planes `$a` (plane `b` byte `n` of a 128-bit lane
/// `L` = byte `b` of position `16 L + n`) to the positions' words: register `m` lane `L` holds positions
/// `16 L + 2 m` and `16 L + 2 m + 1`.
macro_rules! interleave_planes {
    ($a:expr, $lo8:ident, $hi8:ident, $lo16:ident, $hi16:ident, $lo32:ident, $hi32:ident) => {{
        let a = $a;
        // Per lane: bytes, then 16-bit pairs, then 32-bit quads interleave.
        let u: [_; 8] = std::array::from_fn(|i| {
            let (x, y) = (a[2 * (i / 2)], a[2 * (i / 2) + 1]);
            if i % 2 == 0 { $lo8(x, y) } else { $hi8(x, y) }
        });
        // u[2 m + s]: lane L, 16-bit element e = bytes of planes 2m, 2m + 1 for position 16 L + 8 s + e.
        let v: [_; 8] = std::array::from_fn(|i| {
            let (s, half) = (i / 4, i % 4 / 2);
            let (x, y) = if i % 2 == 0 {
                (u[s], u[2 + s])
            } else {
                (u[4 + s], u[6 + s])
            };
            if half == 0 { $lo16(x, y) } else { $hi16(x, y) }
        });
        // v[4 s + 2 h + c]: lane L, 32-bit element e = planes 4c .. 4c + 4 of position 16 L + 8 s + 4 h + e.
        let w: [_; 8] = std::array::from_fn(|i| {
            let (j, hi) = (i / 2, i % 2);
            let (s, h) = (j / 2, j % 2);
            let (x, y) = (v[4 * s + 2 * h], v[4 * s + 2 * h + 1]);
            if hi == 0 { $lo32(x, y) } else { $hi32(x, y) }
        });
        w
    }};
}
#[cfg(target_feature = "gfni")]
pub(crate) use interleave_planes;

cfg_select! {
    all(target_feature = "avx512f", target_feature = "avx512bw", target_feature = "gfni") => {
        /// Positions per register.
        #[allow(dead_code)]
        const REGISTER_POSITIONS: usize = 64;

        /// A matrix, broadcast by the affine product's memory operand.
        type Matrix = u64;

        /// `rows-prefetch`: prefetch `lines` cache lines from `p` on into L1.
        #[allow(dead_code)]
        #[inline(always)]
        unsafe fn prefetch_lines(p: *const u64, lines: usize) {
            for l in 0..lines {
                // SAFETY: a prefetch never faults; the caller's addresses are inside the block anyway.
                unsafe { _mm_prefetch::<_MM_HINT_T0>(p.add(8 * l).cast::<i8>()) };
            }
        }

        #[inline]
        fn matrix(m: u64) -> Matrix {
            m
        }

        #[cfg(target_feature = "avx512vbmi")]
        #[inline]
        fn pack14_rowmaps_enabled() -> bool {
            static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *ON.get_or_init(|| {
                std::env::var("LVM6_PACK14_ROWMAPS")
                    .ok()
                    .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            })
        }

        #[cfg(target_feature = "avx512vbmi")]
        const fn make_idx_t() -> [u8; 64] {
            let mut out = [0u8; 64];
            let mut p = 0;
            while p < 8 {
                let mut o = 0;
                while o < 8 {
                    out[p * 8 + o] = (o * 8 + p) as u8;
                    o += 1;
                }
                p += 1;
            }
            out
        }

        #[cfg(target_feature = "avx512vbmi")]
        const IDX_T_ARR: [u8; 64] = make_idx_t();

        /// 64-byte aligned L1-resident scratch pair for 8+8 in-lane byte-transposed positions.
        #[cfg(target_feature = "avx512vbmi")]
        #[repr(C, align(64))]
        struct TransposedPair {
            a: [[u64; 8]; 8],
            b: [[u64; 8]; 8],
        }

        /// Idea 086 Part B: 24-op in-lane `8x8` byte transpose of 8 consecutive 64-byte positions (`p`)
        /// into `dst[k][q]` (`k in 0..8, q in 0..8`) with zero cross-lane shuffles:
        /// - Half 0 (`t_e = 16*grp + 2*k`, `t_o = t_e + 1`, `grp in 0..2`):
        ///   `dst[k][2*grp]` holds byte `t_e` of positions `0..8`, `dst[k][2*grp + 1]` holds byte `t_o`.
        /// - Half 1 (`32 + t_e`, `32 + t_o`):
        ///   `dst[k][4 + 2*grp]` and `dst[k][4 + 2*grp + 1]`.
        #[cfg(target_feature = "avx512vbmi")]
        #[inline(always)]
        #[allow(unsafe_op_in_unsafe_fn)]
        unsafe fn transpose8_inlane_to_buf(p: *const u64, dst: *mut [[u64; 8]; 8]) {
            let r0 = _mm512_loadu_si512(p.cast());
            let r1 = _mm512_loadu_si512(p.add(8).cast());
            let r2 = _mm512_loadu_si512(p.add(16).cast());
            let r3 = _mm512_loadu_si512(p.add(24).cast());
            let r4 = _mm512_loadu_si512(p.add(32).cast());
            let r5 = _mm512_loadu_si512(p.add(40).cast());
            let r6 = _mm512_loadu_si512(p.add(48).cast());
            let r7 = _mm512_loadu_si512(p.add(56).cast());
            let u0 = _mm512_unpacklo_epi8(r0, r1);
            let u1 = _mm512_unpackhi_epi8(r0, r1);
            let u2 = _mm512_unpacklo_epi8(r2, r3);
            let u3 = _mm512_unpackhi_epi8(r2, r3);
            let u4 = _mm512_unpacklo_epi8(r4, r5);
            let u5 = _mm512_unpackhi_epi8(r4, r5);
            let u6 = _mm512_unpacklo_epi8(r6, r7);
            let u7 = _mm512_unpackhi_epi8(r6, r7);
            let v0 = _mm512_unpacklo_epi16(u0, u2);
            let v1 = _mm512_unpackhi_epi16(u0, u2);
            let v2 = _mm512_unpacklo_epi16(u1, u3);
            let v3 = _mm512_unpackhi_epi16(u1, u3);
            let v4 = _mm512_unpacklo_epi16(u4, u6);
            let v5 = _mm512_unpackhi_epi16(u4, u6);
            let v6 = _mm512_unpacklo_epi16(u5, u7);
            let v7 = _mm512_unpackhi_epi16(u5, u7);
            let w0 = _mm512_unpacklo_epi32(v0, v4);
            let w1 = _mm512_unpackhi_epi32(v0, v4);
            let w2 = _mm512_unpacklo_epi32(v1, v5);
            let w3 = _mm512_unpackhi_epi32(v1, v5);
            let w4 = _mm512_unpacklo_epi32(v2, v6);
            let w5 = _mm512_unpackhi_epi32(v2, v6);
            let w6 = _mm512_unpacklo_epi32(v3, v7);
            let w7 = _mm512_unpackhi_epi32(v3, v7);
            let out = dst.cast::<u64>();
            _mm512_storeu_si512(out.cast(), w0);
            _mm512_storeu_si512(out.add(8).cast(), w1);
            _mm512_storeu_si512(out.add(16).cast(), w2);
            _mm512_storeu_si512(out.add(24).cast(), w3);
            _mm512_storeu_si512(out.add(32).cast(), w4);
            _mm512_storeu_si512(out.add(40).cast(), w5);
            _mm512_storeu_si512(out.add(48).cast(), w6);
            _mm512_storeu_si512(out.add(56).cast(), w7);
        }

        impl RowMaps {
            /// The rows of a block's first `halves` groups: row `h`, word `k` of position `j` at
            /// `rows[h * 2 BITS + k * BITS + j]`.
            pub fn rows(&self, block: &[u64], rows: &mut [u64], halves: usize) {
                assert!(block.len() >= BITS * BLOCK_WORDS && halves <= 2 && rows.len() >= halves * 2 * BITS);
                #[cfg(target_feature = "avx512vbmi")]
                {
                    let use_bcast = pack14_rowmaps_enabled();
                    // SAFETY: AVX-512F/BW/VBMI and GFNI are enabled at compile time; bounds asserted above.
                    unsafe {
                        if use_bcast {
                            if halves == 2 {
                                self.rows_shared_bcast::<2>(block.as_ptr(), rows.as_mut_ptr());
                            } else if halves == 1 {
                                self.rows_shared_bcast::<1>(block.as_ptr(), rows.as_mut_ptr());
                            }
                        } else if halves == 2 {
                            self.rows_shared::<2>(block.as_ptr(), rows.as_mut_ptr());
                        } else if halves == 1 {
                            self.rows_shared::<1>(block.as_ptr(), rows.as_mut_ptr());
                        }
                    }
                    return;
                }
                #[cfg(not(target_feature = "avx512vbmi"))]
                // SAFETY: AVX-512F/BW and GFNI are enabled at compile time (module cfg); every load reads
                // positions inside `block` and every store writes words inside `rows` (asserted).
                unsafe {
                    for g in 0..BITS / REGISTER_POSITIONS {
                        // `no-zero-y`: the transposed bytes are written in place, not zeroed first and copied out
                        let mut yb = [core::mem::MaybeUninit::<__m512i>::uninit(); 64];
                        transpose_position_bytes(block.as_ptr().add(REGISTER_POSITIONS * g * BLOCK_WORDS), &mut yb);
                        // `rows-prefetch`: the next register's 4 KiB of positions, fetched while this one's 512 byte
                        // maps run (the block is in DRAM or L3: its first loads were the kernel's stall)
                        if g + 1 < BITS / REGISTER_POSITIONS {
                            prefetch_lines(block.as_ptr().add(REGISTER_POSITIONS * (g + 1) * BLOCK_WORDS), REGISTER_POSITIONS * BLOCK_WORDS / 8);
                        }
                        // SAFETY: `transpose_position_bytes` wrote all 64 registers.
                        let y: &[__m512i; 64] = &*yb.as_ptr().cast::<[__m512i; 64]>();
                        for h in 0..halves {
                            let acc = self.accumulate(&y[GROUP_BYTES * h..][..GROUP_BYTES]);
                            for k in 0..2 {
                                let words = byte_planes_to_words(acc[8 * k..][..8].try_into().unwrap());
                                let dst = rows.as_mut_ptr().add(h * 2 * BITS + k * BITS + REGISTER_POSITIONS * g);
                                for (r, w) in words.iter().enumerate() {
                                    _mm512_storeu_si512(dst.add(8 * r).cast(), *w);
                                }
                            }
                        }
                    }
                }
            }

            /// Idea 092 Part A1: Compute one Keccak `y`-row (`y in 0..5`, `320` positions) of `block`'s first `halves`
            /// groups into L1d-resident `rows_y` (`halves * 2 * 320` `u64`s, word-major per row:
            /// `rows_y[h * 640 + k * 320 + p]`).
            pub fn rows_y(&self, block: &[u64], y: usize, rows_y: &mut [u64], halves: usize) {
                assert!(
                    y < 5 && block.len() >= BITS * BLOCK_WORDS && halves <= 2 && rows_y.len() >= halves * 2 * ROW_Y_POS
                );
                #[cfg(target_feature = "avx512vbmi")]
                {
                    let use_bcast = pack14_rowmaps_enabled();
                    // SAFETY: AVX-512F/BW/VBMI and GFNI are enabled at compile time; bounds asserted above.
                    unsafe {
                        if use_bcast {
                            if halves == 2 {
                                self.rows_y_bcast::<2>(block.as_ptr(), y, rows_y.as_mut_ptr());
                            } else if halves == 1 {
                                self.rows_y_bcast::<1>(block.as_ptr(), y, rows_y.as_mut_ptr());
                            }
                        } else if halves == 2 {
                            self.rows_y_shared::<2>(block.as_ptr(), y, rows_y.as_mut_ptr());
                        } else if halves == 1 {
                            self.rows_y_shared::<1>(block.as_ptr(), y, rows_y.as_mut_ptr());
                        }
                    }
                    return;
                }
                #[cfg(not(target_feature = "avx512vbmi"))]
                // SAFETY: AVX-512F/BW and GFNI are enabled at compile time (module cfg); bounds asserted above.
                unsafe {
                    const GROUPS_Y: usize = ROW_Y_POS / REGISTER_POSITIONS;
                    let g_base = y * GROUPS_Y;
                    for gl in 0..GROUPS_Y {
                        let g = g_base + gl;
                        let mut yb = [core::mem::MaybeUninit::<__m512i>::uninit(); 64];
                        transpose_position_bytes(block.as_ptr().add(REGISTER_POSITIONS * g * BLOCK_WORDS), &mut yb);
                        if g + 1 < BITS / REGISTER_POSITIONS {
                            prefetch_lines(
                                block.as_ptr().add(REGISTER_POSITIONS * (g + 1) * BLOCK_WORDS),
                                REGISTER_POSITIONS * BLOCK_WORDS / 8,
                            );
                        }
                        let yb_ref: &[__m512i; 64] = &*yb.as_ptr().cast::<[__m512i; 64]>();
                        for h in 0..halves {
                            let acc = self.accumulate(&yb_ref[GROUP_BYTES * h..][..GROUP_BYTES]);
                            for k in 0..2 {
                                let words = byte_planes_to_words(acc[8 * k..][..8].try_into().unwrap());
                                let dst = rows_y.as_mut_ptr().add(h * 2 * ROW_Y_POS + k * ROW_Y_POS + REGISTER_POSITIONS * gl);
                                for (r, w) in words.iter().enumerate() {
                                    _mm512_storeu_si512(dst.add(8 * r).cast(), *w);
                                }
                            }
                        }
                    }
                }
            }

            /// Idea 093 Part B1 (`LVM6_PACK20_QUINTET`): Compute one `(y, z16)` quintet tile
            /// (`5 lanes × 16 positions = 80` positions, `2.5 KiB` for `halves == 2`) directly into L1d-hot `tile`
            /// (`tile[h * 160 + k * 80 + 16 * x + sub16]`).
            pub fn rows_yz16(&self, block: &[u64], y: usize, z16: usize, tile: &mut [u64], halves: usize) {
                assert!(
                    y < 5
                        && z16 < 4
                        && block.len() >= BITS * BLOCK_WORDS
                        && halves <= 2
                        && tile.len() >= halves * 2 * TILE_Z16_POS
                );
                #[cfg(target_feature = "avx512vbmi")]
                {
                    // SAFETY: AVX-512F/BW/VBMI and GFNI are enabled at compile time; bounds asserted above.
                    unsafe {
                        if halves == 2 {
                            self.rows_yz16_bcast::<2>(block.as_ptr(), y, z16, tile.as_mut_ptr());
                        } else if halves == 1 {
                            self.rows_yz16_bcast::<1>(block.as_ptr(), y, z16, tile.as_mut_ptr());
                        }
                    }
                    return;
                }
                #[cfg(not(target_feature = "avx512vbmi"))]
                {
                    let mut full = [0u64; 2 * 2 * ROW_Y_POS];
                    self.rows_y(block, y, &mut full[..halves * 2 * ROW_Y_POS], halves);
                    for h in 0..halves {
                        for k in 0..2 {
                            for x in 0..5 {
                                let src_off = h * 2 * ROW_Y_POS + k * ROW_Y_POS + 64 * x + 16 * z16;
                                let dst_off = h * 2 * TILE_Z16_POS + k * TILE_Z16_POS + 16 * x;
                                tile[dst_off..dst_off + 16].copy_from_slice(&full[src_off..src_off + 16]);
                            }
                        }
                    }
                }
            }

            /// 16-position shared-matrix VBMI+GFNI kernel: shares every 64B-aligned matrix load across 4 halves
            /// (2 halves × 2 groups of 8 positions) and keeps `mats` pointer opaque to LICM so LLVM never copies
            /// the 4 KiB matrix table onto an unaligned stack frame.
            #[cfg(target_feature = "avx512vbmi")]
            #[inline(never)]
            #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vbmi", enable = "gfni")]
            #[allow(unsafe_op_in_unsafe_fn)]
            unsafe fn rows_shared<const HALVES: usize>(&self, src: *const u64, dst: *mut u64) {
                const fn make_idx_b(b: u8) -> [u8; 64] {
                    let mut out = [0u8; 64];
                    let mut i = 0;
                    while i < 64 {
                        out[i] = ((i & 7) as u8) * 8 + b;
                        i += 1;
                    }
                    out
                }
                const IDX_B_ARR: [[u8; 64]; 8] = [
                    make_idx_b(0), make_idx_b(1), make_idx_b(2), make_idx_b(3),
                    make_idx_b(4), make_idx_b(5), make_idx_b(6), make_idx_b(7),
                ];
                #[inline(always)]
                unsafe fn transpose8_at(p: *const u64) -> [__m512i; 8] {
                    let r0 = _mm512_loadu_si512(p.cast());
                    let r1 = _mm512_loadu_si512(p.add(8).cast());
                    let r2 = _mm512_loadu_si512(p.add(16).cast());
                    let r3 = _mm512_loadu_si512(p.add(24).cast());
                    let r4 = _mm512_loadu_si512(p.add(32).cast());
                    let r5 = _mm512_loadu_si512(p.add(40).cast());
                    let r6 = _mm512_loadu_si512(p.add(48).cast());
                    let r7 = _mm512_loadu_si512(p.add(56).cast());
                    let (a0, a1) = (_mm512_unpacklo_epi64(r0, r1), _mm512_unpackhi_epi64(r0, r1));
                    let (a2, a3) = (_mm512_unpacklo_epi64(r2, r3), _mm512_unpackhi_epi64(r2, r3));
                    let (a4, a5) = (_mm512_unpacklo_epi64(r4, r5), _mm512_unpackhi_epi64(r4, r5));
                    let (a6, a7) = (_mm512_unpacklo_epi64(r6, r7), _mm512_unpackhi_epi64(r6, r7));
                    let b0 = _mm512_shuffle_i64x2::<0x88>(a0, a2);
                    let b1 = _mm512_shuffle_i64x2::<0x88>(a1, a3);
                    let b2 = _mm512_shuffle_i64x2::<0xDD>(a0, a2);
                    let b3 = _mm512_shuffle_i64x2::<0xDD>(a1, a3);
                    let b4 = _mm512_shuffle_i64x2::<0x88>(a4, a6);
                    let b5 = _mm512_shuffle_i64x2::<0x88>(a5, a7);
                    let b6 = _mm512_shuffle_i64x2::<0xDD>(a4, a6);
                    let b7 = _mm512_shuffle_i64x2::<0xDD>(a5, a7);
                    [
                        _mm512_shuffle_i64x2::<0x88>(b0, b4),
                        _mm512_shuffle_i64x2::<0x88>(b1, b5),
                        _mm512_shuffle_i64x2::<0x88>(b2, b6),
                        _mm512_shuffle_i64x2::<0x88>(b3, b7),
                        _mm512_shuffle_i64x2::<0xDD>(b0, b4),
                        _mm512_shuffle_i64x2::<0xDD>(b1, b5),
                        _mm512_shuffle_i64x2::<0xDD>(b2, b6),
                        _mm512_shuffle_i64x2::<0xDD>(b3, b7),
                    ]
                }
                let idx_b: [__m512i; 8] = std::array::from_fn(|b| _mm512_loadu_si512(IDX_B_ARR[b].as_ptr().cast()));
                let idx_t = _mm512_loadu_si512(IDX_T_ARR.as_ptr().cast());
                const _: () = assert!(BITS.is_multiple_of(16));
                for g in 0..(BITS / 16) {
                    let pa = src.add(g * 16 * BLOCK_WORDS);
                    let pb = pa.add(8 * BLOCK_WORDS);
                    if g + 4 < BITS / 16 {
                        let pf = src.add((g + 4) * 16 * BLOCK_WORDS);
                        for l in 0..16 {
                            _mm_prefetch::<_MM_HINT_T0>(pf.add(8 * l).cast::<i8>());
                        }
                    }
                    let wa = transpose8_at(pa);
                    let wb = transpose8_at(pb);
                    // Opaque pointer inside `g` prevents LLVM LICM from copying all 64 matrix ZMMs onto stack.
                    let mats = core::hint::black_box(self.packed.0.as_ptr());
                    let mut lo0a = _mm512_setzero_si512();
                    let mut hi0a = _mm512_setzero_si512();
                    let mut lo1a = _mm512_setzero_si512();
                    let mut hi1a = _mm512_setzero_si512();
                    let mut lo0b = _mm512_setzero_si512();
                    let mut hi0b = _mm512_setzero_si512();
                    let mut lo1b = _mm512_setzero_si512();
                    let mut hi1b = _mm512_setzero_si512();
                    for q in 0..4 {
                        let wq0a = wa[q];
                        let wq0b = wb[q];
                        let wq1a = if HALVES == 2 { wa[4 + q] } else { _mm512_setzero_si512() };
                        let wq1b = if HALVES == 2 { wb[4 + q] } else { _mm512_setzero_si512() };
                        for bp in 0..4 {
                            let b_e = 2 * bp;
                            let b_o = b_e + 1;
                            let t_e = 8 * q + b_e;
                            let t_o = 8 * q + b_o;
                            let mle = _mm512_load_si512((*mats.add(t_e))[0].as_ptr().cast());
                            let mhe = _mm512_load_si512((*mats.add(t_e))[1].as_ptr().cast());
                            let mlo = _mm512_load_si512((*mats.add(t_o))[0].as_ptr().cast());
                            let mho = _mm512_load_si512((*mats.add(t_o))[1].as_ptr().cast());
                            let x0ea = _mm512_permutexvar_epi8(idx_b[b_e], wq0a);
                            let x0oa = _mm512_permutexvar_epi8(idx_b[b_o], wq0a);
                            lo0a = _mm512_ternarylogic_epi64::<0x96>(
                                lo0a,
                                _mm512_gf2p8affine_epi64_epi8::<0>(x0ea, mle),
                                _mm512_gf2p8affine_epi64_epi8::<0>(x0oa, mlo),
                            );
                            hi0a = _mm512_ternarylogic_epi64::<0x96>(
                                hi0a,
                                _mm512_gf2p8affine_epi64_epi8::<0>(x0ea, mhe),
                                _mm512_gf2p8affine_epi64_epi8::<0>(x0oa, mho),
                            );
                            let x0eb = _mm512_permutexvar_epi8(idx_b[b_e], wq0b);
                            let x0ob = _mm512_permutexvar_epi8(idx_b[b_o], wq0b);
                            lo0b = _mm512_ternarylogic_epi64::<0x96>(
                                lo0b,
                                _mm512_gf2p8affine_epi64_epi8::<0>(x0eb, mle),
                                _mm512_gf2p8affine_epi64_epi8::<0>(x0ob, mlo),
                            );
                            hi0b = _mm512_ternarylogic_epi64::<0x96>(
                                hi0b,
                                _mm512_gf2p8affine_epi64_epi8::<0>(x0eb, mhe),
                                _mm512_gf2p8affine_epi64_epi8::<0>(x0ob, mho),
                            );
                            if HALVES == 2 {
                                let x1ea = _mm512_permutexvar_epi8(idx_b[b_e], wq1a);
                                let x1oa = _mm512_permutexvar_epi8(idx_b[b_o], wq1a);
                                lo1a = _mm512_ternarylogic_epi64::<0x96>(
                                    lo1a,
                                    _mm512_gf2p8affine_epi64_epi8::<0>(x1ea, mle),
                                    _mm512_gf2p8affine_epi64_epi8::<0>(x1oa, mlo),
                                );
                                hi1a = _mm512_ternarylogic_epi64::<0x96>(
                                    hi1a,
                                    _mm512_gf2p8affine_epi64_epi8::<0>(x1ea, mhe),
                                    _mm512_gf2p8affine_epi64_epi8::<0>(x1oa, mho),
                                );
                                let x1eb = _mm512_permutexvar_epi8(idx_b[b_e], wq1b);
                                let x1ob = _mm512_permutexvar_epi8(idx_b[b_o], wq1b);
                                lo1b = _mm512_ternarylogic_epi64::<0x96>(
                                    lo1b,
                                    _mm512_gf2p8affine_epi64_epi8::<0>(x1eb, mle),
                                    _mm512_gf2p8affine_epi64_epi8::<0>(x1ob, mlo),
                                );
                                hi1b = _mm512_ternarylogic_epi64::<0x96>(
                                    hi1b,
                                    _mm512_gf2p8affine_epi64_epi8::<0>(x1eb, mhe),
                                    _mm512_gf2p8affine_epi64_epi8::<0>(x1ob, mho),
                                );
                            }
                        }
                    }
                    let off = 16 * g;
                    _mm512_storeu_si512(dst.add(off).cast(), _mm512_permutexvar_epi8(idx_t, lo0a));
                    _mm512_storeu_si512(dst.add(off + 8).cast(), _mm512_permutexvar_epi8(idx_t, lo0b));
                    _mm512_storeu_si512(dst.add(BITS + off).cast(), _mm512_permutexvar_epi8(idx_t, hi0a));
                    _mm512_storeu_si512(dst.add(BITS + off + 8).cast(), _mm512_permutexvar_epi8(idx_t, hi0b));
                    if HALVES == 2 {
                        _mm512_storeu_si512(dst.add(2 * BITS + off).cast(), _mm512_permutexvar_epi8(idx_t, lo1a));
                        _mm512_storeu_si512(dst.add(2 * BITS + off + 8).cast(), _mm512_permutexvar_epi8(idx_t, lo1b));
                        _mm512_storeu_si512(dst.add(3 * BITS + off).cast(), _mm512_permutexvar_epi8(idx_t, hi1a));
                        _mm512_storeu_si512(dst.add(3 * BITS + off + 8).cast(), _mm512_permutexvar_epi8(idx_t, hi1b));
                    }
                }
            }

            /// Idea 086 Part B (`LVM6_PACK14_ROWMAPS=1`): 16-position shared-matrix GFNI kernel using
            /// 24-op in-lane `8x8` byte transpose + L1 `vpbroadcastq`, eliminating all 128 inner-loop
            /// cross-lane `vpermb` instructions and freeing 8 pinned `idx_b` ZMM registers.
            #[cfg(target_feature = "avx512vbmi")]
            #[inline(never)]
            #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vbmi", enable = "gfni")]
            #[allow(unsafe_op_in_unsafe_fn)]
            unsafe fn rows_shared_bcast<const HALVES: usize>(&self, src: *const u64, dst: *mut u64) {
                let idx_t = _mm512_loadu_si512(IDX_T_ARR.as_ptr().cast());
                let mut buf = core::mem::MaybeUninit::<TransposedPair>::uninit();
                const _: () = assert!(BITS.is_multiple_of(16));
                for g in 0..(BITS / 16) {
                    let pa = src.add(g * 16 * BLOCK_WORDS);
                    let pb = pa.add(8 * BLOCK_WORDS);
                    if g + 4 < BITS / 16 {
                        let pf = src.add((g + 4) * 16 * BLOCK_WORDS);
                        for l in 0..16 {
                            _mm_prefetch::<_MM_HINT_T0>(pf.add(8 * l).cast::<i8>());
                        }
                    }
                    let pair_mut = buf.as_mut_ptr();
                    transpose8_inlane_to_buf(pa, core::ptr::addr_of_mut!((*pair_mut).a));
                    transpose8_inlane_to_buf(pb, core::ptr::addr_of_mut!((*pair_mut).b));
                    // Opaque pointers keep `buf` cleanly in L1 stack for `vpbroadcastq [reg+off]`
                    // and prevent LICM from copying the 4 KiB matrix table onto the stack.
                    let buf_p: *const TransposedPair = core::hint::black_box(buf.as_ptr());
                    let mats = core::hint::black_box(self.packed.0.as_ptr());
                    let mut lo0a = _mm512_setzero_si512();
                    let mut hi0a = _mm512_setzero_si512();
                    let mut lo1a = _mm512_setzero_si512();
                    let mut hi1a = _mm512_setzero_si512();
                    let mut lo0b = _mm512_setzero_si512();
                    let mut hi0b = _mm512_setzero_si512();
                    let mut lo1b = _mm512_setzero_si512();
                    let mut hi1b = _mm512_setzero_si512();
                    for grp in 0..2 {
                        for k in 0..8 {
                            let t_e = 16 * grp + 2 * k;
                            let t_o = t_e + 1;
                            let mle = _mm512_load_si512((*mats.add(t_e))[0].as_ptr().cast());
                            let mhe = _mm512_load_si512((*mats.add(t_e))[1].as_ptr().cast());
                            let mlo = _mm512_load_si512((*mats.add(t_o))[0].as_ptr().cast());
                            let mho = _mm512_load_si512((*mats.add(t_o))[1].as_ptr().cast());
                            let x0ea = _mm512_set1_epi64((*buf_p).a[k][2 * grp] as i64);
                            let x0oa = _mm512_set1_epi64((*buf_p).a[k][2 * grp + 1] as i64);
                            lo0a = _mm512_ternarylogic_epi64::<0x96>(
                                lo0a,
                                _mm512_gf2p8affine_epi64_epi8::<0>(x0ea, mle),
                                _mm512_gf2p8affine_epi64_epi8::<0>(x0oa, mlo),
                            );
                            hi0a = _mm512_ternarylogic_epi64::<0x96>(
                                hi0a,
                                _mm512_gf2p8affine_epi64_epi8::<0>(x0ea, mhe),
                                _mm512_gf2p8affine_epi64_epi8::<0>(x0oa, mho),
                            );
                            let x0eb = _mm512_set1_epi64((*buf_p).b[k][2 * grp] as i64);
                            let x0ob = _mm512_set1_epi64((*buf_p).b[k][2 * grp + 1] as i64);
                            lo0b = _mm512_ternarylogic_epi64::<0x96>(
                                lo0b,
                                _mm512_gf2p8affine_epi64_epi8::<0>(x0eb, mle),
                                _mm512_gf2p8affine_epi64_epi8::<0>(x0ob, mlo),
                            );
                            hi0b = _mm512_ternarylogic_epi64::<0x96>(
                                hi0b,
                                _mm512_gf2p8affine_epi64_epi8::<0>(x0eb, mhe),
                                _mm512_gf2p8affine_epi64_epi8::<0>(x0ob, mho),
                            );
                            if HALVES == 2 {
                                let x1ea = _mm512_set1_epi64((*buf_p).a[k][4 + 2 * grp] as i64);
                                let x1oa = _mm512_set1_epi64((*buf_p).a[k][4 + 2 * grp + 1] as i64);
                                lo1a = _mm512_ternarylogic_epi64::<0x96>(
                                    lo1a,
                                    _mm512_gf2p8affine_epi64_epi8::<0>(x1ea, mle),
                                    _mm512_gf2p8affine_epi64_epi8::<0>(x1oa, mlo),
                                );
                                hi1a = _mm512_ternarylogic_epi64::<0x96>(
                                    hi1a,
                                    _mm512_gf2p8affine_epi64_epi8::<0>(x1ea, mhe),
                                    _mm512_gf2p8affine_epi64_epi8::<0>(x1oa, mho),
                                );
                                let x1eb = _mm512_set1_epi64((*buf_p).b[k][4 + 2 * grp] as i64);
                                let x1ob = _mm512_set1_epi64((*buf_p).b[k][4 + 2 * grp + 1] as i64);
                                lo1b = _mm512_ternarylogic_epi64::<0x96>(
                                    lo1b,
                                    _mm512_gf2p8affine_epi64_epi8::<0>(x1eb, mle),
                                    _mm512_gf2p8affine_epi64_epi8::<0>(x1ob, mlo),
                                );
                                hi1b = _mm512_ternarylogic_epi64::<0x96>(
                                    hi1b,
                                    _mm512_gf2p8affine_epi64_epi8::<0>(x1eb, mhe),
                                    _mm512_gf2p8affine_epi64_epi8::<0>(x1ob, mho),
                                );
                            }
                        }
                    }
                    let off = 16 * g;
                    _mm512_storeu_si512(dst.add(off).cast(), _mm512_permutexvar_epi8(idx_t, lo0a));
                    _mm512_storeu_si512(dst.add(off + 8).cast(), _mm512_permutexvar_epi8(idx_t, lo0b));
                    _mm512_storeu_si512(dst.add(BITS + off).cast(), _mm512_permutexvar_epi8(idx_t, hi0a));
                    _mm512_storeu_si512(dst.add(BITS + off + 8).cast(), _mm512_permutexvar_epi8(idx_t, hi0b));
                    if HALVES == 2 {
                        _mm512_storeu_si512(dst.add(2 * BITS + off).cast(), _mm512_permutexvar_epi8(idx_t, lo1a));
                        _mm512_storeu_si512(dst.add(2 * BITS + off + 8).cast(), _mm512_permutexvar_epi8(idx_t, lo1b));
                        _mm512_storeu_si512(dst.add(3 * BITS + off).cast(), _mm512_permutexvar_epi8(idx_t, hi1a));
                        _mm512_storeu_si512(dst.add(3 * BITS + off + 8).cast(), _mm512_permutexvar_epi8(idx_t, hi1b));
                    }
                }
            }

            /// Idea 092 Part A1: `y`-row restricted zero-`vpermb` GFNI kernel (`20` groups of 16 positions = `320`
            /// positions -> `10.0 KiB` for `HALVES = 2`, 100% L1d-resident for 4-row `DARBOUX-V2` fused encoding).
            #[cfg(target_feature = "avx512vbmi")]
            #[inline(never)]
            #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vbmi", enable = "gfni")]
            #[allow(unsafe_op_in_unsafe_fn)]
            unsafe fn rows_y_bcast<const HALVES: usize>(&self, src: *const u64, y: usize, dst: *mut u64) {
                let idx_t = _mm512_loadu_si512(IDX_T_ARR.as_ptr().cast());
                let mut buf = core::mem::MaybeUninit::<TransposedPair>::uninit();
                const GROUPS_Y: usize = ROW_Y_POS / 16;
                let g_base = y * GROUPS_Y;
                for gl in 0..GROUPS_Y {
                    let g = g_base + gl;
                    let pa = src.add(g * 16 * BLOCK_WORDS);
                    let pb = pa.add(8 * BLOCK_WORDS);
                    if g + 4 < BITS / 16 {
                        let pf = src.add((g + 4) * 16 * BLOCK_WORDS);
                        for l in 0..16 {
                            _mm_prefetch::<_MM_HINT_T0>(pf.add(8 * l).cast::<i8>());
                        }
                    }
                    let pair_mut = buf.as_mut_ptr();
                    transpose8_inlane_to_buf(pa, core::ptr::addr_of_mut!((*pair_mut).a));
                    transpose8_inlane_to_buf(pb, core::ptr::addr_of_mut!((*pair_mut).b));
                    let buf_p: *const TransposedPair = core::hint::black_box(buf.as_ptr());
                    let mats = core::hint::black_box(self.packed.0.as_ptr());
                    let mut lo0a = _mm512_setzero_si512();
                    let mut hi0a = _mm512_setzero_si512();
                    let mut lo1a = _mm512_setzero_si512();
                    let mut hi1a = _mm512_setzero_si512();
                    let mut lo0b = _mm512_setzero_si512();
                    let mut hi0b = _mm512_setzero_si512();
                    let mut lo1b = _mm512_setzero_si512();
                    let mut hi1b = _mm512_setzero_si512();
                    for grp in 0..2 {
                        for k in 0..8 {
                            let t_e = 16 * grp + 2 * k;
                            let t_o = t_e + 1;
                            let mle = _mm512_load_si512((*mats.add(t_e))[0].as_ptr().cast());
                            let mhe = _mm512_load_si512((*mats.add(t_e))[1].as_ptr().cast());
                            let mlo = _mm512_load_si512((*mats.add(t_o))[0].as_ptr().cast());
                            let mho = _mm512_load_si512((*mats.add(t_o))[1].as_ptr().cast());
                            let x0ea = _mm512_set1_epi64((*buf_p).a[k][2 * grp] as i64);
                            let x0oa = _mm512_set1_epi64((*buf_p).a[k][2 * grp + 1] as i64);
                            lo0a = _mm512_ternarylogic_epi64::<0x96>(
                                lo0a,
                                _mm512_gf2p8affine_epi64_epi8::<0>(x0ea, mle),
                                _mm512_gf2p8affine_epi64_epi8::<0>(x0oa, mlo),
                            );
                            hi0a = _mm512_ternarylogic_epi64::<0x96>(
                                hi0a,
                                _mm512_gf2p8affine_epi64_epi8::<0>(x0ea, mhe),
                                _mm512_gf2p8affine_epi64_epi8::<0>(x0oa, mho),
                            );
                            let x0eb = _mm512_set1_epi64((*buf_p).b[k][2 * grp] as i64);
                            let x0ob = _mm512_set1_epi64((*buf_p).b[k][2 * grp + 1] as i64);
                            lo0b = _mm512_ternarylogic_epi64::<0x96>(
                                lo0b,
                                _mm512_gf2p8affine_epi64_epi8::<0>(x0eb, mle),
                                _mm512_gf2p8affine_epi64_epi8::<0>(x0ob, mlo),
                            );
                            hi0b = _mm512_ternarylogic_epi64::<0x96>(
                                hi0b,
                                _mm512_gf2p8affine_epi64_epi8::<0>(x0eb, mhe),
                                _mm512_gf2p8affine_epi64_epi8::<0>(x0ob, mho),
                            );
                            if HALVES == 2 {
                                let x1ea = _mm512_set1_epi64((*buf_p).a[k][4 + 2 * grp] as i64);
                                let x1oa = _mm512_set1_epi64((*buf_p).a[k][4 + 2 * grp + 1] as i64);
                                lo1a = _mm512_ternarylogic_epi64::<0x96>(
                                    lo1a,
                                    _mm512_gf2p8affine_epi64_epi8::<0>(x1ea, mle),
                                    _mm512_gf2p8affine_epi64_epi8::<0>(x1oa, mlo),
                                );
                                hi1a = _mm512_ternarylogic_epi64::<0x96>(
                                    hi1a,
                                    _mm512_gf2p8affine_epi64_epi8::<0>(x1ea, mhe),
                                    _mm512_gf2p8affine_epi64_epi8::<0>(x1oa, mho),
                                );
                                let x1eb = _mm512_set1_epi64((*buf_p).b[k][4 + 2 * grp] as i64);
                                let x1ob = _mm512_set1_epi64((*buf_p).b[k][4 + 2 * grp + 1] as i64);
                                lo1b = _mm512_ternarylogic_epi64::<0x96>(
                                    lo1b,
                                    _mm512_gf2p8affine_epi64_epi8::<0>(x1eb, mle),
                                    _mm512_gf2p8affine_epi64_epi8::<0>(x1ob, mlo),
                                );
                                hi1b = _mm512_ternarylogic_epi64::<0x96>(
                                    hi1b,
                                    _mm512_gf2p8affine_epi64_epi8::<0>(x1eb, mhe),
                                    _mm512_gf2p8affine_epi64_epi8::<0>(x1ob, mho),
                                );
                            }
                        }
                    }
                    let off = 16 * gl;
                    _mm512_storeu_si512(dst.add(off).cast(), _mm512_permutexvar_epi8(idx_t, lo0a));
                    _mm512_storeu_si512(dst.add(off + 8).cast(), _mm512_permutexvar_epi8(idx_t, lo0b));
                    _mm512_storeu_si512(dst.add(ROW_Y_POS + off).cast(), _mm512_permutexvar_epi8(idx_t, hi0a));
                    _mm512_storeu_si512(dst.add(ROW_Y_POS + off + 8).cast(), _mm512_permutexvar_epi8(idx_t, hi0b));
                    if HALVES == 2 {
                        _mm512_storeu_si512(dst.add(2 * ROW_Y_POS + off).cast(), _mm512_permutexvar_epi8(idx_t, lo1a));
                        _mm512_storeu_si512(dst.add(2 * ROW_Y_POS + off + 8).cast(), _mm512_permutexvar_epi8(idx_t, lo1b));
                        _mm512_storeu_si512(dst.add(3 * ROW_Y_POS + off).cast(), _mm512_permutexvar_epi8(idx_t, hi1a));
                        _mm512_storeu_si512(dst.add(3 * ROW_Y_POS + off + 8).cast(), _mm512_permutexvar_epi8(idx_t, hi1b));
                    }
                }
            }

            /// Idea 093 Part B1 (`LVM6_PACK20_QUINTET`): 0-`vpermb` broadcast kernel for one `(y, z16)` quintet
            /// tile (`5 lanes × 16 positions = 80` positions, `2.5 KiB` stack/L1d footprint for `HALVES = 2`).
            #[cfg(target_feature = "avx512vbmi")]
            #[inline(never)]
            #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vbmi", enable = "gfni")]
            #[allow(unsafe_op_in_unsafe_fn)]
            unsafe fn rows_yz16_bcast<const HALVES: usize>(
                &self,
                src: *const u64,
                y: usize,
                z16: usize,
                dst: *mut u64,
            ) {
                let idx_t = _mm512_loadu_si512(IDX_T_ARR.as_ptr().cast());
                let mut buf = core::mem::MaybeUninit::<TransposedPair>::uninit();
                let y_base = 20 * y + z16;
                for x in 0..5 {
                    let g = y_base + 4 * x;
                    let pa = src.add(g * 16 * BLOCK_WORDS);
                    let pb = pa.add(8 * BLOCK_WORDS);
                    if x + 1 < 5 {
                        let pf = src.add((g + 4) * 16 * BLOCK_WORDS);
                        for l in 0..16 {
                            _mm_prefetch::<_MM_HINT_T0>(pf.add(8 * l).cast::<i8>());
                        }
                    }
                    let pair_mut = buf.as_mut_ptr();
                    transpose8_inlane_to_buf(pa, core::ptr::addr_of_mut!((*pair_mut).a));
                    transpose8_inlane_to_buf(pb, core::ptr::addr_of_mut!((*pair_mut).b));
                    let buf_p: *const TransposedPair = core::hint::black_box(buf.as_ptr());
                    let mats = core::hint::black_box(self.packed.0.as_ptr());
                    let mut lo0a = _mm512_setzero_si512();
                    let mut hi0a = _mm512_setzero_si512();
                    let mut lo1a = _mm512_setzero_si512();
                    let mut hi1a = _mm512_setzero_si512();
                    let mut lo0b = _mm512_setzero_si512();
                    let mut hi0b = _mm512_setzero_si512();
                    let mut lo1b = _mm512_setzero_si512();
                    let mut hi1b = _mm512_setzero_si512();
                    for grp in 0..2 {
                        for k in 0..8 {
                            let t_e = 16 * grp + 2 * k;
                            let t_o = t_e + 1;
                            let mle = _mm512_load_si512((*mats.add(t_e))[0].as_ptr().cast());
                            let mhe = _mm512_load_si512((*mats.add(t_e))[1].as_ptr().cast());
                            let mlo = _mm512_load_si512((*mats.add(t_o))[0].as_ptr().cast());
                            let mho = _mm512_load_si512((*mats.add(t_o))[1].as_ptr().cast());
                            let x0ea = _mm512_set1_epi64((*buf_p).a[k][2 * grp] as i64);
                            let x0oa = _mm512_set1_epi64((*buf_p).a[k][2 * grp + 1] as i64);
                            lo0a = _mm512_ternarylogic_epi64::<0x96>(
                                lo0a,
                                _mm512_gf2p8affine_epi64_epi8::<0>(x0ea, mle),
                                _mm512_gf2p8affine_epi64_epi8::<0>(x0oa, mlo),
                            );
                            hi0a = _mm512_ternarylogic_epi64::<0x96>(
                                hi0a,
                                _mm512_gf2p8affine_epi64_epi8::<0>(x0ea, mhe),
                                _mm512_gf2p8affine_epi64_epi8::<0>(x0oa, mho),
                            );
                            let x0eb = _mm512_set1_epi64((*buf_p).b[k][2 * grp] as i64);
                            let x0ob = _mm512_set1_epi64((*buf_p).b[k][2 * grp + 1] as i64);
                            lo0b = _mm512_ternarylogic_epi64::<0x96>(
                                lo0b,
                                _mm512_gf2p8affine_epi64_epi8::<0>(x0eb, mle),
                                _mm512_gf2p8affine_epi64_epi8::<0>(x0ob, mlo),
                            );
                            hi0b = _mm512_ternarylogic_epi64::<0x96>(
                                hi0b,
                                _mm512_gf2p8affine_epi64_epi8::<0>(x0eb, mhe),
                                _mm512_gf2p8affine_epi64_epi8::<0>(x0ob, mho),
                            );
                            if HALVES == 2 {
                                let x1ea = _mm512_set1_epi64((*buf_p).a[k][4 + 2 * grp] as i64);
                                let x1oa = _mm512_set1_epi64((*buf_p).a[k][4 + 2 * grp + 1] as i64);
                                lo1a = _mm512_ternarylogic_epi64::<0x96>(
                                    lo1a,
                                    _mm512_gf2p8affine_epi64_epi8::<0>(x1ea, mle),
                                    _mm512_gf2p8affine_epi64_epi8::<0>(x1oa, mlo),
                                );
                                hi1a = _mm512_ternarylogic_epi64::<0x96>(
                                    hi1a,
                                    _mm512_gf2p8affine_epi64_epi8::<0>(x1ea, mhe),
                                    _mm512_gf2p8affine_epi64_epi8::<0>(x1oa, mho),
                                );
                                let x1eb = _mm512_set1_epi64((*buf_p).b[k][4 + 2 * grp] as i64);
                                let x1ob = _mm512_set1_epi64((*buf_p).b[k][4 + 2 * grp + 1] as i64);
                                lo1b = _mm512_ternarylogic_epi64::<0x96>(
                                    lo1b,
                                    _mm512_gf2p8affine_epi64_epi8::<0>(x1eb, mle),
                                    _mm512_gf2p8affine_epi64_epi8::<0>(x1ob, mlo),
                                );
                                hi1b = _mm512_ternarylogic_epi64::<0x96>(
                                    hi1b,
                                    _mm512_gf2p8affine_epi64_epi8::<0>(x1eb, mhe),
                                    _mm512_gf2p8affine_epi64_epi8::<0>(x1ob, mho),
                                );
                            }
                        }
                    }
                    let off = 16 * x;
                    _mm512_storeu_si512(dst.add(off).cast(), _mm512_permutexvar_epi8(idx_t, lo0a));
                    _mm512_storeu_si512(dst.add(off + 8).cast(), _mm512_permutexvar_epi8(idx_t, lo0b));
                    _mm512_storeu_si512(dst.add(TILE_Z16_POS + off).cast(), _mm512_permutexvar_epi8(idx_t, hi0a));
                    _mm512_storeu_si512(dst.add(TILE_Z16_POS + off + 8).cast(), _mm512_permutexvar_epi8(idx_t, hi0b));
                    if HALVES == 2 {
                        _mm512_storeu_si512(
                            dst.add(2 * TILE_Z16_POS + off).cast(),
                            _mm512_permutexvar_epi8(idx_t, lo1a),
                        );
                        _mm512_storeu_si512(
                            dst.add(2 * TILE_Z16_POS + off + 8).cast(),
                            _mm512_permutexvar_epi8(idx_t, lo1b),
                        );
                        _mm512_storeu_si512(
                            dst.add(3 * TILE_Z16_POS + off).cast(),
                            _mm512_permutexvar_epi8(idx_t, hi1a),
                        );
                        _mm512_storeu_si512(
                            dst.add(3 * TILE_Z16_POS + off + 8).cast(),
                            _mm512_permutexvar_epi8(idx_t, hi1b),
                        );
                    }
                }
            }

            /// `y`-row restricted legacy VBMI kernel (`LVM6_PACK14_ROWMAPS=0` + `LVM6_DARBOUX_V2=1` orthogonal ABBA).
            #[cfg(target_feature = "avx512vbmi")]
            #[inline(never)]
            #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vbmi", enable = "gfni")]
            #[allow(unsafe_op_in_unsafe_fn)]
            unsafe fn rows_y_shared<const HALVES: usize>(&self, src: *const u64, y: usize, dst: *mut u64) {
                const fn make_idx_b(b: u8) -> [u8; 64] {
                    let mut out = [0u8; 64];
                    let mut i = 0;
                    while i < 64 {
                        out[i] = ((i & 7) as u8) * 8 + b;
                        i += 1;
                    }
                    out
                }
                const IDX_B_ARR: [[u8; 64]; 8] = [
                    make_idx_b(0), make_idx_b(1), make_idx_b(2), make_idx_b(3),
                    make_idx_b(4), make_idx_b(5), make_idx_b(6), make_idx_b(7),
                ];
                #[inline(always)]
                unsafe fn transpose8_at(p: *const u64) -> [__m512i; 8] {
                    let r0 = _mm512_loadu_si512(p.cast());
                    let r1 = _mm512_loadu_si512(p.add(8).cast());
                    let r2 = _mm512_loadu_si512(p.add(16).cast());
                    let r3 = _mm512_loadu_si512(p.add(24).cast());
                    let r4 = _mm512_loadu_si512(p.add(32).cast());
                    let r5 = _mm512_loadu_si512(p.add(40).cast());
                    let r6 = _mm512_loadu_si512(p.add(48).cast());
                    let r7 = _mm512_loadu_si512(p.add(56).cast());
                    let (a0, a1) = (_mm512_unpacklo_epi64(r0, r1), _mm512_unpackhi_epi64(r0, r1));
                    let (a2, a3) = (_mm512_unpacklo_epi64(r2, r3), _mm512_unpackhi_epi64(r2, r3));
                    let (a4, a5) = (_mm512_unpacklo_epi64(r4, r5), _mm512_unpackhi_epi64(r4, r5));
                    let (a6, a7) = (_mm512_unpacklo_epi64(r6, r7), _mm512_unpackhi_epi64(r6, r7));
                    let b0 = _mm512_shuffle_i64x2::<0x88>(a0, a2);
                    let b1 = _mm512_shuffle_i64x2::<0x88>(a1, a3);
                    let b2 = _mm512_shuffle_i64x2::<0xDD>(a0, a2);
                    let b3 = _mm512_shuffle_i64x2::<0xDD>(a1, a3);
                    let b4 = _mm512_shuffle_i64x2::<0x88>(a4, a6);
                    let b5 = _mm512_shuffle_i64x2::<0x88>(a5, a7);
                    let b6 = _mm512_shuffle_i64x2::<0xDD>(a4, a6);
                    let b7 = _mm512_shuffle_i64x2::<0xDD>(a5, a7);
                    [
                        _mm512_shuffle_i64x2::<0x88>(b0, b4),
                        _mm512_shuffle_i64x2::<0x88>(b1, b5),
                        _mm512_shuffle_i64x2::<0x88>(b2, b6),
                        _mm512_shuffle_i64x2::<0x88>(b3, b7),
                        _mm512_shuffle_i64x2::<0xDD>(b0, b4),
                        _mm512_shuffle_i64x2::<0xDD>(b1, b5),
                        _mm512_shuffle_i64x2::<0xDD>(b2, b6),
                        _mm512_shuffle_i64x2::<0xDD>(b3, b7),
                    ]
                }
                let idx_b: [__m512i; 8] = std::array::from_fn(|b| _mm512_loadu_si512(IDX_B_ARR[b].as_ptr().cast()));
                let idx_t = _mm512_loadu_si512(IDX_T_ARR.as_ptr().cast());
                const GROUPS_Y: usize = ROW_Y_POS / 16;
                let g_base = y * GROUPS_Y;
                for gl in 0..GROUPS_Y {
                    let g = g_base + gl;
                    let pa = src.add(g * 16 * BLOCK_WORDS);
                    let pb = pa.add(8 * BLOCK_WORDS);
                    let wa = transpose8_at(pa);
                    let wb = transpose8_at(pb);
                    let mats = core::hint::black_box(self.packed.0.as_ptr());
                    let mut lo0a = _mm512_setzero_si512();
                    let mut hi0a = _mm512_setzero_si512();
                    let mut lo1a = _mm512_setzero_si512();
                    let mut hi1a = _mm512_setzero_si512();
                    let mut lo0b = _mm512_setzero_si512();
                    let mut hi0b = _mm512_setzero_si512();
                    let mut lo1b = _mm512_setzero_si512();
                    let mut hi1b = _mm512_setzero_si512();
                    for q in 0..4 {
                        let wq0a = wa[q];
                        let wq0b = wb[q];
                        let wq1a = if HALVES == 2 { wa[4 + q] } else { _mm512_setzero_si512() };
                        let wq1b = if HALVES == 2 { wb[4 + q] } else { _mm512_setzero_si512() };
                        for bp in 0..4 {
                            let b_e = 2 * bp;
                            let b_o = b_e + 1;
                            let t_e = 8 * q + b_e;
                            let t_o = 8 * q + b_o;
                            let mle = _mm512_load_si512((*mats.add(t_e))[0].as_ptr().cast());
                            let mhe = _mm512_load_si512((*mats.add(t_e))[1].as_ptr().cast());
                            let mlo = _mm512_load_si512((*mats.add(t_o))[0].as_ptr().cast());
                            let mho = _mm512_load_si512((*mats.add(t_o))[1].as_ptr().cast());
                            let x0ea = _mm512_permutexvar_epi8(idx_b[b_e], wq0a);
                            let x0oa = _mm512_permutexvar_epi8(idx_b[b_o], wq0a);
                            lo0a = _mm512_ternarylogic_epi64::<0x96>(
                                lo0a,
                                _mm512_gf2p8affine_epi64_epi8::<0>(x0ea, mle),
                                _mm512_gf2p8affine_epi64_epi8::<0>(x0oa, mlo),
                            );
                            hi0a = _mm512_ternarylogic_epi64::<0x96>(
                                hi0a,
                                _mm512_gf2p8affine_epi64_epi8::<0>(x0ea, mhe),
                                _mm512_gf2p8affine_epi64_epi8::<0>(x0oa, mho),
                            );
                            let x0eb = _mm512_permutexvar_epi8(idx_b[b_e], wq0b);
                            let x0ob = _mm512_permutexvar_epi8(idx_b[b_o], wq0b);
                            lo0b = _mm512_ternarylogic_epi64::<0x96>(
                                lo0b,
                                _mm512_gf2p8affine_epi64_epi8::<0>(x0eb, mle),
                                _mm512_gf2p8affine_epi64_epi8::<0>(x0ob, mlo),
                            );
                            hi0b = _mm512_ternarylogic_epi64::<0x96>(
                                hi0b,
                                _mm512_gf2p8affine_epi64_epi8::<0>(x0eb, mhe),
                                _mm512_gf2p8affine_epi64_epi8::<0>(x0ob, mho),
                            );
                            if HALVES == 2 {
                                let x1ea = _mm512_permutexvar_epi8(idx_b[b_e], wq1a);
                                let x1oa = _mm512_permutexvar_epi8(idx_b[b_o], wq1a);
                                lo1a = _mm512_ternarylogic_epi64::<0x96>(
                                    lo1a,
                                    _mm512_gf2p8affine_epi64_epi8::<0>(x1ea, mle),
                                    _mm512_gf2p8affine_epi64_epi8::<0>(x1oa, mlo),
                                );
                                hi1a = _mm512_ternarylogic_epi64::<0x96>(
                                    hi1a,
                                    _mm512_gf2p8affine_epi64_epi8::<0>(x1ea, mhe),
                                    _mm512_gf2p8affine_epi64_epi8::<0>(x1oa, mho),
                                );
                                let x1eb = _mm512_permutexvar_epi8(idx_b[b_e], wq1b);
                                let x1ob = _mm512_permutexvar_epi8(idx_b[b_o], wq1b);
                                lo1b = _mm512_ternarylogic_epi64::<0x96>(
                                    lo1b,
                                    _mm512_gf2p8affine_epi64_epi8::<0>(x1eb, mle),
                                    _mm512_gf2p8affine_epi64_epi8::<0>(x1ob, mlo),
                                );
                                hi1b = _mm512_ternarylogic_epi64::<0x96>(
                                    hi1b,
                                    _mm512_gf2p8affine_epi64_epi8::<0>(x1eb, mhe),
                                    _mm512_gf2p8affine_epi64_epi8::<0>(x1ob, mho),
                                );
                            }
                        }
                    }
                    let off = 16 * gl;
                    _mm512_storeu_si512(dst.add(off).cast(), _mm512_permutexvar_epi8(idx_t, lo0a));
                    _mm512_storeu_si512(dst.add(off + 8).cast(), _mm512_permutexvar_epi8(idx_t, lo0b));
                    _mm512_storeu_si512(dst.add(ROW_Y_POS + off).cast(), _mm512_permutexvar_epi8(idx_t, hi0a));
                    _mm512_storeu_si512(dst.add(ROW_Y_POS + off + 8).cast(), _mm512_permutexvar_epi8(idx_t, hi0b));
                    if HALVES == 2 {
                        _mm512_storeu_si512(dst.add(2 * ROW_Y_POS + off).cast(), _mm512_permutexvar_epi8(idx_t, lo1a));
                        _mm512_storeu_si512(dst.add(2 * ROW_Y_POS + off + 8).cast(), _mm512_permutexvar_epi8(idx_t, lo1b));
                        _mm512_storeu_si512(dst.add(3 * ROW_Y_POS + off).cast(), _mm512_permutexvar_epi8(idx_t, hi1a));
                        _mm512_storeu_si512(dst.add(3 * ROW_Y_POS + off + 8).cast(), _mm512_permutexvar_epi8(idx_t, hi1b));
                    }
                }
            }

            /// Output byte `o` of the 64 positions: the sum over input bytes `t` of `matrices[t][o]` applied to `y[t]`.
            #[allow(dead_code)]
            #[inline]
            #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "gfni")]
            fn accumulate(&self, y: &[__m512i]) -> [__m512i; VALUE_BYTES] {
                let mut acc = [_mm512_setzero_si512(); VALUE_BYTES];
                for t in (0..GROUP_BYTES).step_by(2) {
                    let (x0, x1, m0, m1) = (y[t], y[t + 1], &self.matrices[t], &self.matrices[t + 1]);
                    for (o, a) in acc.iter_mut().enumerate() {
                        let g0 = _mm512_gf2p8affine_epi64_epi8::<0>(x0, _mm512_set1_epi64(m0[o] as i64));
                        let g1 = _mm512_gf2p8affine_epi64_epi8::<0>(x1, _mm512_set1_epi64(m1[o] as i64));
                        *a = _mm512_ternarylogic_epi64::<0x96>(*a, g0, g1);
                    }
                }
                acc
            }
        }

        /// 4x4 transpose of 128-bit lanes: `out[l]` lane `g` = `x[g]` lane `l`.
        #[allow(dead_code)]
        #[inline]
        #[target_feature(enable = "avx512f")]
        fn transpose_lanes(x: [__m512i; 4]) -> [__m512i; 4] {
            let t0 = _mm512_shuffle_i64x2::<0b01_00_01_00>(x[0], x[1]);
            let t1 = _mm512_shuffle_i64x2::<0b11_10_11_10>(x[0], x[1]);
            let t2 = _mm512_shuffle_i64x2::<0b01_00_01_00>(x[2], x[3]);
            let t3 = _mm512_shuffle_i64x2::<0b11_10_11_10>(x[2], x[3]);
            [
                _mm512_shuffle_i64x2::<0b10_00_10_00>(t0, t2),
                _mm512_shuffle_i64x2::<0b11_01_11_01>(t0, t2),
                _mm512_shuffle_i64x2::<0b10_00_10_00>(t1, t3),
                _mm512_shuffle_i64x2::<0b11_01_11_01>(t1, t3),
            ]
        }

        /// The 64 bytes of 64 consecutive positions (eight words each, at `p`), transposed: register `b`
        /// byte `n` is byte `b` of position `n`.
        ///
        /// # Safety
        /// `p` is valid for reading 64 positions; AVX-512F/BW.
        #[allow(dead_code)]
        #[inline]
        #[target_feature(enable = "avx512f", enable = "avx512bw")]
        unsafe fn transpose_position_bytes(p: *const u64, out: &mut [core::mem::MaybeUninit<__m512i>; 64]) {
            // `no-zero-y`: no zeroed temporaries (the compiler cleared both 4 KiB arrays with `memset` and copied the
            // result out with `memcpy`, about 317 K times a P17S step)
            let mut yu = [[core::mem::MaybeUninit::<__m512i>::uninit(); 16]; 4];
            for (q, yo) in yu.iter_mut().enumerate() {
                // a register-sized group: loaded and transposed in registers, then stored once
                let mut yq = [_mm512_setzero_si512(); 16];
                for (n, v) in yq.iter_mut().enumerate() {
                    // SAFETY: position `16 q + n` lies inside the caller's 64.
                    *v = unsafe { _mm512_loadu_si512(p.add(BLOCK_WORDS * (16 * q + n)).cast()) };
                }
                // yq[k] lane l byte n = byte 16 l + k of position 16 q + n.
                primitives::bits::transpose_bytes16x16_per_lane512(&mut yq);
                for (o, v) in yo.iter_mut().zip(yq) {
                    o.write(v);
                }
            }
            // SAFETY: every register of `yu` was written above.
            let y = unsafe { &*yu.as_ptr().cast::<[[__m512i; 16]; 4]>() };
            for k in 0..16 {
                // out[16 l + k] lane q = y[q][k] lane l.
                for (l, v) in transpose_lanes([y[0][k], y[1][k], y[2][k], y[3][k]])
                    .into_iter()
                    .enumerate()
                {
                    out[16 * l + k].write(v);
                }
            }
        }

        /// Eight byte planes of 64 positions (plane `b` byte `n` = byte `b` of position `n`) as the
        /// positions' words: register `r` holds positions `8 r .. 8 r + 8`.
        #[allow(dead_code)]
        #[inline]
        #[target_feature(enable = "avx512f", enable = "avx512bw")]
        fn byte_planes_to_words(a: &[__m512i; 8]) -> [__m512i; 8] {
            let w = interleave_planes!(
                a,
                _mm512_unpacklo_epi8,
                _mm512_unpackhi_epi8,
                _mm512_unpacklo_epi16,
                _mm512_unpackhi_epi16,
                _mm512_unpacklo_epi32,
                _mm512_unpackhi_epi32
            );
            let lo = transpose_lanes([w[0], w[1], w[2], w[3]]);
            let hi = transpose_lanes([w[4], w[5], w[6], w[7]]);
            // lo[L] = positions 16 L .. 16 L + 8, hi[L] = 16 L + 8 .. 16 L + 16.
            [lo[0], hi[0], lo[1], hi[1], lo[2], hi[2], lo[3], hi[3]]
        }
    }
    _ => {
        /// Positions per register.
        const REGISTER_POSITIONS: usize = 32;

        cfg_select! {
            target_feature = "gfni" => {
                /// A matrix in every lane, so that the affine product reads it from memory.
                type Matrix = __m256i;

                fn matrix(m: u64) -> Matrix {
                    // SAFETY: AVX is enabled at compile time (module cfg).
                    unsafe { _mm256_set1_epi64x(m as i64) }
                }

                /// An input register as [`product`] reads it.
                type Input = __m256i;

                #[inline(always)]
                fn input(x: __m256i) -> Input {
                    x
                }

                #[inline(always)]
                fn product(x: Input, m: &Matrix) -> __m256i {
                    // SAFETY: GFNI and AVX are enabled at compile time (module cfg); registers only.
                    unsafe { _mm256_gf2p8affine_epi64_epi8::<0>(x, *m) }
                }
            }
            _ => {
                /// A matrix as two `vpshufb` tables: its images of the low nibbles, then of the high ones.
                type Matrix = [u8; 32];

                fn matrix(m: u64) -> Matrix {
                    // Output bit `k` is the parity of the input against matrix byte `7 - k`.
                    let image = |x: u8| (0..8).fold(0u8, |r, k| r | (((m >> (8 * (7 - k))) as u8 & x).count_ones() as u8 & 1) << k);
                    std::array::from_fn(|i| image(((i % 16) as u8) << (4 * (i / 16))))
                }

                /// An input register as [`product`] reads it: its low nibbles, then its high ones.
                type Input = [__m256i; 2];

                #[inline(always)]
                fn input(x: __m256i) -> Input {
                    // SAFETY: AVX2 is enabled at compile time (module cfg); registers only.
                    unsafe {
                        let nibble = _mm256_set1_epi8(0x0F);
                        [_mm256_and_si256(x, nibble), _mm256_and_si256(_mm256_srli_epi16::<4>(x), nibble)]
                    }
                }

                #[inline(always)]
                fn product(x: Input, m: &Matrix) -> __m256i {
                    // SAFETY: AVX2 is enabled at compile time (module cfg), and each load reads 16 of the
                    // matrix's bytes.
                    unsafe {
                        let lo = _mm256_broadcastsi128_si256(_mm_loadu_si128(m.as_ptr().cast()));
                        let hi = _mm256_broadcastsi128_si256(_mm_loadu_si128(m.as_ptr().add(16).cast()));
                        _mm256_xor_si256(_mm256_shuffle_epi8(lo, x[0]), _mm256_shuffle_epi8(hi, x[1]))
                    }
                }
            }
        }

        impl RowMaps {
            /// The rows of a block's first `halves` groups: row `h`, word `k` of position `j` at
            /// `rows[h * 2 BITS + k * BITS + j]`.
            pub fn rows(&self, block: &[u64], rows: &mut [u64], halves: usize) {
                self.write_positions(block, BITS, rows, halves);
            }

            pub fn rows_y(&self, block: &[u64], y: usize, rows: &mut [u64], halves: usize) {
                assert!(y < 5);
                self.write_positions(&block[y * ROW_Y_POS * BLOCK_WORDS..], ROW_Y_POS, rows, halves);
            }

            fn write_positions(&self, block: &[u64], width: usize, rows: &mut [u64], halves: usize) {
                assert!(block.len() >= width * BLOCK_WORDS && halves <= 2 && rows.len() >= halves * 2 * width);
                // SAFETY: both supported widths are multiples of 64. Each half
                // reads 32 bytes per position and writes one complete field word pair.
                unsafe {
                    let mut y = [_mm256_setzero_si256(); GROUP_BYTES];
                    #[cfg(all(target_feature = "avx512bw", not(target_feature = "gfni")))]
                    {
                        let mut z = y;
                        for base in (0..width).step_by(64) {
                            for h in 0..halves {
                                let p = block.as_ptr().add(base * BLOCK_WORDS + h * GROUP_BYTES / 8);
                                transpose_group_bytes(p, &mut y);
                                transpose_group_bytes(p.add(32 * BLOCK_WORDS), &mut z);
                                let mut acc = [_mm512_setzero_si512(); VALUE_BYTES];
                                let mask = _mm512_set1_epi8(15);
                                for t in 0..GROUP_BYTES {
                                    let x = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(y[t]), z[t]);
                                    let low = _mm512_and_si512(x, mask);
                                    let high = _mm512_and_si512(_mm512_srli_epi16::<4>(x), mask);
                                    for (a, m) in acc.iter_mut().zip(&self.matrices[t]) {
                                        let lut = m.as_ptr();
                                        let l = _mm512_broadcast_i32x4(_mm_loadu_si128(lut.cast()));
                                        let r = _mm512_broadcast_i32x4(_mm_loadu_si128(lut.add(16).cast()));
                                        *a = _mm512_ternarylogic_epi64::<0x96>(*a, _mm512_shuffle_epi8(l, low), _mm512_shuffle_epi8(r, high));
                                    }
                                }
                                for k in 0..2 {
                                    let planes: &[__m512i;8] = (&acc[8*k..8*k+8]).try_into().unwrap();
                                    let bottom = planes.map(|v| _mm512_castsi512_si256(v));
                                    let top = planes.map(|v| _mm512_extracti64x4_epi64::<1>(v));
                                    let dst = rows.as_mut_ptr().add((2*h+k)*width + base);
                                    for (i, part) in [bottom, top].iter().enumerate() {
                                        for (j, word) in byte_planes_to_words(part).into_iter().enumerate() {
                                            _mm256_storeu_si256(dst.add(32*i+4*j).cast(), word);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    #[cfg(not(all(target_feature = "avx512bw", not(target_feature = "gfni"))))]
                    for base in (0..width).step_by(REGISTER_POSITIONS) {
                        for h in 0..halves {
                            let at = base * BLOCK_WORDS + GROUP_BYTES / 8 * h;
                            transpose_group_bytes(block.as_ptr().add(at), &mut y);
                            for k in 0..2 {
                                let words = byte_planes_to_words(&self.accumulate(&y, k));
                                let dst = rows.as_mut_ptr().add((2*h+k)*width + base);
                                for (i, word) in words.iter().enumerate() {
                                    _mm256_storeu_si256(dst.add(4*i).cast(), *word);
                                }
                            }
                        }
                    }
                }
            }

            /// Idea 093 Part B1 (AVX2 tier `v2`): one `(y, z16)` quintet tile (`80` positions) into `tile`.
            pub fn rows_yz16(&self, block: &[u64], y_row: usize, z16: usize, tile: &mut [u64], halves: usize) {
                assert!(
                    y_row < 5
                        && z16 < 4
                        && block.len() >= BITS * BLOCK_WORDS
                        && halves <= 2
                        && tile.len() >= halves * 2 * TILE_Z16_POS
                );
                let mut full = [0u64; 2 * 2 * ROW_Y_POS];
                self.rows_y(block, y_row, &mut full[..halves * 2 * ROW_Y_POS], halves);
                for h in 0..halves {
                    for k in 0..2 {
                        for x in 0..5 {
                            let src_off = h * 2 * ROW_Y_POS + k * ROW_Y_POS + 64 * x + 16 * z16;
                            let dst_off = h * 2 * TILE_Z16_POS + k * TILE_Z16_POS + 16 * x;
                            tile[dst_off..dst_off + 16].copy_from_slice(&full[src_off..src_off + 16]);
                        }
                    }
                }
            }

            /// Output bytes `8 k .. 8 k + 8` of the 32 positions, word `k` of their values: the sums over
            /// input bytes `t` of `matrices[t][o]` applied to `y[t]`. Eight outputs at a time keep the sums
            /// in registers.
            #[inline]
            #[target_feature(enable = "avx2")]
            fn accumulate(&self, y: &[__m256i; GROUP_BYTES], k: usize) -> [__m256i; 8] {
                let mut acc = [_mm256_setzero_si256(); 8];
                for (&x, m) in y.iter().zip(&self.matrices) {
                    let x = input(x);
                    for (a, m) in acc.iter_mut().zip(&m[8 * k..][..8]) {
                        *a = _mm256_xor_si256(*a, product(x, m));
                    }
                }
                acc
            }
        }

        /// The 32 bytes of a group of 32 consecutive positions (eight words apart, from `p`), transposed:
        /// `y[t]` byte `n` is byte `t` of the group of position `n`.
        ///
        /// # Safety
        /// `p` is valid for reading the 32 positions' groups; AVX2.
        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn transpose_group_bytes(p: *const u64, y: &mut [__m256i; GROUP_BYTES]) {
            for (l, y) in y.as_chunks_mut::<16>().0.iter_mut().enumerate() {
                // Register `n`: bytes `16 l ..` of positions `n` and `16 + n`.
                *y = std::array::from_fn(|n| {
                    // SAFETY: positions `n` and `16 + n` lie inside the caller's 32.
                    unsafe {
                        _mm256_loadu2_m128i(
                            p.add(BLOCK_WORDS * (16 + n) + 2 * l).cast(),
                            p.add(BLOCK_WORDS * n + 2 * l).cast(),
                        )
                    }
                });
                // y[k] lane i byte n = byte 16 l + k of position 16 i + n.
                primitives::bits::transpose_bytes16x16_per_lane256(y);
            }
        }

        /// Eight byte planes of 32 positions (plane `b` byte `n` = byte `b` of position `n`) as the
        /// positions' words: register `r` holds positions `4 r .. 4 r + 4`.
        #[inline]
        #[target_feature(enable = "avx2")]
        fn byte_planes_to_words(a: &[__m256i; 8]) -> [__m256i; 8] {
            let w = interleave_planes!(
                a,
                _mm256_unpacklo_epi8,
                _mm256_unpackhi_epi8,
                _mm256_unpacklo_epi16,
                _mm256_unpackhi_epi16,
                _mm256_unpacklo_epi32,
                _mm256_unpackhi_epi32
            );
            std::array::from_fn(|r| {
                let (x, y) = (w[2 * (r % 4)], w[2 * (r % 4) + 1]);
                if r < 4 {
                    _mm256_permute2x128_si256::<0x20>(x, y)
                } else {
                    _mm256_permute2x128_si256::<0x31>(x, y)
                }
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use primitives::test_rng::Rng;

    use super::*;
    use crate::basis::carry;
    use crate::kernels::{embed, fold_groups};
    use crate::power::Element;
    use crate::witness::words;

    /// The rows the per-position path builds: embeddings weighted by carry-less products, reduced.
    #[test]
    fn rows_match_the_carry_less_path() {
        let mut rng = Rng::new(0x7AB1E);
        let field = PowerField::new(rng.ext()).expect("a generator");
        // The fold weights: field elements in the power basis, by word.
        let elems: Vec<Element> = (0..GROUP).map(|_| field.to_poly(rng.ext())).collect();
        let fold: [[u64; GROUP]; 2] = std::array::from_fn(|k| std::array::from_fn(|q| elems[q][k]));
        let block: Vec<u64> = (0..BITS * BLOCK_WORDS).map(|_| rng.next_u64()).collect();
        let mut want = vec![0u64; 2 * 2 * BITS];
        let mut wide = vec![0u64; 2 * 3 * BITS];
        for j in 0..BITS {
            let sums = fold_groups(&embed(words(&block, j)), &fold);
            for (h, sum) in sums.iter().enumerate() {
                let sum: [u64; 3] = carry(sum);
                for (k, &w) in sum.iter().enumerate() {
                    wide[h * 3 * BITS + k * BITS + j] = w;
                }
            }
        }
        for h in 0..2 {
            field.reduce_row(
                &mut want[h * 2 * BITS..][..2 * BITS],
                &wide[h * 3 * BITS..][..3 * BITS],
                BITS,
            );
        }
        for halves in [2, 1] {
            let mut got = vec![0u64; 2 * 2 * BITS];
            RowMaps::new(&field, &fold, &field).rows(&block, &mut got, halves);
            assert_eq!(got[..halves * 2 * BITS], want[..halves * 2 * BITS], "{halves} halves");
        }
    }

    #[cfg(all(
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vbmi",
        target_feature = "gfni"
    ))]
    #[test]
    fn pack14_rows_shared_bcast_matches_baseline_all_1600_positions() {
        for seed in [0x7AB1Eu64, 0x086B_1400, 0xCAFE_BABE_1234_5678] {
            let mut rng = Rng::new(seed);
            let field = PowerField::new(rng.ext()).expect("source generator");
            let target = if seed == 0x7AB1E {
                None
            } else {
                Some(PowerField::new(rng.ext()).expect("target generator"))
            };
            let tgt = target.as_ref().unwrap_or(&field);
            let elems: Vec<Element> = (0..GROUP).map(|_| field.to_poly(rng.ext())).collect();
            let fold: [[u64; GROUP]; 2] = std::array::from_fn(|k| std::array::from_fn(|q| elems[q][k]));
            let block: Vec<u64> = (0..BITS * BLOCK_WORDS).map(|_| rng.next_u64()).collect();
            let maps = RowMaps::new(&field, &fold, tgt);
            for halves in [2usize, 1] {
                let mut base = vec![0u64; halves * 2 * BITS];
                let mut bcast = vec![0u64; halves * 2 * BITS];
                // SAFETY: test is compiled with AVX-512F/BW/VBMI+GFNI and buffer lengths match contract.
                unsafe {
                    if halves == 2 {
                        maps.rows_shared::<2>(block.as_ptr(), base.as_mut_ptr());
                        maps.rows_shared_bcast::<2>(block.as_ptr(), bcast.as_mut_ptr());
                    } else {
                        maps.rows_shared::<1>(block.as_ptr(), base.as_mut_ptr());
                        maps.rows_shared_bcast::<1>(block.as_ptr(), bcast.as_mut_ptr());
                    }
                }
                assert_eq!(bcast, base, "pack14 rows_shared_bcast mismatch (seed={seed:#x}, halves={halves})");
                // Also verify Idea 092 Part A1 `rows_y_bcast` & `rows_y_shared` across all 5 Keccak y-rows.
                for y in 0..5 {
                    let mut yb = vec![0u64; halves * 2 * ROW_Y_POS];
                    let mut ys = vec![0u64; halves * 2 * ROW_Y_POS];
                    unsafe {
                        if halves == 2 {
                            maps.rows_y_bcast::<2>(block.as_ptr(), y, yb.as_mut_ptr());
                            maps.rows_y_shared::<2>(block.as_ptr(), y, ys.as_mut_ptr());
                        } else {
                            maps.rows_y_bcast::<1>(block.as_ptr(), y, yb.as_mut_ptr());
                            maps.rows_y_shared::<1>(block.as_ptr(), y, ys.as_mut_ptr());
                        }
                    }
                    assert_eq!(yb, ys, "pack17 rows_y_bcast != rows_y_shared (y={y}, halves={halves})");
                    for h in 0..halves {
                        assert_eq!(
                            &yb[h * 2 * ROW_Y_POS..][..ROW_Y_POS],
                            &base[h * 2 * BITS + ROW_Y_POS * y..][..ROW_Y_POS],
                            "pack17 rows_y lo mismatch (y={y}, h={h})"
                        );
                        assert_eq!(
                            &yb[h * 2 * ROW_Y_POS + ROW_Y_POS..][..ROW_Y_POS],
                            &base[h * 2 * BITS + BITS + ROW_Y_POS * y..][..ROW_Y_POS],
                            "pack17 rows_y hi mismatch (y={y}, h={h})"
                        );
                    }
                }
            }
        }
    }
}
