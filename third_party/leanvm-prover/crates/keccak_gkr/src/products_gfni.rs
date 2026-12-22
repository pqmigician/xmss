//! The product polynomial's bit sums by GFNI outer products (x86-64 with AVX2 and GFNI): once
//! [`coefficients`] has turned them back, the same values as [`crate::prover`]'s digit buckets,
//! `sum over positions j of weights[j] (x) product(q, j)` for every pack `q` of a block and every
//! coefficient of its product.
//!
//! A product of two embeddings has degree below `8 * POINTS`, so it is fixed by its values at
//! [`POINTS`] points of GF(2^8), the field of GF2P8MULB, with distinct minimal polynomials. A value
//! is a byte: the embeddings' values are affine byte maps of the witness's bytes ([`EVAL`]), and
//! a product's are byte products. The sums are taken over the values' bits, which the inverse of
//! the evaluation map ([`CRT`]) sends back to coefficients once a layer ([`coefficients`]).
//!
//! Eight consecutive `z` of one lane are a *lane byte*. For a lane byte's positions `j_0 .. j_7`
//! and one byte `b` of their weights, GF2P8AFFINEQB with the matrix `M_b` maps a *column byte*
//! (bit `k` = one bit of a value of `product(q, j_k)`) to byte `b` of the sum of the weights of
//! the positions whose bit is set: the lane byte's share of that bit's sum. One instruction does
//! this for 32 (pack, bit) column bytes at once.
//!
//! Per block, two phases:
//! 1. per *row byte* with a nonzero weight (the same byte of the five lanes of a row, which `chi`
//!    mixes): the five lane bytes' values, the products of each active lane byte, and their byte
//!    and bit transposes into column bytes, staged register by register in a per-thread buffer;
//! 2. per staged register, every active lane byte's 16 matrices applied into accumulators held in
//!    registers (eight at a time on AVX2, all 16 with AVX-512), then one byte transpose back to
//!    field elements.
//!
//! The two-phase outer-product scheme follows hashmancer-keccak's GFNI kernels; the code here is
//! written for this crate's layout (16-instance packs, 128-bit weights).

use core::arch::x86_64::*;

use primitives::field::F128;
use verifier::keccak::{BITS, EMBED_BITS, PRODUCT_BITS};

use crate::kernels::PACKS;
use crate::prover::PAYLOAD_BITS;
use crate::rmfe::RMFE;
use crate::table_maps::interleave_planes;
use crate::witness::{BLOCK_WORDS, words};

/// Points a product is held at, a byte each.
const POINTS: usize = 6;
const _: () = assert!(PRODUCT_BITS <= 8 * POINTS && PAYLOAD_BITS == 8 * POINTS * PACKS);
/// Staged registers per active lane byte: 32 column bytes each, one per pack and bit of a value.
const STAGED: usize = PAYLOAD_BITS / 32;
/// Bytes of a weight.
const WEIGHT_BYTES: usize = 16;

type V = __m256i;

/// The GF2P8AFFINEQB source that turns the instruction into an 8x8 bit transpose of its matrix.
const BIT_TRANSPOSE: i64 = 0x8040_2010_0804_0201_u64 as i64;

/// The position that bit `i` of a column byte stands for, after the byte and bit transposes.
const COLUMN_BIT_POSITION: [usize; 8] = [7, 6, 5, 4, 3, 2, 1, 0];

/// The byte product: binary polynomials modulo `x^8 + x^4 + x^3 + x + 1`.
const fn gf_mul(a: u8, b: u8) -> u8 {
    let (mut a, mut product) = (a, 0);
    let mut i = 0;
    while i < 8 {
        if b >> i & 1 == 1 {
            product ^= a;
        }
        a = a << 1 ^ if a >> 7 == 1 { 0x1b } else { 0 };
        i += 1;
    }
    product
}

/// The byte inverse `a^254` in `GF(2^8)` modulo `x^8 + x^4 + x^3 + x + 1`.
const fn gf_inv(a: u8) -> u8 {
    let a2 = gf_mul(a, a);
    let a4 = gf_mul(a2, a2);
    let a6 = gf_mul(a4, a2);
    let a7 = gf_mul(a6, a);
    let a14 = gf_mul(a7, a7);
    let a15 = gf_mul(a14, a);
    let a30 = gf_mul(a15, a15);
    let a60 = gf_mul(a30, a30);
    let a62 = gf_mul(a60, a2);
    let a63 = gf_mul(a62, a);
    let a126 = gf_mul(a63, a63);
    let a127 = gf_mul(a126, a);
    gf_mul(a127, a127)
}

/// `POWERS[i][n]` is point `i` to the power `n`. A point is the least of its eight conjugates, the
/// roots of its irreducible, so no two share one; an element of a proper subfield has fewer.
const POWERS: [[u8; 8 * POINTS]; POINTS] = {
    let mut powers = [[1u8; 8 * POINTS]; POINTS];
    let (mut i, mut t) = (0, 0u8);
    while i < POINTS {
        t += 1;
        let (mut conjugate, mut least) = (t, true);
        let mut k = 1;
        while k < 8 {
            conjugate = gf_mul(conjugate, conjugate);
            least &= conjugate > t;
            k += 1;
        }
        if least {
            let mut n = 1;
            while n < 8 * POINTS {
                powers[i][n] = gf_mul(powers[i][n - 1], t);
                n += 1;
            }
            i += 1;
        }
    }
    powers
};

/// The value at point `i` of the polynomial with coefficient bits `p`.
const fn value(p: u32, i: usize) -> u8 {
    let (mut v, mut n) = (0, 0);
    while n < EMBED_BITS {
        if p >> n & 1 == 1 {
            v ^= POWERS[i][n];
        }
        n += 1;
    }
    v
}

/// The matrix of the affine byte map sending bit `i` of a byte to `images[i]`: the map reads
/// output bit `t` off matrix byte `7 - t`.
const fn byte_map(images: [u8; 8]) -> u64 {
    let mut matrix = 0u64;
    let mut t = 0;
    while t < 8 {
        let mut i = 0;
        while i < 8 {
            matrix |= ((images[i] >> t & 1) as u64) << (8 * (7 - t) + i);
            i += 1;
        }
        t += 1;
    }
    matrix
}

/// The value of `ones` at each point.
const ONES: [u8; POINTS] = {
    let mut ones = [0u8; POINTS];
    let mut i = 0;
    while i < POINTS {
        ones[i] = value(RMFE.ones, i);
        assert!(ones[i] != 0);
        i += 1;
    }
    ones
};

/// `EVAL[h][i]` sends byte `h` of a pack to its share of `emb(pack)(pt_i) / ONES[i]` (pre-scaled by
/// `ONES[i]^{-1}` so the chi product becomes `a' ^ c' ^ (b' * c')` with one `vgf2p8mulb` instead of two).
const EVAL: [[u64; POINTS]; 2] = {
    let mut maps = [[0u64; POINTS]; 2];
    let mut h = 0;
    while h < 2 {
        let mut i = 0;
        while i < POINTS {
            let inv_o = gf_inv(ONES[i]);
            let mut images = [0u8; 8];
            let mut b = 0;
            while b < 8 {
                images[b] = gf_mul(value(RMFE.emb[8 * h + b], i), inv_o);
                b += 1;
            }
            maps[h][i] = byte_map(images);
            i += 1;
        }
        h += 1;
    }
    maps
};

/// `CRT[n]` is the mask of the scaled value bits (bit `t` of `P(pt_i) / ONES[i]^2` at bit `8 i + t`)
/// whose sum is coefficient `n`: row `n` of the inverse of the scaled evaluation map on polynomials of
/// fewer than `8 * POINTS` coefficients, by Gauss-Jordan elimination.
const CRT: [u64; 8 * POINTS] = {
    const N: usize = 8 * POINTS;
    // Row `8 i + t` sends a polynomial to bit `t` of `P(pt_i) / ONES[i]^2`, beside the row of the
    // identity that the row operations turn into the inverse's.
    let mut rows = [[0u64; 2]; N];
    let mut r = 0;
    while r < N {
        let inv_o2 = gf_inv(gf_mul(ONES[r / 8], ONES[r / 8]));
        let mut n = 0;
        while n < N {
            let v = gf_mul(POWERS[r / 8][n], inv_o2);
            rows[r][0] |= ((v >> (r % 8) & 1) as u64) << n;
            n += 1;
        }
        rows[r][1] = 1 << r;
        r += 1;
    }
    let mut c = 0;
    while c < N {
        let mut p = c;
        while rows[p][0] >> c & 1 == 0 {
            p += 1;
        }
        let pivot = rows[p];
        rows.swap(p, c);
        let mut r = 0;
        while r < N {
            if r != c && rows[r][0] >> c & 1 == 1 {
                rows[r][0] ^= pivot[0];
                rows[r][1] ^= pivot[1];
            }
            r += 1;
        }
        c += 1;
    }
    let mut crt = [0u64; N];
    let mut n = 0;
    while n < N {
        crt[n] = rows[n][1];
        n += 1;
    }
    crt
};

/// `SLOT[q][8 i + t]` is the entry of [`Scratch::out`] holding bit `t` of pack `q`'s values at
/// point `i` (untwisted layout for AVX2 `evaluate` and `LVM6_PROD_EVAL_V2=0` baseline).
/// Value registers ([`evaluate`]) hold pack `16 s + 8 l + u` at byte `16 l + 8 s + u`,
/// and [`ProductSums::stage_lane_byte`] puts byte `16 l + 2 j + d` at qword `2 l + d` of register
/// `8 i + j`, whose byte `n` is entry `32 r + n`.
const fn make_slot(twist_odd: bool) -> [[u16; 8 * POINTS]; PACKS] {
    let mut slot = [[0u16; 8 * POINTS]; PACKS];
    let mut i = 0;
    while i < POINTS {
        let mut j = 0;
        while j < 8 {
            let mut l = 0;
            while l < 2 {
                let mut d = 0;
                while d < 2 {
                    let byte = 2 * j + d;
                    let s = (byte / 8) ^ if twist_odd { i & 1 } else { 0 };
                    let q = 16 * s + 8 * l + byte % 8;
                    let mut t = 0;
                    while t < 8 {
                        slot[q][8 * i + t] = (32 * (8 * i + j) + 8 * (2 * l + d) + t) as u16;
                        t += 1;
                    }
                    d += 1;
                }
                l += 1;
            }
            j += 1;
        }
        i += 1;
    }
    slot
}

const SLOT: [[u16; 8 * POINTS]; PACKS] = make_slot(false);

/// Idea 092 Part B: Zero-runtime-cost compile-time `SLOT` table absorbing the `s ^ (i & 1)` half-swap
/// produced by the 4-op zero-`vpermb` `evaluate512_v2` (`vpshufb + vshufi64x2(0x4E) + vpunpck{l,h}qdq`).
#[cfg(all(target_feature = "avx512f", target_feature = "avx512bw"))]
const SLOT_TWIST: [[u16; 8 * POINTS]; PACKS] = make_slot(true);

/// Hoisted env toggle (`LVM6_PROD_EVAL_V2=1|0`, default `0`, EPYC ABBA `+26.6 ms`) for Idea 092 Part B:
/// 4-op zero-`vpermb` `SLOT`-twisted `evaluate512`.
#[cfg(all(target_feature = "avx512f", target_feature = "avx512bw"))]
#[inline]
fn prod_eval_v2_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LVM6_PROD_EVAL_V2")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    })
}

/// Per-lane byte shuffle of a pack's two bytes apart: the lane's low bytes, then its high ones.
#[allow(dead_code)]
const SPLIT: [u8; 32] = {
    let mut t = [0u8; 32];
    let mut i = 0;
    while i < 32 {
        let j = i % 16;
        t[i] = if j < 8 { 2 * j as u8 } else { 2 * (j - 8) as u8 + 1 };
        i += 1;
    }
    t
};

/// The values of a block position's 32 packs' embeddings at each point: register `i` holds point
/// `i`, pack `16 s + 8 l + u` at byte `16 l + 8 s + u`.
#[inline(always)]
#[cfg_attr(all(target_feature = "avx512f", target_feature = "avx512bw"), allow(dead_code))]
fn evaluate(words: &[u64; BLOCK_WORDS]) -> [V; POINTS] {
    // SAFETY: AVX2 and GFNI are enabled at compile time (module cfg); the loads are of the eight
    // words and of `SPLIT`.
    unsafe {
        let split = _mm256_loadu_si256(SPLIT.as_ptr().cast());
        let w0 = _mm256_shuffle_epi8(_mm256_loadu_si256(words.as_ptr().cast()), split);
        let w1 = _mm256_shuffle_epi8(_mm256_loadu_si256(words.as_ptr().add(4).cast()), split);
        let (low, high) = (_mm256_unpacklo_epi64(w0, w1), _mm256_unpackhi_epi64(w0, w1));
        std::array::from_fn(|i| {
            _mm256_xor_si256(
                _mm256_gf2p8affine_epi64_epi8(low, _mm256_set1_epi64x(EVAL[0][i] as i64), 0),
                _mm256_gf2p8affine_epi64_epi8(high, _mm256_set1_epi64x(EVAL[1][i] as i64), 0),
            )
        })
    }
}

#[cfg(all(target_feature = "avx512f", target_feature = "avx512bw", target_feature = "avx512vbmi"))]
const PERM_LOW512: [u8; 64] = {
    const HALF: [u8; 32] = [
        0, 2, 4, 6, 8, 10, 12, 14, 32, 34, 36, 38, 40, 42, 44, 46,
        16, 18, 20, 22, 24, 26, 28, 30, 48, 50, 52, 54, 56, 58, 60, 62,
    ];
    let mut out = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        out[i] = HALF[i & 31];
        i += 1;
    }
    out
};

#[cfg(all(target_feature = "avx512f", target_feature = "avx512bw", target_feature = "avx512vbmi"))]
const PERM_HIGH512: [u8; 64] = {
    let mut out = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        out[i] = PERM_LOW512[i] + 1;
        i += 1;
    }
    out
};

/// Idea 092 Part B: 512-bit in-lane byte split `[0,2,4,6,8,10,12,14, 1,3,5,7,9,11,13,15]` per 128-bit lane.
#[cfg(all(target_feature = "avx512f", target_feature = "avx512bw"))]
const SPLIT512: [u8; 64] = {
    let mut t = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        let j = i % 16;
        t[i] = if j < 8 { (2 * j) as u8 } else { (2 * (j - 8) + 1) as u8 };
        i += 1;
    }
    t
};

/// Idea 092 Part B (`LVM6_PROD_EVAL_V2=1`): Zero-`vpermb` 4-op `evaluate512` (`vpshufb + vshufi64x2(0x4E) +
/// vpunpcklqdq + vpunpckhqdq`). Low 256-bit half (`pt 2h`) is identical to `evaluate512_v1`; high 256-bit half
/// (`pt 2h+1`) swaps the two 8-byte halves `[E_0,E_2] <-> [E_2,E_0]` per 128-bit lane, absorbed at zero runtime
/// cost by [`SLOT_TWIST`]. Works on BOTH `v4` (`avx512vbmi`) and `v4p` (AVX-512BW without VBMI).
#[cfg(all(target_feature = "avx512f", target_feature = "avx512bw"))]
#[inline(always)]
fn evaluate512_v2(words: &[u64; BLOCK_WORDS]) -> [__m512i; POINTS / 2] {
    // SAFETY: AVX-512F/BW and GFNI are enabled at compile time; loads read `words`, `SPLIT512`, and `EVAL2`.
    unsafe {
        let w = _mm512_loadu_si512(words.as_ptr().cast());
        let s = _mm512_shuffle_epi8(w, _mm512_loadu_si512(SPLIT512.as_ptr().cast()));
        let u = _mm512_shuffle_i64x2::<0x4E>(s, s);
        let low = _mm512_unpacklo_epi64(s, u);
        let high = _mm512_unpackhi_epi64(s, u);
        std::array::from_fn(|h| {
            _mm512_xor_si512(
                _mm512_gf2p8affine_epi64_epi8::<0>(low, _mm512_loadu_si512(EVAL2[0][h].as_ptr().cast())),
                _mm512_gf2p8affine_epi64_epi8::<0>(high, _mm512_loadu_si512(EVAL2[1][h].as_ptr().cast())),
            )
        })
    }
}

/// Baseline `wide-stage` (`LVM6_PROD_EVAL_V2=0`): [`evaluate`]'s values two points to a register, point `2 h`
/// in the low half of register `h` and point `2 h + 1` in the high half.
#[cfg(all(target_feature = "avx512f", target_feature = "avx512bw"))]
#[inline(always)]
fn evaluate512_v1(words: &[u64; BLOCK_WORDS]) -> [__m512i; POINTS / 2] {
    // SAFETY: AVX-512F/BW and GFNI are enabled at compile time; the loads are of the eight words and constants.
    unsafe {
        #[cfg(target_feature = "avx512vbmi")]
        let (low, high) = {
            let w = _mm512_loadu_si512(words.as_ptr().cast());
            (
                _mm512_permutexvar_epi8(_mm512_loadu_si512(PERM_LOW512.as_ptr().cast()), w),
                _mm512_permutexvar_epi8(_mm512_loadu_si512(PERM_HIGH512.as_ptr().cast()), w),
            )
        };
        #[cfg(not(target_feature = "avx512vbmi"))]
        let (low, high) = {
            let split = _mm256_loadu_si256(SPLIT.as_ptr().cast());
            let w0 = _mm256_shuffle_epi8(_mm256_loadu_si256(words.as_ptr().cast()), split);
            let w1 = _mm256_shuffle_epi8(_mm256_loadu_si256(words.as_ptr().add(4).cast()), split);
            let (low, high) = (_mm256_unpacklo_epi64(w0, w1), _mm256_unpackhi_epi64(w0, w1));
            (_mm512_broadcast_i64x4(low), _mm512_broadcast_i64x4(high))
        };
        std::array::from_fn(|h| {
            _mm512_xor_si512(
                _mm512_gf2p8affine_epi64_epi8::<0>(low, _mm512_loadu_si512(EVAL2[0][h].as_ptr().cast())),
                _mm512_gf2p8affine_epi64_epi8::<0>(high, _mm512_loadu_si512(EVAL2[1][h].as_ptr().cast())),
            )
        })
    }
}

/// `EVAL2[s][h]`: [`EVAL`]`[s][2 h]` in the low four quadwords, `EVAL[s][2 h + 1]` in the high four.
const EVAL2: [[[u64; 8]; POINTS / 2]; 2] = {
    let mut m = [[[0u64; 8]; POINTS / 2]; 2];
    let mut s = 0;
    while s < 2 {
        let mut h = 0;
        while h < POINTS / 2 {
            let mut q = 0;
            while q < 8 {
                m[s][h][q] = EVAL[s][2 * h + q / 4];
                q += 1;
            }
            h += 1;
        }
        s += 1;
    }
    m
};

/// `ONES2[h]`: [`ONES`]`[2 h]` in the low 32 bytes, `ONES[2 h + 1]` in the high 32.
#[allow(dead_code)]
const ONES2: [[u8; 64]; POINTS / 2] = {
    let mut o = [[0u8; 64]; POINTS / 2];
    let mut h = 0;
    while h < POINTS / 2 {
        let mut b = 0;
        while b < 64 {
            o[h][b] = ONES[2 * h + b / 32];
            b += 1;
        }
        h += 1;
    }
    o
};

/// Per pack, the coefficients of the weighted sums of its products, from the weighted sums of
/// their value bits (entry [`SLOT`]`[q][8 i + t]` or [`SLOT_TWIST`]`[q][8 i + t]` of `sums`).
pub fn coefficients(sums: &[F128]) -> Vec<[F128; PRODUCT_BITS]> {
    #[cfg(all(target_feature = "avx512f", target_feature = "avx512bw"))]
    let slot_table = if prod_eval_v2_enabled() { &SLOT_TWIST } else { &SLOT };
    #[cfg(not(all(target_feature = "avx512f", target_feature = "avx512bw")))]
    let slot_table = &SLOT;
    coefficients_with_slot(sums, slot_table)
}

fn coefficients_with_slot(sums: &[F128], slot_table: &[[u16; 8 * POINTS]; PACKS]) -> Vec<[F128; PRODUCT_BITS]> {
    assert_eq!(sums.len(), PAYLOAD_BITS);
    // lvm6 `par-kernel`: a pack per task, on the pool (the same elements, in the same order)
    parallel::map_collect(PACKS, |q| {
            let slot = &slot_table[q];
            let bits: [F128; 8 * POINTS] = std::array::from_fn(|r| sums[slot[r] as usize]);
            std::array::from_fn(|n| {
                let mut mask = CRT[n];
                let mut c = F128::ZERO;
                while mask != 0 {
                    c += bits[mask.trailing_zeros() as usize];
                    mask &= mask - 1;
                }
                c
            })
    })
}

/// Where staged register `r` of active lane byte `a` lies in the buffer (`n_active` active lane
/// bytes). With AVX-512 the register pairs `2 R`, `2 R + 1` are adjacent, lane byte after lane byte,
/// so phase 2 reads a pair with one load; otherwise each register's lane bytes are contiguous.
#[inline(always)]
const fn staged_index(r: usize, a: usize, n_active: usize) -> usize {
    if cfg!(all(target_feature = "avx512f", target_feature = "avx512bw")) {
        // lvm6 `wide-stage`: the pair is registers `8 i + j` and `8 (i + 1) + j` (points `i`, `i + 1`, `i` even),
        // which [`ProductSums::stage_lane_byte512`] makes in one 512-bit register
        let (ip, half, j) = (r / 16, r / 8 % 2, r % 8);
        2 * ((8 * ip + j) * n_active + a) + half
    } else {
        r * n_active + a
    }
}

/// AT47 only, in units of ZMMs. Each group of eight columns is a permutation
/// of 2 parities x 16 quadrants x 50 lines. Non-AT47 buffers keep staged_index.
#[inline(always)]
const fn tiled_line(col: usize, a: usize) -> usize {
    let q = 4 * (a / 50) + (col % 8) / 2;
    1600 * (col / 8) + 800 * (col % 2) + 50 * q + a % 50
}

/// The 16 matrices of a lane byte's weights: `M_b` maps a column byte (bit `i` = position
/// `COLUMN_BIT_POSITION[i]`) to byte `b` of the sum of the weights it selects. An affine byte map
/// reads output bit `i` off matrix byte `7 - i`, whose bit `k` is then bit `8 b + i` of
/// `w[COLUMN_BIT_POSITION[k]]`.
fn lane_byte_matrices(w: &[F128]) -> [u64; WEIGHT_BYTES] {
    let weights = COLUMN_BIT_POSITION.map(|position| w[position].to_limbs());
    let mut result = [0; WEIGHT_BYTES];
    for (limb, half) in result.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        let input = weights.map(|words| words[limb].to_le_bytes());
        let mut transposed = [0; 64];
        primitives::bits::bit_transpose_64bytes(input.as_flattened().try_into().unwrap(), &mut transposed);
        for (word, bytes) in half.iter_mut().zip(transposed.as_chunks::<8>().0) {
            *word = u64::from_be_bytes(*bytes);
        }
    }
    result
}

/// One layer's product sums by outer products: the weights' matrices, in the order the blocks visit
/// the lane bytes.
pub struct ProductSums {
    /// Row bytes `(y, z / 8)` with a nonzero weight, and the mask of their active lanes `x`.
    row_bytes: Vec<(u8, u8, u8)>,
    /// The active lane bytes' matrices, in the order the row bytes visit them (`row_bytes`, then `x`).
    matrices: Vec<[u64; WEIGHT_BYTES]>,
    #[cfg(all(target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq"))]
    panels: Vec<[u64; 8]>,
    #[cfg(all(target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq"))]
    panels_at47: Vec<u64>,
}

/// Hoisted env toggle (`LVM6_PACK18_PRODS=1|0`, default `1`) for Idea 093 Part A1:
/// Split-Limb `8x8` Byte-Plane Karatsuba (`-178.9M` cyc) + `at47::dense_sums` `MaybeUninit` `j`-scoped
/// direct epilogue (`-16.76 GiB` stack traffic).
#[cfg(all(target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq"))]
#[inline]
fn pack18_prods_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LVM6_PACK18_PRODS").map(|v| v != "0").unwrap_or(true))
}

/// Idea 082 Tier 1 (`pack-v19`): Hoisted env toggle (`LVM6_PACK19_TERN=1|0`, default `1`).
/// Replaces `at47::recombine_w` (`63` ops, depth `6`, `2` spills, `1` copy) with `LIVE_037_W_TERNLOG`
/// (`52` ops = `6 vpxorq + 46 vpternlogq`, depth `3`, `0` spills, `0` copies; `U`/`V` untouched).
#[cfg(all(target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq"))]
#[inline]
fn pack19_tern_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LVM6_PACK19_TERN").is_none_or(|v| v != "0"))
}

/// Idea 093 A1a: 3-stage in-lane `8x8` byte transpose mapping 8 byte-plane ZMMs `in8[0..8]` (each lane
/// holding bytes of 16 elements) into 8 qword-pair ZMMs `out[m]` (`m in 0..8`) where qword 0 of each
/// 128-bit lane holds element `2m`'s 64-bit limb and qword 1 holds element `2m+1`'s 64-bit limb.
#[cfg(all(target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq"))]
#[inline(always)]
unsafe fn transpose8_bytes_to_qword_pairs(in8: &[__m512i; 8]) -> [__m512i; 8] {
    unsafe {
        let u0 = _mm512_unpacklo_epi8(in8[0], in8[1]);
        let u1 = _mm512_unpackhi_epi8(in8[0], in8[1]);
        let u2 = _mm512_unpacklo_epi8(in8[2], in8[3]);
        let u3 = _mm512_unpackhi_epi8(in8[2], in8[3]);
        let u4 = _mm512_unpacklo_epi8(in8[4], in8[5]);
        let u5 = _mm512_unpackhi_epi8(in8[4], in8[5]);
        let u6 = _mm512_unpacklo_epi8(in8[6], in8[7]);
        let u7 = _mm512_unpackhi_epi8(in8[6], in8[7]);

        let v0 = _mm512_unpacklo_epi16(u0, u2);
        let v1 = _mm512_unpackhi_epi16(u0, u2);
        let v2 = _mm512_unpacklo_epi16(u1, u3);
        let v3 = _mm512_unpackhi_epi16(u1, u3);
        let v4 = _mm512_unpacklo_epi16(u4, u6);
        let v5 = _mm512_unpackhi_epi16(u4, u6);
        let v6 = _mm512_unpacklo_epi16(u5, u7);
        let v7 = _mm512_unpackhi_epi16(u5, u7);

        [
            _mm512_unpacklo_epi32(v0, v4),
            _mm512_unpackhi_epi32(v0, v4),
            _mm512_unpacklo_epi32(v1, v5),
            _mm512_unpackhi_epi32(v1, v5),
            _mm512_unpacklo_epi32(v2, v6),
            _mm512_unpackhi_epi32(v2, v6),
            _mm512_unpacklo_epi32(v3, v7),
            _mm512_unpackhi_epi32(v3, v7),
        ]
    }
}

/// Idea 093 A1a: Split-Limb `8x8` Byte-Plane Karatsuba accumulation directly into `WeightedAcc::slots`
/// (eliminates Stage-4 `16x vpunpckqdq` and all `16x vpshufd $0x4E`, `-40` insns / `1.390x` faster,
/// producing 100% bit-identical `WeightedAcc::slots`).
#[cfg(all(target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq"))]
#[inline(always)]
unsafe fn split_limb_karat_accum(
    row: &[__m512i; 16],
    w0_v: __m512i,
    w1_v: __m512i,
    ws_v: __m512i,
    dst: &mut [[__m512i; 3]],
) {
    unsafe {
        let c0 = transpose8_bytes_to_qword_pairs(&*(row.as_ptr().cast::<[__m512i; 8]>()));
        let c1 = transpose8_bytes_to_qword_pairs(&*(row.as_ptr().add(8).cast::<[__m512i; 8]>()));
        for m in 0..8 {
            let (x0, x1) = (c0[m], c1[m]);
            let xs = _mm512_xor_si512(x0, x1);
            let (k0, k1) = (2 * m, 2 * m + 1);
            dst[k0][0] = _mm512_xor_si512(dst[k0][0], _mm512_clmulepi64_epi128::<0x00>(x0, w0_v));
            dst[k1][0] = _mm512_xor_si512(dst[k1][0], _mm512_clmulepi64_epi128::<0x11>(x0, w0_v));
            dst[k0][1] = _mm512_xor_si512(dst[k0][1], _mm512_clmulepi64_epi128::<0x00>(x1, w1_v));
            dst[k1][1] = _mm512_xor_si512(dst[k1][1], _mm512_clmulepi64_epi128::<0x11>(x1, w1_v));
            dst[k0][2] = _mm512_xor_si512(dst[k0][2], _mm512_clmulepi64_epi128::<0x00>(xs, ws_v));
            dst[k1][2] = _mm512_xor_si512(dst[k1][2], _mm512_clmulepi64_epi128::<0x11>(xs, ws_v));
        }
    }
}

/// Idea 093 A1c: 64-byte aligned pair of 256-bit staged slots (`1` AVX-512 cache line), guaranteeing
/// 64B alignment for `STAGED_POOL` and eliminating the 50% split-cache-line penalty across `4.25B` ZMM accesses.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct AlignedStagedPair([V; 2]);

const _: () = assert!(
    core::mem::size_of::<AlignedStagedPair>() == 64 && core::mem::align_of::<AlignedStagedPair>() == 64
);

/// lvm6 `warm-scratch`: the staged buffers of finished passes, for the next pass's threads (a pass's per-thread
/// state is dropped on the dispatcher, so a pool rather than a thread-local; at most [`POOL_KEEP`] are kept).
static STAGED_POOL: std::sync::Mutex<Vec<Vec<AlignedStagedPair>>> = std::sync::Mutex::new(Vec::new());
const POOL_KEEP: usize = 16;

impl Drop for Scratch {
    fn drop(&mut self) {
        let staged = std::mem::take(&mut self.staged);
        let mut pool = STAGED_POOL.lock().unwrap();
        if pool.len() < POOL_KEEP && !staged.is_empty() {
            pool.push(staged);
        }
    }
}

/// A thread's buffers.
pub struct Scratch {
    /// The staged registers of a block, 64-byte aligned and laid out by [`staged_index`].
    staged: Vec<AlignedStagedPair>,
    /// Phase-2 accumulators on AVX2 without AVX-512.
    #[cfg(not(all(target_feature = "avx512f", target_feature = "avx512bw")))]
    acc: Box<[[V; WEIGHT_BYTES]; STAGED]>,
    /// Per payload bit, its weighted sum's two words (unused on AVX-512 + VPCLMULQDQ, which fuses into [`WeightedAcc`]).
    #[cfg(not(all(target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq")))]
    pub out: Box<[[u64; 2]; PAYLOAD_BITS]>,
}

impl Scratch {
    #[inline(always)]
    fn staged_slice(&self) -> &[V] {
        // SAFETY: `AlignedStagedPair` is `#[repr(C, align(64))]` wrapping `[V; 2]` with zero padding.
        unsafe { core::slice::from_raw_parts(self.staged.as_ptr().cast::<V>(), self.staged.len() * 2) }
    }

    #[inline(always)]
    fn staged_mut(&mut self) -> &mut [V] {
        // SAFETY: `AlignedStagedPair` is `#[repr(C, align(64))]` wrapping `[V; 2]` with zero padding.
        unsafe { core::slice::from_raw_parts_mut(self.staged.as_mut_ptr().cast::<V>(), self.staged.len() * 2) }
    }
}

/// Hoisted ABBA toggle (`LVM6_PACK20_POOL=1|0`, default `0`) for Pack v20 (`079B P14-3`): bounded pooling + inline AVX-512 zeroing for `WeightedAcc`.
#[cfg(all(target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq"))]
#[inline]
fn pack20_pool_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LVM6_PACK20_POOL")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    })
}

/// Reusable `WeightedAcc` slab pool (`72 KiB` each): workers pop in `WeightedAcc::zero` and the dispatcher
/// returns finished accumulators on `Drop`, eliminating ~221 MiB of `alloc_zeroed`/`dealloc` across 384 layers.
#[cfg(all(target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq"))]
static WEIGHTED_ACC_POOL: std::sync::Mutex<Vec<Vec<[__m512i; 3]>>> = std::sync::Mutex::new(Vec::new());
#[cfg(all(target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq"))]
const WEIGHTED_POOL_KEEP: usize = 32;

/// Fused 4-wide AVX-512 Karatsuba accumulator for [`ProductSums::block_sums_weighted`]:
/// keeps `(p0, p1, p01)` unreduced and un-folded across all blocks (`72 KiB`, L2-hot), deferring
/// `fold`, `times_x512`, and `reduce_halves512` to once per layer in [`Self::unpack_for`].
#[cfg(all(target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq"))]
pub struct WeightedAcc {
    slots: Vec<[__m512i; 3]>,
}

#[cfg(all(target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq"))]
impl Drop for WeightedAcc {
    fn drop(&mut self) {
        if pack20_pool_enabled() && self.slots.len() == Self::SLOTS {
            let slots = std::mem::take(&mut self.slots);
            let mut pool = WEIGHTED_ACC_POOL.lock().unwrap();
            if pool.len() < WEIGHTED_POOL_KEEP {
                pool.push(slots);
            }
        }
    }
}

#[cfg(all(target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq"))]
impl WeightedAcc {
    const SLOTS: usize = (STAGED / 2) * 16;

    /// Zero all `SLOTS` entries inline via 64B AVX-512 stores (zero `memset` / `vzeroupper`).
    #[inline]
    fn clear_inline(slots: &mut [[__m512i; 3]]) {
        // SAFETY: AVX-512F is enabled at compile time; `slots` is 64-byte aligned (`__m512i`).
        unsafe {
            let z = _mm512_setzero_si512();
            let mut p = slots.as_mut_ptr().cast::<__m512i>();
            let end = p.add(slots.len() * 3);
            while p < end {
                _mm512_store_si512(p, z);
                p = p.add(1);
                core::arch::asm!("", options(nostack, preserves_flags));
            }
        }
    }

    pub fn zero() -> Self {
        if pack20_pool_enabled() {
            let mut slots = WEIGHTED_ACC_POOL
                .lock()
                .unwrap()
                .pop()
                .unwrap_or_else(|| {
                    // SAFETY: `[__m512i; 3]` is plain and `clear_inline` initializes every entry below.
                    let mut v: Vec<[__m512i; 3]> = Vec::with_capacity(Self::SLOTS);
                    unsafe { v.set_len(Self::SLOTS) };
                    v
                });
            Self::clear_inline(&mut slots);
            return Self { slots };
        }
        // SAFETY: AVX-512F is enabled at compile time.
        let z = unsafe { _mm512_setzero_si512() };
        Self {
            slots: vec![[z; 3]; Self::SLOTS],
        }
    }

    pub fn merge(&mut self, other: &Self) {
        // SAFETY: AVX-512F is enabled at compile time.
        unsafe {
            for (dst, src) in self.slots.iter_mut().zip(&other.slots) {
                dst[0] = _mm512_xor_si512(dst[0], src[0]);
                dst[1] = _mm512_xor_si512(dst[1], src[1]);
                dst[2] = _mm512_xor_si512(dst[2], src[2]);
            }
        }
    }

    /// Fold `(p0, p1, p01)` by `y^2 = x*y + 1`, reduce modulo `x^64 + x^4 + x^3 + x + 1`, and unpack
    /// into flat `PAYLOAD_BITS` order (`0..PAYLOAD_BITS`).
    #[cfg(test)]
    fn unpack(&self) -> Vec<F128> { self.unpack_inner::<false>() }

    pub fn unpack_for(&self, kernel: &ProductSums) -> Vec<F128> {
        if kernel.use_early(kernel.matrices.len()) {
            self.unpack_inner::<true>()
        } else {
            self.unpack_inner::<false>()
        }
    }

    fn unpack_inner<const EARLY: bool>(&self) -> Vec<F128> {
        use primitives::field::gf2_64x2::x86_64::{reduce_halves512, times_x512};

        const {
            assert!(PAYLOAD_BITS == STAGED * 32);
        }
        // SAFETY: `F128` is plain and the `pair in 0..STAGED / 2`, `k in 0..16` loop below writes
        // every index `0..STAGED * 32 == PAYLOAD_BITS` exactly once before returning.
        let mut flat = vec![F128::ZERO; PAYLOAD_BITS];
        // SAFETY: AVX-512F, AVX-512BW, and VPCLMULQDQ are enabled at compile time.
        unsafe {
            for pair in 0..STAGED / 2 {
                let r = 16 * (pair / 8) + pair % 8;
                let base = pair * 16;
                for k in 0..16 {
                    let [p0, p1, p01] = self.slots[base + k];
                    let d0 = _mm512_xor_si512(p0, p1);
                    let d1 = _mm512_xor_si512(_mm512_ternarylogic_epi64::<0x96>(p01, p0, p1), times_x512(p1));
                    let v = reduce_halves512(d0, d1);
                    let mut elems = [F128::ZERO; 4];
                    _mm512_storeu_si512(elems.as_mut_ptr().cast(), v);
                    if EARLY {
                        // Each point has four adjacent pairs of packs per group of eight.
                        // l, pair%4 and k/8 enumerate the 32 packs exactly once.
                        let (i, j) = (pair / 4, pair % 4);
                        for l in 0..4 {
                            let q = 8*l + 2*j + k/8;
                            flat[SLOT[q][8*i + k%8] as usize] = elems[l];
                        }
                    } else {
                        flat[32 * r + k] = elems[0];
                        flat[32 * r + 16 + k] = elems[1];
                        flat[32 * (r + 8) + k] = elems[2];
                        flat[32 * (r + 8) + 16 + k] = elems[3];
                    }
                }
            }
        }
        flat
    }
}

impl ProductSums {
    pub fn new(weights: &[F128]) -> Self {
        assert!(weights.len() >= BITS);
        // lvm6 `par-kernel`: a lane byte's matrices per task, on the pool (the same matrices, in the same order)
        let lane_bytes: Vec<Option<[u64; WEIGHT_BYTES]>> = parallel::map_collect(BITS / 8, |o| {
            let w = &weights[8 * o..8 * o + 8];
            w.iter().any(|&x| x != F128::ZERO).then(|| lane_byte_matrices(w))
        });
        let mut row_bytes = Vec::new();
        let mut matrices = Vec::new();
        for y in 0..5usize {
            for zb in 0..8usize {
                let at = |x: usize| &lane_bytes[8 * (x + 5 * y) + zb];
                let mask = (0..5).fold(0u8, |m, x| m | u8::from(at(x).is_some()) << x);
                if mask != 0 {
                    row_bytes.push((y as u8, zb as u8, mask));
                    matrices.extend((0..5).filter_map(|x| *at(x)));
                }
            }
        }
        #[cfg(all(target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq"))]
        let (panels, panels_at47) = if at47::enabled() {
            (Vec::new(), at47::pack_panels(&matrices))
        } else {
            (Self::pack_panels(&matrices), Vec::new())
        };
        Self {
            row_bytes,
            #[cfg(all(target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq"))]
            panels,
            #[cfg(all(target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq"))]
            panels_at47,
            matrices,
        }
    }

    pub fn scratch(&self) -> Scratch {
        // SAFETY: AVX2 is enabled at compile time.
        let zero = unsafe { _mm256_setzero_si256() };
        let need_pairs = (STAGED * self.matrices.len()).div_ceil(2);
        // lvm6 `warm-scratch` + Idea 093 A1c: 64B-aligned staged buffer pool.
        let staged = STAGED_POOL
            .lock()
            .unwrap()
            .pop()
            .filter(|v| v.len() >= need_pairs)
            .unwrap_or_else(|| vec![AlignedStagedPair([zero; 2]); need_pairs]);
        Scratch {
            staged,
            #[cfg(not(all(target_feature = "avx512f", target_feature = "avx512bw")))]
            acc: Box::new([[zero; WEIGHT_BYTES]; STAGED]),
            #[cfg(not(all(target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq")))]
            out: Box::new([[0; 2]; PAYLOAD_BITS]),
        }
    }

    /// The weighted bit sums of a block (`BITS` positions of eight words) into `s.out`: entry
    /// [`SLOT`]`[q][8 i + t]` is `sum over j of weights[j] * bit t of product(q, j) at point i`.
    #[cfg(not(all(target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq")))]
    pub fn block_sums(&self, s: &mut Scratch, block: &[u64]) {
        let n_active = self.matrices.len();
        self.stage(block, s.staged_mut(), n_active);
        #[cfg(all(target_feature = "avx512f", target_feature = "avx512bw"))]
        self.accumulate_and_store(s.staged_slice(), n_active, &mut s.out);
        #[cfg(not(all(target_feature = "avx512f", target_feature = "avx512bw")))]
        {
            self.accumulate(s.staged_slice(), n_active, &mut s.acc);
            Self::to_field_elements(&s.acc, &mut s.out);
        }
    }

    /// Fused Phase 1 + Phase 2 + deferred-fold Karatsuba block-weight multiply-accumulate directly
    /// into `acc` (no `Scratch::out` materialization, and `fold`+`times_x512`+`reduce` run once per layer).
    #[cfg(all(target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq"))]
    pub fn block_sums_weighted(&self, s: &mut Scratch, block: &[u64], w: F128, acc: &mut WeightedAcc) {
        let n_active = self.matrices.len();
        if n_active == 0 || w.is_zero() {
            return;
        }
        self.stage(block, s.staged_mut(), n_active);
        self.accumulate_and_weight(s.staged_slice(), n_active, w, acc);
    }

    /// Phase 1: every active lane byte's column bytes into `staged[staged_index(r, a, n_active)]`.
    #[cfg(not(all(target_feature = "avx512f", target_feature = "avx512bw")))]
    fn stage(&self, block: &[u64], staged: &mut [V], n_active: usize) {
        assert!(staged.len() >= STAGED * n_active);
        // SAFETY: AVX2 is enabled at compile time.
        let mut values = [[[unsafe { _mm256_setzero_si256() }; POINTS]; 8]; 5];
        let mut a = 0;
        for &(y, zb, mask) in &self.row_bytes {
            let (y, zb) = (y as usize, zb as usize);
            for (x, lane) in values.iter_mut().enumerate() {
                for (k, v) in lane.iter_mut().enumerate() {
                    *v = evaluate(words(block, 64 * (x + 5 * y) + 8 * zb + k));
                }
            }
            for x in (0..5).filter(|x| mask >> x & 1 == 1) {
                assert!(a < n_active, "one staged column per active lane byte");
                // SAFETY: AVX2 and GFNI are enabled at compile time; `a < n_active` (asserted) and
                // `stage_lane_byte` writes registers `r < STAGED` only (`8 * 5 + 7`), so every store
                // is inside `staged` (asserted size).
                unsafe {
                    Self::stage_lane_byte(
                        [&values[x], &values[(x + 1) % 5], &values[(x + 2) % 5]],
                        staged.as_mut_ptr(),
                        a,
                        n_active,
                    )
                };
                a += 1;
            }
        }
        // Phase 2 reads every active lane byte's registers: none may be left from another block.
        assert_eq!(a, n_active, "every active lane byte staged");
    }

    /// Transpose the eight binary positions just once, before expanding each
    /// 16-bit pack to six residues. Each output ZMM carries ONE point and
    /// eight packs. The outer product and block weighting are independent
    /// for each column bit, so only unpack (once per layer) needs the order.
    /// The fifty-line layout follows our local R11B experiment.
    #[cfg(all(target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq"))]
    #[inline(never)]
    fn stage_dense(block: &[u64], staged: &mut [V]) {
        const N: usize = BITS / 8;
        const _: () = assert!(N == 200 && PACKS == 32 && POINTS == 6 && BLOCK_WORDS == 8);
        assert!(block.len() >= BITS * BLOCK_WORDS && staged.len() >= N * STAGED);
        // SAFETY: compiled with AVX-512F/BW and GFNI. Loads cover the eight
        // words of position 64*(5*y+x)+8*z+k < BITS. Each store spans two Vs.
        // AT47 packs each eight-column group as [parity][quadrant][u]
        // with dimensions 2 x 16 x 50. Each quadrant covers ten consecutive
        // five-lane groups, so row.add(x) stays in a single fifty-line run.
        unsafe {
            let bt = _mm512_set1_epi64(BIT_TRANSPOSE);
            let dst = staged.as_mut_ptr().cast::<__m512i>();
            for yz in 0..40 {
                let first = (yz / 8) * 320 + (yz % 8) * 8;
                // Eight qwords of t[p] contain alternating low and high bytes
                // of pack p+8*l, l=0..3. Each qword is in position order.
                // Materialize each completed column by value. Keeping five
                // separate arrays avoids an extra copy into a packed tile.
                macro_rules! column {
                    ($x:literal) => {{
                        let src = block.as_ptr().add((first + 64*$x) * BLOCK_WORDS);
                        let r: [__m512i; 8] = std::array::from_fn(|k| _mm512_loadu_si512(src.add(8*k).cast()));
                        core::hint::black_box(interleave_planes!(
                            r, _mm512_unpacklo_epi8, _mm512_unpackhi_epi8,
                            _mm512_unpacklo_epi16, _mm512_unpackhi_epi16,
                            _mm512_unpacklo_epi32, _mm512_unpackhi_epi32
                        ))
                    }};
                }
                let cols = [&column!(0), &column!(1), &column!(2), &column!(3), &column!(4)];
                for j in 0..4 {
                    // R12: split the 40 cache lines of a later strip into four
                    // groups of ten. The bounds keep every hint inside this
                    // block, even at the final lane of the last row.
                    if yz + 2 < 40 {
                        let next = ((yz + 2) / 8) * 320 + ((yz + 2) % 8) * 8;
                        for x in 0..5 {
                            for k in 2 * j..2 * j + 2 {
                                _mm_prefetch::<_MM_HINT_T0>(block.as_ptr().add((next + 64*x + k) * BLOCK_WORDS).cast());
                            }
                        }
                    }
                    let inputs: [[__m512i; 2]; 5] = cols.map(|t| {
                        [
                            _mm512_unpacklo_epi64(t[2*j], t[2*j+1]),
                            _mm512_unpackhi_epi64(t[2*j], t[2*j+1]),
                        ]
                    });
                    for i in 0..POINTS {
                        let lo = _mm512_set1_epi64(EVAL[0][i] as i64);
                        let hi = _mm512_set1_epi64(EVAL[1][i] as i64);
                        let e = inputs.map(|[a,b]| _mm512_xor_si512(
                            _mm512_gf2p8affine_epi64_epi8(a, lo, 0),
                            _mm512_gf2p8affine_epi64_epi8(b, hi, 0),
                        ));
                        let col = 4*i + j;
                        let offset = tiled_line(col, 5 * yz);
                        let row = dst.add(offset);
                        for x in 0..5 {
                            let c = e[(x+2)%5];
                            let p = _mm512_ternarylogic_epi64::<0x96>(
                                e[x], c, _mm512_gf2p8mul_epi8(e[(x+1)%5], c),
                            );
                            _mm512_storeu_si512(row.add(x), _mm512_gf2p8affine_epi64_epi8(bt, p, 0));
                        }
                    }
                }
            }
        }
    }

    #[cfg(all(target_feature = "avx512f", target_feature = "avx512bw"))]
    #[inline(always)]
    fn use_early(&self, n: usize) -> bool {
        #[cfg(target_feature = "vpclmulqdq")]
        { n == 200 && !self.panels_at47.is_empty() && !prod_eval_v2_enabled() }
        #[cfg(not(target_feature = "vpclmulqdq"))]
        { let _ = n; false }
    }

    /// Phase 1 with AVX-512 (lvm6 `wide-stage`): [`Self::stage_lane_byte`]'s registers two points at a time, a
    /// point to each 256-bit half (the byte unpacks act per 128-bit lane, so each half is the 256-bit form's
    /// register), and each pair of registers stored with one 512-bit store ([`staged_index`]).
    #[cfg(all(target_feature = "avx512f", target_feature = "avx512bw"))]
    fn stage(&self, block: &[u64], staged: &mut [V], n_active: usize) {
        if prod_eval_v2_enabled() {
            self.stage_with::<true>(block, staged, n_active);
        } else if self.use_early(n_active) {
            #[cfg(target_feature = "vpclmulqdq")]
            Self::stage_dense(block, staged);
            #[cfg(not(target_feature = "vpclmulqdq"))]
            unreachable!();
        } else {
            self.stage_with::<false>(block, staged, n_active);
        }
    }

    #[cfg(all(target_feature = "avx512f", target_feature = "avx512bw"))]
    fn stage_with<const V2: bool>(&self, block: &[u64], staged: &mut [V], n_active: usize) {
        #[cfg(target_feature = "vpclmulqdq")]
        if n_active == 200 && !self.panels_at47.is_empty() {
            self.stage_regular::<V2, true>(block, staged, n_active);
            return;
        }
        self.stage_regular::<V2, false>(block, staged, n_active);
    }

    #[cfg(all(target_feature = "avx512f", target_feature = "avx512bw"))]
    fn stage_regular<const V2: bool, const TILED: bool>(&self, block: &[u64], staged: &mut [V], n_active: usize) {
        assert!(staged.len() >= STAGED * n_active);
        let mut values = [core::mem::MaybeUninit::<[[__m512i; POINTS / 2]; 8]>::uninit(); 5];
        let mut a = 0;
        for &(y, zb, mask) in &self.row_bytes {
            let (y, zb) = (y as usize, zb as usize);
            // Each active lane `x` reads lanes `x`, `(x + 1) % 5`, and `(x + 2) % 5`.
            let need = (mask | (mask << 1) | (mask >> 4) | (mask << 2) | (mask >> 3)) & 0x1f;
            for x in 0..5 {
                if need >> x & 1 == 1 {
                    values[x].write(std::array::from_fn(|k| {
                        let w = words(block, 64 * (x + 5 * y) + 8 * zb + k);
                        if V2 { evaluate512_v2(w) } else { evaluate512_v1(w) }
                    }));
                }
            }
            for x in (0..5).filter(|x| mask >> x & 1 == 1) {
                assert!(a < n_active, "one staged column per active lane byte");
                // SAFETY: AVX-512F/BW and GFNI; `need` covers `x`, `(x + 1) % 5`, `(x + 2) % 5`
                // whenever bit `x` of `mask` is set, so those entries were initialized just above;
                // `a < n_active` (asserted) and stores stay inside `staged` (asserted size).
                unsafe {
                    Self::stage_lane_byte512::<TILED>(
                        [
                            values[x].assume_init_ref(),
                            values[(x + 1) % 5].assume_init_ref(),
                            values[(x + 2) % 5].assume_init_ref(),
                        ],
                        staged.as_mut_ptr(),
                        a,
                        n_active,
                    )
                };
                a += 1;
            }
        }
        assert_eq!(a, n_active, "every active lane byte staged");
    }

    /// [`Self::stage_lane_byte`] with points `2 h`, `2 h + 1` in the halves of `e[f][k][h]`.
    ///
    /// # Safety
    /// AVX-512F/BW and GFNI; `staged + staged_index(r, a, n_active)` writable for `r < STAGED`.
    #[cfg(all(target_feature = "avx512f", target_feature = "avx512bw"))]
    #[inline(always)]
    unsafe fn stage_lane_byte512<const TILED: bool>(e: [&[[__m512i; POINTS / 2]; 8]; 3], staged: *mut V, a: usize, n_active: usize) {
        unsafe {
            let bit_transpose = _mm512_set1_epi64(BIT_TRANSPOSE);
            for h in 0..POINTS / 2 {
                let p: [__m512i; 8] = std::array::from_fn(|k| {
                    let (a, b, c) = (e[0][k][h], e[1][k][h], e[2][k][h]);
                    _mm512_ternarylogic_epi64::<0x96>(a, c, _mm512_gf2p8mul_epi8(b, c))
                });
                let w = interleave_planes!(
                    p,
                    _mm512_unpacklo_epi8,
                    _mm512_unpackhi_epi8,
                    _mm512_unpacklo_epi16,
                    _mm512_unpackhi_epi16,
                    _mm512_unpacklo_epi32,
                    _mm512_unpackhi_epi32
                );
                for (j, w) in w.into_iter().enumerate() {
                    // registers `16 h + j` (low half) and `16 h + 8 + j` (high half), adjacent
                    _mm512_storeu_si512(
                        staged.add(if TILED {
                            2 * tiled_line(8*h + j, a)
                        } else {
                            staged_index(16*h + j, a, n_active)
                        }).cast(),
                        _mm512_gf2p8affine_epi64_epi8(bit_transpose, w, 0),
                    );
                }
            }
        }
    }

    /// The column bytes of one lane byte's products, from the values of its three factors'
    /// embeddings (`e[f][k][i]`: factor `f`, position `k`, point `i`): register `8 i + j` holds, in
    /// qword `2 l + d`, the column byte of each bit of the products' values at point `i` for the
    /// pack at byte `16 l + 2 j + d` of a value register ([`SLOT`]).
    ///
    /// # Safety
    /// AVX2 and GFNI; `staged + staged_index(r, a, n_active)` writable for `r < STAGED`.
    #[cfg_attr(all(target_feature = "avx512f", target_feature = "avx512bw"), allow(dead_code))]
    #[inline(always)]
    unsafe fn stage_lane_byte(e: [&[[V; POINTS]; 8]; 3], staged: *mut V, a: usize, n_active: usize) {
        unsafe {
            let bit_transpose = _mm256_set1_epi64x(BIT_TRANSPOSE);
            for i in 0..POINTS {
                // `(a + c) / O + (b * c) / O^2` at point `i`, per position.
                let p: [V; 8] = std::array::from_fn(|k| {
                    let (a, b, c) = (e[0][k][i], e[1][k][i], e[2][k][i]);
                    _mm256_xor_si256(_mm256_xor_si256(a, c), _mm256_gf2p8mul_epi8(b, c))
                });
                // 8x32 byte transpose: qword `d` of lane `l` of `w[j]` holds byte `16 l + 2 j + d` of each position.
                let w = interleave_planes!(
                    p,
                    _mm256_unpacklo_epi8,
                    _mm256_unpackhi_epi8,
                    _mm256_unpacklo_epi16,
                    _mm256_unpackhi_epi16,
                    _mm256_unpacklo_epi32,
                    _mm256_unpackhi_epi32
                );
                for (j, w) in w.into_iter().enumerate() {
                    *staged.add(staged_index(8 * i + j, a, n_active)) =
                        _mm256_gf2p8affine_epi64_epi8(bit_transpose, w, 0);
                }
            }
        }
    }

    /// Phase 2: per staged register, every active lane byte through its 16 matrices, eight
    /// accumulators at a time in registers.
    #[cfg(not(all(target_feature = "avx512f", target_feature = "avx512bw")))]
    fn accumulate(&self, staged: &[V], n_active: usize, acc: &mut [[V; WEIGHT_BYTES]; STAGED]) {
        assert!(staged.len() >= STAGED * n_active);
        for (r, acc) in acc.iter_mut().enumerate() {
            for b0 in (0..WEIGHT_BYTES).step_by(8) {
                // SAFETY: AVX2 and GFNI are enabled at compile time (module cfg), and
                // `staged_index(r, a, n_active) < STAGED * n_active <= staged.len()` (asserted).
                unsafe {
                    let mut a8 = [_mm256_setzero_si256(); 8];
                    for (a, m) in self.matrices.iter().enumerate() {
                        let column = staged.get_unchecked(staged_index(r, a, n_active));
                        for (o, ao) in a8.iter_mut().enumerate() {
                            let g = _mm256_gf2p8affine_epi64_epi8(*column, _mm256_set1_epi64x(m[b0 + o] as i64), 0);
                            *ao = _mm256_xor_si256(*ao, g);
                        }
                    }
                    for o in 0..8 {
                        acc[b0 + o] = a8[o];
                    }
                }
            }
        }
    }

    /// Phase 2 with AVX-512: processes two staged register pairs (128 bytes) per weight matrix broadcast
    /// across 8 weight bytes at a time, halving matrix loads/broadcasts, then transposes straight into `out`.
    #[cfg(all(target_feature = "avx512f", target_feature = "avx512bw"))]
    #[allow(dead_code)]
    fn accumulate_and_store(&self, staged: &[V], n_active: usize, out: &mut [[u64; 2]; PAYLOAD_BITS]) {
        assert!(staged.len() >= STAGED * n_active);
        let matrices = &self.matrices;
        let mut pair = 0;
        while pair + 1 < STAGED / 2 {
            let r0 = 16 * (pair / 8) + pair % 8;
            let r1 = 16 * ((pair + 1) / 8) + (pair + 1) % 8;
            // SAFETY: AVX-512F/BW and GFNI are enabled at compile time; bounds asserted above.
            unsafe {
                let bc = |m: u64| _mm512_set1_epi64(m as i64);
                let mut sums0 = [_mm512_setzero_si512(); WEIGHT_BYTES];
                let mut sums1 = [_mm512_setzero_si512(); WEIGHT_BYTES];
                for b0 in (0..WEIGHT_BYTES).step_by(8) {
                    let mut s0 = [_mm512_setzero_si512(); 8];
                    let mut s1 = [_mm512_setzero_si512(); 8];
                    let mut a = 0;
                    while a + 1 < n_active {
                        let c00 = _mm512_loadu_si512(staged.as_ptr().add(staged_index(r0, a, n_active)).cast());
                        let c01 = _mm512_loadu_si512(staged.as_ptr().add(staged_index(r0, a + 1, n_active)).cast());
                        let c10 = _mm512_loadu_si512(staged.as_ptr().add(staged_index(r1, a, n_active)).cast());
                        let c11 = _mm512_loadu_si512(staged.as_ptr().add(staged_index(r1, a + 1, n_active)).cast());
                        let (m0, m1) = (&matrices[a], &matrices[a + 1]);
                        for o in 0..8 {
                            let bm0 = bc(m0[b0 + o]);
                            let bm1 = bc(m1[b0 + o]);
                            s0[o] = _mm512_ternarylogic_epi64::<0x96>(
                                s0[o],
                                _mm512_gf2p8affine_epi64_epi8::<0>(c00, bm0),
                                _mm512_gf2p8affine_epi64_epi8::<0>(c01, bm1),
                            );
                            s1[o] = _mm512_ternarylogic_epi64::<0x96>(
                                s1[o],
                                _mm512_gf2p8affine_epi64_epi8::<0>(c10, bm0),
                                _mm512_gf2p8affine_epi64_epi8::<0>(c11, bm1),
                            );
                        }
                        a += 2;
                    }
                    if a < n_active {
                        let c00 = _mm512_loadu_si512(staged.as_ptr().add(staged_index(r0, a, n_active)).cast());
                        let c10 = _mm512_loadu_si512(staged.as_ptr().add(staged_index(r1, a, n_active)).cast());
                        let m0 = &matrices[a];
                        for o in 0..8 {
                            let bm0 = bc(m0[b0 + o]);
                            s0[o] = _mm512_xor_si512(s0[o], _mm512_gf2p8affine_epi64_epi8::<0>(c00, bm0));
                            s1[o] = _mm512_xor_si512(s1[o], _mm512_gf2p8affine_epi64_epi8::<0>(c10, bm0));
                        }
                    }
                    for o in 0..8 {
                        sums0[b0 + o] = s0[o];
                        sums1[b0 + o] = s1[o];
                    }
                }
                primitives::bits::transpose_bytes16x16_per_lane512(&mut sums0);
                for (k, &sum) in sums0.iter().enumerate() {
                    _mm_storeu_si128(out[32 * r0 + k].as_mut_ptr().cast(), _mm512_castsi512_si128(sum));
                    _mm_storeu_si128(out[32 * r0 + 16 + k].as_mut_ptr().cast(), _mm512_extracti32x4_epi32::<1>(sum));
                    _mm_storeu_si128(out[32 * (r0 + 8) + k].as_mut_ptr().cast(), _mm512_extracti32x4_epi32::<2>(sum));
                    _mm_storeu_si128(out[32 * (r0 + 8) + 16 + k].as_mut_ptr().cast(), _mm512_extracti32x4_epi32::<3>(sum));
                }
                primitives::bits::transpose_bytes16x16_per_lane512(&mut sums1);
                for (k, &sum) in sums1.iter().enumerate() {
                    _mm_storeu_si128(out[32 * r1 + k].as_mut_ptr().cast(), _mm512_castsi512_si128(sum));
                    _mm_storeu_si128(out[32 * r1 + 16 + k].as_mut_ptr().cast(), _mm512_extracti32x4_epi32::<1>(sum));
                    _mm_storeu_si128(out[32 * (r1 + 8) + k].as_mut_ptr().cast(), _mm512_extracti32x4_epi32::<2>(sum));
                    _mm_storeu_si128(out[32 * (r1 + 8) + 16 + k].as_mut_ptr().cast(), _mm512_extracti32x4_epi32::<3>(sum));
                }
            }
            pair += 2;
        }
    }

    /// Inner 2-pair × 8-weight-byte GFNI outer-product loop using EVEX `{1to8}` memory-operand
    /// broadcasts (zero `vpbroadcastq` instructions, 24 ZMMs, zero spills, preserves 12× matrix reuse).
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw", target_feature = "gfni"))]
    #[inline(always)]
    unsafe fn accum_2x8_bcst(
        p0: *const __m512i,
        p1: *const __m512i,
        m: *const u64,
        n_active: usize,
        s0: *mut __m512i,
        s1: *mut __m512i,
    ) {
        // SAFETY: AVX-512F/BW and GFNI are enabled; `p0`/`p1` cover `n_active` ZMMs and `m` covers
        // `n_active` rows strided by 128 bytes with 8 contiguous u64s at offset 0..64.
        unsafe {
            core::arch::asm!(
                "vpxord %xmm0, %xmm0, %xmm0",
                "vpxord %xmm1, %xmm1, %xmm1",
                "vpxord %xmm2, %xmm2, %xmm2",
                "vpxord %xmm3, %xmm3, %xmm3",
                "vpxord %xmm4, %xmm4, %xmm4",
                "vpxord %xmm5, %xmm5, %xmm5",
                "vpxord %xmm6, %xmm6, %xmm6",
                "vpxord %xmm7, %xmm7, %xmm7",
                "vpxord %xmm8, %xmm8, %xmm8",
                "vpxord %xmm9, %xmm9, %xmm9",
                "vpxord %xmm10, %xmm10, %xmm10",
                "vpxord %xmm11, %xmm11, %xmm11",
                "vpxord %xmm12, %xmm12, %xmm12",
                "vpxord %xmm13, %xmm13, %xmm13",
                "vpxord %xmm14, %xmm14, %xmm14",
                "vpxord %xmm15, %xmm15, %xmm15",
                "cmp $2, {n}",
                "jb 3f",
                ".p2align 4",
                "2:",
                "vmovdqu64 ({p0}), %zmm16",
                "vmovdqu64 64({p0}), %zmm17",
                "vmovdqu64 ({p1}), %zmm18",
                "vmovdqu64 64({p1}), %zmm19",
                // o = 0
                "vgf2p8affineqb $0, 0({m}){{1to8}}, %zmm16, %zmm20",
                "vgf2p8affineqb $0, 128({m}){{1to8}}, %zmm17, %zmm21",
                "vgf2p8affineqb $0, 0({m}){{1to8}}, %zmm18, %zmm22",
                "vgf2p8affineqb $0, 128({m}){{1to8}}, %zmm19, %zmm23",
                "vpternlogq $0x96, %zmm21, %zmm20, %zmm0",
                "vpternlogq $0x96, %zmm23, %zmm22, %zmm8",
                // o = 1
                "vgf2p8affineqb $0, 8({m}){{1to8}}, %zmm16, %zmm20",
                "vgf2p8affineqb $0, 136({m}){{1to8}}, %zmm17, %zmm21",
                "vgf2p8affineqb $0, 8({m}){{1to8}}, %zmm18, %zmm22",
                "vgf2p8affineqb $0, 136({m}){{1to8}}, %zmm19, %zmm23",
                "vpternlogq $0x96, %zmm21, %zmm20, %zmm1",
                "vpternlogq $0x96, %zmm23, %zmm22, %zmm9",
                // o = 2
                "vgf2p8affineqb $0, 16({m}){{1to8}}, %zmm16, %zmm20",
                "vgf2p8affineqb $0, 144({m}){{1to8}}, %zmm17, %zmm21",
                "vgf2p8affineqb $0, 16({m}){{1to8}}, %zmm18, %zmm22",
                "vgf2p8affineqb $0, 144({m}){{1to8}}, %zmm19, %zmm23",
                "vpternlogq $0x96, %zmm21, %zmm20, %zmm2",
                "vpternlogq $0x96, %zmm23, %zmm22, %zmm10",
                // o = 3
                "vgf2p8affineqb $0, 24({m}){{1to8}}, %zmm16, %zmm20",
                "vgf2p8affineqb $0, 152({m}){{1to8}}, %zmm17, %zmm21",
                "vgf2p8affineqb $0, 24({m}){{1to8}}, %zmm18, %zmm22",
                "vgf2p8affineqb $0, 152({m}){{1to8}}, %zmm19, %zmm23",
                "vpternlogq $0x96, %zmm21, %zmm20, %zmm3",
                "vpternlogq $0x96, %zmm23, %zmm22, %zmm11",
                // o = 4
                "vgf2p8affineqb $0, 32({m}){{1to8}}, %zmm16, %zmm20",
                "vgf2p8affineqb $0, 160({m}){{1to8}}, %zmm17, %zmm21",
                "vgf2p8affineqb $0, 32({m}){{1to8}}, %zmm18, %zmm22",
                "vgf2p8affineqb $0, 160({m}){{1to8}}, %zmm19, %zmm23",
                "vpternlogq $0x96, %zmm21, %zmm20, %zmm4",
                "vpternlogq $0x96, %zmm23, %zmm22, %zmm12",
                // o = 5
                "vgf2p8affineqb $0, 40({m}){{1to8}}, %zmm16, %zmm20",
                "vgf2p8affineqb $0, 168({m}){{1to8}}, %zmm17, %zmm21",
                "vgf2p8affineqb $0, 40({m}){{1to8}}, %zmm18, %zmm22",
                "vgf2p8affineqb $0, 168({m}){{1to8}}, %zmm19, %zmm23",
                "vpternlogq $0x96, %zmm21, %zmm20, %zmm5",
                "vpternlogq $0x96, %zmm23, %zmm22, %zmm13",
                // o = 6
                "vgf2p8affineqb $0, 48({m}){{1to8}}, %zmm16, %zmm20",
                "vgf2p8affineqb $0, 176({m}){{1to8}}, %zmm17, %zmm21",
                "vgf2p8affineqb $0, 48({m}){{1to8}}, %zmm18, %zmm22",
                "vgf2p8affineqb $0, 176({m}){{1to8}}, %zmm19, %zmm23",
                "vpternlogq $0x96, %zmm21, %zmm20, %zmm6",
                "vpternlogq $0x96, %zmm23, %zmm22, %zmm14",
                // o = 7
                "vgf2p8affineqb $0, 56({m}){{1to8}}, %zmm16, %zmm20",
                "vgf2p8affineqb $0, 184({m}){{1to8}}, %zmm17, %zmm21",
                "vgf2p8affineqb $0, 56({m}){{1to8}}, %zmm18, %zmm22",
                "vgf2p8affineqb $0, 184({m}){{1to8}}, %zmm19, %zmm23",
                "vpternlogq $0x96, %zmm21, %zmm20, %zmm7",
                "vpternlogq $0x96, %zmm23, %zmm22, %zmm15",
                "add $128, {p0}",
                "add $128, {p1}",
                "add $256, {m}",
                "sub $2, {n}",
                "cmp $2, {n}",
                "jae 2b",
                "3:",
                "test {n}, {n}",
                "jz 4f",
                "vmovdqu64 ({p0}), %zmm16",
                "vmovdqu64 ({p1}), %zmm18",
                "vgf2p8affineqb $0, 0({m}){{1to8}}, %zmm16, %zmm20",
                "vgf2p8affineqb $0, 0({m}){{1to8}}, %zmm18, %zmm22",
                "vpxorq %zmm20, %zmm0, %zmm0",
                "vpxorq %zmm22, %zmm8, %zmm8",
                "vgf2p8affineqb $0, 8({m}){{1to8}}, %zmm16, %zmm20",
                "vgf2p8affineqb $0, 8({m}){{1to8}}, %zmm18, %zmm22",
                "vpxorq %zmm20, %zmm1, %zmm1",
                "vpxorq %zmm22, %zmm9, %zmm9",
                "vgf2p8affineqb $0, 16({m}){{1to8}}, %zmm16, %zmm20",
                "vgf2p8affineqb $0, 16({m}){{1to8}}, %zmm18, %zmm22",
                "vpxorq %zmm20, %zmm2, %zmm2",
                "vpxorq %zmm22, %zmm10, %zmm10",
                "vgf2p8affineqb $0, 24({m}){{1to8}}, %zmm16, %zmm20",
                "vgf2p8affineqb $0, 24({m}){{1to8}}, %zmm18, %zmm22",
                "vpxorq %zmm20, %zmm3, %zmm3",
                "vpxorq %zmm22, %zmm11, %zmm11",
                "vgf2p8affineqb $0, 32({m}){{1to8}}, %zmm16, %zmm20",
                "vgf2p8affineqb $0, 32({m}){{1to8}}, %zmm18, %zmm22",
                "vpxorq %zmm20, %zmm4, %zmm4",
                "vpxorq %zmm22, %zmm12, %zmm12",
                "vgf2p8affineqb $0, 40({m}){{1to8}}, %zmm16, %zmm20",
                "vgf2p8affineqb $0, 40({m}){{1to8}}, %zmm18, %zmm22",
                "vpxorq %zmm20, %zmm5, %zmm5",
                "vpxorq %zmm22, %zmm13, %zmm13",
                "vgf2p8affineqb $0, 48({m}){{1to8}}, %zmm16, %zmm20",
                "vgf2p8affineqb $0, 48({m}){{1to8}}, %zmm18, %zmm22",
                "vpxorq %zmm20, %zmm6, %zmm6",
                "vpxorq %zmm22, %zmm14, %zmm14",
                "vgf2p8affineqb $0, 56({m}){{1to8}}, %zmm16, %zmm20",
                "vgf2p8affineqb $0, 56({m}){{1to8}}, %zmm18, %zmm22",
                "vpxorq %zmm20, %zmm7, %zmm7",
                "vpxorq %zmm22, %zmm15, %zmm15",
                "4:",
                "vmovdqu64 %zmm0, 0({s0})",
                "vmovdqu64 %zmm1, 64({s0})",
                "vmovdqu64 %zmm2, 128({s0})",
                "vmovdqu64 %zmm3, 192({s0})",
                "vmovdqu64 %zmm4, 256({s0})",
                "vmovdqu64 %zmm5, 320({s0})",
                "vmovdqu64 %zmm6, 384({s0})",
                "vmovdqu64 %zmm7, 448({s0})",
                "vmovdqu64 %zmm8, 0({s1})",
                "vmovdqu64 %zmm9, 64({s1})",
                "vmovdqu64 %zmm10, 128({s1})",
                "vmovdqu64 %zmm11, 192({s1})",
                "vmovdqu64 %zmm12, 256({s1})",
                "vmovdqu64 %zmm13, 320({s1})",
                "vmovdqu64 %zmm14, 384({s1})",
                "vmovdqu64 %zmm15, 448({s1})",
                p0 = inout(reg) p0 => _,
                p1 = inout(reg) p1 => _,
                m = inout(reg) m => _,
                n = inout(reg) n_active => _,
                s0 = in(reg) s0,
                s1 = in(reg) s1,
                out("zmm0") _, out("zmm1") _, out("zmm2") _, out("zmm3") _,
                out("zmm4") _, out("zmm5") _, out("zmm6") _, out("zmm7") _,
                out("zmm8") _, out("zmm9") _, out("zmm10") _, out("zmm11") _,
                out("zmm12") _, out("zmm13") _, out("zmm14") _, out("zmm15") _,
                out("zmm16") _, out("zmm17") _, out("zmm18") _, out("zmm19") _,
                out("zmm20") _, out("zmm21") _, out("zmm22") _, out("zmm23") _,
                options(att_syntax, nostack),
            );
        }
    }

    /// View the byte maps as 16 x 200 and the staged pairs as 200 x 24.
    /// Strassen's seven products work here because a zero-bias GFNI
    /// instruction is bilinear over F2 in the map and the staged bytes.
    /// All blocks in the layer share these left operands.
    #[cfg(all(target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq"))]
    fn pack_panels(matrices: &[[u64; 16]]) -> Vec<[u64; 8]> {
        if matrices.len() != 200 {
            return Vec::new();
        }
        let mut panels = vec![[0; 8]; 700];
        for i in 0..100 {
            for k in 0..8 {
                let (a, b) = (matrices[i][k], matrices[i + 100][k]);
                let (c, d) = (matrices[i][k + 8], matrices[i + 100][k + 8]);
                for (t, value) in [c ^ d, d, b ^ d, a ^ b, a, c ^ a, a ^ d].into_iter().enumerate() {
                    panels[100 * t + i][k] = value;
                }
            }
        }
        panels
    }

    /// Dense specialization of accum_2x8_bcst. Two staged columns, 100
    /// terms, eight tightly packed weight maps per term. A mixed right
    /// operand adds one load-XOR per eight GFNI instructions.
    #[cfg(all(target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq"))]
    #[inline(always)]
    unsafe fn dense_panel<const MIX: bool>(
        p0: *const __m512i,
        p1: *const __m512i,
        offset: usize,
        m: *const u64,
        s0: *mut __m512i,
        s1: *mut __m512i,
    ) {
        // SAFETY: p0 and p1 each cover 100 unaligned ZMMs, also at
        // +offset bytes when MIX. m covers 800 words. Each destination
        // receives eight ZMMs and does not overlap either input.
        unsafe {
            core::arch::asm!(
                "vpxord %xmm0, %xmm0, %xmm0",
                "vpxord %xmm1, %xmm1, %xmm1",
                "vpxord %xmm2, %xmm2, %xmm2",
                "vpxord %xmm3, %xmm3, %xmm3",
                "vpxord %xmm4, %xmm4, %xmm4",
                "vpxord %xmm5, %xmm5, %xmm5",
                "vpxord %xmm6, %xmm6, %xmm6",
                "vpxord %xmm7, %xmm7, %xmm7",
                "vpxord %xmm8, %xmm8, %xmm8",
                "vpxord %xmm9, %xmm9, %xmm9",
                "vpxord %xmm10, %xmm10, %xmm10",
                "vpxord %xmm11, %xmm11, %xmm11",
                "vpxord %xmm12, %xmm12, %xmm12",
                "vpxord %xmm13, %xmm13, %xmm13",
                "vpxord %xmm14, %xmm14, %xmm14",
                "vpxord %xmm15, %xmm15, %xmm15",
                ".p2align 4",
                "2:",
                "vmovdqu64 ({p0}), %zmm16",
                "vmovdqu64 64({p0}), %zmm17",
                "vmovdqu64 ({p1}), %zmm18",
                "vmovdqu64 64({p1}), %zmm19",
                ".if {mix}",
                "vpxorq ({p0},{offset}), %zmm16, %zmm16",
                "vpxorq 64({p0},{offset}), %zmm17, %zmm17",
                "vpxorq ({p1},{offset}), %zmm18, %zmm18",
                "vpxorq 64({p1},{offset}), %zmm19, %zmm19",
                ".endif",
                // o = 0
                "vgf2p8affineqb $0, 0({m}){{1to8}}, %zmm16, %zmm20",
                "vgf2p8affineqb $0, 64({m}){{1to8}}, %zmm17, %zmm21",
                "vgf2p8affineqb $0, 0({m}){{1to8}}, %zmm18, %zmm22",
                "vgf2p8affineqb $0, 64({m}){{1to8}}, %zmm19, %zmm23",
                "vpternlogq $0x96, %zmm21, %zmm20, %zmm0",
                "vpternlogq $0x96, %zmm23, %zmm22, %zmm8",
                // o = 1
                "vgf2p8affineqb $0, 8({m}){{1to8}}, %zmm16, %zmm20",
                "vgf2p8affineqb $0, 72({m}){{1to8}}, %zmm17, %zmm21",
                "vgf2p8affineqb $0, 8({m}){{1to8}}, %zmm18, %zmm22",
                "vgf2p8affineqb $0, 72({m}){{1to8}}, %zmm19, %zmm23",
                "vpternlogq $0x96, %zmm21, %zmm20, %zmm1",
                "vpternlogq $0x96, %zmm23, %zmm22, %zmm9",
                // o = 2
                "vgf2p8affineqb $0, 16({m}){{1to8}}, %zmm16, %zmm20",
                "vgf2p8affineqb $0, 80({m}){{1to8}}, %zmm17, %zmm21",
                "vgf2p8affineqb $0, 16({m}){{1to8}}, %zmm18, %zmm22",
                "vgf2p8affineqb $0, 80({m}){{1to8}}, %zmm19, %zmm23",
                "vpternlogq $0x96, %zmm21, %zmm20, %zmm2",
                "vpternlogq $0x96, %zmm23, %zmm22, %zmm10",
                // o = 3
                "vgf2p8affineqb $0, 24({m}){{1to8}}, %zmm16, %zmm20",
                "vgf2p8affineqb $0, 88({m}){{1to8}}, %zmm17, %zmm21",
                "vgf2p8affineqb $0, 24({m}){{1to8}}, %zmm18, %zmm22",
                "vgf2p8affineqb $0, 88({m}){{1to8}}, %zmm19, %zmm23",
                "vpternlogq $0x96, %zmm21, %zmm20, %zmm3",
                "vpternlogq $0x96, %zmm23, %zmm22, %zmm11",
                // o = 4
                "vgf2p8affineqb $0, 32({m}){{1to8}}, %zmm16, %zmm20",
                "vgf2p8affineqb $0, 96({m}){{1to8}}, %zmm17, %zmm21",
                "vgf2p8affineqb $0, 32({m}){{1to8}}, %zmm18, %zmm22",
                "vgf2p8affineqb $0, 96({m}){{1to8}}, %zmm19, %zmm23",
                "vpternlogq $0x96, %zmm21, %zmm20, %zmm4",
                "vpternlogq $0x96, %zmm23, %zmm22, %zmm12",
                // o = 5
                "vgf2p8affineqb $0, 40({m}){{1to8}}, %zmm16, %zmm20",
                "vgf2p8affineqb $0, 104({m}){{1to8}}, %zmm17, %zmm21",
                "vgf2p8affineqb $0, 40({m}){{1to8}}, %zmm18, %zmm22",
                "vgf2p8affineqb $0, 104({m}){{1to8}}, %zmm19, %zmm23",
                "vpternlogq $0x96, %zmm21, %zmm20, %zmm5",
                "vpternlogq $0x96, %zmm23, %zmm22, %zmm13",
                // o = 6
                "vgf2p8affineqb $0, 48({m}){{1to8}}, %zmm16, %zmm20",
                "vgf2p8affineqb $0, 112({m}){{1to8}}, %zmm17, %zmm21",
                "vgf2p8affineqb $0, 48({m}){{1to8}}, %zmm18, %zmm22",
                "vgf2p8affineqb $0, 112({m}){{1to8}}, %zmm19, %zmm23",
                "vpternlogq $0x96, %zmm21, %zmm20, %zmm6",
                "vpternlogq $0x96, %zmm23, %zmm22, %zmm14",
                // o = 7
                "vgf2p8affineqb $0, 56({m}){{1to8}}, %zmm16, %zmm20",
                "vgf2p8affineqb $0, 120({m}){{1to8}}, %zmm17, %zmm21",
                "vgf2p8affineqb $0, 56({m}){{1to8}}, %zmm18, %zmm22",
                "vgf2p8affineqb $0, 120({m}){{1to8}}, %zmm19, %zmm23",
                "vpternlogq $0x96, %zmm21, %zmm20, %zmm7",
                "vpternlogq $0x96, %zmm23, %zmm22, %zmm15",
                "add $128, {p0}",
                "add $128, {p1}",
                "add $128, {m}",
                "dec {n}",
                "jnz 2b",
                "vmovdqu64 %zmm0, 0({s0})",
                "vmovdqu64 %zmm1, 64({s0})",
                "vmovdqu64 %zmm2, 128({s0})",
                "vmovdqu64 %zmm3, 192({s0})",
                "vmovdqu64 %zmm4, 256({s0})",
                "vmovdqu64 %zmm5, 320({s0})",
                "vmovdqu64 %zmm6, 384({s0})",
                "vmovdqu64 %zmm7, 448({s0})",
                "vmovdqu64 %zmm8, 0({s1})",
                "vmovdqu64 %zmm9, 64({s1})",
                "vmovdqu64 %zmm10, 128({s1})",
                "vmovdqu64 %zmm11, 192({s1})",
                "vmovdqu64 %zmm12, 256({s1})",
                "vmovdqu64 %zmm13, 320({s1})",
                "vmovdqu64 %zmm14, 384({s1})",
                "vmovdqu64 %zmm15, 448({s1})",
                p0 = inout(reg) p0 => _,
                p1 = inout(reg) p1 => _,
                m = inout(reg) m => _,
                n = inout(reg) 50usize => _,
                mix = const MIX as usize,
                offset = in(reg) offset,
                s0 = in(reg) s0,
                s1 = in(reg) s1,
                out("zmm0") _, out("zmm1") _, out("zmm2") _, out("zmm3") _,
                out("zmm4") _, out("zmm5") _, out("zmm6") _, out("zmm7") _,
                out("zmm8") _, out("zmm9") _, out("zmm10") _, out("zmm11") _,
                out("zmm12") _, out("zmm13") _, out("zmm14") _, out("zmm15") _,
                out("zmm16") _, out("zmm17") _, out("zmm18") _, out("zmm19") _,
                out("zmm20") _, out("zmm21") _, out("zmm22") _, out("zmm23") _,
                options(att_syntax, nostack),
            );
        }
    }

    #[cfg(all(target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq"))]
    #[cold]
    #[inline(never)]
    unsafe fn dense_sums(&self, p: *const __m512i) -> [[__m512i; 16]; 4] {
        // Four adjacent columns. The quadrants e,f,g,h start at ZMM
        // offsets 0,400,100,500. The other column is always 200 away.
        // SAFETY: caller supplies 800 consecutive staged ZMMs and the
        // seven packed panels. Each reduction writes both output rows.
        unsafe {
            let mut products = core::mem::MaybeUninit::<[[[__m512i; 8]; 2]; 7]>::uninit();
            let out = products.as_mut_ptr().cast::<__m512i>();
            let m = self.panels.as_ptr().cast::<u64>();
            // M2 M4 M7 M5 M3 M6 M1. Consecutive panels share a staged
            // quadrant, so the next scan can reuse the same 12,800 bytes.
            for (t, (start, delta)) in [(0, 0), (0, 100), (100, 400), (500, 0), (400, 100), (0, 400), (0, 500)]
                .into_iter().enumerate()
            {
                let q = p.add(start);
                let maps = m.add(t * 800);
                let dest = out.add(t * 16);
                if delta == 0 {
                    Self::dense_panel::<false>(q, q.add(200), 0, maps, dest, dest.add(8));
                } else {
                    Self::dense_panel::<true>(q, q.add(200), delta * 64, maps, dest, dest.add(8));
                }
            }
            let [m2, m4, m7, m5, m3, m6, m1] = products.assume_init_ref();
            let mut sums = [[_mm512_setzero_si512(); 16]; 4];
            for j in 0..2 {
                for k in 0..8 {
                    let x = _mm512_xor_si512(m1[j][k], m4[j][k]);
                    let y = _mm512_xor_si512(m1[j][k], m2[j][k]);
                    sums[j][k] = _mm512_ternarylogic_epi64::<0x96>(x, m5[j][k], m7[j][k]);
                    sums[j][k + 8] = _mm512_xor_si512(m2[j][k], m4[j][k]);
                    sums[j + 2][k] = _mm512_xor_si512(m3[j][k], m5[j][k]);
                    sums[j + 2][k + 8] = _mm512_ternarylogic_epi64::<0x96>(y, m3[j][k], m6[j][k]);
                }
            }
            sums
        }
    }

    /// Fused Phase 2 + `transpose_bytes16x16_per_lane512` + 4-wide Karatsuba CLMUL accumulation.
    /// Cold fallbacks (`PACK18=false`, Strassen, sparse `n_active != 200`) are outlined `#[cold] #[inline(never)]`
    /// so the hot AT47 `PACK18=true` path stays compact inside Zen-4's 32 KiB L1i cache (Dossier 106 Part 28C).
    #[cfg(all(target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq"))]
    fn accumulate_and_weight(&self, staged: &[V], n_active: usize, w: F128, acc: &mut WeightedAcc) {
        if pack18_prods_enabled() && n_active == 200 && !self.panels_at47.is_empty() {
            assert!(staged.len() >= STAGED * n_active);
            assert!(acc.slots.len() >= WeightedAcc::SLOTS);
            assert_eq!(self.panels_at47.len(), at47::PANEL_WORDS);
            // SAFETY: AVX-512F/BW/VPCLMULQDQ/GFNI enabled at compile time; bounds asserted above.
            unsafe {
                let [w0, w1] = w.to_limbs();
                let w0_v = _mm512_set1_epi64(w0 as i64);
                let w1_v = _mm512_set1_epi64(w1 as i64);
                let w_s = _mm512_set1_epi64((w0 ^ w1) as i64);
                for base in (0..24).step_by(8) {
                    let p = staged.as_ptr().add(2 * 200 * base).cast::<__m512i>();
                    at47::dense_sums_accum_split(
                        &self.panels_at47,
                        p,
                        w0_v,
                        w1_v,
                        w_s,
                        &mut acc.slots[16 * base..][..128],
                    );
                }
            }
            return;
        }
        if pack18_prods_enabled() {
            self.accumulate_and_weight_cold::<true>(staged, n_active, w, acc);
        } else {
            self.accumulate_and_weight_cold::<false>(staged, n_active, w, acc);
        }
    }

    #[cfg(all(target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq"))]
    #[cold]
    #[inline(never)]
    fn accumulate_and_weight_cold<const PACK18: bool>(
        &self,
        staged: &[V],
        n_active: usize,
        w: F128,
        acc: &mut WeightedAcc,
    ) {
        assert!(staged.len() >= STAGED * n_active);
        assert!(acc.slots.len() >= WeightedAcc::SLOTS);
        assert!(self.matrices.len() >= n_active);
        let matrices = &self.matrices;
        // SAFETY: AVX-512F/BW/VPCLMULQDQ/GFNI enabled at compile time; bounds asserted above.
        unsafe {
            let [w0, w1] = w.to_limbs();
            let w0_v = _mm512_set1_epi64(w0 as i64);
            let w1_v = _mm512_set1_epi64(w1 as i64);
            let w_v = _mm512_broadcast_i32x4(_mm_set_epi64x(w1 as i64, w0 as i64));
            let w_s = _mm512_set1_epi64((w0 ^ w1) as i64);
            if n_active == 200 {
                const { assert!(STAGED == 48 && WEIGHT_BYTES == 16) };
                if !self.panels_at47.is_empty() {
                    assert_eq!(self.panels_at47.len(), at47::PANEL_WORDS);
                    if PACK18 {
                        for base in (0..24).step_by(8) {
                            let p = staged.as_ptr().add(2 * 200 * base).cast::<__m512i>();
                            at47::dense_sums_accum_split(
                                &self.panels_at47,
                                p,
                                w0_v,
                                w1_v,
                                w_s,
                                &mut acc.slots[16 * base..][..128],
                            );
                        }
                    } else {
                        for base in (0..24).step_by(8) {
                            // Each parity occupies 800 ZMMs in this group.
                            // Each group covers 8 consecutive ZMM columns (1600 ZMMs).
                            let p = staged.as_ptr().add(2 * 200 * base).cast::<__m512i>();
                            let mut sums = at47::dense_sums(&self.panels_at47, p);
                            for (j, row) in sums.iter_mut().enumerate() {
                                primitives::bits::transpose_bytes16x16_per_lane512(row);
                                let dst = &mut acc.slots[16 * (base + j)..][..16];
                                for k in 0..16 {
                                    let v = row[k];
                                    let vs = _mm512_xor_si512(v, _mm512_shuffle_epi32::<0x4E>(v));
                                    dst[k][0] = _mm512_xor_si512(dst[k][0], _mm512_clmulepi64_epi128::<0x00>(v, w_v));
                                    dst[k][1] = _mm512_xor_si512(dst[k][1], _mm512_clmulepi64_epi128::<0x11>(v, w_v));
                                    dst[k][2] = _mm512_xor_si512(dst[k][2], _mm512_clmulepi64_epi128::<0x00>(vs, w_s));
                                }
                            }
                        }
                    }
                    return;
                }
                assert_eq!(self.panels.len(), 700);
                for base in (0..24).step_by(4) {
                    // Each parity occupies 800 ZMMs in this group.
                    // Each pair holds two Vs and all assembly loads are unaligned.
                    let p = staged.as_ptr().add(2 * 200 * base).cast::<__m512i>();
                    let mut sums = self.dense_sums(p);
                    if PACK18 {
                        for (j, row) in sums.iter().enumerate() {
                            split_limb_karat_accum(row, w0_v, w1_v, w_s, &mut acc.slots[16 * (base + j)..][..16]);
                        }
                    } else {
                        for (j, row) in sums.iter_mut().enumerate() {
                            primitives::bits::transpose_bytes16x16_per_lane512(row);
                            let dst = &mut acc.slots[16 * (base + j)..][..16];
                            for k in 0..16 {
                                let v = row[k];
                                let vs = _mm512_xor_si512(v, _mm512_shuffle_epi32::<0x4E>(v));
                                dst[k][0] = _mm512_xor_si512(dst[k][0], _mm512_clmulepi64_epi128::<0x00>(v, w_v));
                                dst[k][1] = _mm512_xor_si512(dst[k][1], _mm512_clmulepi64_epi128::<0x11>(v, w_v));
                                dst[k][2] = _mm512_xor_si512(dst[k][2], _mm512_clmulepi64_epi128::<0x00>(vs, w_s));
                            }
                        }
                    }
                }
                return;
            }
            let m_base = matrices.as_ptr().cast::<u64>();
            let mut pair = 0;
            while pair + 1 < STAGED / 2 {
                let r0 = 16 * (pair / 8) + pair % 8;
                let r1 = 16 * ((pair + 1) / 8) + (pair + 1) % 8;
                let p0 = staged.as_ptr().add(staged_index(r0, 0, n_active)).cast::<__m512i>();
                let p1 = staged.as_ptr().add(staged_index(r1, 0, n_active)).cast::<__m512i>();
                let mut sums0 = [const { core::mem::MaybeUninit::<__m512i>::uninit() }; WEIGHT_BYTES];
                let mut sums1 = [const { core::mem::MaybeUninit::<__m512i>::uninit() }; WEIGHT_BYTES];
                for b0 in (0..WEIGHT_BYTES).step_by(8) {
                    Self::accum_2x8_bcst(
                        p0,
                        p1,
                        m_base.add(b0),
                        n_active,
                        sums0.as_mut_ptr().add(b0).cast::<__m512i>(),
                        sums1.as_mut_ptr().add(b0).cast::<__m512i>(),
                    );
                }
                // SAFETY: all 16 entries of `sums0` and `sums1` were written in the loop above.
                let sums0 = &mut *sums0.as_mut_ptr().cast::<[__m512i; WEIGHT_BYTES]>();
                let sums1 = &mut *sums1.as_mut_ptr().cast::<[__m512i; WEIGHT_BYTES]>();
                if PACK18 {
                    split_limb_karat_accum(sums0, w0_v, w1_v, w_s, &mut acc.slots[pair * 16..(pair + 1) * 16]);
                    split_limb_karat_accum(sums1, w0_v, w1_v, w_s, &mut acc.slots[(pair + 1) * 16..(pair + 2) * 16]);
                } else {
                    primitives::bits::transpose_bytes16x16_per_lane512(sums0);
                    let dst0 = &mut acc.slots[pair * 16..(pair + 1) * 16];
                    for k in 0..16 {
                        let v = sums0[k];
                        let v_s = _mm512_xor_si512(v, _mm512_shuffle_epi32::<0x4E>(v));
                        dst0[k][0] = _mm512_xor_si512(dst0[k][0], _mm512_clmulepi64_epi128::<0x00>(v, w_v));
                        dst0[k][1] = _mm512_xor_si512(dst0[k][1], _mm512_clmulepi64_epi128::<0x11>(v, w_v));
                        dst0[k][2] = _mm512_xor_si512(dst0[k][2], _mm512_clmulepi64_epi128::<0x00>(v_s, w_s));
                    }
                    primitives::bits::transpose_bytes16x16_per_lane512(sums1);
                    let dst1 = &mut acc.slots[(pair + 1) * 16..(pair + 2) * 16];
                    for k in 0..16 {
                        let v = sums1[k];
                        let v_s = _mm512_xor_si512(v, _mm512_shuffle_epi32::<0x4E>(v));
                        dst1[k][0] = _mm512_xor_si512(dst1[k][0], _mm512_clmulepi64_epi128::<0x00>(v, w_v));
                        dst1[k][1] = _mm512_xor_si512(dst1[k][1], _mm512_clmulepi64_epi128::<0x11>(v, w_v));
                        dst1[k][2] = _mm512_xor_si512(dst1[k][2], _mm512_clmulepi64_epi128::<0x00>(v_s, w_s));
                    }
                }
                pair += 2;
            }
        }
    }

    /// The accumulators as field elements: register `r`'s accumulator `b` byte `n` is byte `b` of
    /// payload bit `32 r + n`'s sum.
    #[cfg(not(all(target_feature = "avx512f", target_feature = "avx512bw")))]
    fn to_field_elements(acc: &[[V; WEIGHT_BYTES]; STAGED], out: &mut [[u64; 2]; PAYLOAD_BITS]) {
        for (r, acc) in acc.iter().enumerate() {
            // SAFETY: AVX2 is enabled at compile time; each store writes one 16-byte `[u64; 2]` entry.
            unsafe {
                let mut sums = *acc;
                primitives::bits::transpose_bytes16x16_per_lane256(&mut sums);
                // sums[k] lane l: the 16 bytes of payload bit 32 r + 16 l + k.
                for (k, &sum) in sums.iter().enumerate() {
                    let halves = [_mm256_castsi256_si128(sum), _mm256_extracti128_si256::<1>(sum)];
                    for (l, v) in halves.into_iter().enumerate() {
                        _mm_storeu_si128(out[32 * r + 16 * l + k].as_mut_ptr().cast(), v);
                    }
                }
            }
        }
    }
}

/// Verified DeepMind AlphaTensor F2 <4, 4, 4 : 47> dense Phase-2 outer-product kernel.
///
/// Treats the 16 x 200 weight maps as a 4 x 4 grid of 4 x 50 blocks and each 8-column group of
/// staged ZMMs (200 x 8, three groups per block) as a 4 x 4 grid of 50 x 2 blocks.
///
/// Key Zen-4 microarchitectural choices:
/// - Precomputes the 47 left panels once per layer in TSP-ordered 4-way cluster layout (73.4 KiB,
///   L2-resident), never materializing a 294 KiB right-hand `V_buf`.
/// - Splits columns `j in 0..2` so each cluster fuses 4 rank products (3 for `C00`) with 16 ZMM
///   accumulators, 2x `i`-unrolling (`vpternlogq $0x96`), EVEX `{1to8}` broadcast GFNIs, and
///   intra-cluster CSE (43 fused AVX-512 V-ops per `(i, j)`, matching global Paar-CSE with zero spills).
/// - Keeps only an 11.75 KiB `prod` buffer on the stack for one `j` at a time and runs the fused
///   63-instruction `W_out` recombination immediately while `prod` is L1d-hot.
#[cfg(all(target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq"))]
mod at47 {
    use core::arch::x86_64::*;

    /// Total `u64` words in packed left panels: `47 * 50 * 4 = 9,400` (`75,200` bytes).
    pub(super) const PANEL_WORDS: usize = 47 * 50 * 4;

    /// Runtime A/B toggle: AT47 enabled by default; `LVM6_NO_AT47=1` falls back to Strassen `dense_sums`.
    #[inline(always)]
    pub(super) fn enabled() -> bool {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| match std::env::var("LVM6_NO_AT47") {
            Ok(v) => v.is_empty() || v == "0",
            Err(_) => true,
        })
    }

    /// Paar-CSE schedule for left tensor factor `U` (16 inputs -> 57 XORs -> 47 outputs).
    const U_OPS: [(u8, u8); 57] = [
        (3, 7), (3, 11), (3, 15), (0, 8), (1, 13), (2, 6), (4, 16), (5, 16), (9, 17), (4, 12),
        (4, 18), (5, 9), (5, 17), (6, 10), (10, 19), (12, 18), (14, 20), (5, 21), (4, 21), (1, 19),
        (35, 21), (36, 27), (12, 20), (0, 20), (39, 21), (40, 25), (2, 30), (42, 32), (9, 19), (12, 15),
        (45, 24), (14, 18), (6, 14), (48, 26), (14, 28), (13, 14), (51, 24), (14, 15), (53, 23), (10, 17),
        (8, 25), (12, 13), (57, 23), (7, 11), (59, 15), (28, 29), (14, 29), (13, 27), (10, 11), (64, 22),
        (8, 9), (66, 22), (9, 12), (68, 16), (10, 26), (8, 10), (71, 31),
    ];
    const U_OUT: [u8; 47] = [
        2, 33, 34, 21, 0, 19, 30, 37, 38, 32, 20, 41, 43, 12, 31, 18, 44, 46, 24, 17, 5, 23, 47, 49,
        50, 10, 16, 22, 52, 54, 3, 55, 56, 58, 60, 61, 62, 63, 1, 65, 14, 4, 67, 69, 9, 70, 72,
    ];

    /// TSP-ordered cluster partition of the 47 rank terms (`1 x 3 + 11 x 4 = 47`, max union = 7).
    const CLUSTER_3: [usize; 3] = [23, 35, 36];
    const CLUSTERS_4: [[usize; 4]; 11] = [
        [25, 31, 39, 46],
        [15, 18, 22, 40],
        [20, 24, 29, 37],
        [19, 28, 42, 44],
        [21, 26, 34, 43],
        [13, 14, 17, 33],
        [27, 32, 41, 45],
        [2, 4, 11, 30],
        [0, 1, 3, 7],
        [5, 6, 12, 16],
        [8, 9, 10, 38],
    ];

    /// Precompute the 47 x 50 x 4 left GFNI weight panels in cluster-interleaved layout:
    /// - `C00` (3 ranks): `0..600` (`12` u64s per `i`, 3 slots x 4 weight bytes)
    /// - `C01..C11` (4 ranks each): `600 + 800 * c` (`16` u64s per `i`, 4 slots x 4 weight bytes)
    pub(super) fn pack_panels(matrices: &[[u64; 16]]) -> Vec<u64> {
        if matrices.len() != 200 {
            return Vec::new();
        }
        let mut panels = vec![0u64; PANEL_WORDS];
        let mut sig = [0u64; 16 + U_OPS.len()];
        for i in 0..50 {
            for u in 0..4 {
                for r_a in 0..4 {
                    for k_a in 0..4 {
                        sig[4 * r_a + k_a] = matrices[50 * k_a + i][4 * r_a + u];
                    }
                }
                for (idx, &(a, b)) in U_OPS.iter().enumerate() {
                    sig[16 + idx] = sig[a as usize] ^ sig[b as usize];
                }
                for (slot, &t) in CLUSTER_3.iter().enumerate() {
                    panels[12 * i + 4 * slot + u] = sig[U_OUT[t] as usize];
                }
                for (c, cluster) in CLUSTERS_4.iter().enumerate() {
                    let base = 600 + 800 * c;
                    for (slot, &t) in cluster.iter().enumerate() {
                        panels[base + 16 * i + 4 * slot + u] = sig[U_OUT[t] as usize];
                    }
                }
            }
        }
        panels
    }

    #[inline(always)]
    unsafe fn load_q(pi: *const __m512i, q: usize) -> __m512i {
        // Position within a quadrant is already included in pi.
        let off = 50 * q;
        unsafe { _mm512_loadu_si512(pi.add(off).cast()) }
    }

    #[inline(always)]
    unsafe fn xor2(a: __m512i, b: __m512i) -> __m512i {
        unsafe { _mm512_xor_si512(a, b) }
    }

    #[inline(always)]
    unsafe fn xor3(a: __m512i, b: __m512i, c: __m512i) -> __m512i {
        unsafe { _mm512_ternarylogic_epi64::<0x96>(a, b, c) }
    }

    /// 3-way fused panel for `C00` (`50` steps, 2x unrolled, 12 ZMM accumulators, `{1to8}` GFNI).
    #[inline(always)]
    unsafe fn panel_3<F>(
        pj: *const __m512i,
        m: *const u64,
        prod: &mut [core::mem::MaybeUninit<[__m512i; 4]>; 47],
        ts: [usize; 3],
        eval_v: F,
    ) where
        F: Fn(*const __m512i) -> [__m512i; 3],
    {
        unsafe {
            let z = _mm512_setzero_si512();
            let (mut a00, mut a01, mut a02, mut a03) = (z, z, z, z);
            let (mut a10, mut a11, mut a12, mut a13) = (z, z, z, z);
            let (mut a20, mut a21, mut a22, mut a23) = (z, z, z, z);
            for i2 in 0..25 {
                let pi = pj.add(2 * i2);
                let [v0e, v1e, v2e] = eval_v(pi);
                let [v0o, v1o, v2o] = eval_v(pi.add(1));
                let mi = m.add(24 * i2);
                let (_t0, _t1, _t2, _t3): (__m512i, __m512i, __m512i, __m512i);
                core::arch::asm!(
                    "vgf2p8affineqb $0, 0({m}){{1to8}}, {v0e}, {t0}",
                    "vgf2p8affineqb $0, 96({m}){{1to8}}, {v0o}, {t1}",
                    "vgf2p8affineqb $0, 8({m}){{1to8}}, {v0e}, {t2}",
                    "vgf2p8affineqb $0, 104({m}){{1to8}}, {v0o}, {t3}",
                    "vpternlogq $0x96, {t1}, {t0}, {a00}",
                    "vpternlogq $0x96, {t3}, {t2}, {a01}",
                    "vgf2p8affineqb $0, 16({m}){{1to8}}, {v0e}, {t0}",
                    "vgf2p8affineqb $0, 112({m}){{1to8}}, {v0o}, {t1}",
                    "vgf2p8affineqb $0, 24({m}){{1to8}}, {v0e}, {t2}",
                    "vgf2p8affineqb $0, 120({m}){{1to8}}, {v0o}, {t3}",
                    "vpternlogq $0x96, {t1}, {t0}, {a02}",
                    "vpternlogq $0x96, {t3}, {t2}, {a03}",
                    "vgf2p8affineqb $0, 32({m}){{1to8}}, {v1e}, {t0}",
                    "vgf2p8affineqb $0, 128({m}){{1to8}}, {v1o}, {t1}",
                    "vgf2p8affineqb $0, 40({m}){{1to8}}, {v1e}, {t2}",
                    "vgf2p8affineqb $0, 136({m}){{1to8}}, {v1o}, {t3}",
                    "vpternlogq $0x96, {t1}, {t0}, {a10}",
                    "vpternlogq $0x96, {t3}, {t2}, {a11}",
                    "vgf2p8affineqb $0, 48({m}){{1to8}}, {v1e}, {t0}",
                    "vgf2p8affineqb $0, 144({m}){{1to8}}, {v1o}, {t1}",
                    "vgf2p8affineqb $0, 56({m}){{1to8}}, {v1e}, {t2}",
                    "vgf2p8affineqb $0, 152({m}){{1to8}}, {v1o}, {t3}",
                    "vpternlogq $0x96, {t1}, {t0}, {a12}",
                    "vpternlogq $0x96, {t3}, {t2}, {a13}",
                    "vgf2p8affineqb $0, 64({m}){{1to8}}, {v2e}, {t0}",
                    "vgf2p8affineqb $0, 160({m}){{1to8}}, {v2o}, {t1}",
                    "vgf2p8affineqb $0, 72({m}){{1to8}}, {v2e}, {t2}",
                    "vgf2p8affineqb $0, 168({m}){{1to8}}, {v2o}, {t3}",
                    "vpternlogq $0x96, {t1}, {t0}, {a20}",
                    "vpternlogq $0x96, {t3}, {t2}, {a21}",
                    "vgf2p8affineqb $0, 80({m}){{1to8}}, {v2e}, {t0}",
                    "vgf2p8affineqb $0, 176({m}){{1to8}}, {v2o}, {t1}",
                    "vgf2p8affineqb $0, 88({m}){{1to8}}, {v2e}, {t2}",
                    "vgf2p8affineqb $0, 184({m}){{1to8}}, {v2o}, {t3}",
                    "vpternlogq $0x96, {t1}, {t0}, {a22}",
                    "vpternlogq $0x96, {t3}, {t2}, {a23}",
                    m = in(reg) mi,
                    v0e = in(zmm_reg) v0e, v1e = in(zmm_reg) v1e, v2e = in(zmm_reg) v2e,
                    v0o = in(zmm_reg) v0o, v1o = in(zmm_reg) v1o, v2o = in(zmm_reg) v2o,
                    a00 = inout(zmm_reg) a00, a01 = inout(zmm_reg) a01, a02 = inout(zmm_reg) a02, a03 = inout(zmm_reg) a03,
                    a10 = inout(zmm_reg) a10, a11 = inout(zmm_reg) a11, a12 = inout(zmm_reg) a12, a13 = inout(zmm_reg) a13,
                    a20 = inout(zmm_reg) a20, a21 = inout(zmm_reg) a21, a22 = inout(zmm_reg) a22, a23 = inout(zmm_reg) a23,
                    t0 = out(zmm_reg) _t0, t1 = out(zmm_reg) _t1, t2 = out(zmm_reg) _t2, t3 = out(zmm_reg) _t3,
                    options(att_syntax, nostack, readonly, preserves_flags),
                );
            }
            prod[ts[0]].write([a00, a01, a02, a03]);
            prod[ts[1]].write([a10, a11, a12, a13]);
            prod[ts[2]].write([a20, a21, a22, a23]);
        }
    }

    /// 4-way fused panel for `C01..C11` (`50` steps, 2x unrolled, 16 ZMM accumulators, `{1to8}` GFNI).
    #[inline(always)]
    unsafe fn panel_4<F>(
        pj: *const __m512i,
        m: *const u64,
        prod: &mut [core::mem::MaybeUninit<[__m512i; 4]>; 47],
        ts: [usize; 4],
        eval_v: F,
    ) where
        F: Fn(*const __m512i) -> [__m512i; 4],
    {
        unsafe {
            let z = _mm512_setzero_si512();
            let (mut a00, mut a01, mut a02, mut a03) = (z, z, z, z);
            let (mut a10, mut a11, mut a12, mut a13) = (z, z, z, z);
            let (mut a20, mut a21, mut a22, mut a23) = (z, z, z, z);
            let (mut a30, mut a31, mut a32, mut a33) = (z, z, z, z);
            for i2 in 0..25 {
                let pi = pj.add(2 * i2);
                let [v0e, v1e, v2e, v3e] = eval_v(pi);
                let [v0o, v1o, v2o, v3o] = eval_v(pi.add(1));
                let mi = m.add(32 * i2);
                let (_t0, _t1, _t2, _t3): (__m512i, __m512i, __m512i, __m512i);
                core::arch::asm!(
                    "vgf2p8affineqb $0, 0({m}){{1to8}}, {v0e}, {t0}",
                    "vgf2p8affineqb $0, 128({m}){{1to8}}, {v0o}, {t1}",
                    "vgf2p8affineqb $0, 8({m}){{1to8}}, {v0e}, {t2}",
                    "vgf2p8affineqb $0, 136({m}){{1to8}}, {v0o}, {t3}",
                    "vpternlogq $0x96, {t1}, {t0}, {a00}",
                    "vpternlogq $0x96, {t3}, {t2}, {a01}",
                    "vgf2p8affineqb $0, 16({m}){{1to8}}, {v0e}, {t0}",
                    "vgf2p8affineqb $0, 144({m}){{1to8}}, {v0o}, {t1}",
                    "vgf2p8affineqb $0, 24({m}){{1to8}}, {v0e}, {t2}",
                    "vgf2p8affineqb $0, 152({m}){{1to8}}, {v0o}, {t3}",
                    "vpternlogq $0x96, {t1}, {t0}, {a02}",
                    "vpternlogq $0x96, {t3}, {t2}, {a03}",
                    "vgf2p8affineqb $0, 32({m}){{1to8}}, {v1e}, {t0}",
                    "vgf2p8affineqb $0, 160({m}){{1to8}}, {v1o}, {t1}",
                    "vgf2p8affineqb $0, 40({m}){{1to8}}, {v1e}, {t2}",
                    "vgf2p8affineqb $0, 168({m}){{1to8}}, {v1o}, {t3}",
                    "vpternlogq $0x96, {t1}, {t0}, {a10}",
                    "vpternlogq $0x96, {t3}, {t2}, {a11}",
                    "vgf2p8affineqb $0, 48({m}){{1to8}}, {v1e}, {t0}",
                    "vgf2p8affineqb $0, 176({m}){{1to8}}, {v1o}, {t1}",
                    "vgf2p8affineqb $0, 56({m}){{1to8}}, {v1e}, {t2}",
                    "vgf2p8affineqb $0, 184({m}){{1to8}}, {v1o}, {t3}",
                    "vpternlogq $0x96, {t1}, {t0}, {a12}",
                    "vpternlogq $0x96, {t3}, {t2}, {a13}",
                    "vgf2p8affineqb $0, 64({m}){{1to8}}, {v2e}, {t0}",
                    "vgf2p8affineqb $0, 192({m}){{1to8}}, {v2o}, {t1}",
                    "vgf2p8affineqb $0, 72({m}){{1to8}}, {v2e}, {t2}",
                    "vgf2p8affineqb $0, 200({m}){{1to8}}, {v2o}, {t3}",
                    "vpternlogq $0x96, {t1}, {t0}, {a20}",
                    "vpternlogq $0x96, {t3}, {t2}, {a21}",
                    "vgf2p8affineqb $0, 80({m}){{1to8}}, {v2e}, {t0}",
                    "vgf2p8affineqb $0, 208({m}){{1to8}}, {v2o}, {t1}",
                    "vgf2p8affineqb $0, 88({m}){{1to8}}, {v2e}, {t2}",
                    "vgf2p8affineqb $0, 216({m}){{1to8}}, {v2o}, {t3}",
                    "vpternlogq $0x96, {t1}, {t0}, {a22}",
                    "vpternlogq $0x96, {t3}, {t2}, {a23}",
                    "vgf2p8affineqb $0, 96({m}){{1to8}}, {v3e}, {t0}",
                    "vgf2p8affineqb $0, 224({m}){{1to8}}, {v3o}, {t1}",
                    "vgf2p8affineqb $0, 104({m}){{1to8}}, {v3e}, {t2}",
                    "vgf2p8affineqb $0, 232({m}){{1to8}}, {v3o}, {t3}",
                    "vpternlogq $0x96, {t1}, {t0}, {a30}",
                    "vpternlogq $0x96, {t3}, {t2}, {a31}",
                    "vgf2p8affineqb $0, 112({m}){{1to8}}, {v3e}, {t0}",
                    "vgf2p8affineqb $0, 240({m}){{1to8}}, {v3o}, {t1}",
                    "vgf2p8affineqb $0, 120({m}){{1to8}}, {v3e}, {t2}",
                    "vgf2p8affineqb $0, 248({m}){{1to8}}, {v3o}, {t3}",
                    "vpternlogq $0x96, {t1}, {t0}, {a32}",
                    "vpternlogq $0x96, {t3}, {t2}, {a33}",
                    m = in(reg) mi,
                    v0e = in(zmm_reg) v0e, v1e = in(zmm_reg) v1e, v2e = in(zmm_reg) v2e, v3e = in(zmm_reg) v3e,
                    v0o = in(zmm_reg) v0o, v1o = in(zmm_reg) v1o, v2o = in(zmm_reg) v2o, v3o = in(zmm_reg) v3o,
                    a00 = inout(zmm_reg) a00, a01 = inout(zmm_reg) a01, a02 = inout(zmm_reg) a02, a03 = inout(zmm_reg) a03,
                    a10 = inout(zmm_reg) a10, a11 = inout(zmm_reg) a11, a12 = inout(zmm_reg) a12, a13 = inout(zmm_reg) a13,
                    a20 = inout(zmm_reg) a20, a21 = inout(zmm_reg) a21, a22 = inout(zmm_reg) a22, a23 = inout(zmm_reg) a23,
                    a30 = inout(zmm_reg) a30, a31 = inout(zmm_reg) a31, a32 = inout(zmm_reg) a32, a33 = inout(zmm_reg) a33,
                    t0 = out(zmm_reg) _t0, t1 = out(zmm_reg) _t1, t2 = out(zmm_reg) _t2, t3 = out(zmm_reg) _t3,
                    options(att_syntax, nostack, readonly, preserves_flags),
                );
            }
            prod[ts[0]].write([a00, a01, a02, a03]);
            prod[ts[1]].write([a10, a11, a12, a13]);
            prod[ts[2]].write([a20, a21, a22, a23]);
            prod[ts[3]].write([a30, a31, a32, a33]);
        }
    }

    /// Idea 082 Tier 1 (`LIVE_037_W_TERNLOG`): `52`-op (`6 vpxorq + 46 vpternlogq(0x96)`), depth-`3`,
    /// zero-spill, zero-copy recombination for `W_out` (`47 -> 16`, `U` and `V` 100% untouched).
    #[inline(always)]
    unsafe fn recombine_w_live037_ternlog(p: &[[__m512i; 4]; 47], u: usize) -> [__m512i; 16] {
        unsafe {
            let w47 = _mm512_xor_si512(p[26][u], p[43][u]);
            let w48 = _mm512_xor_si512(p[15][u], p[45][u]);
            let w49 = _mm512_ternarylogic_epi64::<0x96>(p[14][u], p[15][u], p[22][u]);
            let w50 = _mm512_xor_si512(p[21][u], p[30][u]);
            let w51 = _mm512_ternarylogic_epi64::<0x96>(p[14][u], p[17][u], p[46][u]);
            let w52 = _mm512_ternarylogic_epi64::<0x96>(p[21][u], p[28][u], p[29][u]);
            let w53 = _mm512_ternarylogic_epi64::<0x96>(p[22][u], p[23][u], p[29][u]);
            let w54 = _mm512_ternarylogic_epi64::<0x96>(p[26][u], p[27][u], w50);
            let w55 = _mm512_ternarylogic_epi64::<0x96>(p[13][u], p[29][u], p[33][u]);
            let w56 = _mm512_ternarylogic_epi64::<0x96>(p[11][u], p[33][u], w50);
            let w57 = _mm512_xor_si512(p[18][u], p[30][u]);
            let w58 = _mm512_ternarylogic_epi64::<0x96>(w50, w49, w55);
            let w59 = _mm512_ternarylogic_epi64::<0x96>(p[17][u], p[18][u], p[20][u]);
            let w60 = _mm512_ternarylogic_epi64::<0x96>(w47, w59, w52);
            let w61 = _mm512_ternarylogic_epi64::<0x96>(p[17][u], p[28][u], p[40][u]);
            let w62 = _mm512_ternarylogic_epi64::<0x96>(w57, w49, w61);
            let w63 = _mm512_ternarylogic_epi64::<0x96>(p[31][u], p[35][u], p[39][u]);
            let w64 = _mm512_ternarylogic_epi64::<0x96>(p[12][u], p[28][u], w57);
            let w65 = _mm512_ternarylogic_epi64::<0x96>(p[27][u], p[39][u], p[42][u]);
            let w66 = _mm512_ternarylogic_epi64::<0x96>(p[13][u], p[40][u], w49);
            let w67 = _mm512_ternarylogic_epi64::<0x96>(p[27][u], p[42][u], w63);
            let w68 = _mm512_ternarylogic_epi64::<0x96>(p[19][u], p[31][u], w57);
            let w69 = _mm512_ternarylogic_epi64::<0x96>(w65, w47, w48);
            let w70 = _mm512_ternarylogic_epi64::<0x96>(w63, w53, w48);
            let w71 = _mm512_ternarylogic_epi64::<0x96>(p[20][u], w63, w54);
            let w72 = _mm512_ternarylogic_epi64::<0x96>(p[33][u], p[37][u], p[44][u]);
            let w73 = _mm512_ternarylogic_epi64::<0x96>(p[44][u], w65, w68);
            let w74 = _mm512_ternarylogic_epi64::<0x96>(p[24][u], p[34][u], p[19][u]);
            let w75 = _mm512_ternarylogic_epi64::<0x96>(w72, w74, w60);
            let w76 = _mm512_ternarylogic_epi64::<0x96>(p[25][u], p[36][u], p[40][u]);
            let w77 = _mm512_ternarylogic_epi64::<0x96>(p[16][u], p[25][u], p[44][u]);
            let w78 = _mm512_ternarylogic_epi64::<0x96>(p[25][u], w51, w68);
            let w79 = _mm512_ternarylogic_epi64::<0x96>(w76, w74, w70);
            let w80 = _mm512_ternarylogic_epi64::<0x96>(p[3][u], p[20][u], p[41][u]);
            let w81 = _mm512_ternarylogic_epi64::<0x96>(p[1][u], p[7][u], p[16][u]);
            let w82 = _mm512_ternarylogic_epi64::<0x96>(p[34][u], p[41][u], w51);
            let w83 = _mm512_ternarylogic_epi64::<0x96>(p[41][u], w53, w54);
            let w84 = _mm512_ternarylogic_epi64::<0x96>(p[0][u], p[1][u], p[2][u]);
            let w85 = _mm512_ternarylogic_epi64::<0x96>(w84, w80, w54);
            let w86 = _mm512_ternarylogic_epi64::<0x96>(p[2][u], p[4][u], p[8][u]);
            let w87 = _mm512_ternarylogic_epi64::<0x96>(w53, w86, w56);
            let w88 = _mm512_ternarylogic_epi64::<0x96>(p[4][u], p[5][u], p[6][u]);
            let w89 = _mm512_ternarylogic_epi64::<0x96>(p[8][u], p[9][u], p[10][u]);
            let w90 = _mm512_ternarylogic_epi64::<0x96>(p[0][u], p[6][u], p[9][u]);
            let w91 = _mm512_xor_si512(p[13][u], p[32][u]);
            let w92 = _mm512_ternarylogic_epi64::<0x96>(w51, w90, w64);
            let w93 = _mm512_ternarylogic_epi64::<0x96>(w88, w77, w68);
            let w94 = _mm512_xor_si512(p[30][u], p[38][u]);
            let w95 = _mm512_ternarylogic_epi64::<0x96>(w94, w81, w67);
            let w96 = _mm512_ternarylogic_epi64::<0x96>(w91, w82, w69);
            let w97 = _mm512_ternarylogic_epi64::<0x96>(p[0][u], p[4][u], w94);
            let w98 = _mm512_ternarylogic_epi64::<0x96>(w94, w89, w66);
            [w97, w92, w87, w95, w85, w79, w83, w71, w93, w78, w96, w73, w98, w62, w58, w75]
        }
    }

    /// Baseline 63-instruction Paar-CSE + `vpternlogq(0x96)` recombination for `W_out` (47 -> 16).
    #[inline(always)]
    unsafe fn recombine_w_orig(p: &[[__m512i; 4]; 47], u: usize) -> [__m512i; 16] {
        unsafe {
            let w47 = _mm512_xor_si512(p[14][u], p[30][u]);
            let w48 = _mm512_xor_si512(p[27][u], p[30][u]);
            let w49 = _mm512_xor_si512(p[15][u], p[22][u]);
            let w50 = _mm512_xor_si512(p[17][u], p[18][u]);
            let w51 = _mm512_xor_si512(p[19][u], p[31][u]);
            let w52 = _mm512_xor_si512(p[21][u], p[26][u]);
            let w53 = _mm512_xor_si512(p[4][u], p[30][u]);
            let w54 = _mm512_xor_si512(p[20][u], w52);
            let w55 = _mm512_xor_si512(p[23][u], p[29][u]);
            let w56 = _mm512_xor_si512(p[25][u], w51);
            let w57 = _mm512_xor_si512(p[28][u], w50);
            let w58 = _mm512_xor_si512(p[35][u], p[39][u]);
            let w59 = _mm512_xor_si512(p[40][u], w49);
            let w60 = _mm512_xor_si512(p[1][u], w48);
            let w61 = _mm512_xor_si512(p[9][u], w47);
            let w62 = _mm512_xor_si512(p[18][u], p[44][u]);
            let w63 = _mm512_xor_si512(p[21][u], p[33][u]);
            let w64 = _mm512_xor_si512(p[22][u], w55);
            let w65 = _mm512_xor_si512(p[24][u], p[34][u]);
            let w66 = _mm512_xor_si512(p[31][u], w58);
            let w67 = _mm512_xor_si512(p[39][u], p[42][u]);
            let w69 = _mm512_ternarylogic_epi64::<0x96>(p[0][u], p[38][u], w53);
            let w71 = _mm512_ternarylogic_epi64::<0x96>(p[0][u], p[6][u], p[12][u]);
            let w73 = _mm512_ternarylogic_epi64::<0x96>(w71, p[46][u], w57);
            let w74 = _mm512_xor_si512(w73, w61);
            let w76 = _mm512_ternarylogic_epi64::<0x96>(p[2][u], p[8][u], p[11][u]);
            let w78 = _mm512_ternarylogic_epi64::<0x96>(w76, w53, w63);
            let w79 = _mm512_xor_si512(w78, w64);
            let w81 = _mm512_ternarylogic_epi64::<0x96>(p[7][u], p[16][u], p[38][u]);
            let w83 = _mm512_ternarylogic_epi64::<0x96>(w81, p[42][u], w60);
            let w84 = _mm512_xor_si512(w83, w66);
            let w86 = _mm512_ternarylogic_epi64::<0x96>(p[0][u], p[2][u], p[3][u]);
            let w88 = _mm512_ternarylogic_epi64::<0x96>(w86, p[41][u], w54);
            let w89 = _mm512_xor_si512(w88, w60);
            let w91 = _mm512_ternarylogic_epi64::<0x96>(p[36][u], p[45][u], w55);
            let w93 = _mm512_ternarylogic_epi64::<0x96>(w91, w56, w58);
            let w95 = _mm512_ternarylogic_epi64::<0x96>(w93, w59, w65);
            let w97 = _mm512_ternarylogic_epi64::<0x96>(p[41][u], w48, w52);
            let w98 = _mm512_xor_si512(w97, w64);
            let w100 = _mm512_ternarylogic_epi64::<0x96>(w48, w54, w66);
            let w102 = _mm512_ternarylogic_epi64::<0x96>(p[5][u], p[6][u], p[16][u]);
            let w104 = _mm512_ternarylogic_epi64::<0x96>(w102, w53, w56);
            let w105 = _mm512_xor_si512(w104, w62);
            let w107 = _mm512_ternarylogic_epi64::<0x96>(p[46][u], w47, w50);
            let w108 = _mm512_xor_si512(w107, w56);
            let w110 = _mm512_ternarylogic_epi64::<0x96>(p[13][u], p[14][u], p[15][u]);
            let w112 = _mm512_ternarylogic_epi64::<0x96>(w110, p[17][u], p[26][u]);
            let w114 = _mm512_ternarylogic_epi64::<0x96>(w112, p[27][u], p[32][u]);
            let w116 = _mm512_ternarylogic_epi64::<0x96>(w114, p[34][u], p[41][u]);
            let w118 = _mm512_ternarylogic_epi64::<0x96>(w116, p[43][u], p[45][u]);
            let w120 = _mm512_ternarylogic_epi64::<0x96>(w118, p[46][u], w67);
            let w122 = _mm512_ternarylogic_epi64::<0x96>(w48, w51, w62);
            let w123 = _mm512_xor_si512(w122, w67);
            let w125 = _mm512_ternarylogic_epi64::<0x96>(p[8][u], p[10][u], p[13][u]);
            let w127 = _mm512_ternarylogic_epi64::<0x96>(w125, p[38][u], w59);
            let w128 = _mm512_xor_si512(w127, w61);
            let w130 = _mm512_ternarylogic_epi64::<0x96>(w47, w57, w59);
            let w132 = _mm512_ternarylogic_epi64::<0x96>(p[13][u], p[29][u], w47);
            let w134 = _mm512_ternarylogic_epi64::<0x96>(w132, w49, w63);
            let w136 = _mm512_ternarylogic_epi64::<0x96>(p[19][u], p[29][u], p[33][u]);
            let w138 = _mm512_ternarylogic_epi64::<0x96>(w136, p[37][u], p[43][u]);
            let w140 = _mm512_ternarylogic_epi64::<0x96>(w138, p[44][u], w54);
            let w142 = _mm512_ternarylogic_epi64::<0x96>(w140, w57, w65);
            [w69, w74, w79, w84, w89, w95, w98, w100, w105, w108, w120, w123, w128, w130, w134, w142]
        }
    }

    /// Evaluate all 12 AT47 clusters (covering indices `0..47` bijectively) for column half `j` into `prod`.
    #[inline(always)]
    unsafe fn eval_panels_j(
        m: *const u64,
        pj: *const __m512i,
        prod: &mut [core::mem::MaybeUninit<[__m512i; 4]>; 47],
    ) {
        unsafe {
            // C00: ts = [23, 35, 36]
            panel_3(pj, m, prod, CLUSTER_3, |pi| {
                let (q9, q10, q11) = (load_q(pi, 9), load_q(pi, 10), load_q(pi, 11));
                [q10, q11, xor3(q9, q10, q11)]
            });
            // C01: ts = [25, 31, 39, 46]
            panel_4(pj, m.add(600), prod, CLUSTERS_4[0], |pi| {
                let (q1, q9, q11, q12, q15) = (
                    load_q(pi, 1), load_q(pi, 9), load_q(pi, 11), load_q(pi, 12), load_q(pi, 15),
                );
                let s5 = xor2(q12, q15);
                let s6 = xor2(q11, s5);
                [xor3(q1, q9, s6), s6, s5, q1]
            });
            // C02: ts = [15, 18, 22, 40]
            panel_4(pj, m.add(1400), prod, CLUSTERS_4[1], |pi| {
                let (q1, q5, q9, q10, q12, q13, q14) = (
                    load_q(pi, 1), load_q(pi, 5), load_q(pi, 9), load_q(pi, 10),
                    load_q(pi, 12), load_q(pi, 13), load_q(pi, 14),
                );
                let s8 = xor3(q10, q12, q14);
                [xor3(q1, q13, s8), xor3(q5, q12, q13), s8, xor3(q5, q9, s8)]
            });
            // C03: ts = [20, 24, 29, 37]
            panel_4(pj, m.add(2200), prod, CLUSTERS_4[2], |pi| {
                let (q5, q6, q7, q11, q12, q14) = (
                    load_q(pi, 5), load_q(pi, 6), load_q(pi, 7),
                    load_q(pi, 11), load_q(pi, 12), load_q(pi, 14),
                );
                let s6 = xor2(q12, q14);
                let s7 = xor2(q6, q7);
                let s8 = xor2(q11, s6);
                [xor2(s7, s8), xor2(q5, s8), s6, xor2(q5, s7)]
            });
            // C04: ts = [19, 28, 42, 44]
            panel_4(pj, m.add(3000), prod, CLUSTERS_4[3], |pi| {
                let (q3, q5, q7, q11, q12, q13, q15) = (
                    load_q(pi, 3), load_q(pi, 5), load_q(pi, 7), load_q(pi, 11),
                    load_q(pi, 12), load_q(pi, 13), load_q(pi, 15),
                );
                let s8 = xor3(q5, q12, q13);
                [xor3(q11, q15, s8), q5, q3, xor3(q3, q7, s8)]
            });
            // C05: ts = [21, 26, 34, 43]
            panel_4(pj, m.add(3800), prod, CLUSTERS_4[4], |pi| {
                let (q3, q6, q12, q13, q14, q15) = (
                    load_q(pi, 3), load_q(pi, 6), load_q(pi, 12),
                    load_q(pi, 13), load_q(pi, 14), load_q(pi, 15),
                );
                let s6 = xor2(q6, q12);
                let s7 = xor2(q14, s6);
                [s7, xor3(q3, q15, s7), xor3(q13, q14, q15), xor3(q3, q13, s6)]
            });
            // C06: ts = [13, 14, 17, 33]
            panel_4(pj, m.add(4600), prod, CLUSTERS_4[5], |pi| {
                let (q1, q2, q6, q12, q13) = (
                    load_q(pi, 1), load_q(pi, 2), load_q(pi, 6), load_q(pi, 12), load_q(pi, 13),
                );
                let s5 = xor2(q12, q13);
                let s6 = xor2(q1, s5);
                [xor3(q2, q6, s6), s6, s5, q6]
            });
            // C07: ts = [27, 32, 41, 45]
            panel_4(pj, m.add(5400), prod, CLUSTERS_4[6], |pi| {
                let (q1, q2, q3, q10, q12, q15) = (
                    load_q(pi, 1), load_q(pi, 2), load_q(pi, 3),
                    load_q(pi, 10), load_q(pi, 12), load_q(pi, 15),
                );
                let s6 = xor2(q12, q15);
                let s7 = xor2(q3, s6);
                [s7, xor3(q1, q2, q3), xor3(q2, q10, s7), xor3(q1, q10, s6)]
            });
            // C08: ts = [2, 4, 11, 30]
            panel_4(pj, m.add(6200), prod, CLUSTERS_4[7], |pi| {
                let (q0, q2, q10, q12) = (
                    load_q(pi, 0), load_q(pi, 2), load_q(pi, 10), load_q(pi, 12),
                );
                let s4 = xor2(q0, q2);
                [xor2(q10, s4), q0, s4, q12]
            });
            // C09: ts = [0, 1, 3, 7]
            panel_4(pj, m.add(7000), prod, CLUSTERS_4[8], |pi| {
                let (q0, q2, q4, q7, q8, q10, q11) = (
                    load_q(pi, 0), load_q(pi, 2), load_q(pi, 4), load_q(pi, 7),
                    load_q(pi, 8), load_q(pi, 10), load_q(pi, 11),
                );
                let s7 = xor2(q4, q7);
                let s8 = xor2(q11, s7);
                let t0 = xor3(q0, q2, q10);
                [q8, s8, xor3(t0, q8, s8), s7]
            });
            // C10: ts = [5, 6, 12, 16]
            panel_4(pj, m.add(7800), prod, CLUSTERS_4[9], |pi| {
                let (q0, q1, q3, q4, q7, q8, q9) = (
                    load_q(pi, 0), load_q(pi, 1), load_q(pi, 3), load_q(pi, 4),
                    load_q(pi, 7), load_q(pi, 8), load_q(pi, 9),
                );
                let s7 = xor2(q8, q9);
                let s8 = xor2(q1, s7);
                let s10 = xor3(q3, q4, q7);
                [xor3(q0, s8, s10), s8, s7, s10]
            });
            // C11: ts = [8, 9, 10, 38]
            panel_4(pj, m.add(8600), prod, CLUSTERS_4[10], |pi| {
                let (q0, q2, q4, q5, q6, q8, q9) = (
                    load_q(pi, 0), load_q(pi, 2), load_q(pi, 4), load_q(pi, 5),
                    load_q(pi, 6), load_q(pi, 8), load_q(pi, 9),
                );
                let s8 = xor3(q0, q2, q6);
                let s10 = xor3(q5, q8, q9);
                [s8, s10, xor3(q4, s8, s10), q4]
            });
        }
    }

    /// Idea 093 A1b: `MaybeUninit` `prod` (`0` zero-init) + `j`-scoped `4 KiB` `sums_j` direct epilogue
    /// invoking Split-Limb `8x8` Karatsuba immediately while L1d-hot (`-28,416 B` stack traffic / call,
    /// `28.4 KiB -> 15.75 KiB` stack frame, `0` `sret` copy).
    ///
    /// # Safety
    /// AVX-512F/BW, GFNI, VPCLMULQDQ enabled; `p` covers `1600` readable ZMMs; `panels.len() == PANEL_WORDS`;
    /// `acc_slots.len() >= 128`.
    #[inline(never)]
    pub(super) unsafe fn dense_sums_accum_split(
        panels: &[u64],
        p: *const __m512i,
        w0_v: __m512i,
        w1_v: __m512i,
        ws_v: __m512i,
        acc_slots: &mut [[__m512i; 3]],
    ) {
        unsafe {
            let use_tern = super::pack19_tern_enabled();
            let m = panels.as_ptr();
            let mut prod = [const { core::mem::MaybeUninit::<[__m512i; 4]>::uninit() }; 47];
            for j in 0..2 {
                eval_panels_j(m, p.add(800 * j), &mut prod);
                // SAFETY: `eval_panels_j` initializes all 47 indices `0..47` bijectively.
                let prod_ref = &*prod.as_ptr().cast::<[[__m512i; 4]; 47]>();
                let mut sums_j = [const { [const { core::mem::MaybeUninit::<__m512i>::uninit() }; 16] }; 4];
                for u in 0..4 {
                    let out = if use_tern {
                        recombine_w_live037_ternlog(prod_ref, u)
                    } else {
                        recombine_w_orig(prod_ref, u)
                    };
                    for pos in 0..16 {
                        let r_c = pos / 4;
                        let c_c = pos % 4;
                        sums_j[c_c][4 * r_c + u].write(out[pos]);
                    }
                }
                // SAFETY: `u in 0..4` and `r_c in 0..4` write all 16 entries of every `sums_j[c_c]`.
                let sums_ref = &*sums_j.as_ptr().cast::<[[__m512i; 16]; 4]>();
                for c_c in 0..4 {
                    super::split_limb_karat_accum(
                        &sums_ref[c_c],
                        w0_v,
                        w1_v,
                        ws_v,
                        &mut acc_slots[16 * (2 * c_c + j)..][..16],
                    );
                }
            }
        }
    }

    /// Multiply the 16 x 200 weight maps by 8 consecutive staged ZMM columns (`1600` ZMMs at `p`).
    ///
    /// # Safety
    /// AVX-512F/BW and GFNI enabled; `p` covers `1600` readable ZMMs; `panels.len() == PANEL_WORDS`.
    #[cold]
    #[inline(never)]
    pub(super) unsafe fn dense_sums(panels: &[u64], p: *const __m512i) -> [[__m512i; 16]; 8] {
        unsafe {
            let use_tern = super::pack19_tern_enabled();
            let m = panels.as_ptr();
            let mut sums = [[_mm512_setzero_si512(); 16]; 8];
            let mut prod = [const { core::mem::MaybeUninit::<[__m512i; 4]>::uninit() }; 47];
            for j in 0..2 {
                eval_panels_j(m, p.add(800 * j), &mut prod);
                // SAFETY: `eval_panels_j` initializes all 47 indices `0..47` bijectively.
                let prod_ref = &*prod.as_ptr().cast::<[[__m512i; 4]; 47]>();
                for u in 0..4 {
                    let out = if use_tern {
                        recombine_w_live037_ternlog(prod_ref, u)
                    } else {
                        recombine_w_orig(prod_ref, u)
                    };
                    for pos in 0..16 {
                        let r_c = pos / 4;
                        let c_c = pos % 4;
                        sums[2 * c_c + j][4 * r_c + u] = out[pos];
                    }
                }
            }
            sums
        }
    }
}

#[cfg(all(test, target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq"))]
mod tests {
    use super::*;

    fn next_u64(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[test]
    fn at47_dense_sums_matches_strassen() {
        let mut rng = 0x2026_1213_u64;
        let matrices: Vec<[u64; 16]> = (0..200)
            .map(|_| std::array::from_fn(|_| next_u64(&mut rng)))
            .collect();
        let staged: Vec<V> = (0..STAGED * 200)
            .map(|_| {
                let w = [
                    next_u64(&mut rng) as i64,
                    next_u64(&mut rng) as i64,
                    next_u64(&mut rng) as i64,
                    next_u64(&mut rng) as i64,
                ];
                // SAFETY: AVX2 is enabled for this module.
                unsafe { _mm256_set_epi64x(w[3], w[2], w[1], w[0]) }
            })
            .collect();

        let ps = ProductSums {
            row_bytes: Vec::new(),
            panels: ProductSums::pack_panels(&matrices),
            panels_at47: at47::pack_panels(&matrices),
            matrices,
        };

        for base in (0..24).step_by(8) {
            // SAFETY: AVX-512F/BW/GFNI enabled; `staged` has 4800 ZMMs and `panels`/`panels_at47` are full.
            unsafe {
                let p = staged.as_ptr().add(2 * 200 * base).cast::<__m512i>();
                let mut packed = vec![_mm512_setzero_si512(); 1600];
                for col in 0..8 {
                    for a in 0..200 {
                        packed[tiled_line(col, a)] = _mm512_loadu_si512(p.add(200*col+a).cast());
                    }
                }
                let got = at47::dense_sums(&ps.panels_at47, packed.as_ptr());
                let ref_lo = ps.dense_sums(p);
                let ref_hi = ps.dense_sums(p.add(800));
                for col in 0..8 {
                    let expected = if col < 4 { &ref_lo[col] } else { &ref_hi[col - 4] };
                    for b in 0..16 {
                        let mut a = [0u64; 8];
                        let mut e = [0u64; 8];
                        _mm512_storeu_si512(a.as_mut_ptr().cast(), got[col][b]);
                        _mm512_storeu_si512(e.as_mut_ptr().cast(), expected[b]);
                        assert_eq!(a, e, "AT47 mismatch at base={base} col={col} byte={b}");
                    }
                }
            }
        }
    }

    #[test]
    fn pack17_evaluate512_v2_slot_twist_matches_v1_full_pipeline() {
        let mut rng = 0x092B_5107_1234_5678u64;
        // Test BOTH dense (all 200 lane bytes active) AND sparse (first 256 bits active) weights!
        for sparse in [false, true] {
            let weights: Vec<F128> = (0..BITS)
                .map(|j| {
                    if sparse && j >= 256 {
                        F128::ZERO
                    } else {
                        F128::new(next_u64(&mut rng), next_u64(&mut rng))
                    }
                })
                .collect();
            let ps = ProductSums::new(&weights);
            let n_active = ps.matrices.len();
            let block: Vec<u64> = (0..BITS * BLOCK_WORDS).map(|_| next_u64(&mut rng)).collect();
            let mut s1 = ps.scratch();
            let mut s2 = ps.scratch();
            assert_eq!(s1.staged.as_ptr() as usize % 64, 0, "A1c: STAGED_POOL must be 64B-aligned");
            ps.stage_with::<false>(&block, s1.staged_mut(), n_active);
            ps.stage_with::<true>(&block, s2.staged_mut(), n_active);

            let mut acc1 = WeightedAcc::zero();
            let mut acc2 = WeightedAcc::zero();
            let eq = F128::new(next_u64(&mut rng), next_u64(&mut rng));
            ps.accumulate_and_weight(s1.staged_slice(), n_active, eq, &mut acc1);
            ps.accumulate_and_weight(s2.staged_slice(), n_active, eq, &mut acc2);
            let sums1 = acc1.unpack();
            let sums2 = acc2.unpack();
            let coeff1 = coefficients_with_slot(&sums1, &SLOT);
            let coeff2 = coefficients_with_slot(&sums2, &SLOT_TWIST);
            assert_eq!(coeff2, coeff1, "pack17 evaluate512_v2 + SLOT_TWIST mismatch (sparse={sparse})");

            // Also verify Idea 093 Part A1 (`PACK18=true` Split-Limb 8x8 + AT47 direct epilogue vs `PACK18=false`).
            let mut acc_base = WeightedAcc::zero();
            let mut acc_p18 = WeightedAcc::zero();
            ps.accumulate_and_weight_cold::<false>(s1.staged_slice(), n_active, eq, &mut acc_base);
            ps.accumulate_and_weight_cold::<true>(s1.staged_slice(), n_active, eq, &mut acc_p18);
            assert_eq!(
                acc_p18.unpack(),
                acc_base.unpack(),
                "pack18 A1 split-limb + AT47 direct epilogue mismatch (sparse={sparse})"
            );
        }
    }

    /// Compare the entire dense path with a column-major Strassen baseline
    /// on the same layer. Include sparse and all-zero weights.
    #[test]
    fn ev544_staging_vs_column_reference() {
        let mut rng = 0xabcd_1036_1223_u64;
        for active in [1600, 256, 1592, 0, 1600] {
            let weights: Vec<_> = (0..BITS).map(|i| if i < active {
                F128::new(next_u64(&mut rng), next_u64(&mut rng))
            } else { F128::ZERO }).collect();
            let ps = ProductSums::new(&weights);
            let mut reference = ProductSums::new(&weights);
            reference.panels_at47.clear();
            reference.panels = ProductSums::pack_panels(&reference.matrices);
            let n = ps.matrices.len();
            let mut mem = ps.scratch();
            let mut other = reference.scratch();
            let mut got = WeightedAcc::zero();
            let mut want = WeightedAcc::zero();
            for _ in 0..3 {
                let block: Vec<_> = (0..BITS*BLOCK_WORDS).map(|_| next_u64(&mut rng)).collect();
                let w = F128::new(next_u64(&mut rng), next_u64(&mut rng));
                ps.block_sums_weighted(&mut mem, &block, w, &mut got);
                if n > 0 {
                    if prod_eval_v2_enabled() {
                        reference.stage_with::<true>(&block, other.staged_mut(), n);
                    } else {
                        reference.stage_with::<false>(&block, other.staged_mut(), n);
                    }
                    reference.accumulate_and_weight(other.staged_slice(), n, w, &mut want);
                }
            }
            assert_eq!(got.unpack_for(&ps), want.unpack(), "active bits: {active}");
        }
    }
}
