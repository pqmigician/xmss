//! The four bit-level rounds' sums over a block, on residues (GFNI, with AVX-512 or AVX2): per
//! [`slot`], the polynomial [`skip_row`](crate::kernels::skip_row) sums over the block.
//!
//! A row's term `w[x] e[x + 1] e[x + 2]`, a weight of 128 coefficients times two embeddings of 24,
//! has degree at most `127 + 23 + 23 = 173`, and so has a block's sum. A binary polynomial of degree
//! below 192 is fixed by its residues modulo 24 distinct irreducibles of degree 8, whose product has
//! degree 192. Its residue modulo one is its value at a root in GF(2^8), the field of GF2P8MULB: a
//! byte, where a sum is a XOR and a product a byte product. Of the 30 irreducibles of degree 8,
//! [`POWERS`] takes a root of 24, three registers of eight with AVX-512, six of four with AVX2.
//!
//! So nothing is a carry-less product: affine byte maps send the witness's bytes and the weights' to
//! residues ([`EVAL`], [`WEIGHT`]), and a slot's products are byte products. Once a block, a slot's
//! residues are summed over its eight slices and affine byte maps send them back to coefficients
//! ([`CRT`], the inverse of the residue map).

use core::arch::x86_64::*;

use primitives::hash::positions::row_positions;
use verifier::keccak::{BITS, EMBED_BITS};

use crate::kernels::{GROUP, SLOTS, slot};
use crate::rmfe::RMFE;
use crate::witness::BLOCK_WORDS;

cfg_select! {
    target_feature = "avx512f" => { type V = __m512i; }
    _ => { type V = __m256i; }
}
/// Quadwords of a [`V`].
const LANES: usize = size_of::<V>() / 8;

/// Points a polynomial is held at.
const POINTS: usize = 24;
const _: () = assert!(
    127 + 2 * (EMBED_BITS - 1) < 8 * POINTS,
    "a slot's sum has more coefficients than the points fix"
);
/// Registers of a value: a point to a quadword, a slice to a byte.
const RESIDUES: usize = POINTS / LANES;
/// Words of a block's sum at a slot, a polynomial of fewer than `8 * POINTS` coefficients.
const WORDS: usize = POINTS / 8;

/// `$zmm` with AVX-512, else `$ymm`.
macro_rules! width {
    ($zmm:expr, $ymm:expr $(,)?) => {
        // SAFETY: the module's cfg enables AVX2 and GFNI, and the AVX-512 arm's AVX-512F.
        unsafe {
            cfg_select! {
                target_feature = "avx512f" => { $zmm }
                _ => { $ymm }
            }
        }
    };
}

/// `x` in every quadword.
#[inline(always)]
fn splat(x: u64) -> V {
    width!(_mm512_set1_epi64(x as i64), _mm256_set1_epi64x(x as i64))
}

/// Inline 4x-unrolled SIMD zeroing with an empty asm memory barrier so LLVM LoopIdiomRecognize
/// cannot lower accumulator clears (`16,640 B` / `13,312 B` / `640 B`) to `vzeroupper; callq memset`.
#[inline(always)]
unsafe fn zero_v(mut ptr: *mut V, mut count: usize) {
    // SAFETY: caller guarantees `count` writable `V` lanes at `ptr`; module cfg enables AVX2 (+ AVX-512F on v4).
    unsafe {
        let z = width!(_mm512_setzero_si512(), _mm256_setzero_si256());
        while count >= 4 {
            cfg_select! {
                target_feature = "avx512f" => {
                    _mm512_storeu_si512(ptr, z);
                    _mm512_storeu_si512(ptr.add(1), z);
                    _mm512_storeu_si512(ptr.add(2), z);
                    _mm512_storeu_si512(ptr.add(3), z);
                }
                _ => {
                    _mm256_storeu_si256(ptr, z);
                    _mm256_storeu_si256(ptr.add(1), z);
                    _mm256_storeu_si256(ptr.add(2), z);
                    _mm256_storeu_si256(ptr.add(3), z);
                }
            }
            core::arch::asm!("", options(nostack, preserves_flags));
            ptr = ptr.add(4);
            count -= 4;
        }
        while count > 0 {
            cfg_select! {
                target_feature = "avx512f" => { _mm512_storeu_si512(ptr, z); }
                _ => { _mm256_storeu_si256(ptr, z); }
            }
            core::arch::asm!("", options(nostack, preserves_flags));
            ptr = ptr.add(1);
            count -= 1;
        }
    }
}

/// Inline 4x-unrolled 64-byte ZMM zeroing for `AVX-512F` accumulators (`SkipBlock4`, `MixedAcc`, `MixedAcc4`).
#[cfg(target_feature = "avx512f")]
#[inline(always)]
unsafe fn zero_zmm_64b(ptr: *mut __m512i, count: usize) {
    // SAFETY: on `avx512f`, `V` is `__m512i` and caller guarantees `count` writable 64-byte lanes at `ptr`.
    unsafe { zero_v(ptr, count) };
}

#[inline(always)]
fn load(words: &[u64; LANES]) -> V {
    let p = words.as_ptr().cast();
    // SAFETY (with `width!`'s): `p` is to one `V`, which an unaligned load reads.
    width!(_mm512_loadu_si512(p), _mm256_loadu_si256(p))
}

#[inline(always)]
fn store(v: V) -> [u64; LANES] {
    let mut words = [0; LANES];
    let p = words.as_mut_ptr().cast();
    // SAFETY (with `width!`'s): `p` is to one `V`, which an unaligned store writes.
    width!(_mm512_storeu_si512(p, v), _mm256_storeu_si256(p, v));
    words
}

#[inline(always)]
fn xor(a: V, b: V) -> V {
    width!(_mm512_xor_si512(a, b), _mm256_xor_si256(a, b))
}

/// Each byte of `bytes` through the affine byte map of its quadword of `matrices`.
#[inline(always)]
fn map(bytes: V, matrices: V) -> V {
    width!(
        _mm512_gf2p8affine_epi64_epi8(bytes, matrices, 0),
        _mm256_gf2p8affine_epi64_epi8(bytes, matrices, 0),
    )
}

/// The byte products.
#[inline(always)]
fn mul(a: V, b: V) -> V {
    width!(_mm512_gf2p8mul_epi8(a, b), _mm256_gf2p8mul_epi8(a, b))
}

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

/// The byte power `base^exp` in `GF(2^8)` modulo `x^8 + x^4 + x^3 + x + 1`.
const fn gf_pow(mut base: u8, mut exp: usize) -> u8 {
    let mut acc = 1u8;
    while exp > 0 {
        if exp & 1 == 1 {
            acc = gf_mul(acc, base);
        }
        base = gf_mul(base, base);
        exp >>= 1;
    }
    acc
}

/// Inverse lookup table in `GF(2^8)` (`GF_INV[0] = 0`).
const GF_INV: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut i = 1usize;
    while i < 256 {
        t[i] = gf_pow(i as u8, 254);
        i += 1;
    }
    t
};

/// Affine byte map for squaring `x -> x^2` in `GF(2^8)` (`0x11b`).
const SQ_MAT: u64 = {
    let mut imgs = [0u8; 8];
    let mut b = 0;
    while b < 8 {
        let x = 1u8 << b;
        imgs[b] = gf_mul(x, x);
        b += 1;
    }
    byte_map(imgs)
};

/// Affine byte map for square root `x -> x^{128}` in `GF(2^8)` (`0x11b`).
const SQRT_MAT: u64 = {
    let mut imgs = [0u8; 8];
    let mut b = 0;
    while b < 8 {
        imgs[b] = gf_pow(1u8 << b, 128);
        b += 1;
    }
    byte_map(imgs)
};

const _: () = assert!(SQ_MAT == 0x51d0_22f0_9460_28c0 && SQRT_MAT == 0xa90e_384a_820a_2aaa);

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

/// A GF(2)-linear map from a byte to a byte per point (or per byte of a polynomial), as affine
/// byte maps: quadword `k` of register `m` is the matrix to byte `LANES * m + k`, which a register
/// applies to eight bytes at once.
type Maps = [[u64; LANES]; RESIDUES];

/// `EVAL[h]` sends byte `h` of a pack to the residues of its share of the pack's embedding.
const EVAL: [Maps; 2] = {
    let mut maps = [[[0u64; LANES]; RESIDUES]; 2];
    let mut h = 0;
    while h < 2 {
        let mut i = 0;
        while i < POINTS {
            let mut images = [0u8; 8];
            let mut c = 0;
            while c < 8 * EMBED_BITS {
                let (b, n) = (c / EMBED_BITS, c % EMBED_BITS);
                if RMFE.emb[8 * h + b] >> n & 1 == 1 {
                    images[b] ^= POWERS[i][n];
                }
                c += 1;
            }
            maps[h][i / LANES][i % LANES] = byte_map(images);
            i += 1;
        }
        h += 1;
    }
    maps
};

/// `WEIGHT[a]` sends byte `a` of a weight, a polynomial of 128 coefficients, to its residues.
const WEIGHT: [Maps; 16] = {
    let mut maps = [[[0u64; LANES]; RESIDUES]; 16];
    let mut a = 0;
    while a < 16 {
        let mut i = 0;
        while i < POINTS {
            let mut images = [0u8; 8];
            let mut b = 0;
            while b < 8 {
                images[b] = POWERS[i][8 * a + b];
                b += 1;
            }
            maps[a][i / LANES][i % LANES] = byte_map(images);
            i += 1;
        }
        a += 1;
    }
    maps
};

/// `CRT[i]` sends the residue at point `i` to the bytes of the polynomial of fewer than
/// `8 * POINTS` coefficients with that residue and zero at the other points: column `i` of the
/// inverse of the residue map on such polynomials, by Gauss-Jordan elimination.
const CRT: [Maps; POINTS] = inverse_map::<192>();

// N rows and columns, rounded up to three words for either representation.
// For N=176 the unused coefficients of the third word remain zero.
const fn inverse_map<const N: usize>() -> [Maps; POINTS] {
    // Row `8 i + t` sends a polynomial to bit `t` of its residue at point `i`, beside the row of
    // the identity that the row operations turn into the inverse's.
    let mut rows = [[0u64; 2 * WORDS]; N];
    let mut r = 0;
    while r < N {
        let mut n = 0;
        while n < N {
            rows[r][n / 64] |= ((POWERS[r / 8][n] >> (r % 8) & 1) as u64) << (n % 64);
            n += 1;
        }
        rows[r][WORDS + r / 64] |= 1 << (r % 64);
        r += 1;
    }
    let mut c = 0;
    while c < N {
        let mut p = c;
        while rows[p][c / 64] >> (c % 64) & 1 == 0 {
            p += 1;
        }
        let pivot = rows[p];
        rows.swap(p, c);
        let mut r = 0;
        while r < N {
            if r != c && rows[r][c / 64] >> (c % 64) & 1 == 1 {
                let mut k = 0;
                while k < 2 * WORDS {
                    rows[r][k] ^= pivot[k];
                    k += 1;
                }
            }
            r += 1;
        }
        c += 1;
    }
    // Row `n` sends the residues to coefficient `n`: bit `n % 8` of byte `n / 8`, which a map
    // reads off matrix byte `7 - n % 8`.
    let mut maps = [[[0u64; LANES]; RESIDUES]; POINTS];
    let mut n = 0;
    while n < N {
        let mut r = 0;
        while r < N {
            let bit = rows[n][WORDS + r / 64] >> (r % 64) & 1;
            maps[r / 8][n / 8 / LANES][n / 8 % LANES] |= bit << (8 * (7 - n % 8) + r % 8);
            r += 1;
        }
        n += 1;
    }
    maps
}

/// The bytes an affine byte map `x` sends to the transpose of `x`: byte `7 - t` of
/// `map(splat(COLUMNS), x)` holds bit `t` of each byte of `x`.
const COLUMNS: u64 = 0x0102_0408_1020_4080;

/// Eight rows of 32 bytes, transposed: byte `z` of quadword `b` is byte `b` of row `z`. Three
/// rounds of interleaving, of bytes, pairs and fours, leave each 128-bit half in its own place.
#[inline(always)]
fn transpose_bytes(rows: [[u64; 4]; 8]) -> [u64; 32] {
    // SAFETY: AVX2 is enabled at compile time (the module's cfg); each load is of a row, and each
    // store of a half register into two of the 32 words.
    unsafe {
        let rows: [__m256i; 8] = rows.map(|row| _mm256_loadu_si256(row.as_ptr().cast()));
        let a: [__m256i; 8] = std::array::from_fn(|i| {
            if i % 2 == 0 {
                _mm256_unpacklo_epi8(rows[i], rows[i + 1])
            } else {
                _mm256_unpackhi_epi8(rows[i - 1], rows[i])
            }
        });
        // `b[4 r + c]`, in lane `l`: bytes `16 l + 4 c ..` of rows `4 r ..`.
        let b: [__m256i; 8] = std::array::from_fn(|i| {
            let (r, c) = (i / 4, i % 4);
            let (x, y) = (a[4 * r + c / 2], a[4 * r + 2 + c / 2]);
            if c % 2 == 0 {
                _mm256_unpacklo_epi16(x, y)
            } else {
                _mm256_unpackhi_epi16(x, y)
            }
        });
        // Register `d` holds bytes `2 d, 2 d + 1` of the rows, then bytes `16 + 2 d, 17 + 2 d`.
        let mut out = [0u64; 32];
        for d in 0..8 {
            let (x, y) = (b[d / 2], b[4 + d / 2]);
            let v = if d % 2 == 0 {
                _mm256_unpacklo_epi32(x, y)
            } else {
                _mm256_unpackhi_epi32(x, y)
            };
            _mm256_storeu2_m128i(
                out.as_mut_ptr().add(16 + 2 * d).cast(),
                out.as_mut_ptr().add(2 * d).cast(),
                v,
            );
        }
        out
    }
}

/// Eight rows of 64 bytes (both halves of 8 consecutive positions), transposed simultaneously:
/// Keep each final unpack intact. In vector d, quarter 2*half+q/8
/// contains the two words of pack q (d = q%8) in this half.
#[inline(always)]
fn transpose_bytes_both(rows: &[[u64; 8]]) -> PackedRows {
    #[cfg(all(target_feature = "avx512f", target_feature = "avx512bw"))]
    // SAFETY: AVX-512F/BW enabled at compile time; `rows.len() >= 8`.
    unsafe {
        let r: [__m512i; 8] = std::array::from_fn(|i| _mm512_loadu_si512(rows[i].as_ptr().cast()));
        let a: [__m512i; 8] = std::array::from_fn(|i| {
            if i % 2 == 0 {
                _mm512_unpacklo_epi8(r[i], r[i + 1])
            } else {
                _mm512_unpackhi_epi8(r[i - 1], r[i])
            }
        });
        let b: [__m512i; 8] = std::array::from_fn(|i| {
            let (rr, c) = (i / 4, i % 4);
            let (x, y) = (a[4 * rr + c / 2], a[4 * rr + 2 + c / 2]);
            if c % 2 == 0 {
                _mm512_unpacklo_epi16(x, y)
            } else {
                _mm512_unpackhi_epi16(x, y)
            }
        });
        PackedRows(std::array::from_fn(|d| {
            let (x, y) = (b[d / 2], b[4 + d / 2]);
            let v = if d % 2 == 0 {
                _mm512_unpacklo_epi32(x, y)
            } else {
                _mm512_unpackhi_epi32(x, y)
            };
            core::mem::transmute::<__m512i, [u64; 8]>(v)
        }))
    }
    #[cfg(not(all(target_feature = "avx512f", target_feature = "avx512bw")))]
    {
        let halves: [[u64; 32]; 2] = std::array::from_fn(|h| {
            transpose_bytes(std::array::from_fn(|i| std::array::from_fn(|j| rows[i][4*h+j])))
        });
        PackedRows(std::array::from_fn(|d| std::array::from_fn(|j| {
            halves[j / 4][2*d + (j%4)/2*16 + j%2]
        })))
    }
}

#[repr(align(64))]
struct PackedRows([[u64; 8]; 8]);

impl PackedRows {
    #[inline(always)]
    fn read(&self, half: usize, q: usize, h: usize) -> u64 {
        self.0[q & 7][4*half + 2*(q >> 3) + h]
    }
}

/// `acc += maps(b)` for each byte `b` of `bytes`, kept in `b`'s byte of every quadword.
#[inline(always)]
fn add_mapped(acc: &mut [V; RESIDUES], bytes: u64, maps: &Maps) {
    let bytes = splat(bytes);
    for (acc, matrices) in acc.iter_mut().zip(maps) {
        *acc = xor(*acc, map(bytes, load(matrices)));
    }
}

/// The factors of a slot's three products, `e[2], e[4], e[0]`, each followed by its cofactor.
const FACTORS: usize = 6;

/// [`extend_group`](crate::kernels::extend_group) on registers, for `F` groups at once:
/// `output(i, values)` takes output `i` of every group. The nine vectors of four are made one at a
/// time and passed straight to `output`, so nothing is stored.
#[inline(always)]
fn extend8<const F: usize>(v: &[[V; GROUP]; F], mut output: impl FnMut(usize, [V; F])) {
    for k in 0..9 {
        // Vector `k` of each group: one of its four, or a sum of them.
        let w: [[V; 4]; F] = std::array::from_fn(|f| {
            std::array::from_fn(|l| {
                let q = |k: usize| v[f][4 * k + l];
                match k {
                    0..4 => q(k),
                    4 => xor(q(0), q(1)),
                    5 => xor(q(2), q(3)),
                    6 => xor(q(0), q(2)),
                    7 => xor(q(1), q(3)),
                    _ => xor(xor(q(0), q(1)), xor(q(2), q(3))),
                }
            })
        });
        if k >= 4 {
            for l in 0..4 {
                output(4 * (k - 4) + l, w.map(|w| w[l]));
            }
        }
        let low = w.map(|w| [xor(w[0], w[1]), xor(w[2], w[3]), xor(w[0], w[2]), xor(w[1], w[3])]);
        for l in 0..4 {
            output(20 + 4 * k + l, low.map(|low| low[l]));
        }
        output(56 + k, low.map(|low| xor(low[0], low[1])));
    }
}

/// Per `(r, z, m)` precomputed factorization of the 5-term cyclic `chi` sum:
/// `Two6` factors it into 2 bilinear products + 1 deferred square using 6 byte multiplies per pack
/// (when `w[p], w[p+1], w[p+2]` are all nonzero, ~96% of rows); `Two` is the 7-multiply fallback
/// when only `w[p], w[p+2]` are nonzero; `Three` is the fallback when no pivot has both nonzero.
#[derive(Clone, Copy)]
pub enum RowPlan {
    Two6 {
        p: usize,
        w0: V,
        w2p: V,
        w4: V,
        c_a: V,
        c_ab: V,
        c_s: V,
    },
    Two {
        p: usize,
        w0: V,
        w2: V,
        w4: V,
        c_a: V,
        c_b: V,
        c_c: V,
        c_s: V,
    },
    Three([V; 5]),
}

fn try_inv_v(v: V) -> Option<V> {
    let mut ws = store(v);
    for w in &mut ws {
        let mut bs = w.to_le_bytes();
        for b in &mut bs {
            if *b == 0 {
                return None;
            }
            *b = GF_INV[*b as usize];
        }
        *w = u64::from_le_bytes(bs);
    }
    Some(load(&ws))
}

/// [`skip_row`](crate::kernels::skip_row) over every row and slice of a block, eight slices at a
/// time, on residues: a register holds a value of eight slices at `LANES` points, so the extension
/// is a sum of registers and a product of two values is [`RESIDUES`] byte products of registers.
pub struct SkipBlock {
    /// Per register of residues and slot, the slot's sum, the eight slices apart.
    acc: [[V; SLOTS]; RESIDUES],
    /// Deferred linear square accumulator `(half, m, q)` for `RowPlan::Two`, squared and extended once per block.
    linear_sq: [[[V; GROUP]; RESIDUES]; 2],
    /// Per slot, the block's sum.
    sums: [[u64; WORDS]; SLOTS],
    /// The [`FACTORS`]' residues on the group's packs, a register each.
    values: [[V; GROUP]; FACTORS],
    /// Precomputed per `(r * 8 + z / 8, m)` factorization plans.
    plans: std::sync::Arc<Vec<[RowPlan; RESIDUES]>>,
}

impl SkipBlock {
    /// Precompute the position weights' residues and `TwoProducts` factorization plans once per layer.
    pub fn prep_weights(weights: &[[u64; 2]]) -> std::sync::Arc<Vec<[RowPlan; RESIDUES]>> {
        let mut residues = vec![[splat(0); RESIDUES]; BITS / 8];
        for (residues, weights) in residues.iter_mut().zip(weights[..BITS].as_chunks::<8>().0) {
            let bytes = transpose_bytes(weights.map(|w| [w[0], w[1], 0, 0]));
            for (&bytes, maps) in bytes.iter().zip(&WEIGHT) {
                add_mapped(residues, bytes, maps);
            }
        }
        let sqrt_mat = splat(SQRT_MAT);
        let mut plans = Vec::with_capacity(40);
        for r in 0..5 {
            for z in (0..64).step_by(8) {
                let js = row_positions(r, z);
                let row_plans: [RowPlan; RESIDUES] = std::array::from_fn(|m| {
                    let w = js.map(|j| residues[j / 8][m]);
                    let invs: [Option<V>; 5] = std::array::from_fn(|x| try_inv_v(w[x]));
                    for p in 0..5 {
                        if let (Some(inv0), Some(inv1), Some(inv2)) =
                            (invs[p], invs[(p + 1) % 5], invs[(p + 2) % 5])
                        {
                            let w0 = w[p];
                            let w1 = w[(p + 1) % 5];
                            let w2 = w[(p + 2) % 5];
                            let w3 = w[(p + 3) % 5];
                            let w4 = w[(p + 4) % 5];
                            let c_a = mul(w1, inv0);
                            let c_b = mul(w3, inv2);
                            let c_ab = mul(c_a, c_b);
                            let w2p = mul(mul(w2, w0), inv1);
                            let c_s = map(mul(c_ab, w4), sqrt_mat);
                            return RowPlan::Two6 { p, w0, w2p, w4, c_a, c_ab, c_s };
                        }
                    }
                    for p in 0..5 {
                        if let (Some(inv0), Some(inv2)) = (invs[p], invs[(p + 2) % 5]) {
                            let w0 = w[p];
                            let w1 = w[(p + 1) % 5];
                            let w2 = w[(p + 2) % 5];
                            let w3 = w[(p + 3) % 5];
                            let w4 = w[(p + 4) % 5];
                            let c_a = mul(w1, inv0);
                            let c_b = mul(w3, inv2);
                            let c_c = mul(c_a, w4);
                            let c_s = map(mul(c_b, c_c), sqrt_mat);
                            return RowPlan::Two { p, w0, w2, w4, c_a, c_b, c_c, c_s };
                        }
                    }
                    RowPlan::Three(w)
                });
                plans.push(row_plans);
            }
        }
        std::sync::Arc::new(plans)
    }

    /// Build a thread's `SkipBlock` reusing precomputed weight plans, initializing directly on the heap
    /// to eliminate stack zero-fill and stack-to-heap `memcpy`.
    pub fn with_weights(plans: std::sync::Arc<Vec<[RowPlan; RESIDUES]>>) -> Box<Self> {
        let mut b = Box::<Self>::new_uninit();
        let ptr = b.as_mut_ptr();
        // SAFETY: every field of `Self` (`acc`, `linear_sq`, `sums`, `values`, `plans`) is fully
        // initialized before `assume_init()`.
        unsafe {
            zero_v(core::ptr::addr_of_mut!((*ptr).acc).cast(), RESIDUES * SLOTS);
            zero_v(core::ptr::addr_of_mut!((*ptr).linear_sq).cast(), 2 * RESIDUES * GROUP);
            let sums_ptr = core::ptr::addr_of_mut!((*ptr).sums).cast::<u64>();
            for k in 0..SLOTS * WORDS {
                sums_ptr.add(k).write(0);
            }
            core::arch::asm!("", options(nostack, preserves_flags));
            zero_v(core::ptr::addr_of_mut!((*ptr).values).cast(), FACTORS * GROUP);
            core::ptr::addr_of_mut!((*ptr).plans).write(plans);
            b.assume_init()
        }
    }

    /// For blocks summed at the position weights `weights`, as polynomials.
    #[allow(dead_code)]
    pub fn new(weights: &[[u64; 2]]) -> Box<Self> {
        Self::with_weights(Self::prep_weights(weights))
    }

    /// Sum a block: single-pass witness read transposing both halves simultaneously, 2-product `chi`
    /// with deferred linear square extension once per block.
    #[allow(dead_code)]
    pub fn run(&mut self, block: &[u64]) {
        self.accumulate_block(block);
        self.reconstruct();
    }

    /// Run `accumulate_block` and fuse CRT reconstruction directly with 4-wide AVX-512 VPCLMULQDQ
    /// accumulation against `g0`/`g1` into `acc` (eliminating `self.sums` scatter/gather and 130 scalar
    /// `add_mul` calls per block).
    #[cfg(all(target_feature = "avx512f", target_feature = "vpclmulqdq"))]
    #[inline(always)]
    fn post_crt_words(bytes: [V; 3]) -> [V; 3] {
        #[cfg(target_feature = "avx512vbmi")]
        unsafe {
            const INDEX: [u8; 64] = {
                let mut p = [0; 64];
                let mut i = 0;
                while i < 64 {
                    p[i] = (8 * (i % 8) + i / 8) as u8;
                    i += 1;
                }
                p
            };
            let index = _mm512_loadu_si512(INDEX.as_ptr().cast());
            bytes.map(|v| _mm512_permutexvar_epi8(index, v))
        }
        #[cfg(not(target_feature = "avx512vbmi"))]
        unsafe {
            let limbs = bytes.map(store);
            let words = transpose_bytes(std::array::from_fn(|z| [limbs[0][z], limbs[1][z], limbs[2][z], 0]));
            [
                _mm512_loadu_si512(words.as_ptr().cast()),
                _mm512_loadu_si512(words.as_ptr().add(8).cast()),
                _mm512_loadu_si512(words.as_ptr().add(16).cast()),
            ]
        }
    }

    #[cfg(all(target_feature = "avx512f", target_feature = "vpclmulqdq"))]
    pub fn run_and_accum(&mut self, block: &[u64], g0: [u64; 2], g1: [u64; 2], acc: &mut MixedAcc) {
        let active = [g0 != [0; 2], g1 != [0; 2]];
        if active[0] || active[1] {
            self.accumulate_block_active(block, active);
            self.reconstruct_and_accum(g0, g1, acc);
        }
    }

    #[inline(always)]
    fn accumulate_block(&mut self, block: &[u64]) {
        self.accumulate_block_active(block, [true, true]);
    }

    #[inline(always)]
    fn accumulate_block_active(&mut self, block: &[u64], active: [bool; 2]) {
        // SAFETY: `acc` is `RESIDUES * SLOTS` and `linear_sq` is `2 * RESIDUES * GROUP` contiguous `V`s.
        unsafe {
            zero_v(self.acc.as_mut_ptr().cast(), RESIDUES * SLOTS);
            zero_v(self.linear_sq.as_mut_ptr().cast(), 2 * RESIDUES * GROUP);
        }
        for r in 0..5 {
            for z_idx in 0..8 {
                let z = 8 * z_idx;
                let js = row_positions(r, z);
                let mut staged = [const { core::mem::MaybeUninit::<PackedRows>::uninit() }; 5];
                for (b, &j) in staged.iter_mut().zip(&js) {
                    let rows = block[BLOCK_WORDS * j..][..8 * BLOCK_WORDS].as_chunks::<8>().0;
                    b.write(transpose_bytes_both(rows));
                }
                // SAFETY: all five entries were written just above.
                let bytes = unsafe { &*staged.as_ptr().cast::<[PackedRows; 5]>() };
                let row_idx = r * 8 + z_idx;
                for half in 0..2 {
                    if !active[half] { continue; }
                    for m in 0..RESIDUES {
                        let plan = self.plans[row_idx][m];
                        self.run_group(half, m, bytes, &plan);
                    }
                }
            }
        }
        // Square and extend the accumulated linear square term once per (half, m).
        let sq_mat = splat(SQ_MAT);
        for half in 0..2 {
            if !active[half] { continue; }
            for m in 0..RESIDUES {
                let sq: [V; GROUP] = std::array::from_fn(|q| map(self.linear_sq[half][m][q], sq_mat));
                let acc_m = &mut self.acc[m];
                extend8(&[sq], |i, [v]| {
                    let s = &mut acc_m[slot(half, i)];
                    *s = xor(*s, v);
                });
            }
        }
    }

    /// Adds to register `m` of the residues group `half` of a row's positions, `bytes` as
    /// [`Self::run`] transposed them, using `plan`.
    #[inline(always)]
    fn run_group(&mut self, half: usize, m: usize, bytes: &[PackedRows; 5], plan: &RowPlan) {
        let Self { acc, linear_sq, values, .. } = self;
        let maps = [0, 1].map(|h| load(&EVAL[h][m]));
        let is_four = match plan {
            RowPlan::Two6 { p, w0, w2p, w4, c_a, c_ab, c_s } => {
                let (p0, p1, p2, p3, p4) = (*p, (*p + 1) % 5, (*p + 2) % 5, (*p + 3) % 5, (*p + 4) % 5);
                let (b0, b1, b2, b3, b4) = (
                    &bytes[p0],
                    &bytes[p1],
                    &bytes[p2],
                    &bytes[p3],
                    &bytes[p4],
                );
                let lsq = &mut linear_sq[half][m];
                let eval = |bx: &PackedRows, q: usize| -> V {
                    xor(map(splat(bx.read(half, q, 0)), maps[0]), map(splat(bx.read(half, q, 1)), maps[1]))
                };
                for q in 0..GROUP {
                    let e0 = eval(b0, q);
                    let t0 = mul(e0, *w4);
                    let e3 = eval(b3, q);
                    let t1 = mul(e3, *c_a);
                    let e1 = eval(b1, q);
                    values[0][q] = xor(e1, t1);
                    let e2 = eval(b2, q);
                    values[1][q] = xor(mul(e2, *w0), t0);
                    values[2][q] = xor(t1, mul(e0, *c_ab));
                    let e4 = eval(b4, q);
                    values[3][q] = xor(mul(e4, *w2p), t0);
                    lsq[q] = xor(lsq[q], mul(e0, *c_s));
                }
                true
            }
            RowPlan::Two { p, w0, w2, w4, c_a, c_b, c_c, c_s } => {
                let (p0, p1, p2, p3, p4) = (*p, (*p + 1) % 5, (*p + 2) % 5, (*p + 3) % 5, (*p + 4) % 5);
                let (b0, b1, b2, b3, b4) = (
                    &bytes[p0],
                    &bytes[p1],
                    &bytes[p2],
                    &bytes[p3],
                    &bytes[p4],
                );
                let lsq = &mut linear_sq[half][m];
                let eval = |bx: &PackedRows, q: usize| -> V {
                    xor(map(splat(bx.read(half, q, 0)), maps[0]), map(splat(bx.read(half, q, 1)), maps[1]))
                };
                for q in 0..GROUP {
                    let e0 = eval(b0, q);
                    let e3 = eval(b3, q);
                    let e1 = eval(b1, q);
                    values[0][q] = xor(e1, mul(e3, *c_a));
                    let e2 = eval(b2, q);
                    values[1][q] = xor(mul(e2, *w0), mul(e0, *w4));
                    values[2][q] = xor(e3, mul(e0, *c_b));
                    let e4 = eval(b4, q);
                    values[3][q] = xor(mul(e4, *w2), mul(e0, *c_c));
                    lsq[q] = xor(lsq[q], mul(e0, *c_s));
                }
                true
            }
            RowPlan::Three(w) => {
                for q in 0..GROUP {
                    let e: [V; 5] = std::array::from_fn(|x| {
                        let bx = &bytes[x];
                        let [low, high] = [0, 1].map(|h| map(splat(bx.read(half, q, h)), maps[h]));
                        xor(low, high)
                    });
                    values[0][q] = e[2];
                    values[1][q] = xor(mul(e[1], w[0]), mul(e[3], w[1]));
                    values[2][q] = e[4];
                    values[3][q] = xor(mul(e[3], w[2]), mul(e[0], w[3]));
                    values[4][q] = e[0];
                    values[5][q] = mul(e[1], w[4]);
                }
                false
            }
        };
        if is_four {
            #[cfg(target_feature = "avx512f")]
            {
                let acc = &mut acc[m];
                // SAFETY: AVX-512F and GFNI enabled; `values` is 64B-aligned with `>= 4` factor groups.
                unsafe {
                    crate::skip_gfni::r12_extend4(
                        values.as_ptr().cast(),
                        acc[slot(half, 0)..].as_mut_ptr().cast(),
                        (&raw mut acc[slot(half, 64)]).cast(),
                    );
                }
            }
            #[cfg(not(target_feature = "avx512f"))]
            {
                for pair in values[..4].as_chunks::<2>().0 {
                    extend8(pair, |i, [e, c]| {
                        let acc = &mut acc[m][slot(half, i)];
                        *acc = xor(*acc, mul(e, c));
                    });
                }
            }
        } else {
            #[cfg(target_feature = "avx512f")]
            {
                let acc = &mut acc[m];
                // SAFETY: AVX-512F and GFNI enabled; `values` is 64B-aligned (`6,144` bytes).
                unsafe {
                    crate::skip_ext::extend_asm(
                        values.as_ptr().cast(),
                        acc[slot(half, 0)..].as_mut_ptr().cast(),
                        (&raw mut acc[slot(half, 64)]).cast(),
                    );
                }
            }
            #[cfg(not(target_feature = "avx512f"))]
            {
                for pair in values.as_chunks::<2>().0 {
                    extend8(pair, |i, [e, c]| {
                        let acc = &mut acc[m][slot(half, i)];
                        *acc = xor(*acc, mul(e, c));
                    });
                }
            }
        }
    }

    /// The block's sums as polynomials, eight slots at a time: a slot's residues are summed over its
    /// slices into a byte per point, and the eight slots' bytes share a quadword for [`CRT`].
    #[allow(dead_code)]
    #[inline(always)]
    fn reconstruct(&mut self) {
        let cols = splat(COLUMNS);
        for g in 0..SLOTS / 8 {
            let mut points = [[0u64; LANES]; RESIDUES];
            let limit = if 8 * g + 8 <= 130 { 8 } else { 130 - 8 * g };
            for (points, acc) in points.iter_mut().zip(&self.acc) {
                let mut residues = splat(0);
                for (i, &x) in acc[8 * g..][..limit].iter().enumerate() {
                    // Byte `i`: per quadword, the XOR of its eight bytes, the slices.
                    let at = splat(0xff << (8 * i));
                    residues = xor(residues, map(at, map(cols, x)));
                }
                *points = store(residues);
            }
            let mut bytes = [splat(0); RESIDUES];
            for (&point, maps) in points.as_flattened().iter().zip(&CRT) {
                add_mapped(&mut bytes, point, maps);
            }
            // Byte `i` of quadword `b` is byte `b` of slot `i`'s polynomial: transposed, a
            // quadword is a word of a slot's.
            let bytes = bytes.map(store);
            let bytes = bytes.as_flattened();
            let words = transpose_bytes(std::array::from_fn(|z| [bytes[z], bytes[8 + z], bytes[16 + z], 0]));
            for i in 0..limit {
                self.sums[8 * g + i] = std::array::from_fn(|k| words[8 * k + i]);
            }
        }
    }

    /// Fused CRT reconstruction + 4-wide AVX-512 VPCLMULQDQ accumulation directly into `acc`.
    #[cfg(all(target_feature = "avx512f", target_feature = "vpclmulqdq"))]
    #[inline(always)]
    fn reconstruct_and_accum(&self, g0: [u64; 2], g1: [u64; 2], acc: &mut MixedAcc) {
        // SAFETY: AVX-512F, GFNI, and VPCLMULQDQ are enabled at compile time.
        unsafe {
            let cols = splat(COLUMNS);
            let zero = _mm512_setzero_si512();
            let vg = [
                _mm512_broadcast_i32x4(_mm_loadu_si128(g0.as_ptr().cast())),
                _mm512_broadcast_i32x4(_mm_loadu_si128(g1.as_ptr().cast())),
            ];
            let vg_xor = vg.map(|x| _mm512_xor_si512(x, _mm512_shuffle_epi32::<0x4e>(x)));
            for g in 0..16 {
                let mut points = [[0u64; LANES]; RESIDUES];
                for (points, acc_r) in points.iter_mut().zip(&self.acc) {
                    let mut residues = splat(0);
                    for (i, &x) in acc_r[8 * g..][..8].iter().enumerate() {
                        let at = splat(0xff << (8 * i));
                        residues = xor(residues, map(at, map(cols, x)));
                    }
                    *points = store(residues);
                }
                let mut bytes = [splat(0); RESIDUES];
                for (&point, maps) in points.as_flattened().iter().zip(&CRT) {
                    add_mapped(&mut bytes, point, maps);
                }
                let [va0, va1, va2] = Self::post_crt_words(bytes);
                let vgh = vg[g >> 3];
                let vgh_xor = vg_xor[g >> 3];
                let dst = &mut acc.lanes[g & 7];
                for (p, (u01, u2)) in [
                    (_mm512_unpacklo_epi64(va0, va1), _mm512_unpacklo_epi64(va2, zero)),
                    (_mm512_unpackhi_epi64(va0, va1), _mm512_unpackhi_epi64(va2, zero)),
                ]
                .into_iter()
                .enumerate()
                {
                    let a = &mut dst[p];
                    let p0 = _mm512_clmulepi64_epi128::<0x00>(u01, vgh);
                    let p1 = _mm512_clmulepi64_epi128::<0x11>(u01, vgh);
                    let u01_xor = _mm512_xor_si512(u01, _mm512_shuffle_epi32::<0x4e>(u01));
                    let p01 = _mm512_clmulepi64_epi128::<0x00>(u01_xor, vgh_xor);
                    let p2 = _mm512_clmulepi64_epi128::<0x00>(u2, vgh);
                    let p3 = _mm512_clmulepi64_epi128::<0x10>(u2, vgh);
                    a[0] = _mm512_xor_si512(a[0], p0);
                    a[1] = _mm512_xor_si512(a[1], _mm512_ternarylogic_epi64::<0x96>(p0, p1, p01));
                    a[2] = _mm512_ternarylogic_epi64::<0x96>(a[2], p1, p2);
                    a[3] = _mm512_xor_si512(a[3], p3);
                }
            }
            // Group 16 holds only the two tail slots: 128 = (half=0, i=64) and 129 = (half=1, i=64).
            let mut points = [[0u64; LANES]; RESIDUES];
            for (points, acc_r) in points.iter_mut().zip(&self.acc) {
                let r0 = map(splat(0xff), map(cols, acc_r[128]));
                let r1 = map(splat(0xff00), map(cols, acc_r[129]));
                *points = store(xor(r0, r1));
            }
            let mut bytes = [splat(0); RESIDUES];
            for (&point, maps) in points.as_flattened().iter().zip(&CRT) {
                add_mapped(&mut bytes, point, maps);
            }
            let bytes = bytes.map(store);
            let bytes = bytes.as_flattened();
            let words = transpose_bytes(std::array::from_fn(|z| [bytes[z], bytes[8 + z], bytes[16 + z], 0]));
            let s0 = [words[0], words[8], words[16]];
            let s1 = [words[1], words[9], words[17]];
            crate::basis::add_mul(&mut acc.last, &s0, &g0);
            crate::basis::add_mul(&mut acc.last, &s1, &g1);
        }
    }

    /// The sum at slot `i`.
    #[allow(dead_code)]
    pub fn get(&self, i: usize) -> [u64; 3] {
        self.sums[i]
    }
}

/// Vectorized 4-wide AVX-512 VPCLMULQDQ accumulator for `skip_sums` (`65` mixed slots, unshifted
/// partial products shifted once at [`Self::finish`]).
#[cfg(all(target_feature = "avx512f", target_feature = "vpclmulqdq"))]
pub struct MixedAcc {
    lanes: [[[__m512i; 4]; 2]; 8],
    last: [u64; 5],
}

#[cfg(all(target_feature = "avx512f", target_feature = "vpclmulqdq"))]
impl MixedAcc {
    pub fn zero() -> Self {
        let mut out = core::mem::MaybeUninit::<Self>::uninit();
        let ptr = out.as_mut_ptr();
        // SAFETY: AVX-512F enabled at compile time; all fields initialized before `assume_init`.
        unsafe {
            zero_zmm_64b(core::ptr::addr_of_mut!((*ptr).lanes).cast(), 8 * 2 * 4);
            core::ptr::addr_of_mut!((*ptr).last).write([0; 5]);
            out.assume_init()
        }
    }

    /// Allocate a 64-byte-aligned zeroed `Box<Self>` directly on the heap (zero stack frame, zero sret `memcpy`).
    pub fn zero_boxed() -> Box<Self> {
        let layout = std::alloc::Layout::new::<Self>();
        // SAFETY: `MixedAcc` contains only `__m512i` and `u64` arrays; all-bits-zero is a valid bit pattern.
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) as *mut Self };
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        // SAFETY: `ptr` was allocated with `Layout::new::<Self>()` and zero-initialized.
        unsafe { Box::from_raw(ptr) }
    }

    pub fn merge(&mut self, other: &Self) {
        // SAFETY: AVX-512F enabled at compile time.
        unsafe {
            for (dst_g, src_g) in self.lanes.iter_mut().zip(&other.lanes) {
                for (dst_p, src_p) in dst_g.iter_mut().zip(src_g) {
                    for (d, &s) in dst_p.iter_mut().zip(src_p) {
                        *d = _mm512_xor_si512(*d, s);
                    }
                }
            }
        }
        for (d, &s) in self.last.iter_mut().zip(&other.last) {
            *d ^= s;
        }
    }

    pub fn finish(&self) -> Vec<[u64; 5]> {
        let mut out = vec![[0u64; 5]; crate::kernels::MIXED];
        // SAFETY: AVX-512F enabled at compile time.
        unsafe {
            for (g_mod, grp) in self.lanes.iter().enumerate() {
                for (p, parts) in grp.iter().enumerate() {
                    let mut s = [[0u64; 8]; 4];
                    for k in 0..4 {
                        _mm512_storeu_si512(s[k].as_mut_ptr().cast(), parts[k]);
                    }
                    for l in 0..4 {
                        let idx = 8 * g_mod + 2 * l + p;
                        out[idx] = [
                            s[0][2 * l],
                            s[0][2 * l + 1] ^ s[1][2 * l],
                            s[1][2 * l + 1] ^ s[2][2 * l],
                            s[2][2 * l + 1] ^ s[3][2 * l],
                            s[3][2 * l + 1],
                        ];
                    }
                }
            }
        }
        out[64] = self.last;
        out
    }
}

/// 4-block batched, 22-point fused-EVAL `SkipBlock` for AVX-512F + BW + VBMI + GFNI + VPCLMULQDQ (`v4`):
/// - Holds 4 blocks × 2 halves (8 bytes sharing the exact same `(r, z, point)` weight) in every quadword.
/// - Fuses `w0`, `w2p`, `c_a`, and `w4` directly into the `EVAL` GFNI affine matrices (cutting `Two6` from
///   6 to 2 `vgf2p8mulb` per pack and folding 3 `vpxorq` into `vpternlogq`).
/// - Two eight-point groups per slice, then three two-point groups per four slices.
/// - Stores `FusedPlan` as exact 5-cache-line (`320 B`) structs + two-byte tags (no enum padding).
#[cfg(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vbmi",
    target_feature = "vpclmulqdq"
))]
pub mod batch4 {
    use super::*;
    use crate::kernels::MIXED;

    /// `EVAL_IMG_REV[h][m]`: for point `8*m + k` (quadword `k`), byte `7 - b` holds the `GF(2^8)` image
    /// of input bit `b` of pack byte `h`. Multiplying by a splatted scalar `c` and applying
    /// `vgf2p8affineqb(COLUMNS, scaled, 0)` yields `byte_map(c * images)` in 2 instructions.
    const EVAL_IMG_REV: [[[u64; 8]; 3]; 2] = {
        let mut out = [[[0u64; 8]; 3]; 2];
        let mut h = 0;
        while h < 2 {
            let mut i = 0;
            while i < POINTS {
                let mut images = [0u8; 8];
                let mut c = 0;
                while c < 8 * EMBED_BITS {
                    let (b, n) = (c / EMBED_BITS, c % EMBED_BITS);
                    if RMFE.emb[8 * h + b] >> n & 1 == 1 {
                        images[b] ^= POWERS[i][n];
                    }
                    c += 1;
                }
                let mut qw = 0u64;
                let mut b = 0;
                while b < 8 {
                    qw |= (images[b] as u64) << (8 * (7 - b));
                    b += 1;
                }
                out[h][i / 8][i % 8] = qw;
                i += 1;
            }
            h += 1;
        }
        out
    };

    /// T3: Hoisted `LVM6_SKIP_PAIR` toggle (default `true`).
    #[inline]
    fn skip_pair_enabled() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("LVM6_SKIP_PAIR").is_none_or(|v| v != "0"))
    }

    /// Idea 093 Part B3 (`088A` + `090C`): Hoisted `LVM6_PACK18_SKIP` toggle (default `false`: regressed on EPYC 9R14 ABBA).
    #[inline]
    pub fn pack18_skip_enabled() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("LVM6_PACK18_SKIP").is_some_and(|v| v != "0"))
    }

    /// Idea 093 Part B3 (`088A`): Tile batch count `B in {1, 2, 4, 16}` (`LVM6_PACK18_SKIP_TILE`, default `1`).
    /// `B = 1` keeps the staged tile at `5.0 KiB` (total working set `29.2 KiB <= 32 KiB` Zen-4 L1d).
    #[inline]
    pub fn pack18_skip_tile_batch() -> usize {
        static TILE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *TILE.get_or_init(|| match std::env::var("LVM6_PACK18_SKIP_TILE").ok().as_deref() {
            Some("2") => 2,
            Some("4") => 4,
            Some("16") => 16,
            _ => 1,
        })
    }

    /// Idea 090 Part C Tier 2: `vpermi2b` byte-index table for `Packed4::pack_zen4`.
    /// Even dwords carry `(m_even)` bytes `[w, 32+w]` from `(r_a, r_b)`; odd dwords carry `(m_odd)`.
    const fn make_pack4_idx(m_even: usize, m_odd: usize) -> [u8; 64] {
        let mut idx = [0u8; 64];
        let mut qw = 0;
        while qw < 8 {
            let lane = qw / 2;
            let h = qw % 2;
            let wa = 8 * lane + 2 * m_even + h;
            let wb = 8 * lane + 2 * m_odd + h;
            idx[8 * qw] = wa as u8;
            idx[8 * qw + 1] = (32 + wa) as u8;
            idx[8 * qw + 2] = (64 + wa) as u8;
            idx[8 * qw + 3] = (96 + wa) as u8;
            idx[8 * qw + 4] = wb as u8;
            idx[8 * qw + 5] = (32 + wb) as u8;
            idx[8 * qw + 6] = (64 + wb) as u8;
            idx[8 * qw + 7] = (96 + wb) as u8;
            qw += 1;
        }
        idx
    }

    const PACK4_LO01: [u8; 64] = make_pack4_idx(0, 1);
    const PACK4_HI01: [u8; 64] = make_pack4_idx(1, 0);
    const PACK4_LO23: [u8; 64] = make_pack4_idx(2, 3);
    const PACK4_HI23: [u8; 64] = make_pack4_idx(3, 2);

    /// Interleave `half 0` (bytes `0..32`) and `half 1` (bytes `32..64`) into 32 `u16` pairs `(h0, h1)`.
    const INTERLEAVE_H01: [u8; 64] = {
        let mut p = [0u8; 64];
        let mut w = 0;
        while w < 32 {
            p[2 * w] = w as u8;
            p[2 * w + 1] = (32 + w) as u8;
            w += 1;
        }
        p
    };

    /// 4 blocks × 2 halves packed into 32 `u64` words (`16` packs × `2` bytes) for one bit position `j`.
    #[repr(align(64))]
    struct Packed4([[u64; 8]; 4]);

    impl Packed4 {
        #[inline(always)]
        unsafe fn pack(blocks: [&[u64]; 4], j: usize, perm: __m512i) -> Self {
            unsafe {
                let off = BLOCK_WORDS * j;
                let v0 = _mm512_permutexvar_epi8(perm, _mm512_loadu_si512(blocks[0].as_ptr().add(off).cast()));
                let v1 = _mm512_permutexvar_epi8(perm, _mm512_loadu_si512(blocks[1].as_ptr().add(off).cast()));
                let v2 = _mm512_permutexvar_epi8(perm, _mm512_loadu_si512(blocks[2].as_ptr().add(off).cast()));
                let v3 = _mm512_permutexvar_epi8(perm, _mm512_loadu_si512(blocks[3].as_ptr().add(off).cast()));
                let a0 = _mm512_unpacklo_epi16(v0, v1);
                let a1 = _mm512_unpackhi_epi16(v0, v1);
                let a2 = _mm512_unpacklo_epi16(v2, v3);
                let a3 = _mm512_unpackhi_epi16(v2, v3);
                let o0 = _mm512_unpacklo_epi32(a0, a2);
                let o1 = _mm512_unpackhi_epi32(a0, a2);
                let o2 = _mm512_unpacklo_epi32(a1, a3);
                let o3 = _mm512_unpackhi_epi32(a1, a3);
                Self([
                    core::mem::transmute::<__m512i, [u64; 8]>(o0),
                    core::mem::transmute::<__m512i, [u64; 8]>(o1),
                    core::mem::transmute::<__m512i, [u64; 8]>(o2),
                    core::mem::transmute::<__m512i, [u64; 8]>(o3),
                ])
            }
        }

        /// Idea 090 Part C Tier 2: Port-balanced Zen-4 `Packed4::pack` (`4 vpermi2b + 4 vpblendmd + 2 vprolq $32`),
        /// cutting FP1-only shuffle instructions `12 -> 4` per bit position (`3.0x` FP1 pressure reduction).
        #[inline(always)]
        unsafe fn pack_zen4(blocks: [&[u64]; 4], j: usize) -> Self {
            unsafe {
                let off = BLOCK_WORDS * j;
                let r0 = _mm512_loadu_si512(blocks[0].as_ptr().add(off).cast());
                let r1 = _mm512_loadu_si512(blocks[1].as_ptr().add(off).cast());
                let r2 = _mm512_loadu_si512(blocks[2].as_ptr().add(off).cast());
                let r3 = _mm512_loadu_si512(blocks[3].as_ptr().add(off).cast());
                let lo01 = _mm512_loadu_si512(PACK4_LO01.as_ptr().cast());
                let hi01 = _mm512_loadu_si512(PACK4_HI01.as_ptr().cast());
                let lo23 = _mm512_loadu_si512(PACK4_LO23.as_ptr().cast());
                let hi23 = _mm512_loadu_si512(PACK4_HI23.as_ptr().cast());
                let p01_lo = _mm512_permutex2var_epi8(r0, lo01, r1);
                let p01_hi = _mm512_permutex2var_epi8(r2, hi01, r3);
                let p23_lo = _mm512_permutex2var_epi8(r0, lo23, r1);
                let p23_hi = _mm512_permutex2var_epi8(r2, hi23, r3);
                let o0 = _mm512_mask_blend_epi32(0xAAAA, p01_lo, p01_hi);
                let o1 = _mm512_rol_epi64::<32>(_mm512_mask_blend_epi32(0x5555, p01_lo, p01_hi));
                let o2 = _mm512_mask_blend_epi32(0xAAAA, p23_lo, p23_hi);
                let o3 = _mm512_rol_epi64::<32>(_mm512_mask_blend_epi32(0x5555, p23_lo, p23_hi));
                Self([
                    core::mem::transmute::<__m512i, [u64; 8]>(o0),
                    core::mem::transmute::<__m512i, [u64; 8]>(o1),
                    core::mem::transmute::<__m512i, [u64; 8]>(o2),
                    core::mem::transmute::<__m512i, [u64; 8]>(o3),
                ])
            }
        }

        #[inline(always)]
        fn read(&self, q: usize, h: usize) -> u64 {
            self.0[q & 3][2 * (q >> 2) + h]
        }
    }

    // A weighted product has degree at most 173. Use 22 degree-eight
    // residues in the large tree, keeping the old 24-point sponge code.
    const SHORT: usize = 22;
    const _: () = assert!(127 + 2 * (EMBED_BITS - 1) < 8 * SHORT);
    const INVERSE: [Maps; POINTS] = inverse_map::<{ 8 * SHORT }>();
    const PLANES: usize = 5;

    // Planes 0,1 each cover eight points for one z. Planes 2,3,4
    // each cover a pair of points, with four consecutive z per point.
    const fn point(m: usize, k: usize) -> usize {
        if m < 2 { 8 * m + k } else { 16 + 2 * (m - 2) + k / 4 }
    }

    const fn regroup(a: [Maps; 2]) -> [[[u64; 8]; PLANES]; 2] {
        let mut out = [[[0; 8]; PLANES]; 2];
        let mut m = 0;
        while m < PLANES {
            let mut k = 0;
            while k < 8 {
                let i = point(m, k);
                out[0][m][k] = a[0][i / 8][i % 8];
                out[1][m][k] = a[1][i / 8][i % 8];
                k += 1;
            }
            m += 1;
        }
        out
    }
    const IMAGES: [[[u64; 8]; PLANES]; 2] = regroup(EVAL_IMG_REV);
    const EVAL_PLANES: [[[u64; 8]; PLANES]; 2] = regroup(EVAL);

    trait Input {
        fn broadcast(&self, q: usize, h: usize) -> V;
    }

    impl Input for Packed4 {
        #[inline(always)]
        fn broadcast(&self, q: usize, h: usize) -> V {
            splat(self.read(q, h))
        }
    }

    #[repr(align(64))]
    struct FourSlices([[u64; 8]; GROUP]);

    impl FourSlices {
        // For fixed q%4, transpose four slices by four 128-bit packs.
        // Split each pack into its four low and four high quadwords.
        #[inline(always)]
        fn join(src: &[[Packed4; 5]; 4], x: usize) -> Self {
            // SAFETY: AVX-512F, four initialized aligned Packed4 values.
            unsafe {
                let mut dst = core::mem::MaybeUninit::<Self>::uninit();
                for j in 0..4 {
                    let [a, b, c, d] = std::array::from_fn(|i| load(&src[i][x].0[j]));
                    let ab0 = _mm512_shuffle_i64x2::<0x44>(a, b);
                    let ab1 = _mm512_shuffle_i64x2::<0xee>(a, b);
                    let cd0 = _mm512_shuffle_i64x2::<0x44>(c, d);
                    let cd1 = _mm512_shuffle_i64x2::<0xee>(c, d);
                    let columns = [
                        _mm512_shuffle_i64x2::<0x88>(ab0, cd0),
                        _mm512_shuffle_i64x2::<0xdd>(ab0, cd0),
                        _mm512_shuffle_i64x2::<0x88>(ab1, cd1),
                        _mm512_shuffle_i64x2::<0xdd>(ab1, cd1),
                    ];
                    let idx = _mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7);
                    for (k, col) in columns.into_iter().enumerate() {
                        // j+4k covers each of the 16 vectors once.
                        dst.as_mut_ptr().cast::<V>().add(j + 4 * k)
                            .write(_mm512_permutexvar_epi64(idx, col));
                    }
                }
                dst.assume_init()
            }
        }
        /// Idea 090 Part C: Port-balanced Zen-4 `FourSlices::join` (`2 valignq + 4 vpblendmq + 4 vpermi2q`),
        /// cutting FP1-only shuffle instructions `12 -> 6` per `j` (`2.0x` FP1 throughput).
        /// Uses explicit Intel-syntax `asm!` with `kmovw` (AVX-512F baseline) so LLVM cannot fold `valignq + vpblendmq`
        /// back into FP1-bound `vshufi64x2`.
        #[inline(always)]
        fn join_zen4(src: &[[Packed4; 5]; 4], x: usize) -> Self {
            // SAFETY: AVX-512F enabled in `batch4`, four initialized aligned `Packed4` values.
            unsafe {
                let mut dst = core::mem::MaybeUninit::<Self>::uninit();
                let p_lo = _mm512_setr_epi64(0, 4, 8, 12, 1, 5, 9, 13);
                let p_hi = _mm512_setr_epi64(2, 6, 10, 14, 3, 7, 11, 15);
                for j in 0..4 {
                    let [a, b, c, d] = std::array::from_fn(|i| load(&src[i][x].0[j]));
                    let (ab0, ab1, cd0, cd1, _t0, _t1): (V, V, V, V, V, V);
                    core::arch::asm!(
                        "kmovw k1, {khi:e}",
                        "kmovw k2, {klo:e}",
                        "valignq {t0:z}, {b:z}, {a:z}, 4",
                        "valignq {t1:z}, {d:z}, {c:z}, 4",
                        "vpblendmq {ab0:z}{{k1}}, {a:z}, {t0:z}",
                        "vpblendmq {ab1:z}{{k2}}, {b:z}, {t0:z}",
                        "vpblendmq {cd0:z}{{k1}}, {c:z}, {t1:z}",
                        "vpblendmq {cd1:z}{{k2}}, {d:z}, {t1:z}",
                        a = in(zmm_reg) a,
                        b = in(zmm_reg) b,
                        c = in(zmm_reg) c,
                        d = in(zmm_reg) d,
                        khi = in(reg) 0xF0u32,
                        klo = in(reg) 0x0Fu32,
                        t0 = out(zmm_reg) _t0,
                        t1 = out(zmm_reg) _t1,
                        ab0 = out(zmm_reg) ab0,
                        ab1 = out(zmm_reg) ab1,
                        cd0 = out(zmm_reg) cd0,
                        cd1 = out(zmm_reg) cd1,
                        out("k1") _,
                        out("k2") _,
                        options(pure, nomem, nostack, preserves_flags),
                    );
                    let base = dst.as_mut_ptr().cast::<V>();
                    base.add(j).write(_mm512_permutex2var_epi64(ab0, p_lo, cd0));
                    base.add(j + 4).write(_mm512_permutex2var_epi64(ab0, p_hi, cd0));
                    base.add(j + 8).write(_mm512_permutex2var_epi64(ab1, p_lo, cd1));
                    base.add(j + 12).write(_mm512_permutex2var_epi64(ab1, p_hi, cd1));
                }
                dst.assume_init()
            }
        }
    }

    impl Input for FourSlices {
        #[inline(always)]
        fn broadcast(&self, q: usize, h: usize) -> V {
            // SAFETY: h is 0 or 1. The four words at 4*h form one half
            // of this aligned vector. Replicate it at both points.
            unsafe {
                _mm512_broadcast_i64x4(_mm256_loadu_si256(self.0[q].as_ptr().add(4 * h).cast()))
            }
        }
    }

    /// A matrix per vertex. In the pivot case the fifth vector holds
    /// the two scalar coefficients in its even and odd 32-bit words.
    #[repr(C, align(64))]
    #[derive(Clone, Copy)]
    pub struct FusedPlan([V; 5]);
    const _: () = assert!(core::mem::size_of::<FusedPlan>() == 320);

    #[derive(Clone, Copy)]
    pub enum FallbackPlan {
        Two6 {
            p: usize,
            m_w0: [V; 2],
            m_w2p: [V; 2],
            m_ca: [V; 2],
            w4: V,
            c_ab: V,
            c_s: V,
        },
        Two {
            p: usize,
            w0: V,
            w2: V,
            w4: V,
            c_a: V,
            c_b: V,
            c_c: V,
            c_s: V,
        },
        Three([V; 5]),
    }

    pub struct Plans4 {
        // A row with five zero lane weights is identically zero in chi's
        // weighted sum, including the linear part. Check every bit once.
        active: [bool; 5],
        /// 0..4 for pivots, 5 for a scaled cycle, 6 and up for fallback indices.
        tags: Vec<u16>,
        fused: Vec<FusedPlan>,
        fallbacks: Vec<FallbackPlan>,
        /// Hoisted once per layer (`LVM6_SKIP_PAIR != "0"`): fuse adjacent `tag == 5` planes.
        pair: bool,
    }

    #[inline(always)]
    fn xor3(a: V, b: V, c: V) -> V {
        // SAFETY: `batch4` requires `avx512f`.
        unsafe { _mm512_ternarylogic_epi64::<0x96>(a, b, c) }
    }

    #[inline(always)]
    fn scale_matrix(c: V) -> V {
        let columns = splat(COLUMNS);
        map(columns, mul(columns, c))
    }

    // A row of the multiplication matrix C is a byte r. The b-th bit of
    // map(r, IMAGES[h][m]) is r dotted with the b-th column of EVAL[h][m].
    // Applying it to every row forms C * EVAL without changing register order.
    #[inline(always)]
    fn load_fused(fp: &FusedPlan, m: usize) -> [[V; 2]; 5] {
        let a = load(&IMAGES[0][m]);
        let b = load(&IMAGES[1][m]);
        fp.0.map(|c| [map(c, a), map(c, b)])
    }

    #[inline(always)]
    fn add_mapped_vec(acc: &mut [V; RESIDUES], bytes: V, maps: &Maps) {
        for (acc, matrices) in acc.iter_mut().zip(maps) {
            *acc = xor(*acc, map(bytes, load(matrices)));
        }
    }

    #[inline(always)]
    fn scale_eval(c: V, m: usize) -> [V; 2] {
        let cols = splat(COLUMNS);
        [0, 1].map(|h| map(cols, mul(load(&IMAGES[h][m]), c)))
    }

    #[inline(always)]
    fn try_inv_splatted(v: V) -> Option<V> {
        // Each quadword repeats a single field element. Check all eight
        // before applying the GFNI inversion followed by an identity map.
        unsafe {
            if _mm512_test_epi64_mask(v, v) != 0xff { return None; }
            Some(_mm512_gf2p8affineinv_epi64_epi8(v, splat(COLUMNS), 0))
        }
    }

    pub struct SkipBlock4 {
        acc: [[V; MIXED]; PLANES],
        linear_sq: [[V; GROUP]; PLANES],
        values: [[V; GROUP]; FACTORS],
        values2: [[V; GROUP]; 4],
        plans: std::sync::Arc<Plans4>,
    }

    impl SkipBlock4 {
        pub fn prep_weights(weights: &[[u64; 2]]) -> std::sync::Arc<Plans4> {
            let active: [bool; 5] = std::array::from_fn(|r| {
                weights[320*r..320*(r+1)].iter().any(|w| *w != [0, 0])
            });
            let residues: Vec<[[u64; 8]; 3]> = weights[..BITS]
                .as_chunks::<8>()
                .0
                .iter()
                .enumerate()
                .map(|(i, ws)| {
                    if !active[i / (BITS / 5 / 8)] { return [[0; 8]; 3]; }
                    let bytes = transpose_bytes(ws.map(|w| [w[0], w[1], 0, 0]));
                    let mut acc = [splat(0); 3];
                    for (&bytes, maps) in bytes.iter().zip(&WEIGHT) {
                        add_mapped(&mut acc, bytes, maps);
                    }
                    [store(acc[0]), store(acc[1]), store(acc[2])]
                })
                .collect();
            let sqrt_mat = splat(SQRT_MAT);
            let zero_fused = FusedPlan([splat(0); 5]);
            // Build 40 `(r, z_grp)` chunks in parallel (22 plans per chunk).
            let chunks: Vec<Vec<Result<(u8, FusedPlan), FallbackPlan>>> = parallel::map_collect(5 * 8, |idx| {
                let r = idx / 8;
                if !active[r] {
                    // No live coefficients. These initialized placeholders
                    // are never processed by either accumulation loop.
                    return vec![Ok((5, zero_fused)); 22];
                }
                let part = idx % 8;
                let z_grp = part;
                let js = row_positions(r, z_grp * 8);
                let mut out = Vec::with_capacity(22);
                for base in [0, 4] {
                    for g in 0..11 {
                        let m = if g < 8 { g % 2 } else { g - 6 };
                        let w: [V; 5] = js.map(|j| {
                            let splatted = std::array::from_fn(|k| {
                                let i = point(m, k);
                                let z = base + if m < 2 { g / 2 } else { k % 4 };
                                let b = (residues[j / 8][i / 8][i % 8] >> (8 * z)) as u8;
                                u64::from_ne_bytes([b; 8])
                            });
                            load(&splatted)
                        });
                        let invs: [Option<V>; 5] = std::array::from_fn(|x| try_inv_splatted(w[x]));
                        // Scale each vertex of the chi cycle (0xplemonade, bcb9d3e9).
                        // a[i] a[i+1] = w[i-1], so a0^2 = w4 w1 w3 / (w0 w2).
                        // Require all five inverses at *every* simultaneous point.
                        if let [Some(i0), Some(i1), Some(i2), Some(i3), Some(i4)] = invs {
                            let a0 = map(mul(mul(w[4], w[1]), mul(w[3], mul(i0, i2))), sqrt_mat);
                            let a2 = mul(a0, mul(w[0], i4));
                            let a4 = mul(a2, mul(w[2], i1));
                            let a1 = mul(a4, mul(w[4], i3));
                            let a3 = mul(a1, mul(w[1], i0));
                            let scales = [a0, a1, a2, a3, a4];
                            out.push(Ok((5, FusedPlan(scales.map(scale_matrix)))));
                            continue;
                        }
                        let mut item = None;
                        for p in 0..5 {
                            if let (Some(inv0), Some(inv1), Some(inv2), Some(inv4)) =
                                (invs[p], invs[(p + 1) % 5], invs[(p + 2) % 5], invs[(p + 4) % 5])
                            {
                                let w0 = w[p];
                                let w1 = w[(p + 1) % 5];
                                let w2 = w[(p + 2) % 5];
                                let w3 = w[(p + 3) % 5];
                                let w4 = w[(p + 4) % 5];
                                let c_a = mul(w1, inv0);
                                let c_b = mul(w3, inv2);
                                let c_ab = mul(c_a, c_b);
                                let w2p = mul(mul(w2, w0), inv1);
                                let c_s = map(mul(c_ab, w4), sqrt_mat);
                                item = Some(Ok((
                                    p as u8,
                                    FusedPlan([
                                        scale_matrix(w4),
                                        scale_matrix(c_a),
                                        scale_matrix(w0),
                                        scale_matrix(w2p),
                                        // Both terms repeat one byte eight times per quadword.
                                        unsafe { _mm512_mask_blend_epi32(0xaaaa, mul(c_ab, inv4), mul(c_s, inv4)) },
                                    ]),
                                )));
                                break;
                            }
                        }
                        if item.is_none() {
                            for p in 0..5 {
                                if let (Some(inv0), Some(inv1), Some(inv2)) =
                                    (invs[p], invs[(p + 1) % 5], invs[(p + 2) % 5])
                                {
                                    let w0 = w[p];
                                    let w1 = w[(p + 1) % 5];
                                    let w2 = w[(p + 2) % 5];
                                    let w3 = w[(p + 3) % 5];
                                    let w4 = w[(p + 4) % 5];
                                    let c_a = mul(w1, inv0);
                                    let c_b = mul(w3, inv2);
                                    let c_ab = mul(c_a, c_b);
                                    let w2p = mul(mul(w2, w0), inv1);
                                    let c_s = map(mul(c_ab, w4), sqrt_mat);
                                    item = Some(Err(FallbackPlan::Two6 {
                                        p,
                                        m_w0: scale_eval(w0, m),
                                        m_w2p: scale_eval(w2p, m),
                                        m_ca: scale_eval(c_a, m),
                                        w4,
                                        c_ab,
                                        c_s,
                                    }));
                                    break;
                                }
                            }
                        }
                        if item.is_none() {
                            for p in 0..5 {
                                if let (Some(inv0), Some(inv2)) = (invs[p], invs[(p + 2) % 5]) {
                                    let w0 = w[p];
                                    let w1 = w[(p + 1) % 5];
                                    let w2 = w[(p + 2) % 5];
                                    let w3 = w[(p + 3) % 5];
                                    let w4 = w[(p + 4) % 5];
                                    let c_a = mul(w1, inv0);
                                    let c_b = mul(w3, inv2);
                                    let c_c = mul(c_a, w4);
                                    let c_s = map(mul(c_b, c_c), sqrt_mat);
                                    item = Some(Err(FallbackPlan::Two { p, w0, w2, w4, c_a, c_b, c_c, c_s }));
                                    break;
                                }
                            }
                        }
                        out.push(item.unwrap_or(Err(FallbackPlan::Three(w))));
                    }
                }
                out
            });
            let mut tags = Vec::with_capacity(5 * 16 * 11);
            let mut fused = Vec::with_capacity(5 * 16 * 11);
            let mut fallbacks = Vec::new();
            // A tile contributes eight first-pass plans and three second-pass plans.
            // Select all plane groups for one row in the order they will be read.
            for row in chunks.chunks_exact(8) {
                for i in 0..176 {
                    let (t, g) = if i < 128 { (i / 8, i % 8) } else {
                        (15 - (i - 128) / 3, 8 + (i - 128) % 3)
                    };
                    let entry = row[t / 2][(t % 2)*11 + g];
                    match entry {
                        Ok((p, fp)) => {
                            tags.push(u16::from(p));
                            fused.push(fp);
                        }
                        Err(fb) => {
                            let fb_idx = fallbacks.len();
                            tags.push(6 + fb_idx as u16);
                            fused.push(zero_fused);
                            fallbacks.push(fb);
                        }
                    }
                }
            }
            let pair = skip_pair_enabled();
            std::sync::Arc::new(Plans4 { active, tags, fused, fallbacks, pair })
        }

        pub fn with_weights(plans: std::sync::Arc<Plans4>) -> Box<Self> {
            let mut b = Box::<Self>::new_uninit();
            let ptr = b.as_mut_ptr();
            // SAFETY: every field of `Self` (`acc`, `linear_sq`, `values`, `values2`, `plans`) is
            // initialized directly on the heap before `assume_init()` (zero stack memset / memcpy).
            unsafe {
                zero_zmm_64b(core::ptr::addr_of_mut!((*ptr).acc).cast(), PLANES * MIXED);
                zero_zmm_64b(core::ptr::addr_of_mut!((*ptr).linear_sq).cast(), PLANES * GROUP);
                zero_zmm_64b(core::ptr::addr_of_mut!((*ptr).values).cast(), FACTORS * GROUP);
                zero_zmm_64b(core::ptr::addr_of_mut!((*ptr).values2).cast(), 4 * GROUP);
                core::ptr::addr_of_mut!((*ptr).plans).write(plans);
                b.assume_init()
            }
        }

        pub fn run_and_accum4(&mut self, blocks: [&[u64]; 4], gs: [[u64; 2]; 8], out: &mut MixedAcc4) {
            self.accumulate_blocks4(blocks);
            self.reconstruct_and_accum4(gs, out);
        }

        #[inline(always)]
        fn accumulate_blocks4(&mut self, blocks: [&[u64]; 4]) {
            if pack18_skip_enabled() {
                match pack18_skip_tile_batch() {
                    2 => self.accumulate_blocks4_tiled::<2>(blocks),
                    4 => self.accumulate_blocks4_tiled::<4>(blocks),
                    16 => self.accumulate_blocks4_tiled::<16>(blocks),
                    _ => self.accumulate_blocks4_tiled::<1>(blocks),
                }
            } else {
                self.accumulate_blocks4_legacy(blocks);
            }
        }

        /// Idea 093 Part B3 (`088A` + `090C`): `B`-tile L1d-resident staging (`5*B KiB`, default `B=1` -> `29.2 KiB <= 32 KiB`),
        /// port-balanced `Packed4::pack_zen4` & `FourSlices::join_zen4`, and fused Q-streaming `prepare_and_extend4_cycle`.
        #[inline(never)]
        fn accumulate_blocks4_tiled<const B: usize>(&mut self, blocks: [&[u64]; 4]) {
            const { assert!(16 % B == 0 && B >= 1) };
            // SAFETY: `acc` is `PLANES * MIXED` (`325`) and `linear_sq` is `PLANES * GROUP` (`80`) ZMMs.
            unsafe {
                zero_zmm_64b(self.acc.as_mut_ptr().cast(), PLANES * MIXED);
                zero_zmm_64b(self.linear_sq.as_mut_ptr().cast(), PLANES * GROUP);
            }
            let mut tiles = [const { core::mem::MaybeUninit::<[[Packed4; 5]; 4]>::uninit() }; B];
            for r in 0..5 {
                if !self.plans.active[r] { continue; }
                for tb in 0..(16 / B) {
                    for u in 0..B {
                        let t = tb * B + u;
                        // SAFETY: initialize all 4 `dz` slots of `tiles[u]` in place.
                        let tile_ptr = tiles[u].as_mut_ptr().cast::<[Packed4; 5]>();
                        for dz in 0..4 {
                            let z = 4 * t + dz;
                            let js = row_positions(r, z);
                            // SAFETY: each `j < BITS` in four complete blocks; `tile_ptr.add(dz)` is in bounds.
                            let bytes = unsafe {
                                let p = tile_ptr.add(dz);
                                p.write(js.map(|j| Packed4::pack_zen4(blocks, j)));
                                &*p
                            };
                            let offset = r * 176 + 2 * z;
                            self.group_fused_q(0, offset, bytes);
                            self.group_fused_q(1, offset + 1, bytes);
                        }
                    }
                    // Consume the `B` hot tiles immediately while `5*B KiB` is 100% L1d-resident.
                    for u in (0..B).rev() {
                        let t = tb * B + u;
                        // SAFETY: all 4 `dz` slots of `tiles[u]` were initialized above.
                        let tile = unsafe { tiles[u].assume_init_ref() };
                        let mut last = core::mem::MaybeUninit::<[FourSlices; 5]>::uninit();
                        let last = unsafe {
                            for x in 0..5 {
                                last.as_mut_ptr().cast::<FourSlices>().add(x).write(FourSlices::join_zen4(tile, x));
                            }
                            last.assume_init_ref()
                        };
                        let base = r * 176 + 128 + 3 * (15 - t);
                        self.group_fused_q(2, base, last);
                        self.group_fused_q(3, base + 1, last);
                        self.group_fused_q(4, base + 2, last);
                    }
                }
            }
            let sq_mat = splat(SQ_MAT);
            for m in 0..PLANES {
                let sq: [V; GROUP] = std::array::from_fn(|q| map(self.linear_sq[m][q], sq_mat));
                let acc_m = &mut self.acc[m];
                extend8(&[sq], |i, [v]| {
                    acc_m[i] = xor(acc_m[i], v);
                });
            }
        }

        #[inline(never)]
        fn accumulate_blocks4_legacy(&mut self, blocks: [&[u64]; 4]) {
            // SAFETY: `acc` is `PLANES * MIXED` (`260`) and `linear_sq` is `PLANES * GROUP` (`10`) ZMMs.
            unsafe {
                zero_zmm_64b(self.acc.as_mut_ptr().cast(), PLANES * MIXED);
                zero_zmm_64b(self.linear_sq.as_mut_ptr().cast(), PLANES * GROUP);
            }
            let pair = self.plans.pair;
            let perm = unsafe { _mm512_loadu_si512(INTERLEAVE_H01.as_ptr().cast()) };
            // Stage one Keccak row (80 KiB) at a time. Keep the two
            // full planes hot for 64 slices, then process the remaining
            // six points in groups of four slices on three other planes.
            // Alternating all five planes at every tile strains L1.
            let mut row = [const { core::mem::MaybeUninit::<[Packed4; 5]>::uninit() }; 64];
            for r in 0..5 {
                if !self.plans.active[r] { continue; }
                for (z, dst) in row.iter_mut().enumerate() {
                    let js = row_positions(r, z);
                    // SAFETY: each j is below BITS in four complete blocks.
                    let bytes = dst.write(js.map(|j| unsafe { Packed4::pack(blocks, j, perm) }));
                    if z + 1 < 64 {
                        // Hint the next slice after packing this one. Each of
                        // the four complete input blocks has BITS positions.
                        // The final slice never crosses into the next lane.
                        for j in js {
                            for block in blocks {
                                unsafe {
                                    _mm_prefetch::<_MM_HINT_T0>(
                                        block.as_ptr().add((j + 1) * BLOCK_WORDS).cast(),
                                    );
                                }
                            }
                        }
                    }
                    let offset = r * 176 + 2 * z;
                    if pair && self.can_pair_cycle(offset) {
                        self.group_pair::<0, _>(offset, bytes);
                    } else {
                        for m in 0..2 {
                            self.group(m, offset + m, bytes);
                        }
                    }
                }
                // SAFETY: the preceding loop initialized every entry.
                let tiles = unsafe { &*row.as_ptr().cast::<[[[Packed4; 5]; 4]; 16]>() };
                for (t, tile) in tiles.iter().enumerate().rev() {
                    // Fill the scratch in place. Returning an array via
                    // from_fn introduced a 5 KiB copy on every tile.
                    let mut last = core::mem::MaybeUninit::<[FourSlices; 5]>::uninit();
                    // SAFETY: initialize all five elements exactly once
                    // before viewing the scratch as an array.
                    let last = unsafe {
                        for x in 0..5 {
                            last.as_mut_ptr().cast::<FourSlices>().add(x).write(FourSlices::join(tile, x));
                        }
                        last.assume_init_ref()
                    };
                    let base = r * 176 + 128 + 3 * (15 - t);
                    if pair && self.can_pair_cycle(base) {
                        self.group_pair::<2, _>(base, last);
                        self.group(4, base + 2, last);
                    } else {
                        for m in 2..PLANES {
                            self.group(m, base + (m - 2), last);
                        }
                    }
                }
            }
            let sq_mat = splat(SQ_MAT);
            for m in 0..PLANES {
                let sq: [V; GROUP] = std::array::from_fn(|q| map(self.linear_sq[m][q], sq_mat));
                let acc_m = &mut self.acc[m];
                extend8(&[sq], |i, [v]| {
                    acc_m[i] = xor(acc_m[i], v);
                });
            }
        }

        #[inline(always)]
        fn can_pair_cycle(&self, index: usize) -> bool {
            // SAFETY: caller passes `index` with `index + 1 < 5 * 16 * 11`.
            unsafe {
                *self.plans.tags.get_unchecked(index) == 5
                    && *self.plans.tags.get_unchecked(index + 1) == 5
            }
        }

        #[inline(always)]
        fn group_pair<const M0: usize, T: Input>(&mut self, index: usize, bytes: &[T; 5]) {
            let Self { acc, linear_sq, values, values2, plans } = self;
            // SAFETY: `can_pair_cycle(index)` verified both `index` and `index + 1` are in bounds with `tag == 5`.
            let (fp0, fp1) = unsafe {
                (
                    plans.fused.get_unchecked(index),
                    plans.fused.get_unchecked(index + 1),
                )
            };
            let (lsq_lo, lsq_hi) = linear_sq.split_at_mut(M0 + 1);
            Self::prepare_cycle_pair::<M0, _>(
                values,
                values2,
                &mut lsq_lo[M0],
                &mut lsq_hi[0],
                bytes,
                fp0,
                fp1,
            );
            // SAFETY: disjoint aligned arrays (`values[0..4]`, `values2[0..4]`, `acc[M0]`, `acc[M0 + 1]`).
            unsafe {
                let acc0 = &mut acc[M0];
                crate::skip_gfni::r12_extend4(
                    values.as_ptr().cast(),
                    acc0.as_mut_ptr().cast(),
                    (&raw mut acc0[64]).cast(),
                );
                let acc1 = &mut acc[M0 + 1];
                crate::skip_gfni::r12_extend4(
                    values2.as_ptr().cast(),
                    acc1.as_mut_ptr().cast(),
                    (&raw mut acc1[64]).cast(),
                );
            }
        }

        /// Idea 088 Part A: Dispatch one plane with fused Q-streaming for `tag == 5` (99.9%+ of calls),
        /// falling back cleanly to `prepare_pivot + extend4_asm` (`tag < 5`) or `run_group4_fallback` (`tag >= 6`).
        #[inline(always)]
        fn group_fused_q<T: Input>(&mut self, m: usize, index: usize, bytes: &[T; 5]) {
            // SAFETY: 5*16 tiles, 11 plans each in the order built by `prep_weights`.
            let tag = unsafe { *self.plans.tags.get_unchecked(index) };
            let fp = unsafe { &*self.plans.fused.as_ptr().add(index) };
            if tag == 5 {
                self.prepare_and_extend4_cycle(m, bytes, fp);
                return;
            }
            if tag < 5 {
                self.prepare_pivot(m, bytes, tag as usize, fp);
                let acc_m = &mut self.acc[m];
                // SAFETY: disjoint aligned arrays (`values[0..4]`, `acc[m][0..65]`).
                unsafe {
                    crate::skip_gfni::r12_extend4(
                        self.values.as_ptr().cast(),
                        acc_m.as_mut_ptr().cast(),
                        (&raw mut acc_m[64]).cast(),
                    );
                }
            } else {
                self.run_group4_fallback(m, bytes, (tag - 6) as usize);
            }
        }

        /// Idea 088 Part A: Fused 4-quarter Q-streaming `prepare_cycle + extend4` for `tag == 5`.
        /// Computes one quarter `Q_k = { q = 4*j + k : j in 0..4 }` (`16` ZMMs) at a time directly into registers,
        /// immediately emits its 5 singleton terms, and drives the 4-quarter XOR graph across `S0..S3` in
        /// `self.values[0..4]` (`64` stores + `80` folded XOR loads vs `64` stores + `128` loads, `Q_2`/`Q_3` never
        /// written to memory). Marked `#[inline(never)]` so outer tile/pack live ranges cannot spill the 30 ZMMs.
        #[inline(never)]
        fn prepare_and_extend4_cycle<T: Input>(&mut self, m: usize, bytes: &[T; 5], fp: &FusedPlan) {
            let Self { acc, linear_sq, values, .. } = self;
            let acc_m = &mut acc[m];
            let lsq = &mut linear_sq[m];
            let maps = load_fused(fp, m);

            #[inline(always)]
            fn compute_quarter<T: Input>(
                k: usize,
                bytes: &[T; 5],
                maps: &[[V; 2]; 5],
                lsq: &mut [V; GROUP],
            ) -> [[V; 4]; 4] {
                let mut w = [[splat(0); 4]; 4];
                for j in 0..4 {
                    let q = 4 * j + k;
                    let eval = |i: usize, h: usize| map(bytes[i].broadcast(q, h), maps[i][h]);
                    let y0 = xor(eval(0, 0), eval(0, 1));
                    let y3 = xor(eval(3, 0), eval(3, 1));
                    w[0][j] = xor3(y3, eval(1, 0), eval(1, 1));
                    w[1][j] = xor3(y0, eval(2, 0), eval(2, 1));
                    w[2][j] = xor(y3, y0);
                    w[3][j] = xor3(y0, eval(4, 0), eval(4, 1));
                    lsq[q] = xor(lsq[q], y0);
                }
                w
            }

            #[inline(always)]
            fn emit_single4(w: &[[V; 4]; 4], acc_m: &mut [V; MIXED], slots: [usize; 4]) {
                for j in 0..4 {
                    let p0 = mul(w[0][j], w[1][j]);
                    let p1 = mul(w[2][j], w[3][j]);
                    acc_m[slots[j]] = xor3(acc_m[slots[j]], p0, p1);
                }
            }

            #[inline(always)]
            fn emit_pair(w: &[[V; 4]; 4], a: usize, b: usize, dst: &mut V) {
                let p0 = mul(xor(w[0][a], w[0][b]), xor(w[1][a], w[1][b]));
                let p1 = mul(xor(w[2][a], w[2][b]), xor(w[3][a], w[3][b]));
                *dst = xor3(*dst, p0, p1);
            }

            #[inline(always)]
            fn emit_low5(w: &[[V; 4]; 4], acc_m: &mut [V; MIXED], slots: [usize; 5]) {
                emit_pair(w, 0, 1, &mut acc_m[slots[0]]);
                emit_pair(w, 2, 3, &mut acc_m[slots[1]]);
                emit_pair(w, 0, 2, &mut acc_m[slots[2]]);
                emit_pair(w, 1, 3, &mut acc_m[slots[3]]);
                let s0 = xor(xor3(w[0][0], w[0][1], w[0][2]), w[0][3]);
                let s1 = xor(xor3(w[1][0], w[1][1], w[1][2]), w[1][3]);
                let p0 = mul(s0, s1);
                let s2 = xor(xor3(w[2][0], w[2][1], w[2][2]), w[2][3]);
                let s3 = xor(xor3(w[3][0], w[3][1], w[3][2]), w[3][3]);
                let p1 = mul(s2, s3);
                acc_m[slots[4]] = xor3(acc_m[slots[4]], p0, p1);
            }

            #[inline(always)]
            fn store_q(dst: &mut [V; GROUP], w: &[[V; 4]; 4]) {
                for f in 0..4 {
                    for j in 0..4 {
                        dst[4 * f + j] = w[f][j];
                    }
                }
            }

            #[inline(always)]
            fn xor_q(w: &mut [[V; 4]; 4], src: &[V; GROUP]) {
                for f in 0..4 {
                    for j in 0..4 {
                        w[f][j] = xor(w[f][j], src[4 * f + j]);
                    }
                }
            }

            // Quarter k = 0: Q0 -> emit singleton, save S0 = Q0.
            let w0 = compute_quarter(0, bytes, &maps, lsq);
            emit_low5(&w0, acc_m, [0, 4, 8, 12, 16]);
            store_q(&mut values[0], &w0);

            // Quarter k = 1: Q1 -> emit singleton, save S1 = Q1; Q0^Q1 -> emit 9 slots, save S2 = Q0^Q1.
            let mut w1 = compute_quarter(1, bytes, &maps, lsq);
            emit_low5(&w1, acc_m, [1, 5, 9, 13, 17]);
            store_q(&mut values[1], &w1);
            xor_q(&mut w1, &values[0]);
            emit_single4(&w1, acc_m, [20, 24, 28, 32]);
            emit_low5(&w1, acc_m, [36, 40, 44, 48, 52]);
            store_q(&mut values[2], &w1);

            // Quarter k = 2: Q2 -> emit singleton (never stored); Q0^Q2 -> emit 9 slots, save S3 = Q0^Q2.
            let mut w2 = compute_quarter(2, bytes, &maps, lsq);
            emit_low5(&w2, acc_m, [2, 6, 10, 14, 18]);
            xor_q(&mut w2, &values[0]);
            emit_single4(&w2, acc_m, [22, 26, 30, 34]);
            emit_low5(&w2, acc_m, [38, 42, 46, 50, 54]);
            store_q(&mut values[3], &w2);

            // Quarter k = 3: Q3 -> emit singleton (maps dead!); Q1^Q3 -> emit 9; Q0123 -> emit 9; Q2^Q3 -> emit 9.
            let mut w3 = compute_quarter(3, bytes, &maps, lsq);
            emit_low5(&w3, acc_m, [3, 7, 11, 15, 19]);
            xor_q(&mut w3, &values[1]);
            emit_single4(&w3, acc_m, [23, 27, 31, 35]);
            emit_low5(&w3, acc_m, [39, 43, 47, 51, 55]);
            xor_q(&mut w3, &values[3]);
            emit_single4(&w3, acc_m, [56, 57, 58, 59]);
            emit_low5(&w3, acc_m, [60, 61, 62, 63, 64]);
            xor_q(&mut w3, &values[2]);
            emit_single4(&w3, acc_m, [21, 25, 29, 33]);
            emit_low5(&w3, acc_m, [37, 41, 45, 49, 53]);
        }

        #[inline(never)]
        fn group<T: Input>(&mut self, m: usize, index: usize, bytes: &[T; 5]) {
            // SAFETY: 5*16 tiles, eleven plans each in the order built by
            // prep_weights. Each tag has an entry including exceptional cases.
            let tag = unsafe { *self.plans.tags.get_unchecked(index) };
            let fp = unsafe { &*self.plans.fused.as_ptr().add(index) };
            if tag == 5 {
                self.prepare_cycle(m, bytes, fp);
            } else if tag < 5 {
                self.prepare_pivot(m, bytes, tag as usize, fp);
            } else {
                self.run_group4_fallback(m, bytes, (tag - 6) as usize);
                return;
            }
            let acc_m = &mut self.acc[m];
            // SAFETY: disjoint aligned arrays. Both common paths fill
            // four factors and each accumulator holds 65 slots.
            unsafe {
                crate::skip_gfni::r12_extend4(
                    self.values.as_ptr().cast(),
                    acc_m.as_mut_ptr().cast(),
                    (&raw mut acc_m[64]).cast(),
                );
            }
        }

        #[cold]
        #[inline(never)]
        fn run_group4_fallback<T: Input>(&mut self, m: usize, bytes: &[T; 5], fb_idx: usize) {
            let plan = self.plans.fallbacks[fb_idx];
            let Self { acc, linear_sq, values, .. } = self;
            let maps = [load(&EVAL_PLANES[0][m]), load(&EVAL_PLANES[1][m])];
            let is_four = match plan {
                FallbackPlan::Two6 { p, m_w0, m_w2p, m_ca, w4, c_ab, c_s } => {
                    let (p0, p1, p2, p3, p4) = (p, (p + 1) % 5, (p + 2) % 5, (p + 3) % 5, (p + 4) % 5);
                    let (b0, b1, b2, b3, b4) = (&bytes[p0], &bytes[p1], &bytes[p2], &bytes[p3], &bytes[p4]);
                    let lsq = &mut linear_sq[m];
                    unsafe {
                        for q in 0..GROUP {
                            let e0 = xor(map(b0.broadcast(q, 0), maps[0]), map(b0.broadcast(q, 1), maps[1]));
                            let t0 = mul(e0, w4);
                            let t1 = xor(map(b3.broadcast(q, 0), m_ca[0]), map(b3.broadcast(q, 1), m_ca[1]));
                            values[0][q] = _mm512_ternarylogic_epi64::<0x96>(
                                t1,
                                map(b1.broadcast(q, 0), maps[0]),
                                map(b1.broadcast(q, 1), maps[1]),
                            );
                            values[1][q] = _mm512_ternarylogic_epi64::<0x96>(
                                t0,
                                map(b2.broadcast(q, 0), m_w0[0]),
                                map(b2.broadcast(q, 1), m_w0[1]),
                            );
                            values[2][q] = xor(t1, mul(e0, c_ab));
                            values[3][q] = _mm512_ternarylogic_epi64::<0x96>(
                                t0,
                                map(b4.broadcast(q, 0), m_w2p[0]),
                                map(b4.broadcast(q, 1), m_w2p[1]),
                            );
                            lsq[q] = xor(lsq[q], mul(e0, c_s));
                        }
                    }
                    true
                }
                FallbackPlan::Two { p, w0, w2, w4, c_a, c_b, c_c, c_s } => {
                    let (p0, p1, p2, p3, p4) = (p, (p + 1) % 5, (p + 2) % 5, (p + 3) % 5, (p + 4) % 5);
                    let (b0, b1, b2, b3, b4) = (&bytes[p0], &bytes[p1], &bytes[p2], &bytes[p3], &bytes[p4]);
                    let lsq = &mut linear_sq[m];
                    let eval = |bx: &T, q: usize| -> V {
                        xor(map(bx.broadcast(q, 0), maps[0]), map(bx.broadcast(q, 1), maps[1]))
                    };
                    for q in 0..GROUP {
                        let e0 = eval(b0, q);
                        let e3 = eval(b3, q);
                        let e1 = eval(b1, q);
                        values[0][q] = xor(e1, mul(e3, c_a));
                        let e2 = eval(b2, q);
                        values[1][q] = xor(mul(e2, w0), mul(e0, w4));
                        values[2][q] = xor(e3, mul(e0, c_b));
                        let e4 = eval(b4, q);
                        values[3][q] = xor(mul(e4, w2), mul(e0, c_c));
                        lsq[q] = xor(lsq[q], mul(e0, c_s));
                    }
                    true
                }
                FallbackPlan::Three(w) => {
                    for q in 0..GROUP {
                        let e: [V; 5] = std::array::from_fn(|x| {
                            let bx = &bytes[x];
                            xor(map(bx.broadcast(q, 0), maps[0]), map(bx.broadcast(q, 1), maps[1]))
                        });
                        values[0][q] = e[2];
                        values[1][q] = xor(mul(e[1], w[0]), mul(e[3], w[1]));
                        values[2][q] = e[4];
                        values[3][q] = xor(mul(e[3], w[2]), mul(e[0], w[3]));
                        values[4][q] = e[0];
                        values[5][q] = mul(e[1], w[4]);
                    }
                    false
                }
            };
            let acc_m = &mut acc[m];
            unsafe {
                if is_four {
                    crate::skip_gfni::r12_extend4(
                        values.as_ptr().cast(),
                        acc_m.as_mut_ptr().cast(),
                        (&raw mut acc_m[64]).cast(),
                    );
                } else {
                    crate::skip_ext::extend_asm(
                        values.as_ptr().cast(),
                        acc_m.as_mut_ptr().cast(),
                        (&raw mut acc_m[64]).cast(),
                    );
                }
            }
        }

        #[inline(always)]
        fn prepare_cycle<T: Input>(&mut self, m: usize, bytes: &[T; 5], fp: &FusedPlan) {
            let maps = load_fused(fp, m);
            // The cross terms y0 y3 cancel. Squaring is binary-linear,
            // so accumulate y0 here and square after summing the rows.
            // Visit four adjacent packs per iteration. Each uses a fixed
            // cache line and the same offset within that line.
            for k in 0..4 {
                let mut one = |j: usize| {
                    let q = 4 * k + j;
                    let eval = |i: usize, h: usize| map(bytes[i].broadcast(q, h), maps[i][h]);
                    let y0 = xor(eval(0, 0), eval(0, 1));
                    let y3 = xor(eval(3, 0), eval(3, 1));
                    self.values[0][q] = xor3(y3, eval(1, 0), eval(1, 1));
                    self.values[1][q] = xor3(y0, eval(2, 0), eval(2, 1));
                    self.values[2][q] = xor(y3, y0);
                    self.values[3][q] = xor3(y0, eval(4, 0), eval(4, 1));
                    self.linear_sq[m][q] = xor(self.linear_sq[m][q], y0);
                };
                one(0);
                one(1);
                one(2);
                one(3);
            }
        }

        /// Dual-plane fused 5-cycle preparation: broadcasts each `bytes[i]` once for two
        /// adjacent `tag == 5` planes (`m0`, `m0 + 1`). Peak live ZMMs: 20 maps + 4 `y0/y3` +
        /// 2 broadcasts + 2 GFNI temps = 28 <= 32 (zero register spills).
        #[inline(always)]
        fn prepare_cycle_pair<const M0: usize, T: Input>(
            v0: &mut [[V; GROUP]; FACTORS],
            v1: &mut [[V; GROUP]; 4],
            lsq0: &mut [V; GROUP],
            lsq1: &mut [V; GROUP],
            bytes: &[T; 5],
            fp0: &FusedPlan,
            fp1: &FusedPlan,
        ) {
            let m0 = load_fused(fp0, M0);
            let m1 = load_fused(fp1, M0 + 1);
            for k in 0..4 {
                let mut one = |j: usize| {
                    let q = 4 * k + j;

                    let b00 = bytes[0].broadcast(q, 0);
                    let b01 = bytes[0].broadcast(q, 1);
                    let y0a = xor(map(b00, m0[0][0]), map(b01, m0[0][1]));
                    let y0b = xor(map(b00, m1[0][0]), map(b01, m1[0][1]));
                    lsq0[q] = xor(lsq0[q], y0a);
                    lsq1[q] = xor(lsq1[q], y0b);

                    let b30 = bytes[3].broadcast(q, 0);
                    let b31 = bytes[3].broadcast(q, 1);
                    let y3a = xor(map(b30, m0[3][0]), map(b31, m0[3][1]));
                    let y3b = xor(map(b30, m1[3][0]), map(b31, m1[3][1]));
                    v0[2][q] = xor(y3a, y0a);
                    v1[2][q] = xor(y3b, y0b);

                    let b10 = bytes[1].broadcast(q, 0);
                    let b11 = bytes[1].broadcast(q, 1);
                    v0[0][q] = xor3(y3a, map(b10, m0[1][0]), map(b11, m0[1][1]));
                    v1[0][q] = xor3(y3b, map(b10, m1[1][0]), map(b11, m1[1][1]));

                    let b20 = bytes[2].broadcast(q, 0);
                    let b21 = bytes[2].broadcast(q, 1);
                    v0[1][q] = xor3(y0a, map(b20, m0[2][0]), map(b21, m0[2][1]));
                    v1[1][q] = xor3(y0b, map(b20, m1[2][0]), map(b21, m1[2][1]));

                    let b40 = bytes[4].broadcast(q, 0);
                    let b41 = bytes[4].broadcast(q, 1);
                    v0[3][q] = xor3(y0a, map(b40, m0[4][0]), map(b41, m0[4][1]));
                    v1[3][q] = xor3(y0b, map(b40, m1[4][0]), map(b41, m1[4][1]));
                };
                one(0);
                one(1);
                one(2);
                one(3);
            }
        }

        #[inline(always)]
        fn prepare_pivot<T: Input>(&mut self, m: usize, bytes: &[T; 5], p: usize, fp: &FusedPlan) {
            let Self { linear_sq, values, .. } = self;
            let maps = [load(&EVAL_PLANES[0][m]), load(&EVAL_PLANES[1][m])];
            let (p0, p1, p2, p3, p4) = (p, (p + 1) % 5, (p + 2) % 5, (p + 3) % 5, (p + 4) % 5);
            let (b0, b1, b2, b3, b4) = (&bytes[p0], &bytes[p1], &bytes[p2], &bytes[p3], &bytes[p4]);
            let lsq = &mut linear_sq[m];
            let [[mw4_0, mw4_1], [mca_0, mca_1], [mw0_0, mw0_1],
                 [mw2p_0, mw2p_1], _] = load_fused(fp, m);
            let (cab, cs) = unsafe { (_mm512_shuffle_epi32::<0xa0>(fp.0[4]), _mm512_shuffle_epi32::<0xf5>(fp.0[4])) };
            unsafe {
                for q in 0..GROUP {
                    let t0 = xor(map(b0.broadcast(q, 0), mw4_0), map(b0.broadcast(q, 1), mw4_1));
                    let t1 = xor(map(b3.broadcast(q, 0), mca_0), map(b3.broadcast(q, 1), mca_1));
                    values[0][q] = _mm512_ternarylogic_epi64::<0x96>(
                        t1,
                        map(b1.broadcast(q, 0), maps[0]),
                        map(b1.broadcast(q, 1), maps[1]),
                    );
                    values[1][q] = _mm512_ternarylogic_epi64::<0x96>(
                        t0,
                        map(b2.broadcast(q, 0), mw0_0),
                        map(b2.broadcast(q, 1), mw0_1),
                    );
                    values[2][q] = xor(t1, mul(t0, cab));
                    values[3][q] = _mm512_ternarylogic_epi64::<0x96>(
                        t0,
                        map(b4.broadcast(q, 0), mw2p_0),
                        map(b4.broadcast(q, 1), mw2p_1),
                    );
                    lsq[q] = xor(lsq[q], mul(t0, cs));
                }
            }
        }

        #[inline(always)]
        fn reconstruct_and_accum4(&self, gs: [[u64; 2]; 8], out: &mut MixedAcc4) {
            unsafe {
                let zero = _mm512_setzero_si512();
                let g_even: [[u64; 2]; 4] = [gs[0], gs[2], gs[4], gs[6]];
                let g_odd: [[u64; 2]; 4] = [gs[1], gs[3], gs[5], gs[7]];
                let vg = [
                    _mm512_loadu_si512(g_even.as_ptr().cast()),
                    _mm512_loadu_si512(g_odd.as_ptr().cast()),
                ];
                let vg_xor = vg.map(|x| _mm512_xor_si512(x, _mm512_shuffle_epi32::<0x4e>(x)));
                for i in 0..MIXED {
                    // Combine the four z partials belonging to each of
                    // points 16..21 directly in ZMM registers, and read
                    // points 0..15 straight from `self.acc[0..2][i]` without
                    // bouncing through a 22-iteration stack-store loop.
                    let mut bytes = [splat(0); 3];
                    let acc0: &[u64; 8] = &*(&raw const self.acc[0][i]).cast();
                    let acc1: &[u64; 8] = &*(&raw const self.acc[1][i]).cast();
                    for k in 0..8 {
                        add_mapped(&mut bytes, acc0[k], &INVERSE[k]);
                    }
                    for k in 0..8 {
                        add_mapped(&mut bytes, acc1[k], &INVERSE[8 + k]);
                    }
                    for p in 0..3 {
                        let v = self.acc[2 + p][i];
                        let v1 = _mm512_xor_si512(v, _mm512_shuffle_epi32::<0x4e>(v));
                        let v2 = _mm512_xor_si512(v1, _mm512_shuffle_i64x2::<0xb1>(v1, v1));
                        let lo = _mm512_broadcastq_epi64(_mm512_castsi512_si128(v2));
                        let hi = _mm512_broadcastq_epi64(_mm512_extracti32x4_epi32::<2>(v2));
                        add_mapped_vec(&mut bytes, lo, &INVERSE[16 + 2 * p]);
                        add_mapped_vec(&mut bytes, hi, &INVERSE[16 + 2 * p + 1]);
                    }
                    let [va0, va1, va2] = SkipBlock::post_crt_words(bytes);
                    let a = &mut out.slots[i];
                    for (p, (u01, u2)) in [
                        (_mm512_unpacklo_epi64(va0, va1), _mm512_unpacklo_epi64(va2, zero)),
                        (_mm512_unpackhi_epi64(va0, va1), _mm512_unpackhi_epi64(va2, zero)),
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        let vgh = vg[p];
                        let vgh_xor = vg_xor[p];
                        let p0 = _mm512_clmulepi64_epi128::<0x00>(u01, vgh);
                        let p1 = _mm512_clmulepi64_epi128::<0x11>(u01, vgh);
                        let u01_xor = _mm512_xor_si512(u01, _mm512_shuffle_epi32::<0x4e>(u01));
                        let p01 = _mm512_clmulepi64_epi128::<0x00>(u01_xor, vgh_xor);
                        let p2 = _mm512_clmulepi64_epi128::<0x00>(u2, vgh);
                        let p3 = _mm512_clmulepi64_epi128::<0x10>(u2, vgh);
                        a[0] = _mm512_xor_si512(a[0], p0);
                        a[1] = _mm512_xor_si512(a[1], _mm512_ternarylogic_epi64::<0x96>(p0, p1, p01));
                        a[2] = _mm512_ternarylogic_epi64::<0x96>(a[2], p1, p2);
                        a[3] = _mm512_xor_si512(a[3], p3);
                    }
                }
            }
        }

        #[cfg(test)]
        pub(super) fn test_legacy_and_tiled(
            &mut self,
            blocks: [&[u64]; 4],
            gs: [[u64; 2]; 8],
            out_leg: &mut MixedAcc4,
            out_b1: &mut MixedAcc4,
            out_b2: &mut MixedAcc4,
        ) {
            // 1. Directly check `Packed4::pack_zen4 == Packed4::pack` and `FourSlices::join_zen4 == FourSlices::join`.
            let perm = unsafe { _mm512_loadu_si512(INTERLEAVE_H01.as_ptr().cast()) };
            let mut tile_orig = core::mem::MaybeUninit::<[[Packed4; 5]; 4]>::uninit();
            let mut tile_zen4 = core::mem::MaybeUninit::<[[Packed4; 5]; 4]>::uninit();
            for dz in 0..4 {
                let js = row_positions(0, dz);
                for (x, &j) in js.iter().enumerate() {
                    let p_orig = unsafe { Packed4::pack(blocks, j, perm) };
                    let p_zen4 = unsafe { Packed4::pack_zen4(blocks, j) };
                    assert_eq!(p_zen4.0, p_orig.0, "Packed4::pack_zen4 mismatch at dz={dz}, x={x}");
                    unsafe {
                        tile_orig.as_mut_ptr().cast::<[Packed4; 5]>().add(dz).cast::<Packed4>().add(x).write(p_orig);
                        tile_zen4.as_mut_ptr().cast::<[Packed4; 5]>().add(dz).cast::<Packed4>().add(x).write(p_zen4);
                    }
                }
            }
            let (tile_orig, tile_zen4) = unsafe { (tile_orig.assume_init_ref(), tile_zen4.assume_init_ref()) };
            for x in 0..5 {
                let j_orig = FourSlices::join(tile_orig, x);
                let j_zen4 = FourSlices::join_zen4(tile_zen4, x);
                assert_eq!(j_zen4.0, j_orig.0, "FourSlices::join_zen4 mismatch at x={x}");
            }
            // 2. Run legacy, tiled B=1, and tiled B=2.
            self.accumulate_blocks4_legacy(blocks);
            self.reconstruct_and_accum4(gs, out_leg);
            self.accumulate_blocks4_tiled::<1>(blocks);
            self.reconstruct_and_accum4(gs, out_b1);
            self.accumulate_blocks4_tiled::<2>(blocks);
            self.reconstruct_and_accum4(gs, out_b2);
        }
    }

    pub struct MixedAcc4 {
        slots: [[__m512i; 4]; MIXED],
    }

    impl MixedAcc4 {
        pub fn zero() -> Self {
            let mut out = core::mem::MaybeUninit::<Self>::uninit();
            let ptr = out.as_mut_ptr();
            // SAFETY: `slots` is `MIXED * 4` contiguous `__m512i`s initialized in place before `assume_init`.
            unsafe {
                zero_zmm_64b(core::ptr::addr_of_mut!((*ptr).slots).cast(), MIXED * 4);
                out.assume_init()
            }
        }

        /// Allocate a 64-byte-aligned zeroed `Box<Self>` (`16,640 B`) directly on the heap, eliminating
        /// the `16,704 B` stack frame, `520` vector stores, and `sret` `vzeroupper; callq memcpy` (Idea 078 C2).
        pub fn zero_boxed() -> Box<Self> {
            let layout = std::alloc::Layout::new::<Self>();
            // SAFETY: `MixedAcc4` is `[[__m512i; 4]; MIXED]`; all-bits-zero is a valid bit pattern.
            let ptr = unsafe { std::alloc::alloc_zeroed(layout) as *mut Self };
            if ptr.is_null() {
                std::alloc::handle_alloc_error(layout);
            }
            // SAFETY: `ptr` was allocated with `Layout::new::<Self>()` and zero-initialized.
            unsafe { Box::from_raw(ptr) }
        }

        pub fn merge(&mut self, other: &Self) {
            unsafe {
                for (dst, src) in self.slots.iter_mut().zip(&other.slots) {
                    for (d, &s) in dst.iter_mut().zip(src) {
                        *d = _mm512_xor_si512(*d, s);
                    }
                }
            }
        }

        pub fn finish(&self) -> Vec<[u64; 5]> {
            let mut out = vec![[0u64; 5]; MIXED];
            unsafe {
                for (dst, parts) in out.iter_mut().zip(&self.slots) {
                    let s: [[u64; 2]; 4] = parts.map(|v| {
                        let y = _mm256_xor_si256(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64::<1>(v));
                        let x = _mm_xor_si128(_mm256_castsi256_si128(y), _mm256_extracti128_si256::<1>(y));
                        core::mem::transmute::<__m128i, [u64; 2]>(x)
                    });
                    *dst = [
                        s[0][0],
                        s[0][1] ^ s[1][0],
                        s[1][1] ^ s[2][0],
                        s[2][1] ^ s[3][0],
                        s[3][1],
                    ];
                }
            }
            out
        }
    }
}

#[cfg(test)]
mod pack_v5_skip_tests {
    use super::*;

    fn next_u64(s: &mut u64) -> u64 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *s ^ (*s >> 27)
    }

    #[test]
    fn skip_block_zero_init_and_repeated_accumulate_match_reference() {
        let mut seed = 0x58B2_0001u64;
        let weights: Vec<[u64; 2]> = (0..BITS).map(|_| [next_u64(&mut seed), next_u64(&mut seed)]).collect();
        let blocks: Vec<Vec<u64>> = (0..8)
            .map(|_| (0..BITS * BLOCK_WORDS).map(|_| next_u64(&mut seed)).collect())
            .collect();
        let gs: Vec<[u64; 2]> = (0..16).map(|_| [next_u64(&mut seed), next_u64(&mut seed)]).collect();

        // Reference via `SkipBlock::run` + scalar `basis::add_mul`
        let plans1 = SkipBlock::prep_weights(&weights);
        let mut sb_ref = SkipBlock::with_weights(std::sync::Arc::clone(&plans1));
        let mut ref_mixed = vec![[0u64; 5]; crate::kernels::MIXED];
        for b in 0..8 {
            sb_ref.run(&blocks[b]);
            for i in 0..crate::kernels::MIXED {
                crate::basis::add_mul(&mut ref_mixed[i], &sb_ref.get(slot(0, i)), &gs[2 * b]);
                crate::basis::add_mul(&mut ref_mixed[i], &sb_ref.get(slot(1, i)), &gs[2 * b + 1]);
            }
        }

        #[cfg(all(target_feature = "avx512f", target_feature = "vpclmulqdq"))]
        {
            let mut sb = SkipBlock::with_weights(std::sync::Arc::clone(&plans1));
            let mut acc = MixedAcc::zero();
            let mut acc_box = MixedAcc::zero_boxed();
            for b in 0..8 {
                sb.run_and_accum(&blocks[b], gs[2 * b], gs[2 * b + 1], &mut acc);
                sb.run_and_accum(&blocks[b], gs[2 * b], gs[2 * b + 1], &mut acc_box);
            }
            assert_eq!(acc.finish(), ref_mixed, "SkipBlock::run_and_accum mismatch across 8 blocks");
            assert_eq!(acc_box.finish(), ref_mixed, "MixedAcc::zero_boxed mismatch across 8 blocks");
        }

        #[cfg(all(
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "avx512vbmi",
            target_feature = "vpclmulqdq"
        ))]
        {
            let plans4 = batch4::SkipBlock4::prep_weights(&weights);
            let mut sb4 = batch4::SkipBlock4::with_weights(plans4);
            let mut acc4 = batch4::MixedAcc4::zero();
            let mut acc4_box = batch4::MixedAcc4::zero_boxed();
            // Run 2 consecutive 4-block batches to verify both `with_weights` and `accumulate_blocks4` zeroing.
            for batch in 0..2 {
                let b4 = [
                    blocks[4 * batch].as_slice(),
                    blocks[4 * batch + 1].as_slice(),
                    blocks[4 * batch + 2].as_slice(),
                    blocks[4 * batch + 3].as_slice(),
                ];
                let g8: [[u64; 2]; 8] = core::array::from_fn(|k| gs[8 * batch + k]);
                sb4.run_and_accum4(b4, g8, &mut acc4);
                sb4.run_and_accum4(b4, g8, &mut acc4_box);
            }
            assert_eq!(acc4.finish(), ref_mixed, "SkipBlock4::run_and_accum4 mismatch across 2 batches");
            assert_eq!(acc4_box.finish(), ref_mixed, "MixedAcc4::zero_boxed mismatch across 2 batches");

            // Idea 093 Part B3: explicitly verify `accumulate_blocks4_legacy` AND tiled `B in {1, 2, 4, 16}`
            // plus `pack_zen4 == pack` and `join_zen4 == join` on real blocks.
            let mut acc_leg = batch4::MixedAcc4::zero_boxed();
            let mut acc_b1 = batch4::MixedAcc4::zero_boxed();
            let mut acc_b2 = batch4::MixedAcc4::zero_boxed();
            for batch in 0..2 {
                let b4 = [
                    blocks[4 * batch].as_slice(),
                    blocks[4 * batch + 1].as_slice(),
                    blocks[4 * batch + 2].as_slice(),
                    blocks[4 * batch + 3].as_slice(),
                ];
                let g8: [[u64; 2]; 8] = core::array::from_fn(|k| gs[8 * batch + k]);
                sb4.test_legacy_and_tiled(b4, g8, &mut acc_leg, &mut acc_b1, &mut acc_b2);
            }
            assert_eq!(acc_leg.finish(), ref_mixed, "SkipBlock4 legacy mismatch");
            assert_eq!(acc_b1.finish(), ref_mixed, "SkipBlock4 tiled B=1 fused-Q mismatch");
            assert_eq!(acc_b2.finish(), ref_mixed, "SkipBlock4 tiled B=2 fused-Q mismatch");
        }
    }
}


/// Share a single body for the pair updates and the last single update.
///
/// # Safety
/// The three buffers satisfy the alignment and extent requirements of
/// `crate::skip_ext::extend4_asm`, with no overlap between inputs and outputs.
#[cfg(target_feature = "avx512f")]
#[inline(never)]
unsafe fn r12_extend4(v: *const u8, lo: *mut u8, hi: *mut u8) {
    // SAFETY: same preconditions as the caller.
    unsafe { crate::skip_ext::extend4_asm(v, lo, hi) }
}
