//! The layer prover.
//!
//! One layer makes three passes over the bits of the states it reduces to:
//!
//! 1. the product polynomial, before its evaluation point `s` is known;
//! 2. the first sumcheck rounds, over the packs of half a block, as sums of bit-level products;
//! 3. one field element per half block and position, for the rounds that remain.
//!
//! From `s` on, everything stays in the power basis of `s` ([`crate::power`]) until the tables
//! are down to one row, which takes a pass over them per two rounds ([`Round::pass`]).

use primitives::field::{F128, F128Unreduced};
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "gfni",
    not(all(target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq"))
))]
use primitives::field::{F128x8, Prod8};
use primitives::hash::positions::row_positions;
use primitives::multilinear::{eq_table, fill_eq_table, interp, poly_eval};
use primitives::transcript::ProverState;
use verifier::keccak::{BITS, LOCAL_BITS, along, linear_transpose};

use crate::basis::{PolyEval, add_mul};
#[allow(unused_imports)]
use crate::darboux::{
    A4_ROW, DARBOUX_ROW, DarbouxPlan, ROW_Y, ROW_Y_WIDTH, TILE_Z16_ROW, TILE_Z16_WIDTH, darboux_chi_enabled,
    darboux_v2_enabled, pack20_quintet_enabled,
};
#[allow(unused_imports)]
use crate::kernels::{GROUP, MIXED, PACKS, SKIP, SkipBlock, TERNARY, embed, mixed_points, products, slot};
use crate::power::{Element, PowerField, get};
use crate::protocol::{Claim, chi_weights, mu_at};
use crate::witness::{LayerScratch, Shape, Witness, transpose64, words};
use verifier::keccak::PRODUCT_BITS;

#[cfg(all(target_arch = "x86_64", not(target_feature = "gfni"), any(target_feature = "avx512f", not(target_feature = "avx2"))))]
#[path = "products_outer.rs"]
mod products_outer;

/// The pattern index of a binary assignment.
fn ternary(b: usize) -> usize {
    (0..SKIP).fold(0, |acc, k| acc + (b >> k & 1) * 3usize.pow(k as u32))
}

/// Hoisted toggle (`LVM6_PACK13_MIXEDBOX=1|0`, default `1`) for Idea 078 C2:
/// heap-allocate 64-byte-aligned `Box<MixedAcc4>` / `Box<MixedAcc>` directly via `alloc_zeroed`,
/// avoiding the `16,704 B` stack frame and `sret` `vzeroupper; callq memcpy` in `Layer::skip_sums`.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "gfni",
    target_feature = "vpclmulqdq"
))]
#[inline]
fn use_pack13_mixedbox() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| std::env::var_os("LVM6_PACK13_MIXEDBOX").is_none_or(|v| v != "0"))
}

/// Hoisted toggle (`LVM6_PACK18_FOLD=1|0`, default `0`: flat/noisy on EPYC 9R14 ABBA).
#[inline]
fn pack18_fold_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LVM6_PACK18_FOLD").is_some_and(|v| v != "0"))
}

/// Idea 093 Part B4: Vectorized 8-wide `F128x8` fold of `pairs: &[[[F128; 4]; 2]]` into `dst: &mut [[F128; 4]]`:
/// `dst[i][k] = lo[k] + challenge * (lo[k] + hi[k])`. Processes 2 pairs (`8` `F128`s) per iteration via `F128x8`.
#[inline]
fn fold_local_chunk(dst: &mut [[F128; 4]], pairs: &[[[F128; 4]; 2]], challenge: F128) {
    debug_assert_eq!(dst.len(), pairs.len());
    let r_vec = primitives::field::F128x8::splat(challenge);
    let (d_chunks, d_rem) = dst.as_chunks_mut::<2>();
    let (p_chunks, p_rem) = pairs.as_chunks::<2>();
    for (d2, p2) in d_chunks.iter_mut().zip(p_chunks) {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
        {
            use core::arch::x86_64::{_mm512_loadu_si512, _mm512_shuffle_i64x2};
            // SAFETY: AVX-512F + VPCLMULQDQ enabled; each `[F128; 4]` is 64 readable bytes,
            // and `d2` (`[[F128; 4]; 2]`) has identical layout to `[F128; 8]` (128 writable bytes).
            unsafe {
                let a0 = _mm512_loadu_si512(p2[0][0].as_ptr().cast());
                let b0 = _mm512_loadu_si512(p2[0][1].as_ptr().cast());
                let a1 = _mm512_loadu_si512(p2[1][0].as_ptr().cast());
                let b1 = _mm512_loadu_si512(p2[1][1].as_ptr().cast());
                let lo = primitives::field::F128x8::from_planes(
                    _mm512_shuffle_i64x2::<0x88>(a0, a1),
                    _mm512_shuffle_i64x2::<0xDD>(a0, a1),
                );
                let hi = primitives::field::F128x8::from_planes(
                    _mm512_shuffle_i64x2::<0x88>(b0, b1),
                    _mm512_shuffle_i64x2::<0xDD>(b0, b1),
                );
                let out = lo + r_vec * (lo + hi);
                out.store_into(&mut *d2.as_mut_ptr().cast::<[F128; 8]>());
            }
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
        {
            let lo8 = [
                p2[0][0][0], p2[0][0][1], p2[0][0][2], p2[0][0][3],
                p2[1][0][0], p2[1][0][1], p2[1][0][2], p2[1][0][3],
            ];
            let hi8 = [
                p2[0][1][0], p2[0][1][1], p2[0][1][2], p2[0][1][3],
                p2[1][1][0], p2[1][1][1], p2[1][1][2], p2[1][1][3],
            ];
            let lo = primitives::field::F128x8::from_array(&lo8);
            let hi = primitives::field::F128x8::from_array(&hi8);
            let out = lo + r_vec * (lo + hi);
            // SAFETY: `d2` (`[[F128; 4]; 2]`) has identical layout to `[F128; 8]`.
            out.store_into(unsafe { &mut *d2.as_mut_ptr().cast::<[F128; 8]>() });
        }
    }
    if let Some((d, [lo, hi])) = d_rem.first_mut().zip(p_rem.first()) {
        *d = std::array::from_fn(|k| interp(lo[k], hi[k], challenge));
    }
}

/// Digits a weight splits into, and the values of one.
const DIGIT_BITS: usize = 8;
const DIGITS: usize = 128 / DIGIT_BITS;
// `add_rows` sums a digit's buckets into its two nibbles.
const _: () = assert!(DIGIT_BITS == 8);
/// The bits of a block position's products, 48 to each pack.
pub(crate) const PAYLOAD_BITS: usize = 48 * PACKS;
/// The packs of a part of a block position, and the words of their products: with AVX2 the whole
/// position, three registers with AVX-512 and six without; elsewhere a quarter, a block's worth of
/// which stays in cache.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
const PART: usize = PACKS;
#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
const PART: usize = 8;
const PART_WORDS: usize = 48 * PART / 64;
// `pack` reads four products to three words and `add` XORs whole vectors, so `PART` divides by four
// and `PART_WORDS` by each arm's lane count. A `PART` that broke either would drop products or store
// past the array rather than fail to build.
const _: () = assert!(PART.is_multiple_of(4));
#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
const _: () = assert!(PART_WORDS.is_multiple_of(8));
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", not(target_feature = "avx512f")))]
const _: () = assert!(PART_WORDS.is_multiple_of(4));
#[cfg(target_arch = "aarch64")]
const _: () = assert!(PART_WORDS.is_multiple_of(2));

/// The products of a part of a block position's packs, 48 bits each, grouped while every digit
/// of the weights groups the block's positions.
#[derive(Clone, Copy)]
#[cfg_attr(all(target_arch = "x86_64", target_feature = "avx512f"), repr(C, align(64)))]
#[cfg_attr(not(all(target_arch = "x86_64", target_feature = "avx512f")), repr(C, align(16)))]
struct Part([u64; PART_WORDS]);

impl Part {
    const ZERO: Self = Self([0; PART_WORDS]);

    /// Product `q` at bits `48 * q ..`: four products to three words.
    #[inline(always)]
    fn pack(products: &[u64; PART]) -> Self {
        let mut out = [0u64; PART_WORDS];
        for (out, p) in out.as_chunks_mut::<3>().0.iter_mut().zip(products.as_chunks::<4>().0) {
            *out = [p[0] | p[1] << 48, p[1] >> 16 | p[2] << 32, p[2] >> 32 | p[3] << 16];
        }
        Self(out)
    }

    #[inline(always)]
    fn add(&mut self, other: &Self) {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
        // SAFETY: both parts are three registers, aligned to 64, and AVX-512 is enabled at compile time.
        unsafe {
            use core::arch::x86_64::*;
            let (dst, src) = (
                self.0.as_mut_ptr().cast::<__m512i>(),
                other.0.as_ptr().cast::<__m512i>(),
            );
            for i in 0..PART_WORDS / 8 {
                let x = _mm512_xor_si512(
                    _mm512_load_si512(dst.add(i).cast()),
                    _mm512_load_si512(src.add(i).cast()),
                );
                _mm512_store_si512(dst.add(i).cast(), x);
            }
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2", not(target_feature = "avx512f")))]
        // SAFETY: both parts are six registers, and AVX2 is enabled at compile time.
        unsafe {
            use core::arch::x86_64::*;
            let (dst, src) = (self.0.as_mut_ptr(), other.0.as_ptr());
            for i in (0..PART_WORDS).step_by(4) {
                let (d, s) = (dst.add(i).cast::<__m256i>(), src.add(i).cast::<__m256i>());
                _mm256_storeu_si256(d, _mm256_xor_si256(_mm256_loadu_si256(d), _mm256_loadu_si256(s)));
            }
        }
        // Left to itself, the compiler XORs the words in general registers.
        #[cfg(target_arch = "aarch64")]
        // SAFETY: both parts are six words, and aarch64 always has NEON.
        unsafe {
            use core::arch::aarch64::*;
            let (dst, src) = (self.0.as_mut_ptr(), other.0.as_ptr());
            for i in (0..PART_WORDS).step_by(2) {
                vst1q_u64(dst.add(i), veorq_u64(vld1q_u64(dst.add(i)), vld1q_u64(src.add(i))));
            }
        }
        #[cfg(not(any(all(target_arch = "x86_64", target_feature = "avx2"), target_arch = "aarch64")))]
        for (x, y) in self.0.iter_mut().zip(&other.0) {
            *x ^= y;
        }
    }
}

/// Digit `d` of a weight.
#[inline(always)]
fn digit(weight: F128, d: usize) -> usize {
    let w = weight.to_limbs();
    (w[d / 8] >> (DIGIT_BITS * (d % 8))) as usize & ((1 << DIGIT_BITS) - 1)
}

/// Positions grouped by the byte of the weight. The same schedule serves
/// all blocks of a layer. Bucket zero contributes to none of the bit sums.
struct Groups {
    digits: Vec<DigitGroups>,
}

struct DigitGroups {
    /// Bucket numbers ordered by occupancy, with one past the last short bin.
    boundaries: [usize; 18],
    bins: Vec<u8>,
    positions: Vec<u16>,
    large: Vec<(u8, Vec<u16>)>,
}

impl DigitGroups {
    fn new(weights: &[F128], index: usize) -> Self {
        let mut counts = [0usize; 256];
        let bytes: [_; BITS] = std::array::from_fn(|i| digit(weights[i], index) as u8);
        for &byte in &bytes {
            counts[usize::from(byte)] += 1;
        }
        let mut boundaries = [0usize; 18];
        for &size in &counts[1..] {
            if (1..=16).contains(&size) {
                boundaries[size + 1] += 1;
            }
        }
        let mut first_position = [0usize; 17];
        let mut n_short = 0;
        for size in 1..=16 {
            first_position[size] = n_short;
            n_short += boundaries[size + 1] * size;
            boundaries[size + 1] += boundaries[size];
        }
        let mut bins = vec![0; boundaries[17]];
        let mut positions = vec![0; BITS - counts[0]];
        let mut next_bin = boundaries;
        let mut next_position = [0; 256];
        let mut heavy_start = n_short;
        for (byte, &size) in counts.iter().enumerate().skip(1) {
            if size > 16 {
                next_position[byte] = heavy_start;
                heavy_start += size;
            } else if size != 0 {
                bins[next_bin[size]] = byte as u8;
                next_bin[size] += 1;
                next_position[byte] = first_position[size];
                first_position[size] += size;
            }
        }
        for (i, &byte) in bytes.iter().enumerate() {
            if byte != 0 {
                let cursor = &mut next_position[usize::from(byte)];
                positions[*cursor] = i as u16;
                *cursor += 1;
            }
        }
        let large = counts.iter().enumerate().skip(1).filter(|(_, size)| **size > 16)
            .map(|(byte, &size)| {
                let end = next_position[byte];
                (byte as u8, positions[end - size..end].to_vec())
            }).collect();
        positions.truncate(n_short);
        Self { boundaries, bins, positions, large }
    }

    /// The common bin sizes have a fixed number of input rows, so a
    /// block spends one loop branch per bin instead of one per member.
    #[inline(always)]
    fn add_short<const N: usize>(&self, offset: &mut usize, payloads: &[Part; BITS],
                                 low: &mut [Part; 16], high: &mut [Part; 16]) {
        let bins = &self.bins[self.boundaries[N]..self.boundaries[N + 1]];
        let end = *offset + bins.len() * N;
        let groups = self.positions[*offset..end].as_chunks::<N>().0;
        *offset = end;
        for (positions, &bin) in groups.iter().zip(bins) {
            let mut value = Part::ZERO;
            for &position in positions {
                // All entries were constructed from positions in weights[..BITS].
                value.add(unsafe { payloads.get_unchecked(position as usize) });
            }
            low[usize::from(bin & 15)].add(&value);
            high[usize::from(bin >> 4)].add(&value);
        }
    }

    fn add_rows(&self, payloads: &[Part; BITS], rows: &mut [Part; 8]) {
        let mut low = [Part::ZERO; 16];
        let mut high = [Part::ZERO; 16];
        let mut offset = 0;
        macro_rules! add_sizes {
            ($($size:literal),*) => { $(self.add_short::<$size>(&mut offset, payloads, &mut low, &mut high);)* };
        }
        add_sizes!(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16);
        for (bin, positions) in &self.large {
            let mut value = Part::ZERO;
            for &position in positions {
                value.add(&payloads[usize::from(position)]);
            }
            low[usize::from(bin & 15)].add(&value);
            high[usize::from(bin >> 4)].add(&value);
        }
        for (sums, rows) in [&mut low, &mut high].into_iter().zip(rows.as_chunks_mut::<4>().0) {
            for (i, row) in rows.iter_mut().enumerate().rev() {
                let (low, high) = sums[..2 << i].split_at_mut(1 << i);
                let mut value = Part::ZERO;
                for (low, high) in low.iter_mut().zip(&*high) {
                    value.add(high);
                    low.add(high);
                }
                *row = value;
            }
        }
    }
}

impl Groups {
    fn new(weights: &[F128]) -> Self {
        Self { digits: (0..DIGITS).map(|d| DigitGroups::new(weights, d)).collect() }
    }

    fn add_rows(&self, payloads: &[Part; BITS], rows: &mut [Part; 128]) {
        for (digit, rows) in self.digits.iter().zip(rows.as_chunks_mut::<DIGIT_BITS>().0) {
            digit.add_rows(payloads, rows);
        }
    }
}

struct Layer<'a> {
    witness: &'a Witness,
    /// The round whose `chi` each segment's claim is on.
    rounds: Vec<usize>,
}

/// A row of a table in the power basis: two words per position, laid out by word.
const ROW: usize = 2 * BITS;

/// Vacuous rounds: the positions of the tree's first layer its local rounds read once those from
/// [`NARROW_VACUOUS_FROM`] on are vacuous: row y = 0 (lanes 0..5). Lanes 0..4 carry the weight (K1z), and their chi
/// neighbours one and two along stay in the row.
const NARROW: usize = 320;
/// Vacuous rounds: a narrow row, laid out by word as [`ROW`] is.
const ROWN: usize = 2 * NARROW;
/// Vacuous rounds: the narrow table serves a layer whose position rounds from this one on are vacuous (lane bits 2-4).
pub const NARROW_VACUOUS_FROM: usize = 8;
/// Vacuous rounds: `chi_quad`'s cyclic shifts by one and two within the row, for the one row of a narrow table.
const SHIFTED_N: [(usize, usize); 5] = {
    let mut out = [(0usize, 0usize); 5];
    let mut i = 0;
    while i < 5 {
        out[i] = (64 * ((i + 1) % 5), 64 * ((i + 2) % 5));
        i += 1;
    }
    out
};

/// Inline 4x-unrolled 64-byte ZMM copy for equal-length `u64` slices (`ROW` = `25,600 B` copies).
/// Under `LVM6_PACK21_MASKED_MEM=1` (default), uses branchless AVX-512F masked tail.
#[inline(always)]
fn copy_u64_inline(dst: &mut [u64], src: &[u64]) {
    assert_eq!(dst.len(), src.len());
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    {
        if primitives::simd::use_pack21_masked_mem() {
            primitives::simd::copy_u64_masked(dst, src);
            return;
        }
        use core::arch::x86_64::{__m512i, _mm512_loadu_si512, _mm512_storeu_si512};
        // SAFETY: `dst` and `src` are disjoint valid slices of equal length of `u64`,
        // and `avx512f` is enabled at compile time.
        unsafe {
            let mut d = dst.as_mut_ptr();
            let mut s = src.as_ptr();
            let mut n = dst.len();
            while n >= 32 {
                let sp = s.cast::<__m512i>();
                let dp = d.cast::<__m512i>();
                let v0 = _mm512_loadu_si512(sp);
                let v1 = _mm512_loadu_si512(sp.add(1));
                let v2 = _mm512_loadu_si512(sp.add(2));
                let v3 = _mm512_loadu_si512(sp.add(3));
                _mm512_storeu_si512(dp, v0);
                _mm512_storeu_si512(dp.add(1), v1);
                _mm512_storeu_si512(dp.add(2), v2);
                _mm512_storeu_si512(dp.add(3), v3);
                core::arch::asm!("", options(nostack, preserves_flags));
                d = d.add(32);
                s = s.add(32);
                n -= 32;
            }
            while n >= 8 {
                let v = _mm512_loadu_si512(s.cast::<__m512i>());
                _mm512_storeu_si512(d.cast::<__m512i>(), v);
                core::arch::asm!("", options(nostack, preserves_flags));
                d = d.add(8);
                s = s.add(8);
                n -= 8;
            }
            while n > 0 {
                d.write(s.read());
                d = d.add(1);
                s = s.add(1);
                n -= 1;
            }
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
    {
        dst.copy_from_slice(src);
    }
}

/// Inline AVX-512F masked-tail zeroing for `u64` scratch slices under `LVM6_PACK21_MASKED_MEM=1`.
#[inline(always)]
fn zero_u64_inline(dst: &mut [u64]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    if primitives::simd::use_pack21_masked_mem() {
        primitives::simd::zero_u64_masked(dst);
        return;
    }
    dst.fill(0);
}

impl<'a> Layer<'a> {
    /// The blocks a segment's tasks walk: those written, then the padding block once, standing
    /// for every block after them.
    fn held(&self) -> usize {
        let written = self.witness.written();
        written + usize::from(written < self.witness.shape.n_blocks())
    }

    /// Task `held * segment + g`, as `(segment, g, block)`.
    fn block<'b>(&'b self, task: usize, layers: &'b mut LayerScratch) -> (usize, usize, &'b [u64]) {
        let (segment, g) = (task / self.held(), task % self.held());
        (segment, g, self.witness.layer_in(self.rounds[segment], g, layers))
    }

    fn n_tasks(&self) -> usize {
        self.rounds.len() * self.held()
    }

    /// Each task's weight in `eq`, a table over the blocks then the segment: the padding block's
    /// is the sum over the blocks it stands for.
    fn task_weights(&self, eq: &[F128]) -> Vec<F128> {
        let nb = self.witness.shape.n_blocks();
        let mut weights: Vec<_> = (0..self.n_tasks())
            .map(|task| {
                let (segment, g) = (task / self.held(), task % self.held());
                let eq = &eq[nb * segment..][..nb];
                if g < self.witness.written() {
                    eq[g]
                } else {
                    eq[g..].iter().sum()
                }
            })
            .collect();
        self.witness.merge_zero_weights(&mut weights, 0);
        weights
    }

    /// Per pack `q` of a block, the coefficients of
    /// `sum over blocks and positions of eq(point[5..], block) * weights[j] * product(q, j)`,
    /// where the product is `ones * u[j] + (ones + u[j + 1]) * u[j + 2]` on embeddings, the
    /// unprojected `chi`.
    ///
    /// Nothing here knows where the polynomials will be evaluated, so each product meets its
    /// weight bit by bit. The position weights are the same in every block, so a block's sum
    /// over positions is taken bit by bit, by GFNI outer products where they are compiled
    /// (`products_gfni`) and by digit buckets elsewhere ([`Groups`]); only that sum meets
    /// the block's weight, as field elements.
    fn pack_products(&self, claim: &Claim) -> Vec<[F128; PRODUCT_BITS]> {
        cfg_select! {
            all(target_arch = "x86_64", target_feature = "avx2", target_feature = "gfni") => {
                self.pack_products_gfni(claim)
            }
            _ => self.pack_products_buckets(claim),
        }
    }

    /// [`Self::pack_products`] by GFNI outer products (`products_gfni`): the same sums.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "gfni"))]
    fn pack_products_gfni(&self, claim: &Claim) -> Vec<[F128; PRODUCT_BITS]> {
        use crate::products_gfni::ProductSums;
        let weights = self.task_weights(&eq_table(&claim.point[SKIP + 1..]));
        let kernel = ProductSums::new(&claim.weights);
        #[cfg(all(target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq"))]
        let flat = {
            use crate::products_gfni::WeightedAcc;
            let sums = parallel::map_reduce_with_state(
                self.n_tasks(),
                || (kernel.scratch(), LayerScratch::default()),
                WeightedAcc::zero,
                |(scratch, layers), sums, task| {
                    let w = weights[task];
                    if w.is_zero() {
                        return;
                    }
                    let (_, _, block) = self.block(task, layers);
                    kernel.block_sums_weighted(scratch, block, w, sums);
                },
                |mut a, b| {
                    a.merge(&b);
                    a
                },
            );
            sums.unpack_for(&kernel)
        };
        #[cfg(not(all(target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq")))]
        let flat = {
            const VEC_LEN: usize = PAYLOAD_BITS / 8;
            let sums = parallel::map_reduce_with_state(
                self.n_tasks(),
                || (kernel.scratch(), LayerScratch::default()),
                || vec![Prod8::ZERO; VEC_LEN],
                |(scratch, layers), sums, task| {
                    let wt = weights[task];
                    if wt.is_zero() {
                        return;
                    }
                    let (_, _, block) = self.block(task, layers);
                    let w = F128x8::splat(wt);
                    kernel.block_sums(scratch, block);
                    for (sum, chunk) in sums.iter_mut().zip(scratch.out.as_chunks::<8>().0) {
                        let vals = std::array::from_fn(|k| F128::from_limbs(chunk[k]));
                        *sum ^= w.mul_unreduced(F128x8::from_array(&vals));
                    }
                },
                |mut a, b| {
                    for (x, y) in a.iter_mut().zip(b) {
                        *x ^= y;
                    }
                    a
                },
            );
            let mut flat = Vec::with_capacity(PAYLOAD_BITS);
            for s in sums {
                flat.extend_from_slice(&s.reduce_lanes().to_array());
            }
            flat
        };
        crate::products_gfni::coefficients(&flat)
    }

    /// [`Self::pack_products`] by digit buckets: the block's positions grouped by each digit of
    /// their weight ([`Groups`]), a part of the packs at a time. The GFNI form's test oracle.
    #[cfg_attr(
        all(target_arch = "x86_64", target_feature = "avx2", target_feature = "gfni"),
        allow(dead_code)
    )]
    fn pack_products_buckets(&self, claim: &Claim) -> Vec<[F128; PRODUCT_BITS]> {
        let weights = self.task_weights(&eq_table(&claim.point[SKIP + 1..]));
        let groups = Groups::new(&claim.weights);
        #[cfg(all(target_arch = "x86_64", not(target_feature = "gfni"), any(target_feature = "avx512f", not(target_feature = "avx2"))))]
        let active = std::array::from_fn(|r| {
            claim.weights[r * (BITS / 5)..(r + 1) * (BITS / 5)].iter().any(|w| !w.is_zero())
        });
        let sums = parallel::map_reduce_with_state(
            self.n_tasks(),
            || {
                (
                    vec![[Part::ZERO; BITS]; PACKS / PART],
                    vec![[Part::ZERO; 128]; PACKS / PART],
                    LayerScratch::default(),
                )
            },
            || vec![F128Unreduced::ZERO; PAYLOAD_BITS],
            |(payloads, rows, layers), sums, task| {
                if weights[task].is_zero() { return; }
                let (_, _, block) = self.block(task, layers);
                #[cfg(all(target_arch = "x86_64", not(target_feature = "gfni"), any(target_feature = "avx512f", not(target_feature = "avx2"))))]
                products_outer::block_payloads(block, payloads, active);
                #[cfg(not(all(target_arch = "x86_64", not(target_feature = "gfni"), any(target_feature = "avx512f", not(target_feature = "avx2")))))]
                for r in 0..5 {
                    for z in 0..64 {
                        let js = row_positions(r, z);
                        let e: [[u32; PACKS]; 5] = std::array::from_fn(|x| embed(words(block, js[x])));
                        for x in 0..5 {
                            let p = products(&e[x], &e[(x + 1) % 5], &e[(x + 2) % 5]);
                            for (q, part) in payloads.iter_mut().enumerate() {
                                part[js[x]] = Part::pack(p[PART * q..][..PART].try_into().unwrap());
                            }
                        }
                    }
                }
                for (payloads, rows) in payloads.iter().zip(rows.iter_mut()) {
                    groups.add_rows(payloads, rows);
                }
                // Row `r` holds bit `r` of each payload bit's weighted sum: transposed, they are
                // field elements, which the block's weight multiplies.
                let mut columns = [[0u64; 64]; 2];
                for m in 0..PAYLOAD_BITS / 64 {
                    let (q, w) = (m / PART_WORDS, m % PART_WORDS);
                    for (k, column) in columns.iter_mut().enumerate() {
                        for (b, word) in column.iter_mut().enumerate() {
                            *word = rows[q][64 * k + b].0[w];
                        }
                        transpose64(column);
                    }
                    for (t, sum) in sums[64 * m..][..64].iter_mut().enumerate() {
                        *sum ^= weights[task].mul_unreduced(F128::new(columns[0][t], columns[1][t]));
                    }
                }
            },
            |mut a, b| {
                for (x, y) in a.iter_mut().zip(b) {
                    *x ^= y;
                }
                a
            },
        );
        #[cfg(all(target_arch = "x86_64", not(target_feature = "gfni"), any(target_feature = "avx512f", not(target_feature = "avx2"))))]
        {
            let observations: Vec<_> = sums.into_iter().map(|value| value.reduce()).collect();
            products_outer::coefficients(&observations)
        }
        #[cfg(not(all(target_arch = "x86_64", not(target_feature = "gfni"), any(target_feature = "avx512f", not(target_feature = "avx2")))))]
        (0..PACKS)
            .map(|q| std::array::from_fn(|c| sums[48 * q + c].reduce()))
            .collect()
    }

    /// The layer's summand at `s`, extended over the packs of a group and summed over the groups:
    /// for every point `p` of `{0, 1, infinity}^SKIP`,
    /// `sum over groups of eq(point[SKIP..], group) * Q(p, group)`.
    ///
    /// A point at infinity in some variable keeps only the product `u[j + 1] * u[j + 2]`, summed
    /// here. A binary one is a pack, whose sum `binary` already holds. The packs of the padding
    /// block are all equal, so their extension vanishes there.
    fn skip_sums(
        &self,
        claim: &Claim,
        weights: &[Element],
        field: &PowerField,
        _s: F128,
        binary: &[F128; GROUP],
    ) -> Vec<F128> {
        let zero = self.witness.zero_blocks();
        let nb = self.witness.shape.n_blocks();
        // Within an all-zero input block, every pack is the same in
        // every round. Its extension at any mixed point has a zero
        // difference factor. Binary points were handled by pack_products.
        let groups: Vec<Element> = eq_table(&claim.point[SKIP..])
            .iter().enumerate()
            .map(|(i, &e)| if zero != 0 && zero >> ((i / 2) & (nb - 1)) & 1 != 0 {
                [0; 2]
            } else {
                field.to_poly(e)
            })
            .collect();
        let written = self.witness.written();
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "avx512vbmi",
            target_feature = "gfni",
            target_feature = "vpclmulqdq"
        ))]
        let mixed = {
            let total_tasks = self.rounds.len() * written;
            if total_tasks >= 128 {
                if use_pack13_mixedbox() {
                    self.skip_sums_batch4_boxed(weights, &groups, nb, written, total_tasks)
                } else {
                    self.skip_sums_batch4_stack(weights, &groups, nb, written, total_tasks)
                }
            } else if use_pack13_mixedbox() {
                self.skip_sums_single_boxed(weights, &groups, nb, written, total_tasks)
            } else {
                self.skip_sums_single_stack(weights, &groups, nb, written, total_tasks)
            }
        };
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "gfni",
            target_feature = "vpclmulqdq",
            not(all(target_feature = "avx512bw", target_feature = "avx512vbmi"))
        ))]
        let mixed = {
            let total_tasks = self.rounds.len() * written;
            if use_pack13_mixedbox() {
                self.skip_sums_single_boxed(weights, &groups, nb, written, total_tasks)
            } else {
                self.skip_sums_single_stack(weights, &groups, nb, written, total_tasks)
            }
        };
        #[cfg(not(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "gfni",
            target_feature = "vpclmulqdq"
        )))]
        let mixed = {
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "gfni"))]
            let skip_weights = SkipBlock::prep_weights(weights);
            parallel::map_reduce_with_state(
                self.rounds.len() * written,
                || {
                    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "gfni"))]
                    let sb = SkipBlock::with_weights(std::sync::Arc::clone(&skip_weights));
                    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "gfni")))]
                    let sb = SkipBlock::new(weights);
                    (sb, LayerScratch::default())
                },
                || vec![[0u64; 5]; MIXED],
                |(skip, layers), total, task| {
                    let (segment, g) = (task / written, task % written);
                    let row = g + nb * segment;
                    if groups[2 * row] == [0; 2] && groups[2 * row + 1] == [0; 2] { return; }
                    let block = self.witness.layer_in(self.rounds[segment], g, layers);
                    skip.run(block);
                    for half in 0..2 {
                        if groups[2 * row + half] == [0; 2] { continue; }
                        for (i, total) in total.iter_mut().enumerate() {
                            add_mul(total, &skip.get(slot(half, i)), &groups[2 * row + half]);
                        }
                    }
                },
                |mut a, b| {
                    for (x, y) in a.iter_mut().zip(b) {
                        for (x, y) in x.iter_mut().zip(y) {
                            *x ^= y;
                        }
                    }
                    a
                },
            )
        };
        let mut sums = vec![F128::ZERO; TERNARY];
        for (slot, p) in mixed_points().into_iter().enumerate() {
            sums[p] = field.eval5(&mixed[slot]);
        }
        for (q, &value) in binary.iter().enumerate() {
            sums[ternary(q)] = value;
        }
        sums
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vbmi",
        target_feature = "gfni",
        target_feature = "vpclmulqdq"
    ))]
    #[inline(never)]
    fn skip_sums_batch4_boxed(
        &self,
        weights: &[Element],
        groups: &[Element],
        nb: usize,
        written: usize,
        total_tasks: usize,
    ) -> Vec<[u64; 5]> {
        let skip_weights = crate::skip_gfni::batch4::SkipBlock4::prep_weights(weights);
        let n_batches = total_tasks.div_ceil(4);
        parallel::map_reduce_with_state(
            n_batches,
            || {
                let sb = crate::skip_gfni::batch4::SkipBlock4::with_weights(std::sync::Arc::clone(&skip_weights));
                (sb, [LayerScratch::default(), LayerScratch::default(), LayerScratch::default(), LayerScratch::default()])
            },
            crate::skip_gfni::batch4::MixedAcc4::zero_boxed,
            |(skip, [s0, s1, s2, s3]), total, batch| {
                // Reverse the middle of three scans: start with the end of the
                // preceding product pass, then leave its beginning hot for RowMaps.
                let base = (n_batches - 1 - batch) * 4;
                let mut gs = [[0u64; 2]; 8];
                let mut any = false;
                let mut valid_task = 0usize;
                let mut idxs = [0usize; 4];
                for b in 0..4 {
                    let task = base + b;
                    if task < total_tasks {
                        let (segment, g) = (task / written, task % written);
                        let row = g + nb * segment;
                        let g0 = groups[2 * row];
                        let g1 = groups[2 * row + 1];
                        if g0 != [0; 2] || g1 != [0; 2] {
                            gs[2 * b] = g0;
                            gs[2 * b + 1] = g1;
                            any = true;
                        }
                        idxs[b] = task;
                        valid_task = task;
                    }
                }
                if !any {
                    return;
                }
                for b in 0..4 {
                    if base + b >= total_tasks {
                        idxs[b] = valid_task;
                    }
                }
                let b0 = self.witness.layer_in(self.rounds[idxs[0] / written], idxs[0] % written, s0);
                let b1 = self.witness.layer_in(self.rounds[idxs[1] / written], idxs[1] % written, s1);
                let b2 = self.witness.layer_in(self.rounds[idxs[2] / written], idxs[2] % written, s2);
                let b3 = self.witness.layer_in(self.rounds[idxs[3] / written], idxs[3] % written, s3);
                skip.run_and_accum4([b0, b1, b2, b3], gs, total);
            },
            |mut a, b| {
                a.merge(&b);
                a
            },
        )
        .finish()
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vbmi",
        target_feature = "gfni",
        target_feature = "vpclmulqdq"
    ))]
    #[cold]
    #[inline(never)]
    fn skip_sums_batch4_stack(
        &self,
        weights: &[Element],
        groups: &[Element],
        nb: usize,
        written: usize,
        total_tasks: usize,
    ) -> Vec<[u64; 5]> {
        let skip_weights = crate::skip_gfni::batch4::SkipBlock4::prep_weights(weights);
        let n_batches = total_tasks.div_ceil(4);
        parallel::map_reduce_with_state(
            n_batches,
            || {
                let sb = crate::skip_gfni::batch4::SkipBlock4::with_weights(std::sync::Arc::clone(&skip_weights));
                (sb, [LayerScratch::default(), LayerScratch::default(), LayerScratch::default(), LayerScratch::default()])
            },
            crate::skip_gfni::batch4::MixedAcc4::zero,
            |(skip, [s0, s1, s2, s3]), total, batch| {
                let base = (n_batches - 1 - batch) * 4;
                let mut gs = [[0u64; 2]; 8];
                let mut any = false;
                let mut valid_task = 0usize;
                let mut idxs = [0usize; 4];
                for b in 0..4 {
                    let task = base + b;
                    if task < total_tasks {
                        let (segment, g) = (task / written, task % written);
                        let row = g + nb * segment;
                        let g0 = groups[2 * row];
                        let g1 = groups[2 * row + 1];
                        if g0 != [0; 2] || g1 != [0; 2] {
                            gs[2 * b] = g0;
                            gs[2 * b + 1] = g1;
                            any = true;
                        }
                        idxs[b] = task;
                        valid_task = task;
                    }
                }
                if !any {
                    return;
                }
                for b in 0..4 {
                    if base + b >= total_tasks {
                        idxs[b] = valid_task;
                    }
                }
                let b0 = self.witness.layer_in(self.rounds[idxs[0] / written], idxs[0] % written, s0);
                let b1 = self.witness.layer_in(self.rounds[idxs[1] / written], idxs[1] % written, s1);
                let b2 = self.witness.layer_in(self.rounds[idxs[2] / written], idxs[2] % written, s2);
                let b3 = self.witness.layer_in(self.rounds[idxs[3] / written], idxs[3] % written, s3);
                skip.run_and_accum4([b0, b1, b2, b3], gs, total);
            },
            |mut a, b| {
                a.merge(&b);
                a
            },
        )
        .finish()
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "gfni",
        target_feature = "vpclmulqdq"
    ))]
    #[inline(never)]
    fn skip_sums_single_boxed(
        &self,
        weights: &[Element],
        groups: &[Element],
        nb: usize,
        written: usize,
        total_tasks: usize,
    ) -> Vec<[u64; 5]> {
        let skip_weights = SkipBlock::prep_weights(weights);
        parallel::map_reduce_with_state(
            total_tasks,
            || {
                let sb = SkipBlock::with_weights(std::sync::Arc::clone(&skip_weights));
                (sb, LayerScratch::default())
            },
            crate::skip_gfni::MixedAcc::zero_boxed,
            |(skip, layers), total, task| {
                let task = total_tasks - 1 - task;
                let (segment, g) = (task / written, task % written);
                let row = g + nb * segment;
                if groups[2 * row] == [0; 2] && groups[2 * row + 1] == [0; 2] {
                    return;
                }
                let block = self.witness.layer_in(self.rounds[segment], g, layers);
                skip.run_and_accum(block, groups[2 * row], groups[2 * row + 1], total);
            },
            |mut a, b| {
                a.merge(&b);
                a
            },
        )
        .finish()
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "gfni",
        target_feature = "vpclmulqdq"
    ))]
    #[cold]
    #[inline(never)]
    fn skip_sums_single_stack(
        &self,
        weights: &[Element],
        groups: &[Element],
        nb: usize,
        written: usize,
        total_tasks: usize,
    ) -> Vec<[u64; 5]> {
        let skip_weights = SkipBlock::prep_weights(weights);
        parallel::map_reduce_with_state(
            total_tasks,
            || {
                let sb = SkipBlock::with_weights(std::sync::Arc::clone(&skip_weights));
                (sb, LayerScratch::default())
            },
            crate::skip_gfni::MixedAcc::zero,
            |(skip, layers), total, task| {
                let task = total_tasks - 1 - task;
                let (segment, g) = (task / written, task % written);
                let row = g + nb * segment;
                if groups[2 * row] == [0; 2] && groups[2 * row + 1] == [0; 2] {
                    return;
                }
                let block = self.witness.layer_in(self.rounds[segment], g, layers);
                skip.run_and_accum(block, groups[2 * row], groups[2 * row + 1], total);
            },
            |mut a, b| {
                a.merge(&b);
                a
            },
        )
        .finish()
    }

    /// The table the remaining rounds fold, a row per group: `T[j]`, the value at `s` of position
    /// `j`'s embeddings, folded over the group's packs at `challenges`. A block's two groups are
    /// the first of those rounds' pairs, so the pass that builds the rows sums over them ([`Round::pass`], which
    /// `point` is for). The padding block's groups are one row, its segment's entry of `pads`.
    fn table(
        &self,
        round: &Round,
        field: &PowerField,
        kappa: F128,
        challenges: &[F128],
        point: &[F128],
        layout: Rows,
        table: &mut [u64],
        pads: &mut [u64],
        eq_buf: &mut Vec<F128>,
    ) -> ((F128, F128), Option<Quad>) {
        let mut fold_vals = [F128::ZERO; GROUP];
        fill_eq_table(challenges, F128::ONE, &mut fold_vals);
        let fold: [Element; GROUP] = std::array::from_fn(|q| field.to_poly(fold_vals[q]));
        let fold: [[u64; GROUP]; 2] = std::array::from_fn(|k| std::array::from_fn(|q| fold[q][k]));
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        let row_maps = crate::table_maps::RowMaps::new(field, &fold, round.field);
        // Rows of segments that do not exist are zero, and so is their product.
        zero_u64_inline(&mut table[self.rounds.len() * layout.live * ROW..layout.len() * ROW]);
        zero_u64_inline(&mut pads[self.rounds.len() * ROW..]);
        // The byte-map rows need no wide scratch.
        let maps = cfg!(all(target_arch = "x86_64", target_feature = "avx2"));
        let scratch = || (vec![0u64; if maps { 0 } else { 6 * BITS }], LayerScratch::default());
        // A block's rows: both groups', or the padding block's one.
        let build = |wide: &mut Vec<u64>, block: &[u64], rows: &mut [u64]| {
            let halves = rows.len() / ROW;
            cfg_select! {
                all(target_arch = "x86_64", target_feature = "avx2") => {
                    // Each group's value by byte maps (`table_maps`).
                    let _ = wide;
                    row_maps.rows(block, rows, halves);
                }
                _ => {
                    // Both groups' unreduced sums, three words each and laid out by word, then reduced.
                    for j in 0..BITS {
                        let sums = crate::kernels::fold_groups(&embed(words(block, j)), &fold);
                        for (wide, sum) in wide.as_chunks_mut::<{ 3 * BITS }>().0[..halves].iter_mut().zip(&sums) {
                            let sum: [u64; 3] = crate::basis::carry(sum);
                            for (k, &word) in sum.iter().enumerate() {
                                wide[k * BITS + j] = word;
                            }
                        }
                    }
                    for (t, wide) in rows.as_chunks_mut::<ROW>().0.iter_mut().zip(wide.as_chunks::<{ 3 * BITS }>().0) {
                        field.reduce_row(t, wide, BITS);
                    }
                }
            }
        };
        let written = self.witness.written();
        if written < self.witness.shape.n_blocks() {
            let (mut wide, _) = scratch();
            for (pad, &r) in pads.as_chunks_mut::<ROW>().0.iter_mut().zip(&self.rounds) {
                build(&mut wide, self.witness.layer(r, written), pad);
            }
        }
        // The pass writes the segments that exist, two rows a block.
        let layout = Rows {
            segments: self.rounds.len(),
            ..layout
        };
        // In a uniform block, each bit plane is all zeroes or all ones.
        // RMFE maps those packs to zero or kappa at s. Folding identical
        // packs leaves the same value, in the basis of the table field.
        let zero = self.witness.zero_blocks();
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "pclmulqdq"))]
        if let Some(plan) = round.cycle {
            // `cycle`: complete segments only, two consecutive blocks per quad, rows written in the cycle coordinates.
            return round.pass(layout, table, pads, point, eq_buf, None, || (vec![0u64; 4 * ROW], LayerScratch::default()),
                |(raw, layers), rows, segment, r| {
                    for (g, pair) in raw.chunks_exact_mut(2 * ROW).enumerate() {
                        row_maps.rows(self.witness.layer_in(self.rounds[segment], r / 2 + g, layers), pair, 2);
                    }
                    plan.encode(raw, rows);
                });
        }
        if zero == 0 {
            return round.pass(layout, table, pads, point, eq_buf, None, scratch, |(wide, layers), rows, segment, r| {
                for (g, rows) in rows.as_chunks_mut::<{ 2 * ROW }>().0.iter_mut().enumerate() {
                    build(wide, self.witness.layer_in(self.rounds[segment], r / 2 + g, layers), rows);
                }
            });
        }
        let mut same = vec![0u64; self.rounds.len() * ROW];
        let ones = round.field.to_poly(kappa);
        for (row, &r) in same.chunks_exact_mut(ROW).zip(&self.rounds) {
            let block = self.witness.layer(r, zero.trailing_zeros() as usize);
            for j in 0..BITS {
                let mask = words(block, j)[0];
                row[j] = mask & ones[0];
                row[BITS + j] = mask & ones[1];
            }
        }
        round.pass(layout, table, pads, point, eq_buf, Some(self.witness), scratch, |(wide, layers), rows, segment, r| {
            for (g, rows) in rows.as_chunks_mut::<{ 2 * ROW }>().0.iter_mut().enumerate() {
                let index = r / 2 + g;
                if zero >> index & 1 != 0 {
                    for dst in rows.chunks_exact_mut(ROW) {
                        copy_u64_inline(dst, &same[segment * ROW..][..ROW]);
                    }
                } else {
                    build(wide, self.witness.layer_in(self.rounds[segment], index, layers), rows);
                }
            }
        })
    }

    /// Vacuous rounds: [`Self::table`] on narrow rows: the first [`NARROW`] positions (row y = 0) of each, laid out at
    /// width `NARROW` (`rows[h * ROWN + k * NARROW + j]`), the byte maps' `rows_y(.., 0, ..)`.
    #[allow(clippy::too_many_arguments)]
    fn table_n(
        &self,
        round: &Round,
        field: &PowerField,
        kappa: F128,
        challenges: &[F128],
        point: &[F128],
        layout: Rows,
        table: &mut [u64],
        pads: &mut [u64],
        eq_buf: &mut Vec<F128>,
    ) -> ((F128, F128), Option<Quad>) {
        let mut fold_vals = [F128::ZERO; GROUP];
        fill_eq_table(challenges, F128::ONE, &mut fold_vals);
        let fold: [Element; GROUP] = std::array::from_fn(|q| field.to_poly(fold_vals[q]));
        let fold: [[u64; GROUP]; 2] = std::array::from_fn(|k| std::array::from_fn(|q| fold[q][k]));
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        let row_maps = crate::table_maps::RowMaps::new(field, &fold, round.field);
        zero_u64_inline(&mut table[self.rounds.len() * layout.live * ROWN..layout.len() * ROWN]);
        zero_u64_inline(&mut pads[self.rounds.len() * ROWN..]);
        let maps = cfg!(all(target_arch = "x86_64", target_feature = "avx2"));
        let scratch = || (vec![0u64; if maps { 0 } else { 6 * NARROW }], LayerScratch::default());
        let build = |wide: &mut Vec<u64>, block: &[u64], rows: &mut [u64]| {
            let halves = rows.len() / ROWN;
            cfg_select! {
                all(target_arch = "x86_64", target_feature = "avx2") => {
                    let _ = wide;
                    row_maps.rows_y(block, 0, rows, halves);
                }
                _ => {
                    for j in 0..NARROW {
                        let sums = crate::kernels::fold_groups(&embed(words(block, j)), &fold);
                        for (wide, sum) in wide.as_chunks_mut::<{ 3 * NARROW }>().0[..halves].iter_mut().zip(&sums) {
                            let sum: [u64; 3] = crate::basis::carry(sum);
                            for (k, &word) in sum.iter().enumerate() {
                                wide[k * NARROW + j] = word;
                            }
                        }
                    }
                    for (t, wide) in rows.as_chunks_mut::<ROWN>().0.iter_mut().zip(wide.as_chunks::<{ 3 * NARROW }>().0) {
                        field.reduce_row(t, wide, NARROW);
                    }
                }
            }
        };
        let written = self.witness.written();
        if written < self.witness.shape.n_blocks() {
            let (mut wide, _) = scratch();
            for (pad, &r) in pads.as_chunks_mut::<ROWN>().0.iter_mut().zip(&self.rounds) {
                build(&mut wide, self.witness.layer(r, written), pad);
            }
        }
        let layout = Rows {
            segments: self.rounds.len(),
            ..layout
        };
        let zero = self.witness.zero_blocks();
        if zero == 0 {
            return round.pass_n(layout, table, pads, point, eq_buf, None, scratch, |(wide, layers), rows, segment, r| {
                for (g, rows) in rows.as_chunks_mut::<{ 2 * ROWN }>().0.iter_mut().enumerate() {
                    build(wide, self.witness.layer_in(self.rounds[segment], r / 2 + g, layers), rows);
                }
            });
        }
        let mut same = vec![0u64; self.rounds.len() * ROWN];
        let ones = round.field.to_poly(kappa);
        for (row, &r) in same.chunks_exact_mut(ROWN).zip(&self.rounds) {
            let block = self.witness.layer(r, zero.trailing_zeros() as usize);
            for j in 0..NARROW {
                let mask = words(block, j)[0];
                row[j] = mask & ones[0];
                row[NARROW + j] = mask & ones[1];
            }
        }
        round.pass_n(layout, table, pads, point, eq_buf, Some(self.witness), scratch, |(wide, layers), rows, segment, r| {
            for (g, rows) in rows.as_chunks_mut::<{ 2 * ROWN }>().0.iter_mut().enumerate() {
                let index = r / 2 + g;
                if zero >> index & 1 != 0 {
                    for dst in rows.chunks_exact_mut(ROWN) {
                        copy_u64_inline(dst, &same[segment * ROWN..][..ROWN]);
                    }
                } else {
                    build(wide, self.witness.layer_in(self.rounds[segment], index, layers), rows);
                }
            }
        })
    }

    /// Idea 085 Part A: fused Pass-0 Darboux table build (`20.06 MiB < 24 MiB` L3-resident) +
    /// decoupled non-temporal `a4` slab streaming (`5.00 MiB` via `Stream::copy`).
    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn table_darboux(
        &self,
        round: &RoundDarboux,
        field: &PowerField,
        kappa: F128,
        challenges: &[F128],
        point: &[F128],
        layout: Rows,
        table: &mut [u64],
        darboux_pads: &mut [u64],
        a4_slab: &mut [u64],
        a4_pads: &mut [u64],
        eq_buf: &mut Vec<F128>,
    ) -> ((F128, F128), Option<Quad>) {
        let mut fold_vals = [F128::ZERO; GROUP];
        fill_eq_table(challenges, F128::ONE, &mut fold_vals);
        let fold: [Element; GROUP] = std::array::from_fn(|q| field.to_poly(fold_vals[q]));
        let fold: [[u64; GROUP]; 2] = std::array::from_fn(|k| std::array::from_fn(|q| fold[q][k]));
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        let row_maps = crate::table_maps::RowMaps::new(field, &fold, round.field);
        // Unused segments carry the Darboux image of raw zero (`u_k = d_k`, `U4 = 0`, `L = sum d5`) and `a4 = 0`.
        for row in table[self.rounds.len() * layout.live * DARBOUX_ROW..layout.len() * DARBOUX_ROW]
            .chunks_exact_mut(DARBOUX_ROW)
        {
            copy_u64_inline(row, &round.plan.zero_darboux);
        }
        for pad in darboux_pads[self.rounds.len() * DARBOUX_ROW..].chunks_exact_mut(DARBOUX_ROW) {
            copy_u64_inline(pad, &round.plan.zero_darboux);
        }
        zero_u64_inline(&mut a4_pads[self.rounds.len() * A4_ROW..]);

        let use_v2 = darboux_v2_enabled();
        let use_quintet = use_v2
            && pack20_quintet_enabled()
            && cfg!(any(
                not(all(target_arch = "x86_64", target_feature = "avx2")),
                all(
                    target_arch = "x86_64",
                    target_feature = "avx512f",
                    target_feature = "avx512bw",
                    target_feature = "avx512vbmi",
                    target_feature = "gfni"
                )
            ));
        let maps = cfg!(all(target_arch = "x86_64", target_feature = "avx2"));
        let make_scratch = || {
            (
                vec![0u64; if maps { 0 } else { 6 * BITS }],
                LayerScratch::default(),
                LayerScratch::default(),
                vec![
                    0u64;
                    if use_quintet {
                        0
                    } else if use_v2 {
                        4 * ROW_Y
                    } else {
                        2 * ROW
                    }
                ],
                vec![0u64; if use_v2 { 0 } else { 4 * A4_ROW }],
            )
        };
        let build = |wide: &mut Vec<u64>, block: &[u64], rows: &mut [u64]| {
            let halves = rows.len() / ROW;
            cfg_select! {
                all(target_arch = "x86_64", target_feature = "avx2") => {
                    let _ = wide;
                    row_maps.rows(block, rows, halves);
                }
                _ => {
                    for j in 0..BITS {
                        let sums = crate::kernels::fold_groups(&embed(words(block, j)), &fold);
                        for (wide, sum) in wide.as_chunks_mut::<{ 3 * BITS }>().0[..halves].iter_mut().zip(&sums) {
                            let sum: [u64; 3] = crate::basis::carry(sum);
                            for (k, &word) in sum.iter().enumerate() {
                                wide[k * BITS + j] = word;
                            }
                        }
                    }
                    for (t, wide) in rows.as_chunks_mut::<ROW>().0.iter_mut().zip(wide.as_chunks::<{ 3 * BITS }>().0) {
                        field.reduce_row(t, wide, BITS);
                    }
                }
            }
        };
        let build_y = |wide: &mut Vec<u64>, block: &[u64], y: usize, rows_y: &mut [u64]| {
            let halves = rows_y.len() / ROW_Y;
            cfg_select! {
                all(target_arch = "x86_64", target_feature = "avx2") => {
                    let _ = wide;
                    row_maps.rows_y(block, y, rows_y, halves);
                }
                _ => {
                    let y_base = ROW_Y_WIDTH * y;
                    for p in 0..ROW_Y_WIDTH {
                        let sums = crate::kernels::fold_groups(&embed(words(block, y_base + p)), &fold);
                        for (w_slice, sum) in wide.as_chunks_mut::<{ 3 * ROW_Y_WIDTH }>().0[..halves].iter_mut().zip(&sums) {
                            let sum: [u64; 3] = crate::basis::carry(sum);
                            for (k, &word) in sum.iter().enumerate() {
                                w_slice[k * ROW_Y_WIDTH + p] = word;
                            }
                        }
                    }
                    for (t, w_slice) in rows_y
                        .as_chunks_mut::<ROW_Y>()
                        .0
                        .iter_mut()
                        .zip(wide.as_chunks::<{ 3 * ROW_Y_WIDTH }>().0)
                    {
                        field.reduce_row(t, w_slice, ROW_Y_WIDTH);
                    }
                }
            }
        };
        let build_yz16 = |wide: &mut Vec<u64>, block: &[u64], y: usize, z16: usize, tile: &mut [u64]| {
            let halves = tile.len() / TILE_Z16_ROW;
            cfg_select! {
                all(target_arch = "x86_64", target_feature = "avx2") => {
                    let _ = wide;
                    row_maps.rows_yz16(block, y, z16, tile, halves);
                }
                _ => {
                    let y_base = ROW_Y_WIDTH * y;
                    for x in 0..5 {
                        let src_base = y_base + 64 * x + 16 * z16;
                        for s in 0..16 {
                            let p = 16 * x + s;
                            let sums = crate::kernels::fold_groups(&embed(words(block, src_base + s)), &fold);
                            for (w_slice, sum) in wide.as_chunks_mut::<{ 3 * TILE_Z16_WIDTH }>().0[..halves]
                                .iter_mut()
                                .zip(&sums)
                            {
                                let sum: [u64; 3] = crate::basis::carry(sum);
                                for (k, &word) in sum.iter().enumerate() {
                                    w_slice[k * TILE_Z16_WIDTH + p] = word;
                                }
                            }
                        }
                    }
                    for (t, w_slice) in tile
                        .as_chunks_mut::<TILE_Z16_ROW>()
                        .0
                        .iter_mut()
                        .zip(wide.as_chunks::<{ 3 * TILE_Z16_WIDTH }>().0)
                    {
                        field.reduce_row(t, w_slice, TILE_Z16_WIDTH);
                    }
                }
            }
        };
        let written = self.witness.written();
        if written < self.witness.shape.n_blocks() {
            let mut wide = vec![0u64; if maps { 0 } else { 6 * BITS }];
            let mut raw_pad = vec![0u64; ROW];
            for (seg, &r) in self.rounds.iter().enumerate() {
                build(&mut wide, self.witness.layer(r, written), &mut raw_pad);
                round.plan.encode_row(
                    round.field,
                    &raw_pad,
                    &mut darboux_pads[seg * DARBOUX_ROW..][..DARBOUX_ROW],
                    &mut a4_pads[seg * A4_ROW..][..A4_ROW],
                );
            }
        }
        let active_layout = Rows {
            segments: self.rounds.len(),
            ..layout
        };
        let a4_ptr = parallel::SendPtr(a4_slab.as_mut_ptr());
        let zero = self.witness.zero_blocks();
        if zero == 0 {
            if use_quintet {
                // Idea 093 Part B1 (`LVM6_PACK20_QUINTET=1`): `(y, z16)` 5.0 KiB stack-resident quintet-tile fusion
                // (`5.0 KiB` tile + `4.0 KiB` 2×`DarbouxSlice` = `9.0 KiB` = 28% L1d vs `36.0 KiB` in y-row V2).
                return round.pass(
                    active_layout,
                    table,
                    darboux_pads,
                    point,
                    eq_buf,
                    None,
                    make_scratch,
                    |(wide, layers0, layers1, _, _), rows, segment, r| {
                        let a4_ptr = &a4_ptr;
                        let n_rows = rows.len() / DARBOUX_ROW;
                        debug_assert!(n_rows.is_multiple_of(2) && n_rows <= 4);
                        // SAFETY: each task owns disjoint rows `(live * segment + r)..(live * segment + r + n_rows)` in `a4_slab`.
                        let out_a4 = unsafe { a4_ptr.slice((active_layout.live * segment + r) * A4_ROW, n_rows * A4_ROW) };
                        let rnd = self.rounds[segment];
                        if n_rows == 4 {
                            let blk0 = self.witness.layer_in(rnd, r / 2, layers0);
                            let blk1 = self.witness.layer_in(rnd, r / 2 + 1, layers1);
                            let mut tile = [0u64; 4 * TILE_Z16_ROW];
                            let mut acc = round.plan.start_quad::<4>();
                            for y in 0..5 {
                                for z16 in 0..4 {
                                    build_yz16(wide, blk0, y, z16, &mut tile[..2 * TILE_Z16_ROW]);
                                    build_yz16(wide, blk1, y, z16, &mut tile[2 * TILE_Z16_ROW..4 * TILE_Z16_ROW]);
                                    round.plan.encode_yz16_rows::<4>(round.field, y, z16, &tile, rows, out_a4, &mut acc);
                                }
                            }
                            round.plan.finish_quad::<4>(round.field, rows, acc);
                        } else {
                            let blk0 = self.witness.layer_in(rnd, r / 2, layers0);
                            let mut tile = [0u64; 2 * TILE_Z16_ROW];
                            let mut acc = round.plan.start_quad::<2>();
                            for y in 0..5 {
                                for z16 in 0..4 {
                                    build_yz16(wide, blk0, y, z16, &mut tile);
                                    round.plan.encode_yz16_rows::<2>(round.field, y, z16, &tile, rows, out_a4, &mut acc);
                                }
                            }
                            round.plan.finish_quad::<2>(round.field, rows, acc);
                        }
                    },
                );
            }
            if use_v2 {
                // Idea 092 Part A1: `y`-row fused 4-row quad encode (`20.0 KiB < 32 KiB` L1d) + single-stream
                // `DarbouxSlice` + direct non-temporal `a4` stores (eliminates `raw_pair` & `a4_quad` L2 bounces).
                return round.pass(
                    active_layout,
                    table,
                    darboux_pads,
                    point,
                    eq_buf,
                    None,
                    make_scratch,
                    |(wide, layers0, layers1, raw_y4, _), rows, segment, r| {
                        let a4_ptr = &a4_ptr;
                        let n_rows = rows.len() / DARBOUX_ROW;
                        debug_assert!(n_rows.is_multiple_of(2) && n_rows <= 4);
                        // SAFETY: each task owns disjoint rows `(live * segment + r)..(live * segment + r + n_rows)` in `a4_slab`.
                        let out_a4 = unsafe { a4_ptr.slice((active_layout.live * segment + r) * A4_ROW, n_rows * A4_ROW) };
                        let rnd = self.rounds[segment];
                        if n_rows == 4 {
                            let blk0 = self.witness.layer_in(rnd, r / 2, layers0);
                            let blk1 = self.witness.layer_in(rnd, r / 2 + 1, layers1);
                            let mut acc = round.plan.start_quad::<4>();
                            for y in 0..5 {
                                build_y(wide, blk0, y, &mut raw_y4[..2 * ROW_Y]);
                                build_y(wide, blk1, y, &mut raw_y4[2 * ROW_Y..4 * ROW_Y]);
                                round.plan.encode_y_rows::<4>(round.field, y, raw_y4, rows, out_a4, &mut acc);
                            }
                            round.plan.finish_quad::<4>(round.field, rows, acc);
                        } else {
                            let blk0 = self.witness.layer_in(rnd, r / 2, layers0);
                            let mut acc = round.plan.start_quad::<2>();
                            for y in 0..5 {
                                build_y(wide, blk0, y, &mut raw_y4[..2 * ROW_Y]);
                                round.plan.encode_y_rows::<2>(
                                    round.field,
                                    y,
                                    &raw_y4[..2 * ROW_Y],
                                    rows,
                                    out_a4,
                                    &mut acc,
                                );
                            }
                            round.plan.finish_quad::<2>(round.field, rows, acc);
                        }
                    },
                );
            }
            return round.pass(
                active_layout,
                table,
                darboux_pads,
                point,
                eq_buf,
                None,
                make_scratch,
                |(wide, layers, _, raw_pair, a4_quad), rows, segment, r| {
                    let a4_ptr = &a4_ptr;
                    let n_rows = rows.len() / DARBOUX_ROW;
                    debug_assert!(n_rows.is_multiple_of(2) && n_rows <= 4);
                    for g in 0..(n_rows / 2) {
                        build(wide, self.witness.layer_in(self.rounds[segment], r / 2 + g, layers), raw_pair);
                        for h in 0..2 {
                            let k = 2 * g + h;
                            round.plan.encode_row(
                                round.field,
                                &raw_pair[h * ROW..][..ROW],
                                &mut rows[k * DARBOUX_ROW..][..DARBOUX_ROW],
                                &mut a4_quad[k * A4_ROW..][..A4_ROW],
                            );
                        }
                    }
                    // Stream `a4` non-temporally so the `5.00 MiB` cold slab never evicts the `20.06 MiB` Darboux table from L3.
                    let stream = primitives::stream::Stream::new();
                    // SAFETY: each task owns disjoint rows `(live * segment + r)..(live * segment + r + n_rows)` in `a4_slab`.
                    let out_a4 = unsafe { a4_ptr.slice((active_layout.live * segment + r) * A4_ROW, n_rows * A4_ROW) };
                    stream.copy(out_a4, &a4_quad[..n_rows * A4_ROW]);
                },
            );
        }
        // Pre-encode uniform zero-block rows once per active segment.
        let mut same_darboux = vec![0u64; self.rounds.len() * DARBOUX_ROW];
        let mut same_a4 = vec![0u64; self.rounds.len() * A4_ROW];
        let mut same_raw = vec![0u64; ROW];
        let ones = round.field.to_poly(kappa);
        for (seg, &r) in self.rounds.iter().enumerate() {
            let block = self.witness.layer(r, zero.trailing_zeros() as usize);
            for j in 0..BITS {
                let mask = words(block, j)[0];
                same_raw[j] = mask & ones[0];
                same_raw[BITS + j] = mask & ones[1];
            }
            round.plan.encode_row(
                round.field,
                &same_raw,
                &mut same_darboux[seg * DARBOUX_ROW..][..DARBOUX_ROW],
                &mut same_a4[seg * A4_ROW..][..A4_ROW],
            );
        }
        if use_quintet {
            return round.pass(
                active_layout,
                table,
                darboux_pads,
                point,
                eq_buf,
                Some(self.witness),
                make_scratch,
                |(wide, layers, _, _, _), rows, segment, r| {
                    let a4_ptr = &a4_ptr;
                    let n_rows = rows.len() / DARBOUX_ROW;
                    debug_assert!(n_rows.is_multiple_of(2) && n_rows <= 4);
                    // SAFETY: each task owns disjoint rows in `a4_slab`.
                    let out_a4 = unsafe { a4_ptr.slice((active_layout.live * segment + r) * A4_ROW, n_rows * A4_ROW) };
                    let rnd = self.rounds[segment];
                    let mut tile = [0u64; 2 * TILE_Z16_ROW];
                    for g in 0..(n_rows / 2) {
                        let index = r / 2 + g;
                        let row_pair = &mut rows[2 * g * DARBOUX_ROW..][..2 * DARBOUX_ROW];
                        let a4_pair = &mut out_a4[2 * g * A4_ROW..][..2 * A4_ROW];
                        if zero >> index & 1 != 0 {
                            let stream = primitives::stream::Stream::new();
                            for h in 0..2 {
                                copy_u64_inline(
                                    &mut row_pair[h * DARBOUX_ROW..][..DARBOUX_ROW],
                                    &same_darboux[segment * DARBOUX_ROW..][..DARBOUX_ROW],
                                );
                                stream.copy(
                                    &mut a4_pair[h * A4_ROW..][..A4_ROW],
                                    &same_a4[segment * A4_ROW..][..A4_ROW],
                                );
                            }
                        } else {
                            let blk = self.witness.layer_in(rnd, index, layers);
                            let mut acc = round.plan.start_quad::<2>();
                            for y in 0..5 {
                                for z16 in 0..4 {
                                    build_yz16(wide, blk, y, z16, &mut tile);
                                    round.plan.encode_yz16_rows::<2>(
                                        round.field,
                                        y,
                                        z16,
                                        &tile,
                                        row_pair,
                                        a4_pair,
                                        &mut acc,
                                    );
                                }
                            }
                            round.plan.finish_quad::<2>(round.field, row_pair, acc);
                        }
                    }
                },
            );
        }
        if use_v2 {
            return round.pass(
                active_layout,
                table,
                darboux_pads,
                point,
                eq_buf,
                Some(self.witness),
                make_scratch,
                |(wide, layers, _, raw_y4, _), rows, segment, r| {
                    let a4_ptr = &a4_ptr;
                    let n_rows = rows.len() / DARBOUX_ROW;
                    debug_assert!(n_rows.is_multiple_of(2) && n_rows <= 4);
                    // SAFETY: each task owns disjoint rows in `a4_slab`.
                    let out_a4 = unsafe { a4_ptr.slice((active_layout.live * segment + r) * A4_ROW, n_rows * A4_ROW) };
                    let rnd = self.rounds[segment];
                    for g in 0..(n_rows / 2) {
                        let index = r / 2 + g;
                        let row_pair = &mut rows[2 * g * DARBOUX_ROW..][..2 * DARBOUX_ROW];
                        let a4_pair = &mut out_a4[2 * g * A4_ROW..][..2 * A4_ROW];
                        if zero >> index & 1 != 0 {
                            let stream = primitives::stream::Stream::new();
                            for h in 0..2 {
                                copy_u64_inline(
                                    &mut row_pair[h * DARBOUX_ROW..][..DARBOUX_ROW],
                                    &same_darboux[segment * DARBOUX_ROW..][..DARBOUX_ROW],
                                );
                                stream.copy(
                                    &mut a4_pair[h * A4_ROW..][..A4_ROW],
                                    &same_a4[segment * A4_ROW..][..A4_ROW],
                                );
                            }
                        } else {
                            let blk = self.witness.layer_in(rnd, index, layers);
                            let mut acc = round.plan.start_quad::<2>();
                            for y in 0..5 {
                                build_y(wide, blk, y, &mut raw_y4[..2 * ROW_Y]);
                                round.plan.encode_y_rows::<2>(
                                    round.field,
                                    y,
                                    &raw_y4[..2 * ROW_Y],
                                    row_pair,
                                    a4_pair,
                                    &mut acc,
                                );
                            }
                            round.plan.finish_quad::<2>(round.field, row_pair, acc);
                        }
                    }
                },
            );
        }
        round.pass(
            active_layout,
            table,
            darboux_pads,
            point,
            eq_buf,
            Some(self.witness),
            make_scratch,
            |(wide, layers, _, raw_pair, a4_quad), rows, segment, r| {
                let a4_ptr = &a4_ptr;
                let n_rows = rows.len() / DARBOUX_ROW;
                debug_assert!(n_rows.is_multiple_of(2) && n_rows <= 4);
                for g in 0..(n_rows / 2) {
                    let index = r / 2 + g;
                    if zero >> index & 1 != 0 {
                        for h in 0..2 {
                            let k = 2 * g + h;
                            copy_u64_inline(
                                &mut rows[k * DARBOUX_ROW..][..DARBOUX_ROW],
                                &same_darboux[segment * DARBOUX_ROW..][..DARBOUX_ROW],
                            );
                            copy_u64_inline(
                                &mut a4_quad[k * A4_ROW..][..A4_ROW],
                                &same_a4[segment * A4_ROW..][..A4_ROW],
                            );
                        }
                    } else {
                        build(wide, self.witness.layer_in(self.rounds[segment], index, layers), raw_pair);
                        for h in 0..2 {
                            let k = 2 * g + h;
                            round.plan.encode_row(
                                round.field,
                                &raw_pair[h * ROW..][..ROW],
                                &mut rows[k * DARBOUX_ROW..][..DARBOUX_ROW],
                                &mut a4_quad[k * A4_ROW..][..A4_ROW],
                            );
                        }
                    }
                }
                let stream = primitives::stream::Stream::new();
                // SAFETY: each task owns disjoint rows in `a4_slab`.
                let out_a4 = unsafe { a4_ptr.slice((active_layout.live * segment + r) * A4_ROW, n_rows * A4_ROW) };
                stream.copy(out_a4, &a4_quad[..n_rows * A4_ROW]);
            },
        )
    }
}

/// The sums a pass accumulates over quads of rows, unreduced ([`Round::add`]).
#[derive(Clone, Copy, Default)]
struct Sums([[u64; 6]; 8]);

impl Sums {
    fn merge(mut self, other: Self) -> Self {
        for (x, y) in self.0.as_flattened_mut().iter_mut().zip(other.0.as_flattened()) {
            *x ^= y;
        }
        self
    }
}

/// The round after a pass's next one, summed over the quads of rows `R0..R3` its pairs fold from, before the next
/// round's challenge is known: `F(R0)`, `F(R1)`, `Q(R0 + R1)`, `Q(R0 + R2)`, `Q(R1 + R3)` and
/// `Q(R0 + R1 + R2 + R3)`, with `F` a row's value at `0` and `Q` the quadratic part of `F`, the value at infinity
/// of a pair whose rows sum to its argument.
struct Quad([F128; 6]);

impl Quad {
    /// The round's values at `0` and at infinity once the round before it binds `r`.
    ///
    /// Its pairs are `A = R0 + r (R0 + R1)` and `B = R2 + r (R2 + R3)`. `F` is quadratic, so
    /// `F(X + r Y) = F(X) + r (F(X + Y) + F(X) + Q(Y)) + r^2 Q(Y)`, and likewise `Q` with `Q` for `F`: `F(A)` is
    /// that at `X = R0`, `Y = R0 + R1`, and `Q(A + B)` at `X = R0 + R2`, `Y = R0 + R1 + R2 + R3`.
    fn at(&self, r: F128) -> (F128, F128) {
        let [f0, f1, q01, q02, q13, q0123] = self.0;
        let r2 = r.square();
        (
            f0 + r * (f0 + f1 + q01) + r2 * q01,
            q02 + r * (q02 + q13 + q0123) + r2 * q0123,
        )
    }
}

enum RoundEval<'a> {
    Borrowed(&'a PolyEval),
    Owned(PolyEval),
}

impl RoundEval<'_> {
    #[inline(always)]
    fn eval(&self, words: &[u64]) -> F128 {
        match self {
            Self::Borrowed(e) => e.eval(words),
            Self::Owned(e) => e.eval(words),
        }
    }
}

#[inline]
fn fill_eq_into<'b>(buf: &'b mut Vec<F128>, point: &[F128]) -> &'b mut [F128] {
    let n = 1usize << point.len();
    if buf.len() < n {
        buf.resize(n, F128::ZERO);
    }
    let out = &mut buf[..n];
    fill_eq_table(point, F128::ONE, out);
    out
}

#[inline]
fn eq_small_poly(field: &PowerField, challenges: &[F128]) -> ([Element; 4], usize) {
    let n = 1usize << challenges.len();
    debug_assert!(n == 2 || n == 4);
    let mut vals = [F128::ZERO; 4];
    fill_eq_table(challenges, F128::ONE, &mut vals[..n]);
    let mut out = [[0u64; 2]; 4];
    for i in 0..n {
        out[i] = field.to_poly(vals[i]);
    }
    (out, n)
}

/// What a round needs of the claim, by word as a table row is: the position weights, as the split constants a row
/// is multiplied by, and each position's constant `kappa * (weights[j] + weights[j + 2])`.
struct Round<'a> {
    field: &'a PowerField,
    eval: RoundEval<'a>,
    weights: &'a [u64],
    constant: &'a [u64],
    /// `cycle` (from 50e04ac / rf-l85): the affine chi-cycle coordinates the table is written in, if any.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "pclmulqdq"))]
    cycle: Option<&'a crate::cycle::Plan>,
    /// Vacuous rounds: the table is built, passed and folded on narrow rows ([`NARROW`] positions; `weights` and
    /// `constant` then at width `NARROW`).
    narrow: bool,
}

impl<'a> Round<'a> {
    /// Add a quad of rows to a pass's sums, weighted by `eq`. With `F` a row's value at `0`,
    /// `sum over positions of B[j] * T[j + 2]`, where
    /// `B[j] = weights[j] * (kappa + T[j + 1]) + kappa * weights[j + 2]`, which is
    /// `weights[j] * T[j + 1] + constant[j]`, and `Q` its quadratic part, the value at infinity of a pair whose
    /// rows sum to its argument, they are [`PowerField::quad_sums`]'s: the values of the quad's two pairs, then
    /// what the round after takes ([`Quad`]).
    fn add(&self, sums: &mut Sums, rows: [&[u64]; 4], eq: F128) {
        if eq.is_zero() {
            return;
        }
        // A lane is 64 positions, five lanes to a row.
        let terms = if self.narrow {
            // Vacuous rounds: one row of five lanes; no position past it has a weight or a constant.
            self.field.quad_sums(self.weights, self.constant, rows, NARROW, 64, &SHIFTED_N)
        } else { cfg_select! {
            all(target_arch = "x86_64", target_feature = "avx2", target_feature = "pclmulqdq") => {
                if let Some(plan) = self.cycle {
                    plan.sums(rows)
                } else {
                    self.field.chi_quad(self.weights, self.constant, rows)
                }
            }
            _ => { self.field.chi_quad(self.weights, self.constant, rows) }
        } };
        let weight = self.field.to_poly(eq);
        for (sum, term) in sums.0.iter_mut().zip(&terms) {
            add_mul(sum, term, &weight);
        }
    }

    /// One pass over the table: write the rows laid out as `to` into `dst`, `write(scratch, rows, segment, r)`
    /// giving a segment's rows from `r` on, and sum over them, while they are in cache, the round that binds
    /// their first variable, `point` the claim's coordinates after it.
    ///
    /// Where a segment holds quads of rows, a quad's weight is `eq` at the coordinates after the first, which
    /// splits it between the quad's two pairs. Its sums then give the round after's values too ([`Quad`]), so the
    /// next pass binds both variables and reads the rows once. Elsewhere a pair is summed as the quad of its rows
    /// twice, and so is the last row, whose sums nothing reads.
    fn pass<S: Send>(
        &self,
        to: Rows,
        dst: &mut [u64],
        pads: &[u64],
        point: &[F128],
        eq_buf: &mut Vec<F128>,
        initial: Option<&Witness>,
        scratch: impl Fn() -> S + Sync,
        write: impl Fn(&mut S, &mut [u64], usize, usize) + Sync,
    ) -> ((F128, F128), Option<Quad>) {
        let group = to.m.min(4);
        let eq = fill_eq_into(eq_buf, if group == 4 { &point[1..] } else { point });
        if group == 4 && let Some(w) = initial {
            w.merge_zero_weights(eq, -1);
        }
        // A task per group of rows written, the last of a segment filled with its padding row.
        let (tasks, groups) = (to.live.div_ceil(group), to.m / group);
        let ptr = parallel::SendPtr(dst[..to.len() * ROW].as_mut_ptr());
        // Adaptive non-temporal streaming (matching `submissions/every`'s `Round::pass`): write directly into `dst`
        // (zero scratch copy, zero `vmovntdq`/`sfence`) whenever the output table fits in cache (`< 24 MiB`).
        let stream_nt = to.len() * ROW * 8 >= (24 << 20);
        let mut sums = if stream_nt {
            parallel::map_reduce_chunks_with_state(
                to.segments * tasks,
                || {
                    // SAFETY: `u64` is plain; `write` overwrites `rows[..n * ROW]` before any read.
                    let rows = unsafe { primitives::uninit_vec(group * ROW) };
                    (scratch(), rows)
                },
                Sums::default,
                |(st, rows), sums, lo, hi| {
                    let stream = primitives::stream::Stream::new();
                    for task in lo..hi {
                        let (segment, t) = (task / tasks, task % tasks);
                        let n = (to.live - group * t).min(group);
                        write(st, &mut rows[..n * ROW], segment, group * t);
                        let row = |k: usize| {
                            if k % group < n {
                                &rows[k % group * ROW..][..ROW]
                            } else {
                                &pads[segment * ROW..][..ROW]
                            }
                        };
                        self.add(sums, std::array::from_fn(row), eq[groups * segment + t]);
                        // SAFETY: each task owns its rows of `dst`, among the `to.len()` it holds.
                        let out = unsafe { ptr.slice((to.live * segment + group * t) * ROW, n * ROW) };
                        stream.copy(out, &rows[..n * ROW]);
                    }
                },
                Sums::merge,
            )
        } else {
            parallel::map_reduce_with_state(
                to.segments * tasks,
                scratch,
                Sums::default,
                |scratch, sums, task| {
                    let (segment, t) = (task / tasks, task % tasks);
                    let n = (to.live - group * t).min(group);
                    // SAFETY: each task owns its rows of `dst`, among the `to.len()` it holds.
                    let out = unsafe { ptr.slice((to.live * segment + group * t) * ROW, n * ROW) };
                    write(scratch, out, segment, group * t);
                    let row = |k: usize| {
                        if k % group < n {
                            &out[k % group * ROW..][..ROW]
                        } else {
                            &pads[segment * ROW..][..ROW]
                        }
                    };
                    self.add(sums, std::array::from_fn(row), eq[groups * segment + t]);
                },
                Sums::merge,
            )
        };
        // The groups of padding rows alone: each segment's padding row, once, at the sum of their weights.
        if tasks < groups {
            for (pad, eq) in pads.as_chunks::<ROW>().0.iter().zip(eq.chunks_exact(groups)) {
                self.add(&mut sums, [pad; 4], eq[tasks..].iter().sum());
            }
        }
        let [f0, q01, f2, q23, f1, q02, q13, q0123] = sums.0.map(|sum| self.eval.eval(&sum));
        if group < 4 {
            return ((f0, q01), None);
        }
        (
            (interp(f0, f2, point[0]), interp(q01, q23, point[0])),
            Some(Quad([f0, f1, q01, q02, q13, q0123])),
        )
    }

    /// Bind one or two variables, at `challenges`, on the rows of `src`, laid out as `from`, into `dst`, and
    /// sum over what was written ([`Self::pass`]). Rows are in the order their variables bind them, so a row
    /// written is the two or four it folds from, weighted by `eq` of the challenges.
    fn fold(
        &self,
        src: &[u64],
        from: Rows,
        dst: &mut [u64],
        pads: &[u64],
        challenges: &[F128],
        point: &[F128],
        eq_buf: &mut Vec<F128>,
    ) -> ((F128, F128), Option<Quad>) {
        if self.narrow {
            return self.fold_n(src, from, dst, pads, challenges, point, eq_buf);
        }
        let to = challenges.iter().fold(from, |layout, _| layout.next());
        let (eq_arr, eq_len) = eq_small_poly(self.field, challenges);
        let eq = &eq_arr[..eq_len];
        let write = |_: &mut (), rows: &mut [u64], segment: usize, r: usize| {
            for (v, out) in (to.m * segment + r..).zip(rows.as_chunks_mut::<ROW>().0) {
                let row = |b: usize| {
                    let u = eq.len() * v + b;
                    from.row(src, pads, u / from.m, u % from.m)
                };
                let other = |b: usize| (row(b + 1), &eq[b + 1]);
                match eq.len() {
                    2 => self.field.fold_row(out, row(0), [other(0)], BITS),
                    _ => self.field.fold_row(out, row(0), [other(0), other(1), other(2)], BITS),
                }
            }
        };
        self.pass(to, dst, pads, point, eq_buf, None, || (), write)
    }

    /// Final fold down to one row (`dst[..ROW]`): skips `rf_chi_quad`, `eq_table`, `PolyEval`, and pool dispatch.
    fn fold_final(&self, src: &[u64], from: Rows, dst: &mut [u64], pads: &[u64], challenges: &[F128]) {
        if self.narrow {
            return self.fold_final_n(src, from, dst, pads, challenges);
        }
        let (eq_arr, eq_len) = eq_small_poly(self.field, challenges);
        let eq = &eq_arr[..eq_len];
        let row = |b: usize| from.row(src, pads, b / from.m, b % from.m);
        let other = |b: usize| (row(b + 1), &eq[b + 1]);
        match eq.len() {
            2 => self.field.fold_row(&mut dst[..ROW], row(0), [other(0)], BITS),
            _ => self.field.fold_row(&mut dst[..ROW], row(0), [other(0), other(1), other(2)], BITS),
        }
    }

    // Vacuous rounds: narrow-row copies of `pass`, `fold` and `fold_final` (rows of [`NARROW`] positions, [`ROWN`] words).
    /// One pass over the table: write the rows laid out as `to` into `dst`, `write(scratch, rows, segment, r)`
    /// giving a segment's rows from `r` on, and sum over them, while they are in cache, the round that binds
    /// their first variable, `point` the claim's coordinates after it.
    ///
    /// Where a segment holds quads of rows, a quad's weight is `eq` at the coordinates after the first, which
    /// splits it between the quad's two pairs. Its sums then give the round after's values too ([`Quad`]), so the
    /// next pass binds both variables and reads the rows once. Elsewhere a pair is summed as the quad of its rows
    /// twice, and so is the last row, whose sums nothing reads.
    fn pass_n<S: Send>(
        &self,
        to: Rows,
        dst: &mut [u64],
        pads: &[u64],
        point: &[F128],
        eq_buf: &mut Vec<F128>,
        initial: Option<&Witness>,
        scratch: impl Fn() -> S + Sync,
        write: impl Fn(&mut S, &mut [u64], usize, usize) + Sync,
    ) -> ((F128, F128), Option<Quad>) {
        let group = to.m.min(4);
        let eq = fill_eq_into(eq_buf, if group == 4 { &point[1..] } else { point });
        if group == 4 && let Some(w) = initial {
            w.merge_zero_weights(eq, -1);
        }
        // A task per group of rows written, the last of a segment filled with its padding row.
        let (tasks, groups) = (to.live.div_ceil(group), to.m / group);
        let ptr = parallel::SendPtr(dst[..to.len() * ROWN].as_mut_ptr());
        // Adaptive non-temporal streaming (matching `submissions/every`'s `Round::pass`): write directly into `dst`
        // (zero scratch copy, zero `vmovntdq`/`sfence`) whenever the output table fits in cache (`< 24 MiB`).
        let stream_nt = to.len() * ROWN * 8 >= (24 << 20);
        let mut sums = if stream_nt {
            parallel::map_reduce_chunks_with_state(
                to.segments * tasks,
                || {
                    // SAFETY: `u64` is plain; `write` overwrites `rows[..n * ROWN]` before any read.
                    let rows = unsafe { primitives::uninit_vec(group * ROWN) };
                    (scratch(), rows)
                },
                Sums::default,
                |(st, rows), sums, lo, hi| {
                    let stream = primitives::stream::Stream::new();
                    for task in lo..hi {
                        let (segment, t) = (task / tasks, task % tasks);
                        let n = (to.live - group * t).min(group);
                        write(st, &mut rows[..n * ROWN], segment, group * t);
                        let row = |k: usize| {
                            if k % group < n {
                                &rows[k % group * ROWN..][..ROWN]
                            } else {
                                &pads[segment * ROWN..][..ROWN]
                            }
                        };
                        self.add(sums, std::array::from_fn(row), eq[groups * segment + t]);
                        // SAFETY: each task owns its rows of `dst`, among the `to.len()` it holds.
                        let out = unsafe { ptr.slice((to.live * segment + group * t) * ROWN, n * ROWN) };
                        stream.copy(out, &rows[..n * ROWN]);
                    }
                },
                Sums::merge,
            )
        } else {
            parallel::map_reduce_with_state(
                to.segments * tasks,
                scratch,
                Sums::default,
                |scratch, sums, task| {
                    let (segment, t) = (task / tasks, task % tasks);
                    let n = (to.live - group * t).min(group);
                    // SAFETY: each task owns its rows of `dst`, among the `to.len()` it holds.
                    let out = unsafe { ptr.slice((to.live * segment + group * t) * ROWN, n * ROWN) };
                    write(scratch, out, segment, group * t);
                    let row = |k: usize| {
                        if k % group < n {
                            &out[k % group * ROWN..][..ROWN]
                        } else {
                            &pads[segment * ROWN..][..ROWN]
                        }
                    };
                    self.add(sums, std::array::from_fn(row), eq[groups * segment + t]);
                },
                Sums::merge,
            )
        };
        // The groups of padding rows alone: each segment's padding row, once, at the sum of their weights.
        if tasks < groups {
            for (pad, eq) in pads.as_chunks::<ROWN>().0.iter().zip(eq.chunks_exact(groups)) {
                self.add(&mut sums, [pad; 4], eq[tasks..].iter().sum());
            }
        }
        let [f0, q01, f2, q23, f1, q02, q13, q0123] = sums.0.map(|sum| self.eval.eval(&sum));
        if group < 4 {
            return ((f0, q01), None);
        }
        (
            (interp(f0, f2, point[0]), interp(q01, q23, point[0])),
            Some(Quad([f0, f1, q01, q02, q13, q0123])),
        )
    }

    /// Bind one or two variables, at `challenges`, on the rows of `src`, laid out as `from`, into `dst`, and
    /// sum over what was written ([`Self::pass`]). Rows are in the order their variables bind them, so a row
    /// written is the two or four it folds from, weighted by `eq` of the challenges.
    fn fold_n(
        &self,
        src: &[u64],
        from: Rows,
        dst: &mut [u64],
        pads: &[u64],
        challenges: &[F128],
        point: &[F128],
        eq_buf: &mut Vec<F128>,
    ) -> ((F128, F128), Option<Quad>) {
        let to = challenges.iter().fold(from, |layout, _| layout.next());
        let (eq_arr, eq_len) = eq_small_poly(self.field, challenges);
        let eq = &eq_arr[..eq_len];
        let write = |_: &mut (), rows: &mut [u64], segment: usize, r: usize| {
            for (v, out) in (to.m * segment + r..).zip(rows.as_chunks_mut::<ROWN>().0) {
                let row = |b: usize| {
                    let u = eq.len() * v + b;
                    from.row_n(src, pads, u / from.m, u % from.m)
                };
                let other = |b: usize| (row(b + 1), &eq[b + 1]);
                match eq.len() {
                    2 => self.field.fold_row(out, row(0), [other(0)], NARROW),
                    _ => self.field.fold_row(out, row(0), [other(0), other(1), other(2)], NARROW),
                }
            }
        };
        self.pass_n(to, dst, pads, point, eq_buf, None, || (), write)
    }

    /// Final fold down to one row (`dst[..ROWN]`): skips `rf_chi_quad`, `eq_table`, `PolyEval`, and pool dispatch.
    fn fold_final_n(&self, src: &[u64], from: Rows, dst: &mut [u64], pads: &[u64], challenges: &[F128]) {
        let (eq_arr, eq_len) = eq_small_poly(self.field, challenges);
        let eq = &eq_arr[..eq_len];
        let row = |b: usize| from.row_n(src, pads, b / from.m, b % from.m);
        let other = |b: usize| (row(b + 1), &eq[b + 1]);
        match eq.len() {
            2 => self.field.fold_row(&mut dst[..ROWN], row(0), [other(0)], NARROW),
            _ => self.field.fold_row(&mut dst[..ROWN], row(0), [other(0), other(1), other(2)], NARROW),
        }
    }
}

/// Idea 085 Part A: Darboux normal-form round driver (`20` active lanes + `(U4, L)` tail, `DARBOUX_ROW = 2,568`).
struct RoundDarboux<'a> {
    field: &'a PowerField,
    eval: RoundEval<'a>,
    plan: &'a DarbouxPlan,
}

impl<'a> RoundDarboux<'a> {
    fn add(&self, sums: &mut Sums, rows: [&[u64]; 4], eq: F128) {
        if eq.is_zero() {
            return;
        }
        let terms = self.plan.chi_quad(rows);
        let weight = self.field.to_poly(eq);
        for (sum, term) in sums.0.iter_mut().zip(&terms) {
            add_mul(sum, term, &weight);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn pass<S: Send>(
        &self,
        to: Rows,
        dst: &mut [u64],
        pads: &[u64],
        point: &[F128],
        eq_buf: &mut Vec<F128>,
        initial: Option<&Witness>,
        scratch: impl Fn() -> S + Sync,
        write: impl Fn(&mut S, &mut [u64], usize, usize) + Sync,
    ) -> ((F128, F128), Option<Quad>) {
        let group = to.m.min(4);
        let eq = fill_eq_into(eq_buf, if group == 4 { &point[1..] } else { point });
        if group == 4 && let Some(w) = initial {
            w.merge_zero_weights(eq, -1);
        }
        let (tasks, groups) = (to.live.div_ceil(group), to.m / group);
        let ptr = parallel::SendPtr(dst[..to.len() * DARBOUX_ROW].as_mut_ptr());
        // `M = 22` Tree Pass-0 Darboux table is `1024 * 20,544 B = 20.06 MiB < 24 MiB` -> stays 100% L3-resident!
        let stream_nt = to.len() * DARBOUX_ROW * 8 >= (24 << 20);
        let mut sums = if stream_nt {
            parallel::map_reduce_chunks_with_state(
                to.segments * tasks,
                || {
                    let rows = unsafe { primitives::uninit_vec(group * DARBOUX_ROW) };
                    (scratch(), rows)
                },
                Sums::default,
                |(st, rows), sums, lo, hi| {
                    let stream = primitives::stream::Stream::new();
                    for task in lo..hi {
                        let (segment, t) = (task / tasks, task % tasks);
                        let n = (to.live - group * t).min(group);
                        write(st, &mut rows[..n * DARBOUX_ROW], segment, group * t);
                        let row = |k: usize| {
                            if k % group < n {
                                &rows[k % group * DARBOUX_ROW..][..DARBOUX_ROW]
                            } else {
                                &pads[segment * DARBOUX_ROW..][..DARBOUX_ROW]
                            }
                        };
                        self.add(sums, std::array::from_fn(row), eq[groups * segment + t]);
                        let out = unsafe { ptr.slice((to.live * segment + group * t) * DARBOUX_ROW, n * DARBOUX_ROW) };
                        stream.copy(out, &rows[..n * DARBOUX_ROW]);
                    }
                },
                Sums::merge,
            )
        } else {
            parallel::map_reduce_with_state(
                to.segments * tasks,
                scratch,
                Sums::default,
                |scratch, sums, task| {
                    let (segment, t) = (task / tasks, task % tasks);
                    let n = (to.live - group * t).min(group);
                    let out = unsafe { ptr.slice((to.live * segment + group * t) * DARBOUX_ROW, n * DARBOUX_ROW) };
                    write(scratch, out, segment, group * t);
                    let row = |k: usize| {
                        if k % group < n {
                            &out[k % group * DARBOUX_ROW..][..DARBOUX_ROW]
                        } else {
                            &pads[segment * DARBOUX_ROW..][..DARBOUX_ROW]
                        }
                    };
                    self.add(sums, std::array::from_fn(row), eq[groups * segment + t]);
                },
                Sums::merge,
            )
        };
        if tasks < groups {
            for (pad, eq) in pads.chunks_exact(DARBOUX_ROW).zip(eq.chunks_exact(groups)) {
                self.add(&mut sums, [pad; 4], eq[tasks..].iter().sum());
            }
        }
        let [f0, q01, f2, q23, f1, q02, q13, q0123] = sums.0.map(|sum| self.eval.eval(&sum));
        if group < 4 {
            return ((f0, q01), None);
        }
        (
            (interp(f0, f2, point[0]), interp(q01, q23, point[0])),
            Some(Quad([f0, f1, q01, q02, q13, q0123])),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn fold(
        &self,
        src: &[u64],
        from: Rows,
        dst: &mut [u64],
        pads: &[u64],
        challenges: &[F128],
        point: &[F128],
        eq_buf: &mut Vec<F128>,
    ) -> ((F128, F128), Option<Quad>) {
        let to = challenges.iter().fold(from, |layout, _| layout.next());
        let (eq_arr, eq_len) = eq_small_poly(self.field, challenges);
        let eq = &eq_arr[..eq_len];
        let write = |_: &mut (), rows: &mut [u64], segment: usize, r: usize| {
            for (v, out) in (to.m * segment + r..).zip(rows.chunks_exact_mut(DARBOUX_ROW)) {
                let row = |b: usize| {
                    let u = eq.len() * v + b;
                    from.row_stride(src, pads, u / from.m, u % from.m, DARBOUX_ROW)
                };
                let other = |b: usize| (row(b + 1), &eq[b + 1]);
                match eq.len() {
                    2 => DarbouxPlan::fold_row(self.field, out, row(0), [other(0)]),
                    _ => DarbouxPlan::fold_row(self.field, out, row(0), [other(0), other(1), other(2)]),
                }
            }
        };
        self.pass(to, dst, pads, point, eq_buf, None, || (), write)
    }

    fn fold_final(&self, src: &[u64], from: Rows, dst: &mut [u64], pads: &[u64], challenges: &[F128]) {
        let (eq_arr, eq_len) = eq_small_poly(self.field, challenges);
        let eq = &eq_arr[..eq_len];
        let row = |b: usize| from.row_stride(src, pads, b / from.m, b % from.m, DARBOUX_ROW);
        let other = |b: usize| (row(b + 1), &eq[b + 1]);
        match eq.len() {
            2 => DarbouxPlan::fold_row(self.field, &mut dst[..DARBOUX_ROW], row(0), [other(0)]),
            _ => DarbouxPlan::fold_row(self.field, &mut dst[..DARBOUX_ROW], row(0), [other(0), other(1), other(2)]),
        }
    }
}

/// The rows of the table the tail folds: per segment, the first `live` of `m`, then, if there are
/// fewer, the padding row every later one equals, kept apart. Once a segment is down to one row, the segments'
/// rows are those of one segment.
#[derive(Clone, Copy)]
struct Rows {
    m: usize,
    live: usize,
    segments: usize,
}

impl Rows {
    fn len(&self) -> usize {
        self.segments * self.live
    }

    /// The layout once the next variable is bound: the group, the block's, then the segment's.
    fn next(&self) -> Self {
        match self.m {
            // The fold writes every segment's row, a padding one included.
            2 => Self {
                m: self.segments,
                live: self.segments,
                segments: 1,
            },
            m => Self {
                m: m / 2,
                live: self.live.div_ceil(2),
                ..*self
            },
        }
    }

    fn row<'t>(&self, table: &'t [u64], pads: &'t [u64], segment: usize, r: usize) -> &'t [u64] {
        self.row_stride(table, pads, segment, r, ROW)
    }

    /// Vacuous rounds: [`Self::row`] on a narrow table.
    fn row_n<'t>(&self, table: &'t [u64], pads: &'t [u64], segment: usize, r: usize) -> &'t [u64] {
        self.row_stride(table, pads, segment, r, ROWN)
    }

    #[inline(always)]
    fn row_stride<'t>(&self, table: &'t [u64], pads: &'t [u64], segment: usize, r: usize, stride: usize) -> &'t [u64] {
        if r < self.live {
            &table[(self.live * segment + r) * stride..][..stride]
        } else {
            &pads[segment * stride..][..stride]
        }
    }
}

/// A round of the sumcheck over bit positions, on small tables in the standard basis, entry `j`
/// holding `w, t0, t1, t2` there: the coefficients of `sum_j w (kappa t0 + (kappa + t1) t2)` in
/// the variable being bound.
/// lvm6 `par-layer`: pairs per task of a pooled local round.
const LOCAL_CHUNK: usize = 64;

// The last six products per pair enter only a sum. Keep the four
// coefficients in the unreduced basis until the end of the chunk.
fn local_round(tables: &[[F128; 4]], kappa: F128) -> [F128; 4] {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
    let (tables, partial) = {
        use primitives::field::x8::{F128x8 as Wide, Sum8};
        let mut h = [Sum8::ZERO; 4];
        let (chunks, rest) = tables.as_chunks::<16>();
        let k = Wide::splat(kappa);
        for rows in chunks {
            // Runs are adjacent pairs [w,t0,t1,t2] followed by their partners.
            let [w, x, y, z, w1, x1, y1, z1] = Wide::load_runs(rows.as_flattened().try_into().unwrap());
            let (dw, dx, dy, dz) = (w + w1, x + x1, y + y1, z + z1);
            let u = k + y;
            let a = k * x + u * z;
            let b = k * dx + u * dz + dy * z;
            let c = dy * dz;
            h[0] ^= w.mul_sum(a);
            h[1] ^= w.mul_sum(b) ^ dw.mul_sum(a);
            h[2] ^= w.mul_sum(c) ^ dw.mul_sum(b);
            h[3] ^= dw.mul_sum(c);
        }
        (rest, h.map(Sum8::reduce))
    };
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
    let partial = [F128::ZERO; 4];
    if tables.is_empty() {
        return partial;
    }
    let mut h = [F128Unreduced::ZERO; 4];
    for pair in tables.as_chunks::<2>().0 {
        let [w, x, y, z] = pair[0];
        let [w1, x1, y1, z1] = pair[1];
        let (dw, dx, dy, dz) = (w + w1, x + x1, y + y1, z + z1);
        let u = kappa + y;
        let a = (kappa.mul_unreduced(x) ^ u.mul_unreduced(z)).reduce();
        let b = (kappa.mul_unreduced(dx) ^ u.mul_unreduced(dz) ^ dy.mul_unreduced(z)).reduce();
        let c = dy * dz;
        h[0] ^= w.mul_unreduced(a);
        h[1] ^= w.mul_unreduced(b) ^ dw.mul_unreduced(a);
        h[2] ^= w.mul_unreduced(c) ^ dw.mul_unreduced(b);
        h[3] ^= dw.mul_unreduced(c);
    }
    std::array::from_fn(|i| partial[i] + h[i].reduce())
}

/// The table the rounds after the bit-level ones fold, and the half they fold it into: reused
/// from layer to layer (`pack-v15` P15-3 + `pack-v16-085a` Darboux scratch).
pub struct Scratch {
    table: Vec<u64>,
    /// Each segment's padding row.
    pads: Vec<u64>,
    polys: Vec<Element>,
    weights_split: Vec<u64>,
    constant: Vec<u64>,
    eq: Vec<F128>,
    t0: Vec<F128>,
    tables_a: Vec<[F128; 4]>,
    tables_b: Vec<[F128; 4]>,
    a4_slab: Vec<u64>,
    darboux_pads: Vec<u64>,
    a4_pads: Vec<u64>,
    darboux_plan: DarbouxPlan,
}

impl Scratch {
    pub fn new(shape: Shape) -> Self {
        let rows = 1usize << (shape.y_vars() - SKIP);
        // SAFETY: every pass writes the rows it reads.
        let table = unsafe { primitives::uninit_vec(rows * ROW + rows * ROW / 2) };
        let pads = vec![0u64; ROW << shape.seg_log()];
        let a4_slab = if darboux_chi_enabled() {
            // Allocate +8 `u64`s so `&mut a4_slab[pad..pad + a4_need]` is guaranteed 64-byte aligned
            // for direct `_mm512_stream_si512` stores in `DARBOUX-V2`.
            // SAFETY: Pass 0 writes every active row of `a4_slab` before `recover_t0` reads it.
            unsafe { primitives::uninit_vec(rows * A4_ROW + 8) }
        } else {
            Vec::new()
        };
        let darboux_pads = vec![0u64; DARBOUX_ROW << shape.seg_log()];
        let a4_pads = vec![0u64; A4_ROW << shape.seg_log()];
        Self {
            table,
            pads,
            polys: vec![[0u64; 2]; BITS],
            weights_split: vec![0u64; 2 * ROW],
            constant: vec![0u64; ROW],
            eq: Vec::with_capacity(rows),
            t0: vec![F128::ZERO; BITS],
            tables_a: Vec::with_capacity(BITS + 1),
            tables_b: Vec::with_capacity(BITS / 2 + 2),
            a4_slab,
            darboux_pads,
            a4_pads,
            darboux_plan: DarbouxPlan::new(),
        }
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        primitives::release::give(std::mem::take(&mut self.table));
        primitives::release::give(std::mem::take(&mut self.a4_slab));
    }
}

/// Prove one layer, as `crates/verifier`'s `keccak.rs` checks it: a claim on the states `step`
/// layers below the outputs becomes one on the states a layer further down.
pub fn prove_layer(
    ps: &mut ProverState,
    witness: &Witness,
    scratch: &mut Scratch,
    step: usize,
    claim: &Claim,
) -> Claim {
    prove_layer_with_darboux(ps, witness, scratch, step, claim, darboux_chi_enabled())
}

/// Check: `LVM6_KB_WIDE=1` keeps the vacuous rounds on the wide table (the same proof bytes).
fn kb_wide() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LVM6_KB_WIDE").is_ok_and(|v| v == "1"))
}

/// Vacuous rounds: [`prove_layer`] whose position rounds from `vacuous_from` on are vacuous (the tree's layer 0, from
/// [`NARROW_VACUOUS_FROM`]): the claim's weights vanish where such a position bit is 1, so the round sends a zero
/// message, draws its challenge as any round does and ignores it, and binds the bit to 0. With
/// `vacuous_from <= NARROW_VACUOUS_FROM` the table is built, passed and folded on row y = 0 only.
pub fn prove_layer_vac(
    ps: &mut ProverState,
    witness: &Witness,
    scratch: &mut Scratch,
    step: usize,
    claim: &Claim,
    vacuous_from: usize,
) -> Claim {
    prove_layer_inner(ps, witness, scratch, step, claim, darboux_chi_enabled(), vacuous_from)
}

/// Same as [`prove_layer`] with an explicit runtime toggle for Idea 085 Part A Darboux χ normal form.
pub fn prove_layer_with_darboux(
    ps: &mut ProverState,
    witness: &Witness,
    scratch: &mut Scratch,
    step: usize,
    claim: &Claim,
    use_darboux: bool,
) -> Claim {
    prove_layer_inner(ps, witness, scratch, step, claim, use_darboux, LOCAL_BITS)
}

fn prove_layer_inner(
    ps: &mut ProverState,
    witness: &Witness,
    scratch: &mut Scratch,
    step: usize,
    claim: &Claim,
    use_darboux: bool,
    vacuous_from: usize,
) -> Claim {
    // Vacuous rounds: narrow rows when only row y = 0 is read (no Darboux on that path).
    let narrow = vacuous_from <= NARROW_VACUOUS_FROM && !kb_wide();
    let use_darboux = use_darboux && !narrow;
    debug_assert!(!narrow || (0..BITS).all(|j| j < NARROW || claim.weights[j].is_zero()));
    let shape = witness.shape;
    let layer = Layer {
        witness,
        rounds: (0..shape.segments()).map(|segment| shape.round(segment, step)).collect(),
    };
    let per_pack = tracing::info_span!("Product").in_scope(|| layer.pack_products(claim));
    let pack_weights = eq_table(&claim.point[..SKIP + 1]);
    let product: [F128; PRODUCT_BITS] =
        std::array::from_fn(|c| (0..PACKS).map(|q| pack_weights[q] * per_pack[q][c]).sum());
    ps.add_scalars(&product);
    // `s`: the product polynomial has degree PRODUCT_BITS - 1.
    // Bad event, probability `2^-64`: `s` in `K` (which holds every proper subfield) has no power basis. A verifier
    // accepts any passing nonce, so the prover grinds on.
    let bits = fiat_shamir::grinding_bits(PRODUCT_BITS as u128 - 1);
    let s = ps.grind_sample(bits, |s| s.to_limbs()[1] != 0);
    let kappa = mu_at(s).iter().sum();
    let mut value = poly_eval(&product, s);
    let field = PowerField::new(s).expect("an `s` outside `K` has a power basis");

    // The packs of a group, from sums of bit-level products. A pack's own sum is its product
    // polynomial at `s`, over both groups of the block.
    let binary: [F128; GROUP] = std::array::from_fn(|q| {
        let half = claim.point[SKIP];
        (F128::ONE + half) * poly_eval(&per_pack[q], s) + half * poly_eval(&per_pack[GROUP + q], s)
    });
    // Skip still sees powers of the actual transcript point s. In the
    // table phase the byte maps can directly produce coefficients in a
    // sparse, fixed power basis at no extra cost per witness position.
    // This root of X^128 + X^7 + X^2 + X + 1 in the native tower field
    // was obtained by factoring the polynomial via binary trace splits.
    const T: F128 = F128::new(0x2ecf5bb745ec6a45, 0x08e3172783a23f37);
    let (table_field, round_eval) = if cfg!(all(target_arch = "x86_64", target_feature = "avx2")) {
        static SPARSE: std::sync::OnceLock<PowerField> = std::sync::OnceLock::new();
        static SPARSE_EVAL: std::sync::OnceLock<PolyEval> = std::sync::OnceLock::new();
        let f = SPARSE.get_or_init(|| {
            let f = PowerField::new(T).expect("degree 128");
            assert_eq!(f.split(&[0, 1])[1], [0x87, 0]);
            f
        });
        let ev = SPARSE_EVAL.get_or_init(|| PolyEval::new(T, 48));
        (f, RoundEval::Borrowed(ev))
    } else {
        (&field, RoundEval::Owned(PolyEval::new(s, 48)))
    };
    let w = &claim.weights;
    let same_field = std::ptr::eq(table_field, &field);
    let darboux_active = use_darboux && scratch.darboux_plan.prepare(table_field, w, kappa);
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "pclmulqdq"))]
    let plan = (!darboux_active
        && shape.n_blocks() >= 512
        && witness.written() == shape.n_blocks()
        && shape.segments().is_power_of_two()
        && witness.zero_blocks() == 0
        && !narrow)
        .then(|| crate::cycle::Plan::new(table_field, w, kappa))
        .flatten();
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "pclmulqdq"))]
    let use_cycle = plan.is_some();
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "pclmulqdq")))]
    let use_cycle = false;
    scratch.polys.resize(BITS, [0u64; 2]);
    if darboux_active || use_cycle {
        // Only the skip rounds read these weights. The table pass uses its own plan.
        parallel::chunks_mut_zip(&mut scratch.polys, &w[..BITS], 64, |_, dst, src| {
            for (out, xs) in dst.as_chunks_mut::<8>().0.iter_mut().zip(src.as_chunks::<8>().0) {
                *out = field.to_poly_8(xs);
            }
        });
    } else if narrow {
        // Vacuous rounds: the polys of every position (Skip reads them), the split weights and constants of row 0's at
        // width NARROW.
        scratch.weights_split.resize(2 * ROW, 0);
        scratch.constant.resize(ROW, 0);
        let p_ptr = parallel::SendPtr(scratch.polys.as_mut_ptr());
        parallel::for_each_chunk(BITS / 8, |lo_g, hi_g| {
            let p_ptr = &p_ptr;
            for g in lo_g..hi_g {
                let j0 = 8 * g;
                let w8: [F128; 8] = w[j0..j0 + 8].try_into().unwrap();
                let a8 = field.to_poly_8(&w8);
                for k in 0..8 {
                    // SAFETY: chunks partition `0..BITS` disjointly.
                    unsafe { *p_ptr.0.add(j0 + k) = a8[k] };
                }
            }
        });
        let (ws, c) = (&mut scratch.weights_split, &mut scratch.constant);
        for g in 0..NARROW / 8 {
            let j0 = 8 * g;
            let w8: [F128; 8] = w[j0..j0 + 8].try_into().unwrap();
            let b8 = table_field.to_poly_8(&w8);
            let kw8: [F128; 8] = std::array::from_fn(|k| kappa * (w[j0 + k] + w[along(j0 + k, 2)]));
            let c8 = table_field.to_poly_8(&kw8);
            for k in 0..8 {
                let j = j0 + k;
                let [s0, s1] = table_field.split(&b8[k]);
                ws[j] = s0[0];
                ws[NARROW + j] = s0[1];
                ws[2 * NARROW + j] = s1[0];
                ws[3 * NARROW + j] = s1[1];
                c[j] = c8[k][0];
                c[NARROW + j] = c8[k][1];
            }
        }
    } else {
        scratch.weights_split.resize(2 * ROW, 0);
        scratch.constant.resize(ROW, 0);
        let p_ptr = parallel::SendPtr(scratch.polys.as_mut_ptr());
        let ws_ptr = parallel::SendPtr(scratch.weights_split.as_mut_ptr());
        let c_ptr = parallel::SendPtr(scratch.constant.as_mut_ptr());
        parallel::for_each_chunk(BITS / 8, |lo_g, hi_g| {
            let (p_ptr, ws_ptr, c_ptr) = (&p_ptr, &ws_ptr, &c_ptr);
            for g in lo_g..hi_g {
                let j0 = 8 * g;
                let w8: [F128; 8] = w[j0..j0 + 8].try_into().unwrap();
                let a8 = field.to_poly_8(&w8);
                let b8 = if same_field { a8 } else { table_field.to_poly_8(&w8) };
                let kw8: [F128; 8] = std::array::from_fn(|k| kappa * (w[j0 + k] + w[along(j0 + k, 2)]));
                let c8 = table_field.to_poly_8(&kw8);
                for k in 0..8 {
                    let j = j0 + k;
                    let [s0, s1] = table_field.split(&b8[k]);
                    // SAFETY: chunks partition `0..BITS` disjointly (`BITS = 1600`, multiple of 8).
                    unsafe {
                        *p_ptr.0.add(j) = a8[k];
                        *ws_ptr.0.add(j) = s0[0];
                        *ws_ptr.0.add(BITS + j) = s0[1];
                        *ws_ptr.0.add(2 * BITS + j) = s1[0];
                        *ws_ptr.0.add(3 * BITS + j) = s1[1];
                        *c_ptr.0.add(j) = c8[k][0];
                        *c_ptr.0.add(BITS + j) = c8[k][1];
                    }
                }
            }
        });
    }
    let mut sums = tracing::info_span!("Skip").in_scope(|| layer.skip_sums(claim, &scratch.polys, &field, s, &binary));
    let mut point = Vec::with_capacity(claim.point.len());
    for i in 0..SKIP {
        let mut later_buf = [F128::ZERO; 1 << (SKIP - 1)];
        let later = &mut later_buf[..1 << (SKIP - 1 - i)];
        fill_eq_table(&claim.point[i + 1..SKIP], F128::ONE, later);
        let mut h = [F128::ZERO; 3];
        for (b, &eq) in later.iter().enumerate() {
            for (d, h) in h.iter_mut().enumerate() {
                *h += eq * sums[d + 3 * ternary(b)];
            }
        }
        let coeffs = [h[0], h[0] + h[1] + h[2], h[2]];
        let challenge = bind(ps, &coeffs, &mut value, &mut point);
        let c2c = challenge.square() + challenge;
        let n = sums.len() / 3;
        for j in 0..n {
            let (v0, v1, v2) = (sums[3 * j], sums[3 * j + 1], sums[3 * j + 2]);
            sums[j] = v0 + challenge * (v0 + v1) + c2c * v2;
        }
        sums.truncate(n);
    }

    // The groups, blocks and segments, on a table in the power basis. Each pass over it writes the rows after the
    // one or two variables bound since the last one, and sums the next round's values over them, or the next
    // two rounds'.
    let layout0 = Rows {
        m: 2 * shape.n_blocks(),
        live: 2 * witness.written(),
        segments: 1 << shape.seg_log(),
    };
    scratch.t0.resize(BITS, F128::ZERO);
    if darboux_active {
        let active_segments = layer.rounds.len();
        let a4_need = active_segments * layout0.live * A4_ROW;
        if scratch.a4_slab.len() < a4_need + 8 {
            scratch.a4_slab.resize(a4_need + 8, 0);
        }
        let a4_pad = scratch.a4_slab.as_ptr().align_offset(64);
        debug_assert!(a4_pad < 8);
        let round = RoundDarboux {
            field: table_field,
            eval: round_eval,
            plan: &scratch.darboux_plan,
        };
        let mut layout = layout0;
        let (mut src, mut dst) = scratch.table.split_at_mut(layout.m * layout.segments * DARBOUX_ROW);
        let darboux_pads = &mut scratch.darboux_pads;
        let a4_slab = &mut scratch.a4_slab[a4_pad..a4_pad + a4_need];
        let a4_pads = &mut scratch.a4_pads;
        let eq_buf = &mut scratch.eq;
        let (mut values, mut quad) = tracing::info_span!("Tables").in_scope(|| {
            layer.table_darboux(
                &round,
                &field,
                kappa,
                &point,
                &claim.point[SKIP + 1..],
                layout,
                src,
                darboux_pads,
                a4_slab,
                a4_pads,
                eq_buf,
            )
        });
        let tail = tracing::info_span!("Tail").entered();
        let mut bound = Vec::with_capacity(2);
        for i in SKIP..claim.point.len() {
            let coeffs = round_coefficients(values.0, values.1, value, claim.point[i]);
            let challenge = bind(ps, &coeffs, &mut value, &mut point);
            bound.push(challenge);
            if i + 1 == claim.point.len() {
                debug_assert!(quad.is_none());
                round.fold_final(src, layout, dst, darboux_pads, &bound);
                bound.clear();
                src = dst;
                break;
            }
            if let Some(quad) = quad.take() {
                values = quad.at(challenge);
                continue;
            }
            let later = claim.point.get(i + 2..).unwrap_or(&[]);
            (values, quad) = round.fold(src, layout, dst, darboux_pads, &bound, later, eq_buf);
            layout = bound.drain(..).fold(layout, |layout, _| layout.next());
            (src, dst) = (dst, src);
        }
        let final_darboux = &src[..DARBOUX_ROW];
        let eq_tail = fill_eq_into(eq_buf, &point[SKIP..]);
        round.plan.recover_t0(
            table_field,
            final_darboux,
            a4_slab,
            a4_pads,
            layout0.m,
            layout0.live,
            active_segments,
            eq_tail,
            &mut scratch.t0,
        );
        drop(tail);
    } else {
        let round = Round {
            field: table_field,
            eval: round_eval,
            weights: &scratch.weights_split,
            constant: &scratch.constant,
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "pclmulqdq"))]
            cycle: plan.as_ref(),
            narrow,
        };
        let mut layout = layout0;
        let (mut src, mut dst) = scratch.table.split_at_mut(layout.m * layout.segments * ROW);
        let pads = &mut scratch.pads;
        let eq_buf = &mut scratch.eq;
        let (mut values, mut quad) = tracing::info_span!("Tables").in_scope(|| {
            if narrow {
                layer.table_n(&round, &field, kappa, &point, &claim.point[SKIP + 1..], layout, src, pads, eq_buf)
            } else {
                layer.table(&round, &field, kappa, &point, &claim.point[SKIP + 1..], layout, src, pads, eq_buf)
            }
        });
        let tail = tracing::info_span!("Tail").entered();
        // The challenges bound since the table was last written.
        let mut bound = Vec::with_capacity(2);
        for i in SKIP..claim.point.len() {
            let coeffs = round_coefficients(values.0, values.1, value, claim.point[i]);
            let challenge = bind(ps, &coeffs, &mut value, &mut point);
            bound.push(challenge);
            if i + 1 == claim.point.len() {
                debug_assert!(quad.is_none());
                round.fold_final(src, layout, dst, pads, &bound);
                bound.clear();
                src = dst;
                break;
            }
            if let Some(quad) = quad.take() {
                // The next round's values are known: its variable is bound in the same pass.
                values = quad.at(challenge);
                continue;
            }
            let later = claim.point.get(i + 2..).unwrap_or(&[]);
            (values, quad) = round.fold(src, layout, dst, pads, &bound, later, eq_buf);
            layout = bound.drain(..).fold(layout, |layout, _| layout.next());
            (src, dst) = (dst, src);
        }
        // Vacuous rounds: on narrow rows, the positions of row 0 only.
        let positions = if narrow { NARROW } else { BITS };
        let table = &src[..2 * positions];
        drop(tail);

        // The bit positions, in the standard basis. The cube's entries past the positions are zero,
        // so the tables hold only the positions, and a zero where a round's last pair needs one.
        // lvm6 `par-layer` + `pack-v15` P15-3: reuse `scratch.t0` and ping-pong `tables_a`/`tables_b`.
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "pclmulqdq"))]
        let decoded = round.cycle.map(|plan| plan.decode(table_field, table));
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "pclmulqdq")))]
        let decoded: Option<Vec<F128>> = None;
        if let Some(d) = decoded {
            scratch.t0.copy_from_slice(&d);
        } else {
        parallel::chunks_mut(&mut scratch.t0[..positions], 64, |c, chunk| {
            let base = 64 * c;
            for (g, dst8) in chunk.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                let off = base + 8 * g;
                let elems: [[u64; 2]; 8] = std::array::from_fn(|k| get(table, positions, off + k));
                *dst8 = table_field.to_field_8(&elems);
            }
        });
        }
    }
    let t0 = &scratch.t0;
    scratch.tables_a.clear();
    // Vacuous rounds: narrow, the local rounds' sums are over row 0 alone: the other positions have zero weight and add
    // zero (sums in `E` are exact); row 0's chi neighbours stay in the row.
    let positions = if narrow { NARROW } else { BITS };
    scratch.tables_a.extend((0..positions).map(|j| [claim.weights[j], t0[j], t0[along(j, 1)], t0[along(j, 2)]]));
    let mut local = Vec::with_capacity(LOCAL_BITS);
    let (mut cur, mut nxt) = (&mut scratch.tables_a, &mut scratch.tables_b);
    for round in 0..LOCAL_BITS {
        if cur.len() % 2 == 1 {
            cur.push([F128::ZERO; 4]);
        }
        if round >= vacuous_from {
            // Vacuous rounds: a vacuous round (see `prove_layer_vac`).
            ps.add_round_poly(&[F128::ZERO; 4], false);
            let _ = ps.sample();
            local.push(F128::ZERO);
            let pairs = cur.as_chunks::<2>().0;
            nxt.clear();
            nxt.extend(pairs.iter().map(|pair| pair[0]));
            std::mem::swap(&mut cur, &mut nxt);
            continue;
        }
        // lvm6 `par-layer`: the first rounds' sums and folds on the pool, in chunks of `LOCAL_CHUNK` pairs (sums in
        // `E` are exact, so any order gives the same element)
        let par = cur.len() >= 4 * LOCAL_CHUNK;
        let coeffs = if par {
            let n = cur.len().div_ceil(2 * LOCAL_CHUNK);
            parallel::map_reduce(
                n,
                || [F128::ZERO; 4],
                |c| local_round(&cur[2 * LOCAL_CHUNK * c..(2 * LOCAL_CHUNK * (c + 1)).min(cur.len())], kappa),
                |a, b| std::array::from_fn(|k| a[k] + b[k]),
            )
        } else {
            local_round(cur, kappa)
        };
        ps.add_round_poly(&coeffs, false);
        let challenge = ps.sample();
        local.push(challenge);
        let pairs = cur.as_chunks::<2>().0;
        nxt.resize(pairs.len(), [F128::ZERO; 4]);
        if pack18_fold_enabled() {
            if par {
                parallel::chunks_mut(nxt, LOCAL_CHUNK, |c, chunk| {
                    let base = LOCAL_CHUNK * c;
                    fold_local_chunk(chunk, &pairs[base..base + chunk.len()], challenge);
                });
            } else {
                fold_local_chunk(nxt, pairs, challenge);
            }
        } else {
            let fold = |[lo, hi]: &[[F128; 4]; 2]| -> [F128; 4] { std::array::from_fn(|k| interp(lo[k], hi[k], challenge)) };
            if par {
                parallel::chunks_mut(nxt, LOCAL_CHUNK, |c, chunk| {
                    let base = LOCAL_CHUNK * c;
                    for (i, dst_el) in chunk.iter_mut().enumerate() {
                        *dst_el = fold(&pairs[base + i]);
                    }
                });
            } else {
                for (dst_el, pair) in nxt.iter_mut().zip(pairs) {
                    *dst_el = fold(pair);
                }
            }
        }
        std::mem::swap(&mut cur, &mut nxt);
    }
    let t = [1, 2, 3].map(|k| cur[0][k]);
    ps.add_scalars(&t);
    // `beta`: the next claim is quadratic in it.
    ps.grind(fiat_shamir::grinding_bits(2));
    let beta = ps.sample();
    Claim {
        value: t[0] + beta * (t[1] + beta * t[2]),
        mu: mu_at(s),
        point,
        weights: linear_transpose(&chi_weights(&eq_table(&local), beta)),
    }
}

/// Send a normalized round of the sumcheck over the packs and segments and bind its variable.
fn bind(ps: &mut ProverState, coeffs: &[F128; 3], value: &mut F128, point: &mut Vec<F128>) -> F128 {
    ps.add_round_poly(coeffs, true);
    let challenge = ps.sample();
    *value = poly_eval(coeffs, challenge);
    point.push(challenge);
    challenge
}

/// The coefficients of a round polynomial `h` from its values at `0` and infinity:
/// `(1 + r) h(0) + r h(1) = value` gives the value at one.
fn round_coefficients(zero: F128, infinity: F128, value: F128, r: F128) -> [F128; 3] {
    let (c0, c2) = (zero, infinity);
    // value = c0 + r (c1 + c2).
    let c1 = (value + c0) * r.inv() + c2;
    [c0, c1, c2]
}

#[cfg(test)]
mod tests {
    use primitives::test_rng::Rng;

    use super::*;

    /// The digit buckets' rows against summing the payloads bit by bit, on random weights and the
    /// nibble edges.
    #[test]
    fn rows_are_the_weighted_sums() {
        let mut rng = Rng::new(0xB0C);
        let mut weights: Vec<F128> = (0..BITS).map(|_| rng.ext()).collect();
        weights[0] = F128::new(u64::MAX, u64::MAX);
        weights[1] = F128::ZERO;
        weights[2] = F128::new(0x0F0F_0F0F_0F0F_0F0F, 0xF0F0_F0F0_F0F0_F0F0);
        let payloads: [Part; BITS] = std::array::from_fn(|_| Part(std::array::from_fn(|_| rng.next_u64())));
        let mut rows = [Part(std::array::from_fn(|_| rng.next_u64())); 128];
        Groups::new(&weights).add_rows(&payloads, &mut rows);
        for (r, row) in rows.iter().enumerate() {
            let mut want = Part::ZERO;
            for (weight, payload) in weights.iter().zip(&payloads) {
                if weight.to_limbs()[r / 64] >> (r % 64) & 1 == 1 {
                    want.add(payload);
                }
            }
            assert_eq!(row.0, want.0, "row {r}");
        }
    }
}

#[cfg(all(test, target_arch = "x86_64", target_feature = "avx2", target_feature = "gfni"))]
mod gfni_tests {
    use primitives::test_rng::Rng;

    use super::*;
    use crate::protocol::first_claim;
    use primitives::hash::STATE_LANES;

    /// The GFNI outer products give the digit buckets' sums, on dense, sparse and zero weights,
    /// with and without a padding block.
    #[test]
    fn gfni_pack_products_equal_the_buckets() {
        // 1100 instances: three blocks written, a padding block for the fourth.
        {
            let (n, depth, seed) = (1100, 12, 2);
            let mut rng = Rng::new(seed);
            let inputs: Vec<[u64; STATE_LANES]> = (0..n).map(|_| std::array::from_fn(|_| rng.next_u64())).collect();
            let shape = Shape::new(n, depth);
            let mut committed = vec![primitives::field::F64(0); 1 << shape.stack_log()];
            let witness = Witness::generate(shape, &inputs, &mut committed);
            assert!(witness.written() < shape.n_blocks(), "a padding block");
            for (step, mode) in [(0, "dense"), (depth - 1, "sparse"), (depth / 2, "lanes"), (1, "zero")] {
                let layer = Layer {
                    witness: &witness,
                    rounds: (0..shape.segments()).map(|m| shape.round(m, step)).collect(),
                };
                let mut claim = first_claim(shape, &rng.ext_vec(4), rng.ext_vec(shape.y_vars()), &rng.ext_vec(5));
                claim.weights = (0..BITS)
                    .map(|j| {
                        // Sparse: whole lane bytes and some single positions are zero. Lanes: only
                        // lanes 0..3 weigh, so rows with no active lane at all are skipped.
                        if mode == "zero"
                            || (mode == "sparse" && ((j / 8) % 3 == 1 || j % 7 == 0))
                            || (mode == "lanes" && j >= 4 * 64)
                        {
                            F128::ZERO
                        } else {
                            rng.ext()
                        }
                    })
                    .collect();
                assert!(
                    layer.pack_products_gfni(&claim) == layer.pack_products_buckets(&claim),
                    "n {n} depth {depth} step {step} {mode}"
                );
            }
        }
    }
}

#[cfg(test)]
mod pack_v7_prover_tests {
    use super::*;

    #[test]
    fn copy_u64_inline_matches_slice_copy() {
        for len in [0usize, 1, 7, 8, 9, 31, 32, 33, 64, ROW] {
            let src: Vec<u64> = (0..len)
                .map(|i| (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A_1234_5678)
                .collect();
            let mut dst = vec![0xFFFF_FFFF_FFFF_FFFFu64; len];
            copy_u64_inline(&mut dst, &src);
            assert_eq!(dst, src, "copy_u64_inline mismatch at len={len}");
        }
    }

    #[test]
    fn fold_local_chunk_matches_scalar_interp() {
        let mut rng = primitives::test_rng::Rng::new(0x093_B401);
        let challenge = rng.ext();
        for len in [0usize, 1, 2, 3, 4, 5, 15, 16, 17, 63, 64, 65, 255, 256, 257, 800] {
            let pairs: Vec<[[F128; 4]; 2]> = (0..len)
                .map(|_| {
                    [
                        std::array::from_fn(|_| rng.ext()),
                        std::array::from_fn(|_| rng.ext()),
                    ]
                })
                .collect();
            let want: Vec<[F128; 4]> = pairs
                .iter()
                .map(|[lo, hi]| std::array::from_fn(|k| interp(lo[k], hi[k], challenge)))
                .collect();
            let mut got = vec![[F128::ZERO; 4]; len];
            fold_local_chunk(&mut got, &pairs, challenge);
            assert_eq!(got, want, "fold_local_chunk mismatch at len={len}");
        }
    }
}
