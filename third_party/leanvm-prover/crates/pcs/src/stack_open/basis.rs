//! The opening's weight as terms, and the projection of lanes onto them.
//!
//! A claim's weight is a product over the bits of the stack index `y = l * 2^lane_vars + x`, each bit
//! carrying a [`Factor`]. Splitting `x` into a low part `x_lo` of `m = min(10, lane_vars)` bits and a
//! block index `h` gives
//!
//! ```text
//!     claim:  lambda * L(l) * gamma(h) * pi(x_lo)
//!     ring:   Phi(e(x) * s(l)),   e(x) = e_lo(x_lo) * e_hi(h)
//! ```
//!
//! `Phi` is F2-linear, so a ring claim is `sum_w bit_w(e(x)) * Phi(basis_w * s(l))`. The weight is then
//! `b(l, x) = sum_t A(l, t) * K_t(x)` over one term per claim and 128 per ring claim, and the table
//! `P(l, t) = sum_x lane(l, x) * K_t(x)` of a `K`-valued lane, the stack's or one derived from it, takes the lane's
//! place in level 0's fold rounds.

use std::cell::RefCell;
use std::mem::MaybeUninit;

use primitives::bit_fold::BitFold;
use primitives::bits::bit_transpose_64bytes_into;
use primitives::field::{Acc8, F64, F128, F128x8, Weights8, dot_base, dot_base4, dot_base8, msg_lone8_ext};

use super::{RingSwitchOpen, StackClaim};
use crate::ring_switch::{RingWeight, coordinate_basis};
use crate::tensor_algebra::{DEGREE_E, transpose_s_hat};
use crate::whir::InitialBasis;

// lvm6 (R5, PATCHES.md): FORMAT6 §6.5's claim list as terms (several rings, lane terms); additive.
pub(crate) mod six;

/// Bits of a block's low part.
pub(super) const LOW_VARS: usize = 10;
/// Packing width: the bit rows of a block of words.
const ROWS: usize = 64;

/// Inline 4x-unrolled 64-byte ZMM zeroing for `F128` slices.
/// Under `LVM6_PACK21_MASKED_MEM=1` (default), uses branchless AVX-512F masked tail eliminating
/// all `vzeroupper; callq memset@GOTPCREL` sites in `Terms::project_rows_with_opts`.
#[inline(always)]
fn zero_f128_inline(dst: &mut [F128]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    {
        if primitives::simd::use_pack21_masked_mem() {
            primitives::simd::zero_f128_masked(dst);
            return;
        }
        use core::arch::x86_64::{__m512i, _mm512_setzero_si512, _mm512_storeu_si512};
        const {
            assert!(core::mem::size_of::<F128>() == 16);
        }
        // SAFETY: `F128` is `#[repr(C)] (u64, u64)` where all-bits-zero is `F128::ZERO`,
        // `dst` is valid for `dst.len()` elements, and `avx512f` is enabled at compile time.
        unsafe {
            let z = _mm512_setzero_si512();
            let mut p = dst.as_mut_ptr();
            let mut n = dst.len();
            while n >= 16 {
                let zp = p.cast::<__m512i>();
                _mm512_storeu_si512(zp, z);
                _mm512_storeu_si512(zp.add(1), z);
                _mm512_storeu_si512(zp.add(2), z);
                _mm512_storeu_si512(zp.add(3), z);
                core::arch::asm!("", options(nostack, preserves_flags));
                p = p.add(16);
                n -= 16;
            }
            while n >= 4 {
                _mm512_storeu_si512(p.cast::<__m512i>(), z);
                core::arch::asm!("", options(nostack, preserves_flags));
                p = p.add(4);
                n -= 4;
            }
            while n > 0 {
                p.write(F128::ZERO);
                p = p.add(1);
                n -= 1;
            }
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
    {
        dst.fill(F128::ZERO);
    }
}

/// Resize `v` to `len` and zero every element in-place without `vzeroupper; callq memset`.
#[inline(always)]
fn resize_zero_f128(v: &mut Vec<F128>, len: usize) {
    if v.capacity() < len {
        v.reserve(len - v.len());
    }
    // SAFETY: `F128` is POD (`#[repr(C)] (u64, u64)`), `capacity >= len`, and `zero_f128_inline`
    // writes every element `0..len` before returning.
    unsafe { v.set_len(len) };
    zero_f128_inline(v);
}

/// Inline 4x-unrolled 64-byte ZMM copy for equal-length `F128` slices.
/// Under `LVM6_PACK21_MASKED_MEM=1` (default), uses branchless AVX-512F masked tail.
#[inline(always)]
fn copy_f128_inline(dst: &mut [F128], src: &[F128]) {
    assert_eq!(dst.len(), src.len());
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    {
        if primitives::simd::use_pack21_masked_mem() {
            primitives::simd::copy_f128_masked(dst, src);
            return;
        }
        use core::arch::x86_64::{__m512i, _mm512_loadu_si512, _mm512_storeu_si512};
        const {
            assert!(core::mem::size_of::<F128>() == 16);
        }
        // SAFETY: `dst` and `src` are disjoint valid slices of equal length of 16-byte POD `F128`,
        // and `avx512f` is enabled at compile time.
        unsafe {
            let mut d = dst.as_mut_ptr();
            let mut s = src.as_ptr();
            let mut n = dst.len();
            while n >= 16 {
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
                d = d.add(16);
                s = s.add(16);
                n -= 16;
            }
            while n >= 4 {
                let v = _mm512_loadu_si512(s.cast::<__m512i>());
                _mm512_storeu_si512(d.cast::<__m512i>(), v);
                core::arch::asm!("", options(nostack, preserves_flags));
                d = d.add(4);
                s = s.add(4);
                n -= 4;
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

/// Inline AVX-512F write of `src` into uninitialized `MaybeUninit<F128>` slots.
/// Under `LVM6_PACK21_MASKED_MEM=1` (default), uses branchless AVX-512F masked tail.
#[inline(always)]
fn write_f128_uninit_inline(dst: &mut [MaybeUninit<F128>], src: &[F128]) {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    {
        if primitives::simd::use_pack21_masked_mem() {
            primitives::simd::write_f128_uninit_masked(dst, src);
            return;
        }
        use core::arch::x86_64::{__m512i, _mm512_loadu_si512, _mm512_storeu_si512};
        const {
            assert!(core::mem::size_of::<F128>() == 16);
            assert!(core::mem::size_of::<MaybeUninit<F128>>() == 16);
        }
        // SAFETY: `dst` and `src` are disjoint valid buffers of `dst.len()` 16-byte POD elements,
        // written strictly through raw pointers without forming `&F128` to uninitialized memory.
        unsafe {
            let mut d = dst.as_mut_ptr().cast::<F128>();
            let mut s = src.as_ptr();
            let mut n = src.len();
            while n >= 4 {
                let v = _mm512_loadu_si512(s.cast::<__m512i>());
                _mm512_storeu_si512(d.cast::<__m512i>(), v);
                core::arch::asm!("", options(nostack, preserves_flags));
                d = d.add(4);
                s = s.add(4);
                n -= 4;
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
        for (d, &s) in dst.iter_mut().zip(src) {
            d.write(s);
        }
    }
}

/// What a weight does to one bit of the stack index.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Factor {
    /// The bit must take this value.
    Fixed(bool),
    /// `eq(p, bit)`.
    Eq(F128),
}

/// Appends `prod_i factors[i](bit i of x)` for every `x` to `out`.
fn extend_table(out: &mut Vec<F128>, factors: &[Factor]) {
    let start = out.len();
    out.reserve(1 << factors.len());
    out.push(F128::ONE);
    for &factor in factors {
        let len = out.len() - start;
        out.resize(start + 2 * len, F128::ZERO);
        for i in start..start + len {
            let v = out[i];
            match factor {
                Factor::Eq(p) => {
                    let high = v * p;
                    out[i + len] = high;
                    out[i] = v + high;
                }
                Factor::Fixed(true) => {
                    out[i + len] = v;
                    out[i] = F128::ZERO;
                }
                Factor::Fixed(false) => {}
            }
        }
    }
}

/// E1: [`extend_table`] into `out` (`2^|factors|` entries), without allocating: the same values.
fn fill_table(out: &mut [F128], factors: &[Factor]) {
    assert_eq!(out.len(), 1 << factors.len());
    out[0] = F128::ONE;
    let mut len = 1;
    for &factor in factors {
        let (lo, hi) = out[..2 * len].split_at_mut(len);
        match factor {
            Factor::Eq(p) => {
                for (v, h) in lo.iter_mut().zip(hi) {
                    let high = *v * p;
                    *h = high;
                    *v += high;
                }
            }
            Factor::Fixed(true) => {
                for (v, h) in lo.iter_mut().zip(hi) {
                    *h = *v;
                    *v = F128::ZERO;
                }
            }
            Factor::Fixed(false) => hi.fill(F128::ZERO),
        }
        len *= 2;
    }
}

/// E1: [`point_factors`] into `out` (`bits` entries).
fn point_factors_into(point: &[F128], offset: usize, out: &mut [Factor]) {
    for (b, o) in out.iter_mut().enumerate() {
        *o = match point.get(b) {
            Some(&p) => Factor::Eq(p),
            None => Factor::Fixed((offset >> b) & 1 == 1),
        };
    }
}

/// E1: a cheap hasher for factor lists (multiply-rotate over their words), for the point claims' key maps.
#[derive(Default)]
struct FactorHasher(u64);

impl FactorHasher {
    #[inline]
    fn add(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

impl std::hash::Hasher for FactorHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for c in bytes.chunks(8) {
            let mut b = [0u8; 8];
            b[..c.len()].copy_from_slice(c);
            self.add(u64::from_le_bytes(b));
        }
    }
    fn write_u8(&mut self, v: u8) {
        self.add(u64::from(v));
    }
    fn write_u64(&mut self, v: u64) {
        self.add(v);
    }
    fn write_usize(&mut self, v: usize) {
        self.add(v as u64);
    }
    fn write_isize(&mut self, v: isize) {
        self.add(v as u64);
    }
}

/// `prod_i factors[i](bit i of x)` for every `x`.
fn table(factors: &[Factor]) -> Vec<F128> {
    let mut out = Vec::new();
    extend_table(&mut out, factors);
    out
}

/// The factors on the low `bits` bits of the stack index of a claim at `point`, placed at `offset`.
fn point_factors(point: &[F128], offset: usize, bits: usize) -> Vec<Factor> {
    (0..bits)
        .map(|b| match point.get(b) {
            Some(&p) => Factor::Eq(p),
            None => Factor::Fixed((offset >> b) & 1 == 1),
        })
        .collect()
}

/// The claims that share one low factor list `pi`, and `pi`'s form.
struct Pattern {
    factors: Vec<Factor>,
    claims: Vec<usize>,
    low: Low,
    /// Block-active bitmap where some claim of the pattern is nonzero (`n_blocks.div_ceil(64)` words).
    active_bm: Vec<u64>,
    /// Tight `[first, end)` range of active blocks (empty if none) for O(1) sweep skipping.
    active_range: std::ops::Range<usize>,
}

/// Tight `[first, end)` range of set bits in a 64-bit word slice (empty `0..0` if all zero).
#[inline]
fn bitmap_range(words: &[u64]) -> (usize, usize) {
    let mut first = None;
    let mut end = 0usize;
    for (w, &bits) in words.iter().enumerate() {
        if bits != 0 {
            if first.is_none() {
                first = Some((w << 6) + bits.trailing_zeros() as usize);
            }
            end = (w << 6) + (64 - bits.leading_zeros() as usize);
        }
    }
    (first.unwrap_or(0), end)
}

/// Tight `[first, end)` range of set bits across split inline (`[0..256)`) and overflow (`[256..)`) words.
#[inline]
fn bitmap_range_split(inline: &[u64; 4], extra: &[u64], bm_words: usize) -> (usize, usize) {
    let inline_n = bm_words.min(4);
    if extra.is_empty() {
        bitmap_range(&inline[..inline_n])
    } else {
        let (f0, e0) = bitmap_range(inline);
        let (f1, e1) = bitmap_range(extra);
        if e1 == 0 {
            (f0, e0)
        } else if e0 == 0 {
            (256 + f1, 256 + e1)
        } else {
            (f0, 256 + e1)
        }
    }
}

#[inline(always)]
fn bits_word(inline: &[u64; 4], extra: &[u64], w: usize) -> u64 {
    if w < 4 { inline[w] } else { extra[w - 4] }
}

/// True iff at least one bit in `blk_lo..blk_hi` is set in `(inline, extra)` with tight `range`.
#[inline(always)]
fn bits_any_active_in(
    inline: &[u64; 4],
    extra: &[u64],
    range: &std::ops::Range<usize>,
    blk_lo: usize,
    blk_hi: usize,
) -> bool {
    if blk_lo >= blk_hi || blk_hi <= range.start || blk_lo >= range.end {
        return false;
    }
    let w0 = blk_lo >> 6;
    let w1 = (blk_hi - 1) >> 6;
    if w0 == w1 {
        let len = blk_hi - blk_lo;
        let mask = if len == 64 {
            u64::MAX
        } else {
            ((1u64 << len) - 1) << (blk_lo & 63)
        };
        (bits_word(inline, extra, w0) & mask) != 0
    } else {
        let m0 = u64::MAX << (blk_lo & 63);
        if (bits_word(inline, extra, w0) & m0) != 0 {
            return true;
        }
        for w in (w0 + 1)..w1 {
            if bits_word(inline, extra, w) != 0 {
                return true;
            }
        }
        let m1 = u64::MAX >> (63 - ((blk_hi - 1) & 63));
        (bits_word(inline, extra, w1) & m1) != 0
    }
}

/// Hoisted toggle (`LVM6_BASIS_LIVE_BITMAP=1|0`, default `1`) for per-`(lane, slot)` live block-active
/// bitmaps, live-only `Projection::finish`, and thread-local `PROJ_SCRATCH` reuse.
#[inline]
fn use_live_bitmap() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| std::env::var_os("LVM6_BASIS_LIVE_BITMAP").is_none_or(|v| v != "0"))
}

/// Hoisted toggle (`LVM6_SWEEP_SKIP=1|0`, default `1`) for per-sweep live-support gating in
/// `whir_lanes.rs` (skipping `folded.block`, `mul_x_block`, `split_f128_limbs`, and `feed` on
/// sweeps where all live claims and rings on a slot vanish).
#[inline]
fn use_sweep_skip() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| std::env::var_os("LVM6_SWEEP_SKIP").is_none_or(|v| v != "0"))
}

/// Hoisted toggle (`LVM6_PACK11_BASIS=1|0`, default `1`) eliminating `2,816 B` of per-sweep /
/// per-ring-block stack zeroing (`need_h`, `writes`, `results`, `folded`) and inner bounds checks
/// inside [`Projection::sweep`].
#[inline]
fn use_pack11_basis() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| std::env::var_os("LVM6_PACK11_BASIS").is_none_or(|v| v != "0"))
}

/// The table of `pi`: in vectors of eight for the lift, packed for the dot against a block.
struct Low {
    table: Vec<F128x8>,
    packed: Vec<Weights8>,
}

impl Low {
    fn new(factors: &[Factor]) -> Self {
        let table = table(factors);
        let packed = table.as_chunks::<8>().0.iter().map(Weights8::new).collect();
        let table = table.as_chunks::<8>().0.iter().map(F128x8::from_array).collect();
        Low { table, packed }
    }

    /// `sum_x block[x] * pi(x)`.
    fn dot(&self, block: &[F64]) -> F128 {
        dot_base(&self.packed, block).reduce()
    }

    /// Four simultaneous `sum_x blocks[j][x] * pi(x)`, sharing one weight-table scan.
    fn dot4(&self, blocks: [&[F64]; 4]) -> [F128; 4] {
        dot_base4(&self.packed, blocks).map(|u| u.reduce())
    }

    /// Eight simultaneous `sum_x blocks[j][x] * pi(x)`, sharing one weight-table scan.
    fn dot8(&self, blocks: [&[F64]; 8]) -> [F128; 8] {
        dot_base8(&self.packed, blocks).map(|u| u.reduce())
    }
}

/// Adds each ring's pending fold of an ended run of equal blocks into its `sigma`, weighted by the run's mass.
fn flush(fold_valid: &mut [bool], fold_bufs: &[[F128; ROWS]], masses: &mut [F128], sigmas: &mut [F128]) {
    for (((valid, folded), mass), sigma) in fold_valid
        .iter_mut()
        .zip(fold_bufs)
        .zip(masses)
        .zip(sigmas.as_chunks_mut::<ROWS>().0)
    {
        if *valid {
            *valid = false;
            if !mass.is_zero() {
                let m = F128x8::splat(*mass);
                for (s, v) in sigma.as_chunks_mut::<8>().0.iter_mut().zip(folded.as_chunks::<8>().0) {
                    *s = (F128x8::from_array(s) + F128x8::from_array(v) * m).to_array();
                }
            }
        }
        *mass = F128::ZERO;
    }
}

/// For each block of `2^LOW_VARS` words of `stack`, whether it equals the block before it.
fn equal_blocks(stack: &[F64]) -> Vec<bool> {
    let blocks = primitives::cast_slice::<F64, u64>(stack)
        .as_chunks::<{ 1 << LOW_VARS }>()
        .0;
    parallel::map_collect(blocks.len(), |b| b > 0 && blocks[b] == blocks[b - 1])
}

/// A ring claim's block structure and where its terms sit.
struct Ring {
    /// Folds a bit row of a block against `e_lo`.
    fold: BitFold,
    /// `e_hi(h)` for every block.
    e_hi: Vec<F128>,
    point: Vec<F128>,
    /// Where `e` starts inside a lane block.
    x_offset: usize,
    /// The first of its 128 terms.
    first: usize,
    /// Precomputed block-active bitmap where `e_hi[h] != 0` (inline for `n_blocks <= 256`).
    active_bits: [u64; 4],
    /// Overflow bitmap words for `n_blocks > 256`.
    active_extra: Vec<u64>,
}

impl Ring {
    pub(super) fn new(
        fold: BitFold,
        e_hi: Vec<F128>,
        point: Vec<F128>,
        x_offset: usize,
        first: usize,
    ) -> Self {
        let bm_words = e_hi.len().div_ceil(64);
        let mut active_bits = [0u64; 4];
        let mut active_extra = if bm_words > 4 { vec![0u64; bm_words - 4] } else { Vec::new() };
        for (h, &v) in e_hi.iter().enumerate() {
            if v != F128::ZERO {
                let w = h >> 6;
                let bit = 1u64 << (h & 63);
                if w < 4 {
                    active_bits[w] |= bit;
                } else {
                    active_extra[w - 4] |= bit;
                }
            }
        }
        Self {
            fold,
            e_hi,
            point,
            x_offset,
            first,
            active_bits,
            active_extra,
        }
    }
}

/// The factored terms of the opening's weight.
pub(crate) struct Terms {
    /// Bits of a lane block.
    lane_vars: usize,
    /// Bits of a block's low part.
    low_vars: usize,
    /// Number of 64-bit bitmap words per claim (`n_blocks.div_ceil(64)`).
    bm_words: usize,
    /// `gamma(h)` of every claim, `1 << (lane_vars - low_vars)` blocks each.
    gamma: Vec<F128>,
    /// Per-claim block-active bitmap (`n_claims * bm_words` words; bit `h` set iff `gamma(c)[h] != 0`).
    claim_active: Vec<u64>,
    /// The blocks a claim's `gamma` is nonzero on, widened to whole vectors.
    ranges: Vec<std::ops::Range<usize>>,
    patterns: Vec<Pattern>,
    rings: Vec<Ring>,
    /// Tags the stack's blocks of `2^low_vars` words that equal their predecessor, or is empty.
    repeats: Vec<bool>,
}

/// Hoisted ABBA toggle (`LVM6_PACK20_POOL=1|0`, default `0`) for Pack v20 (`079B P14-2`): flat-slab output in `project_rows_with_opts`.
#[inline]
fn pack20_pool_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LVM6_PACK20_POOL")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    })
}

impl Terms {
    /// The claims' terms, the first ones; the ring claims' follow.
    pub(crate) fn n_claims(&self) -> usize {
        self.ranges.len()
    }

    /// `gamma(h)` of claim `c` for every block.
    fn gamma(&self, c: usize) -> &[F128] {
        let n_blocks = 1 << (self.lane_vars - self.low_vars);
        &self.gamma[c * n_blocks..][..n_blocks]
    }

    pub(crate) fn n_terms(&self) -> usize {
        self.n_claims() + DEGREE_E * self.rings.len()
    }

    /// Locate the exact unscaled rank-one row factor, after any grouping of
    /// claims sharing the same point within a lane. The slot factors stay in A.
    pub(crate) fn point_column(&self, point: &[F128]) -> usize {
        assert!(point.len() >= self.lane_vars);
        let (lo, hi) = point[..self.lane_vars].split_at(self.low_vars);
        let factors: Vec<_> = lo.iter().copied().map(Factor::Eq).collect();
        let gamma = primitives::multilinear::eq_table_serial(hi);
        self.patterns
            .iter()
            .filter(|p| p.factors == factors)
            .flat_map(|p| p.claims.iter().copied())
            .find(|&c| self.gamma(c) == gamma.as_slice())
            .expect("matching point term")
    }

    /// For a ring covering whole lanes its within-lane point determines
    /// every coordinate projection, independently of the batching map.
    pub(crate) fn ring_column(&self, point: &[F128]) -> usize {
        assert!(point.len() >= self.lane_vars);
        self.rings
            .iter()
            .find(|r| r.point == point && r.x_offset == 0)
            .expect("matching ring term")
            .first
    }

    /// Populate per-claim nonzero ranges, per-claim block bitmaps, and pattern active bitmaps/ranges.
    fn finalize_claims(&mut self) {
        let n_blocks = 1usize << (self.lane_vars - self.low_vars);
        let bm_words = n_blocks.div_ceil(64);
        self.bm_words = bm_words;
        let n_claims = self.gamma.len() / n_blocks;
        self.ranges.clear();
        self.ranges.reserve(n_claims);
        self.claim_active.clear();
        self.claim_active.resize(n_claims * bm_words, 0u64);
        for (c, gamma) in self.gamma.chunks_exact(n_blocks).enumerate() {
            let nonzero = |h: &usize| gamma[*h] != F128::ZERO;
            let first = (0..n_blocks).find(nonzero).unwrap_or(0);
            let end = (0..n_blocks).rfind(nonzero).map_or(0, |h| h + 1);
            self.ranges.push(first / 8 * 8..end.next_multiple_of(8).min(n_blocks));
            let bm = &mut self.claim_active[c * bm_words..(c + 1) * bm_words];
            for (h, &g) in gamma.iter().enumerate() {
                if g != F128::ZERO {
                    bm[h >> 6] |= 1u64 << (h & 63);
                }
            }
        }
        for pattern in &mut self.patterns {
            let mut pat_bm = vec![0u64; bm_words];
            for &c in &pattern.claims {
                let bm = &self.claim_active[c * bm_words..(c + 1) * bm_words];
                for (dst, &src) in pat_bm.iter_mut().zip(bm) {
                    *dst |= src;
                }
            }
            let (first, end) = bitmap_range(&pat_bm);
            pattern.active_range = first..end;
            pattern.active_bm = pat_bm;
        }
    }

    /// Populate `dst` with the patterns and rings some term `live` marks needs, reusing its buffers.
    fn fill_live(&self, live: &[bool], use_bitmap: bool, dst: &mut Live) {
        dst.n_patterns = 0;
        dst.rings.clear();
        dst.active_bits = [0u64; 4];
        dst.active_extra.clear();
        let bm_words = self.bm_words;
        let extra_words = bm_words.saturating_sub(4);
        let inline_n = bm_words.min(4);
        if extra_words > 0 {
            dst.active_extra.resize(extra_words, 0u64);
        }
        for (pat_idx, pattern) in self.patterns.iter().enumerate() {
            if !pattern.claims.iter().any(|&c| live[c]) {
                continue;
            }
            let slot_idx = dst.n_patterns;
            if slot_idx == dst.patterns.len() {
                dst.patterns.push(LivePattern::default());
            }
            let lp = &mut dst.patterns[slot_idx];
            lp.pat_idx = pat_idx;
            lp.claims.clear();
            lp.active_bits = [0u64; 4];
            lp.active_extra.clear();
            if extra_words > 0 {
                lp.active_extra.resize(extra_words, 0u64);
            }
            if use_bitmap {
                for &c in &pattern.claims {
                    if live[c] {
                        lp.claims.push(c);
                        let bm = &self.claim_active[c * bm_words..(c + 1) * bm_words];
                        for w in 0..inline_n {
                            lp.active_bits[w] |= bm[w];
                        }
                        for w in 4..bm_words {
                            lp.active_extra[w - 4] |= bm[w];
                        }
                    }
                }
                let (first, end) = bitmap_range_split(&lp.active_bits, &lp.active_extra, bm_words);
                lp.active_range = first..end;
            } else {
                lp.claims.extend_from_slice(&pattern.claims);
                for w in 0..inline_n {
                    lp.active_bits[w] = pattern.active_bm[w];
                }
                for w in 4..bm_words {
                    lp.active_extra[w - 4] = pattern.active_bm[w];
                }
                lp.active_range = pattern.active_range.clone();
            }
            for w in 0..inline_n {
                dst.active_bits[w] |= lp.active_bits[w];
            }
            for w in 0..extra_words {
                dst.active_extra[w] |= lp.active_extra[w];
            }
            dst.n_patterns += 1;
        }
        for (r_idx, ring) in self.rings.iter().enumerate() {
            if live[ring.first..ring.first + DEGREE_E].contains(&true) {
                debug_assert_eq!(ring.e_hi.len().div_ceil(64), bm_words);
                dst.rings.push(r_idx);
                for w in 0..inline_n {
                    dst.active_bits[w] |= ring.active_bits[w];
                }
                for w in 0..extra_words {
                    dst.active_extra[w] |= ring.active_extra[w];
                }
            }
        }
        let (first, end) = bitmap_range_split(&dst.active_bits, &dst.active_extra, bm_words);
        dst.active_range = first..end;
    }

    /// Default per-sweep live-support skip setting from `LVM6_SWEEP_SKIP` (hoisted once per process).
    #[inline]
    pub(crate) fn default_sweep_skip() -> bool {
        use_sweep_skip()
    }

    /// Projections of `n_lanes` lanes, `slots` rows of [`Self::n_terms`] each, for the terms `live(lane, slot)` marks, a
    /// range of blocks per task: `task(lane, blocks, ctx)` queries `ctx.any_active(slot, lo, hi)` per sweep and hands
    /// `ctx.feed(slot, start, words, repeats)` active sweeps in increasing block order per slot, [`SWEEP`] blocks or
    /// more at a time. A slot that projects no term ignores its words; gaps between fed sweeps automatically flush
    /// pending repeat state inside [`Projection::feed`].
    ///
    /// A repeat tag says a block equals the block fed before it to its slot, and means nothing on the slot's first
    /// block or on the first block after a skipped sweep. Tags may be empty.
    #[allow(dead_code)]
    pub(crate) fn project_rows<'m>(
        &self,
        n_lanes: usize,
        slots: usize,
        live: impl Fn(usize, usize) -> &'m [bool] + Sync,
        task: impl Fn(usize, std::ops::Range<usize>, &mut FeedCtx<'_>) + Sync,
    ) -> Vec<F128> {
        self.project_rows_with(n_lanes, slots, use_live_bitmap(), use_sweep_skip(), live, task)
    }

    /// Same as [`Self::project_rows`] with an explicit hoisted `sweep_skip` flag (avoiding repeated env lookups
    /// across fold rounds and enabling deterministic `sweep_skip = true` vs `false` ABBA/unit testing).
    pub(crate) fn project_rows_sweep<'m>(
        &self,
        n_lanes: usize,
        slots: usize,
        sweep_skip: bool,
        live: impl Fn(usize, usize) -> &'m [bool] + Sync,
        task: impl Fn(usize, std::ops::Range<usize>, &mut FeedCtx<'_>) + Sync,
    ) -> Vec<F128> {
        self.project_rows_with(n_lanes, slots, use_live_bitmap(), sweep_skip, live, task)
    }

    fn project_rows_with<'m>(
        &self,
        n_lanes: usize,
        slots: usize,
        use_bitmap: bool,
        sweep_skip: bool,
        live: impl Fn(usize, usize) -> &'m [bool] + Sync,
        task: impl Fn(usize, std::ops::Range<usize>, &mut FeedCtx<'_>) + Sync,
    ) -> Vec<F128> {
        self.project_rows_with_opts(
            n_lanes,
            slots,
            use_bitmap,
            sweep_skip,
            use_pack11_basis(),
            live,
            task,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn project_rows_with_opts<'m>(
        &self,
        n_lanes: usize,
        slots: usize,
        use_bitmap: bool,
        sweep_skip: bool,
        pack11_basis: bool,
        live: impl Fn(usize, usize) -> &'m [bool] + Sync,
        task: impl Fn(usize, std::ops::Range<usize>, &mut FeedCtx<'_>) + Sync,
    ) -> Vec<F128> {
        let n_terms = self.n_terms();
        let n_blocks = 1usize << (self.lane_vars - self.low_vars);
        // Enough tasks to balance the pool, each at least one sweep of blocks where the lane allows.
        let threads = parallel::num_threads();
        let want = (8 * threads).div_ceil(n_lanes.max(1));
        let mut per = (n_blocks / want.next_power_of_two()).max(SWEEP.min(n_blocks));
        // T4 (hunt 35's C512): with few lanes (the last fold rounds, the final node's batch stage) a sweep a task leaves
        // threads idle: cut each lane into ranges of at least `MIN_RANGE` blocks until there are two tasks a thread.
        // Rows are sums over disjoint block ranges (XOR), so the result does not depend on the cut.
        if n_lanes * n_blocks.div_ceil(per) < 2 * threads {
            let want = (2 * threads).div_ceil(n_lanes.max(1));
            per = (n_blocks / want.next_power_of_two()).max(MIN_RANGE.min(n_blocks));
        }
        let n_ranges = n_blocks.div_ceil(per);
        let total = n_lanes * slots * n_terms;
        if pack20_pool_enabled() {
            let mut rows = Vec::with_capacity(total);
            resize_zero_f128(&mut rows, total);
            let parts = parallel::map_collect(n_lanes * n_ranges, |t| {
                let (lane, k) = (t / n_ranges, t % n_ranges);
                let blocks = k * per..((k + 1) * per).min(n_blocks);
                let run = |sc: &mut ProjScratch| {
                    if sc.slots.len() < slots {
                        sc.slots.resize_with(slots, SlotState::default);
                    }
                    for slot in 0..slots {
                        let st = &mut sc.slots[slot];
                        self.fill_live(live(lane, slot), use_bitmap, &mut st.live);
                        st.active = false;
                    }
                    let mut ctx = FeedCtx {
                        terms: self,
                        slots: &mut sc.slots[..slots],
                        blocks: blocks.clone(),
                        sweep_skip,
                        pack11_basis,
                    };
                    task(lane, blocks, &mut ctx);
                    let active_n = sc.slots[..slots].iter().filter(|st| st.active).count();
                    if active_n == 0 {
                        return (Vec::new(), Vec::new());
                    }
                    let mut slot_ids = Vec::with_capacity(active_n);
                    let mut flat = Vec::with_capacity(active_n * n_terms);
                    resize_zero_f128(&mut flat, active_n * n_terms);
                    let mut idx = 0usize;
                    for (slot, st) in sc.slots[..slots].iter_mut().enumerate() {
                        if st.active {
                            slot_ids.push(slot);
                            st.proj
                                .finish(self, &st.live, &mut flat[idx * n_terms..(idx + 1) * n_terms]);
                            idx += 1;
                        }
                    }
                    (slot_ids, flat)
                };
                if use_bitmap {
                    PROJ_SCRATCH.with_borrow_mut(run)
                } else {
                    let mut fresh = ProjScratch::default();
                    run(&mut fresh)
                }
            });
            for (t, (slot_ids, flat)) in parts.iter().enumerate() {
                let lane_base = (t / n_ranges) * slots * n_terms;
                for (idx, &slot) in slot_ids.iter().enumerate() {
                    let row = &flat[idx * n_terms..(idx + 1) * n_terms];
                    let dst = &mut rows[lane_base + slot * n_terms..][..n_terms];
                    dst.iter_mut().zip(row).for_each(|(r, &p)| *r += p);
                }
            }
            return rows;
        }
        let parts = parallel::map_collect(n_lanes * n_ranges, |t| {
            let (lane, k) = (t / n_ranges, t % n_ranges);
            let blocks = k * per..((k + 1) * per).min(n_blocks);
            let run = |sc: &mut ProjScratch| {
                if sc.slots.len() < slots {
                    sc.slots.resize_with(slots, SlotState::default);
                }
                for slot in 0..slots {
                    let st = &mut sc.slots[slot];
                    self.fill_live(live(lane, slot), use_bitmap, &mut st.live);
                    st.active = false;
                }
                let mut ctx = FeedCtx {
                    terms: self,
                    slots: &mut sc.slots[..slots],
                    blocks: blocks.clone(),
                    sweep_skip,
                    pack11_basis,
                };
                task(lane, blocks, &mut ctx);
                let mut out: Vec<(usize, Vec<F128>)> = Vec::with_capacity(slots);
                for (slot, st) in sc.slots[..slots].iter_mut().enumerate() {
                    if st.active {
                        let mut row = Vec::with_capacity(n_terms);
                        resize_zero_f128(&mut row, n_terms);
                        st.proj.finish(self, &st.live, &mut row);
                        out.push((slot, row));
                    }
                }
                out
            };
            if use_bitmap {
                PROJ_SCRATCH.with_borrow_mut(run)
            } else {
                let mut fresh = ProjScratch::default();
                run(&mut fresh)
            }
        });
        // E1: each lane's rows are zeroed and summed from its ranges' parts on the pool (was: a serial zero fill of all
        // rows before the tasks and a serial sum after them). Sums in `E` are exact (XOR), so the rows are the same.
        let mut rows: Vec<F128> = Vec::with_capacity(total);
        if total == 0 {
            return rows;
        }
        // SAFETY: `F128` is POD; every lane's chunk is zeroed below before it is read.
        unsafe { rows.set_len(total) };
        parallel::chunks_mut(&mut rows, slots * n_terms, |lane, dst| {
            zero_f128_inline(dst);
            for part in &parts[lane * n_ranges..(lane + 1) * n_ranges] {
                for (slot, row) in part {
                    let d = &mut dst[slot * n_terms..][..n_terms];
                    d.iter_mut().zip(row).for_each(|(r, &p)| *r += p);
                }
            }
        });
        rows
    }

    /// The repeat tags of the blocks `blocks` of lane `l`.
    pub(crate) fn lane_repeats(&self, l: usize, blocks: std::ops::Range<usize>) -> &[bool] {
        let n_blocks = 1usize << (self.lane_vars - self.low_vars);
        self.repeats
            .get(l * n_blocks + blocks.start..l * n_blocks + blocks.end)
            .unwrap_or(&[])
    }

    /// Bits of a block of the projection.
    pub(crate) fn low_vars(&self) -> usize {
        self.low_vars
    }

    /// Bits of a lane block.
    pub(crate) fn lane_vars(&self) -> usize {
        self.lane_vars
    }

    /// The weight over one lane block after level 0's rounds, rebuilt from the term table's last row `a`.
    ///
    /// `b[h * 2^m + x] = sum_claims A[c] * gamma_c(h) * pi_c(x) + sum_rings Phi'(e(x))`, where
    /// `Phi'` weighs the ring's coordinates by its 128 terms of `a`.
    ///
    /// The setup is each pattern's weight on each block, `sum_c a[c] * gamma_c(h)` over its claims, and the
    /// ring weights. A block is built at a time, and the dense patterns share one reduction per vector.
    pub(crate) fn lift(&self, a: &[F128]) -> Vec<F128> {
        let block = 1usize << self.low_vars;
        let rings: Vec<_> = self
            .rings
            .iter()
            .filter_map(|ring| {
                let vars = ring.point.len().min(self.lane_vars);
                let weights = a[ring.first..]
                    .first_chunk::<DEGREE_E>()
                    .expect("a ring claim has one term per coordinate");
                if weights.iter().all(|w| w.is_zero()) {
                    return None;
                }
                let weight = RingWeight::new(*weights, ring.point[..vars].to_vec()).fold();
                Some((weight, ring.x_offset, 1usize << vars))
            })
            .collect();
        // Most structural claims cover only a subset of the stack lanes. Select their
        // nonzero coefficients before lifting this particular lane's block weights.
        let patterns: Vec<_> = self
            .patterns
            .iter()
            .filter_map(|pattern| {
                let claims: Vec<_> = pattern
                    .claims
                    .iter()
                    .filter_map(|&c| {
                        let weight = a[c];
                        (!weight.is_zero()).then(|| (weight, self.gamma(c)))
                    })
                    .collect();
                (!claims.is_empty()).then_some((&pattern.low.table, claims))
            })
            .collect();
        let pack29_lift = {
            static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *ON.get_or_init(|| std::env::var_os("LVM6_PACK29_LIFT").is_none_or(|v| v != "0"))
        };
        // SAFETY: each output entry receives a low-pattern sum (zero if none)
        // before any ring contribution is added to it.
        unsafe {
            primitives::filled_vec(1 << self.lane_vars, |b| {
                if pack29_lift {
                    parallel::chunks_mut(b, block, |h, out| {
                        let mut live_buf: [(&[F128x8], F128x8); 16] = [(&[], F128x8::splat(F128::ZERO)); 16];
                        let mut n_live = 0usize;
                        let mut overflow: Vec<(&[F128x8], F128x8)> = Vec::new();
                        for (table, claims) in &patterns {
                            let weight: F128 = claims.iter().map(|(w, gamma)| *w * gamma[h]).sum();
                            if !weight.is_zero() {
                                let entry = (table.as_slice(), F128x8::splat(weight));
                                if n_live < 16 {
                                    live_buf[n_live] = entry;
                                    n_live += 1;
                                } else {
                                    if overflow.is_empty() {
                                        overflow.extend_from_slice(&live_buf);
                                    }
                                    overflow.push(entry);
                                }
                            }
                        }
                        let live = if overflow.is_empty() { &live_buf[..n_live] } else { &overflow };
                        let chunks = out.as_chunks_mut::<8>().0;
                        match live {
                            [] => zero_f128_inline(out),
                            [(t0, w0)] => {
                                let (t0, w0) = (*t0, *w0);
                                for (k, o) in chunks.iter_mut().enumerate() {
                                    t0[k].mul_unreduced(w0).reduce_lanes().store_into(o);
                                }
                            }
                            [(t0, w0), (t1, w1)] => {
                                let (t0, w0, t1, w1) = (*t0, *w0, *t1, *w1);
                                for (k, o) in chunks.iter_mut().enumerate() {
                                    (t0[k].mul_unreduced(w0) ^ t1[k].mul_unreduced(w1))
                                        .reduce_lanes()
                                        .store_into(o);
                                }
                            }
                            [first, rest @ ..] => {
                                let (t0, w0) = *first;
                                for (k, o) in chunks.iter_mut().enumerate() {
                                    let mut acc = t0[k].mul_unreduced(w0);
                                    for &(t, w) in rest {
                                        acc ^= t[k].mul_unreduced(w);
                                    }
                                    acc.reduce_lanes().store_into(o);
                                }
                            }
                        }
                        for (weight, offset, len) in &rings {
                            let lo = (h * block).max(*offset);
                            let hi = ((h + 1) * block).min(offset + len);
                            if lo < hi {
                                weight.add_chunk(lo - offset, &mut out[lo - h * block..hi - h * block]);
                            }
                        }
                    });
                } else {
                    parallel::chunks_mut(b, block, |h, out| {
                        let live: Vec<_> = patterns
                            .iter()
                            .filter_map(|(table, claims)| {
                                let weight: F128 = claims.iter().map(|(w, gamma)| *w * gamma[h]).sum();
                                (!weight.is_zero()).then(|| (table.as_slice(), F128x8::splat(weight)))
                            })
                            .collect();
                        for (k, o) in out.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                            let products = live.iter().map(|(table, w)| table[k].mul_unreduced(*w));
                            *o = products
                                .reduce(|acc, p| acc ^ p)
                                .map_or([F128::ZERO; 8], |acc| acc.reduce_lanes().to_array());
                        }
                        for (weight, offset, len) in &rings {
                            let lo = (h * block).max(*offset);
                            let hi = ((h + 1) * block).min(offset + len);
                            if lo < hi {
                                weight.add_chunk(lo - offset, &mut out[lo - h * block..hi - h * block]);
                            }
                        }
                    });
                }
            })
        }
    }
}

/// Blocks a projection sweeps at a time, one pass per table, so a pattern's packed weights or a ring's fold matrices
/// stay in L1 across the sweep while its words stay in L2.
pub(crate) const SWEEP: usize = 32;
/// T4: the least block range of a projection task when the lanes are too few for a sweep a task.
pub(crate) const MIN_RANGE: usize = 4;

/// One live pattern for a specific `(lane, slot)` projection, holding only its live claims and their
/// OR-ed block-active bitmap so inactive sweeps and dead claims are skipped.
#[derive(Default)]
struct LivePattern {
    pat_idx: usize,
    claims: Vec<usize>,
    /// Inline block-active bitmap covering blocks `0..256` (all P17S, Shape B, and small test lanes).
    active_bits: [u64; 4],
    /// Overflow bitmap words for `n_blocks > 256` (e.g. P18).
    active_extra: Vec<u64>,
    active_range: std::ops::Range<usize>,
}

impl LivePattern {
    #[inline(always)]
    fn is_active(&self, h: usize) -> bool {
        (bits_word(&self.active_bits, &self.active_extra, h >> 6) >> (h & 63)) & 1 != 0
    }

    /// True iff at least one block in `blk_lo..blk_hi` is active.
    #[inline(always)]
    pub(crate) fn any_active_in(&self, blk_lo: usize, blk_hi: usize) -> bool {
        bits_any_active_in(&self.active_bits, &self.active_extra, &self.active_range, blk_lo, blk_hi)
    }
}

/// The patterns and rings a projection computes (`'static` indices so buffers stay cached in `PROJ_SCRATCH`),
/// together with their combined OR-ed block-active bitmap for O(1) per-sweep live-support gating.
#[derive(Default)]
struct Live {
    patterns: Vec<LivePattern>,
    n_patterns: usize,
    rings: Vec<usize>,
    active_bits: [u64; 4],
    active_extra: Vec<u64>,
    active_range: std::ops::Range<usize>,
}

impl Live {
    #[inline(always)]
    fn patterns(&self) -> &[LivePattern] {
        &self.patterns[..self.n_patterns]
    }

    #[inline(always)]
    fn is_empty(&self) -> bool {
        self.n_patterns == 0 && self.rings.is_empty()
    }

    /// O(1) bitmask test: true iff any live pattern or live ring has nonzero weight in `blk_lo..blk_hi`.
    #[inline(always)]
    fn any_active_in(&self, blk_lo: usize, blk_hi: usize) -> bool {
        bits_any_active_in(&self.active_bits, &self.active_extra, &self.active_range, blk_lo, blk_hi)
    }
}

/// Per-task handle passed to [`Terms::project_rows`] / [`Terms::project_rows_sweep`] closures, combining
/// O(1) per-sweep live-support queries with direct (non-virtual) slot feeding.
pub(crate) struct FeedCtx<'a> {
    terms: &'a Terms,
    slots: &'a mut [SlotState],
    blocks: std::ops::Range<usize>,
    sweep_skip: bool,
    pack11_basis: bool,
}

impl FeedCtx<'_> {
    /// True iff `slot` has any live claim or ring with nonzero weight in `blk_lo..blk_hi`.
    /// When `sweep_skip` is `false` (`LVM6_SWEEP_SKIP=0`), returns `true` so callers execute the
    /// exact unskipped baseline path for paired ABBA comparison.
    #[inline(always)]
    pub(crate) fn any_active(&self, slot: usize, blk_lo: usize, blk_hi: usize) -> bool {
        if !self.sweep_skip {
            return true;
        }
        self.slots[slot].live.any_active_in(blk_lo, blk_hi)
    }

    /// True iff `slot` has any live claim or ring anywhere in this task's lane (independent of `sweep_skip`).
    #[inline(always)]
    pub(crate) fn is_slot_live(&self, slot: usize) -> bool {
        !self.slots[slot].live.is_empty()
    }

    /// Feed `words` (starting at block `start`) and their repeat tags into `slot`'s projection.
    #[inline(always)]
    pub(crate) fn feed(&mut self, slot: usize, start: usize, words: &[F64], repeats: &[bool]) {
        let st = &mut self.slots[slot];
        if st.live.is_empty() {
            return;
        }
        if !st.active {
            st.proj.reset(&st.live, self.blocks.clone());
            st.active = true;
        }
        st.proj.feed(self.terms, &st.live, start, words, repeats, self.pack11_basis);
    }
}

/// `P(l, .)` of one lane over a range of its blocks, fed the blocks in order.
///
/// A run of equal blocks shares its dots and its folds, a fold weighted by the run's `e_hi` mass, so its words are
/// read once per run.
#[derive(Default)]
struct Projection {
    blocks: std::ops::Range<usize>,
    /// Next contiguous block index expected by [`Self::feed`]; a gap (`start != next_block`) flushes
    /// cached repeat state so skipping dead sweeps stays sound even when `repeats[0]` is `true`.
    next_block: usize,
    /// Each pattern's dot with every block of the range.
    q: Vec<F128>,
    sigmas: Vec<F128>,
    dots: Vec<Option<F128>>,
    /// Per-ring validity flags for [`Self::fold_bufs`] (avoids per-block 1 KiB stack zeroing/copies).
    fold_valid: Vec<bool>,
    /// Reusable per-ring fold output buffers cached in thread-local `PROJ_SCRATCH`.
    fold_bufs: Vec<[F128; ROWS]>,
    masses: Vec<F128>,
}

#[derive(Default)]
struct SlotState {
    live: Live,
    proj: Projection,
    active: bool,
}

#[derive(Default)]
struct ProjScratch {
    slots: Vec<SlotState>,
}

thread_local! {
    static PROJ_SCRATCH: RefCell<ProjScratch> = RefCell::new(ProjScratch::default());
}

impl Projection {
    fn reset(&mut self, live: &Live, blocks: std::ops::Range<usize>) {
        let np = live.patterns().len();
        let nr = live.rings.len();
        resize_zero_f128(&mut self.q, blocks.len() * np);
        resize_zero_f128(&mut self.sigmas, ROWS * nr);
        self.dots.clear();
        self.dots.resize(np, None);
        self.fold_valid.clear();
        self.fold_valid.resize(nr, false);
        if self.fold_bufs.len() < nr {
            self.fold_bufs.resize(nr, [F128::ZERO; ROWS]);
        }
        resize_zero_f128(&mut self.masses, nr);
        self.next_block = blocks.start;
        self.blocks = blocks;
    }

    /// Feeds `words`, which start at block `start` of the lane, with their repeat tags.
    fn feed(
        &mut self,
        terms: &Terms,
        live: &Live,
        start: usize,
        words: &[F64],
        repeats: &[bool],
        pack11_basis: bool,
    ) {
        debug_assert!(start >= self.next_block, "sweeps must be fed in increasing block order");
        if start != self.next_block {
            for dot in &mut self.dots {
                *dot = None;
            }
            flush(&mut self.fold_valid, &self.fold_bufs, &mut self.masses, &mut self.sigmas);
        }
        let n_blocks = words.len() >> terms.low_vars;
        self.next_block = start + n_blocks;
        if pack11_basis {
            match terms.low_vars {
                6 => self.sweep_fast::<8>(terms, live, start, words, repeats),
                7 => self.sweep_fast::<16>(terms, live, start, words, repeats),
                8 => self.sweep_fast::<32>(terms, live, start, words, repeats),
                9 => self.sweep_fast::<64>(terms, live, start, words, repeats),
                _ => self.sweep_fast::<128>(terms, live, start, words, repeats),
            }
        } else {
            match terms.low_vars {
                6 => self.sweep_baseline::<8>(terms, live, start, words, repeats),
                7 => self.sweep_baseline::<16>(terms, live, start, words, repeats),
                8 => self.sweep_baseline::<32>(terms, live, start, words, repeats),
                9 => self.sweep_baseline::<64>(terms, live, start, words, repeats),
                _ => self.sweep_baseline::<128>(terms, live, start, words, repeats),
            }
        }
    }

    /// Pack-v11 zero-init-free sweep (`MaybeUninit` `need_h`/`writes`/`results`, direct `fold_bufs`,
    /// and hoisted assertions eliminating inner bounds checks).
    /// `#[inline(never)]` (`079B P14-2`) prevents all 5 const-generic `CHUNKS` instantiations from
    /// merging into `Projection::feed`'s 10.9 KiB / 2,494-spill frame.
    #[inline(never)]
    fn sweep_fast<const CHUNKS: usize>(
        &mut self,
        terms: &Terms,
        live: &Live,
        start: usize,
        words: &[F64],
        repeats: &[bool],
    ) {
        let low = terms.low_vars;
        let block_len = 1usize << low;
        assert_eq!(block_len, 8 * CHUNKS);
        let n_blocks = words.len() >> low;
        assert!(self.blocks.start <= start && start + n_blocks <= self.blocks.end);
        assert!(words.len() >= (n_blocks << low));
        let range = self.blocks.len();
        let np = live.patterns().len();
        assert!(self.q.len() >= np * range);
        assert!(self.dots.len() >= np);
        let nr = live.rings.len();
        assert!(self.fold_valid.len() >= nr && self.fold_bufs.len() >= nr && self.masses.len() >= nr);
        for &r_idx in &live.rings {
            assert!(terms.rings[r_idx].e_hi.len() >= start + n_blocks);
        }
        let repeat = |h: usize| repeats.get(h) == Some(&true);
        let base = start - self.blocks.start;
        let mut cols = [MaybeUninit::<[u8; ROWS]>::uninit(); CHUNKS];
        for first in (0..n_blocks).step_by(SWEEP) {
            let blocks = first..(first + SWEEP).min(n_blocks);
            let blk_lo = start + blocks.start;
            let blk_hi = start + blocks.end;
            let any_non_repeat = (blocks.start..blocks.end).any(|h| !repeat(h));
            for (p, (lp, dot)) in live.patterns().iter().zip(&mut self.dots).enumerate() {
                if !lp.any_active_in(blk_lo, blk_hi) {
                    if any_non_repeat {
                        *dot = None;
                    }
                    continue;
                }
                let pattern = &terms.patterns[lp.pat_idx];
                let mut need_h = [MaybeUninit::<usize>::uninit(); SWEEP];
                let mut n_need = 0usize;
                let mut writes = [MaybeUninit::<(usize, Result<usize, F128>)>::uninit(); SWEEP];
                let mut n_writes = 0usize;
                let mut cur: Option<Result<usize, F128>> = dot.map(Err);
                for h in blocks.clone() {
                    if !repeat(h) {
                        cur = None;
                    }
                    if lp.is_active(start + h) {
                        let src = *cur.get_or_insert_with(|| {
                            let idx = n_need;
                            // SAFETY: `blocks.len() <= SWEEP`, so `idx < SWEEP`.
                            unsafe { need_h.get_unchecked_mut(idx).write(h) };
                            n_need = idx + 1;
                            Ok(idx)
                        });
                        // SAFETY: `blocks.len() <= SWEEP`, so `n_writes < SWEEP`.
                        unsafe { writes.get_unchecked_mut(n_writes).write((h, src)) };
                        n_writes += 1;
                    }
                }
                if n_writes == 0 {
                    *dot = cur.map(|src| match src {
                        Err(v) => v,
                        Ok(_) => unreachable!(),
                    });
                    continue;
                }
                let mut results = [MaybeUninit::<F128>::uninit(); SWEEP];
                let mut i = 0usize;
                // SAFETY:
                // - `need_h[0..n_need]` are initialized with block indices `< n_blocks`, so
                //   `(h << low) + block_len <= (n_blocks << low) <= words.len()`.
                // - `results[0..n_need]` are initialized completely before any read below.
                // - `writes[0..n_writes]` are initialized with `h < n_blocks` (`base + h < range`)
                //   and any `Ok(idx)` has `idx < n_need`.
                // - `p < np` and `self.q.len() >= np * range`.
                unsafe {
                    let block_at = |idx: usize| -> &[F64] {
                        let h = need_h.get_unchecked(idx).assume_init();
                        words.get_unchecked((h << low)..(h << low) + block_len)
                    };
                    while i + 8 <= n_need {
                        let r = pattern.low.dot8([
                            block_at(i),
                            block_at(i + 1),
                            block_at(i + 2),
                            block_at(i + 3),
                            block_at(i + 4),
                            block_at(i + 5),
                            block_at(i + 6),
                            block_at(i + 7),
                        ]);
                        write_f128_uninit_inline(results.get_unchecked_mut(i..i + 8), &r);
                        i += 8;
                    }
                    while i + 4 <= n_need {
                        let r = pattern.low.dot4([
                            block_at(i),
                            block_at(i + 1),
                            block_at(i + 2),
                            block_at(i + 3),
                        ]);
                        write_f128_uninit_inline(results.get_unchecked_mut(i..i + 4), &r);
                        i += 4;
                    }
                    while i < n_need {
                        results.get_unchecked_mut(i).write(pattern.low.dot(block_at(i)));
                        i += 1;
                    }
                    let q_row = self.q.get_unchecked_mut(p * range..(p + 1) * range);
                    for w in 0..n_writes {
                        let (h, src) = writes.get_unchecked(w).assume_init();
                        *q_row.get_unchecked_mut(base + h) = match src {
                            Ok(idx) => results.get_unchecked(idx).assume_init(),
                            Err(v) => v,
                        };
                    }
                    *dot = cur.map(|src| match src {
                        Ok(idx) => results.get_unchecked(idx).assume_init(),
                        Err(v) => v,
                    });
                }
            }
            if live.rings.is_empty() {
                continue;
            }
            for h in blocks {
                if !repeat(h) {
                    flush(&mut self.fold_valid, &self.fold_bufs, &mut self.masses, &mut self.sigmas);
                }
                let mut transposed = false;
                for (((&r_idx, valid), fold_buf), mass) in live
                    .rings
                    .iter()
                    .zip(&mut self.fold_valid)
                    .zip(&mut self.fold_bufs)
                    .zip(&mut self.masses)
                {
                    let ring = &terms.rings[r_idx];
                    // SAFETY: `ring.e_hi.len() >= start + n_blocks > start + h` was asserted above.
                    let e_hi = unsafe { *ring.e_hi.get_unchecked(start + h) };
                    if e_hi == F128::ZERO {
                        continue;
                    }
                    *mass += e_hi;
                    if !*valid {
                        if !transposed {
                            // SAFETY: `h < n_blocks` and `(h << low) + block_len <= words.len()`.
                            let blk = unsafe { words.get_unchecked((h << low)..(h << low) + block_len) };
                            for (col, group) in cols.iter_mut().zip(blk.as_chunks::<8>().0) {
                                bit_transpose_64bytes_into(&primitives::cast_slice::<F64, [u8; 64]>(group)[0], col);
                            }
                            transposed = true;
                        }
                        // SAFETY: `assert_eq!(block_len, 8 * CHUNKS)` ensures `blk.as_chunks::<8>().0`
                        // has length `CHUNKS`, so every element of `cols` is initialized once `transposed` is true.
                        ring.fold.fold_columns(
                            unsafe { &*cols.as_ptr().cast::<[[u8; ROWS]; CHUNKS]>() },
                            fold_buf,
                        );
                        *valid = true;
                    }
                }
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn sweep_baseline<const CHUNKS: usize>(
        &mut self,
        terms: &Terms,
        live: &Live,
        start: usize,
        words: &[F64],
        repeats: &[bool],
    ) {
        let low = terms.low_vars;
        assert_eq!(1 << low, 8 * CHUNKS);
        let n_blocks = words.len() >> low;
        debug_assert!(self.blocks.start <= start && start + n_blocks <= self.blocks.end);
        let block = |h: usize| &words[h << low..][..1 << low];
        let repeat = |h: usize| repeats.get(h) == Some(&true);
        let range = self.blocks.len();
        let base = start - self.blocks.start;
        let mut cols = [MaybeUninit::<[u8; ROWS]>::uninit(); CHUNKS];
        for first in (0..n_blocks).step_by(SWEEP) {
            let blocks = first..(first + SWEEP).min(n_blocks);
            let blk_lo = start + blocks.start;
            let blk_hi = start + blocks.end;
            let any_non_repeat = (blocks.start..blocks.end).any(|h| !repeat(h));
            for (p, (lp, dot)) in live.patterns().iter().zip(&mut self.dots).enumerate() {
                if !lp.any_active_in(blk_lo, blk_hi) {
                    if any_non_repeat {
                        *dot = None;
                    }
                    continue;
                }
                let pattern = &terms.patterns[lp.pat_idx];
                let mut need_h = [0usize; SWEEP];
                let mut n_need = 0usize;
                let mut writes = [(0usize, Err(F128::ZERO)); SWEEP];
                let mut n_writes = 0usize;
                let mut cur: Option<Result<usize, F128>> = dot.map(Err);
                for h in blocks.clone() {
                    if !repeat(h) {
                        cur = None;
                    }
                    if lp.is_active(start + h) {
                        let src = *cur.get_or_insert_with(|| {
                            let idx = n_need;
                            need_h[idx] = h;
                            n_need += 1;
                            Ok(idx)
                        });
                        writes[n_writes] = (h, src);
                        n_writes += 1;
                    }
                }
                if n_writes == 0 {
                    *dot = cur.map(|src| match src {
                        Err(v) => v,
                        Ok(_) => unreachable!(),
                    });
                    continue;
                }
                let mut results = [F128::ZERO; SWEEP];
                let mut i = 0;
                while i + 8 <= n_need {
                    let r = pattern.low.dot8([
                        block(need_h[i]),
                        block(need_h[i + 1]),
                        block(need_h[i + 2]),
                        block(need_h[i + 3]),
                        block(need_h[i + 4]),
                        block(need_h[i + 5]),
                        block(need_h[i + 6]),
                        block(need_h[i + 7]),
                    ]);
                    copy_f128_inline(&mut results[i..i + 8], &r);
                    i += 8;
                }
                while i + 4 <= n_need {
                    let r = pattern.low.dot4([
                        block(need_h[i]),
                        block(need_h[i + 1]),
                        block(need_h[i + 2]),
                        block(need_h[i + 3]),
                    ]);
                    copy_f128_inline(&mut results[i..i + 4], &r);
                    i += 4;
                }
                while i < n_need {
                    results[i] = pattern.low.dot(block(need_h[i]));
                    i += 1;
                }
                let q_row = &mut self.q[p * range..][..range];
                for &(h, src) in &writes[..n_writes] {
                    q_row[base + h] = match src {
                        Ok(idx) => results[idx],
                        Err(v) => v,
                    };
                }
                *dot = cur.map(|src| match src {
                    Ok(idx) => results[idx],
                    Err(v) => v,
                });
            }
            if live.rings.is_empty() {
                continue;
            }
            for h in blocks {
                if !repeat(h) {
                    flush(&mut self.fold_valid, &self.fold_bufs, &mut self.masses, &mut self.sigmas);
                }
                let mut transposed = false;
                for (((&r_idx, valid), fold_buf), mass) in live
                    .rings
                    .iter()
                    .zip(&mut self.fold_valid)
                    .zip(&mut self.fold_bufs)
                    .zip(&mut self.masses)
                {
                    let ring = &terms.rings[r_idx];
                    let e_hi = ring.e_hi[start + h];
                    if e_hi == F128::ZERO {
                        continue;
                    }
                    *mass += e_hi;
                    if !*valid {
                        if !transposed {
                            for (col, group) in cols.iter_mut().zip(block(h).as_chunks::<8>().0) {
                                bit_transpose_64bytes_into(&primitives::cast_slice::<F64, [u8; 64]>(group)[0], col);
                            }
                            transposed = true;
                        }
                        let mut folded = [F128::ZERO; ROWS];
                        // SAFETY: `assert_eq!(1 << low, 8 * CHUNKS)` ensures `block(h).as_chunks::<8>().0`
                        // has length `CHUNKS`, so every element of `cols` is initialized once `transposed` is true.
                        ring.fold
                            .fold_columns(unsafe { &*cols.as_ptr().cast::<[[u8; ROWS]; CHUNKS]>() }, &mut folded);
                        *fold_buf = folded;
                        *valid = true;
                    }
                }
            }
        }
    }

    /// Adds the projection to `row`.
    fn finish(&mut self, terms: &Terms, live: &Live, row: &mut [F128]) {
        flush(&mut self.fold_valid, &self.fold_bufs, &mut self.masses, &mut self.sigmas);
        // `P(l, c) = sum_h gamma_c(h) * Q(h)` over the live claim's blocks.
        let mine = &self.blocks;
        for (lp, q) in live.patterns().iter().zip(self.q.chunks_exact(mine.len())) {
            for &c in &lp.claims {
                let range = terms.ranges[c].start.max(mine.start)..terms.ranges[c].end.min(mine.end);
                if range.is_empty() {
                    continue;
                }
                let gamma = &terms.gamma(c)[range.clone()];
                let q = &q[range.start - mine.start..range.end - mine.start];
                let ((g8, g_r), (q8, q_r)) = (gamma.as_chunks::<8>(), q.as_chunks::<8>());
                let sum = g8.iter().zip(q8).fold(Acc8::ZERO, |mut acc, (g, q)| {
                    acc ^= msg_lone8_ext(g, q);
                    acc
                });
                row[c] += g_r.iter().zip(q_r).fold(sum.reduce(), |sum, (&g, &q)| sum + g * q);
            }
        }
        for (&r_idx, sigma) in live.rings.iter().zip(self.sigmas.as_chunks::<ROWS>().0.iter()) {
            let ring = &terms.rings[r_idx];
            for (slot, k) in row[ring.first..].iter_mut().zip(transpose_s_hat(sigma)) {
                *slot += F128::from(k);
            }
        }
    }
}

/// The opening's weight as terms: its table `A`, a row for each of the `2^(log_n - lane_vars)` lanes, and the terms,
/// which project lanes onto them and lift a row of `A`.
///
/// `stack` is the committed lanes, `lane_vars` must be at least 6, and every claim must lie inside `2^log_n` words.
pub(super) fn initial_basis(
    stack: &[F64],
    log_n: usize,
    lane_vars: usize,
    claims: &[StackClaim],
    lambdas: &[F128],
    ring: &RingSwitchOpen,
    rings: &[RingWeight],
) -> InitialBasis {
    assert_eq!(claims.len(), lambdas.len());
    assert_eq!(rings.len(), ring.claims.len());
    assert!(
        lane_vars >= ROWS.ilog2() as usize,
        "a lane block holds at least one row of bits"
    );
    let block = 1usize << lane_vars;
    assert!(stack.len().is_multiple_of(block), "the stack is whole lane blocks");
    let (low_vars, lane_bits, bits) = (lane_vars.min(LOW_VARS), log_n - lane_vars, log_n);
    let n_lanes = 1usize << lane_bits;

    // Claim terms: A(l, c) = lambda_c * L_c(l), and the pattern each claim's low factors fall in.
    let mut terms = Terms {
        lane_vars,
        low_vars,
        bm_words: 0,
        gamma: Vec::new(),
        claim_active: Vec::new(),
        ranges: Vec::new(),
        patterns: Vec::new(),
        rings: Vec::new(),
        // Padding repeats blocks, which the stack's projection skips.
        repeats: if low_vars == LOW_VARS {
            tracing::info_span!("Repeats").in_scope(|| equal_blocks(stack))
        } else {
            Vec::new()
        },
    };
    // The claims' lane weights, then the rings', each `1 << lane_bits` long.
    let mut lanes: Vec<F128> = Vec::new();
    for (c, claim) in claims.iter().enumerate() {
        let StackClaim::Point { offset, low_point, .. } = claim;
        let factors = point_factors(low_point, *offset, bits);
        let (low, rest) = factors.split_at(low_vars);
        let (mid, lane) = rest.split_at(lane_vars - low_vars);
        extend_table(&mut terms.gamma, mid);
        let at = lanes.len();
        extend_table(&mut lanes, lane);
        lanes[at..].iter_mut().for_each(|l| *l *= lambdas[c]);
        match terms.patterns.iter_mut().find(|p| p.factors == low) {
            Some(pattern) => pattern.claims.push(c),
            None => terms.patterns.push(Pattern {
                low: Low::new(low),
                factors: low.to_vec(),
                claims: vec![c],
                active_bm: Vec::new(),
                active_range: 0..0,
            }),
        }
    }
    terms.finalize_claims();
    for (i, weight) in rings.iter().enumerate() {
        let factors = point_factors(weight.point(), ring.offset, bits);
        let (low, rest) = factors.split_at(low_vars);
        let (mid, lane) = rest.split_at(lane_vars - low_vars);
        terms.rings.push(Ring::new(
            BitFold::new(&table(low)),
            table(mid),
            weight.point().to_vec(),
            ring.offset & (block - 1),
            claims.len() + DEGREE_E * i,
        ));
        extend_table(&mut lanes, lane);
    }

    let n_terms = terms.n_terms();
    let mut a = vec![F128::ZERO; n_lanes * n_terms];
    for (l, row) in a.chunks_exact_mut(n_terms).enumerate() {
        let weight_of = |t: usize| lanes[(t << lane_bits) + l];
        for (c, slot) in row[..claims.len()].iter_mut().enumerate() {
            *slot = weight_of(c);
        }
        for (i, (weight, ring)) in rings.iter().zip(&terms.rings).enumerate() {
            let s = weight_of(claims.len() + i);
            if s != F128::ZERO {
                for (w, slot) in row[ring.first..ring.first + DEGREE_E].iter_mut().enumerate() {
                    *slot = weight.apply(coordinate_basis(w) * s);
                }
            }
        }
    }
    InitialBasis { a, n_terms, terms }
}

#[cfg(test)]
mod live_bitmap_tests {
    use super::six::{LaneTerm, initial_basis6};
    use super::*;

    #[test]
    fn live_bitmap_matches_dense_baseline_on_sparse_and_wide_lanes() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let next = |s: &mut u64| {
            *s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = *s;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        let ext = |s: &mut u64| F128::new(next(s), next(s));

        // Test both inline (`n_blocks <= 256`) and overflow (`n_blocks = 512 > 256`) bitmaps.
        for &(lane_vars, n_lanes) in &[(15usize, 2usize), (17usize, 2usize), (19usize, 1usize)] {
            let low_vars = lane_vars.min(LOW_VARS);
            let block_len = 1usize << low_vars;
            let n_blocks = 1usize << (lane_vars - low_vars);
            let lane_len = 1usize << lane_vars;
            let log_n = lane_vars + n_lanes.trailing_zeros() as usize;

            let mut stack: Vec<F64> = (0..n_lanes * lane_len).map(|_| F64(next(&mut seed))).collect();
            // Inject repeated blocks to exercise repeat-tracking across skipped sweeps.
            for l in 0..n_lanes {
                let base = l * lane_len;
                for b in [5usize, 6, 7, 31, 32, 33, 63, 64] {
                    if b < n_blocks {
                        let (src, dst) = ((b - 1) * block_len, b * block_len);
                        stack.copy_within(base + src..base + src + block_len, base + dst);
                    }
                }
            }

            // Build multiple claims sharing the SAME `low` table with sparse/disjoint `gamma` supports.
            let shared_low_a: Vec<F128> = (0..block_len).map(|_| ext(&mut seed)).collect();
            let shared_low_b: Vec<F128> = (0..block_len).map(|_| ext(&mut seed)).collect();
            let mut lane_terms = Vec::new();
            for c in 0..8usize {
                let low = if c < 5 { shared_low_a.clone() } else { shared_low_b.clone() };
                let mut gamma = vec![F128::ZERO; n_blocks];
                if c != 4 {
                    for h in 0..n_blocks {
                        if (h / 16) % 4 == (c % 4) || (c == 0 && h == n_blocks - 1) {
                            gamma[h] = ext(&mut seed);
                        }
                    }
                }
                lane_terms.push(LaneTerm {
                    lane: c % n_lanes,
                    low,
                    gamma,
                    lambda: ext(&mut seed),
                });
            }

            let basis = initial_basis6(&stack, log_n, lane_vars, &[], &lane_terms, &[]);
            let terms = &basis.terms;
            let n_terms = terms.n_terms();
            let slots = 3usize;
            let live_masks: Vec<Vec<bool>> = (0..n_lanes * slots)
                .map(|idx| (0..n_terms).map(|c| ((idx + c) % 3) == 0).collect())
                .collect();

            let run = |use_bm: bool, sweep_skip: bool| {
                terms.project_rows_with(
                    n_lanes,
                    slots,
                    use_bm,
                    sweep_skip,
                    |l, s| &live_masks[l * slots + s],
                    |l, blocks, ctx| {
                        let lane = &stack[l * lane_len..(l + 1) * lane_len];
                        for start in blocks.clone().step_by(SWEEP) {
                            let sweep = start..(start + SWEEP).min(blocks.end);
                            let words = sweep.start << low_vars..sweep.end << low_vars;
                            let reps = terms.lane_repeats(l, sweep.clone());
                            for slot in 0..slots {
                                if ctx.any_active(slot, sweep.start, sweep.end) {
                                    ctx.feed(slot, start, &lane[words.clone()], if slot == 0 { reps } else { &[] });
                                }
                            }
                        }
                    },
                )
            };

            let dense = run(false, false);
            let fast = run(true, false);
            let skipped = run(true, true);
            for l in 0..n_lanes {
                for s in 0..slots {
                    let mask = &live_masks[l * slots + s];
                    let off = (l * slots + s) * n_terms;
                    for c in 0..n_terms {
                        if mask[c] {
                            assert_eq!(fast[off + c], dense[off + c], "mismatch lane={l} slot={s} claim={c}");
                            assert_eq!(skipped[off + c], dense[off + c], "sweep_skip mismatch lane={l} slot={s} claim={c}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn sweep_skip_handles_gap_resumption_repeats_and_nonzero_offset_rings() {
        use super::six::RingTerm;

        let mut seed = 0x517c_c1b7_2722_0a95u64;
        let next = |s: &mut u64| {
            *s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = *s;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        let ext = |s: &mut u64| F128::new(next(s), next(s));

        // 128 blocks = 4 sweeps of 32 blocks (`lane_vars = 17`, `n_lanes = 2`).
        let lane_vars = 17usize;
        let low_vars = LOW_VARS;
        let block_len = 1usize << low_vars;
        let n_blocks = 1usize << (lane_vars - low_vars);
        let lane_len = 1usize << lane_vars;
        let n_lanes = 2usize;
        let log_n = lane_vars + 1;

        let mut stack: Vec<F64> = (0..n_lanes * lane_len).map(|_| F64(next(&mut seed))).collect();
        // Force identical blocks across a skipped sweep boundary [8..65) so `repeats[64] == true`
        // while block 64 != block 31 (block 31 was inside sweep 0, block 63..64 are equal to each other
        // but different from sweep 0's end!).
        for l in 0..n_lanes {
            let base = l * lane_len;
            // Make blocks 31..=33 equal, then overwrite 40..=66 with a different repeated block!
            for b in 32..=33 {
                stack.copy_within(base + 31 * block_len..base + 32 * block_len, base + b * block_len);
            }
            for b in 41..=66 {
                stack.copy_within(base + 40 * block_len..base + 41 * block_len, base + b * block_len);
            }
        }

        // Pattern active ONLY on blocks [0..8) (sweep 0) and [64..72) (sweep 2) — sweep 1 [32..64) and sweep 3 [96..128) are dead!
        let low_a: Vec<F128> = (0..block_len).map(|_| ext(&mut seed)).collect();
        let mut gamma_gap = vec![F128::ZERO; n_blocks];
        for h in (0..8).chain(64..72) {
            gamma_gap[h] = ext(&mut seed);
        }
        // Empty-support pattern (zero everywhere).
        let gamma_empty = vec![F128::ZERO; n_blocks];
        let lane_terms = vec![
            LaneTerm { lane: 0, low: low_a.clone(), gamma: gamma_gap, lambda: ext(&mut seed) },
            LaneTerm { lane: 1, low: low_a, gamma: gamma_empty, lambda: ext(&mut seed) },
        ];
        // Nonzero-offset ring supported ONLY on blocks [64..80) (sweep 2 only: offset = 64 * 1024, |point| = 14).
        let ring_point: Vec<F128> = (0..14).map(|_| ext(&mut seed)).collect();
        let ring_weights: [F128; DEGREE_E] = std::array::from_fn(|_| ext(&mut seed));
        let rings = vec![RingTerm {
            offset: 64 * block_len,
            point: ring_point,
            weights: ring_weights,
            lane_weights: None,
        }];

        let basis = initial_basis6(&stack, log_n, lane_vars, &[], &lane_terms, &rings);
        let terms = &basis.terms;
        let n_terms = terms.n_terms();
        let all_live = vec![true; n_terms];
        let mut ring_only = vec![false; n_terms];
        ring_only[2..].fill(true);

        let run = |sweep_skip: bool| {
            terms.project_rows_sweep(
                n_lanes,
                2,
                sweep_skip,
                |_, slot| if slot == 0 { &all_live } else { &ring_only },
                |l, blocks, ctx| {
                    let lane = &stack[l * lane_len..(l + 1) * lane_len];
                    for start in blocks.clone().step_by(SWEEP) {
                        let sweep = start..(start + SWEEP).min(blocks.end);
                        let words = sweep.start << low_vars..sweep.end << low_vars;
                        let reps = terms.lane_repeats(l, sweep.clone());
                        for slot in 0..2 {
                            if ctx.any_active(slot, sweep.start, sweep.end) {
                                ctx.feed(slot, start, &lane[words.clone()], reps);
                            }
                        }
                    }
                },
            )
        };

        let base = run(false);
        let fast = run(true);
        assert_eq!(fast, base, "gap resumption with repeats + nonzero-offset ring must be bit-exact");
    }

    #[test]
    fn pack11_basis_fast_sweep_matches_baseline_all_tails_and_rings() {
        use super::six::RingTerm;

        let mut seed = 0x1107_3003_7788_99aau64;
        let next = |s: &mut u64| {
            *s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = *s;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        let ext = |s: &mut u64| F128::new(next(s), next(s));

        // Cover every `CHUNKS` width (low_vars = 6, 7, 8, 9, 10) plus multi-sweep + overflow bitmap.
        for &(lane_vars, n_lanes) in &[(6usize, 2usize), (7, 2), (8, 2), (9, 2), (10, 2), (16, 2), (19, 1)] {
            let low_vars = lane_vars.min(LOW_VARS);
            let block_len = 1usize << low_vars;
            let n_blocks = 1usize << (lane_vars - low_vars);
            let lane_len = 1usize << lane_vars;
            let log_n = lane_vars + n_lanes.trailing_zeros() as usize;

            let mut stack: Vec<F64> = (0..n_lanes * lane_len).map(|_| F64(next(&mut seed))).collect();
            for l in 0..n_lanes {
                let base = l * lane_len;
                for b in [1usize, 2, 5, 6, 7, 15, 31, 32, 33, 48, 64] {
                    if b < n_blocks {
                        stack.copy_within(
                            base + (b - 1) * block_len..base + b * block_len,
                            base + b * block_len,
                        );
                    }
                }
            }

            // Build claims exercising every n_need tail mod 8 (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 23, 32).
            let low_a: Vec<F128> = (0..block_len).map(|_| ext(&mut seed)).collect();
            let low_b: Vec<F128> = (0..block_len).map(|_| ext(&mut seed)).collect();
            let mut lane_terms = Vec::new();
            for (idx, &k) in [0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 23, 32].iter().enumerate() {
                let mut gamma = vec![F128::ZERO; n_blocks];
                let count = k.min(n_blocks);
                for h in 0..count {
                    gamma[h] = ext(&mut seed);
                }
                if n_blocks > 35 && idx % 3 == 0 {
                    // Add a second active island across a skipped sweep boundary.
                    for h in 32..(32 + (idx % 7) + 1).min(n_blocks) {
                        gamma[h] = ext(&mut seed);
                    }
                }
                lane_terms.push(LaneTerm {
                    lane: idx % n_lanes,
                    low: if idx % 2 == 0 { low_a.clone() } else { low_b.clone() },
                    gamma,
                    lambda: ext(&mut seed),
                });
            }

            // Two ring terms (one at offset 0, one at nonzero offset when lane has >= 2 blocks).
            let ring_vars = lane_vars.min(14);
            let mut rings = vec![RingTerm {
                offset: 0,
                point: (0..ring_vars).map(|_| ext(&mut seed)).collect(),
                weights: std::array::from_fn(|_| ext(&mut seed)),
                lane_weights: None,
            }];
            if n_blocks >= 4 {
                rings.push(RingTerm {
                    offset: (n_blocks / 2) * block_len,
                    point: (0..low_vars + 1).map(|_| ext(&mut seed)).collect(),
                    weights: std::array::from_fn(|_| ext(&mut seed)),
                    lane_weights: None,
                });
            }

            let basis = initial_basis6(&stack, log_n, lane_vars, &[], &lane_terms, &rings);
            let terms = &basis.terms;
            let n_terms = terms.n_terms();
            let slots = 3usize;
            let masks: Vec<Vec<bool>> = (0..n_lanes * slots)
                .map(|i| (0..n_terms).map(|c| i == 0 || ((i + c) % 2 == 0)).collect())
                .collect();

            for &sweep_skip in &[false, true] {
                let run = |pack11: bool| {
                    terms.project_rows_with_opts(
                        n_lanes,
                        slots,
                        true,
                        sweep_skip,
                        pack11,
                        |l, s| &masks[l * slots + s],
                        |l, blocks, ctx| {
                            let lane = &stack[l * lane_len..(l + 1) * lane_len];
                            for start in blocks.clone().step_by(SWEEP) {
                                let sweep = start..(start + SWEEP).min(blocks.end);
                                let words = sweep.start << low_vars..sweep.end << low_vars;
                                let reps = terms.lane_repeats(l, sweep.clone());
                                for slot in 0..slots {
                                    if ctx.any_active(slot, sweep.start, sweep.end) {
                                        ctx.feed(slot, start, &lane[words.clone()], reps);
                                    }
                                }
                            }
                        },
                    )
                };
                let base = run(false);
                let fast = run(true);
                assert_eq!(
                    fast, base,
                    "pack11_basis mismatch lane_vars={lane_vars} sweep_skip={sweep_skip}"
                );
            }
        }
    }

    #[test]
    fn pack21_masked_mem_zero_copy_uninit_with_canaries() {
        let mut s = 0x21D0_9898_1234_5678u64;
        let mut next = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            s ^ (s >> 27)
        };
        let canary = F128::new(0xA5A5_5A5A_DEAD_BEEF, 0x1357_9BDF_CAFE_BABE);
        for n in 0..=257usize {
            let src: Vec<F128> = (0..n).map(|_| F128::new(next(), next())).collect();
            let mut buf = vec![canary; n + 16];
            copy_f128_inline(&mut buf[8..8 + n], &src);
            assert!(buf[..8].iter().all(|&x| x == canary), "left canary clobbered (copy) n={n}");
            assert_eq!(&buf[8..8 + n], &src[..], "copy mismatch n={n}");
            assert!(buf[8 + n..].iter().all(|&x| x == canary), "right canary clobbered (copy) n={n}");

            zero_f128_inline(&mut buf[8..8 + n]);
            assert!(buf[..8].iter().all(|&x| x == canary), "left canary clobbered (zero) n={n}");
            assert!(buf[8..8 + n].iter().all(|&x| x == F128::ZERO), "zero mismatch n={n}");
            assert!(buf[8 + n..].iter().all(|&x| x == canary), "right canary clobbered (zero) n={n}");

            let mut ubuf: Vec<MaybeUninit<F128>> = vec![MaybeUninit::new(canary); n + 16];
            write_f128_uninit_inline(&mut ubuf[8..8 + n], &src);
            let initialized: Vec<F128> = ubuf.into_iter().map(|m| unsafe { m.assume_init() }).collect();
            assert!(initialized[..8].iter().all(|&x| x == canary), "left canary clobbered (uninit) n={n}");
            assert_eq!(&initialized[8..8 + n], &src[..], "uninit copy mismatch n={n}");
            assert!(initialized[8 + n..].iter().all(|&x| x == canary), "right canary clobbered (uninit) n={n}");
        }
    }
}
