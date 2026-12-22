//! Weighted sums of packed bit rows, the fold that turns witness bits into F128 values.
//!
//! A row is `8 * CHUNKS` bits and every bit carries a fixed F128 weight:
//!
//! ```text
//!     fold(row) = sum_{s : bit s of row is set} w_s
//! ```
//!
//! The map is GF(2)-linear in the row's bits, so it splits into one 8-bit piece per byte.
//!
//! - Portable: a 256-entry subset-sum table per byte, one lookup per byte.
//! - GFNI: an 8x8 bit matrix per (input byte, output byte), applied to 64 rows by one instruction.
//! - AVX2 without GFNI, and NEON: each of those matrices as two 16-entry nibble tables, one byte shuffle each per
//!   32 or 16 rows.

use crate::field::F128;

/// Rows folded per call.
pub const BLOCK: usize = 64;

#[cfg(any(
    test,
    not(all(
        target_arch = "x86_64",
        target_feature = "gfni",
        target_feature = "avx512bw",
        target_feature = "avx512vbmi"
    ))
))]
/// A byte's subset-sum table: 256 entries, then a cache line of padding.
type Table = [F128; 256 + 4];

/// The weights of every bit of a row, prepared for folding.
#[derive(Clone, Debug)]
pub struct BitFold {
    /// Bytes per row.
    n_chunks: usize,
    /// The target's fold kernel data.
    imp: Imp,
}

impl BitFold {
    /// Prepare `weights`, one per bit of a row.
    ///
    /// # Panics
    ///
    /// Panics unless a row is 8, 16, 32, 64 or 128 bytes.
    pub fn new(weights: &[F128]) -> Self {
        let n_chunks = weights.len() / 8;
        assert!(
            weights.len() == 8 * n_chunks && n_chunks.is_power_of_two() && (8..=128).contains(&n_chunks),
            "a row is 8 to 128 bytes, a power of two"
        );
        Self {
            n_chunks,
            imp: Imp::new(weights),
        }
    }

    /// Fold up to 64 rows. Rows past the input fold to zero.
    #[inline]
    pub fn fold_block<const CHUNKS: usize>(&self, rows: &[[u8; CHUNKS]], out: &mut [F128; BLOCK]) {
        debug_assert_eq!(CHUNKS, self.n_chunks);
        assert!(rows.len() <= BLOCK);
        self.imp.fold_block(rows, out);
    }

    /// Fold 64 rows given as byte columns: `cols[j][p]` is byte `j` of row `p`.
    ///
    /// This is the form [`crate::bits::bit_transpose_64bytes`] leaves a block of words in, and the GFNI fold's own
    /// intermediate, so it skips the fold's input transpose.
    #[inline]
    pub fn fold_columns<const CHUNKS: usize>(&self, cols: &[[u8; BLOCK]; CHUNKS], out: &mut [F128; BLOCK]) {
        assert_eq!(CHUNKS, self.n_chunks);
        self.imp.fold_columns(cols, out);
    }

    /// Accumulate 64 8-byte (`u64`) rows given as 8 ZMM registers directly into 16 output-byte ZMM accumulators.
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vbmi",
        target_feature = "gfni",
        target_feature = "vpclmulqdq"
    ))]
    #[inline(always)]
    pub unsafe fn accum_block8_zmm(
        &self,
        tile: [core::arch::x86_64::__m512i; 8],
        acc: &mut [core::arch::x86_64::__m512i; 16],
        first: bool,
    ) {
        debug_assert_eq!(8, self.n_chunks);
        unsafe { self.imp.accum_block8_zmm(tile, acc, first) };
    }

    /// Finish 16 accumulated output-byte ZMMs into eight `F128x8` vectors (runs `transpose_coeff8` once).
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vbmi",
        target_feature = "gfni",
        target_feature = "vpclmulqdq"
    ))]
    #[inline(always)]
    pub unsafe fn finish_f128x8(acc: &[core::arch::x86_64::__m512i; 16]) -> [crate::field::F128x8; 8] {
        unsafe { gfni::Imp::finish_f128x8(acc) }
    }

    /// Compute the 16 GFNI 8x8 bit matrices for 8 `F128` weights (`w[0..8]`).
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vbmi",
        target_feature = "gfni"
    ))]
    #[inline]
    pub fn weight_matrices_8(w: &[F128; 8]) -> [u64; 16] {
        // SAFETY: cfg enables avx512f, avx512bw, avx512vbmi, and gfni.
        unsafe { gfni::weight_matrices(w) }
    }

    /// Fold 64 8-byte (`u64`) rows directly into eight `F128x8` vectors.
    #[inline]
    pub fn fold_block8_f128x8(&self, rows: &[u64; BLOCK]) -> [crate::field::F128x8; 8] {
        debug_assert_eq!(8, self.n_chunks);
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "avx512vbmi",
            target_feature = "gfni",
            target_feature = "vpclmulqdq"
        ))]
        {
            self.imp.fold_block8_f128x8(rows)
        }
        #[cfg(not(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "avx512vbmi",
            target_feature = "gfni",
            target_feature = "vpclmulqdq"
        )))]
        {
            let bytes: [[u8; 8]; BLOCK] = std::array::from_fn(|i| rows[i].to_le_bytes());
            let mut bf = [F128::ZERO; BLOCK];
            self.fold_block::<8>(&bytes, &mut bf);
            std::array::from_fn(|k| crate::field::F128x8::from_array(bf[8 * k..][..8].try_into().unwrap()))
        }
    }
}

#[cfg(any(
    test,
    not(all(
        target_arch = "x86_64",
        target_feature = "gfni",
        target_feature = "avx512bw",
        target_feature = "avx512vbmi"
    ))
))]
/// One 256-entry subset-sum table per byte of a row: entry `[j][v]` sums the weights of the set bits of `v` at byte `j`.
///
/// A table is a cache line longer than its entries, so one entry of every table does not fall in one cache set: rows of
/// mostly zero bytes would otherwise evict each other's lines.
fn lookup_tables(weights: &[F128]) -> Vec<Table> {
    weights
        .as_chunks::<8>()
        .0
        .iter()
        .map(|w| {
            let mut sums: Table = [F128::ZERO; _];
            // Each entry adds its lowest set bit's weight to an entry already built.
            for v in 1..256usize {
                let low = v.isolate_lowest_one();
                sums[v] = sums[v ^ low] + w[low.trailing_zeros() as usize];
            }
            sums
        })
        .collect()
}

#[cfg(any(
    test,
    not(all(
        target_arch = "x86_64",
        target_feature = "gfni",
        target_feature = "avx512bw",
        target_feature = "avx512vbmi"
    ))
))]
/// The fold of one row through the byte tables: one lookup and one XOR per byte.
#[inline(always)]
fn fold_row_lookup<const CHUNKS: usize>(tables: &[Table], row: &[u8; CHUNKS]) -> F128 {
    let tables: &[Table; CHUNKS] = tables.try_into().expect("one table per byte");
    row.iter().zip(tables).map(|(&v, sums)| sums[usize::from(v)]).sum()
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "gfni")))]
use portable::Imp;

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "gfni",
    not(all(target_feature = "avx512bw", target_feature = "avx512vbmi"))
))]
use gfni256::Imp;

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "gfni",
    target_feature = "avx512bw",
    target_feature = "avx512vbmi"
))]
use gfni::Imp;

#[cfg(not(all(
    target_arch = "x86_64",
    target_feature = "gfni",
    target_feature = "avx512bw",
    target_feature = "avx512vbmi"
)))]
mod portable {
    use super::{BLOCK, F128, Table, fold_row_lookup, lookup_tables};

    /// The byte tables.
    #[derive(Clone, Debug)]
    pub(super) struct Imp {
        /// One subset-sum table per byte of a row.
        tables: Vec<Table>,
        /// The nibble tables of `avx2::fold_columns`.
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2", not(target_feature = "gfni")))]
        nibbles: Vec<super::avx2::Nibbles>,
        /// The nibble tables of `neon::fold_columns`.
        #[cfg(target_arch = "aarch64")]
        nibbles: Vec<super::neon::Nibbles>,
    }

    impl Imp {
        pub(super) fn new(weights: &[F128]) -> Self {
            Self {
                tables: lookup_tables(weights),
                #[cfg(all(target_arch = "x86_64", target_feature = "avx2", not(target_feature = "gfni")))]
                nibbles: super::nibble_tables(weights),
                #[cfg(target_arch = "aarch64")]
                nibbles: super::nibble_tables(weights),
            }
        }

        #[inline]
        pub(super) fn fold_block<const CHUNKS: usize>(&self, rows: &[[u8; CHUNKS]], out: &mut [F128; BLOCK]) {
            for (o, row) in out.iter_mut().zip(rows) {
                *o = fold_row_lookup(&self.tables, row);
            }
            out[rows.len()..].fill(F128::ZERO);
        }

        // With AVX2 and GFNI the columns go through `gfni256`, which keeps these tables for rows only.
        #[cfg_attr(
            all(target_arch = "x86_64", target_feature = "avx2", target_feature = "gfni"),
            allow(dead_code)
        )]
        #[inline]
        pub(super) fn fold_columns<const CHUNKS: usize>(&self, cols: &[[u8; BLOCK]; CHUNKS], out: &mut [F128; BLOCK]) {
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2", not(target_feature = "gfni")))]
            // SAFETY: AVX2 is enabled at compile time.
            return unsafe { super::avx2::fold_columns(&self.nibbles, cols, out) };
            #[cfg(target_arch = "aarch64")]
            // SAFETY: NEON is part of aarch64.
            return unsafe { super::neon::fold_columns(&self.nibbles, cols, out) };
            #[cfg(not(any(
                all(target_arch = "x86_64", target_feature = "avx2", not(target_feature = "gfni")),
                target_arch = "aarch64"
            )))]
            for (p, o) in out.iter_mut().enumerate() {
                *o = cols
                    .iter()
                    .zip(&self.tables)
                    .map(|(col, sums)| sums[usize::from(col[p])])
                    .sum();
            }
        }
    }
}

/// Entry `16 j + o`: the images of the low and the high nibble of input byte `j` in output byte `o`, each 16-entry
/// table repeated to fill `W` bytes.
#[cfg(any(
    all(target_arch = "x86_64", target_feature = "avx2", not(target_feature = "gfni")),
    target_arch = "aarch64"
))]
fn nibble_tables<const W: usize>(weights: &[F128]) -> Vec<[[u8; W]; 2]> {
    let byte = |w: &F128, o: usize| (w.to_limbs()[o / 8] >> (8 * (o % 8))) as u8;
    let mut out = Vec::with_capacity(2 * weights.len());
    for w in weights.as_chunks::<8>().0 {
        for o in 0..16 {
            out.push(std::array::from_fn(|half| {
                std::array::from_fn(|i| {
                    (0..4)
                        .filter(|t| (i % 16) >> t & 1 == 1)
                        .fold(0, |acc, t| acc ^ byte(&w[4 * half + t], o))
                })
            }));
        }
    }
    out
}

/// The GFNI fold's byte-matrix products as nibble lookups, for AVX2 without GFNI.
///
/// Output byte `o` of a row is `XOR_j A[j][o] * byte j`. A byte matrix applied to a byte is the sum of its
/// two nibbles' images, each one in-lane byte shuffle of a 16-entry table, 32 rows to a register.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", not(target_feature = "gfni")))]
mod avx2 {
    use core::arch::x86_64::*;

    use super::{BLOCK, F128};
    use crate::{load_at, store_at};

    /// [`super::nibble_tables`], each table in both 128-bit lanes.
    pub(super) type Nibbles = [[u8; 32]; 2];

    /// [`super::BitFold::fold_columns`]: per 32 rows and coefficient, eight output bytes summed over the
    /// input bytes, then transposed into words.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) fn fold_columns<const CHUNKS: usize>(
        tables: &[Nibbles],
        cols: &[[u8; BLOCK]; CHUNKS],
        out: &mut [F128; BLOCK],
    ) {
        assert_eq!(tables.len(), 16 * CHUNKS);
        let mask = _mm256_set1_epi8(0x0f);
        let mut words = [[0u64; BLOCK]; 2];
        for (k, words) in words.iter_mut().enumerate() {
            for h in 0..2 {
                let mut acc = [_mm256_setzero_si256(); 8];
                for (j, col) in cols.iter().enumerate() {
                    let v: __m256i = load_at(col, 32 * h);
                    let (lo, hi) = (
                        _mm256_and_si256(v, mask),
                        _mm256_and_si256(_mm256_srli_epi16::<4>(v), mask),
                    );
                    for (i, acc) in acc.iter_mut().enumerate() {
                        let t = &tables[16 * j + 8 * k + i];
                        let (tl, th): (__m256i, __m256i) = (load_at(&t[0], 0), load_at(&t[1], 0));
                        let image = _mm256_xor_si256(_mm256_shuffle_epi8(tl, lo), _mm256_shuffle_epi8(th, hi));
                        *acc = _mm256_xor_si256(*acc, image);
                    }
                }
                // Byte `p` of `acc[i]` is byte `i` of row `32 h + p`: three unpack stages make words.
                let pairs = |a: __m256i, b: __m256i| (_mm256_unpacklo_epi8(a, b), _mm256_unpackhi_epi8(a, b));
                let (l01, h01) = pairs(acc[0], acc[1]);
                let (l23, h23) = pairs(acc[2], acc[3]);
                let (l45, h45) = pairs(acc[4], acc[5]);
                let (l67, h67) = pairs(acc[6], acc[7]);
                // Lane 0 of a stage-one register holds rows `base..base + 8`, lane 1 the same rows plus 16.
                for (base, (a, b, c, d)) in [(0, (l01, l23, l45, l67)), (8, (h01, h23, h45, h67))] {
                    let quads = [
                        (base, _mm256_unpacklo_epi16(a, b), _mm256_unpacklo_epi16(c, d)),
                        (base + 4, _mm256_unpackhi_epi16(a, b), _mm256_unpackhi_epi16(c, d)),
                    ];
                    for (base, x, y) in quads {
                        for (base, w) in [
                            (base, _mm256_unpacklo_epi32(x, y)),
                            (base + 2, _mm256_unpackhi_epi32(x, y)),
                        ] {
                            let row = 32 * h + base;
                            store_at(words, row, _mm256_castsi256_si128(w));
                            store_at(words, row + 16, _mm256_extracti128_si256::<1>(w));
                        }
                    }
                }
            }
        }
        for (p, o) in out.iter_mut().enumerate() {
            *o = F128::new(words[0][p], words[1][p]);
        }
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "gfni",
    target_feature = "avx512bw",
    target_feature = "avx512vbmi"
))]
mod gfni {
    //! The GFNI fold of 64 rows at a time.
    //!
    //! ```text
    //!     1. transpose   64 rows x CHUNKS bytes  ->  CHUNKS registers, register j = byte j of the 64 rows
    //!     2. multiply    out byte o += A[j][o] * (register j), one affine instruction for all 64 rows
    //!     3. transpose   16 registers of output bytes  ->  64 F128 values
    //! ```
    //!
    //! Both transposes are butterflies of two-register byte permutes.
    //!
    //! A stage swaps one bit of the byte offset inside a register with one bit of the register index.

    use core::arch::x86_64::*;
    use std::mem::MaybeUninit;

    use super::{BLOCK, F128};
    use crate::simd::{self, from_words};

    /// Bytes of an F128.
    pub const OUT_BYTES: usize = 16;

    /// One butterfly stage: registers `z` and `z | zbit` exchange bytes through two permutes.
    ///
    /// The register bit `zbit` is a call argument, so a caller's constant loop unrolls into registers.
    #[derive(Clone, Copy, Debug)]
    struct Stage {
        /// Byte sources of the low register of each pair; bit 6 picks the high one.
        lo: [u8; 64],
        /// Byte sources of the high register of each pair.
        hi: [u8; 64],
    }

    impl Stage {
        /// Swap byte-offset bit `fbit` with the register bit, then permute each output by `sigma`.
        ///
        /// Output offset `f` takes the byte the plain swap leaves at offset `sigma(f)`.
        fn swap(fbit: usize, sigma: impl Fn(usize) -> usize) -> Self {
            // The plain swap: a byte keeps its offset except bit `fbit`, which trades places with the register bit.
            let lo = |f: usize| if f & fbit == 0 { f } else { 64 | (f ^ fbit) };
            let hi = |f: usize| if f & fbit == 0 { f | fbit } else { 64 | f };
            Self {
                lo: std::array::from_fn(|f| lo(sigma(f)) as u8),
                hi: std::array::from_fn(|f| hi(sigma(f)) as u8),
            }
        }

        #[inline]
        #[target_feature(enable = "avx512f,avx512bw,avx512vbmi,gfni")]
        fn apply<const N: usize>(&self, zbit: usize, regs: &mut [__m512i; N]) {
            let (lo, hi) = (simd::load(&self.lo, 0), simd::load(&self.hi, 0));
            for z in (0..N).filter(|z| z & zbit == 0) {
                let (u, w) = (regs[z], regs[z | zbit]);
                regs[z] = _mm512_permutex2var_epi8(u, lo, w);
                regs[z | zbit] = _mm512_permutex2var_epi8(u, hi, w);
            }
        }
    }

    /// The input byte that register `r` holds after the input stages, for rows of `2^c` bytes: its bits are the
    /// register's bits from `c - 6` on, then those below.
    const fn byte_of_reg(c: usize, r: usize) -> usize {
        let skew = c.saturating_sub(6);
        (r >> skew) | ((r & ((1 << skew) - 1)) << (c - skew))
    }

    /// The value in qword `l` of output register `r`.
    const fn lane_value(r: usize, l: usize) -> usize {
        l | (r << 3)
    }

    /// Compile-time output stage `s` (`0..3`) for transposing 8 byte-column registers into 8 qword registers.
    ///
    /// Stage `s` swaps register bit `s` with the value bit that [`lane_value`] gives register bit `s`.
    /// The last stage then orders each register's offsets as qword = lane, byte = `o`.
    ///
    /// So register `r`, qword `l` is the coefficient of value `lane_value(r, l)`.
    const fn output_stage(s: usize) -> Stage {
        let fbit = lane_value(1 << s, 0);
        let mut lo = [0u8; 64];
        let mut hi = [0u8; 64];
        let mut f = 0;
        while f < 64 {
            let sf = if s == 2 { lane_value(f & 7, f >> 3) } else { f };
            lo[f] = (if sf & fbit == 0 { sf } else { 64 | (sf ^ fbit) }) as u8;
            hi[f] = (if sf & fbit == 0 { sf | fbit } else { 64 | sf }) as u8;
            f += 1;
        }
        Stage { lo, hi }
    }

    /// Stages taking eight registers of one output coefficient, register = byte `o` and offset = value `p`, to qwords.
    const OUTPUT_STAGES: [Stage; 3] = [output_stage(0), output_stage(1), output_stage(2)];

    /// Unrolled 3-stage in-register transpose of 8 output-byte registers into 8 qword-packed coefficient registers.
    ///
    /// Register `r` and qword `l` hold the coefficient of value `lane_value(r, l)`.
    #[inline(always)]
    fn transpose_coeff8(r: [__m512i; 8]) -> [__m512i; 8] {
        // SAFETY: the module is compiled only with avx512f, avx512bw, avx512vbmi, and gfni enabled.
        unsafe {
            let lo0 = simd::load(&OUTPUT_STAGES[0].lo, 0);
            let hi0 = simd::load(&OUTPUT_STAGES[0].hi, 0);
            let s0_0 = _mm512_permutex2var_epi8(r[0], lo0, r[1]);
            let s0_1 = _mm512_permutex2var_epi8(r[0], hi0, r[1]);
            let s0_2 = _mm512_permutex2var_epi8(r[2], lo0, r[3]);
            let s0_3 = _mm512_permutex2var_epi8(r[2], hi0, r[3]);
            let s0_4 = _mm512_permutex2var_epi8(r[4], lo0, r[5]);
            let s0_5 = _mm512_permutex2var_epi8(r[4], hi0, r[5]);
            let s0_6 = _mm512_permutex2var_epi8(r[6], lo0, r[7]);
            let s0_7 = _mm512_permutex2var_epi8(r[6], hi0, r[7]);

            let lo1 = simd::load(&OUTPUT_STAGES[1].lo, 0);
            let hi1 = simd::load(&OUTPUT_STAGES[1].hi, 0);
            let s1_0 = _mm512_permutex2var_epi8(s0_0, lo1, s0_2);
            let s1_2 = _mm512_permutex2var_epi8(s0_0, hi1, s0_2);
            let s1_1 = _mm512_permutex2var_epi8(s0_1, lo1, s0_3);
            let s1_3 = _mm512_permutex2var_epi8(s0_1, hi1, s0_3);
            let s1_4 = _mm512_permutex2var_epi8(s0_4, lo1, s0_6);
            let s1_6 = _mm512_permutex2var_epi8(s0_4, hi1, s0_6);
            let s1_5 = _mm512_permutex2var_epi8(s0_5, lo1, s0_7);
            let s1_7 = _mm512_permutex2var_epi8(s0_5, hi1, s0_7);

            let lo2 = simd::load(&OUTPUT_STAGES[2].lo, 0);
            let hi2 = simd::load(&OUTPUT_STAGES[2].hi, 0);
            [
                _mm512_permutex2var_epi8(s1_0, lo2, s1_4),
                _mm512_permutex2var_epi8(s1_1, lo2, s1_5),
                _mm512_permutex2var_epi8(s1_2, lo2, s1_6),
                _mm512_permutex2var_epi8(s1_3, lo2, s1_7),
                _mm512_permutex2var_epi8(s1_0, hi2, s1_4),
                _mm512_permutex2var_epi8(s1_1, hi2, s1_5),
                _mm512_permutex2var_epi8(s1_2, hi2, s1_6),
                _mm512_permutex2var_epi8(s1_3, hi2, s1_7),
            ]
        }
    }

    /// Store 16 registers of output bytes, register `o` holding byte `o` of 64 values, as those 64 values.
    #[inline(always)]
    pub fn store_f128(acc: [__m512i; OUT_BYTES], out: &mut [F128; BLOCK]) {
        // Interleave the two coefficients of values 8k..8k+8 into 16 consecutive qwords.
        const IDX0: __m512i = from_words([0, 8, 1, 9, 2, 10, 3, 11]);
        const IDX1: __m512i = from_words([4, 12, 5, 13, 6, 14, 7, 15]);
        let c0 = transpose_coeff8([acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7]]);
        let c1 = transpose_coeff8([acc[8], acc[9], acc[10], acc[11], acc[12], acc[13], acc[14], acc[15]]);
        // SAFETY: the module is compiled only with avx512f, avx512bw, avx512vbmi, and gfni enabled.
        unsafe {
            for k in 0..8 {
                simd::store(out, 2 * k, _mm512_permutex2var_epi64(c0[k], IDX0, c1[k]));
                simd::store(out, 2 * k + 1, _mm512_permutex2var_epi64(c0[k], IDX1, c1[k]));
            }
        }
    }

    /// Byte sources gathering byte `o` of eight weights into qword `o`, in reverse weight order.
    ///
    /// Output register `g`, qword `l`, byte `7 - s` takes byte `8g + l` of weight `s`, input byte `16 s + 8g + l`.
    const fn gather_index(g: usize) -> [u8; 64] {
        let mut idx = [0u8; 64];
        let mut p = 0;
        while p < 64 {
            let (l, s) = (p / 8, 7 - p % 8);
            idx[p] = (16 * s + 8 * g + l) as u8;
            p += 1;
        }
        idx
    }

    /// The gathers of the two output registers.
    const GATHER: [[u8; 64]; 2] = [gather_index(0), gather_index(1)];

    /// The GFNI matrices of eight weights, one per output byte.
    ///
    /// Matrix `o` maps an input byte `x` to byte `o` of `sum_{s : bit s of x} w_s`.
    ///
    /// The affine instruction computes result bit `k` as the parity of `x` against matrix byte `7 - k`.
    /// So matrix byte `7 - k` has bit `s` set when bit `k` of byte `o` of `w_s` is set.
    ///
    /// ```text
    ///     1. gather     qword o  =  byte o of w_7, ..., w_0        (a byte transpose)
    ///     2. transpose  each qword as an 8x8 bit matrix           (an affine against the reversed identity)
    /// ```
    ///
    /// # Safety
    ///
    /// The CPU must have the target features this function enables.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi,gfni")]
    pub fn weight_matrices(w: &[F128; 8]) -> [u64; OUT_BYTES] {
        let v: [__m512i; 2] = std::array::from_fn(|i| simd::load(w, i));
        // Byte t of each qword is the unit vector 1 << (7 - t).
        let reversed_identity = _mm512_set1_epi64(0x0102_0408_1020_4080);
        let mut out = [0u64; OUT_BYTES];
        for (g, idx) in GATHER.iter().enumerate() {
            let q = _mm512_permutex2var_epi8(v[0], simd::load(idx, 0), v[1]);
            simd::store(&mut out, g, _mm512_gf2p8affine_epi64_epi8::<0>(reversed_identity, q));
        }
        out
    }

    /// The stages `first..first + log2(TILE)` of the input transpose of `CHUNKS`-byte rows, one tile of `TILE` registers
    /// at a time: register `r` is read through `load` and written back to `regs`.
    ///
    /// A stage swaps offset bit `s` with register bit `s + skew`, so a group of stages exchanges within the tiles
    /// of registers that differ only in that group's register bits.
    #[inline(always)]
    fn stages<const CHUNKS: usize, const TILE: usize>(
        input: &[Stage],
        first: usize,
        load: impl Fn(usize) -> __m512i,
        dst: *mut __m512i,
    ) {
        let skew = CHUNKS.trailing_zeros().saturating_sub(6) as usize;
        let (low, bits) = (first + skew, TILE.trailing_zeros() as usize);
        for t in 0..CHUNKS / TILE {
            // The tile's register `k` is register `base | k << low`.
            let base = ((t >> low) << (low + bits)) | (t & ((1 << low) - 1));
            let mut tile: [__m512i; TILE] = std::array::from_fn(|k| load(base | k << low));
            for i in 0..bits {
                // SAFETY: the module is compiled only with these target features enabled.
                unsafe { input[first + i].apply(1 << i, &mut tile) };
            }
            for (k, r) in tile.into_iter().enumerate() {
                // SAFETY: every register index is below CHUNKS, and `dst` holds CHUNKS registers.
                unsafe { dst.add(base | k << low).write(r) };
            }
        }
    }

    /// Phase 2, from one register per input byte: every output byte accumulates one affine product per input register.
    ///
    /// `next` is the block that follows, and its cache lines load two per input register pair.
    /// The pass is affine-bound, so the next block's fetch hides behind it, where a burst before the pass stalled.
    #[inline(always)]
    fn accumulate_into<const N: usize>(
        acc: &mut [__m512i; OUT_BYTES],
        regs: &[__m512i; N],
        matrices: &[[u64; OUT_BYTES]; N],
        next: *const u8,
    ) {
        // SAFETY: the module is compiled only with avx512f, avx512bw, avx512vbmi, and gfni enabled.
        unsafe {
            for (i, (pair, m)) in regs
                .as_chunks::<2>()
                .0
                .iter()
                .zip(matrices.as_chunks::<2>().0)
                .enumerate()
            {
                // A prefetch past the end of the data is harmless.
                _mm_prefetch::<_MM_HINT_T0>(next.wrapping_add(128 * i).cast());
                _mm_prefetch::<_MM_HINT_T0>(next.wrapping_add(128 * i + 64).cast());
                for o in 0..OUT_BYTES {
                    let g0 = _mm512_gf2p8affine_epi64_epi8::<0>(pair[0], _mm512_set1_epi64(m[0][o] as i64));
                    let g1 = _mm512_gf2p8affine_epi64_epi8::<0>(pair[1], _mm512_set1_epi64(m[1][o] as i64));
                    acc[o] = _mm512_ternarylogic_epi64::<0x96>(acc[o], g0, g1);
                }
            }
        }
    }

    /// Stages taking row-major rows of `2^c` bytes, 64 of them, to one register per input byte.
    fn input_stages(c: usize) -> Vec<Stage> {
        // Input address of a byte: bits 0..c are its byte j in the row, bits c..c+6 its row p.
        //
        //     in a register        offset = address bits 0..6     register = address bits 6..c+6
        //     after the stages     offset = p                     register = j, rotated when c > 6
        //
        // Stage s swaps offset bit s with register bit s + (c - 6 when c > 6).
        let n_stages = c.min(6);
        // Without a rotation, a short row leaves offset = (p high bits, then p low bits).
        let plain = |p: usize| {
            if c >= 6 {
                p
            } else {
                (p >> (6 - c)) | ((p & ((1 << (6 - c)) - 1)) << c)
            }
        };
        (0..n_stages)
            .map(|s| {
                let last = s + 1 == n_stages;
                Stage::swap(1 << s, |f| if last { plain(f) } else { f })
            })
            .collect()
    }

    /// The GFNI matrices and the input transpose.
    #[derive(Clone, Debug)]
    pub(super) struct Imp {
        /// `matrices[16 r + o]` maps register `r` of the input transpose to output byte `o`.
        matrices: Vec<u64>,
        /// Stages taking row-major bytes to one register per input byte.
        input: Vec<Stage>,
    }

    impl Imp {
        pub(super) fn new(weights: &[F128]) -> Self {
            let n_chunks = weights.len() / 8;
            let c = n_chunks.trailing_zeros() as usize;

            let bytes: &[[F128; 8]] = weights.as_chunks().0;
            // SAFETY: the module is compiled only with these target features enabled.
            let matrices = (0..n_chunks)
                .flat_map(|r| unsafe { weight_matrices(&bytes[byte_of_reg(c, r)]) })
                .collect();
            Self {
                matrices,
                input: input_stages(c),
            }
        }

        #[inline]
        pub(super) fn fold_block<const CHUNKS: usize>(&self, rows: &[[u8; CHUNKS]], out: &mut [F128; BLOCK]) {
            let acc = self.accumulate_rows(rows);
            store_f128(acc, out);
        }

        #[cfg(all(target_feature = "avx512f", target_feature = "vpclmulqdq"))]
        #[inline(never)]
        #[target_feature(enable = "avx512f,avx512bw,avx512vbmi,gfni")]
        pub(super) unsafe fn accum_block8_zmm(
            &self,
            mut tile: [__m512i; 8],
            acc: &mut [__m512i; OUT_BYTES],
            first: bool,
        ) {
                self.input[0].apply(1, &mut tile);
                self.input[1].apply(2, &mut tile);
                self.input[2].apply(4, &mut tile);

                let matrices: &[[u64; OUT_BYTES]; 8] = self
                    .matrices
                    .as_chunks::<OUT_BYTES>()
                    .0
                    .try_into()
                    .expect("eight matrices for CHUNKS=8");
                // Process 4 output bytes at a time so `tile[0..8]` (8 ZMMs) + `a0..a3` (4 ZMMs) fit with zero spills!
                for og in 0..4 {
                    let o0 = 4 * og;
                    let (mut a0, mut a1, mut a2, mut a3) = if first {
                        let p0 = tile[0];
                        let p1 = tile[1];
                        let m0 = &matrices[0];
                        let m1 = &matrices[1];
                        (
                            _mm512_xor_si512(
                                _mm512_gf2p8affine_epi64_epi8::<0>(p0, _mm512_set1_epi64(m0[o0] as i64)),
                                _mm512_gf2p8affine_epi64_epi8::<0>(p1, _mm512_set1_epi64(m1[o0] as i64)),
                            ),
                            _mm512_xor_si512(
                                _mm512_gf2p8affine_epi64_epi8::<0>(p0, _mm512_set1_epi64(m0[o0 + 1] as i64)),
                                _mm512_gf2p8affine_epi64_epi8::<0>(p1, _mm512_set1_epi64(m1[o0 + 1] as i64)),
                            ),
                            _mm512_xor_si512(
                                _mm512_gf2p8affine_epi64_epi8::<0>(p0, _mm512_set1_epi64(m0[o0 + 2] as i64)),
                                _mm512_gf2p8affine_epi64_epi8::<0>(p1, _mm512_set1_epi64(m1[o0 + 2] as i64)),
                            ),
                            _mm512_xor_si512(
                                _mm512_gf2p8affine_epi64_epi8::<0>(p0, _mm512_set1_epi64(m0[o0 + 3] as i64)),
                                _mm512_gf2p8affine_epi64_epi8::<0>(p1, _mm512_set1_epi64(m1[o0 + 3] as i64)),
                            ),
                        )
                    } else {
                        (acc[o0], acc[o0 + 1], acc[o0 + 2], acc[o0 + 3])
                    };
                    let start = usize::from(first);
                    for i in start..4 {
                        let p0 = tile[2 * i];
                        let p1 = tile[2 * i + 1];
                        let m0 = &matrices[2 * i];
                        let m1 = &matrices[2 * i + 1];
                        a0 = _mm512_ternarylogic_epi64::<0x96>(
                            a0,
                            _mm512_gf2p8affine_epi64_epi8::<0>(p0, _mm512_set1_epi64(m0[o0] as i64)),
                            _mm512_gf2p8affine_epi64_epi8::<0>(p1, _mm512_set1_epi64(m1[o0] as i64)),
                        );
                        a1 = _mm512_ternarylogic_epi64::<0x96>(
                            a1,
                            _mm512_gf2p8affine_epi64_epi8::<0>(p0, _mm512_set1_epi64(m0[o0 + 1] as i64)),
                            _mm512_gf2p8affine_epi64_epi8::<0>(p1, _mm512_set1_epi64(m1[o0 + 1] as i64)),
                        );
                        a2 = _mm512_ternarylogic_epi64::<0x96>(
                            a2,
                            _mm512_gf2p8affine_epi64_epi8::<0>(p0, _mm512_set1_epi64(m0[o0 + 2] as i64)),
                            _mm512_gf2p8affine_epi64_epi8::<0>(p1, _mm512_set1_epi64(m1[o0 + 2] as i64)),
                        );
                        a3 = _mm512_ternarylogic_epi64::<0x96>(
                            a3,
                            _mm512_gf2p8affine_epi64_epi8::<0>(p0, _mm512_set1_epi64(m0[o0 + 3] as i64)),
                            _mm512_gf2p8affine_epi64_epi8::<0>(p1, _mm512_set1_epi64(m1[o0 + 3] as i64)),
                        );
                    }
                    acc[o0] = a0;
                    acc[o0 + 1] = a1;
                    acc[o0 + 2] = a2;
                    acc[o0 + 3] = a3;
                }
        }

        #[cfg(all(target_feature = "avx512f", target_feature = "vpclmulqdq"))]
        #[inline(always)]
        pub(super) unsafe fn finish_f128x8(acc: &[__m512i; OUT_BYTES]) -> [crate::field::F128x8; 8] {
            unsafe {
                let c0 = transpose_coeff8([acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7]]);
                let c1 = transpose_coeff8([acc[8], acc[9], acc[10], acc[11], acc[12], acc[13], acc[14], acc[15]]);
                std::array::from_fn(|k| {
                    crate::field::F128x8::from_planes(
                        _mm512_unpacklo_epi64(c0[k], c1[k]),
                        _mm512_unpackhi_epi64(c0[k], c1[k]),
                    )
                })
            }
        }

        #[cfg(all(target_feature = "avx512f", target_feature = "vpclmulqdq"))]
        #[inline]
        pub(super) fn fold_block8_f128x8(&self, rows: &[u64; BLOCK]) -> [crate::field::F128x8; 8] {
            // SAFETY: this method is compiled only with avx512f, avx512bw, avx512vbmi, gfni, and vpclmulqdq enabled.
            unsafe {
                let mut tile: [__m512i; 8] =
                    std::array::from_fn(|r| _mm512_loadu_si512(rows.as_ptr().add(8 * r).cast()));
                self.input[0].apply(1, &mut tile);
                self.input[1].apply(2, &mut tile);
                self.input[2].apply(4, &mut tile);

                let matrices: &[[u64; OUT_BYTES]; 8] = self
                    .matrices
                    .as_chunks::<OUT_BYTES>()
                    .0
                    .try_into()
                    .expect("eight matrices for CHUNKS=8");
                let mut acc: [__m512i; OUT_BYTES] = std::array::from_fn(|o| {
                    let g0 = _mm512_gf2p8affine_epi64_epi8::<0>(tile[0], _mm512_set1_epi64(matrices[0][o] as i64));
                    let g1 = _mm512_gf2p8affine_epi64_epi8::<0>(tile[1], _mm512_set1_epi64(matrices[1][o] as i64));
                    _mm512_xor_si512(g0, g1)
                });
                for i in 1..4 {
                    let p0 = tile[2 * i];
                    let p1 = tile[2 * i + 1];
                    let m0 = &matrices[2 * i];
                    let m1 = &matrices[2 * i + 1];
                    for o in 0..OUT_BYTES {
                        let g0 = _mm512_gf2p8affine_epi64_epi8::<0>(p0, _mm512_set1_epi64(m0[o] as i64));
                        let g1 = _mm512_gf2p8affine_epi64_epi8::<0>(p1, _mm512_set1_epi64(m1[o] as i64));
                        acc[o] = _mm512_ternarylogic_epi64::<0x96>(acc[o], g0, g1);
                    }
                }
                let c0 = transpose_coeff8([acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7]]);
                let c1 = transpose_coeff8([acc[8], acc[9], acc[10], acc[11], acc[12], acc[13], acc[14], acc[15]]);
                std::array::from_fn(|k| {
                    crate::field::F128x8::from_planes(
                        _mm512_unpacklo_epi64(c0[k], c1[k]),
                        _mm512_unpackhi_epi64(c0[k], c1[k]),
                    )
                })
            }
        }

        /// Phases 1 and 2 of up to 64 rows: 16 registers of output bytes.
        #[inline(always)]
        fn accumulate_rows<const CHUNKS: usize>(&self, rows: &[[u8; CHUNKS]]) -> [__m512i; OUT_BYTES] {
            // The block that follows, for the prefetch.
            let next = rows.as_ptr().wrapping_add(BLOCK).cast();
            // A short block folds from a zero-padded copy.
            if rows.len() < BLOCK {
                let mut padded = [[0u8; CHUNKS]; BLOCK];
                padded[..rows.len()].copy_from_slice(rows);
                return self.fold_full::<CHUNKS>(&padded, next);
            }
            self.fold_full::<CHUNKS>(rows.try_into().expect("a full block"), next)
        }

        #[inline(always)]
        fn fold_full<const CHUNKS: usize>(
            &self,
            rows: &[[u8; CHUNKS]; BLOCK],
            next: *const u8,
        ) -> [__m512i; OUT_BYTES] {
            // Every register is written below only when at least one stage runs.
            const { assert!(CHUNKS.is_power_of_two() && CHUNKS >= 8, "a row is 8 to 128 bytes") };
            // Phase 1: CHUNKS registers of 64 bytes, row-major, then one register per input byte.
            let mut regs = MaybeUninit::<[__m512i; CHUNKS]>::uninit();
            let dst = regs.as_mut_ptr().cast::<__m512i>();
            let c = CHUNKS.trailing_zeros() as usize;
            // Stages run in groups of up to three, each group on tiles of registers that stay in registers.
            // The first group reads the rows, the next ones the registers the previous group wrote.
            let mut from = rows.as_ptr().cast::<__m512i>();
            for first in (0..c.min(6)).step_by(3) {
                // SAFETY: `from` holds CHUNKS registers, the rows or what the previous group wrote.
                let load = |r: usize| unsafe { from.add(r).read_unaligned() };
                match c.min(6) - first {
                    1 => stages::<CHUNKS, 2>(&self.input, first, load, dst),
                    2 => stages::<CHUNKS, 4>(&self.input, first, load, dst),
                    _ => stages::<CHUNKS, 8>(&self.input, first, load, dst),
                }
                from = dst;
            }
            // SAFETY: the first group wrote every register.
            self.accumulate::<CHUNKS>(unsafe { regs.assume_init_ref() }, next)
        }

        #[inline]
        pub(super) fn fold_columns<const CHUNKS: usize>(&self, cols: &[[u8; BLOCK]; CHUNKS], out: &mut [F128; BLOCK]) {
            const { assert!(CHUNKS.is_power_of_two() && CHUNKS >= 8, "a row is 8 to 128 bytes") };
            let c = CHUNKS.trailing_zeros() as usize;
            let matrices: &[[u64; OUT_BYTES]; CHUNKS] = self
                .matrices
                .as_chunks::<OUT_BYTES>()
                .0
                .try_into()
                .expect("a matrix per register");
            let mut acc = [from_words([0; 8]); OUT_BYTES];
            // SAFETY: the module is compiled only with avx512f, avx512bw, avx512vbmi, and gfni enabled.
            unsafe {
                for (i, m) in matrices.as_chunks::<2>().0.iter().enumerate() {
                    let p0 = simd::load(&cols[byte_of_reg(c, 2 * i)], 0);
                    let p1 = simd::load(&cols[byte_of_reg(c, 2 * i + 1)], 0);
                    for o in 0..OUT_BYTES {
                        let g0 = _mm512_gf2p8affine_epi64_epi8::<0>(p0, _mm512_set1_epi64(m[0][o] as i64));
                        let g1 = _mm512_gf2p8affine_epi64_epi8::<0>(p1, _mm512_set1_epi64(m[1][o] as i64));
                        acc[o] = _mm512_ternarylogic_epi64::<0x96>(acc[o], g0, g1);
                    }
                }
            }
            store_f128(acc, out);
        }

        /// Phase 2 of the block, from one register per input byte: 16 registers of output bytes.
        #[inline(always)]
        fn accumulate<const CHUNKS: usize>(&self, regs: &[__m512i; CHUNKS], next: *const u8) -> [__m512i; OUT_BYTES] {
            let mut acc = [from_words([0; 8]); OUT_BYTES];
            let matrices = self.matrices.as_chunks::<OUT_BYTES>().0;
            accumulate_into::<CHUNKS>(
                &mut acc,
                regs,
                matrices.try_into().expect("a matrix per register"),
                next,
            );
            acc
        }
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "gfni",
    not(all(target_feature = "avx512bw", target_feature = "avx512vbmi"))
))]
mod gfni256 {
    //! The GFNI fold on 256-bit registers (AVX2 and GFNI, without the AVX-512 kernel's byte permutes), for
    //! [`super::BitFold::fold_columns`], whose rows already come as byte columns:
    //!
    //! ```text
    //!     per 32 rows:  out byte o  +=  A[j][o] * (column j),  one affine instruction per column and output byte
    //!                   then a byte transpose of the 16 output-byte registers into 32 F128 values
    //! ```
    //!
    //! Sixteen registers hold eight accumulators at a time, so the columns are read twice. The row-major
    //! [`super::BitFold::fold_block`] keeps the byte tables.

    use core::arch::x86_64::*;

    use super::{BLOCK, F128};

    /// Bytes of an F128.
    const OUT_BYTES: usize = 16;

    /// The GFNI matrices, and the byte tables for the row-major fold.
    #[derive(Clone, Debug)]
    pub(super) struct Imp {
        /// `matrices[j][o]` maps byte `j` of a row to byte `o` of its weights' sum.
        matrices: Vec<[u64; OUT_BYTES]>,
        /// The byte tables of the row-major fold.
        lookup: super::portable::Imp,
    }

    /// Byte `o` of a weight.
    fn byte(w: F128, o: usize) -> u8 {
        (w.to_limbs()[o / 8] >> (8 * (o % 8))) as u8
    }

    /// The four words of a register.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn words(v: __m256i) -> [u64; 4] {
        let mut out = [0u64; 4];
        crate::store_at(&mut out, 0, v);
        out
    }

    impl Imp {
        pub(super) fn new(weights: &[F128]) -> Self {
            // The affine instruction reads result bit `k` off matrix byte `7 - k`: its bit `s` is bit `k` of byte `o`
            // of the weight of bit `s` of the input byte.
            let matrices = weights
                .as_chunks::<8>()
                .0
                .iter()
                .map(|w| {
                    std::array::from_fn(|o| {
                        (0..8).fold(0u64, |m, k| {
                            let row = (0..8).fold(0u8, |row, s| row | (byte(w[s], o) >> k & 1) << s);
                            m | u64::from(row) << (8 * (7 - k))
                        })
                    })
                })
                .collect();
            Self {
                matrices,
                lookup: super::portable::Imp::new(weights),
            }
        }

        #[inline]
        pub(super) fn fold_block<const CHUNKS: usize>(&self, rows: &[[u8; CHUNKS]], out: &mut [F128; BLOCK]) {
            self.lookup.fold_block(rows, out);
        }

        #[inline]
        pub(super) fn fold_columns<const CHUNKS: usize>(&self, cols: &[[u8; BLOCK]; CHUNKS], out: &mut [F128; BLOCK]) {
            assert_eq!(self.matrices.len(), CHUNKS);
            // SAFETY: AVX2 and GFNI are enabled at compile time (the module's cfg).
            unsafe { self.fold_columns_avx2(cols, out) }
        }

        #[target_feature(enable = "avx2", enable = "gfni")]
        fn fold_columns_avx2<const CHUNKS: usize>(&self, cols: &[[u8; BLOCK]; CHUNKS], out: &mut [F128; BLOCK]) {
            let mats: &[[u64; OUT_BYTES]; CHUNKS] = self.matrices.as_slice().try_into().expect("one per byte");
            for half in 0..2 {
                // Column `j`'s bytes of rows `32 half ..`.
                let col = |j: usize| -> __m256i { crate::load_at(&cols[j], 32 * half) };
                let mut acc = [_mm256_setzero_si256(); OUT_BYTES];
                for o0 in (0..OUT_BYTES).step_by(8) {
                    let mut a8 = [_mm256_setzero_si256(); 8];
                    for (j, m) in mats.iter().enumerate() {
                        let x = col(j);
                        for (o, a) in a8.iter_mut().enumerate() {
                            let g = _mm256_gf2p8affine_epi64_epi8::<0>(x, _mm256_set1_epi64x(m[o0 + o] as i64));
                            *a = _mm256_xor_si256(*a, g);
                        }
                    }
                    acc[o0..o0 + 8].copy_from_slice(&a8);
                }
                // acc[o] byte 16 l + p is byte o of row 32 half + 16 l + p.
                crate::bits::transpose_bytes16x16_per_lane256(&mut acc);
                for k in 0..16 {
                    let v = words(acc[k]);
                    for l in 0..2 {
                        out[32 * half + 16 * l + k] = F128::new(v[2 * l], v[2 * l + 1]);
                    }
                }
            }
        }
    }
}

/// The GFNI fold's byte-matrix products as nibble lookups on NEON, as `avx2` does them.
#[cfg(target_arch = "aarch64")]
mod neon {
    use core::arch::aarch64::*;

    use super::{BLOCK, F128};

    /// An entry of [`super::nibble_tables`].
    pub(super) type Nibbles = [[u8; 16]; 2];

    /// [`super::BitFold::fold_columns`]: per 32 rows and coefficient, eight output bytes summed over the input bytes,
    /// sixteen rows to a register, then gathered into words.
    ///
    /// # Safety
    /// NEON must be available, as it is on every aarch64 target.
    #[inline]
    pub(super) unsafe fn fold_columns<const CHUNKS: usize>(
        tables: &[Nibbles],
        cols: &[[u8; BLOCK]; CHUNKS],
        out: &mut [F128; BLOCK],
    ) {
        assert_eq!(tables.len(), 16 * CHUNKS);
        // `bytes[o][p]`: byte `o` of row `p`'s sum.
        let mut bytes = [[0u8; BLOCK]; 16];
        // SAFETY: NEON is available (the contract), and every load and store stays inside its 16- or 64-byte array.
        unsafe {
            let mask = vdupq_n_u8(0x0f);
            for k in 0..2 {
                for h in 0..2 {
                    let mut acc = [[vdupq_n_u8(0); 2]; 8];
                    for (col, tables) in cols.iter().zip(tables.as_chunks::<16>().0) {
                        let v = [vld1q_u8(col[32 * h..].as_ptr()), vld1q_u8(col[32 * h + 16..].as_ptr())];
                        let (lo, hi) = (v.map(|v| vandq_u8(v, mask)), v.map(|v| vshrq_n_u8::<4>(v)));
                        for (acc, t) in acc.iter_mut().zip(&tables[8 * k..8 * k + 8]) {
                            let (tl, th) = (vld1q_u8(t[0].as_ptr()), vld1q_u8(t[1].as_ptr()));
                            for ((acc, &lo), &hi) in acc.iter_mut().zip(&lo).zip(&hi) {
                                *acc = veorq_u8(*acc, veorq_u8(vqtbl1q_u8(tl, lo), vqtbl1q_u8(th, hi)));
                            }
                        }
                    }
                    for (i, acc) in acc.iter().enumerate() {
                        let row = &mut bytes[8 * k + i][32 * h..];
                        vst1q_u8(row.as_mut_ptr(), acc[0]);
                        vst1q_u8(row[16..].as_mut_ptr(), acc[1]);
                    }
                }
            }
        }
        for (p, o) in out.iter_mut().enumerate() {
            let limb = |k: usize| u64::from_le_bytes(std::array::from_fn(|i| bytes[8 * k + i][p]));
            *o = F128::new(limb(0), limb(1));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_rng::Rng;

    /// Every row width against the byte-table fold, the rows given as byte columns.
    #[test]
    fn fold_columns_matches_lookup() {
        fn check<const CHUNKS: usize>(rng: &mut Rng) {
            let weights: Vec<F128> = (0..8 * CHUNKS).map(|_| rng.ext()).collect();
            let (fold, tables) = (BitFold::new(&weights), lookup_tables(&weights));
            let rows: Vec<[u8; CHUNKS]> = (0..BLOCK)
                .map(|_| std::array::from_fn(|_| rng.next_u64() as u8))
                .collect();
            let cols: [[u8; BLOCK]; CHUNKS] = std::array::from_fn(|j| std::array::from_fn(|p| rows[p][j]));
            let mut out = [F128::ZERO; BLOCK];
            fold.fold_columns(&cols, &mut out);
            for (p, row) in rows.iter().enumerate() {
                assert_eq!(out[p], fold_row_lookup(&tables, row), "CHUNKS={CHUNKS}, row {p}");
            }
        }
        let mut rng = Rng::new(0xB17_F01D);
        check::<8>(&mut rng);
        check::<16>(&mut rng);
        check::<32>(&mut rng);
        check::<64>(&mut rng);
        check::<128>(&mut rng);
    }

    /// Rows of 16 bytes against the byte-table fold, full and short blocks.
    #[test]
    fn fold_block_matches_lookup() {
        let mut rng = Rng::new(0x0009_A12B);
        let weights: Vec<F128> = (0..128).map(|_| rng.ext()).collect();
        let (fold, tables) = (BitFold::new(&weights), lookup_tables(&weights));
        for len in [BLOCK, 5] {
            let rows: Vec<[u8; 16]> = (0..len)
                .map(|_| std::array::from_fn(|_| rng.next_u64() as u8))
                .collect();
            let mut out = [F128::ZERO; BLOCK];
            fold.fold_block(&rows, &mut out);
            for p in 0..len {
                assert_eq!(out[p], fold_row_lookup(&tables, &rows[p]), "len={len}, row {p}");
            }
            assert!(out[len..].iter().all(|o| *o == F128::ZERO));
        }
    }

    /// The byte tables against the definition: the sum of the weights of the set bits.
    #[test]
    fn lookup_matches_definition() {
        let mut rng = Rng::new(0x5E7_B175);
        let weights: Vec<F128> = (0..64).map(|_| rng.ext()).collect();
        let tables = lookup_tables(&weights);
        for _ in 0..64 {
            let row: [u8; 8] = std::array::from_fn(|_| rng.next_u64() as u8);
            // Bit s of the row is bit s % 8 of byte s / 8.
            let direct = (0..64)
                .filter(|s| (row[s / 8] >> (s % 8)) & 1 == 1)
                .map(|s| weights[s])
                .sum();
            assert_eq!(fold_row_lookup(&tables, &row), direct, "row={row:02x?}");
        }
    }
}
