//! Unpacked (`packBits = 0`, no RMFE) Keccak-f\[1600\] GKR prover for Shape B (`D = 3, S = 8`).
//!
//! Each layer eliminates the 47-scalar RMFE product polynomial and `s` challenge (`κ = 1`),
//! running `n_log + seg_log` normalized eq-mode rounds directly over the bit-sliced states:
//! - Pass 1 (rounds `0..4`): bit-sliced `k = 4` SVO (`3^4 = 81` ternary points) folded with [`BitFold`].
//! - Pass 2 (rounds `4..6`): streaming 16-bit byte-LUT materialization of 4-row quads into L2 cache
//!   (`one u64 word = one quad`) with `F128x8` / `Prod8` SIMD quad accumulation.
//! - Pass 3 (rounds `6..8`): 64-bit byte-LUT materialization of the `2^(y_vars - 6)`-row `F128x8`
//!   table (`52 MB` at `n_log = 14, S = 8`, reused across layers) + `Quad` accumulation.
//! - Pass 4 (rounds `8..y_vars`): repeated 4-to-1 (and final 2-to-1 if odd) `F128x8` quad folds.
//! - Local stage: 11 position sumcheck rounds with `κ = 1`, followed by `t[0..3]` and `β`; in shape B's `xy9` mode
//!   ([`UnpackedMode::xy9`], Lean `Lvm6KMultiLayerB`) nine row-local `(z, y)` rounds on the five columns of the
//!   state (equality mode at layer 0), then `b₁ … b₄` and a degree-4 `β` ([`local_rounds_xy9`]).
//!
//! Input opening skips the 4 low-bit instance rounds and runs only the `slot_log` slot rounds
//! directly on all `1 << slot_log` committed slots folded at `claim.point[..n_log]`.

use primitives::bit_fold::{BLOCK as ROWS, BitFold};
use primitives::bits::bit_transpose_64bytes_into;
use primitives::field::{Dot8, Dot8Raw, F64, F128, F128Unreduced, F128x8, Prod8, dot_base, dot_base4};
use primitives::hash::{RC, STATE_LANES};
use primitives::multilinear::{eq_table, interp, packed_eq, poly_eval};
use primitives::transcript::ProverState;
use verifier::keccak::{BITS, LANE_BITS, LOCAL_BITS, along, linear_transpose};

use crate::OutputClaim;
use crate::open::{Opening, Openings, WordOpening, le_bytes, prove_rounds, prove_rounds_ride};
use crate::protocol::{chi_weights, dot};
use crate::witness::{BLOCK_WORDS, LayerScratch, Shape, Witness, words};

const K_SVO: usize = 4;
const TERNARY_4: usize = 81;
/// Padded stride (`72` qwords = `576` B = 9 cache lines, coprime to 8 L1d sets) for `u_bits` in `svo4_sums`.
const U_STRIDE: usize = 72;
const VEC_ROW: usize = BITS / 8;
const LOCAL_CHUNK: usize = 64;
const CHUNK_VARS: usize = 8;
/// Minimum `y_vars` to use L2/L3-tiled Pass 3 (rounds 6..7) + Pass 4a (rounds 8..9) + Pass 4b (round-10 L3 table).
/// At `y_vars = 19` (§6.2 Tree), replaces the 200 MiB `src` + 50 MiB `dst` DRAM tables with a 12.5 MiB + 3.1 MiB L3 scratch.
const TILED_MIN_VARS: usize = 17;

/// For each Keccak lane `l < 25`, the base `F128x8` vector indices of `along(64*l, 1)` and `along(64*l, 2)`.
const SHIFTED_VECS: [(usize, usize); STATE_LANES] = {
    let mut out = [(0usize, 0usize); STATE_LANES];
    let mut l = 0;
    while l < STATE_LANES {
        let base = 5 * (l / 5);
        let l1 = (l % 5 + 1) % 5 + base;
        let l2 = (l % 5 + 2) % 5 + base;
        out[l] = (8 * l1, 8 * l2);
        l += 1;
    }
    out
};

/// True iff ternary index `t ∈ 0..81` has no digit equal to `2` (`∞`).
const IS_BINARY_T: [bool; TERNARY_4] = {
    let mut out = [false; TERNARY_4];
    let mut t = 0;
    while t < TERNARY_4 {
        out[t] = (t % 3 != 2) && ((t / 3) % 3 != 2) && ((t / 9) % 3 != 2) && (t / 27 != 2);
        t += 1;
    }
    out
};

/// Inline 4x-unrolled 64-byte ZMM zeroing for `u64` slices with an empty asm barrier defeating LLVM
/// LoopIdiomRecognize (`vzeroupper; callq memset`), with portable fallback on `v2`/`v4p`.
#[inline(always)]
fn zero_u64_inline(dst: &mut [u64]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    {
        use core::arch::x86_64::{__m512i, _mm512_setzero_si512, _mm512_storeu_si512};
        // SAFETY: `dst` is valid for `dst.len()` writable `u64`s and `avx512f` is enabled.
        unsafe {
            let z = _mm512_setzero_si512();
            let mut p = dst.as_mut_ptr();
            let mut n = dst.len();
            while n >= 32 {
                let zp = p.cast::<__m512i>();
                _mm512_storeu_si512(zp, z);
                _mm512_storeu_si512(zp.add(1), z);
                _mm512_storeu_si512(zp.add(2), z);
                _mm512_storeu_si512(zp.add(3), z);
                core::arch::asm!("", options(nostack, preserves_flags));
                p = p.add(32);
                n -= 32;
            }
            while n >= 8 {
                _mm512_storeu_si512(p.cast::<__m512i>(), z);
                core::arch::asm!("", options(nostack, preserves_flags));
                p = p.add(8);
                n -= 8;
            }
            while n > 0 {
                p.write(0);
                p = p.add(1);
                n -= 1;
            }
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
    {
        dst.fill(0);
    }
}

/// Allocate a zeroed `Vec<u64>` without triggering `vzeroupper; callq memset` inside AVX-512 workers.
#[inline(always)]
fn alloc_zeroed_u64_vec(len: usize) -> Vec<u64> {
    // SAFETY: `u64` is POD and `zero_u64_inline` writes all `len` entries before returning.
    let mut v: Vec<u64> = unsafe { primitives::uninit_vec(len) };
    zero_u64_inline(&mut v);
    v
}

/// Inline 4x-unrolled 64-byte ZMM zeroing for `F128` slices without `vzeroupper; callq memset`.
#[inline(always)]
fn zero_f128_inline(dst: &mut [F128]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    {
        use core::arch::x86_64::{__m512i, _mm512_setzero_si512, _mm512_storeu_si512};
        const {
            assert!(core::mem::size_of::<F128>() == 16);
        }
        // SAFETY: `F128` is 16-byte POD where all-zero is `F128::ZERO`, and `avx512f` is enabled.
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

/// Fill each `[F128x8; VEC_ROW]` row of `dst` with `src` using inline 4x-unrolled ZMM copies + asm barrier.
#[inline(always)]
fn fill_vec_rows_inline(dst: &mut [[F128x8; VEC_ROW]], src: &[F128x8; VEC_ROW]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    {
        use core::arch::x86_64::{__m512i, _mm512_loadu_si512, _mm512_storeu_si512};
        const ROW_BYTES: usize = core::mem::size_of::<[F128x8; VEC_ROW]>();
        const {
            assert!(ROW_BYTES.is_multiple_of(256));
        }
        let s_base = (src as *const [F128x8; VEC_ROW]).cast::<__m512i>();
        let chunks = ROW_BYTES / 256;
        for row in dst.iter_mut() {
            let d_base = (row as *mut [F128x8; VEC_ROW]).cast::<__m512i>();
            // SAFETY: `ROW_BYTES` is an exact multiple of 256 B; `row` and `src` are disjoint valid rows.
            unsafe {
                for c in 0..chunks {
                    let sp = s_base.add(4 * c);
                    let dp = d_base.add(4 * c);
                    let v0 = _mm512_loadu_si512(sp);
                    let v1 = _mm512_loadu_si512(sp.add(1));
                    let v2 = _mm512_loadu_si512(sp.add(2));
                    let v3 = _mm512_loadu_si512(sp.add(3));
                    _mm512_storeu_si512(dp, v0);
                    _mm512_storeu_si512(dp.add(1), v1);
                    _mm512_storeu_si512(dp.add(2), v2);
                    _mm512_storeu_si512(dp.add(3), v3);
                    core::arch::asm!("", options(nostack, preserves_flags));
                }
            }
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
    {
        dst.fill(*src);
    }
}

#[derive(Clone)]
pub(crate) struct UnpackedClaim {
    pub(crate) value: F128,
    /// `shape.n_log` instance coordinates followed by `shape.seg_log()` segment coordinates.
    pub(crate) point: Vec<F128>,
    pub(crate) weights: Vec<F128>,
}

struct Quad([F128; 6]);

impl Quad {
    fn at(&self, r: F128) -> (F128, F128) {
        let [f0, f1, q01, q02, q13, q0123] = self.0;
        let r2 = r.square();
        (
            f0 + r * (f0 + f1 + q01) + r2 * q01,
            q02 + r * (q02 + q13 + q0123) + r2 * q0123,
        )
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vbmi",
    target_feature = "gfni",
    target_feature = "vpclmulqdq"
))]
#[inline(always)]
fn use_svo5_wave4b() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LVM6_SVO5").as_deref() != Ok("0"))
}

/// Inline 4x-unrolled 64-byte ZMM zeroing with an empty asm memory barrier so LLVM LoopIdiomRecognize
/// cannot lower heap/scratch clears to `vzeroupper; callq memset`.
#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
#[inline(always)]
unsafe fn zero_zmm_64b(mut ptr: *mut core::arch::x86_64::__m512i, mut count: usize) {
    use core::arch::x86_64::{_mm512_setzero_si512, _mm512_storeu_si512};
    // SAFETY: caller guarantees `count` writable 64-byte lanes at `ptr`; avx512f is enabled.
    unsafe {
        let z = _mm512_setzero_si512();
        while count >= 4 {
            _mm512_storeu_si512(ptr, z);
            _mm512_storeu_si512(ptr.add(1), z);
            _mm512_storeu_si512(ptr.add(2), z);
            _mm512_storeu_si512(ptr.add(3), z);
            core::arch::asm!("", options(nostack, preserves_flags));
            ptr = ptr.add(4);
            count -= 4;
        }
        while count > 0 {
            _mm512_storeu_si512(ptr, z);
            core::arch::asm!("", options(nostack, preserves_flags));
            ptr = ptr.add(1);
            count -= 1;
        }
    }
}

/// Zero `count` contiguous `F128x8` elements in place without stack temporaries or `vzeroupper; callq memset`.
#[inline(always)]
unsafe fn zero_f128x8_raw(dst: *mut F128x8, count: usize) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    {
        const {
            assert!(core::mem::size_of::<F128x8>() == 128);
        }
        // SAFETY: `F128x8` is 128 B plain POD (`2 × __m512i`) where all-bits-zero is `F128x8::splat(ZERO)`.
        unsafe { zero_zmm_64b(dst.cast(), count * 2) };
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
    {
        let z = F128x8::splat(F128::ZERO);
        for i in 0..count {
            // SAFETY: caller guarantees `count` writable `F128x8` elements at `dst`.
            unsafe { dst.add(i).write(z) };
        }
    }
}

/// Heap-allocate `[F128x8; VEC_ROW]` (`25,600 B`) zeroed directly in place (zero stack memset / memcpy).
#[inline(always)]
fn alloc_zeroed_box_f128x8_row() -> Box<[F128x8; VEC_ROW]> {
    let mut b = Box::<[F128x8; VEC_ROW]>::new_uninit();
    // SAFETY: all `VEC_ROW` elements are initialized in place before `assume_init()`.
    unsafe {
        zero_f128x8_raw(b.as_mut_ptr().cast(), VEC_ROW);
        b.assume_init()
    }
}

/// Heap-allocate `n` zeroed `[F128x8; VEC_ROW]` rows directly in place (zero `25.6 KiB` stack temp / memcpy).
#[inline(always)]
fn alloc_zeroed_vec_f128x8_rows(n: usize) -> Vec<[F128x8; VEC_ROW]> {
    let mut v: Vec<[F128x8; VEC_ROW]> = Vec::with_capacity(n);
    // SAFETY: all `n * VEC_ROW` `F128x8` entries are initialized before `set_len(n)`.
    unsafe {
        zero_f128x8_raw(v.as_mut_ptr().cast(), n * VEC_ROW);
        v.set_len(n);
    }
    v
}

/// Heap-allocate `[[F128x8; 40]; 4]` (`20,480 B`) zeroed directly in place (zero stack memset / memcpy).
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vbmi",
    target_feature = "gfni",
    target_feature = "vpclmulqdq"
))]
#[inline(always)]
fn alloc_zeroed_box_row_y() -> Box<[[F128x8; 40]; 4]> {
    let mut b = Box::<[[F128x8; 40]; 4]>::new_uninit();
    // SAFETY: all `4 * 40` `F128x8` elements are initialized before `assume_init()`.
    unsafe {
        zero_f128x8_raw(b.as_mut_ptr().cast(), 4 * 40);
        b.assume_init()
    }
}

/// Heap-allocate `[[__m512i; 40]; BLOCK_WORDS]` (`163,840 B`) zeroed directly in place (zero stack memset / memcpy).
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vbmi",
    target_feature = "gfni",
    target_feature = "vpclmulqdq"
))]
#[inline(always)]
fn alloc_zeroed_box_tbuf_y() -> Box<[[core::arch::x86_64::__m512i; 40]; BLOCK_WORDS]> {
    let mut b = Box::<[[core::arch::x86_64::__m512i; 40]; BLOCK_WORDS]>::new_uninit();
    // SAFETY: all `BLOCK_WORDS * 40` ZMM lanes are initialized before `assume_init()`.
    unsafe {
        zero_zmm_64b(b.as_mut_ptr().cast(), BLOCK_WORDS * 40);
        b.assume_init()
    }
}

/// Heap-allocate `[[[__m512i; 16]; 5]; TERNARY_4]` (`414,720 B`) zeroed directly in place (zero stack memset / memcpy).
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vbmi",
    target_feature = "gfni",
    target_feature = "vpclmulqdq"
))]
#[inline(always)]
fn alloc_zeroed_box_acc_o() -> Box<[[[core::arch::x86_64::__m512i; 16]; 5]; TERNARY_4]> {
    let mut b = Box::<[[[core::arch::x86_64::__m512i; 16]; 5]; TERNARY_4]>::new_uninit();
    // SAFETY: all `TERNARY_4 * 5 * 16` ZMM lanes are initialized before `assume_init()`.
    unsafe {
        zero_zmm_64b(b.as_mut_ptr().cast(), TERNARY_4 * 5 * 16);
        b.assume_init()
    }
}

/// Materialize constant-block indicator rows directly into heap `Vec` storage without a `25,600 B` stack
/// temporary or `memcpy`.
fn build_same_rows(witness: &Witness, rounds: &[usize], zero: u64) -> Vec<[F128x8; VEC_ROW]> {
    if zero == 0 {
        return Vec::new();
    }
    let z_idx = zero.trailing_zeros() as usize;
    let mut same: Vec<[F128x8; VEC_ROW]> = Vec::with_capacity(rounds.len());
    let base_ptr = same.as_mut_ptr();
    for (idx, &r) in rounds.iter().enumerate() {
        let block = witness.layer(r, z_idx);
        // SAFETY: `idx < rounds.len() == same.capacity()`, and all `VEC_ROW` elements are written.
        unsafe {
            let row_ptr = base_ptr.add(idx).cast::<F128x8>();
            for v in 0..VEC_ROW {
                let vals: [F128; 8] = std::array::from_fn(|k| {
                    if words(block, 8 * v + k)[0] == 0 { F128::ZERO } else { F128::ONE }
                });
                row_ptr.add(v).write(F128x8::from_array(&vals));
            }
        }
    }
    // SAFETY: all `rounds.len()` rows were fully written above.
    unsafe { same.set_len(rounds.len()) };
    same
}

/// Reusable `F128x8` ping-pong table and weight buffers for `rounds 0..y_vars`.
struct UnpackedScratch {
    src: Vec<[F128x8; VEC_ROW]>,
    dst: Vec<[F128x8; VEC_ROW]>,
    w_vec: Box<[F128x8; VEC_ROW]>,
    wc_vec: Box<[F128x8; VEC_ROW]>,
}

impl UnpackedScratch {
    fn new(shape: Shape) -> Self {
        let y_vars = shape.n_log + shape.seg_log();
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "avx512vbmi",
            target_feature = "gfni",
            target_feature = "vpclmulqdq"
        ))]
        let rows = if y_vars >= 18 && use_svo5_wave4b() {
            1usize << (y_vars - 9)
        } else if y_vars >= TILED_MIN_VARS {
            1usize << (y_vars - 10)
        } else {
            1usize << (y_vars - 6)
        };
        #[cfg(not(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "avx512vbmi",
            target_feature = "gfni",
            target_feature = "vpclmulqdq"
        )))]
        let rows = if y_vars >= TILED_MIN_VARS {
            1usize << (y_vars - 10)
        } else {
            1usize << (y_vars - 6)
        };
        let dst_rows = (rows / 4).max(1);
        // SAFETY: `F128x8` is plain SIMD data; `build_table_and_quad_*` writes every row of `src`
        // before any read, and `fold4_and_sum` / the final fold write every read row of `dst`.
        let mut src = Vec::with_capacity(rows);
        let mut dst = Vec::with_capacity(dst_rows);
        unsafe {
            src.set_len(rows);
            dst.set_len(dst_rows);
        }
        Self {
            src,
            dst,
            w_vec: alloc_zeroed_box_f128x8_row(),
            wc_vec: alloc_zeroed_box_f128x8_row(),
        }
    }
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw")))]
#[inline(always)]
fn pack4(v: u64) -> u64 {
    (v | (v >> 15) | (v >> 30) | (v >> 45)) & 0xF
}

/// Expand one `u64` word (4 groups of 16 instances) into 81 4-bit ternary masks.
#[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw")))]
#[inline(always)]
pub(crate) fn expand_word_ternary4(w: u64) -> [u64; TERNARY_4] {
    const M0: u64 = 0x5555_5555_5555_5555;
    const M1: u64 = 0x1111_1111_1111_1111;
    const M2: u64 = 0x0101_0101_0101_0101;
    const M3: u64 = 0x0001_0001_0001_0001;

    let a0_0 = w & M0;
    let a0_1 = (w >> 1) & M0;
    let a0 = [a0_0, a0_1, a0_0 ^ a0_1];

    let mut a1 = [0u64; 9];
    for d0 in 0..3 {
        let x = a0[d0];
        let e = x & M1;
        let o = (x >> 2) & M1;
        a1[d0] = e;
        a1[d0 + 3] = o;
        a1[d0 + 6] = e ^ o;
    }

    let mut a2 = [0u64; 27];
    for idx in 0..9 {
        let x = a1[idx];
        let e = x & M2;
        let o = (x >> 4) & M2;
        a2[idx] = e;
        a2[idx + 9] = o;
        a2[idx + 18] = e ^ o;
    }

    let mut out = [0u64; TERNARY_4];
    for idx in 0..27 {
        let x = a2[idx];
        let e = x & M3;
        let o = (x >> 8) & M3;
        out[idx] = pack4(e);
        out[idx + 27] = pack4(o);
        out[idx + 54] = pack4(e ^ o);
    }
    out
}

/// Idea 082 Tier 5 (`pack-v19`): Hoisted toggle (`LVM6_PACK19_TERN=1|0`, default `1`).
/// Deletes all 52 algebraically dead `vpandq` masks (`m0/m1/m2`) in AVX-512 `ternary4` expansion
/// (`b0`/`b8` probes depend solely on bits `0..=7` and `8..=15` because max right-shift is `1+2+4=7 < 8`).
#[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw"))]
#[inline]
fn pack19_tern_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LVM6_PACK19_TERN").is_none_or(|v| v != "0"))
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw"))]
#[inline]
pub(crate) unsafe fn expand_u64x16_ternary4_avx512(
    w0: &[u64; 8],
    w1: Option<&[u64; 8]>,
    dst: &mut [u64],
    z: usize,
) {
    if pack19_tern_enabled() {
        unsafe { expand_u64x16_ternary4_avx512_nomask(w0, w1, dst, z) };
    } else {
        unsafe { expand_u64x16_ternary4_avx512_masked(w0, w1, dst, z) };
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw"))]
#[inline]
unsafe fn expand_u64x16_ternary4_avx512_nomask(
    w0: &[u64; 8],
    w1: Option<&[u64; 8]>,
    dst: &mut [u64],
    z: usize,
) {
    use core::arch::x86_64::*;
    unsafe {
        let v0 = _mm512_loadu_si512(w0.as_ptr().cast());
        let v1 = match w1 {
            Some(w) => _mm512_loadu_si512(w.as_ptr().cast()),
            None => _mm512_setzero_si512(),
        };
        let b0 = _mm512_set1_epi16(0x0001u16 as i16);
        let b8 = _mm512_set1_epi16(0x0100u16 as i16);

        let a0_1 = (_mm512_srli_epi16::<1>(v0), _mm512_srli_epi16::<1>(v1));
        let a0 = [
            (v0, v1),
            a0_1,
            (_mm512_xor_si512(v0, a0_1.0), _mm512_xor_si512(v1, a0_1.1)),
        ];

        let p = dst.as_mut_ptr().add(z);
        for (d0, &(x0, x1)) in a0.iter().enumerate() {
            let o1 = (_mm512_srli_epi16::<2>(x0), _mm512_srli_epi16::<2>(x1));
            let a1 = [
                (x0, x1),
                o1,
                (_mm512_xor_si512(x0, o1.0), _mm512_xor_si512(x1, o1.1)),
            ];
            for (d1, &(y0, y1)) in a1.iter().enumerate() {
                let i1 = d0 + 3 * d1;
                let o2 = (_mm512_srli_epi16::<4>(y0), _mm512_srli_epi16::<4>(y1));
                let a2 = [
                    (y0, y1),
                    o2,
                    (_mm512_xor_si512(y0, o2.0), _mm512_xor_si512(y1, o2.1)),
                ];
                for (d2, &(z0, z1)) in a2.iter().enumerate() {
                    let i2 = i1 + 9 * d2;
                    let le = _mm512_test_epi16_mask(z0, b0) as u64;
                    let he = _mm512_test_epi16_mask(z1, b0) as u64;
                    let lo = _mm512_test_epi16_mask(z0, b8) as u64;
                    let ho = _mm512_test_epi16_mask(z1, b8) as u64;
                    let me = le | (he << 32);
                    let mo = lo | (ho << 32);
                    *p.add(i2 * U_STRIDE) = me;
                    *p.add((i2 + 27) * U_STRIDE) = mo;
                    *p.add((i2 + 54) * U_STRIDE) = me ^ mo;
                }
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw"))]
#[inline]
unsafe fn expand_u64x16_ternary4_avx512_masked(
    w0: &[u64; 8],
    w1: Option<&[u64; 8]>,
    dst: &mut [u64],
    z: usize,
) {
    use core::arch::x86_64::*;
    unsafe {
        let v0 = _mm512_loadu_si512(w0.as_ptr().cast());
        let v1 = match w1 {
            Some(w) => _mm512_loadu_si512(w.as_ptr().cast()),
            None => _mm512_setzero_si512(),
        };
        let m0 = _mm512_set1_epi16(0x5555u16 as i16);
        let m1 = _mm512_set1_epi16(0x1111u16 as i16);
        let m2 = _mm512_set1_epi16(0x0101u16 as i16);
        let b0 = _mm512_set1_epi16(0x0001u16 as i16);
        let b8 = _mm512_set1_epi16(0x0100u16 as i16);

        let a0_0 = (_mm512_and_si512(v0, m0), _mm512_and_si512(v1, m0));
        let a0_1 = (
            _mm512_and_si512(_mm512_srli_epi16::<1>(v0), m0),
            _mm512_and_si512(_mm512_srli_epi16::<1>(v1), m0),
        );
        let a0 = [
            a0_0,
            a0_1,
            (_mm512_xor_si512(a0_0.0, a0_1.0), _mm512_xor_si512(a0_0.1, a0_1.1)),
        ];

        let p = dst.as_mut_ptr().add(z);
        for (d0, &(x0, x1)) in a0.iter().enumerate() {
            let e1 = (_mm512_and_si512(x0, m1), _mm512_and_si512(x1, m1));
            let o1 = (
                _mm512_and_si512(_mm512_srli_epi16::<2>(x0), m1),
                _mm512_and_si512(_mm512_srli_epi16::<2>(x1), m1),
            );
            let a1 = [
                e1,
                o1,
                (_mm512_xor_si512(e1.0, o1.0), _mm512_xor_si512(e1.1, o1.1)),
            ];
            for (d1, &(y0, y1)) in a1.iter().enumerate() {
                let i1 = d0 + 3 * d1;
                let e2 = (_mm512_and_si512(y0, m2), _mm512_and_si512(y1, m2));
                let o2 = (
                    _mm512_and_si512(_mm512_srli_epi16::<4>(y0), m2),
                    _mm512_and_si512(_mm512_srli_epi16::<4>(y1), m2),
                );
                let a2 = [
                    e2,
                    o2,
                    (_mm512_xor_si512(e2.0, o2.0), _mm512_xor_si512(e2.1, o2.1)),
                ];
                for (d2, &(z0, z1)) in a2.iter().enumerate() {
                    let i2 = i1 + 9 * d2;
                    let le = _mm512_test_epi16_mask(z0, b0) as u64;
                    let he = _mm512_test_epi16_mask(z1, b0) as u64;
                    let lo = _mm512_test_epi16_mask(z0, b8) as u64;
                    let ho = _mm512_test_epi16_mask(z1, b8) as u64;
                    let me = le | (he << 32);
                    let mo = lo | (ho << 32);
                    *p.add(i2 * U_STRIDE) = me;
                    *p.add((i2 + 27) * U_STRIDE) = mo;
                    *p.add((i2 + 54) * U_STRIDE) = me ^ mo;
                }
            }
        }
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vbmi",
    target_feature = "gfni",
    target_feature = "vpclmulqdq"
))]
#[inline]
unsafe fn expand_zmm2_ternary4_avx512(
    v0: core::arch::x86_64::__m512i,
    v1: core::arch::x86_64::__m512i,
    dst: &mut [u64],
    z: usize,
) {
    if pack19_tern_enabled() {
        unsafe { expand_zmm2_ternary4_avx512_nomask(v0, v1, dst, z) };
    } else {
        unsafe { expand_zmm2_ternary4_avx512_masked(v0, v1, dst, z) };
    }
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
#[target_feature(enable = "avx512f", enable = "avx512bw")]
unsafe fn expand_zmm2_ternary4_avx512_nomask(
    v0: core::arch::x86_64::__m512i,
    v1: core::arch::x86_64::__m512i,
    dst: &mut [u64],
    z: usize,
) {
    use core::arch::x86_64::*;
    unsafe {
        let b0 = _mm512_set1_epi16(0x0001u16 as i16);
        let b8 = _mm512_set1_epi16(0x0100u16 as i16);

        let a0_1 = (_mm512_srli_epi16::<1>(v0), _mm512_srli_epi16::<1>(v1));
        let a0 = [
            (v0, v1),
            a0_1,
            (_mm512_xor_si512(v0, a0_1.0), _mm512_xor_si512(v1, a0_1.1)),
        ];

        let p = dst.as_mut_ptr().add(z);
        for (d0, &(x0, x1)) in a0.iter().enumerate() {
            let o1 = (_mm512_srli_epi16::<2>(x0), _mm512_srli_epi16::<2>(x1));
            let a1 = [
                (x0, x1),
                o1,
                (_mm512_xor_si512(x0, o1.0), _mm512_xor_si512(x1, o1.1)),
            ];
            for (d1, &(y0, y1)) in a1.iter().enumerate() {
                let i1 = d0 + 3 * d1;
                let o2 = (_mm512_srli_epi16::<4>(y0), _mm512_srli_epi16::<4>(y1));
                let a2 = [
                    (y0, y1),
                    o2,
                    (_mm512_xor_si512(y0, o2.0), _mm512_xor_si512(y1, o2.1)),
                ];
                for (d2, &(z0, z1)) in a2.iter().enumerate() {
                    let i2 = i1 + 9 * d2;
                    let le = _mm512_test_epi16_mask(z0, b0) as u64;
                    let he = _mm512_test_epi16_mask(z1, b0) as u64;
                    let lo = _mm512_test_epi16_mask(z0, b8) as u64;
                    let ho = _mm512_test_epi16_mask(z1, b8) as u64;
                    let me = le | (he << 32);
                    let mo = lo | (ho << 32);
                    *p.add(i2 * U_STRIDE) = me;
                    *p.add((i2 + 27) * U_STRIDE) = mo;
                    *p.add((i2 + 54) * U_STRIDE) = me ^ mo;
                }
            }
        }
    }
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
#[target_feature(enable = "avx512f", enable = "avx512bw")]
unsafe fn expand_zmm2_ternary4_avx512_masked(
    v0: core::arch::x86_64::__m512i,
    v1: core::arch::x86_64::__m512i,
    dst: &mut [u64],
    z: usize,
) {
    use core::arch::x86_64::*;
    unsafe {
        let m0 = _mm512_set1_epi16(0x5555u16 as i16);
        let m1 = _mm512_set1_epi16(0x1111u16 as i16);
        let m2 = _mm512_set1_epi16(0x0101u16 as i16);
        let b0 = _mm512_set1_epi16(0x0001u16 as i16);
        let b8 = _mm512_set1_epi16(0x0100u16 as i16);

        let a0_0 = (_mm512_and_si512(v0, m0), _mm512_and_si512(v1, m0));
        let a0_1 = (
            _mm512_and_si512(_mm512_srli_epi16::<1>(v0), m0),
            _mm512_and_si512(_mm512_srli_epi16::<1>(v1), m0),
        );
        let a0 = [
            a0_0,
            a0_1,
            (_mm512_xor_si512(a0_0.0, a0_1.0), _mm512_xor_si512(a0_0.1, a0_1.1)),
        ];

        let p = dst.as_mut_ptr().add(z);
        for (d0, &(x0, x1)) in a0.iter().enumerate() {
            let e1 = (_mm512_and_si512(x0, m1), _mm512_and_si512(x1, m1));
            let o1 = (
                _mm512_and_si512(_mm512_srli_epi16::<2>(x0), m1),
                _mm512_and_si512(_mm512_srli_epi16::<2>(x1), m1),
            );
            let a1 = [
                e1,
                o1,
                (_mm512_xor_si512(e1.0, o1.0), _mm512_xor_si512(e1.1, o1.1)),
            ];
            for (d1, &(y0, y1)) in a1.iter().enumerate() {
                let i1 = d0 + 3 * d1;
                let e2 = (_mm512_and_si512(y0, m2), _mm512_and_si512(y1, m2));
                let o2 = (
                    _mm512_and_si512(_mm512_srli_epi16::<4>(y0), m2),
                    _mm512_and_si512(_mm512_srli_epi16::<4>(y1), m2),
                );
                let a2 = [
                    e2,
                    o2,
                    (_mm512_xor_si512(e2.0, o2.0), _mm512_xor_si512(e2.1, o2.1)),
                ];
                for (d2, &(z0, z1)) in a2.iter().enumerate() {
                    let i2 = i1 + 9 * d2;
                    let le = _mm512_test_epi16_mask(z0, b0) as u64;
                    let he = _mm512_test_epi16_mask(z1, b0) as u64;
                    let lo = _mm512_test_epi16_mask(z0, b8) as u64;
                    let ho = _mm512_test_epi16_mask(z1, b8) as u64;
                    let me = le | (he << 32);
                    let mo = lo | (ho << 32);
                    *p.add(i2 * U_STRIDE) = me;
                    *p.add((i2 + 27) * U_STRIDE) = mo;
                    *p.add((i2 + 54) * U_STRIDE) = me ^ mo;
                }
            }
        }
    }
}

pub(crate) fn ternary(b: usize) -> usize {
    (0..K_SVO).fold(0, |acc, k| acc + (b >> k & 1) * 3usize.pow(k as u32))
}

fn bind(
    ps: &mut ProverState,
    ride: &mut Option<&mut Ride<'_>>,
    coeffs: &[F128; 3],
    value: &mut F128,
    point: &mut Vec<F128>,
) -> F128 {
    // RF7: with a rider the round's message is the sum of the host's and the rider's; `value` stays the host's claim
    let challenge = match ride.as_deref_mut() {
        Some(r) => r.eq_round(ps, coeffs, *value),
        None => {
            ps.add_round_poly(coeffs, true);
            ps.sample()
        }
    };
    *value = poly_eval(coeffs, challenge);
    point.push(challenge);
    challenge
}

// ------------------------------------------------------------------ RF7, RF8: riders on the core's rounds (shape B)

/// RF8 (Lean `Lvm6.Ride.AccOut`): what the accumulator rider and its product tree leave, as the verifier derives it
/// from the core's rounds.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AccOut {
    pub lam: F128,
    /// The 41 host weights of rider rounds 0 … 40: `claim0.point ‖ ρ ‖ r_y ‖ c1.point`.
    pub hosts: Vec<F128>,
    /// The 43 round challenges `r` (rider order): `x16⁰ ‖ g9 ‖ x16 ‖ s2`.
    pub pt: Vec<F128>,
    /// The eight node values as sent, and the node point `z`.
    pub nodes: [F128; 8],
    pub node_z: Vec<F128>,
    /// The leaf point `z*` (7) and the leaf claim `ℓ`.
    pub zs: Vec<F128>,
    pub leaf: F128,
    /// Layer 0's carry `K0` and the rider's multiplier in it, `m0 = ρ_Φ·C_pow⁻¹` (dev).
    pub k0: F128,
    pub m0: F128,
}

/// RF7 dev: what [`walk_core_ride`] derives.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RideWalk {
    pub c_tot: F128,
    /// `x* = x16 ‖ x5`, `γ`, `r_y = y4 ‖ y9 ‖ y8`, `A, B, C` and `w_fin` as read.
    pub x_star: Vec<F128>,
    pub gamma: F128,
    pub r_y: Vec<F128>,
    pub abc: [F128; 3],
    pub w_fin: F128,
    /// The carries `K₁, K₂` (RF8: `K₁` after `treeEnd` B) and the three layer claims' values.
    pub carries: [F128; 2],
    pub layer_values: [F128; 3],
    /// The slot rounds' end value `V_end` (the combined claim before `w_fin`).
    pub v_end: F128,
    /// The input end's bit claim: its point (the last layer's instance point, then the slot point) and its value
    /// `V_end + ρ₃·ρ₂·ρ_w·w_fin`.
    pub point: Vec<F128>,
    pub v_sp: F128,
    pub w_sp: Vec<F128>,
    /// RF8: the accumulator rider's outputs, and `phi(r)` as the walk evaluated it.
    pub acc: AccOut,
    pub phi: F128,
}

/// RF8 (Lean `ne01`): no element of `l` is 0 or 1.
pub fn ne01(l: &[F128]) -> bool {
    l.iter().all(|&x| x != F128::ZERO && x != F128::ONE)
}

/// RF8 (Lean `mle8`): `Σ_{j<8} eqAt z j · n_j`.
pub fn mle8(n: &[F128; 8], z: &[F128]) -> F128 {
    assert_eq!(z.len(), 3);
    eq_table(z).iter().zip(n).fold(F128::ZERO, |a, (&e, &v)| a + e * v)
}

/// `eq(z, s) = Π_i (1 + z_i + s_i)` (Lean `eqEvalF`).
fn eq_pt(z: &[F128], s: &[F128]) -> F128 {
    assert_eq!(z.len(), s.len());
    z.iter().zip(s).fold(F128::ONE, |a, (&x, &y)| a * (F128::ONE + x + y))
}

/// Q20 (Lean `WeightedRoot`): `(a, b) = (√(1 + z), √z)`, so `a² = 1 + z`, `b² = z` and `a + b = 1`.
fn endpoint_roots(z: F128) -> (F128, F128) {
    let b = (0..127).fold(z, |x, _| x.square());
    (F128::ONE + b, b)
}

/// Q20 (Lean `WeightedFamily.tensor`): the homogeneous form `q₀D² + q₁D(bt) + q₂(bt)²`, `D = a + t`, of the
/// equality-weighted quadratic `q`; its Boolean values are `(1 + z)·q(0)` and `z·q(1)`.
fn homogeneous_round(z: F128, q: [F128; 3]) -> [F128; 3] {
    let (a, b) = endpoint_roots(z);
    [a.square() * q[0], a * b * q[1], poly_eval(&q, b)]
}

/// Q20 (Lean `WeightedBoundary`): the raw challenge `r` gives the scale `(a + r)²` and the warped coordinate
/// `b·r/(a + r)`; `None` at the singular challenge `r = a`.
fn bound_coordinate(z: F128, r: F128) -> Option<(F128, F128)> {
    let (a, b) = endpoint_roots(z);
    let scale = a + r;
    (!scale.is_zero()).then(|| (scale.square(), b * r * scale.inv()))
}

/// RF7, RF8 dev (`LVM6_B_CHECK`; never on a timed path): shape B's §6.3 core with riders as its verifier walks it
/// (Lean `kHead6MultiA` = `layer0A`, `layer1A`, `layer2A`, then `spongeEndA`; DESIGN-RF8 §2), from the part's own
/// messages alone: `scalars` its `E` items' values and `draws` its groups' draws, both in `BODY` order; `r` the
/// caller's instance point and `sl = r_seg ‖ r_x ‖ r_y` its start point; `y_a`, `y_b` the two accumulator values
/// (`HDR.accIn.y` and the scalar sent after `HDR`); `phi` the verifier's `Φ_Q ∘ π`. Nothing here is the prover's:
/// every claim is derived as the verifier derives it (the constant coefficient of an equality-mode round, the linear
/// one of a plain round, the carries of the tails, the boundaries of the accumulator rider and of its tree).
#[allow(clippy::too_many_arguments)]
pub fn walk_core_ride(
    shape: Shape,
    r: &[F128],
    sl: &[F128],
    scalars: &[F128],
    draws: &[F128],
    y_a: F128,
    y_b: F128,
    phi: &dyn Fn(&[F128]) -> F128,
) -> Result<RideWalk, String> {
    struct W<'a> {
        s: std::slice::Iter<'a, F128>,
        d: std::slice::Iter<'a, F128>,
    }
    impl W<'_> {
        fn e(&mut self) -> Result<F128, String> {
            self.s.next().copied().ok_or_else(|| "the core's scalars end early".to_string())
        }
        fn g(&mut self) -> Result<F128, String> {
            self.d.next().copied().ok_or_else(|| "the core's draws end early".to_string())
        }
        /// Equality-mode rounds at `point`: `(c₁, c₂)` read, `c₀ = claim + r_i·(c₁ + c₂)`.
        fn eq_rounds(&mut self, point: &[F128], mut claim: F128) -> Result<(F128, Vec<F128>), String> {
            let mut cs = Vec::with_capacity(point.len());
            for &ri in point {
                let (c1, c2) = (self.e()?, self.e()?);
                let c = self.g()?;
                claim = poly_eval(&[claim + ri * (c1 + c2), c1, c2], c);
                cs.push(c);
            }
            Ok((claim, cs))
        }
        /// Plain rounds of degree `deg` (2 or 3): the linear coefficient is `claim` plus the higher ones.
        fn plain_rounds(&mut self, n: usize, deg: usize, mut claim: F128) -> Result<(F128, Vec<F128>), String> {
            let mut cs = Vec::with_capacity(n);
            for _ in 0..n {
                let c0 = self.e()?;
                let hi: Vec<F128> = (0..deg - 1).map(|_| self.e()).collect::<Result<_, _>>()?;
                let c = self.g()?;
                let c1 = hi.iter().fold(claim, |a, &x| a + x);
                let coeffs: Vec<F128> = [c0, c1].into_iter().chain(hi).collect();
                claim = poly_eval(&coeffs, c);
                cs.push(c);
            }
            Ok((claim, cs))
        }
        /// A tree layer's end (Lean `treeEnd`; `last`: `treeLast`): `t₀, t₁` read, `ρ'` drawn, and (not `last`) the
        /// next join `σ`. Returns `eq(z, s)·t₀·t₁`, the next claim `(1 + ρ')·t₀ + ρ'·t₁`, the next point and `σ`.
        fn tree_end(&mut self, z: &[F128], s: &[F128], last: bool) -> Result<(F128, F128, Vec<F128>, F128), String> {
            let (t0, t1) = (self.e()?, self.e()?);
            let rho = self.g()?;
            let sigma = if last { F128::ZERO } else { self.g()? };
            let mut zn = s.to_vec();
            zn.push(rho);
            Ok((eq_pt(z, s) * t0 * t1, (F128::ONE + rho) * t0 + rho * t1, zn, sigma))
        }
    }
    let (n_log, seg_log) = (shape.n_log, shape.seg_log());
    if r.len() != n_log || sl.len() != seg_log + 6 || shape.depth != 4 || seg_log != 3 {
        return Err(format!("the core's shape: {} instance and {} start coordinates, depth {}", r.len(), sl.len(), shape.depth));
    }
    let (seg, rx, ry) = (&sl[..seg_log], &sl[seg_log..seg_log + 3], &sl[seg_log + 3..]);
    let iota = |step: usize, point: &[F128], weights: &[F128]| -> F128 {
        let seg_eq = sponge_segment_weights(shape, &point[n_log..]);
        (0..shape.segments()).fold(F128::ZERO, |acc, m| {
            let rc = RC[shape.round(m, step) - 1];
            acc + seg_eq[m] * (0..64).filter(|z| (rc >> z) & 1 == 1).fold(F128::ZERO, |a, z| a + weights[z])
        })
    };
    // the weight columns at the nine `(z, y)` challenges (Lean `WtF5`)
    let wcol = |weights: &[F128], p: &[F128]| -> [F128; 5] {
        let eq = eq_table(p);
        std::array::from_fn(|x| {
            (0..5).fold(F128::ZERO, |a, y| (0..64).fold(a, |a, z| a + eq[64 * y + z] * weights[64 * (x + 5 * y) + z]))
        })
    };
    let poly5 = |b: &[F128; 5], beta: F128| b[0] + beta * (b[1] + beta * (b[2] + beta * (b[3] + beta * b[4])));
    let next_weights = |p: &[F128], beta: F128| linear_transpose(&xy9_batch_weights(p, beta));
    let mut w = W { s: scalars.iter(), d: draws.iter() };

    // layer 0 (Lean `layer0A`), from the first claim `(c_tot, r ‖ r_seg, firstWeightsXYF r_x r_y)`: the guard, λ,
    // ρ_Φ; sixteen equality-mode rounds at the claim's point on `value + ι + ρ_Φ·(y_A + λ·y_B)`; nine at `ρ ‖ r_y` on
    // `V·C_pow⁻¹`; `E(5)`, β₀
    let c_tot = w.e()?;
    let lanes_eq = xy9_lane_weights(rx, ry);
    let weights0: Vec<F128> = (0..BITS).map(|j| lanes_eq[j / 64] * F128::new(1 << (j % 64), 0)).collect();
    let point0 = [r, seg].concat();
    if !ne01(&point0) || !ne01(ry) {
        return Err("layer 0: an equality coordinate is 0 or 1".into());
    }
    let lam = w.g()?;
    let rho_phi = w.g()?;
    let (v16, p1) = w.eq_rounds(&point0, c_tot + iota(0, &point0, &weights0) + rho_phi * (y_a + lam * y_b))?;
    let rho_y: Vec<F128> = XY9_RHO_POW.iter().map(|&v| F128::new(v, 0)).chain(ry.iter().copied()).collect();
    let c_inv = F128::new(XY9_C_POW_INV, 0);
    let (v9, g9) = w.eq_rounds(&rho_y, v16 * c_inv)?;
    let ex = eq_table(rx);
    let wx0: [F128; 5] = std::array::from_fn(|x| ex[x]);
    let b0: [F128; 5] = [w.e()?, w.e()?, w.e()?, w.e()?, w.e()?];
    let beta0 = w.g()?;
    let k0 = v9 + xy9_chi_sum(&wx0, &b0);
    let m0 = rho_phi * c_inv;
    let (c1_value, c1_weights) = (poly5(&b0, beta0), next_weights(&g9, beta0));

    // layer 1 (Lean `layer1A`): the guard; τ', μ, ρ₁; sixteen equality-mode rounds at `p₁`; two plain cubic rounds;
    // accEnd; three cubic rounds; A, B, C, γ, ρ_w; treeEnd A; four cubic rounds; `E(5)`, β₁; treeEnd B on the carry
    if !ne01(&p1) {
        return Err("layer 1: an equality coordinate is 0 or 1".into());
    }
    let tau: Vec<F128> = (0..RIDE_TAU).map(|_| w.g()).collect::<Result<_, _>>()?;
    let mu = w.g()?;
    let rho1 = w.g()?;
    let (v16, x16) = w.eq_rounds(&p1, c1_value + iota(1, &p1, &c1_weights) + rho1 * k0)?;
    let (v2, s2) = w.plain_rounds(2, 3, v16)?;
    let pt = [&p1[..], &g9[..], &x16[..], &s2[..]].concat();
    let mut nodes = [F128::ZERO; 8];
    for n in &mut nodes {
        *n = w.e()?;
    }
    let node_z = vec![w.g()?, w.g()?, w.g()?];
    let sigma_a = w.g()?;
    let phi_r = phi(&pt);
    let (na, nb) = (nodes[0] * nodes[2] * nodes[4] * nodes[6], nodes[1] * nodes[3] * nodes[5] * nodes[7]);
    let v = v2 + rho1 * m0 * (phi_r * (na + lam * nb)) + sigma_a * mle8(&nodes, &node_z);
    let (v5, s3) = w.plain_rounds(RIDE_TAU - 2, 3, v)?;
    let abc = [w.e()?, w.e()?, w.e()?];
    let gamma = w.g()?;
    let rho_w = w.g()?;
    let x5 = [&s2[..], &s3[..]].concat();
    let v = v5 + mu * (eq_pt(&tau, &x5) * (abc[0] * abc[1] + abc[2])) + rho_w * (abc[0] + gamma * abc[1] + gamma * gamma * abc[2]);
    let (end, next, z4, sigma_b) = w.tree_end(&node_z, &s3, false)?;
    let v = v + sigma_a * end + sigma_b * next;
    let (v9, s4) = w.plain_rounds(9 - RIDE_TAU, 3, v)?;
    let b1: [F128; 5] = [w.e()?, w.e()?, w.e()?, w.e()?, w.e()?];
    let beta1 = w.g()?;
    let zy1 = [&x5[..], &s4[..]].concat();
    let k = v9 + xy9_chi_sum(&wcol(&c1_weights, &zy1), &b1);
    let (c2_value, c2_weights) = (poly5(&b1, beta1), next_weights(&zy1, beta1));
    let (end, next, z5, sigma_c) = w.tree_end(&z4, &s4, false)?;
    let k1 = k + sigma_b * end + sigma_c * next;

    // layer 2 (Lean `layer2A`): ρ₂; sixteen equality-mode rounds at layer 1's point; five plain cubic rounds;
    // treeEnd C; four cubic rounds; `E(5)`, β₂
    let rho2 = w.g()?;
    let (v16, x16b) = w.eq_rounds(&x16, c2_value + iota(2, &x16, &c2_weights) + rho2 * k1)?;
    let (v5, s5) = w.plain_rounds(5, 3, v16)?;
    let (end, next, z6, sigma_d) = w.tree_end(&z5, &s5, false)?;
    let v = v5 + rho2 * sigma_c * end + sigma_d * next;
    let (v9, s4b) = w.plain_rounds(4, 3, v)?;
    let b2: [F128; 5] = [w.e()?, w.e()?, w.e()?, w.e()?, w.e()?];
    let beta2 = w.g()?;
    let y9 = [&s5[..], &s4b[..]].concat();
    let k2 = v9 + xy9_chi_sum(&wcol(&c2_weights, &y9), &b2);
    let c3_value = poly5(&b2, beta2);

    // The fourth layer carries the last two tree rounds and eight wiring rounds.
    let rho3 = w.g()?;
    let weights3 = next_weights(&y9, beta2);
    let (v16, x_last) = w.eq_rounds(&x16b, c3_value + iota(3, &x16b, &weights3) + rho3 * k2)?;
    let (v2, t2) = w.plain_rounds(2, 3, v16)?;
    let (end, leaf, zs, _) = w.tree_end(&z6, &[&s4b[..], &t2[..]].concat(), true)?;
    let (v8, t6) = w.plain_rounds(6, 3, v2 + rho3 * sigma_d * end)?;
    let w_fin = w.e()?;
    let (v_end, last_y) = w.plain_rounds(1, 3, v8 + rho3 * rho2 * rho_w * w_fin)?;
    let y8 = [&t2[..], &t6[..]].concat();
    let y_last = [&y8[..], &last_y[..]].concat();
    let wx = wcol(&weights3, &y_last);
    let mut last_b = [F128::ZERO, w.e()?, w.e()?, w.e()?, w.e()?];
    let divisor = wx[0] + wx[3] * (F128::ONE + last_b[4]) + wx[4] * last_b[1];
    if divisor == F128::ZERO { return Err("fourth layer tail has zero first-column coefficient".into()); }
    last_b[0] = (v_end + xy9_chi_sum(&wx, &last_b)) * divisor.inv();
    let beta3 = w.g()?;
    if w.s.next().is_some() || w.d.next().is_some() { return Err("four-layer schedule length".into()); }
    Ok(RideWalk {
        c_tot, x_star: [&x16[..], &x5[..]].concat(), gamma, r_y: [&s4[..], &y9[..], &y8[..]].concat(),
        abc, w_fin, carries: [k1, k2], layer_values: [c1_value, c2_value, c3_value],
        v_end, point: x_last, v_sp: poly5(&last_b, beta3), w_sp: next_weights(&y_last, beta3),
        acc: AccOut { lam, hosts: [&point0[..], &rho_y[..], &p1[..]].concat(), pt, nodes, node_z, zs, leaf, k0, m0 },
        phi: phi_r,
    })
}

/// RF7: the zerocheck's rounds (`X_VARS + 1`: a layer's instance rounds and then [`RIDE_TAU`] of its `(z, y)` rounds).
pub const RIDE_ZC: usize = 21;
/// RF7: the zerocheck's coordinates drawn fresh (`τ'`); the others are the previous layer's instance challenges.
pub const RIDE_TAU: usize = 5;
/// RF7: the wiring's rounds (`Y_VARS`: `9 − RIDE_TAU` of layer 1's `(z, y)` rounds, layer 2's nine, the eight slot
/// rounds).
pub const RIDE_W: usize = 21;
/// RF8: the accumulator sumcheck's rounds (`PHI_VARS`: layer 0's 25 equality-mode rounds, layer 1's 16 and its first
/// two cubic rounds), of which the first [`RIDE_ACC_EQ`] have an equality-mode host.
pub const RIDE_ACC: usize = 43;
pub const RIDE_ACC_EQ: usize = 41;

/// RF7 (Lean `Lvm6.KBB.layer1R`, `layer2R`, `spongeEndR`, `Lvm6.Ride.RideOut`): what a ride leaves for the typed
/// end, as the verifier derives it from the core's rounds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RideOut {
    /// `x* = x16 ‖ x5` (the zerocheck's point `r_x ‖ t_x`): layer 1's instance challenges, then its first
    /// [`RIDE_TAU`] `(z, y)` challenges.
    pub x_star: Vec<F128>,
    pub gamma: F128,
    /// `r_y = y4 ‖ y9 ‖ y8` (the wiring's point): layer 1's last `(z, y)` challenges, layer 2's, the slot rounds'.
    pub r_y: Vec<F128>,
    /// `A, B, C` at `x*`, as the rider gave them.
    pub abc: [F128; 3],
    /// The wiring's end value, as the rider gave it.
    pub w_fin: F128,
    /// `τ = p₁ ‖ τ'`, `μ`, and `ρ_w, ρ₂, ρ₃` (dev checks).
    pub tau: Vec<F128>,
    pub mu: F128,
    pub rho: Vec<F128>,
    /// RF8: the accumulator rider's outputs.
    pub acc: AccOut,
}

/// RF7: the host's side of a ride. The rider's zerocheck rides layer 1's sixteen instance rounds (equality mode at
/// the same point, so the two normalised quadratics add) and its first [`RIDE_TAU`] `(z, y)` rounds (plain cubic: the
/// rider's round carries its own equality factor); the wiring rides the plain rounds left (layer 1's last `(z, y)`
/// rounds, layer 2's nine, the eight slot rounds) and waits as a constant through layer 2's instance rounds.
/// `comb` is the combined claim as the verifier holds it; the host's own claim stays with the host.
///
/// RF8 (DESIGN-RF8 §2): the accumulator sumcheck rides layer 0's 25 equality-mode rounds, layer 1's sixteen and its
/// first two cubic rounds (its round polynomial is quadratic in both modes: on an equality-mode host of weight `τ`
/// its own equality factor is rescaled, so `(1 + τ)·R(0) + τ·R(1)` is its claim, as the host's is); the product tree
/// of its end claim rides the plain rounds after it (layer A on layer 1's cubic rounds 3–5, B on 6–9, C on layer
/// 2's 1–5, D on 6–9 and on the first two slot rounds, which become cubic).
pub(crate) struct Ride<'a> {
    rider: &'a mut dyn fiat_shamir::Rider<F128>,
    /// 0, 1, 2: the layer; 3: the slot rounds.
    stage: usize,
    /// `μ`: the zerocheck's scalar.
    mu: F128,
    /// The zerocheck's normalised claim, its rounds done, and `Π (1 + τ'_i + x5_i)` over its plain rounds done.
    zc_claim: F128,
    zc_done: usize,
    zc_eq: F128,
    /// The wiring's claim (unscaled), its rounds done, and its scalar (`ρ_w`, `ρ_w·ρ₂`, `ρ_w·ρ₂·ρ₃`).
    w_claim: F128,
    w_mul: F128,
    /// RF8: the accumulator sumcheck's claim `P_k`, its rounds done, and its scalar (`ρ_Φ`, `m0`, `ρ₁·m0`).
    a_claim: F128,
    a_done: usize,
    a_mul: F128,
    /// RF8: the tree: the layer in progress (0: none yet; 1 … 4: A … D; 5: done), its point `z`, the challenges bound
    /// so far, the layer sumcheck's claim and its scalar (`σ_A`; `σ_B`; `σ_C`, `ρ₂·σ_C`; `σ_D`, `ρ₃·σ_D`).
    t_layer: usize,
    t_z: Vec<F128>,
    t_s: Vec<F128>,
    t_claim: F128,
    t_mul: F128,
    /// Q20: the product of the scales `(a_i + c_i)^2` of the tree layer's warped coordinates so far (the homogeneous
    /// round's `eq` factor; Lean `WeightedFamily`, `treeRound_family`).
    t_scale: F128,
    /// The combined claim; between a layer's tail and the next stage's start, the carry `K`.
    comb: F128,
    /// Dev (`LVM6_B_TAMPER` = `A`, `b0`, `wfin`; RF8: `node`, `tend`, `b0L0`): that sent scalar plus one, everything
    /// else honest (the transcript stays consistent and the verifier must reject at its terminal check).
    tamper: Option<&'static str>,
    tampered: bool,
    out: RideOut,
}

impl<'a> Ride<'a> {
    fn new(rider: &'a mut dyn fiat_shamir::Rider<F128>) -> Self {
        let tamper = match std::env::var("LVM6_B_TAMPER").as_deref() {
            Ok("A") => Some("A"),
            Ok("b0") => Some("b0"),
            Ok("wfin") => Some("wfin"),
            Ok("node") => Some("node"),
            Ok("tend") => Some("tend"),
            Ok("b0L0") => Some("b0L0"),
            _ => None,
        };
        Self {
            rider,
            stage: 0,
            mu: F128::ZERO,
            zc_claim: F128::ZERO,
            zc_done: 0,
            zc_eq: F128::ONE,
            w_claim: F128::ZERO,
            w_mul: F128::ZERO,
            a_claim: F128::ZERO,
            a_done: 0,
            a_mul: F128::ZERO,
            t_layer: 0,
            t_z: Vec::new(),
            t_s: Vec::new(),
            t_claim: F128::ZERO,
            t_mul: F128::ZERO,
            t_scale: F128::ONE,
            comb: F128::ZERO,
            tamper,
            tampered: false,
            out: RideOut {
                x_star: Vec::with_capacity(RIDE_ZC),
                gamma: F128::ZERO,
                r_y: Vec::with_capacity(RIDE_W),
                abc: [F128::ZERO; 3],
                w_fin: F128::ZERO,
                tau: Vec::new(),
                mu: F128::ZERO,
                rho: Vec::with_capacity(3),
                acc: AccOut::default(),
            },
        }
    }

    /// A one-bit group `G(1)`: its nonce and draw.
    fn g1(ps: &mut ProverState) -> F128 {
        ps.grind(1);
        ps.sample()
    }

    /// The scalar `x`, or (dev) `x + 1` if `LVM6_B_TAMPER` names it.
    fn tampering(&mut self, what: &str, x: F128) -> F128 {
        if self.tamper == Some(what) && !self.tampered {
            self.tampered = true;
            eprintln!("ride: TAMPERED message ({what})");
            return x + F128::ONE;
        }
        x
    }

    /// A bookkeeping identity of the combined claim (not asserted after a dev tamper).
    #[track_caller]
    fn holds(&self, ok: bool, what: &str) {
        assert!(ok || self.tampered, "RF7: {what}");
    }

    /// RF8 (the verifier's `require ne01`): an equality-mode host weight of the accumulator rider is neither 0 nor 1
    /// (the rider's factor is divided by `τ` and by `1 + τ`, and `F128::inv(0)` is 0). An honest transcript fails
    /// this with probability about `2·35/2^128`; there is no proof on such a transcript, so the prover stops.
    fn guard(p: &[F128], what: &str) {
        if let Some(i) = p.iter().position(|&x| x == F128::ZERO || x == F128::ONE) {
            panic!(
                "RF8: {what}: coordinate {i} is {} (a host weight of the accumulator rider must be neither 0 nor 1; \
                 this transcript has no proof: change the statement's randomness and prove again)",
                if p[i] == F128::ZERO { 0 } else { 1 }
            );
        }
    }

    /// RF8, layer 0's start (Lean `layer0A`): the guard, `λ` (`G(1)`), `ρ_Φ` (`G(1)`); the accumulator sumcheck starts
    /// on `P₀ = y_A + λ·y_B` with the scalar `ρ_Φ`. `p` is the layer's equality point, `ry` the last three coordinates
    /// of its nine `(z, y)` rounds' point, `host` the layer's own claim (`value + ι`).
    fn begin(&mut self, ps: &mut ProverState, p: &[F128], ry: &[F128], host: F128) {
        const _: () = assert!(RIDE_ACC_EQ + 2 == RIDE_ACC && RIDE_ACC_EQ + RIDE_TAU == RIDE_ZC + 25);
        Self::guard(p, "layer 0's equality point");
        Self::guard(ry, "layer 0's lane point r_y");
        let rho_pow: Vec<F128> = XY9_RHO_POW.iter().map(|&v| F128::new(v, 0)).collect();
        assert!(ne01(&rho_pow), "the six constants ρ_m are neither 0 nor 1");
        self.out.acc.hosts = [p, &rho_pow[..], ry].concat();
        assert_eq!(self.out.acc.hosts.len() + RIDE_ZC - RIDE_TAU, RIDE_ACC_EQ, "the accumulator rider's equality-mode rounds");
        let lam = Self::g1(ps);
        let rho = Self::g1(ps);
        self.a_claim = self.rider.acc_start(lam);
        self.a_mul = rho;
        self.comb = host + rho * self.a_claim;
        self.out.acc.lam = lam;
        self.stage = 0;
    }

    /// RF8, layer 0 between its instance rounds and its nine `(z, y)` rounds: the whole combined claim is multiplied
    /// by `k = C_pow⁻¹`, so the accumulator rider's scalar is too (`m0 = ρ_Φ·C_pow⁻¹`).
    fn scale(&mut self, k: F128) {
        self.comb *= k;
        self.a_mul *= k;
    }

    /// Layer 1's start (Lean `layer1A`): the guard, `τ'` (`5 × G(1)`), `μ` (`G(1)`) and, RF8, `ρ₁` (`G(1)`: layer 0's
    /// carry `K0` joins as `ρ₁·K0`); the zerocheck starts at `τ = p ‖ τ'`, `p` the layer's equality point. `host` is
    /// the layer's own claim (`value + ι`).
    fn start(&mut self, ps: &mut ProverState, p: &[F128], host: F128) {
        assert_eq!(p.len() + RIDE_TAU, RIDE_ZC, "the zerocheck's rounds: a layer's instance rounds and RIDE_TAU more");
        assert_eq!(self.a_done + p.len(), RIDE_ACC_EQ, "RF8: layer 0 hosted the accumulator rider's first rounds");
        Self::guard(p, "layer 1's equality point");
        let mut tau = p.to_vec();
        tau.extend((0..RIDE_TAU).map(|_| Self::g1(ps)));
        self.mu = Self::g1(ps);
        let rho1 = Self::g1(ps);
        self.rider.start(&tau);
        self.out.acc.hosts.extend_from_slice(p);
        self.out.tau = tau;
        self.out.mu = self.mu;
        self.out.acc.k0 = self.comb;
        self.out.acc.m0 = self.a_mul;
        // the zerocheck's claim is 0
        self.comb = host + rho1 * self.comb;
        self.a_mul *= rho1;
        self.stage = 1;
        self.holds(self.comb == host + self.a_mul * self.a_claim, "layer 1 starts on its own claim and the accumulator rider's");
    }

    /// A later stage's start (Lean `layer2A`, `spongeEndA`): `ρ` (`G(1)`); the carry `K` joins the stage's own claim
    /// `host` as `ρ·K`, and the wiring's and the tree's scalars are multiplied by `ρ`.
    fn resume(&mut self, ps: &mut ProverState, host: F128) {
        assert!(self.zc_done == RIDE_ZC && self.a_done == RIDE_ACC, "a ride resumes after the zerocheck and the accumulator sumcheck");
        let rho = Self::g1(ps);
        self.comb = host + rho * self.comb;
        self.w_mul *= rho;
        self.t_mul *= rho;
        self.out.rho.push(rho);
        self.stage += 1;
        self.holds(
            self.comb == host + self.w_mul * self.w_claim + self.t_mul * self.t_claim,
            "a stage starts on its own claim, the wiring's and the tree's",
        );
    }

    /// The zerocheck's next round `[z₀, z₁, z₂]` (normalised) at its coordinate `t`.
    fn zc_poly(&mut self) -> (F128, [F128; 3]) {
        let t = self.out.tau[self.zc_done];
        let [z1, z2] = self.rider.zc_round();
        (t, [self.zc_claim + t * (z1 + z2), z1, z2])
    }

    /// The wiring's next round `[w₀, w₁, w₂]`.
    fn w_poly(&mut self) -> [F128; 3] {
        let [w0, w2] = self.rider.wire_round();
        [w0, self.w_claim + w2, w2]
    }

    /// RF8: whether a tree layer has a round left.
    fn tree_active(&self) -> bool {
        (1..=4).contains(&self.t_layer) && self.t_s.len() < self.t_z.len()
    }

    /// RF8: the tree layer's next round (a plain cubic).
    fn tree_poly(&mut self) -> [F128; 4] {
        let t = self.rider.tree_round();
        self.holds(t[1] == self.t_claim + t[2] + t[3], "a tree round: t(0) + t(1) is the layer's claim");
        t
    }

    /// RF8: the challenge `c` of a tree round `t`.
    fn tree_bound(&mut self, t: &[F128; 4], c: F128) {
        self.t_claim = poly_eval(t, c);
        self.t_s.push(c);
        self.rider.tree_bind(c);
    }

    /// An equality-mode round of the host (`coeffs` normalised at the round's coordinate, `value` the host's claim).
    /// Layers 0 and 1: the accumulator sumcheck's round at the same weight is added (`m·R`); layer 1: the
    /// zerocheck's too (`μ·z`). Layer 2: the wiring and the tree wait; a constant rides an equality-mode round
    /// unchanged, so the message is the host's.
    fn eq_round(&mut self, ps: &mut ProverState, coeffs: &[F128; 3], value: F128) -> F128 {
        if self.stage >= 2 {
            ps.add_round_poly(coeffs, true);
            let c = ps.sample();
            self.comb += value + poly_eval(coeffs, c);
            return c;
        }
        assert!(self.a_done < RIDE_ACC_EQ, "the accumulator sumcheck's equality-mode rounds");
        let t = self.out.acc.hosts[self.a_done];
        let a = self.rider.acc_round(Some(t));
        self.holds(a[0] + t * (a[1] + a[2]) == self.a_claim, "the accumulator rider's round on an equality-mode host");
        let mut h: [F128; 3] = std::array::from_fn(|k| coeffs[k] + self.a_mul * a[k]);
        let zc = (self.stage == 1).then(|| {
            assert!(self.zc_done + RIDE_TAU < RIDE_ZC, "the zerocheck's equality-mode rounds");
            self.zc_poly()
        });
        if let Some((tz, z)) = zc {
            assert!(tz == t, "the zerocheck and the accumulator rider share the host's coordinate");
            for k in 0..3 {
                h[k] += self.mu * z[k];
            }
        }
        self.holds(h[0] + t * (h[1] + h[2]) == self.comb, "an equality-mode round at the shared coordinate");
        ps.add_round_poly(&h, true);
        let c = ps.sample();
        self.comb = poly_eval(&h, c);
        self.a_claim = poly_eval(&a, c);
        self.a_done += 1;
        self.out.acc.pt.push(c);
        self.rider.acc_bind(c);
        if let Some((_, z)) = zc {
            self.zc_claim = poly_eval(&z, c);
            self.zc_done += 1;
            self.out.x_star.push(c);
            self.rider.challenge(c);
        }
        c
    }

    /// A plain cubic round of the host (a `(z, y)` round of layers 1 and 2) with the riders' rounds added: the
    /// zerocheck's with its equality factor, `μ·E·(1 + τ' + T)·z(T)`, or the wiring's, `m·w(T)`; RF8: the accumulator
    /// sumcheck's last two (`m_Φ·R(T)`), then the tree's (`m_t·t(T)`). After the accumulator sumcheck's last round:
    /// `accEnd`. After the zerocheck's last round: `A, B, C` (`E(3)`), `γ` (`G(2)`), `ρ_w` (`G(1)`), and the wiring
    /// starts. After a tree layer's last round: `treeEnd` (layer B's waits for the layer's tail: [`Self::after_beta`]).
    fn cubic_round(&mut self, ps: &mut ProverState, host: &[F128; 4]) -> F128 {
        self.plain_round(ps, host, false)
    }

    fn plain_round(&mut self, ps: &mut ProverState, host: &[F128; 4], quadratic: bool) -> F128 {
        // Q20: every position round is quadratic. The zerocheck's and the tree's equality factors are split over both
        // factors of the homogeneous form (Lean `WeightedFamily`, `zRound_family`, `treeRound_family`), so the sent
        // round has three coefficients and the riders are bound at the warped coordinate `u = b·c/(a + c)`.
        assert_eq!(host[3], F128::ZERO, "Q20: the host's position round is quadratic");
        if quadratic {
            assert!(self.stage == 3 && !self.tree_active() && self.zc_done == RIDE_ZC);
        }
        if self.stage == 3 && self.out.r_y.len() == RIDE_W {
            self.holds(host[1] == self.comb + host[2] + host[3], "fourth layer's last host round");
            ps.add_round_poly(&host[..3], false);
            let c = ps.sample();
            self.comb = poly_eval(host, c);
            return c;
        }
        let mut h = *host;
        let zc = (self.zc_done < RIDE_ZC).then(|| self.zc_poly());
        let w = match zc {
            Some((t, z)) => {
                let s = self.mu * self.zc_eq;
                let d = homogeneous_round(t, z);
                for k in 0..3 {
                    h[k] += s * d[k];
                }
                [F128::ZERO; 3]
            }
            None => {
                let w = self.w_poly();
                for k in 0..3 {
                    h[k] += self.w_mul * w[k];
                }
                w
            }
        };
        let acc = (self.a_done < RIDE_ACC).then(|| self.rider.acc_round(None));
        if let Some(a) = acc {
            self.holds(a[1] + a[2] == self.a_claim, "the accumulator rider's round on a plain host");
            for k in 0..3 {
                h[k] += self.a_mul * a[k];
            }
        }
        let tree = self.tree_active().then(|| {
            // the rider's round is `eq(z_<k, s)·(1 + z_k + X)·q(X)`; strip both factors and re-weight homogeneously
            let raw = self.rider.tree_round();
            let k = self.t_s.len();
            let z = self.t_z[k];
            let v = F128::ONE + z;
            let q2 = raw[3];
            let q1 = raw[2] + v * q2;
            let q0 = raw[1] + v * q1;
            assert_eq!(raw[0], v * q0, "Q20: the tree round has the factor (1 + z_k + X)");
            let prev = eq_pt(&self.t_z[..k], &self.t_s);
            assert!(!prev.is_zero(), "unusable auxiliary representation");
            homogeneous_round(z, [q0, q1, q2]).map(|x| x * self.t_scale * prev.inv())
        });
        if let Some(t) = tree {
            for k in 0..3 {
                h[k] += self.t_mul * t[k];
            }
        }
        self.holds(h[1] == self.comb + h[2] + h[3], "a plain round: h(0) + h(1) is the combined claim");
        assert!(h[3].is_zero(), "Q20: the combined position round is quadratic");
        ps.add_round_poly(&h[..3], false);
        let c = ps.sample();
        self.comb = poly_eval(&h, c);
        match zc {
            Some((t, z)) => {
                let (s, u) = bound_coordinate(t, c).expect("singular zero-check");
                self.rider.challenge(u);
                self.zc_claim = poly_eval(&z, u);
                self.zc_eq *= s;
                self.zc_done += 1;
                self.out.x_star.push(u);
            }
            None => {
                self.rider.challenge(c);
                self.w_claim = poly_eval(&w, c);
                self.out.r_y.push(c);
            }
        }
        if let Some(a) = acc {
            self.a_claim = poly_eval(&a, c);
            self.a_done += 1;
            self.out.acc.pt.push(c);
            self.rider.acc_bind(c);
            if self.a_done == RIDE_ACC {
                self.acc_end(ps);
            }
        }
        if let Some(t) = tree {
            let (scale, u) = bound_coordinate(self.t_z[self.t_s.len()], c).expect("singular product-tree round");
            self.t_claim = poly_eval(&t, c);
            self.t_scale *= scale;
            self.rider.tree_bind(u);
            self.t_s.push(u);
        }
        if zc.is_some() && self.zc_done == RIDE_ZC {
            self.zc_end(ps);
        }
        // layer B ends on the carry, after the layer's tail and `β₁`
        if tree.is_some() && !self.tree_active() && self.t_layer != 2 {
            self.tree_end(ps);
        }
        if self.stage == 3 && self.out.r_y.len() == RIDE_W {
            assert_eq!(self.t_layer, 5);
            let w_fin = self.rider.wire_end();
            self.holds(w_fin == self.w_claim, "wiring end on the fourth Keccak layer");
            self.out.w_fin = self.tampering("wfin", w_fin);
            ps.add_scalar(self.out.w_fin);
            self.comb += self.w_mul * self.out.w_fin;
        }
        c
    }

    /// RF8, the accumulator sumcheck's end (Lean `accEnd`): the eight node values (`E(8)`), the node point `z`
    /// (`G(2), D(2)`), `σ_A` (`G(1)`). The combined claim gives up the rider's end value
    /// `m_Φ·phi(r)·(n₀n₂n₄n₆ + λ·n₁n₃n₅n₇)` and takes the tree's first claim, `σ_A·mle8(n, z)`.
    fn acc_end(&mut self, ps: &mut ProverState) {
        let n = self.rider.acc_nodes();
        let mut sent = n;
        sent[0] = self.tampering("node", n[0]);
        ps.add_scalars(&sent);
        ps.grind(fiat_shamir::grinding_bits(3));
        let z = ps.sample_vec(3);
        let sigma = Self::g1(ps);
        // what the verifier subtracts is of the sent values; honestly it is the rider's claim `P₄₃`
        let end = if sent == n {
            self.a_claim
        } else {
            let lam = self.out.acc.lam;
            self.rider.acc_phi() * (sent[0] * sent[2] * sent[4] * sent[6] + lam * (sent[1] * sent[3] * sent[5] * sent[7]))
        };
        self.comb += self.a_mul * end + sigma * mle8(&sent, &z);
        self.rider.tree_start(&z);
        self.t_layer = 1;
        self.t_claim = mle8(&n, &z);
        self.t_mul = sigma;
        self.t_s.clear();
        self.t_z = z.clone();
        self.out.acc.nodes = sent;
        self.out.acc.node_z = z;
    }

    /// The zerocheck's end and the wiring's start (Lean `layer1R`): `E(3)`, `γ`, `ρ_w`; the combined claim becomes
    /// `Hc + ρ_w·(A + γ·B + γ²·C)`, `Hc = V + μ·eq(τ', x5)·(A·B + C)` (the host's own claim).
    fn zc_end(&mut self, ps: &mut ProverState) {
        let abc = self.rider.abc();
        assert_eq!(self.zc_claim, abc[0] * abc[1] + abc[2], "RF7: the zerocheck ends on A·B + C");
        let sent = [self.tampering("A", abc[0]), abc[1], abc[2]];
        ps.add_scalars(&sent);
        ps.grind(fiat_shamir::grinding_bits(2));
        let gamma = ps.sample();
        let rho = Self::g1(ps);
        let batch = |v: &[F128; 3]| v[0] + gamma * (v[1] + gamma * v[2]);
        self.comb += self.mu * self.zc_eq * (sent[0] * sent[1] + sent[2]) + rho * batch(&sent);
        self.w_claim = batch(&abc);
        self.w_mul = rho;
        self.rider.gamma(gamma);
        self.out.abc = abc;
        self.out.gamma = gamma;
        self.out.rho.push(rho);
    }

    /// RF8, a tree layer's end (Lean `treeEnd`; after layer D: `treeLast`): `t₀, t₁` (`E(2)`), `ρ'` (`G(1)`) and, but
    /// after the last layer, the next join `σ` (`G(1)`). The combined claim gives up `m·eq(z, s)·t₀·t₁` and takes
    /// `σ·((1 + ρ')·t₀ + ρ'·t₁)`, the next layer's claim at `s ‖ ρ'`; after the last layer that value is the leaf
    /// claim `ℓ` at `z* = s ‖ ρ'` and leaves the combined claim.
    fn tree_end(&mut self, ps: &mut ProverState) {
        assert!((1..=4).contains(&self.t_layer) && self.t_s.len() == self.t_z.len(), "a tree layer ends after its rounds");
        let t = self.rider.tree_ends();
        // Q20: the homogeneous rounds' scale replaces `eq(z, s)` (Lean `WeightedBoundary`)
        let eq = self.t_scale;
        self.t_scale = F128::ONE;
        self.holds(self.t_claim == eq * t[0] * t[1], "a tree layer ends on eq(z, s)·t₀·t₁");
        let sent = [self.tampering("tend", t[0]), t[1]];
        ps.add_scalars(&sent);
        let rho = Self::g1(ps);
        let next = |v: &[F128; 2]| (F128::ONE + rho) * v[0] + rho * v[1];
        self.comb += self.t_mul * eq * sent[0] * sent[1];
        if self.t_layer < 4 {
            let sigma = Self::g1(ps);
            self.comb += sigma * next(&sent);
            self.t_mul = sigma;
        } else {
            self.t_mul = F128::ZERO;
            self.out.acc.leaf = next(&sent);
        }
        self.rider.tree_next(rho);
        self.t_claim = next(&t);
        self.t_z = std::mem::take(&mut self.t_s);
        self.t_z.push(rho);
        self.t_layer += 1;
        if self.t_layer == 5 {
            self.out.acc.zs = self.t_z.clone();
        }
    }

    /// The tail of a layer crossed by a rider (Lean `layerTailR`): all five column values `b` are sent (`E(5)`);
    /// the layer's own end value is `chiSum5(wx, b)` and what is left of the combined claim is the carry `K`
    /// (layer 0: the accumulator rider's scaled claim; layers 1, 2: the wiring's and the tree's).
    fn tail(&mut self, ps: &mut ProverState, wx: &[F128; 5], b: &[F128; 5], step: usize) {
        let mut sent = *b;
        sent[0] = self.tampering(["b0L0", "b0", "b0L2"][step], b[0]);
        ps.add_scalars(&sent);
        self.comb += xy9_chi_sum(wx, &sent);
        let carry = if step == 0 { self.a_mul * self.a_claim } else { self.w_mul * self.w_claim + self.t_mul * self.t_claim };
        self.holds(self.comb == carry, "a layer's carry is its riders' scaled claims");
    }

    /// RF8, after a layer's `β` (Lean `layer1A`): layer 1's carry takes the end of tree layer B.
    fn after_beta(&mut self, ps: &mut ProverState, step: usize) {
        if step == 1 {
            assert!(self.t_layer == 2 && !self.tree_active(), "RF8: tree layer B rides layer 1's last four rounds");
            self.tree_end(ps);
        }
    }

    /// A plain quadratic round of the host (a slot round) with the wiring's round added. RF8: the first two slot
    /// rounds carry tree layer D's last two rounds and are cubic (three values); `treeLast` follows them.
    pub(crate) fn quad_round(&mut self, ps: &mut ProverState, host: &[F128; 3]) -> F128 {
        let w = self.w_poly();
        if self.tree_active() {
            assert_eq!(self.t_layer, 4, "RF8: tree layer D ends on the slot rounds");
            let t = self.tree_poly();
            let mut h = [host[0], host[1], host[2], F128::ZERO];
            for k in 0..3 {
                h[k] += self.w_mul * w[k];
            }
            for k in 0..4 {
                h[k] += self.t_mul * t[k];
            }
            self.holds(h[1] == self.comb + h[2] + h[3], "a cubic slot round: h(0) + h(1) is the combined claim");
            ps.add_round_poly(&h, false);
            let c = ps.sample();
            self.comb = poly_eval(&h, c);
            self.w_claim = poly_eval(&w, c);
            self.out.r_y.push(c);
            self.rider.challenge(c);
            self.tree_bound(&t, c);
            if !self.tree_active() {
                self.tree_end(ps);
            }
            return c;
        }
        let h: [F128; 3] = std::array::from_fn(|k| host[k] + self.w_mul * w[k]);
        self.holds(h[1] == self.comb + h[2], "a plain quadratic round: h(0) + h(1) is the combined claim");
        ps.add_round_poly(&h, false);
        let c = ps.sample();
        self.comb = poly_eval(&h, c);
        self.w_claim = poly_eval(&w, c);
        self.out.r_y.push(c);
        self.rider.challenge(c);
        c
    }

    /// The ride's end (Lean `spongeEndR`): `w_fin` (`E(1)`); the host's end value is `V + m·w_fin`.
    fn finish(mut self, ps: &mut ProverState, host: F128) -> RideOut {
        assert_eq!((self.out.x_star.len(), self.out.r_y.len()), (RIDE_ZC, RIDE_W), "RF7: every rider round found a host");
        assert_eq!(
            (self.out.acc.pt.len(), self.out.acc.hosts.len(), self.t_layer, self.out.acc.zs.len()),
            (RIDE_ACC, RIDE_ACC_EQ, 5, 7),
            "RF8: every accumulator and tree round found a host"
        );
        let w_fin = self.rider.wire_end();
        assert_eq!(w_fin, self.w_claim, "RF7: the wiring's end value");
        let sent = self.tampering("wfin", w_fin);
        ps.add_scalar(sent);
        self.holds(self.comb + self.w_mul * sent == host, "the slot rounds end on the host's value and the wiring's");
        self.out.w_fin = w_fin;
        self.out
    }
}

/// Reduce the four-checkpoint comparison on an actual transcript. The returned
/// public functionals apply to checkpoint m and its successor at the same point.
pub fn prove_four_core(
    ps: &mut ProverState,
    witness: &Witness,
    rows: &[F128],
    rider: &mut dyn fiat_shamir::Rider<F128>,
) -> (Vec<F128>, crate::four_checkpoint::LayerWeights, F128, RideOut) {
    use crate::four_checkpoint::{LayerWeights, PackedInstances, inverse_equality, segment_iota};
    assert_eq!((witness.shape.depth(), rows.len()), (6, 13));
    let mut ride = Ride::new(rider);
    ps.grind(4);
    let mut point = rows.to_vec();
    point.extend(ps.sample_vec(3));
    let lane = ps.sample_vec(5);
    let mask: Vec<_> = XY9_RHO_POW.iter().map(|&v| F128::new(v, 0))
        .chain(lane[2..].iter().copied()).collect();
    let inverse = inverse_equality(&mask);
    let mut weights = LayerWeights::first(&lane);
    let mut value = F128::ZERO;
    let mut previous_cross: Option<PackedInstances> = None;
    for layer in 0..4 {
        value += segment_iota(&weights.forward, &point[13..], 3-layer);
        match layer {
            0 => ride.begin(ps, &point, &lane[2..], value),
            1 => ride.start(ps, &point, value),
            _ => ride.resume(ps, value),
        }
        let local = weights.local_backward(layer);
        let packed = match previous_cross.take() {
            Some(cross) => cross.into_cycle(witness, layer),
            None => PackedInstances::from_witness(witness, layer),
        };
        let mut next = packed.prove_prefix(&weights, &local, &point, 5, |poly| {
            let c = ride.eq_round(ps, &poly, value);
            value = poly_eval(&poly, c);
            c
        });
        let mut tables = packed.tiles(&weights, &local, &next);
        for r in next.len()..15 {
            let suffix = eq_table(&point[r+1..15]);
            let [c0,c2] = tables.round(&suffix);
            let c1 = if point[r].is_zero() {
                c0 + tables.round_swapped(&suffix)[0] + c2
            } else {
                (c0 + value) * point[r].inv() + c2
            };
            let poly = [c0,c1,c2];
            let c = ride.eq_round(ps, &poly, value);
            value = poly_eval(&poly, c);
            next.push(c);
            tables.bind(c);
        }
        next.push(ride.eq_round(ps, &[value,F128::ZERO,F128::ZERO], value));
        if layer % 2 == 0 {
            previous_cross = Some(packed);
        }
        let mut positions = tables.terminal().positions(&weights, &local);
        let first = layer == 0;
        if first { positions.mask_a(&inverse); }
        let mut position_point = Vec::with_capacity(9);
        let plain = [F128::ONE; 256];
        for i in 0..9 {
            let suffix = if first { eq_table(&mask[i+1..]) } else { Vec::new() };
            let q = positions.round(if first { &suffix } else { &plain[..1 << (8-i)] });
            let c = if first {
                ride.eq_round(ps, &q, value)
            } else {
                let quadratic = layer == 3 && i >= 2;
                ride.plain_round(ps, &[q[0],q[1],q[2],F128::ZERO], quadratic)
            };
            value = poly_eval(&q, c);
            positions.bind(c);
            position_point.push(c);
        }
        if layer < 3 {
            ps.add_scalar(value);
            ride.comb += value;
        } else {
            ride.holds(value == ride.comb, "four-checkpoint final host");
        }
        ps.add_scalars(&positions.a);
        ps.grind(3);
        let beta = ps.sample();
        ride.after_beta(ps, layer);
        let power_sum = positions.a.iter().rev().fold(F128::ZERO, |s,&a| beta*(s+a));
        let (w, affine) = weights.exit(layer, &local, &positions.a, &position_point,
            beta, first.then_some(inverse.as_slice()), &next[13..]);
        weights = w;
        value += power_sum + affine;
        point = next;
    }
    assert_eq!((ride.out.x_star.len(), ride.out.r_y.len()), (RIDE_ZC, RIDE_W));
    assert_eq!((ride.out.acc.pt.len(), ride.out.acc.hosts.len(), ride.t_layer,
        ride.out.acc.zs.len()), (RIDE_ACC, RIDE_ACC_EQ, 5, 7));
    (point, weights, value, ride.out)
}

/// Evaluate both ends against the four committed checkpoints and the output
/// words at slots 100..125. The high selector repeats the same four segments.
pub fn four_endpoint_value(
    shape: Shape, checkpoint_words: &[F64], point: &[F128],
    weights: &crate::four_checkpoint::LayerWeights,
) -> F128 {
    assert_eq!((shape.n_log(), shape.depth(), point.len()), (13, 6, 16));
    assert_eq!(checkpoint_words.len(), 1 << shape.stack_log());
    let slices = all_slices(shape, checkpoint_words, &point[..13]);
    let segment = eq_table(&point[13..15]);
    (0..4).map(|m| {
        let w = &slices[m * BITS..][..2 * BITS];
        segment[m] * (dot(&w[..BITS], &weights.forward) + dot(&w[BITS..], &weights.backward))
    }).sum()
}

fn round_coefficients(zero: F128, infinity: F128, value: F128, r: F128) -> [F128; 3] {
    let (c0, c2) = (zero, infinity);
    let c1 = (value + c0) * r.inv() + c2;
    [c0, c1, c2]
}

#[cfg(not(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vbmi",
    target_feature = "gfni",
    target_feature = "vpclmulqdq"
)))]
fn build_byte_lut(weights: &[F128; 8]) -> [F128; 256] {
    let mut lut = [F128::ZERO; 256];
    for b in 1..256usize {
        let lsb = b.trailing_zeros() as usize;
        lut[b] = lut[b ^ (1 << lsb)] + weights[lsb];
    }
    lut
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vbmi",
    target_feature = "gfni",
    target_feature = "vpclmulqdq"
))]
mod gfni_lut {
    use core::arch::x86_64::*;
    use primitives::field::{F128, F128x8};
    use super::{BLOCK_WORDS, VEC_ROW};

    #[repr(C, align(64))]
    pub struct PackedByteMats<const N: usize>(pub [[[u64; 8]; 2]; N]);

    impl<const N: usize> PackedByteMats<N> {
        pub fn new(eq: &[F128]) -> Self {
            assert!(eq.len() >= 8 * N);
            let bit = |img: usize, n: usize| ((eq[img].to_limbs()[n / 64] >> (n % 64)) & 1) as u8;
            let mats = std::array::from_fn(|t| {
                [
                    std::array::from_fn(|o| {
                        (0..8).fold(0u64, |m, k| {
                            let row = (0..8).fold(0u8, |r, c| r | (bit(8 * t + c, 8 * o + k) << c));
                            m | (u64::from(row) << (8 * (7 - k)))
                        })
                    }),
                    std::array::from_fn(|o| {
                        (0..8).fold(0u64, |m, k| {
                            let row = (0..8).fold(0u8, |r, c| r | (bit(8 * t + c, 64 + 8 * o + k) << c));
                            m | (u64::from(row) << (8 * (7 - k)))
                        })
                    }),
                ]
            });
            Self(mats)
        }
    }

    /// Hoisted env toggle (`LVM6_UNPACKED_BCAST=1|0`, default `0`, EPYC ABBA `+22.9 ms`) for Idea 092 Part C:
    /// 24-op in-lane `8x8` byte transpose + scalar L1 `vpbroadcastq` across all 7 hot Sponge GFNI kernels.
    #[inline]
    pub fn unpacked_bcast_enabled() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            std::env::var("LVM6_UNPACKED_BCAST")
                .ok()
                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        })
    }

    /// 64-byte aligned `512 B` L1-resident scratch for 8 in-lane byte-transposed positions (`8` ZMMs).
    #[repr(C, align(64))]
    pub struct Transposed8(pub [[u64; 8]; 8]);

    /// 64-byte aligned `20 KiB` heap scratch for one in-lane byte-transposed Keccak `row_y` (`40 × 512 B`).
    #[repr(C, align(64))]
    pub struct TransposedRowY(pub [[[u64; 8]; 8]; 40]);

    /// Allocate `Box<TransposedRowY>` (`20,480 B`) zeroed directly in place (zero stack memset / memcpy).
    #[inline(always)]
    pub fn alloc_zeroed_box_tbuf_y_bcast() -> Box<TransposedRowY> {
        let mut b = Box::<TransposedRowY>::new_uninit();
        // SAFETY: all `40 * 8` 64-byte ZMM lines are zero-initialized before `assume_init()`.
        unsafe {
            super::zero_zmm_64b(b.as_mut_ptr().cast(), 40 * 8);
            b.assume_init()
        }
    }

    /// Idea 092 Part C: 24-op in-lane `8x8` byte transpose of 8 consecutive 64-byte positions at `p`
    /// into `dst[m][q]` (`0` cross-lane shuffles):
    /// for word `wi in 0..8` and byte `b in 0..8`, `m = 4 * (wi & 1) + (b / 2)`, `q = 2 * (wi / 2) + (b & 1)`.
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

    /// In-lane transpose of one 5-lane Keccak row (`40 × 512 B = 20 KiB` L1d-resident, zero cross-lane shuffles).
    #[inline(never)]
    #[target_feature(enable = "avx512f", enable = "avx512bw")]
    pub unsafe fn transpose_row_y_bcast(blk: &[u64], row_y: usize, dst: &mut TransposedRowY) {
        unsafe {
            let src = blk.as_ptr().add(8 * BLOCK_WORDS * 40 * row_y);
            let out = dst.0.as_mut_ptr();
            for v in 0..40 {
                transpose8_inlane_to_buf(src.add(8 * BLOCK_WORDS * v), out.add(v));
            }
        }
    }

    /// Idea 092 Part C: Zero-`vpermb` `fill_quad45_row_y` (`vpbroadcastq [reg+off]` from `TransposedRowY`).
    #[inline(never)]
    #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vbmi", enable = "gfni")]
    pub unsafe fn fill_quad45_row_y_bcast(
        mats: &PackedByteMats<2>,
        tbuf: &TransposedRowY,
        wi: usize,
        rows: &mut [[F128x8; 40]; 4],
    ) {
        unsafe {
            let idx_t = _mm512_loadu_si512(IDX_T.as_ptr().cast());
            let m0l = _mm512_load_si512(mats.0[0][0].as_ptr().cast());
            let m0h = _mm512_load_si512(mats.0[0][1].as_ptr().cast());
            let m1l = _mm512_load_si512(mats.0[1][0].as_ptr().cast());
            let m1h = _mm512_load_si512(mats.0[1][1].as_ptr().cast());
            let m_base = 4 * (wi & 1);
            let q_even = 2 * (wi >> 1);
            let q_odd = q_even + 1;
            let src = tbuf.0.as_ptr();
            let r0 = rows[0].as_mut_ptr();
            let r1 = rows[1].as_mut_ptr();
            let r2 = rows[2].as_mut_ptr();
            let r3 = rows[3].as_mut_ptr();
            for v in 0..40 {
                let bp: *const [[u64; 8]; 8] = core::hint::black_box(src.add(v));
                let dsts = [r0.add(v), r1.add(v), r2.add(v), r3.add(v)];
                for (r, dst) in dsts.into_iter().enumerate() {
                    let xe = _mm512_set1_epi64((*bp)[m_base + r][q_even] as i64);
                    let xo = _mm512_set1_epi64((*bp)[m_base + r][q_odd] as i64);
                    let lo_acc = _mm512_xor_si512(
                        _mm512_gf2p8affine_epi64_epi8::<0>(xe, m0l),
                        _mm512_gf2p8affine_epi64_epi8::<0>(xo, m1l),
                    );
                    let hi_acc = _mm512_xor_si512(
                        _mm512_gf2p8affine_epi64_epi8::<0>(xe, m0h),
                        _mm512_gf2p8affine_epi64_epi8::<0>(xo, m1h),
                    );
                    let c0 = _mm512_permutexvar_epi8(idx_t, lo_acc);
                    let c1 = _mm512_permutexvar_epi8(idx_t, hi_acc);
                    *dst = F128x8::from_planes(
                        _mm512_unpacklo_epi64(c0, c1),
                        _mm512_unpackhi_epi64(c0, c1),
                    );
                }
            }
        }
    }

    /// Idea 092 Part C: Zero-`vpermb` `fill_quad56_row_y` (`vpbroadcastq [reg+off]` from `TransposedRowY`,
    /// frees all `8` pinned `idx_b` ZMMs).
    #[inline(never)]
    #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vbmi", enable = "gfni")]
    pub unsafe fn fill_quad56_row_y_bcast(
        mats: &PackedByteMats<4>,
        tbuf: &TransposedRowY,
        q_sub: usize,
        rows: &mut [[F128x8; 40]; 4],
    ) {
        unsafe {
            let idx_t = _mm512_loadu_si512(IDX_T.as_ptr().cast());
            let ml: [__m512i; 4] = std::array::from_fn(|b| _mm512_load_si512(mats.0[b][0].as_ptr().cast()));
            let mh: [__m512i; 4] = std::array::from_fn(|b| _mm512_load_si512(mats.0[b][1].as_ptr().cast()));
            let q_even = 2 * q_sub;
            let q_odd = q_even + 1;
            let src = tbuf.0.as_ptr();
            let r0 = rows[0].as_mut_ptr();
            let r1 = rows[1].as_mut_ptr();
            let r2 = rows[2].as_mut_ptr();
            let r3 = rows[3].as_mut_ptr();
            for v in 0..40 {
                let bp: *const [[u64; 8]; 8] = core::hint::black_box(src.add(v));
                let dsts = [r0.add(v), r1.add(v), r2.add(v), r3.add(v)];
                for (r, dst) in dsts.into_iter().enumerate() {
                    let m0 = 2 * r;
                    let m1 = m0 + 1;
                    let x0 = _mm512_set1_epi64((*bp)[m0][q_even] as i64);
                    let x1 = _mm512_set1_epi64((*bp)[m0][q_odd] as i64);
                    let x2 = _mm512_set1_epi64((*bp)[m1][q_even] as i64);
                    let x3 = _mm512_set1_epi64((*bp)[m1][q_odd] as i64);
                    let mut lo = _mm512_xor_si512(
                        _mm512_gf2p8affine_epi64_epi8::<0>(x0, ml[0]),
                        _mm512_gf2p8affine_epi64_epi8::<0>(x1, ml[1]),
                    );
                    lo = _mm512_ternarylogic_epi64::<0x96>(
                        lo,
                        _mm512_gf2p8affine_epi64_epi8::<0>(x2, ml[2]),
                        _mm512_gf2p8affine_epi64_epi8::<0>(x3, ml[3]),
                    );
                    let mut hi = _mm512_xor_si512(
                        _mm512_gf2p8affine_epi64_epi8::<0>(x0, mh[0]),
                        _mm512_gf2p8affine_epi64_epi8::<0>(x1, mh[1]),
                    );
                    hi = _mm512_ternarylogic_epi64::<0x96>(
                        hi,
                        _mm512_gf2p8affine_epi64_epi8::<0>(x2, mh[2]),
                        _mm512_gf2p8affine_epi64_epi8::<0>(x3, mh[3]),
                    );
                    let c0 = _mm512_permutexvar_epi8(idx_t, lo);
                    let c1 = _mm512_permutexvar_epi8(idx_t, hi);
                    *dst = F128x8::from_planes(
                        _mm512_unpacklo_epi64(c0, c1),
                        _mm512_unpackhi_epi64(c0, c1),
                    );
                }
            }
        }
    }

    /// Idea 092 Part C: Zero-`vpermb` `fill_quad78_row_y` (`transpose8_inlane_to_buf` + L1 `vpbroadcastq`).
    #[inline(never)]
    #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vbmi", enable = "gfni")]
    pub unsafe fn fill_quad78_row_y_bcast(
        mats: &PackedByteMats<16>,
        blk: &[u64],
        row_y: usize,
        rows: &mut [[F128x8; 40]; 4],
    ) {
        unsafe {
            let idx_t = _mm512_loadu_si512(IDX_T.as_ptr().cast());
            let src = blk.as_ptr().add(8 * BLOCK_WORDS * 40 * row_y);
            let mut buf = core::mem::MaybeUninit::<Transposed8>::uninit();
            for v in 0..40 {
                let buf_mut = core::ptr::addr_of_mut!((*buf.as_mut_ptr()).0);
                transpose8_inlane_to_buf(src.add(8 * BLOCK_WORDS * v), buf_mut);
                let bp: *const [[u64; 8]; 8] = core::hint::black_box(core::ptr::addr_of!((*buf.as_ptr()).0));
                let mp = core::hint::black_box(mats.0.as_ptr());
                let mut lo = [_mm512_setzero_si512(); 4];
                let mut hi = [_mm512_setzero_si512(); 4];
                for j in 0..2 {
                    for bp_idx in 0..4 {
                        let me = 8 * j + 2 * bp_idx;
                        let mo = me + 1;
                        let m = 4 * j + bp_idx;
                        let mle = _mm512_load_si512((*mp.add(me))[0].as_ptr().cast());
                        let mhe = _mm512_load_si512((*mp.add(me))[1].as_ptr().cast());
                        let mlo = _mm512_load_si512((*mp.add(mo))[0].as_ptr().cast());
                        let mho = _mm512_load_si512((*mp.add(mo))[1].as_ptr().cast());
                        for r in 0..4 {
                            let xe = _mm512_set1_epi64((*bp)[m][2 * r] as i64);
                            let xo = _mm512_set1_epi64((*bp)[m][2 * r + 1] as i64);
                            lo[r] = _mm512_ternarylogic_epi64::<0x96>(
                                lo[r],
                                _mm512_gf2p8affine_epi64_epi8::<0>(xe, mle),
                                _mm512_gf2p8affine_epi64_epi8::<0>(xo, mlo),
                            );
                            hi[r] = _mm512_ternarylogic_epi64::<0x96>(
                                hi[r],
                                _mm512_gf2p8affine_epi64_epi8::<0>(xe, mhe),
                                _mm512_gf2p8affine_epi64_epi8::<0>(xo, mho),
                            );
                        }
                    }
                }
                for r in 0..4 {
                    let c0 = _mm512_permutexvar_epi8(idx_t, lo[r]);
                    let c1 = _mm512_permutexvar_epi8(idx_t, hi[r]);
                    *rows.get_unchecked_mut(r).get_unchecked_mut(v) = F128x8::from_planes(
                        _mm512_unpacklo_epi64(c0, c1),
                        _mm512_unpackhi_epi64(c0, c1),
                    );
                }
            }
        }
    }

    /// Idea 092 Part C: Zero-`vpermb` `fill_block67` (`transpose8_inlane_to_buf` + L1 `vpbroadcastq`).
    #[inline(never)]
    #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vbmi", enable = "gfni")]
    pub unsafe fn fill_block67_bcast(mats: &PackedByteMats<8>, blk: &[u64], out: &mut [[F128x8; VEC_ROW]]) {
        unsafe {
            let idx_t = _mm512_loadu_si512(IDX_T.as_ptr().cast());
            let src = blk.as_ptr();
            let mut buf = core::mem::MaybeUninit::<Transposed8>::uninit();
            for v in 0..VEC_ROW {
                let buf_mut = core::ptr::addr_of_mut!((*buf.as_mut_ptr()).0);
                transpose8_inlane_to_buf(src.add(8 * BLOCK_WORDS * v), buf_mut);
                let bp: *const [[u64; 8]; 8] = core::hint::black_box(core::ptr::addr_of!((*buf.as_ptr()).0));
                let mp = core::hint::black_box(mats.0.as_ptr());
                for half in 0..2 {
                    let q0 = 4 * half;
                    let q2 = q0 + 2;
                    let (mut lo0, mut hi0, mut lo1, mut hi1, mut lo2, mut hi2, mut lo3, mut hi3);
                    {
                        let mle = _mm512_load_si512((*mp)[0].as_ptr().cast());
                        let mhe = _mm512_load_si512((*mp)[1].as_ptr().cast());
                        let mlo = _mm512_load_si512((*mp.add(1))[0].as_ptr().cast());
                        let mho = _mm512_load_si512((*mp.add(1))[1].as_ptr().cast());
                        macro_rules! first_bp_bcast {
                            ($m:expr, $q:expr) => {{
                                let xe = _mm512_set1_epi64((*bp)[$m][$q] as i64);
                                let xo = _mm512_set1_epi64((*bp)[$m][$q + 1] as i64);
                                (
                                    _mm512_xor_si512(
                                        _mm512_gf2p8affine_epi64_epi8::<0>(xe, mle),
                                        _mm512_gf2p8affine_epi64_epi8::<0>(xo, mlo),
                                    ),
                                    _mm512_xor_si512(
                                        _mm512_gf2p8affine_epi64_epi8::<0>(xe, mhe),
                                        _mm512_gf2p8affine_epi64_epi8::<0>(xo, mho),
                                    ),
                                )
                            }};
                        }
                        (lo0, hi0) = first_bp_bcast!(0, q0);
                        (lo1, hi1) = first_bp_bcast!(4, q0);
                        (lo2, hi2) = first_bp_bcast!(0, q2);
                        (lo3, hi3) = first_bp_bcast!(4, q2);
                    }
                    for bp_idx in 1..4 {
                        let te = 2 * bp_idx;
                        let to = te + 1;
                        let mle = _mm512_load_si512((*mp.add(te))[0].as_ptr().cast());
                        let mhe = _mm512_load_si512((*mp.add(te))[1].as_ptr().cast());
                        let mlo = _mm512_load_si512((*mp.add(to))[0].as_ptr().cast());
                        let mho = _mm512_load_si512((*mp.add(to))[1].as_ptr().cast());
                        macro_rules! accum_bp_bcast {
                            ($m:expr, $q:expr, $lo:expr, $hi:expr) => {{
                                let xe = _mm512_set1_epi64((*bp)[$m][$q] as i64);
                                let xo = _mm512_set1_epi64((*bp)[$m][$q + 1] as i64);
                                $lo = _mm512_ternarylogic_epi64::<0x96>(
                                    $lo,
                                    _mm512_gf2p8affine_epi64_epi8::<0>(xe, mle),
                                    _mm512_gf2p8affine_epi64_epi8::<0>(xo, mlo),
                                );
                                $hi = _mm512_ternarylogic_epi64::<0x96>(
                                    $hi,
                                    _mm512_gf2p8affine_epi64_epi8::<0>(xe, mhe),
                                    _mm512_gf2p8affine_epi64_epi8::<0>(xo, mho),
                                );
                            }};
                        }
                        accum_bp_bcast!(bp_idx, q0, lo0, hi0);
                        accum_bp_bcast!(4 + bp_idx, q0, lo1, hi1);
                        accum_bp_bcast!(bp_idx, q2, lo2, hi2);
                        accum_bp_bcast!(4 + bp_idx, q2, lo3, hi3);
                    }
                    macro_rules! store_w {
                        ($idx:expr, $lo:expr, $hi:expr) => {{
                            let c0 = _mm512_permutexvar_epi8(idx_t, $lo);
                            let c1 = _mm512_permutexvar_epi8(idx_t, $hi);
                            *out.get_unchecked_mut($idx).get_unchecked_mut(v) = F128x8::from_planes(
                                _mm512_unpacklo_epi64(c0, c1),
                                _mm512_unpackhi_epi64(c0, c1),
                            );
                        }};
                    }
                    store_w!(4 * half, lo0, hi0);
                    store_w!(4 * half + 1, lo1, hi1);
                    store_w!(4 * half + 2, lo2, hi2);
                    store_w!(4 * half + 3, lo3, hi3);
                }
            }
        }
    }

    /// Idea 092 Part C: Zero-`vpermb` `fill_block8` (`transpose8_inlane_to_buf` + L1 `vpbroadcastq`).
    #[inline(never)]
    #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vbmi", enable = "gfni")]
    pub unsafe fn fill_block8_bcast(mats: &PackedByteMats<32>, blk: &[u64], out: &mut [[F128x8; VEC_ROW]]) {
        unsafe {
            let idx_t = _mm512_loadu_si512(IDX_T.as_ptr().cast());
            let src = blk.as_ptr();
            let mut buf = core::mem::MaybeUninit::<Transposed8>::uninit();
            for v in 0..VEC_ROW {
                let buf_mut = core::ptr::addr_of_mut!((*buf.as_mut_ptr()).0);
                transpose8_inlane_to_buf(src.add(8 * BLOCK_WORDS * v), buf_mut);
                let bp: *const [[u64; 8]; 8] = core::hint::black_box(core::ptr::addr_of!((*buf.as_ptr()).0));
                let mp = core::hint::black_box(mats.0.as_ptr());
                let mut lo0 = _mm512_setzero_si512();
                let mut hi0 = _mm512_setzero_si512();
                let mut lo1 = _mm512_setzero_si512();
                let mut hi1 = _mm512_setzero_si512();
                for j in 0..4 {
                    let m_base = 4 * (j & 1);
                    let qa = 2 * (j >> 1);
                    let qb = 4 + qa;
                    for bp_idx in 0..4 {
                        let me = 8 * j + 2 * bp_idx;
                        let mo = me + 1;
                        let m = m_base + bp_idx;
                        let mle = _mm512_load_si512((*mp.add(me))[0].as_ptr().cast());
                        let mhe = _mm512_load_si512((*mp.add(me))[1].as_ptr().cast());
                        let mlo = _mm512_load_si512((*mp.add(mo))[0].as_ptr().cast());
                        let mho = _mm512_load_si512((*mp.add(mo))[1].as_ptr().cast());
                        let xae = _mm512_set1_epi64((*bp)[m][qa] as i64);
                        let xao = _mm512_set1_epi64((*bp)[m][qa + 1] as i64);
                        lo0 = _mm512_ternarylogic_epi64::<0x96>(
                            lo0,
                            _mm512_gf2p8affine_epi64_epi8::<0>(xae, mle),
                            _mm512_gf2p8affine_epi64_epi8::<0>(xao, mlo),
                        );
                        hi0 = _mm512_ternarylogic_epi64::<0x96>(
                            hi0,
                            _mm512_gf2p8affine_epi64_epi8::<0>(xae, mhe),
                            _mm512_gf2p8affine_epi64_epi8::<0>(xao, mho),
                        );
                        let xbe = _mm512_set1_epi64((*bp)[m][qb] as i64);
                        let xbo = _mm512_set1_epi64((*bp)[m][qb + 1] as i64);
                        lo1 = _mm512_ternarylogic_epi64::<0x96>(
                            lo1,
                            _mm512_gf2p8affine_epi64_epi8::<0>(xbe, mle),
                            _mm512_gf2p8affine_epi64_epi8::<0>(xbo, mlo),
                        );
                        hi1 = _mm512_ternarylogic_epi64::<0x96>(
                            hi1,
                            _mm512_gf2p8affine_epi64_epi8::<0>(xbe, mhe),
                            _mm512_gf2p8affine_epi64_epi8::<0>(xbo, mho),
                        );
                    }
                }
                let c00 = _mm512_permutexvar_epi8(idx_t, lo0);
                let c01 = _mm512_permutexvar_epi8(idx_t, hi0);
                *out.get_unchecked_mut(0).get_unchecked_mut(v) = F128x8::from_planes(
                    _mm512_unpacklo_epi64(c00, c01),
                    _mm512_unpackhi_epi64(c00, c01),
                );
                let c10 = _mm512_permutexvar_epi8(idx_t, lo1);
                let c11 = _mm512_permutexvar_epi8(idx_t, hi1);
                *out.get_unchecked_mut(1).get_unchecked_mut(v) = F128x8::from_planes(
                    _mm512_unpacklo_epi64(c10, c11),
                    _mm512_unpackhi_epi64(c10, c11),
                );
            }
        }
    }

    /// Idea 092 Part C: Zero-`vpermb` `fill_block10_pair` (`transpose8_inlane_to_buf` + L1 `vpbroadcastq`).
    #[inline(never)]
    #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vbmi", enable = "gfni")]
    pub unsafe fn fill_block10_pair_bcast(
        mats: &[PackedByteMats<32>; 4],
        blk0: &[u64],
        blk1: &[u64],
        out: &mut [F128x8; VEC_ROW],
    ) {
        unsafe {
            let idx_t = _mm512_loadu_si512(IDX_T.as_ptr().cast());
            let src0 = blk0.as_ptr();
            let src1 = blk1.as_ptr();
            let mut buf0 = core::mem::MaybeUninit::<Transposed8>::uninit();
            let mut buf1 = core::mem::MaybeUninit::<Transposed8>::uninit();
            for v in 0..VEC_ROW {
                transpose8_inlane_to_buf(src0.add(8 * BLOCK_WORDS * v), core::ptr::addr_of_mut!((*buf0.as_mut_ptr()).0));
                transpose8_inlane_to_buf(src1.add(8 * BLOCK_WORDS * v), core::ptr::addr_of_mut!((*buf1.as_mut_ptr()).0));
                let bp0: *const [[u64; 8]; 8] = core::hint::black_box(core::ptr::addr_of!((*buf0.as_ptr()).0));
                let bp1: *const [[u64; 8]; 8] = core::hint::black_box(core::ptr::addr_of!((*buf1.as_ptr()).0));
                let mut lo = _mm512_setzero_si512();
                let mut hi = _mm512_setzero_si512();
                macro_rules! accum4_bcast {
                    ($bp:expr, $half:expr, $m:expr) => {{
                        let mp = core::hint::black_box($m.0.as_ptr());
                        for j in 0..4 {
                            let m_base = 4 * (j & 1);
                            let q = 4 * $half + 2 * (j >> 1);
                            for bp_idx in 0..4 {
                                let me = 8 * j + 2 * bp_idx;
                                let mo = me + 1;
                                let m = m_base + bp_idx;
                                let mle = _mm512_load_si512((*mp.add(me))[0].as_ptr().cast());
                                let mhe = _mm512_load_si512((*mp.add(me))[1].as_ptr().cast());
                                let mlo = _mm512_load_si512((*mp.add(mo))[0].as_ptr().cast());
                                let mho = _mm512_load_si512((*mp.add(mo))[1].as_ptr().cast());
                                let xe = _mm512_set1_epi64((*$bp)[m][q] as i64);
                                let xo = _mm512_set1_epi64((*$bp)[m][q + 1] as i64);
                                lo = _mm512_ternarylogic_epi64::<0x96>(
                                    lo,
                                    _mm512_gf2p8affine_epi64_epi8::<0>(xe, mle),
                                    _mm512_gf2p8affine_epi64_epi8::<0>(xo, mlo),
                                );
                                hi = _mm512_ternarylogic_epi64::<0x96>(
                                    hi,
                                    _mm512_gf2p8affine_epi64_epi8::<0>(xe, mhe),
                                    _mm512_gf2p8affine_epi64_epi8::<0>(xo, mho),
                                );
                            }
                        }
                    }};
                }
                accum4_bcast!(bp0, 0, mats[0]);
                accum4_bcast!(bp0, 1, mats[1]);
                accum4_bcast!(bp1, 0, mats[2]);
                accum4_bcast!(bp1, 1, mats[3]);
                let c0 = _mm512_permutexvar_epi8(idx_t, lo);
                let c1 = _mm512_permutexvar_epi8(idx_t, hi);
                *out.get_unchecked_mut(v) = F128x8::from_planes(
                    _mm512_unpacklo_epi64(c0, c1),
                    _mm512_unpackhi_epi64(c0, c1),
                );
            }
        }
    }

    /// Idea 092 Part C: Zero-`vpermb` `fill_block9` (`transpose8_inlane_to_buf` + L1 `vpbroadcastq`).
    #[inline(never)]
    #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vbmi", enable = "gfni")]
    pub unsafe fn fill_block9_bcast(
        mats: &[PackedByteMats<32>; 2],
        blk: &[u64],
        out: &mut [F128x8; VEC_ROW],
    ) {
        unsafe {
            let idx_t = _mm512_loadu_si512(IDX_T.as_ptr().cast());
            let src = blk.as_ptr();
            let mut buf = core::mem::MaybeUninit::<Transposed8>::uninit();
            for v in 0..VEC_ROW {
                let buf_mut = core::ptr::addr_of_mut!((*buf.as_mut_ptr()).0);
                transpose8_inlane_to_buf(src.add(8 * BLOCK_WORDS * v), buf_mut);
                let bp: *const [[u64; 8]; 8] = core::hint::black_box(core::ptr::addr_of!((*buf.as_ptr()).0));
                let mut lo = _mm512_setzero_si512();
                let mut hi = _mm512_setzero_si512();
                for half in 0..2 {
                    let mp = core::hint::black_box(mats[half].0.as_ptr());
                    for j in 0..4 {
                        let m_base = 4 * (j & 1);
                        let q = 4 * half + 2 * (j >> 1);
                        for bp_idx in 0..4 {
                            let me = 8 * j + 2 * bp_idx;
                            let mo = me + 1;
                            let m = m_base + bp_idx;
                            let mle = _mm512_load_si512((*mp.add(me))[0].as_ptr().cast());
                            let mhe = _mm512_load_si512((*mp.add(me))[1].as_ptr().cast());
                            let mlo = _mm512_load_si512((*mp.add(mo))[0].as_ptr().cast());
                            let mho = _mm512_load_si512((*mp.add(mo))[1].as_ptr().cast());
                            let xe = _mm512_set1_epi64((*bp)[m][q] as i64);
                            let xo = _mm512_set1_epi64((*bp)[m][q + 1] as i64);
                            lo = _mm512_ternarylogic_epi64::<0x96>(
                                lo,
                                _mm512_gf2p8affine_epi64_epi8::<0>(xe, mle),
                                _mm512_gf2p8affine_epi64_epi8::<0>(xo, mlo),
                            );
                            hi = _mm512_ternarylogic_epi64::<0x96>(
                                hi,
                                _mm512_gf2p8affine_epi64_epi8::<0>(xe, mhe),
                                _mm512_gf2p8affine_epi64_epi8::<0>(xo, mho),
                            );
                        }
                    }
                }
                let c0 = _mm512_permutexvar_epi8(idx_t, lo);
                let c1 = _mm512_permutexvar_epi8(idx_t, hi);
                *out.get_unchecked_mut(v) = F128x8::from_planes(
                    _mm512_unpacklo_epi64(c0, c1),
                    _mm512_unpackhi_epi64(c0, c1),
                );
            }
        }
    }

    const fn make_idx_b(b: u8) -> [u8; 64] {
        let mut out = [0u8; 64];
        let mut i = 0;
        while i < 64 {
            out[i] = ((i & 7) as u8) * 8 + b;
            i += 1;
        }
        out
    }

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

    const IDX_B: [[u8; 64]; 8] = [
        make_idx_b(0), make_idx_b(1), make_idx_b(2), make_idx_b(3),
        make_idx_b(4), make_idx_b(5), make_idx_b(6), make_idx_b(7),
    ];
    const IDX_T: [u8; 64] = make_idx_t();

    #[inline(always)]
    unsafe fn transpose8_at(p: *const u64) -> [__m512i; 8] {
        unsafe {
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
    }

    /// Transpose one 5-lane Keccak row (`40` vectors = `20 KiB` L1d-resident) across all `8` block words.
    #[inline(never)]
    #[target_feature(enable = "avx512f", enable = "avx512bw")]
    pub unsafe fn transpose_row_y(blk: &[u64], row_y: usize, dst: &mut [[__m512i; 40]; BLOCK_WORDS]) {
        unsafe {
            let src = blk.as_ptr().add(8 * BLOCK_WORDS * 40 * row_y);
            for v in 0..40 {
                let ww = transpose8_at(src.add(8 * BLOCK_WORDS * v));
                for wi in 0..BLOCK_WORDS {
                    *dst.get_unchecked_mut(wi).get_unchecked_mut(v) = ww[wi];
                }
            }
        }
    }

    /// Fill `4 × 40` `F128x8` vectors (`20 KiB` L1d-resident) for one `row_y` (`5` lanes) from its transposed word.
    #[inline(never)]
    #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vbmi", enable = "gfni")]
    pub unsafe fn fill_quad45_row_y(
        mats: &PackedByteMats<2>,
        tw: &[__m512i; 40],
        rows: &mut [[F128x8; 40]; 4],
    ) {
        unsafe {
            let idx_b: [__m512i; 8] = std::array::from_fn(|b| _mm512_loadu_si512(IDX_B[b].as_ptr().cast()));
            let idx_t = _mm512_loadu_si512(IDX_T.as_ptr().cast());
            let m0l = _mm512_load_si512(mats.0[0][0].as_ptr().cast());
            let m0h = _mm512_load_si512(mats.0[0][1].as_ptr().cast());
            let m1l = _mm512_load_si512(mats.0[1][0].as_ptr().cast());
            let m1h = _mm512_load_si512(mats.0[1][1].as_ptr().cast());
            let src = tw.as_ptr();
            let r0 = rows[0].as_mut_ptr();
            let r1 = rows[1].as_mut_ptr();
            let r2 = rows[2].as_mut_ptr();
            let r3 = rows[3].as_mut_ptr();
            for v in 0..40 {
                let w = _mm512_loadu_si512(src.add(v).cast());
                let dsts = [r0.add(v), r1.add(v), r2.add(v), r3.add(v)];
                for (r, dst) in dsts.into_iter().enumerate() {
                    let xe = _mm512_permutexvar_epi8(idx_b[2 * r], w);
                    let xo = _mm512_permutexvar_epi8(idx_b[2 * r + 1], w);
                    let lo_acc = _mm512_xor_si512(
                        _mm512_gf2p8affine_epi64_epi8::<0>(xe, m0l),
                        _mm512_gf2p8affine_epi64_epi8::<0>(xo, m1l),
                    );
                    let hi_acc = _mm512_xor_si512(
                        _mm512_gf2p8affine_epi64_epi8::<0>(xe, m0h),
                        _mm512_gf2p8affine_epi64_epi8::<0>(xo, m1h),
                    );
                    let c0 = _mm512_permutexvar_epi8(idx_t, lo_acc);
                    let c1 = _mm512_permutexvar_epi8(idx_t, hi_acc);
                    *dst = F128x8::from_planes(
                        _mm512_unpacklo_epi64(c0, c1),
                        _mm512_unpackhi_epi64(c0, c1),
                    );
                }
            }
        }
    }

    #[allow(dead_code)]
    #[inline(never)]
    #[target_feature(enable = "avx512f", enable = "avx512bw")]
    pub unsafe fn transpose_block(blk: &[u64], dst: &mut [[__m512i; VEC_ROW]; BLOCK_WORDS]) {
        unsafe {
            let src = blk.as_ptr();
            for v in 0..VEC_ROW {
                let ww = transpose8_at(src.add(8 * BLOCK_WORDS * v));
                for wi in 0..BLOCK_WORDS {
                    *dst.get_unchecked_mut(wi).get_unchecked_mut(v) = ww[wi];
                }
            }
        }
    }

    #[allow(dead_code)]
    #[inline(never)]
    #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vbmi", enable = "gfni")]
    pub unsafe fn fill_quad45_transposed(
        mats: &PackedByteMats<2>,
        tw: &[__m512i; VEC_ROW],
        rows: &mut [[F128x8; VEC_ROW]],
    ) {
        unsafe {
            let idx_b: [__m512i; 8] = std::array::from_fn(|b| _mm512_loadu_si512(IDX_B[b].as_ptr().cast()));
            let idx_t = _mm512_loadu_si512(IDX_T.as_ptr().cast());
            let m0l = _mm512_load_si512(mats.0[0][0].as_ptr().cast());
            let m0h = _mm512_load_si512(mats.0[0][1].as_ptr().cast());
            let m1l = _mm512_load_si512(mats.0[1][0].as_ptr().cast());
            let m1h = _mm512_load_si512(mats.0[1][1].as_ptr().cast());
            let src = tw.as_ptr();
            let r0 = rows[0].as_mut_ptr();
            let r1 = rows[1].as_mut_ptr();
            let r2 = rows[2].as_mut_ptr();
            let r3 = rows[3].as_mut_ptr();
            for v in 0..VEC_ROW {
                let w = _mm512_loadu_si512(src.add(v).cast());
                let dsts = [r0.add(v), r1.add(v), r2.add(v), r3.add(v)];
                for (r, dst) in dsts.into_iter().enumerate() {
                    let xe = _mm512_permutexvar_epi8(idx_b[2 * r], w);
                    let xo = _mm512_permutexvar_epi8(idx_b[2 * r + 1], w);
                    let lo_acc = _mm512_xor_si512(
                        _mm512_gf2p8affine_epi64_epi8::<0>(xe, m0l),
                        _mm512_gf2p8affine_epi64_epi8::<0>(xo, m1l),
                    );
                    let hi_acc = _mm512_xor_si512(
                        _mm512_gf2p8affine_epi64_epi8::<0>(xe, m0h),
                        _mm512_gf2p8affine_epi64_epi8::<0>(xo, m1h),
                    );
                    let c0 = _mm512_permutexvar_epi8(idx_t, lo_acc);
                    let c1 = _mm512_permutexvar_epi8(idx_t, hi_acc);
                    *dst = F128x8::from_planes(
                        _mm512_unpacklo_epi64(c0, c1),
                        _mm512_unpackhi_epi64(c0, c1),
                    );
                }
            }
        }
    }

    #[inline(always)]
    pub unsafe fn fill_block67(mats: &PackedByteMats<8>, blk: &[u64], out: &mut [[F128x8; VEC_ROW]]) {
        unsafe {
            if unpacked_bcast_enabled() {
                fill_block67_bcast(mats, blk, out);
            } else {
                fill_block67_vpermb(mats, blk, out);
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vbmi", enable = "gfni")]
    pub unsafe fn fill_block67_vpermb(mats: &PackedByteMats<8>, blk: &[u64], out: &mut [[F128x8; VEC_ROW]]) {
        unsafe {
            let idx_t = _mm512_loadu_si512(IDX_T.as_ptr().cast());
            let src = blk.as_ptr();
            for v in 0..VEC_ROW {
                let ww = transpose8_at(src.add(8 * BLOCK_WORDS * v));
                for half in 0..2 {
                    let w0 = ww[4 * half];
                    let w1 = ww[4 * half + 1];
                    let w2 = ww[4 * half + 2];
                    let w3 = ww[4 * half + 3];
                    let (mut lo0, mut hi0, mut lo1, mut hi1, mut lo2, mut hi2, mut lo3, mut hi3);
                    {
                        let ib0 = _mm512_loadu_si512(IDX_B[0].as_ptr().cast());
                        let ib1 = _mm512_loadu_si512(IDX_B[1].as_ptr().cast());
                        let mle = _mm512_load_si512(mats.0[0][0].as_ptr().cast());
                        let mhe = _mm512_load_si512(mats.0[0][1].as_ptr().cast());
                        let mlo = _mm512_load_si512(mats.0[1][0].as_ptr().cast());
                        let mho = _mm512_load_si512(mats.0[1][1].as_ptr().cast());
                        macro_rules! first_bp {
                            ($w:expr) => {{
                                let xe = _mm512_permutexvar_epi8(ib0, $w);
                                let xo = _mm512_permutexvar_epi8(ib1, $w);
                                (
                                    _mm512_xor_si512(
                                        _mm512_gf2p8affine_epi64_epi8::<0>(xe, mle),
                                        _mm512_gf2p8affine_epi64_epi8::<0>(xo, mlo),
                                    ),
                                    _mm512_xor_si512(
                                        _mm512_gf2p8affine_epi64_epi8::<0>(xe, mhe),
                                        _mm512_gf2p8affine_epi64_epi8::<0>(xo, mho),
                                    ),
                                )
                            }};
                        }
                        (lo0, hi0) = first_bp!(w0);
                        (lo1, hi1) = first_bp!(w1);
                        (lo2, hi2) = first_bp!(w2);
                        (lo3, hi3) = first_bp!(w3);
                    }
                    for bp in 1..4 {
                        let te = 2 * bp;
                        let to = te + 1;
                        let ib0 = _mm512_loadu_si512(IDX_B[te].as_ptr().cast());
                        let ib1 = _mm512_loadu_si512(IDX_B[to].as_ptr().cast());
                        let mle = _mm512_load_si512(mats.0[te][0].as_ptr().cast());
                        let mhe = _mm512_load_si512(mats.0[te][1].as_ptr().cast());
                        let mlo = _mm512_load_si512(mats.0[to][0].as_ptr().cast());
                        let mho = _mm512_load_si512(mats.0[to][1].as_ptr().cast());
                        macro_rules! accum_bp {
                            ($w:expr, $lo:expr, $hi:expr) => {{
                                let xe = _mm512_permutexvar_epi8(ib0, $w);
                                let xo = _mm512_permutexvar_epi8(ib1, $w);
                                $lo = _mm512_ternarylogic_epi64::<0x96>(
                                    $lo,
                                    _mm512_gf2p8affine_epi64_epi8::<0>(xe, mle),
                                    _mm512_gf2p8affine_epi64_epi8::<0>(xo, mlo),
                                );
                                $hi = _mm512_ternarylogic_epi64::<0x96>(
                                    $hi,
                                    _mm512_gf2p8affine_epi64_epi8::<0>(xe, mhe),
                                    _mm512_gf2p8affine_epi64_epi8::<0>(xo, mho),
                                );
                            }};
                        }
                        accum_bp!(w0, lo0, hi0);
                        accum_bp!(w1, lo1, hi1);
                        accum_bp!(w2, lo2, hi2);
                        accum_bp!(w3, lo3, hi3);
                    }
                    macro_rules! store_w {
                        ($idx:expr, $lo:expr, $hi:expr) => {{
                            let c0 = _mm512_permutexvar_epi8(idx_t, $lo);
                            let c1 = _mm512_permutexvar_epi8(idx_t, $hi);
                            *out.get_unchecked_mut($idx).get_unchecked_mut(v) = F128x8::from_planes(
                                _mm512_unpacklo_epi64(c0, c1),
                                _mm512_unpackhi_epi64(c0, c1),
                            );
                        }};
                    }
                    store_w!(4 * half, lo0, hi0);
                    store_w!(4 * half + 1, lo1, hi1);
                    store_w!(4 * half + 2, lo2, hi2);
                    store_w!(4 * half + 3, lo3, hi3);
                }
            }
        }
    }

    /// Fold one 512-instance witness block (`8` `u64` words/bit) with `eq8` (`256` F128s -> `PackedByteMats<32>`)
    /// directly into `2` `F128x8` rows (`out[0]` = words `0..4`, `out[1]` = words `4..8`), sharing every matrix load.
    #[inline(always)]
    pub unsafe fn fill_block8(mats: &PackedByteMats<32>, blk: &[u64], out: &mut [[F128x8; VEC_ROW]]) {
        unsafe {
            if unpacked_bcast_enabled() {
                fill_block8_bcast(mats, blk, out);
            } else {
                fill_block8_vpermb(mats, blk, out);
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vbmi", enable = "gfni")]
    pub unsafe fn fill_block8_vpermb(mats: &PackedByteMats<32>, blk: &[u64], out: &mut [[F128x8; VEC_ROW]]) {
        unsafe {
            let idx_t = _mm512_loadu_si512(IDX_T.as_ptr().cast());
            let src = blk.as_ptr();
            for v in 0..VEC_ROW {
                let ww = transpose8_at(src.add(8 * BLOCK_WORDS * v));
                let mut lo0 = _mm512_setzero_si512();
                let mut hi0 = _mm512_setzero_si512();
                let mut lo1 = _mm512_setzero_si512();
                let mut hi1 = _mm512_setzero_si512();
                for j in 0..4 {
                    let wa = ww[j];
                    let wb = ww[4 + j];
                    for bp in 0..4 {
                        let be = 2 * bp;
                        let bo = be + 1;
                        let me = 8 * j + be;
                        let mo = 8 * j + bo;
                        let ib0 = _mm512_loadu_si512(IDX_B[be].as_ptr().cast());
                        let ib1 = _mm512_loadu_si512(IDX_B[bo].as_ptr().cast());
                        let mle = _mm512_load_si512(mats.0[me][0].as_ptr().cast());
                        let mhe = _mm512_load_si512(mats.0[me][1].as_ptr().cast());
                        let mlo = _mm512_load_si512(mats.0[mo][0].as_ptr().cast());
                        let mho = _mm512_load_si512(mats.0[mo][1].as_ptr().cast());
                        let xae = _mm512_permutexvar_epi8(ib0, wa);
                        let xao = _mm512_permutexvar_epi8(ib1, wa);
                        lo0 = _mm512_ternarylogic_epi64::<0x96>(
                            lo0,
                            _mm512_gf2p8affine_epi64_epi8::<0>(xae, mle),
                            _mm512_gf2p8affine_epi64_epi8::<0>(xao, mlo),
                        );
                        hi0 = _mm512_ternarylogic_epi64::<0x96>(
                            hi0,
                            _mm512_gf2p8affine_epi64_epi8::<0>(xae, mhe),
                            _mm512_gf2p8affine_epi64_epi8::<0>(xao, mho),
                        );
                        let xbe = _mm512_permutexvar_epi8(ib0, wb);
                        let xbo = _mm512_permutexvar_epi8(ib1, wb);
                        lo1 = _mm512_ternarylogic_epi64::<0x96>(
                            lo1,
                            _mm512_gf2p8affine_epi64_epi8::<0>(xbe, mle),
                            _mm512_gf2p8affine_epi64_epi8::<0>(xbo, mlo),
                        );
                        hi1 = _mm512_ternarylogic_epi64::<0x96>(
                            hi1,
                            _mm512_gf2p8affine_epi64_epi8::<0>(xbe, mhe),
                            _mm512_gf2p8affine_epi64_epi8::<0>(xbo, mho),
                        );
                    }
                }
                let c00 = _mm512_permutexvar_epi8(idx_t, lo0);
                let c01 = _mm512_permutexvar_epi8(idx_t, hi0);
                *out.get_unchecked_mut(0).get_unchecked_mut(v) = F128x8::from_planes(
                    _mm512_unpacklo_epi64(c00, c01),
                    _mm512_unpackhi_epi64(c00, c01),
                );
                let c10 = _mm512_permutexvar_epi8(idx_t, lo1);
                let c11 = _mm512_permutexvar_epi8(idx_t, hi1);
                *out.get_unchecked_mut(1).get_unchecked_mut(v) = F128x8::from_planes(
                    _mm512_unpacklo_epi64(c10, c11),
                    _mm512_unpackhi_epi64(c10, c11),
                );
            }
        }
    }

    /// Fold two consecutive 512-instance witness blocks (`1024` instances) with `eq10` (`4 × PackedByteMats<32>`)
    /// directly into ONE `F128x8` row of the L3-resident Round-10 table (`1` unpack + `1` store per 2 blocks).
    #[inline(always)]
    pub unsafe fn fill_block10_pair(
        mats: &[PackedByteMats<32>; 4],
        blk0: &[u64],
        blk1: &[u64],
        out: &mut [F128x8; VEC_ROW],
    ) {
        unsafe {
            if unpacked_bcast_enabled() {
                fill_block10_pair_bcast(mats, blk0, blk1, out);
            } else {
                fill_block10_pair_vpermb(mats, blk0, blk1, out);
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vbmi", enable = "gfni")]
    pub unsafe fn fill_block10_pair_vpermb(
        mats: &[PackedByteMats<32>; 4],
        blk0: &[u64],
        blk1: &[u64],
        out: &mut [F128x8; VEC_ROW],
    ) {
        unsafe {
            let idx_t = _mm512_loadu_si512(IDX_T.as_ptr().cast());
            let src0 = blk0.as_ptr();
            let src1 = blk1.as_ptr();
            for v in 0..VEC_ROW {
                let ww0 = transpose8_at(src0.add(8 * BLOCK_WORDS * v));
                let ww1 = transpose8_at(src1.add(8 * BLOCK_WORDS * v));
                let mut lo = _mm512_setzero_si512();
                let mut hi = _mm512_setzero_si512();
                macro_rules! accum4 {
                    ($warr:expr, $off:expr, $m:expr) => {
                        for j in 0..4 {
                            let w = $warr[$off + j];
                            for bp in 0..4 {
                                let be = 2 * bp;
                                let bo = be + 1;
                                let me = 8 * j + be;
                                let mo = 8 * j + bo;
                                let ib0 = _mm512_loadu_si512(IDX_B[be].as_ptr().cast());
                                let ib1 = _mm512_loadu_si512(IDX_B[bo].as_ptr().cast());
                                let mle = _mm512_load_si512($m.0[me][0].as_ptr().cast());
                                let mhe = _mm512_load_si512($m.0[me][1].as_ptr().cast());
                                let mlo = _mm512_load_si512($m.0[mo][0].as_ptr().cast());
                                let mho = _mm512_load_si512($m.0[mo][1].as_ptr().cast());
                                let xe = _mm512_permutexvar_epi8(ib0, w);
                                let xo = _mm512_permutexvar_epi8(ib1, w);
                                lo = _mm512_ternarylogic_epi64::<0x96>(
                                    lo,
                                    _mm512_gf2p8affine_epi64_epi8::<0>(xe, mle),
                                    _mm512_gf2p8affine_epi64_epi8::<0>(xo, mlo),
                                );
                                hi = _mm512_ternarylogic_epi64::<0x96>(
                                    hi,
                                    _mm512_gf2p8affine_epi64_epi8::<0>(xe, mhe),
                                    _mm512_gf2p8affine_epi64_epi8::<0>(xo, mho),
                                );
                            }
                        }
                    };
                }
                accum4!(ww0, 0, mats[0]);
                accum4!(ww0, 4, mats[1]);
                accum4!(ww1, 0, mats[2]);
                accum4!(ww1, 4, mats[3]);
                let c0 = _mm512_permutexvar_epi8(idx_t, lo);
                let c1 = _mm512_permutexvar_epi8(idx_t, hi);
                *out.get_unchecked_mut(v) = F128x8::from_planes(
                    _mm512_unpacklo_epi64(c0, c1),
                    _mm512_unpackhi_epi64(c0, c1),
                );
            }
        }
    }

    /// Fill `4 × 40` `F128x8` vectors (`20 KiB` L1d-resident) for rounds `5, 6` (`eq5` = `32` F128s -> `PackedByteMats<4>`)
    /// from 2 consecutive transposed words `(tw0, tw1)` of one `row_y`:
    /// `row 0` = bytes `0..4` of `tw0`, `row 1` = bytes `4..8` of `tw0`, `row 2` = bytes `0..4` of `tw1`, `row 3` = bytes `4..8` of `tw1`.
    #[inline(never)]
    #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vbmi", enable = "gfni")]
    pub unsafe fn fill_quad56_row_y(
        mats: &PackedByteMats<4>,
        tw0: &[__m512i; 40],
        tw1: &[__m512i; 40],
        rows: &mut [[F128x8; 40]; 4],
    ) {
        unsafe {
            let idx_b: [__m512i; 8] = std::array::from_fn(|b| _mm512_loadu_si512(IDX_B[b].as_ptr().cast()));
            let idx_t = _mm512_loadu_si512(IDX_T.as_ptr().cast());
            let ml: [__m512i; 4] = std::array::from_fn(|b| _mm512_load_si512(mats.0[b][0].as_ptr().cast()));
            let mh: [__m512i; 4] = std::array::from_fn(|b| _mm512_load_si512(mats.0[b][1].as_ptr().cast()));
            let s0 = tw0.as_ptr();
            let s1 = tw1.as_ptr();
            let r0 = rows[0].as_mut_ptr();
            let r1 = rows[1].as_mut_ptr();
            let r2 = rows[2].as_mut_ptr();
            let r3 = rows[3].as_mut_ptr();
            for v in 0..40 {
                let wa = _mm512_loadu_si512(s0.add(v).cast());
                let wb = _mm512_loadu_si512(s1.add(v).cast());
                macro_rules! eval_half {
                    ($w:expr, $boff:expr, $dst:expr) => {{
                        let x0 = _mm512_permutexvar_epi8(idx_b[$boff], $w);
                        let x1 = _mm512_permutexvar_epi8(idx_b[$boff + 1], $w);
                        let x2 = _mm512_permutexvar_epi8(idx_b[$boff + 2], $w);
                        let x3 = _mm512_permutexvar_epi8(idx_b[$boff + 3], $w);
                        let mut lo = _mm512_xor_si512(
                            _mm512_gf2p8affine_epi64_epi8::<0>(x0, ml[0]),
                            _mm512_gf2p8affine_epi64_epi8::<0>(x1, ml[1]),
                        );
                        lo = _mm512_ternarylogic_epi64::<0x96>(
                            lo,
                            _mm512_gf2p8affine_epi64_epi8::<0>(x2, ml[2]),
                            _mm512_gf2p8affine_epi64_epi8::<0>(x3, ml[3]),
                        );
                        let mut hi = _mm512_xor_si512(
                            _mm512_gf2p8affine_epi64_epi8::<0>(x0, mh[0]),
                            _mm512_gf2p8affine_epi64_epi8::<0>(x1, mh[1]),
                        );
                        hi = _mm512_ternarylogic_epi64::<0x96>(
                            hi,
                            _mm512_gf2p8affine_epi64_epi8::<0>(x2, mh[2]),
                            _mm512_gf2p8affine_epi64_epi8::<0>(x3, mh[3]),
                        );
                        let c0 = _mm512_permutexvar_epi8(idx_t, lo);
                        let c1 = _mm512_permutexvar_epi8(idx_t, hi);
                        *$dst = F128x8::from_planes(
                            _mm512_unpacklo_epi64(c0, c1),
                            _mm512_unpackhi_epi64(c0, c1),
                        );
                    }};
                }
                eval_half!(wa, 0, r0.add(v));
                eval_half!(wa, 4, r1.add(v));
                eval_half!(wb, 0, r2.add(v));
                eval_half!(wb, 4, r3.add(v));
            }
        }
    }

    /// Fill `4 × 40` `F128x8` vectors (`20 KiB` L1d-resident) for rounds `7, 8` (`eq7` = `128` F128s -> `PackedByteMats<16>`)
    /// directly from one 512-instance witness block for one `row_y`:
    /// `row r` folds words `2*r` and `2*r + 1` (`16` bytes = `128` instances).
    #[inline(always)]
    pub unsafe fn fill_quad78_row_y(
        mats: &PackedByteMats<16>,
        blk: &[u64],
        row_y: usize,
        rows: &mut [[F128x8; 40]; 4],
    ) {
        unsafe {
            if unpacked_bcast_enabled() {
                fill_quad78_row_y_bcast(mats, blk, row_y, rows);
            } else {
                fill_quad78_row_y_vpermb(mats, blk, row_y, rows);
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vbmi", enable = "gfni")]
    pub unsafe fn fill_quad78_row_y_vpermb(
        mats: &PackedByteMats<16>,
        blk: &[u64],
        row_y: usize,
        rows: &mut [[F128x8; 40]; 4],
    ) {
        unsafe {
            let idx_t = _mm512_loadu_si512(IDX_T.as_ptr().cast());
            let src = blk.as_ptr().add(8 * BLOCK_WORDS * 40 * row_y);
            for v in 0..40 {
                let ww = transpose8_at(src.add(8 * BLOCK_WORDS * v));
                let mut lo = [_mm512_setzero_si512(); 4];
                let mut hi = [_mm512_setzero_si512(); 4];
                for j in 0..2 {
                    for bp in 0..4 {
                        let be = 2 * bp;
                        let bo = be + 1;
                        let me = 8 * j + be;
                        let mo = 8 * j + bo;
                        let ib0 = _mm512_loadu_si512(IDX_B[be].as_ptr().cast());
                        let ib1 = _mm512_loadu_si512(IDX_B[bo].as_ptr().cast());
                        let mle = _mm512_load_si512(mats.0[me][0].as_ptr().cast());
                        let mhe = _mm512_load_si512(mats.0[me][1].as_ptr().cast());
                        let mlo = _mm512_load_si512(mats.0[mo][0].as_ptr().cast());
                        let mho = _mm512_load_si512(mats.0[mo][1].as_ptr().cast());
                        for r in 0..4 {
                            let w = ww[2 * r + j];
                            let xe = _mm512_permutexvar_epi8(ib0, w);
                            let xo = _mm512_permutexvar_epi8(ib1, w);
                            lo[r] = _mm512_ternarylogic_epi64::<0x96>(
                                lo[r],
                                _mm512_gf2p8affine_epi64_epi8::<0>(xe, mle),
                                _mm512_gf2p8affine_epi64_epi8::<0>(xo, mlo),
                            );
                            hi[r] = _mm512_ternarylogic_epi64::<0x96>(
                                hi[r],
                                _mm512_gf2p8affine_epi64_epi8::<0>(xe, mhe),
                                _mm512_gf2p8affine_epi64_epi8::<0>(xo, mho),
                            );
                        }
                    }
                }
                for r in 0..4 {
                    let c0 = _mm512_permutexvar_epi8(idx_t, lo[r]);
                    let c1 = _mm512_permutexvar_epi8(idx_t, hi[r]);
                    *rows.get_unchecked_mut(r).get_unchecked_mut(v) = F128x8::from_planes(
                        _mm512_unpacklo_epi64(c0, c1),
                        _mm512_unpackhi_epi64(c0, c1),
                    );
                }
            }
        }
    }

    /// Fold ONE 512-instance witness block directly with `eq9` (`2 × PackedByteMats<32>`) into ONE `F128x8` row
    /// of the `25 MiB` L3-resident Round-9 table (`1` unpack + `1` store per block!).
    #[inline(always)]
    pub unsafe fn fill_block9(
        mats: &[PackedByteMats<32>; 2],
        blk: &[u64],
        out: &mut [F128x8; VEC_ROW],
    ) {
        unsafe {
            if unpacked_bcast_enabled() {
                fill_block9_bcast(mats, blk, out);
            } else {
                fill_block9_vpermb(mats, blk, out);
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vbmi", enable = "gfni")]
    pub unsafe fn fill_block9_vpermb(
        mats: &[PackedByteMats<32>; 2],
        blk: &[u64],
        out: &mut [F128x8; VEC_ROW],
    ) {
        unsafe {
            let idx_t = _mm512_loadu_si512(IDX_T.as_ptr().cast());
            let src = blk.as_ptr();
            for v in 0..VEC_ROW {
                let ww = transpose8_at(src.add(8 * BLOCK_WORDS * v));
                let mut lo = _mm512_setzero_si512();
                let mut hi = _mm512_setzero_si512();
                for half in 0..2 {
                    let m = &mats[half];
                    for j in 0..4 {
                        let w = ww[4 * half + j];
                        for bp in 0..4 {
                            let be = 2 * bp;
                            let bo = be + 1;
                            let me = 8 * j + be;
                            let mo = 8 * j + bo;
                            let ib0 = _mm512_loadu_si512(IDX_B[be].as_ptr().cast());
                            let ib1 = _mm512_loadu_si512(IDX_B[bo].as_ptr().cast());
                            let mle = _mm512_load_si512(m.0[me][0].as_ptr().cast());
                            let mhe = _mm512_load_si512(m.0[me][1].as_ptr().cast());
                            let mlo = _mm512_load_si512(m.0[mo][0].as_ptr().cast());
                            let mho = _mm512_load_si512(m.0[mo][1].as_ptr().cast());
                            let xe = _mm512_permutexvar_epi8(ib0, w);
                            let xo = _mm512_permutexvar_epi8(ib1, w);
                            lo = _mm512_ternarylogic_epi64::<0x96>(
                                lo,
                                _mm512_gf2p8affine_epi64_epi8::<0>(xe, mle),
                                _mm512_gf2p8affine_epi64_epi8::<0>(xo, mlo),
                            );
                            hi = _mm512_ternarylogic_epi64::<0x96>(
                                hi,
                                _mm512_gf2p8affine_epi64_epi8::<0>(xe, mhe),
                                _mm512_gf2p8affine_epi64_epi8::<0>(xo, mho),
                            );
                        }
                    }
                }
                let c0 = _mm512_permutexvar_epi8(idx_t, lo);
                let c1 = _mm512_permutexvar_epi8(idx_t, hi);
                *out.get_unchecked_mut(v) = F128x8::from_planes(
                    _mm512_unpacklo_epi64(c0, c1),
                    _mm512_unpackhi_epi64(c0, c1),
                );
            }
        }
    }
}

/// Pack lane weights directly into pre-allocated `UnpackedScratch` buffers (`w_vec`, `wc_vec`),
/// eliminating `51,200 B` stack zeroing and `51,200 B` return-by-value `memcpy` on every layer.
fn pack_weights_vec_into(
    weights: &[F128],
    w_vec: &mut [F128x8; VEC_ROW],
    wc_vec: &mut [F128x8; VEC_ROW],
) {
    for v in 0..VEC_ROW {
        let base = 8 * v;
        let w8: [F128; 8] = weights[base..][..8].try_into().unwrap();
        let wc8: [F128; 8] = std::array::from_fn(|k| w8[k] + weights[along(base + k, 2)]);
        w_vec[v] = F128x8::from_array(&w8);
        wc_vec[v] = F128x8::from_array(&wc8);
    }
}

/// Evaluate the 8 quad sums `[f0, q01, f2, q23, f1, q02, q13, q0123]` over 4 `F128x8` rows.
/// Uses compact 2-ZMM `Dot8` accumulators (`16` ZMMs total), eliminating the `wr_tile` stack spill and second `r[v2]` load.
#[inline(never)]
fn quad_sums_vec(
    w_vec: &[F128x8; VEC_ROW],
    wc_vec: &[F128x8; VEC_ROW],
    rows: [&[F128x8; VEC_ROW]; 4],
) -> [F128; 8] {
    let [r0, r1, r2, r3] = rows;
    let mut a_f0 = Dot8::ZERO;
    let mut a_q01 = Dot8::ZERO;
    let mut a_f2 = Dot8::ZERO;
    let mut a_q23 = Dot8::ZERO;
    let mut a_f1 = Dot8::ZERO;
    let mut a_q02 = Dot8::ZERO;
    let mut a_q13 = Dot8::ZERO;
    let mut a_q0123 = Dot8::ZERO;
    for (lane, &(v1_base, v2_base)) in SHIFTED_VECS.iter().enumerate() {
        let v0_base = 8 * lane;
        for s in 0..8 {
            let v = v0_base + s;
            let v1 = v1_base + s;
            let v2 = v2_base + s;
            let w = w_vec[v];
            let wc = wc_vec[v];
            let wr0 = w * r0[v1];
            let wr1 = w * r1[v1];
            let wr2 = w * r2[v1];
            let wr3 = w * r3[v1];
            let b0 = r0[v2];
            let b1 = r1[v2];
            let b2 = r2[v2];
            let b3 = r3[v2];
            let wr02 = wr0 + wr2;
            let wr13 = wr1 + wr3;
            let b02 = b0 + b2;
            let b13 = b1 + b3;
            a_f0.add_mul(wc + wr0, b0);
            a_q01.add_mul(wr0 + wr1, b0 + b1);
            a_f2.add_mul(wc + wr2, b2);
            a_q23.add_mul(wr2 + wr3, b2 + b3);
            a_f1.add_mul(wc + wr1, b1);
            a_q02.add_mul(wr02, b02);
            a_q13.add_mul(wr13, b13);
            a_q0123.add_mul(wr02 + wr13, b02 + b13);
        }
    }
    [
        a_f0.reduce(),
        a_q01.reduce(),
        a_f2.reduce(),
        a_q23.reduce(),
        a_f1.reduce(),
        a_q02.reduce(),
        a_q13.reduce(),
        a_q0123.reduce(),
    ]
}

/// Evaluate `F(row)` for a single `F128x8` row on constant zero-blocks where all 4 rows of a quad
/// are identical, avoiding 7 identically-zero accumulators and 3x redundant `w * row[v1]` work.
#[inline(never)]
fn single_row_f0(
    w_vec: &[F128x8; VEC_ROW],
    wc_vec: &[F128x8; VEC_ROW],
    row: &[F128x8; VEC_ROW],
) -> F128 {
    let mut a_f0 = Dot8::ZERO;
    for (lane, &(v1_base, v2_base)) in SHIFTED_VECS.iter().enumerate() {
        let v0_base = 8 * lane;
        for s in 0..8 {
            let v = v0_base + s;
            let v1 = v1_base + s;
            let v2 = v2_base + s;
            a_f0.add_mul(wc_vec[v] + w_vec[v] * row[v1], row[v2]);
        }
    }
    a_f0.reduce()
}

/// Evaluate the 8 quad sums over ONE 5-lane Keccak row (`4 × 40` `F128x8` = `20 KiB` L1d-resident).
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vbmi",
    target_feature = "gfni",
    target_feature = "vpclmulqdq"
))]
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "vpclmulqdq"
))]
#[inline(always)]
unsafe fn xor2(a: [core::arch::x86_64::__m512i; 2], b: [core::arch::x86_64::__m512i; 2]) -> [core::arch::x86_64::__m512i; 2] {
    use core::arch::x86_64::_mm512_xor_si512;
    unsafe { [_mm512_xor_si512(a[0], b[0]), _mm512_xor_si512(a[1], b[1])] }
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "vpclmulqdq"
))]
#[inline(never)]
#[target_feature(enable = "avx512f", enable = "avx512bw", enable = "vpclmulqdq")]
unsafe fn quad_row_y_pre_wr(
    w_vec: &[F128x8; VEC_ROW],
    row_y: usize,
    rows: &[[F128x8; 40]; 4],
    wr: &mut [[F128x8; 40]; 4],
) {
    let base_v = 40 * row_y;
    for x in 0..5 {
        let v0_local = 8 * x;
        let v1_local = 8 * ((x + 1) % 5);
        for s in 0..8 {
            let v0 = v0_local + s;
            let v1 = v1_local + s;
            let w = w_vec[base_v + v0];
            wr[0][v0] = w * rows[0][v1];
            wr[1][v0] = w * rows[1][v1];
            wr[2][v0] = w * rows[2][v1];
            wr[3][v0] = w * rows[3][v1];
        }
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "vpclmulqdq"
))]
#[inline(never)]
#[target_feature(enable = "avx512f", enable = "avx512bw", enable = "vpclmulqdq")]
unsafe fn quad_row_y_half_a(
    wc_vec: &[F128x8; VEC_ROW],
    row_y: usize,
    wr: &[[F128x8; 40]; 4],
    rows: &[[F128x8; 40]; 4],
) -> [F128; 4] {
    let mut a_f0 = Dot8Raw::ZERO;
    let mut a_q01 = Dot8Raw::ZERO;
    let mut a_f2 = Dot8Raw::ZERO;
    let mut a_f1 = Dot8Raw::ZERO;
    let base_v = 40 * row_y;
    for x in 0..5 {
        let v0_local = 8 * x;
        let v2_local = 8 * ((x + 2) % 5);
        for s in 0..8 {
            let v0 = v0_local + s;
            let v2 = v2_local + s;
            let wc = wc_vec[base_v + v0];
            let wc_s = wc.karatsuba_sum();
            let w0 = wr[0][v0];
            let w1 = wr[1][v0];
            let w0_s = w0.karatsuba_sum();
            let w1_s = w1.karatsuba_sum();
            let b0 = rows[0][v2];
            let b1 = rows[1][v2];
            let b0_s = b0.karatsuba_sum();
            let b1_s = b1.karatsuba_sum();
            unsafe {
                a_f0.add_mul_presum(wc + w0, xor2(wc_s, w0_s), b0, b0_s);
                a_f1.add_mul_presum(wc + w1, xor2(wc_s, w1_s), b1, b1_s);
                a_q01.add_mul_presum(w0 + w1, xor2(w0_s, w1_s), b0 + b1, xor2(b0_s, b1_s));
                let w2 = wr[2][v0];
                let b2 = rows[2][v2];
                a_f2.add_mul(wc + w2, b2);
            }
        }
    }
    [a_f0.reduce(), a_q01.reduce(), a_f2.reduce(), a_f1.reduce()]
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "vpclmulqdq"
))]
#[inline(never)]
#[target_feature(enable = "avx512f", enable = "avx512bw", enable = "vpclmulqdq")]
unsafe fn quad_row_y_half_b(
    wr: &[[F128x8; 40]; 4],
    rows: &[[F128x8; 40]; 4],
) -> [F128; 4] {
    let mut a_q23 = Dot8Raw::ZERO;
    let mut a_q02 = Dot8Raw::ZERO;
    let mut a_q13 = Dot8Raw::ZERO;
    let mut a_q0123 = Dot8Raw::ZERO;
    for x in 0..5 {
        let v0_local = 8 * x;
        let v2_local = 8 * ((x + 2) % 5);
        for s in 0..8 {
            let v0 = v0_local + s;
            let v2 = v2_local + s;
            let w0 = wr[0][v0];
            let w1 = wr[1][v0];
            let w2 = wr[2][v0];
            let w3 = wr[3][v0];
            let b0 = rows[0][v2];
            let b1 = rows[1][v2];
            let b2 = rows[2][v2];
            let b3 = rows[3][v2];
            a_q23.add_mul(w2 + w3, b2 + b3);
            let w02 = w0 + w2;
            let b02 = b0 + b2;
            let w02_s = w02.karatsuba_sum();
            let b02_s = b02.karatsuba_sum();
            a_q02.add_mul_presum(w02, w02_s, b02, b02_s);
            let w13 = w1 + w3;
            let b13 = b1 + b3;
            let w13_s = w13.karatsuba_sum();
            let b13_s = b13.karatsuba_sum();
            a_q13.add_mul_presum(w13, w13_s, b13, b13_s);
            unsafe {
                a_q0123.add_mul_presum(w02 + w13, xor2(w02_s, w13_s), b02 + b13, xor2(b02_s, b13_s));
            }
        }
    }
    [a_q23.reduce(), a_q02.reduce(), a_q13.reduce(), a_q0123.reduce()]
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "vpclmulqdq"
))]
#[inline(always)]
fn quad_sums_row_y(
    w_vec: &[F128x8; VEC_ROW],
    wc_vec: &[F128x8; VEC_ROW],
    row_y: usize,
    rows: &[[F128x8; 40]; 4],
    wr: &mut [[F128x8; 40]; 4],
) -> [F128; 8] {
    unsafe {
        quad_row_y_pre_wr(w_vec, row_y, rows, wr);
        let [f0, q01, f2, f1] = quad_row_y_half_a(wc_vec, row_y, wr, rows);
        let [q23, q02, q13, q0123] = quad_row_y_half_b(wr, rows);
        [f0, q01, f2, q23, f1, q02, q13, q0123]
    }
}

#[cfg(not(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "vpclmulqdq"
)))]
fn quad_sums_row_y(
    w_vec: &[F128x8; VEC_ROW],
    wc_vec: &[F128x8; VEC_ROW],
    row_y: usize,
    rows: &[[F128x8; 40]; 4],
    _wr: &mut [[F128x8; 40]; 4],
) -> [F128; 8] {
    let [r0, r1, r2, r3] = rows;
    let mut a_f0 = Dot8::ZERO;
    let mut a_q01 = Dot8::ZERO;
    let mut a_f2 = Dot8::ZERO;
    let mut a_q23 = Dot8::ZERO;
    let mut a_f1 = Dot8::ZERO;
    let mut a_q02 = Dot8::ZERO;
    let mut a_q13 = Dot8::ZERO;
    let mut a_q0123 = Dot8::ZERO;
    let base_v = 40 * row_y;
    for x in 0..5 {
        let v0_local = 8 * x;
        let v1_local = 8 * ((x + 1) % 5);
        let v2_local = 8 * ((x + 2) % 5);
        for s in 0..8 {
            let v = base_v + v0_local + s;
            let v1 = v1_local + s;
            let v2 = v2_local + s;
            let w = w_vec[v];
            let wc = wc_vec[v];
            let wr0 = w * r0[v1];
            let wr1 = w * r1[v1];
            let wr2 = w * r2[v1];
            let wr3 = w * r3[v1];
            let b0 = r0[v2];
            let b1 = r1[v2];
            let b2 = r2[v2];
            let b3 = r3[v2];
            let wr02 = wr0 + wr2;
            let wr13 = wr1 + wr3;
            let b02 = b0 + b2;
            let b13 = b1 + b3;
            a_f0.add_mul(wc + wr0, b0);
            a_q01.add_mul(wr0 + wr1, b0 + b1);
            a_f2.add_mul(wc + wr2, b2);
            a_q23.add_mul(wr2 + wr3, b2 + b3);
            a_f1.add_mul(wc + wr1, b1);
            a_q02.add_mul(wr02, b02);
            a_q13.add_mul(wr13, b13);
            a_q0123.add_mul(wr02 + wr13, b02 + b13);
        }
    }
    [
        a_f0.reduce(),
        a_q01.reduce(),
        a_f2.reduce(),
        a_q23.reduce(),
        a_f1.reduce(),
        a_q02.reduce(),
        a_q13.reduce(),
        a_q0123.reduce(),
    ]
}

/// Evaluate `(f0, q01)` for a final pair of rows (when `y_vars - 6` is odd).
fn pair_sums_vec(
    w_vec: &[F128x8; VEC_ROW],
    wc_vec: &[F128x8; VEC_ROW],
    r0: &[F128x8; VEC_ROW],
    r1: &[F128x8; VEC_ROW],
) -> (F128, F128) {
    let mut a_f0 = Prod8::ZERO;
    let mut a_q01 = Prod8::ZERO;
    for (lane, &(v1_base, v2_base)) in SHIFTED_VECS.iter().enumerate() {
        let v0_base = 8 * lane;
        for s in 0..8 {
            let v = v0_base + s;
            let v1 = v1_base + s;
            let v2 = v2_base + s;
            let w = w_vec[v];
            let wc = wc_vec[v];
            let wr0 = w * r0[v1];
            let wr1 = w * r1[v1];
            let b0 = r0[v2];
            let b1 = r1[v2];
            a_f0 ^= (wc + wr0).mul_unreduced(b0);
            a_q01 ^= (wr0 + wr1).mul_unreduced(b0 + b1);
        }
    }
    (a_f0.reduce(), a_q01.reduce())
}

fn local_round_unpacked(tables: &[[F128; 4]]) -> [F128; 4] {
    let mut h = [F128::ZERO; 4];
    for pair in tables.as_chunks::<2>().0 {
        let [w, t0, t1, t2] = std::array::from_fn(|k| (pair[0][k], pair[0][k] + pair[1][k]));
        let u = (F128::ONE + t1.0, t1.1);
        let a = [
            t0.0 + u.0 * t2.0,
            t0.1 + u.0 * t2.1 + u.1 * t2.0,
            u.1 * t2.1,
        ];
        h[0] += w.0 * a[0];
        h[1] += w.0 * a[1] + w.1 * a[0];
        h[2] += w.0 * a[2] + w.1 * a[1];
        h[3] += w.1 * a[2];
    }
    h
}

/// Pass 1: bit-sliced `k = 4` SVO over the first 4 instance variables.
fn svo4_sums(
    witness: &Witness,
    rounds: &[usize],
    point: &[F128],
    w_vec: &[F128x8; VEC_ROW],
) -> Vec<F128> {
    let shape = witness.shape;
    let n_blocks = shape.n_blocks();
    let total_blks = (1 << shape.seg_log()) * n_blocks;
    let n_chunks = total_blks.div_ceil(2);
    let y_vars = point.len();
    // Macro-chunk accumulation on AVX-512 GFNI (`zero == 0`, `y_vars >= 16`):
    // accumulates 16-byte BitFold output ZMMs across `2^macro_bits` chunks (`16` chunks = `1024` bits at `y_vars = 19`)
    // so `transpose_coeff8` (`32 vpermb`) and `8 × w_vec * fv` (`48 vpclmulqdq`) run `16×` less often!
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vbmi",
        target_feature = "gfni",
        target_feature = "vpclmulqdq"
    ))]
    if witness.zero_blocks() == 0 && y_vars >= 16 && total_blks % 2 == 0 {
        use core::arch::x86_64::*;
        let macro_bits = (y_vars - 15).min(4);
        let chunks_per_macro = 1usize << macro_bits;
        let n_macro = n_chunks >> macro_bits;
        let eq_lo = eq_table(&point[4..10 + macro_bits]);
        let eq_hi = eq_table(&point[10 + macro_bits..]);
        let folds: Vec<BitFold> = (0..chunks_per_macro)
            .map(|c| BitFold::new(&eq_lo[64 * c..64 * (c + 1)]))
            .collect();
        let sums = parallel::map_reduce_with_state(
            n_macro,
            || {
                let acc_o = alloc_zeroed_box_acc_o();
                (
                    LayerScratch::default(),
                    LayerScratch::default(),
                    alloc_zeroed_u64_vec(5 * TERNARY_4 * U_STRIDE),
                    acc_o,
                )
            },
            || [F128Unreduced::ZERO; TERNARY_4],
            |(s0, s1, u_bits, acc_o), acc, mc| {
                let eq_mc = eq_hi[mc];
                if eq_mc.is_zero() {
                    return;
                }
                for row_y in 0..5 {
                    for c in 0..chunks_per_macro {
                        let chunk = (mc << macro_bits) + c;
                        let g0 = 2 * chunk;
                        let g1 = g0 + 1;
                        let blk0 = witness.layer_in(rounds[g0 / n_blocks], g0 % n_blocks, s0);
                        let blk1 = witness.layer_in(rounds[g1 / n_blocks], g1 % n_blocks, s1);
                        for x in 0..5 {
                            let lane = 5 * row_y + x;
                            let x_dst = &mut u_bits[x * TERNARY_4 * U_STRIDE..(x + 1) * TERNARY_4 * U_STRIDE];
                            for z in 0..64 {
                                let j = 64 * lane + z;
                                let w0 = words(blk0, j);
                                let w1 = words(blk1, j);
                                unsafe { expand_u64x16_ternary4_avx512(w0, Some(w1), x_dst, z) };
                            }
                        }
                        let fold = &folds[c];
                        let first = c == 0;
                        for t in 0..TERNARY_4 {
                            let is_bin = IS_BINARY_T[t];
                            for x in 0..5 {
                                let ba = (x * TERNARY_4 + t) * U_STRIDE;
                                let bb = (((x + 1) % 5) * TERNARY_4 + t) * U_STRIDE;
                                let bc = (((x + 2) % 5) * TERNARY_4 + t) * U_STRIDE;
                                unsafe {
                                    let pa = u_bits.as_ptr().add(ba);
                                    let pb = u_bits.as_ptr().add(bb);
                                    let pc = u_bits.as_ptr().add(bc);
                                    let tile: [__m512i; 8] = if is_bin {
                                        std::array::from_fn(|s| {
                                            let va = _mm512_loadu_si512(pa.add(8 * s).cast());
                                            let vb = _mm512_loadu_si512(pb.add(8 * s).cast());
                                            let vc = _mm512_loadu_si512(pc.add(8 * s).cast());
                                            _mm512_ternarylogic_epi64::<0xD2>(va, vb, vc)
                                        })
                                    } else {
                                        std::array::from_fn(|s| {
                                            let vb = _mm512_loadu_si512(pb.add(8 * s).cast());
                                            let vc = _mm512_loadu_si512(pc.add(8 * s).cast());
                                            _mm512_and_si512(vb, vc)
                                        })
                                    };
                                    fold.accum_block8_zmm(tile, &mut acc_o[t][x], first);
                                }
                            }
                        }
                    }
                    // Finish all 81 × 5 accumulators ONCE per macro-chunk (16× less transpose_coeff8 & VPCLMUL!).
                    for t in 0..TERNARY_4 {
                        let mut lane_acc = Dot8::ZERO;
                        for x in 0..5 {
                            let lane = 5 * row_y + x;
                            let fv = unsafe { BitFold::finish_f128x8(&acc_o[t][x]) };
                            for s in 0..8 {
                                lane_acc.add_mul(w_vec[8 * lane + s], fv[s]);
                            }
                        }
                        acc[t] ^= eq_mc.mul_unreduced(lane_acc.reduce());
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
        return sums.into_iter().map(F128Unreduced::reduce).collect();
    }
    let (eq_lo, mut eq_hi) = if y_vars >= 10 {
        (eq_table(&point[4..10]), eq_table(&point[10..]))
    } else {
        let mut lo = eq_table(&point[4..9]);
        lo.resize(64, F128::ZERO);
        (lo, vec![F128::ONE])
    };
    // A chunk is two blocks. Only coalesce fully identical pairs.
    witness.merge_zero_weights(&mut eq_hi, -1);
    let fold = BitFold::new(&eq_lo);
    let sums = parallel::map_reduce_with_state(
        n_chunks,
        || (LayerScratch::default(), LayerScratch::default(), alloc_zeroed_u64_vec(5 * TERNARY_4 * U_STRIDE)),
        || [F128Unreduced::ZERO; TERNARY_4],
        |(s0, s1, u_bits), acc, chunk| {
            let eq_chunk = eq_hi[chunk];
            if eq_chunk.is_zero() {
                return;
            }
            let g0 = 2 * chunk;
            let g1 = g0 + 1;
            let blk0 = witness.layer_in(rounds[g0 / n_blocks], g0 % n_blocks, s0);
            let blk1 = (g1 < total_blks).then(|| witness.layer_in(rounds[g1 / n_blocks], g1 % n_blocks, s1));

            let mut rows = [0u64; ROWS];
            for row_y in 0..5 {
                for x in 0..5 {
                    let lane = 5 * row_y + x;
                    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw"))]
                    {
                        let x_dst = &mut u_bits[x * TERNARY_4 * U_STRIDE..(x + 1) * TERNARY_4 * U_STRIDE];
                        for z in 0..64 {
                            let j = 64 * lane + z;
                            let w0 = words(blk0, j);
                            let w1 = blk1.map(|b1| words(b1, j));
                            unsafe { expand_u64x16_ternary4_avx512(w0, w1, x_dst, z) };
                        }
                    }
                    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw")))]
                    for z in 0..64 {
                        let j = 64 * lane + z;
                        let w0 = words(blk0, j);
                        let mut acc_t = [0u64; TERNARY_4];
                        for wi in 0..BLOCK_WORDS {
                            let nib = expand_word_ternary4(w0[wi]);
                            let sh = 4 * wi;
                            for t in 0..TERNARY_4 {
                                acc_t[t] |= nib[t] << sh;
                            }
                        }
                        if let Some(b1) = blk1 {
                            let w1 = words(b1, j);
                            for wi in 0..BLOCK_WORDS {
                                let nib = expand_word_ternary4(w1[wi]);
                                let sh = 32 + 4 * wi;
                                for t in 0..TERNARY_4 {
                                    acc_t[t] |= nib[t] << sh;
                                }
                            }
                        }
                        for t in 0..TERNARY_4 {
                            u_bits[(x * TERNARY_4 + t) * U_STRIDE + z] = acc_t[t];
                        }
                    }
                }

                for t in 0..TERNARY_4 {
                    let is_bin = IS_BINARY_T[t];
                    let mut lane_acc = Prod8::ZERO;
                    for x in 0..5 {
                        let lane = 5 * row_y + x;
                        let ba = (x * TERNARY_4 + t) * U_STRIDE;
                        let bb = (((x + 1) % 5) * TERNARY_4 + t) * U_STRIDE;
                        let bc = (((x + 2) % 5) * TERNARY_4 + t) * U_STRIDE;
                        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
                        unsafe {
                            use core::arch::x86_64::*;
                            let pa = u_bits.as_ptr().add(ba);
                            let pb = u_bits.as_ptr().add(bb);
                            let pc = u_bits.as_ptr().add(bc);
                            let dst = rows.as_mut_ptr();
                            if is_bin {
                                for s in 0..8 {
                                    let va = _mm512_loadu_si512(pa.add(8 * s).cast());
                                    let vb = _mm512_loadu_si512(pb.add(8 * s).cast());
                                    let vc = _mm512_loadu_si512(pc.add(8 * s).cast());
                                    _mm512_storeu_si512(
                                        dst.add(8 * s).cast(),
                                        _mm512_ternarylogic_epi64::<0xD2>(va, vb, vc),
                                    );
                                }
                            } else {
                                for s in 0..8 {
                                    let vb = _mm512_loadu_si512(pb.add(8 * s).cast());
                                    let vc = _mm512_loadu_si512(pc.add(8 * s).cast());
                                    _mm512_storeu_si512(dst.add(8 * s).cast(), _mm512_and_si512(vb, vc));
                                }
                            }
                        }
                        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
                        if is_bin {
                            for z in 0..64 {
                                rows[z] = u_bits[ba + z] ^ (!u_bits[bb + z] & u_bits[bc + z]);
                            }
                        } else {
                            for z in 0..64 {
                                rows[z] = u_bits[bb + z] & u_bits[bc + z];
                            }
                        }
                        let fv = fold.fold_block8_f128x8(&rows);
                        for s in 0..8 {
                            lane_acc ^= w_vec[8 * lane + s].mul_unreduced(fv[s]);
                        }
                    }
                    acc[t] ^= eq_chunk.mul_unreduced(lane_acc.reduce());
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
    sums.into_iter().map(F128Unreduced::reduce).collect()
}

/// Pass 2: streaming `lut4` quad pass for rounds `4, 5` (no large table allocation).
fn quad_pass_45(
    witness: &Witness,
    rounds: &[usize],
    c04: &[F128],
    claim_tail: &[F128],
    w_vec: &[F128x8; VEC_ROW],
    wc_vec: &[F128x8; VEC_ROW],
) -> ((F128, F128), Quad) {
    let shape = witness.shape;
    let n_blocks = shape.n_blocks();
    let total_blks = (1 << shape.seg_log()) * n_blocks;
    let eq4 = eq_table(c04);
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vbmi",
        target_feature = "gfni",
        target_feature = "vpclmulqdq"
    ))]
    let mats4 = gfni_lut::PackedByteMats::<2>::new(&eq4);
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vbmi",
        target_feature = "gfni",
        target_feature = "vpclmulqdq"
    )))]
    let (lut_lo, lut_hi) = (
        build_byte_lut(eq4[0..8].try_into().unwrap()),
        build_byte_lut(eq4[8..16].try_into().unwrap()),
    );
    let mut eq_q = eq_table(&claim_tail[1..]);
    // One independent four-row quad per 64 instances.
    witness.merge_zero_weights(&mut eq_q, 3);

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vbmi",
        target_feature = "gfni",
        target_feature = "vpclmulqdq"
    ))]
    let acc = {
        enum TbufY {
            Bcast(Box<gfni_lut::TransposedRowY>),
            Legacy(Box<[[core::arch::x86_64::__m512i; 40]; BLOCK_WORDS]>),
        }
        let use_bcast = gfni_lut::unpacked_bcast_enabled();
        parallel::map_reduce_with_state(
            total_blks,
            || {
                let rows_y = alloc_zeroed_box_row_y();
                let wr_y = alloc_zeroed_box_row_y();
                let tbuf_y = if use_bcast {
                    TbufY::Bcast(gfni_lut::alloc_zeroed_box_tbuf_y_bcast())
                } else {
                    TbufY::Legacy(alloc_zeroed_box_tbuf_y())
                };
                (LayerScratch::default(), rows_y, wr_y, tbuf_y)
            },
            || [F128Unreduced::ZERO; 8],
            |(scratch, rows_y, wr_y, tbuf_y), acc, gb| {
                let eq_blk = &eq_q[gb * BLOCK_WORDS..(gb + 1) * BLOCK_WORDS];
                if eq_blk.iter().all(|e| e.is_zero()) {
                    return;
                }
                let blk = witness.layer_in(rounds[gb / n_blocks], gb % n_blocks, scratch);
                match tbuf_y {
                    TbufY::Bcast(tb) => {
                        for row_y in 0..5 {
                            unsafe { gfni_lut::transpose_row_y_bcast(blk, row_y, tb) };
                            for wi in 0..BLOCK_WORDS {
                                let eqv = eq_blk[wi];
                                if eqv.is_zero() {
                                    continue;
                                }
                                unsafe { gfni_lut::fill_quad45_row_y_bcast(&mats4, tb, wi, rows_y) };
                                let qs = quad_sums_row_y(w_vec, wc_vec, row_y, rows_y, wr_y);
                                for k in 0..8 {
                                    acc[k] ^= eqv.mul_unreduced(qs[k]);
                                }
                            }
                        }
                    }
                    TbufY::Legacy(tb) => {
                        for row_y in 0..5 {
                            unsafe { gfni_lut::transpose_row_y(blk, row_y, tb) };
                            for wi in 0..BLOCK_WORDS {
                                let eqv = eq_blk[wi];
                                if eqv.is_zero() {
                                    continue;
                                }
                                unsafe { gfni_lut::fill_quad45_row_y(&mats4, &tb[wi], rows_y) };
                                let qs = quad_sums_row_y(w_vec, wc_vec, row_y, rows_y, wr_y);
                                for k in 0..8 {
                                    acc[k] ^= eqv.mul_unreduced(qs[k]);
                                }
                            }
                        }
                    }
                }
            },
            |mut a, b| {
                for (x, y) in a.iter_mut().zip(b) {
                    *x ^= y;
                }
                a
            },
        )
    };
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vbmi",
        target_feature = "gfni",
        target_feature = "vpclmulqdq"
    )))]
    let acc = parallel::map_reduce_with_state(
        total_blks,
        || (LayerScratch::default(), alloc_zeroed_vec_f128x8_rows(4)),
        || [F128Unreduced::ZERO; 8],
        |(scratch, rows), acc, gb| {
            let blk = witness.layer_in(rounds[gb / n_blocks], gb % n_blocks, scratch);
            for wi in 0..BLOCK_WORDS {
                let eqv = eq_q[gb * BLOCK_WORDS + wi];
                if eqv.is_zero() {
                    continue;
                }
                for v in 0..VEC_ROW {
                    let base = 8 * v;
                    let mut a0 = [F128::ZERO; 8];
                    let mut a1 = [F128::ZERO; 8];
                    let mut a2 = [F128::ZERO; 8];
                    let mut a3 = [F128::ZERO; 8];
                    for k in 0..8 {
                        let bs = words(blk, base + k)[wi].to_le_bytes();
                        a0[k] = lut_lo[bs[0] as usize] + lut_hi[bs[1] as usize];
                        a1[k] = lut_lo[bs[2] as usize] + lut_hi[bs[3] as usize];
                        a2[k] = lut_lo[bs[4] as usize] + lut_hi[bs[5] as usize];
                        a3[k] = lut_lo[bs[6] as usize] + lut_hi[bs[7] as usize];
                    }
                    rows[0][v] = F128x8::from_array(&a0);
                    rows[1][v] = F128x8::from_array(&a1);
                    rows[2][v] = F128x8::from_array(&a2);
                    rows[3][v] = F128x8::from_array(&a3);
                }
                let qs = quad_sums_vec(w_vec, wc_vec, [&rows[0], &rows[1], &rows[2], &rows[3]]);
                for k in 0..8 {
                    acc[k] ^= eqv.mul_unreduced(qs[k]);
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
    let [f0, q01, f2, q23, f1, q02, q13, q0123] = acc.map(F128Unreduced::reduce);
    (
        (interp(f0, f2, claim_tail[0]), interp(q01, q23, claim_tail[0])),
        Quad([f0, f1, q01, q02, q13, q0123]),
    )
}

/// Pass 3: build `2^(y_vars - 6)`-row `F128x8` table via `lut6` and compute `Quad` for rounds `6, 7`.
fn build_table_and_quad_67(
    witness: &Witness,
    rounds: &[usize],
    c06: &[F128],
    claim_tail: &[F128],
    w_vec: &[F128x8; VEC_ROW],
    wc_vec: &[F128x8; VEC_ROW],
    dst: &mut [[F128x8; VEC_ROW]],
) -> ((F128, F128), Quad) {
    let shape = witness.shape;
    let n_blocks = shape.n_blocks();
    let total_blks = (1 << shape.seg_log()) * n_blocks;
    let eq6 = eq_table(c06);
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vbmi",
        target_feature = "gfni",
        target_feature = "vpclmulqdq"
    ))]
    let mats6 = gfni_lut::PackedByteMats::<8>::new(&eq6);
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vbmi",
        target_feature = "gfni",
        target_feature = "vpclmulqdq"
    )))]
    let lut6: [[F128; 256]; 8] =
        std::array::from_fn(|b| build_byte_lut(eq6[8 * b..][..8].try_into().unwrap()));
    let mut eq_q = eq_table(&claim_tail[1..]);
    witness.merge_zero_weights(&mut eq_q, 1);
    // Within a constant block the fold over six coordinates is just
    // the input bit (the equality coefficients sum to one). Materialize
    // this row once per segment for later folds across block boundaries.
    let zero = witness.zero_blocks();
    let same = build_same_rows(witness, rounds, zero);
    let ptr = parallel::SendPtr(dst.as_mut_ptr());

    let acc = parallel::map_reduce_with_state(
        total_blks,
        LayerScratch::default,
        || [F128Unreduced::ZERO; 8],
        |scratch, acc, gb| {
            // SAFETY: each block `gb` owns disjoint rows `gb * 8 .. (gb + 1) * 8`.
            let out = unsafe { ptr.slice(gb * BLOCK_WORDS, BLOCK_WORDS) };
            if zero != 0 && zero >> (gb % n_blocks) & 1 != 0 {
                fill_vec_rows_inline(out, &same[gb / n_blocks]);
                // Identical rows give F at the three ordinary evaluations
                // and zero in every difference term.
                let eqv = eq_q[gb * 2] + eq_q[gb * 2 + 1];
                if !eqv.is_zero() {
                    let f = single_row_f0(w_vec, wc_vec, &out[0]);
                    let contribution = eqv.mul_unreduced(f);
                    for i in [0, 2, 4] { acc[i] ^= contribution; }
                }
                return;
            }
            let blk = witness.layer_in(rounds[gb / n_blocks], gb % n_blocks, scratch);
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx512f",
                target_feature = "avx512bw",
                target_feature = "avx512vbmi",
                target_feature = "gfni",
                target_feature = "vpclmulqdq"
            ))]
            unsafe {
                gfni_lut::fill_block67(&mats6, blk, out);
            }
            #[cfg(not(all(
                target_arch = "x86_64",
                target_feature = "avx512f",
                target_feature = "avx512bw",
                target_feature = "avx512vbmi",
                target_feature = "gfni",
                target_feature = "vpclmulqdq"
            )))]
            for wi in 0..BLOCK_WORDS {
                let row = &mut out[wi];
                for v in 0..VEC_ROW {
                    let base = 8 * v;
                    let mut vals = [F128::ZERO; 8];
                    for k in 0..8 {
                        let bs = words(blk, base + k)[wi].to_le_bytes();
                        vals[k] = (lut6[0][bs[0] as usize] + lut6[1][bs[1] as usize])
                            + (lut6[2][bs[2] as usize] + lut6[3][bs[3] as usize])
                            + (lut6[4][bs[4] as usize] + lut6[5][bs[5] as usize])
                            + (lut6[6][bs[6] as usize] + lut6[7][bs[7] as usize]);
                    }
                    row[v] = F128x8::from_array(&vals);
                }
            }
            // Two quads per block (`0..4` and `4..8`) while hot in cache.
            for q_sub in 0..2 {
                let eqv = eq_q[gb * 2 + q_sub];
                if eqv.is_zero() {
                    continue;
                }
                let base = q_sub * 4;
                let qs = quad_sums_vec(
                    w_vec,
                    wc_vec,
                    [&out[base], &out[base + 1], &out[base + 2], &out[base + 3]],
                );
                for k in 0..8 {
                    acc[k] ^= eqv.mul_unreduced(qs[k]);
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
    let [f0, q01, f2, q23, f1, q02, q13, q0123] = acc.map(F128Unreduced::reduce);
    (
        (interp(f0, f2, claim_tail[0]), interp(q01, q23, claim_tail[0])),
        Quad([f0, f1, q01, q02, q13, q0123]),
    )
}

/// Tiled Pass 3 (Idea 036 §2): L2-streaming rounds `6, 7` without materializing the 200 MiB Round-6 table.
fn quad_pass_67_stream(
    witness: &Witness,
    rounds: &[usize],
    c06: &[F128],
    claim_tail: &[F128],
    w_vec: &[F128x8; VEC_ROW],
    wc_vec: &[F128x8; VEC_ROW],
) -> ((F128, F128), Quad) {
    let shape = witness.shape;
    let n_blocks = shape.n_blocks();
    let total_blks = (1 << shape.seg_log()) * n_blocks;
    let eq6 = eq_table(c06);
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vbmi",
        target_feature = "gfni",
        target_feature = "vpclmulqdq"
    ))]
    let mats6 = gfni_lut::PackedByteMats::<8>::new(&eq6);
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vbmi",
        target_feature = "gfni",
        target_feature = "vpclmulqdq"
    )))]
    let lut6: [[F128; 256]; 8] =
        std::array::from_fn(|b| build_byte_lut(eq6[8 * b..][..8].try_into().unwrap()));
    let mut eq_q = eq_table(&claim_tail[1..]);
    witness.merge_zero_weights(&mut eq_q, 1);
    let zero = witness.zero_blocks();
    let same = build_same_rows(witness, rounds, zero);

    let acc = parallel::map_reduce_with_state(
        total_blks,
        || (LayerScratch::default(), alloc_zeroed_vec_f128x8_rows(BLOCK_WORDS)),
        || [F128Unreduced::ZERO; 8],
        |(scratch, out), acc, gb| {
            let eq0 = eq_q[gb * 2];
            let eq1 = eq_q[gb * 2 + 1];
            if eq0.is_zero() && eq1.is_zero() {
                return;
            }
            if zero != 0 && zero >> (gb % n_blocks) & 1 != 0 {
                let f = single_row_f0(w_vec, wc_vec, &same[gb / n_blocks]);
                let contribution = (eq0 + eq1).mul_unreduced(f);
                for i in [0, 2, 4] {
                    acc[i] ^= contribution;
                }
                return;
            }
            let blk = witness.layer_in(rounds[gb / n_blocks], gb % n_blocks, scratch);
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx512f",
                target_feature = "avx512bw",
                target_feature = "avx512vbmi",
                target_feature = "gfni",
                target_feature = "vpclmulqdq"
            ))]
            unsafe {
                gfni_lut::fill_block67(&mats6, blk, out);
            }
            #[cfg(not(all(
                target_arch = "x86_64",
                target_feature = "avx512f",
                target_feature = "avx512bw",
                target_feature = "avx512vbmi",
                target_feature = "gfni",
                target_feature = "vpclmulqdq"
            )))]
            for wi in 0..BLOCK_WORDS {
                let row = &mut out[wi];
                for v in 0..VEC_ROW {
                    let base = 8 * v;
                    let mut vals = [F128::ZERO; 8];
                    for k in 0..8 {
                        let bs = words(blk, base + k)[wi].to_le_bytes();
                        vals[k] = (lut6[0][bs[0] as usize] + lut6[1][bs[1] as usize])
                            + (lut6[2][bs[2] as usize] + lut6[3][bs[3] as usize])
                            + (lut6[4][bs[4] as usize] + lut6[5][bs[5] as usize])
                            + (lut6[6][bs[6] as usize] + lut6[7][bs[7] as usize]);
                    }
                    row[v] = F128x8::from_array(&vals);
                }
            }
            for (q_sub, eqv) in [eq0, eq1].into_iter().enumerate() {
                if eqv.is_zero() {
                    continue;
                }
                let base = q_sub * 4;
                let qs = quad_sums_vec(
                    w_vec,
                    wc_vec,
                    [&out[base], &out[base + 1], &out[base + 2], &out[base + 3]],
                );
                for k in 0..8 {
                    acc[k] ^= eqv.mul_unreduced(qs[k]);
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
    let [f0, q01, f2, q23, f1, q02, q13, q0123] = acc.map(F128Unreduced::reduce);
    (
        (interp(f0, f2, claim_tail[0]), interp(q01, q23, claim_tail[0])),
        Quad([f0, f1, q01, q02, q13, q0123]),
    )
}

/// Tiled Pass 4a (Idea 036 §2): L2-streaming rounds `8, 9` over consecutive witness block pairs (`102.4 KiB` in L2),
/// eliminating the 200 MiB read and 50 MiB write of untiled `fold8192`.
fn quad_pass_89_stream(
    witness: &Witness,
    rounds: &[usize],
    c08: &[F128],
    claim_tail: &[F128],
    w_vec: &[F128x8; VEC_ROW],
    wc_vec: &[F128x8; VEC_ROW],
) -> ((F128, F128), Quad) {
    let shape = witness.shape;
    let n_blocks = shape.n_blocks();
    let total_blks = (1 << shape.seg_log()) * n_blocks;
    debug_assert_eq!(total_blks % 2, 0);
    let n_pairs = total_blks / 2;
    let eq8 = eq_table(c08);
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vbmi",
        target_feature = "gfni",
        target_feature = "vpclmulqdq"
    ))]
    let mats8 = gfni_lut::PackedByteMats::<32>::new(&eq8);
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vbmi",
        target_feature = "gfni",
        target_feature = "vpclmulqdq"
    )))]
    let lut8: [[F128; 256]; 32] =
        std::array::from_fn(|b| build_byte_lut(eq8[8 * b..][..8].try_into().unwrap()));
    let eq_q = eq_table(&claim_tail[1..]);
    let zero = witness.zero_blocks();
    let same = build_same_rows(witness, rounds, zero);

    let acc = parallel::map_reduce_with_state(
        n_pairs,
        || (LayerScratch::default(), alloc_zeroed_vec_f128x8_rows(4)),
        || [F128Unreduced::ZERO; 8],
        |(scratch, quad4), acc, q| {
            let eqv = eq_q[q];
            if eqv.is_zero() {
                return;
            }
            for sub in 0..2 {
                let gb = 2 * q + sub;
                let dst = &mut quad4[2 * sub..2 * sub + 2];
                if zero != 0 && zero >> (gb % n_blocks) & 1 != 0 {
                    dst[0] = same[gb / n_blocks];
                    dst[1] = same[gb / n_blocks];
                    continue;
                }
                let blk = witness.layer_in(rounds[gb / n_blocks], gb % n_blocks, scratch);
                #[cfg(all(
                    target_arch = "x86_64",
                    target_feature = "avx512f",
                    target_feature = "avx512bw",
                    target_feature = "avx512vbmi",
                    target_feature = "gfni",
                    target_feature = "vpclmulqdq"
                ))]
                unsafe {
                    gfni_lut::fill_block8(&mats8, blk, dst);
                }
                #[cfg(not(all(
                    target_arch = "x86_64",
                    target_feature = "avx512f",
                    target_feature = "avx512bw",
                    target_feature = "avx512vbmi",
                    target_feature = "gfni",
                    target_feature = "vpclmulqdq"
                )))]
                for half in 0..2 {
                    let row = &mut dst[half];
                    for v in 0..VEC_ROW {
                        let base = 8 * v;
                        let mut vals = [F128::ZERO; 8];
                        for k in 0..8 {
                            let ws = words(blk, base + k);
                            let mut sum = F128::ZERO;
                            for j in 0..4 {
                                let bs = ws[4 * half + j].to_le_bytes();
                                let m = 8 * j;
                                sum += (lut8[m][bs[0] as usize] + lut8[m + 1][bs[1] as usize])
                                    + (lut8[m + 2][bs[2] as usize] + lut8[m + 3][bs[3] as usize])
                                    + (lut8[m + 4][bs[4] as usize] + lut8[m + 5][bs[5] as usize])
                                    + (lut8[m + 6][bs[6] as usize] + lut8[m + 7][bs[7] as usize]);
                            }
                            vals[k] = sum;
                        }
                        row[v] = F128x8::from_array(&vals);
                    }
                }
            }
            let qs = quad_sums_vec(w_vec, wc_vec, [&quad4[0], &quad4[1], &quad4[2], &quad4[3]]);
            for k in 0..8 {
                acc[k] ^= eqv.mul_unreduced(qs[k]);
            }
        },
        |mut a, b| {
            for (x, y) in a.iter_mut().zip(b) {
                *x ^= y;
            }
            a
        },
    );
    let [f0, q01, f2, q23, f1, q02, q13, q0123] = acc.map(F128Unreduced::reduce);
    (
        (interp(f0, f2, claim_tail[0]), interp(q01, q23, claim_tail[0])),
        Quad([f0, f1, q01, q02, q13, q0123]),
    )
}

/// Tiled Pass 4b (Idea 036 §2): materialize the L3-resident `2^(y_vars - 10)`-row Round-10 table (`12.5 MiB` at
/// `y_vars = 19`, `39%` of Zen 4's 32 MiB L3) directly from witness blocks and compute rounds `10, 11` in L2.
fn build_table_and_quad_1011(
    witness: &Witness,
    rounds: &[usize],
    c010: &[F128],
    claim_tail: &[F128],
    w_vec: &[F128x8; VEC_ROW],
    wc_vec: &[F128x8; VEC_ROW],
    dst: &mut [[F128x8; VEC_ROW]],
) -> ((F128, F128), Quad) {
    let shape = witness.shape;
    let n_blocks = shape.n_blocks();
    let m_out = dst.len();
    debug_assert_eq!(m_out, ((1 << shape.seg_log()) * n_blocks) / 2);
    debug_assert!(m_out >= 4 && m_out % 4 == 0);
    let n_quads = m_out / 4;
    let eq10 = eq_table(c010);
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vbmi",
        target_feature = "gfni",
        target_feature = "vpclmulqdq"
    ))]
    let mats10: [gfni_lut::PackedByteMats<32>; 4] =
        std::array::from_fn(|p| gfni_lut::PackedByteMats::<32>::new(&eq10[256 * p..256 * (p + 1)]));
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vbmi",
        target_feature = "gfni",
        target_feature = "vpclmulqdq"
    )))]
    let (lut8, eq89): ([[F128; 256]; 32], [F128; 4]) = {
        let eq8 = eq_table(&c010[..8]);
        let eq89: [F128; 4] = eq_table(&c010[8..10]).try_into().unwrap();
        let lut8 = std::array::from_fn(|b| build_byte_lut(eq8[8 * b..][..8].try_into().unwrap()));
        (lut8, eq89)
    };
    let eq_q = eq_table(&claim_tail[1..]);
    let eq89_s: [F128; 4] = eq_table(&c010[8..10]).try_into().unwrap();
    let zero = witness.zero_blocks();
    let same = build_same_rows(witness, rounds, zero);
    let ptr = parallel::SendPtr(dst.as_mut_ptr());

    let acc = parallel::map_reduce_with_state(
        n_quads,
        || (LayerScratch::default(), LayerScratch::default()),
        || [F128Unreduced::ZERO; 8],
        |(s0, s1), acc, q| {
            // SAFETY: each quad `q` owns disjoint rows `4 * q .. 4 * q + 4` of `dst`.
            let out = unsafe { ptr.slice(4 * q, 4) };
            for k in 0..4 {
                let row_idx = 4 * q + k;
                let gb0 = 2 * row_idx;
                let gb1 = gb0 + 1;
                let z0 = zero != 0 && zero >> (gb0 % n_blocks) & 1 != 0;
                let z1 = zero != 0 && zero >> (gb1 % n_blocks) & 1 != 0;
                if z0 && z1 {
                    let s_a = F128x8::splat(eq89_s[0] + eq89_s[1]);
                    let s_b = F128x8::splat(eq89_s[2] + eq89_s[3]);
                    let r_a = &same[gb0 / n_blocks];
                    let r_b = &same[gb1 / n_blocks];
                    for v in 0..VEC_ROW {
                        out[k][v] = s_a * r_a[v] + s_b * r_b[v];
                    }
                    continue;
                }
                let blk0 = witness.layer_in(rounds[gb0 / n_blocks], gb0 % n_blocks, s0);
                let blk1 = witness.layer_in(rounds[gb1 / n_blocks], gb1 % n_blocks, s1);
                #[cfg(all(
                    target_arch = "x86_64",
                    target_feature = "avx512f",
                    target_feature = "avx512bw",
                    target_feature = "avx512vbmi",
                    target_feature = "gfni",
                    target_feature = "vpclmulqdq"
                ))]
                unsafe {
                    gfni_lut::fill_block10_pair(&mats10, blk0, blk1, &mut out[k]);
                }
                #[cfg(not(all(
                    target_arch = "x86_64",
                    target_feature = "avx512f",
                    target_feature = "avx512bw",
                    target_feature = "avx512vbmi",
                    target_feature = "gfni",
                    target_feature = "vpclmulqdq"
                )))]
                for v in 0..VEC_ROW {
                    let base = 8 * v;
                    let mut vals = [F128::ZERO; 8];
                    for bit in 0..8 {
                        let w0 = words(blk0, base + bit);
                        let w1 = words(blk1, base + bit);
                        let fold4 = |ws: &[u64; 8], off: usize| -> F128 {
                            let mut sum = F128::ZERO;
                            for j in 0..4 {
                                let bs = ws[off + j].to_le_bytes();
                                let m = 8 * j;
                                sum += (lut8[m][bs[0] as usize] + lut8[m + 1][bs[1] as usize])
                                    + (lut8[m + 2][bs[2] as usize] + lut8[m + 3][bs[3] as usize])
                                    + (lut8[m + 4][bs[4] as usize] + lut8[m + 5][bs[5] as usize])
                                    + (lut8[m + 6][bs[6] as usize] + lut8[m + 7][bs[7] as usize]);
                            }
                            sum
                        };
                        vals[bit] = eq89[0] * fold4(w0, 0)
                            + eq89[1] * fold4(w0, 4)
                            + eq89[2] * fold4(w1, 0)
                            + eq89[3] * fold4(w1, 4);
                    }
                    out[k][v] = F128x8::from_array(&vals);
                }
            }
            let eqv = eq_q[q];
            if eqv.is_zero() {
                return;
            }
            let qs = quad_sums_vec(w_vec, wc_vec, [&out[0], &out[1], &out[2], &out[3]]);
            for k in 0..8 {
                acc[k] ^= eqv.mul_unreduced(qs[k]);
            }
        },
        |mut a, b| {
            for (x, y) in a.iter_mut().zip(b) {
                *x ^= y;
            }
            a
        },
    );
    let [f0, q01, f2, q23, f1, q02, q13, q0123] = acc.map(F128Unreduced::reduce);
    (
        (interp(f0, f2, claim_tail[0]), interp(q01, q23, claim_tail[0])),
        Quad([f0, f1, q01, q02, q13, q0123]),
    )
}

/// Fold `src` (length `4 * m_out`) into `dst` (length `m_out`) with `[c0, c1]`, and compute next round's
/// `Quad` (if `m_out >= 4`) or pair (if `m_out == 2`) while rows are hot in cache.
fn fold4_and_sum(
    src: &[[F128x8; VEC_ROW]],
    dst: &mut [[F128x8; VEC_ROW]],
    chals: [F128; 2],
    claim_tail: &[F128],
    w_vec: &[F128x8; VEC_ROW],
    wc_vec: &[F128x8; VEC_ROW],
) -> ((F128, F128), Option<Quad>) {
    let m_out = src.len() / 4;
    let eq_f = eq_table(&chals);
    let [e1, e2, e3] = [
        F128x8::splat(eq_f[1]),
        F128x8::splat(eq_f[2]),
        F128x8::splat(eq_f[3]),
    ];
    let fold_row = |out_idx: usize, dst_row: &mut [F128x8; VEC_ROW]| {
        let base = 4 * out_idx;
        let r0 = &src[base];
        let r1 = &src[base + 1];
        let r2 = &src[base + 2];
        let r3 = &src[base + 3];
        for v in 0..VEC_ROW {
            let x0 = r0[v];
            let acc = e1.mul_unreduced(x0 + r1[v])
                ^ (e2.mul_unreduced(x0 + r2[v]) ^ e3.mul_unreduced(x0 + r3[v]));
            dst_row[v] = x0 + acc.reduce_lanes();
        }
    };

    if m_out >= 4 {
        let n_quads = m_out / 4;
        let eq_q = eq_table(&claim_tail[1..]);
        let ptr = parallel::SendPtr(dst.as_mut_ptr());
        let acc = parallel::map_reduce(
            n_quads,
            || [F128Unreduced::ZERO; 8],
            |q| {
                // SAFETY: each quad `q` owns disjoint rows `4 * q .. 4 * q + 4`.
                let out = unsafe { ptr.slice(4 * q, 4) };
                for k in 0..4 {
                    fold_row(4 * q + k, &mut out[k]);
                }
                let eqv = eq_q[q];
                if eqv.is_zero() {
                    return [F128Unreduced::ZERO; 8];
                }
                let qs = quad_sums_vec(w_vec, wc_vec, [&out[0], &out[1], &out[2], &out[3]]);
                std::array::from_fn(|k| eqv.mul_unreduced(qs[k]))
            },
            |mut a, b| {
                for (x, y) in a.iter_mut().zip(b) {
                    *x ^= y;
                }
                a
            },
        );
        let [f0, q01, f2, q23, f1, q02, q13, q0123] = acc.map(F128Unreduced::reduce);
        (
            (interp(f0, f2, claim_tail[0]), interp(q01, q23, claim_tail[0])),
            Some(Quad([f0, f1, q01, q02, q13, q0123])),
        )
    } else if m_out == 2 {
        fold_row(0, &mut dst[0]);
        fold_row(1, &mut dst[1]);
        let (f0, q01) = pair_sums_vec(w_vec, wc_vec, &dst[0], &dst[1]);
        ((f0, q01), None)
    } else {
        debug_assert_eq!(m_out, 1);
        fold_row(0, &mut dst[0]);
        ((F128::ZERO, F128::ZERO), None)
    }
}


/// In-register `W_BitFold` kernel for one ternary point `t` across all 5 lanes of one `row_y`:
/// keeps `acc[0..16]` in 16 ZMM registers (ZERO `acc_o` memory traffic, ZERO `vpermt2b`, ZERO `%rsp` spills!).
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vbmi",
    target_feature = "gfni",
    target_feature = "vpclmulqdq"
))]
#[inline(never)]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512vbmi",
    enable = "gfni",
    enable = "vpclmulqdq"
)]
unsafe fn eval_t_w_gfni<const IS_BIN: bool>(
    u_bits: &[u64],
    t: usize,
    w_row: &[[[u64; 16]; 8]; 5],
    eq_chunk: &[F128x8; 8],
) -> F128 {
    use core::arch::x86_64::*;
    const TR8: [u8; 64] = {
        let mut a = [0u8; 64];
        let mut b = 0;
        while b < 8 {
            let mut k = 0;
            while k < 8 {
                a[8 * b + (7 - k)] = (8 * k + b) as u8;
                k += 1;
            }
            b += 1;
        }
        a
    };
    unsafe {
        let tr8 = _mm512_loadu_si512(TR8.as_ptr().cast());
        let id_le = _mm512_set1_epi64(0x8040_2010_0804_0201u64 as i64);
        let base = u_bits.as_ptr();
        let mut acc: [__m512i; 16];
        {
            let pa = base.add(t * U_STRIDE);
            let pb = base.add((TERNARY_4 + t) * U_STRIDE);
            let pc = base.add((2 * TERNARY_4 + t) * U_STRIDE);
            let (t0, t1) = if IS_BIN {
                (
                    _mm512_ternarylogic_epi64::<0xD2>(
                        _mm512_loadu_si512(pa.cast()),
                        _mm512_loadu_si512(pb.cast()),
                        _mm512_loadu_si512(pc.cast()),
                    ),
                    _mm512_ternarylogic_epi64::<0xD2>(
                        _mm512_loadu_si512(pa.add(8).cast()),
                        _mm512_loadu_si512(pb.add(8).cast()),
                        _mm512_loadu_si512(pc.add(8).cast()),
                    ),
                )
            } else {
                (
                    _mm512_and_si512(_mm512_loadu_si512(pb.cast()), _mm512_loadu_si512(pc.cast())),
                    _mm512_and_si512(_mm512_loadu_si512(pb.add(8).cast()), _mm512_loadu_si512(pc.add(8).cast())),
                )
            };
            let u0 = _mm512_gf2p8affine_epi64_epi8::<0>(id_le, _mm512_permutexvar_epi8(tr8, t0));
            let u1 = _mm512_gf2p8affine_epi64_epi8::<0>(id_le, _mm512_permutexvar_epi8(tr8, t1));
            let m0 = &w_row[0][0];
            let m1 = &w_row[0][1];
            acc = std::array::from_fn(|o| {
                _mm512_xor_si512(
                    _mm512_gf2p8affine_epi64_epi8::<0>(u0, _mm512_set1_epi64(m0[o] as i64)),
                    _mm512_gf2p8affine_epi64_epi8::<0>(u1, _mm512_set1_epi64(m1[o] as i64)),
                )
            });
            for i in 1..4 {
                let s0 = 2 * i;
                let s1 = 2 * i + 1;
                let (t0, t1) = if IS_BIN {
                    (
                        _mm512_ternarylogic_epi64::<0xD2>(
                            _mm512_loadu_si512(pa.add(8 * s0).cast()),
                            _mm512_loadu_si512(pb.add(8 * s0).cast()),
                            _mm512_loadu_si512(pc.add(8 * s0).cast()),
                        ),
                        _mm512_ternarylogic_epi64::<0xD2>(
                            _mm512_loadu_si512(pa.add(8 * s1).cast()),
                            _mm512_loadu_si512(pb.add(8 * s1).cast()),
                            _mm512_loadu_si512(pc.add(8 * s1).cast()),
                        ),
                    )
                } else {
                    (
                        _mm512_and_si512(_mm512_loadu_si512(pb.add(8 * s0).cast()), _mm512_loadu_si512(pc.add(8 * s0).cast())),
                        _mm512_and_si512(_mm512_loadu_si512(pb.add(8 * s1).cast()), _mm512_loadu_si512(pc.add(8 * s1).cast())),
                    )
                };
                let u0 = _mm512_gf2p8affine_epi64_epi8::<0>(id_le, _mm512_permutexvar_epi8(tr8, t0));
                let u1 = _mm512_gf2p8affine_epi64_epi8::<0>(id_le, _mm512_permutexvar_epi8(tr8, t1));
                let m0 = &w_row[0][s0];
                let m1 = &w_row[0][s1];
                for o in 0..16 {
                    acc[o] = _mm512_ternarylogic_epi64::<0x96>(
                        acc[o],
                        _mm512_gf2p8affine_epi64_epi8::<0>(u0, _mm512_set1_epi64(m0[o] as i64)),
                        _mm512_gf2p8affine_epi64_epi8::<0>(u1, _mm512_set1_epi64(m1[o] as i64)),
                    );
                }
            }
        }
        for x in 1..5 {
            let pa = base.add((x * TERNARY_4 + t) * U_STRIDE);
            let pb = base.add((((x + 1) % 5) * TERNARY_4 + t) * U_STRIDE);
            let pc = base.add((((x + 2) % 5) * TERNARY_4 + t) * U_STRIDE);
            let wm = &w_row[x];
            for i in 0..4 {
                let s0 = 2 * i;
                let s1 = 2 * i + 1;
                let (t0, t1) = if IS_BIN {
                    (
                        _mm512_ternarylogic_epi64::<0xD2>(
                            _mm512_loadu_si512(pa.add(8 * s0).cast()),
                            _mm512_loadu_si512(pb.add(8 * s0).cast()),
                            _mm512_loadu_si512(pc.add(8 * s0).cast()),
                        ),
                        _mm512_ternarylogic_epi64::<0xD2>(
                            _mm512_loadu_si512(pa.add(8 * s1).cast()),
                            _mm512_loadu_si512(pb.add(8 * s1).cast()),
                            _mm512_loadu_si512(pc.add(8 * s1).cast()),
                        ),
                    )
                } else {
                    (
                        _mm512_and_si512(_mm512_loadu_si512(pb.add(8 * s0).cast()), _mm512_loadu_si512(pc.add(8 * s0).cast())),
                        _mm512_and_si512(_mm512_loadu_si512(pb.add(8 * s1).cast()), _mm512_loadu_si512(pc.add(8 * s1).cast())),
                    )
                };
                let u0 = _mm512_gf2p8affine_epi64_epi8::<0>(id_le, _mm512_permutexvar_epi8(tr8, t0));
                let u1 = _mm512_gf2p8affine_epi64_epi8::<0>(id_le, _mm512_permutexvar_epi8(tr8, t1));
                let m0 = &wm[s0];
                let m1 = &wm[s1];
                for o in 0..16 {
                    acc[o] = _mm512_ternarylogic_epi64::<0x96>(
                        acc[o],
                        _mm512_gf2p8affine_epi64_epi8::<0>(u0, _mm512_set1_epi64(m0[o] as i64)),
                        _mm512_gf2p8affine_epi64_epi8::<0>(u1, _mm512_set1_epi64(m1[o] as i64)),
                    );
                }
            }
        }
        let fv = BitFold::finish_f128x8(&acc);
        let mut dot = Dot8Raw::ZERO;
        for k in 0..8 {
            dot.add_mul(eq_chunk[k], fv[k]);
        }
        dot.reduce()
    }
}

/// `SVO5` (rounds `0..5`, `3^5 = 243` ternary points) via Order-B `W_BitFold` (L1d-resident `25.6 KiB` weight
/// matrices, in-register `acc[0..16]`, zero `acc_o` L2 traffic, zero `vpermt2b`, single block read per chunk).
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vbmi",
    target_feature = "gfni",
    target_feature = "vpclmulqdq"
))]
fn svo5_sums(
    witness: &Witness,
    rounds: &[usize],
    point: &[F128],
    weights: &[F128],
) -> Vec<F128> {
    use core::arch::x86_64::*;
    const TERNARY_5: usize = 243;
    const IDX_EVEN_U16: [u16; 32] = {
        let mut a = [0u16; 32];
        let mut i = 0;
        while i < 32 {
            a[i] = (2 * i) as u16;
            i += 1;
        }
        a
    };
    const IDX_ODD_U16: [u16; 32] = {
        let mut a = [0u16; 32];
        let mut i = 0;
        while i < 32 {
            a[i] = (2 * i + 1) as u16;
            i += 1;
        }
        a
    };
    let shape = witness.shape;
    let n_blocks = shape.n_blocks();
    let total_blks = (1 << shape.seg_log()) * n_blocks;
    let n_chunks = total_blks / 4; // 4 blocks = 2048 instances = 64 groups of 32
    // Precompute L1d-resident GFNI matrices for all 25 lanes (5 rows x 5 lanes x 8 bytes x 16 u64 = 25.6 KiB).
    let mut w_mats = Box::new([[[[0u64; 16]; 8]; 5]; 5]);
    for row_y in 0..5 {
        for x in 0..5 {
            let lane = 5 * row_y + x;
            for s in 0..8 {
                let w8: &[F128; 8] = weights[64 * lane + 8 * s..64 * lane + 8 * (s + 1)]
                    .try_into()
                    .unwrap();
                w_mats[row_y][x][s] = BitFold::weight_matrices_8(w8);
            }
        }
    }
    let eq_tail = eq_table(&point[5..]);
    let eq_chunks: Vec<[F128x8; 8]> = eq_tail
        .as_chunks::<64>()
        .0
        .iter()
        .map(|c| {
            std::array::from_fn(|k| {
                let a: &[F128; 8] = c[8 * k..8 * (k + 1)].try_into().unwrap();
                F128x8::from_array(a)
            })
        })
        .collect();

    let sums = parallel::map_reduce_with_state(
        n_chunks,
        || {
            (
                LayerScratch::default(),
                LayerScratch::default(),
                LayerScratch::default(),
                LayerScratch::default(),
                alloc_zeroed_u64_vec(5 * TERNARY_4 * U_STRIDE),
            )
        },
        || [F128::ZERO; TERNARY_5],
        |(s0, s1, s2, s3, u_bits), acc, chunk| {
            let eq_c = &eq_chunks[chunk];
            if eq_c.iter().all(|v| v.is_all_zero()) {
                return;
            }
            let g0 = 4 * chunk;
            let blk0 = witness.layer_in(rounds[g0 / n_blocks], g0 % n_blocks, s0);
            let blk1 = witness.layer_in(rounds[(g0 + 1) / n_blocks], (g0 + 1) % n_blocks, s1);
            let blk2 = witness.layer_in(rounds[(g0 + 2) / n_blocks], (g0 + 2) % n_blocks, s2);
            let blk3 = witness.layer_in(rounds[(g0 + 3) / n_blocks], (g0 + 3) % n_blocks, s3);
            let idx_even = unsafe { _mm512_loadu_si512(IDX_EVEN_U16.as_ptr().cast()) };
            let idx_odd = unsafe { _mm512_loadu_si512(IDX_ODD_U16.as_ptr().cast()) };
            for row_y in 0..5 {
                let w_row = &w_mats[row_y];
                for d4 in 0..3 {
                    let t_base = d4 * TERNARY_4;
                    let d4_bin = d4 < 2;
                    for x in 0..5 {
                        let lane = 5 * row_y + x;
                        let x_dst = &mut u_bits[x * TERNARY_4 * U_STRIDE..(x + 1) * TERNARY_4 * U_STRIDE];
                        for z in 0..64 {
                            let j = 64 * lane + z;
                            unsafe {
                                let z0 = _mm512_loadu_si512(words(blk0, j).as_ptr().cast());
                                let z1 = _mm512_loadu_si512(words(blk1, j).as_ptr().cast());
                                let z2 = _mm512_loadu_si512(words(blk2, j).as_ptr().cast());
                                let z3 = _mm512_loadu_si512(words(blk3, j).as_ptr().cast());
                                let (v0, v1) = match d4 {
                                    0 => (
                                        _mm512_permutex2var_epi16(z0, idx_even, z1),
                                        _mm512_permutex2var_epi16(z2, idx_even, z3),
                                    ),
                                    1 => (
                                        _mm512_permutex2var_epi16(z0, idx_odd, z1),
                                        _mm512_permutex2var_epi16(z2, idx_odd, z3),
                                    ),
                                    _ => (
                                        _mm512_xor_si512(
                                            _mm512_permutex2var_epi16(z0, idx_even, z1),
                                            _mm512_permutex2var_epi16(z0, idx_odd, z1),
                                        ),
                                        _mm512_xor_si512(
                                            _mm512_permutex2var_epi16(z2, idx_even, z3),
                                            _mm512_permutex2var_epi16(z2, idx_odd, z3),
                                        ),
                                    ),
                                };
                                expand_zmm2_ternary4_avx512(v0, v1, x_dst, z);
                            }
                        }
                    }
                    if d4_bin {
                        for t in 0..TERNARY_4 {
                            acc[t_base + t] += if IS_BINARY_T[t] {
                                unsafe { eval_t_w_gfni::<true>(u_bits, t, w_row, eq_c) }
                            } else {
                                unsafe { eval_t_w_gfni::<false>(u_bits, t, w_row, eq_c) }
                            };
                        }
                    } else {
                        for t in 0..TERNARY_4 {
                            acc[t_base + t] += unsafe { eval_t_w_gfni::<false>(u_bits, t, w_row, eq_c) };
                        }
                    }
                }
            }
        },
        |mut a, b| {
            for (x, y) in a.iter_mut().zip(b) {
                *x += y;
            }
            a
        },
    );
    sums.to_vec()
}

/// L1d-resident `row_y`-fused Pass 2 for rounds `5, 6` (`4,096` quads at `y_vars = 19` = half of `pass45`).
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vbmi",
    target_feature = "gfni",
    target_feature = "vpclmulqdq"
))]
fn quad_pass_56(
    witness: &Witness,
    rounds: &[usize],
    c05: &[F128],
    claim_tail: &[F128],
    w_vec: &[F128x8; VEC_ROW],
    wc_vec: &[F128x8; VEC_ROW],
) -> ((F128, F128), Quad) {
    let shape = witness.shape;
    let n_blocks = shape.n_blocks();
    let total_blks = (1 << shape.seg_log()) * n_blocks;
    let eq5 = eq_table(c05);
    let mats5 = gfni_lut::PackedByteMats::<4>::new(&eq5);
    let eq_q = eq_table(&claim_tail[1..]);

    enum TbufY56 {
        Bcast(Box<gfni_lut::TransposedRowY>),
        Legacy(Box<[[core::arch::x86_64::__m512i; 40]; BLOCK_WORDS]>),
    }
    let use_bcast = gfni_lut::unpacked_bcast_enabled();
    let acc = parallel::map_reduce_with_state(
        total_blks,
        || {
            let rows_y = alloc_zeroed_box_row_y();
            let wr_y = alloc_zeroed_box_row_y();
            let tbuf_y = if use_bcast {
                TbufY56::Bcast(gfni_lut::alloc_zeroed_box_tbuf_y_bcast())
            } else {
                TbufY56::Legacy(alloc_zeroed_box_tbuf_y())
            };
            (LayerScratch::default(), rows_y, wr_y, tbuf_y)
        },
        || [F128Unreduced::ZERO; 8],
        |(scratch, rows_y, wr_y, tbuf_y), acc, gb| {
            let eq_blk = &eq_q[4 * gb..4 * (gb + 1)];
            if eq_blk.iter().all(|e| e.is_zero()) {
                return;
            }
            let blk = witness.layer_in(rounds[gb / n_blocks], gb % n_blocks, scratch);
            match tbuf_y {
                TbufY56::Bcast(tb) => {
                    for row_y in 0..5 {
                        unsafe { gfni_lut::transpose_row_y_bcast(blk, row_y, tb) };
                        for q_sub in 0..4 {
                            let eqv = eq_blk[q_sub];
                            if eqv.is_zero() {
                                continue;
                            }
                            unsafe { gfni_lut::fill_quad56_row_y_bcast(&mats5, tb, q_sub, rows_y) };
                            let qs = quad_sums_row_y(w_vec, wc_vec, row_y, rows_y, wr_y);
                            for k in 0..8 {
                                acc[k] ^= eqv.mul_unreduced(qs[k]);
                            }
                        }
                    }
                }
                TbufY56::Legacy(tb) => {
                    for row_y in 0..5 {
                        unsafe { gfni_lut::transpose_row_y(blk, row_y, tb) };
                        for q_sub in 0..4 {
                            let eqv = eq_blk[q_sub];
                            if eqv.is_zero() {
                                continue;
                            }
                            unsafe { gfni_lut::fill_quad56_row_y(&mats5, &tb[2 * q_sub], &tb[2 * q_sub + 1], rows_y) };
                            let qs = quad_sums_row_y(w_vec, wc_vec, row_y, rows_y, wr_y);
                            for k in 0..8 {
                                acc[k] ^= eqv.mul_unreduced(qs[k]);
                            }
                        }
                    }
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
    let [f0, q01, f2, q23, f1, q02, q13, q0123] = acc.map(F128Unreduced::reduce);
    (
        (interp(f0, f2, claim_tail[0]), interp(q01, q23, claim_tail[0])),
        Quad([f0, f1, q01, q02, q13, q0123]),
    )
}

/// L1d-resident `row_y`-fused Pass 3 for rounds `7, 8` (`1,024` quads at `y_vars = 19`, 1 quad per block).
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vbmi",
    target_feature = "gfni",
    target_feature = "vpclmulqdq"
))]
fn quad_pass_78(
    witness: &Witness,
    rounds: &[usize],
    c07: &[F128],
    claim_tail: &[F128],
    w_vec: &[F128x8; VEC_ROW],
    wc_vec: &[F128x8; VEC_ROW],
) -> ((F128, F128), Quad) {
    let shape = witness.shape;
    let n_blocks = shape.n_blocks();
    let total_blks = (1 << shape.seg_log()) * n_blocks;
    let eq7 = eq_table(c07);
    let mats7 = gfni_lut::PackedByteMats::<16>::new(&eq7);
    let eq_q = eq_table(&claim_tail[1..]);

    let acc = parallel::map_reduce_with_state(
        total_blks,
        || (
            LayerScratch::default(),
            alloc_zeroed_box_row_y(),
            alloc_zeroed_box_row_y(),
        ),
        || [F128Unreduced::ZERO; 8],
        |(scratch, rows_y, wr_y), acc, gb| {
            let eqv = eq_q[gb];
            if eqv.is_zero() {
                return;
            }
            let blk = witness.layer_in(rounds[gb / n_blocks], gb % n_blocks, scratch);
            for row_y in 0..5 {
                unsafe { gfni_lut::fill_quad78_row_y(&mats7, blk, row_y, rows_y) };
                let qs = quad_sums_row_y(w_vec, wc_vec, row_y, rows_y, wr_y);
                for k in 0..8 {
                    acc[k] ^= eqv.mul_unreduced(qs[k]);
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
    let [f0, q01, f2, q23, f1, q02, q13, q0123] = acc.map(F128Unreduced::reduce);
    (
        (interp(f0, f2, claim_tail[0]), interp(q01, q23, claim_tail[0])),
        Quad([f0, f1, q01, q02, q13, q0123]),
    )
}

/// Pass 4 for rounds `9, 10`: materialize the `2^(y_vars - 9)`-row (`25 MiB` L3-resident) Round-9 table directly
/// (`1` block -> `1` row via `fill_block9`) and evaluate `256` quads in L2.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vbmi",
    target_feature = "gfni",
    target_feature = "vpclmulqdq"
))]
fn build_table_and_quad_910(
    witness: &Witness,
    rounds: &[usize],
    c09: &[F128],
    claim_tail: &[F128],
    w_vec: &[F128x8; VEC_ROW],
    wc_vec: &[F128x8; VEC_ROW],
    dst: &mut [[F128x8; VEC_ROW]],
) -> ((F128, F128), Quad) {
    let shape = witness.shape;
    let n_blocks = shape.n_blocks();
    let m_out = dst.len();
    debug_assert_eq!(m_out, (1 << shape.seg_log()) * n_blocks);
    let n_quads = m_out / 4;
    let eq9 = eq_table(c09);
    let mats9: [gfni_lut::PackedByteMats<32>; 2] = [
        gfni_lut::PackedByteMats::<32>::new(&eq9[0..256]),
        gfni_lut::PackedByteMats::<32>::new(&eq9[256..512]),
    ];
    let eq_q = eq_table(&claim_tail[1..]);
    let ptr = parallel::SendPtr(dst.as_mut_ptr());

    let acc = parallel::map_reduce_with_state(
        n_quads,
        LayerScratch::default,
        || [F128Unreduced::ZERO; 8],
        |scratch, acc, q| {
            let out = unsafe { ptr.slice(4 * q, 4) };
            for k in 0..4 {
                let gb = 4 * q + k;
                let blk = witness.layer_in(rounds[gb / n_blocks], gb % n_blocks, scratch);
                unsafe { gfni_lut::fill_block9(&mats9, blk, &mut out[k]) };
            }
            let eqv = eq_q[q];
            if eqv.is_zero() {
                return;
            }
            let qs = quad_sums_vec(w_vec, wc_vec, [&out[0], &out[1], &out[2], &out[3]]);
            for k in 0..8 {
                acc[k] ^= eqv.mul_unreduced(qs[k]);
            }
        },
        |mut a, b| {
            for (x, y) in a.iter_mut().zip(b) {
                *x ^= y;
            }
            a
        },
    );
    let [f0, q01, f2, q23, f1, q02, q13, q0123] = acc.map(F128Unreduced::reduce);
    (
        (interp(f0, f2, claim_tail[0]), interp(q01, q23, claim_tail[0])),
        Quad([f0, f1, q01, q02, q13, q0123]),
    )
}

/// Stack-allocated LSB-first `eq_table` for `point.len() <= 4` (eliminates per-round `Vec` allocation in SVO4/SVO5).
#[inline(always)]
fn fill_eq_small(point: &[F128], out: &mut [F128; 16]) -> usize {
    debug_assert!(point.len() <= 4);
    out[0] = F128::ONE;
    let mut len = 1usize;
    for &p in point {
        for i in 0..len {
            let v = out[i];
            let hi = v * p;
            out[i] = v + hi;
            out[i + len] = hi;
        }
        len *= 2;
    }
    len
}

/// Fold a ternary SVO table in place from `3*n` entries down to `n` entries without allocating.
#[inline(always)]
pub(crate) fn fold_svo_in_place(sums: &mut Vec<F128>, chal: F128) {
    let n = sums.len() / 3;
    let c2_plus_c = chal.square() + chal;
    for k in 0..n {
        let v0 = sums[3 * k];
        let v1 = sums[3 * k + 1];
        let v2 = sums[3 * k + 2];
        sums[k] = v0 + chal * (v0 + v1) + c2_plus_c * v2;
    }
    sums.truncate(n);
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
fn prove_unpacked_svo5_prefix(
    ps: &mut ProverState,
    ride: &mut Option<&mut Ride<'_>>,
    witness: &Witness,
    rounds: &[usize],
    claim: &UnpackedClaim,
    w_vec: &[F128x8; VEC_ROW],
    wc_vec: &[F128x8; VEC_ROW],
    src: &mut [[F128x8; VEC_ROW]],
    value: &mut F128,
    point: &mut Vec<F128>,
) -> (usize, usize, (F128, F128), Option<Quad>) {
    let y_vars = claim.point.len();
    // SVO5 (rounds 0..5) + L1d-fused pass56 + pass78 + L3-resident pass910 (12.5 MiB at y_vars=18, 25 MiB at y_vars=19).
    let mut sums = svo5_sums(witness, rounds, &claim.point, &claim.weights);
    let mut later_buf = [F128::ZERO; 16];
    for r in 0..5 {
        let later_len = fill_eq_small(&claim.point[r + 1..5], &mut later_buf);
        let mut h = [F128::ZERO; 3];
        for (b, &eqv) in later_buf[..later_len].iter().enumerate() {
            let tb = ternary(b);
            for d in 0..3 {
                h[d] += eqv * sums[d + 3 * tb];
            }
        }
        let coeffs = [h[0], h[0] + h[1] + h[2], h[2]];
        debug_assert_eq!(coeffs[0] + claim.point[r] * (coeffs[1] + coeffs[2]), *value);
        let chal = bind(ps, ride, &coeffs, value, point);
        fold_svo_in_place(&mut sums, chal);
    }
    let (vals5, quad56) = quad_pass_56(witness, rounds, &point[..5], &claim.point[6..], w_vec, wc_vec);
    let coeffs5 = round_coefficients(vals5.0, vals5.1, *value, claim.point[5]);
    let c5 = bind(ps, ride, &coeffs5, value, point);
    let vals6 = quad56.at(c5);
    let coeffs6 = round_coefficients(vals6.0, vals6.1, *value, claim.point[6]);
    let _c6 = bind(ps, ride, &coeffs6, value, point);

    let (vals7, quad78) = quad_pass_78(witness, rounds, &point[..7], &claim.point[8..], w_vec, wc_vec);
    let coeffs7 = round_coefficients(vals7.0, vals7.1, *value, claim.point[7]);
    let c7 = bind(ps, ride, &coeffs7, value, point);
    let vals8 = quad78.at(c7);
    let coeffs8 = round_coefficients(vals8.0, vals8.1, *value, claim.point[8]);
    let _c8 = bind(ps, ride, &coeffs8, value, point);

    let len9 = 1usize << (y_vars - 9);
    let (v9, q9) = build_table_and_quad_910(
        witness,
        rounds,
        &point[..9],
        &claim.point[10..],
        w_vec,
        wc_vec,
        &mut src[..len9],
    );
    (9usize, len9, v9, Some(q9))
}

#[inline(never)]
fn prove_unpacked_svo4_prefix(
    ps: &mut ProverState,
    ride: &mut Option<&mut Ride<'_>>,
    witness: &Witness,
    rounds: &[usize],
    claim: &UnpackedClaim,
    w_vec: &[F128x8; VEC_ROW],
    wc_vec: &[F128x8; VEC_ROW],
    src: &mut [[F128x8; VEC_ROW]],
    value: &mut F128,
    point: &mut Vec<F128>,
) -> (usize, usize, (F128, F128), Option<Quad>) {
    let y_vars = claim.point.len();
    let mut sums = tracing::info_span!("SVO4").in_scope(|| svo4_sums(witness, rounds, &claim.point, w_vec));
    let mut later_buf = [F128::ZERO; 16];
    for r in 0..K_SVO {
        let later_len = fill_eq_small(&claim.point[r + 1..K_SVO], &mut later_buf);
        let mut h = [F128::ZERO; 3];
        for (b, &eqv) in later_buf[..later_len].iter().enumerate() {
            let tb = ternary(b);
            for d in 0..3 {
                h[d] += eqv * sums[d + 3 * tb];
            }
        }
        let coeffs = [h[0], h[0] + h[1] + h[2], h[2]];
        debug_assert_eq!(coeffs[0] + claim.point[r] * (coeffs[1] + coeffs[2]), *value);
        let chal = bind(ps, ride, &coeffs, value, point);
        fold_svo_in_place(&mut sums, chal);
    }
    let (vals4, quad45) = tracing::info_span!("Pass45").in_scope(|| {
        quad_pass_45(witness, rounds, &point[..4], &claim.point[5..], w_vec, wc_vec)
    });
    let coeffs4 = round_coefficients(vals4.0, vals4.1, *value, claim.point[4]);
    let c4 = bind(ps, ride, &coeffs4, value, point);
    let vals5 = quad45.at(c4);
    let coeffs5 = round_coefficients(vals5.0, vals5.1, *value, claim.point[5]);
    let _c5 = bind(ps, ride, &coeffs5, value, point);
    if y_vars >= TILED_MIN_VARS {
        let (vals6, quad67) = tracing::info_span!("Pass67Stream").in_scope(|| {
            quad_pass_67_stream(witness, rounds, &point[..6], &claim.point[7..], w_vec, wc_vec)
        });
        let coeffs6 = round_coefficients(vals6.0, vals6.1, *value, claim.point[6]);
        let c6 = bind(ps, ride, &coeffs6, value, point);
        let vals7 = quad67.at(c6);
        let coeffs7 = round_coefficients(vals7.0, vals7.1, *value, claim.point[7]);
        let _c7 = bind(ps, ride, &coeffs7, value, point);

        let (vals8, quad89) = tracing::info_span!("Pass89Stream").in_scope(|| {
            quad_pass_89_stream(witness, rounds, &point[..8], &claim.point[9..], w_vec, wc_vec)
        });
        let coeffs8 = round_coefficients(vals8.0, vals8.1, *value, claim.point[8]);
        let c8 = bind(ps, ride, &coeffs8, value, point);
        let vals9 = quad89.at(c8);
        let coeffs9 = round_coefficients(vals9.0, vals9.1, *value, claim.point[9]);
        let _c9 = bind(ps, ride, &coeffs9, value, point);

        let len10 = 1usize << (y_vars - 10);
        let (v10, q10) = tracing::info_span!("Pass1011").in_scope(|| {
            build_table_and_quad_1011(
                witness,
                rounds,
                &point[..10],
                &claim.point[11..],
                w_vec,
                wc_vec,
                &mut src[..len10],
            )
        });
        (10usize, len10, v10, Some(q10))
    } else {
        let len6 = 1usize << (y_vars - 6);
        let (v, q) = tracing::info_span!("Pass67").in_scope(|| {
            build_table_and_quad_67(
                witness,
                rounds,
                &point[..6],
                &claim.point[7..],
                w_vec,
                wc_vec,
                &mut src[..len6],
            )
        });
        (6usize, len6, v, Some(q))
    }
}

fn prove_layer_unpacked(
    ps: &mut ProverState,
    witness: &Witness,
    scratch: &mut UnpackedScratch,
    step: usize,
    claim: &UnpackedClaim,
    derive_t0: bool,
    xy9: Option<(&[F128], &[F128])>,
    ride: Option<&mut Ride<'_>>,
) -> UnpackedClaim {
    let shape = witness.shape;
    let y_vars = claim.point.len();
    debug_assert_eq!(y_vars, shape.n_log + shape.seg_log());
    let mut ride = ride;
    assert!(ride.is_none() || xy9.is_some(), "RF7, RF8: a ride is on shape B's layers");
    let rounds: Vec<usize> = (0..1 << shape.seg_log()).map(|m| shape.round(sponge_segment(shape, m), step)).collect();

    // Stage 0: subtract iota.
    let seg_eq = eq_table(&claim.point[shape.n_log..]);
    let mut iota = F128::ZERO;
    for (m, &sm) in seg_eq.iter().enumerate() {
        let rc = RC[rounds[m] - 1];
        let mut s = F128::ZERO;
        for z in 0..64 {
            if (rc >> z) & 1 == 1 {
                s += claim.weights[z];
            }
        }
        iota += sm * s;
    }
    let mut value = claim.value + iota;
    // RF7: the stage's draws come before its first round (`τ'`, `μ` and the rider's start; or `ρ₂`)
    // RF8: layer 0 hosts the accumulator rider (`λ`, `ρ_Φ`); layer 1 draws `ρ₁` too
    if let Some(r) = ride.as_deref_mut() {
        match step {
            0 => r.begin(ps, &claim.point, xy9.expect("shape B's layers").1, value),
            1 => r.start(ps, &claim.point, value),
            _ => r.resume(ps, value),
        }
    }
    pack_weights_vec_into(&claim.weights, &mut scratch.w_vec, &mut scratch.wc_vec);
    let w_vec: &[F128x8; VEC_ROW] = &scratch.w_vec;
    let wc_vec: &[F128x8; VEC_ROW] = &scratch.wc_vec;

    let mut point = Vec::with_capacity(y_vars);
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vbmi",
        target_feature = "gfni",
        target_feature = "vpclmulqdq"
    ))]
    let (mut i, mut cur_len, mut vals, mut quad) = if y_vars >= 18 && witness.zero_blocks() == 0 && use_svo5_wave4b() {
        prove_unpacked_svo5_prefix(
            ps,
            &mut ride,
            witness,
            &rounds,
            claim,
            w_vec,
            wc_vec,
            &mut scratch.src,
            &mut value,
            &mut point,
        )
    } else {
        prove_unpacked_svo4_prefix(
            ps,
            &mut ride,
            witness,
            &rounds,
            claim,
            w_vec,
            wc_vec,
            &mut scratch.src,
            &mut value,
            &mut point,
        )
    };
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vbmi",
        target_feature = "gfni",
        target_feature = "vpclmulqdq"
    )))]
    let (mut i, mut cur_len, mut vals, mut quad) = prove_unpacked_svo4_prefix(
        ps,
        &mut ride,
        witness,
        &rounds,
        claim,
        w_vec,
        wc_vec,
        &mut scratch.src,
        &mut value,
        &mut point,
    );

    // Remaining rounds on L3-resident ping-pong F128x8 tables.
    let mut src_is_a = true;
    while i < y_vars {
        if let Some(q) = quad.take() {
            let coeffs0 = round_coefficients(vals.0, vals.1, value, claim.point[i]);
            let c0 = bind(ps, &mut ride, &coeffs0, &mut value, &mut point);
            let vals1 = q.at(c0);
            let coeffs1 = round_coefficients(vals1.0, vals1.1, value, claim.point[i + 1]);
            let c1 = bind(ps, &mut ride, &coeffs1, &mut value, &mut point);
            i += 2;
            let next_len = cur_len / 4;
            let tail = claim.point.get(i + 1..).unwrap_or(&[]);
            let (nv, nq) = if src_is_a {
                fold4_and_sum(
                    &scratch.src[..cur_len],
                    &mut scratch.dst[..next_len],
                    [c0, c1],
                    tail,
                    w_vec,
                    wc_vec,
                )
            } else {
                fold4_and_sum(
                    &scratch.dst[..cur_len],
                    &mut scratch.src[..next_len],
                    [c0, c1],
                    tail,
                    w_vec,
                    wc_vec,
                )
            };
            vals = nv;
            quad = nq;
            cur_len = next_len;
            src_is_a = !src_is_a;
        } else {
            debug_assert_eq!(cur_len, 2);
            debug_assert_eq!(i + 1, y_vars);
            let coeffs = round_coefficients(vals.0, vals.1, value, claim.point[i]);
            let c0 = bind(ps, &mut ride, &coeffs, &mut value, &mut point);
            i += 1;
            let ch = F128x8::splat(c0);
            if src_is_a {
                for v in 0..VEC_ROW {
                    let lo = scratch.src[0][v];
                    let hi = scratch.src[1][v];
                    scratch.dst[0][v] = lo + ch * (lo + hi);
                }
            } else {
                for v in 0..VEC_ROW {
                    let lo = scratch.dst[0][v];
                    let hi = scratch.dst[1][v];
                    scratch.src[0][v] = lo + ch * (lo + hi);
                }
            }
            cur_len = 1;
            src_is_a = !src_is_a;
        }
    }
    debug_assert_eq!(cur_len, 1);
    let final_row = if src_is_a { &scratch.src[0] } else { &scratch.dst[0] };
    let mut t0 = [F128::ZERO; BITS];
    for (v, dst) in final_row.iter().zip(t0.as_chunks_mut::<8>().0) {
        *dst = v.to_array();
    }

    // Shape B (`xy9`): 9 row-local `(z, y)` rounds over the 5 columns, then the 5-column tail.
    if let Some((rx, ry)) = xy9 {
        let (value, weights) = local_rounds_xy9(ps, &t0, &claim.weights, (step == 0).then_some((rx, ry)), value, ride, step);
        return UnpackedClaim { value, point, weights };
    }

    // Local 11 position rounds (κ = 1).
    let mut tables: Vec<[F128; 4]> = (0..BITS)
        .map(|j| [claim.weights[j], t0[j], t0[along(j, 1)], t0[along(j, 2)]])
        .collect();
    let mut local = Vec::with_capacity(LOCAL_BITS);
    for _ in 0..LOCAL_BITS {
        if tables.len() % 2 == 1 {
            tables.push([F128::ZERO; 4]);
        }
        let par = tables.len() >= 4 * LOCAL_CHUNK;
        let coeffs = if par {
            let n = tables.len().div_ceil(2 * LOCAL_CHUNK);
            parallel::map_reduce(
                n,
                || [F128::ZERO; 4],
                |c| {
                    local_round_unpacked(
                        &tables[2 * LOCAL_CHUNK * c..(2 * LOCAL_CHUNK * (c + 1)).min(tables.len())],
                    )
                },
                |a, b| std::array::from_fn(|k| a[k] + b[k]),
            )
        } else {
            local_round_unpacked(&tables)
        };
        ps.add_round_poly(&coeffs, false);
        let chal = ps.sample();
        local.push(chal);
        let fold = |[lo, hi]: &[[F128; 4]; 2]| -> [F128; 4] {
            std::array::from_fn(|k| interp(lo[k], hi[k], chal))
        };
        tables = if par {
            let pairs = tables.as_chunks::<2>().0;
            parallel::map_collect(pairs.len(), |idx| fold(&pairs[idx]))
        } else {
            tables.as_chunks::<2>().0.iter().map(fold).collect()
        };
    }

    let t = [1, 2, 3].map(|k| tables[0][k]);
    // `layer-t0`: the verifier derives `t₀ = value·at_local⁻¹ + (1 + t₁)·t₂` from the layer's final check
    if derive_t0 {
        ps.add_scalars(&t[1..]);
    } else {
        ps.add_scalars(&t);
    }
    ps.grind(fiat_shamir::grinding_bits(2));
    let beta = ps.sample();
    UnpackedClaim {
        value: t[0] + beta * (t[1] + beta * t[2]),
        point,
        weights: linear_transpose(&chi_weights(&eq_table(&local), beta)),
    }
}

/// `C_pow = Π_{m<6} (1 + x^(2^m)) = Σ_{z<64} x^z` in `K = GF(2^64)` (Lean `Lvm6.KBB.cPowFK`).
pub const XY9_C_POW: u64 = 0xffff_ffff_ffff_ffff;
/// `C_pow⁻¹` (Lean `cPowInvFK`).
pub const XY9_C_POW_INV: u64 = 0x1d3a_74e9_d3a7_4e9c;
/// `ρ_m = x^(2^m) / (1 + x^(2^m))`, `m < 6` (Lean `rhoPowFK`): `C_pow · eq(ρ, z) = x^z` for `z < 64`.
pub const XY9_RHO_POW: [u64; 6] = [
    0xffff_ffff_ffff_fff7,
    0x5555_5555_5555_5553,
    0xbbbb_bbbb_bbbb_bbb5,
    0xf4f4_f4f4_f4f4_f4fc,
    0x53a7_53a7_53a7_53a1,
    0xba74_e9d3_ba74_e9dd,
];
/// Rows of the `(z, y)` cube: `u = 64·y + z` (`z < 64` low, `y < 5` of `2^3`).
const XY9_VARS: usize = 9;
const XY9_ROWS: usize = 1 << XY9_VARS;

/// The lane weights of shape B's first claim: lane `l = x + 5·y` weighs `eq(r_x, x)·eq(r_y, y)` (Lean
/// `firstWeightsXYF`).
pub fn xy9_lane_weights(rx: &[F128], ry: &[F128]) -> [F128; STATE_LANES] {
    let (ex, ey) = (eq_table(rx), eq_table(ry));
    std::array::from_fn(|l| ex[l % 5] * ey[l / 5])
}

/// `Σ_x wx[x]·chi5(b)(x)`, `chi5(b)(x) = b_x + (1 + b_{x+1})·b_{x+2}` (indices mod 5; Lean `chiSum5`).
pub fn xy9_chi_sum(wx: &[F128; 5], b: &[F128; 5]) -> F128 {
    (0..5).fold(F128::ZERO, |a, x| a + wx[x] * (b[x] + (F128::ONE + b[(x + 1) % 5]) * b[(x + 2) % 5]))
}

/// The weights on the linear layer's output bits after the 5-column batch: bit `j = 64·(x + 5y) + z` weighs
/// `eq(p, 64·y + z)·β^x` (Lean `batchWF5`).
pub fn xy9_batch_weights(p: &[F128], beta: F128) -> Vec<F128> {
    assert_eq!(p.len(), XY9_VARS);
    let eq = eq_table(p);
    let mut pw = [F128::ONE; 5];
    for x in 1..5 {
        pw[x] = pw[x - 1] * beta;
    }
    (0..BITS).map(|j| eq[64 * ((j / 64) / 5) + j % 64] * pw[(j / 64) % 5]).collect()
}

/// One row pair of the 5 columns: the coefficients in `t` of `B_x(t) + (1 + B_{x+1}(t))·B_{x+2}(t)` per column.
#[inline(always)]
fn xy9_chi_quads(lo: &[F128; 5], hi: &[F128; 5]) -> [[F128; 3]; 5] {
    let d: [F128; 5] = std::array::from_fn(|x| lo[x] + hi[x]);
    std::array::from_fn(|x| {
        let (x1, x2) = ((x + 1) % 5, (x + 2) % 5);
        let u0 = F128::ONE + lo[x1];
        [lo[x] + u0 * lo[x2], d[x] + u0 * d[x2] + d[x1] * lo[x2], d[x1] * d[x2]]
    })
}

/// Shape B's row-local stage of a layer (Lean `Lvm6.KBB.layer0Multi` / `layer6Multi` after the pack rounds, and
/// `layerTailB5`): 9 rounds over `(z, y)` on the five columns `x` of the `5 × 5 × 64` state, then `b₁ … b₄`
/// (`E(4)`, `b₀` is the verifier's), `G(3)`, `β`. `t0[j]` is the linear layer's output bit `j` at the bound
/// instance point, `value` the claim after the pack rounds. Layer 0 (`first = Some((r_x, r_y))`) runs the nine
/// rounds in equality mode at `ρ ‖ r_y` on `value·C_pow⁻¹` with column weights `eq(r_x, x)`; the other layers run
/// plain degree-3 rounds on the weight columns. Returns the next claim's value and weights.
fn local_rounds_xy9(
    ps: &mut ProverState,
    t0: &[F128; BITS],
    weights: &[F128],
    first: Option<(&[F128], &[F128])>,
    mut value: F128,
    mut ride: Option<&mut Ride<'_>>,
    step: usize,
) -> (F128, Vec<F128>) {
    let col = |src: &[F128]| -> Vec<[F128; 5]> {
        (0..XY9_ROWS)
            .map(|u| {
                let (y, z) = (u / 64, u % 64);
                std::array::from_fn(|x| if y < 5 { src[64 * (x + 5 * y) + z] } else { F128::ZERO })
            })
            .collect()
    };
    let fold = |t: &mut Vec<[F128; 5]>, c: F128| {
        *t = t.as_chunks::<2>().0.iter().map(|[lo, hi]| std::array::from_fn(|x| interp(lo[x], hi[x], c))).collect();
    };
    let mut b = col(&t0[..]);
    let mut p = Vec::with_capacity(XY9_VARS);
    let wx: [F128; 5] = if let Some((rx, ry)) = first {
        assert_eq!((rx.len(), ry.len()), (3, 3));
        // Σ_j w_j·chi(·)_j = C_pow · Σ_u eq(ρ ‖ r_y, u) · Σ_x eq(r_x, x)·chi5(·)(x)
        value *= F128::new(XY9_C_POW_INV, 0);
        // RF8: the combined claim is multiplied with the host's (the accumulator rider's scalar becomes `m0`)
        if let Some(rd) = ride.as_deref_mut() {
            rd.scale(F128::new(XY9_C_POW_INV, 0));
        }
        let r: Vec<F128> = XY9_RHO_POW.iter().map(|&v| F128::new(v, 0)).chain(ry.iter().copied()).collect();
        let ex = eq_table(rx);
        let wx: [F128; 5] = std::array::from_fn(|x| ex[x]);
        for i in 0..XY9_VARS {
            let rest = eq_table(&r[i + 1..]);
            let (mut q0, mut q2) = (F128::ZERO, F128::ZERO);
            for ([lo, hi], &e) in b.as_chunks::<2>().0.iter().zip(&rest) {
                let a = xy9_chi_quads(lo, hi);
                let (mut s0, mut s2) = (F128::ZERO, F128::ZERO);
                for x in 0..5 {
                    s0 += wx[x] * a[x][0];
                    s2 += wx[x] * a[x][2];
                }
                q0 += e * s0;
                q2 += e * s2;
            }
            let coeffs = round_coefficients(q0, q2, value, r[i]);
            // RF8: the accumulator rider's round at the same weight is added to the message
            let c = bind(ps, &mut ride, &coeffs, &mut value, &mut p);
            fold(&mut b, c);
        }
        wx
    } else {
        let mut w = col(weights);
        for _ in 0..XY9_VARS {
            let mut h = [F128::ZERO; 4];
            for ([wlo, whi], [lo, hi]) in w.as_chunks::<2>().0.iter().zip(b.as_chunks::<2>().0) {
                let a = xy9_chi_quads(lo, hi);
                for x in 0..5 {
                    let (w0, dw) = (wlo[x], wlo[x] + whi[x]);
                    h[0] += w0 * a[x][0];
                    h[1] += w0 * a[x][1] + dw * a[x][0];
                    h[2] += w0 * a[x][2] + dw * a[x][1];
                    h[3] += dw * a[x][2];
                }
            }
            // RF7: the rider's round is added to the message; `value` stays the host's claim
            let c = match ride.as_deref_mut() {
                Some(r) => r.cubic_round(ps, &h),
                None => {
                    ps.add_round_poly(&h, false);
                    ps.sample()
                }
            };
            value = poly_eval(&h, c);
            p.push(c);
            fold(&mut b, c);
            fold(&mut w, c);
        }
        w[0]
    };
    let b = b[0];
    // the verifier solves this equation for `b₀`: it must hold of the true columns
    assert_eq!(xy9_chi_sum(&wx, &b), value, "the row-local rounds end on the five columns");
    match ride.as_deref_mut() {
        // RF7: a layer crossed by a rider sends all five (the verifier's `b₀` equation is the rider's carry)
        Some(r) if step == 3 => {
            r.holds(r.comb == value, "all riders have ended");
            ps.add_scalars(&b[1..]);
        }
        Some(r) => r.tail(ps, &wx, &b, step),
        // `b₀` is the verifier's: `chiSum5` is linear in it (coefficient `wx₀ + wx₃·(1 + b₄) + wx₄·b₁`)
        None => ps.add_scalars(&b[1..]),
    }
    ps.grind(fiat_shamir::grinding_bits(4));
    let beta = ps.sample();
    // RF8: layer 1's carry takes the end of tree layer B (`E(2)`, `ρ'_B`, `σ_C`)
    if let Some(r) = ride {
        r.after_beta(ps, step);
    }
    let next = b[0] + beta * (b[1] + beta * (b[2] + beta * (b[3] + beta * b[4])));
    (next, linear_transpose(&xy9_batch_weights(&p, beta)))
}

/// Extend six real four-round segments to the eight Boolean indices of the sumcheck.
fn sponge_segment(shape: Shape, m: usize) -> usize {
    if m < shape.segments() {
        m
    } else {
        assert_eq!(shape.segments(), 6);
        4 + m % 2
    }
}

fn sponge_segment_weights(shape: Shape, point: &[F128]) -> Vec<F128> {
    let weights = eq_table(point);
    let mut live = vec![F128::ZERO; shape.segments()];
    for (m, &weight) in weights.iter().enumerate() {
        live[sponge_segment(shape, m)] += weight;
    }
    live
}

/// Slot weights for an unpacked claim (`point = inst ++ seg`, length `n_log + seg_log`).
fn slot_weights_unpacked(shape: Shape, claim: &UnpackedClaim, first: usize, count: usize) -> Vec<F128> {
    let segments = sponge_segment_weights(shape, &claim.point[shape.n_log..]);
    // SAFETY: `F128` is POD and `zero_f128_inline` initializes every entry before read.
    let mut out: Vec<F128> = unsafe { primitives::uninit_vec(64 << shape.slot_log()) };
    zero_f128_inline(&mut out);
    for segment in 0..count {
        let base = 64 * STATE_LANES * (first + segment);
        for j in 0..BITS {
            out[base + j] = segments[segment] * claim.weights[j];
        }
    }
    out
}

fn word_weights_unpacked(shape: Shape, claim: &UnpackedClaim) -> Vec<F128> {
    slot_weights_unpacked(shape, claim, 1, shape.segments() - 1)
        .into_iter()
        .step_by(64)
        .collect()
}

/// Fold bit-slices `0..64` of ALL `1 << shape.slot_log()` committed slots at `instance` using [`BitFold`].
pub fn all_slices(shape: Shape, committed: &[F64], instance: &[F128]) -> Vec<F128> {
    let (n, n_slots) = (shape.n(), 1usize << shape.slot_log());
    let (low, high) = instance.split_at(CHUNK_VARS);
    let (fold, high) = (BitFold::new(&eq_table(low)), eq_table(high));
    let n_chunks = n >> CHUNK_VARS;
    let slices = parallel::fold_reduce(
        n_chunks * n_slots,
        || vec![[F128Unreduced::ZERO; 64]; n_slots],
        |acc, task| {
            let (chunk, slot) = (task / n_slots, task % n_slots);
            let steps = &committed[slot * n + (chunk << CHUNK_VARS)..][..1 << CHUNK_VARS];
            if steps.iter().all(|w| w.0 == 0) {
                return;
            }
            let mut cols = [std::mem::MaybeUninit::<[u8; ROWS]>::uninit(); (1 << CHUNK_VARS) / 8];
            for (col, steps) in cols.iter_mut().zip(steps.as_chunks::<8>().0) {
                bit_transpose_64bytes_into(&le_bytes(&steps.map(|step| step.0)), col);
            }
            let mut sums = [F128::ZERO; ROWS];
            // SAFETY: every entry of `cols` was initialized by `bit_transpose_64bytes_into` above.
            fold.fold_columns(unsafe { &*cols.as_ptr().cast::<[[u8; ROWS]; (1 << CHUNK_VARS) / 8]>() }, &mut sums);
            for (a, sum) in acc[slot].iter_mut().zip(sums) {
                *a ^= high[chunk].mul_unreduced(sum);
            }
        },
        |mut a, b| {
            for (x, y) in a.iter_mut().flatten().zip(b.iter().flatten()) {
                *x ^= *y;
            }
            a
        },
    );
    let mut out = Vec::with_capacity(64 * n_slots);
    for slot in slices {
        for s in slot {
            out.push(s.reduce());
        }
    }
    out
}

/// Runtime transcript options for unpacked (`D = 3, S = 8`, `packBits = 0`) Keccak GKR reduction,
/// allowing both `P17` Steps 1..15 (`P17_STEP`) and Shape B Step 16 (`SHAPE_B`) to run in one binary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnpackedMode {
    /// Send the lane-weighted output claim `y` inside the core (`true` for Shape B, `false` for `P17`).
    pub send_y: bool,
    /// Omit `t₀` from layer tails (`E(2)` instead of `E(3)`).
    pub derive_t0: bool,
    /// Omit middle-state opening sumcheck (`b1-mid`, returning `c_st` at `instance ‖ seg ‖ r_lane`).
    pub derive_mid: bool,
    /// Omit `c_out` from the middle-state opening (`E(0)` instead of `E(1)`).
    pub derive_c_out: bool,
    /// Omit slice 0 from input opening (`E(63)` instead of `E(64)`).
    pub derive_slice0: bool,
    /// Shape B's row-local core (Lean `Lvm6KMultiHeadB`/`Lvm6KMultiLayerB`): the start group draws
    /// `r_seg ‖ r_x ‖ r_y` (`G(4), D(8)`), one scalar `c_tot` replaces `y` and `c_st`, and every layer ends on nine
    /// `(z, y)` rounds and a five-column tail (`E(4), G(3)`).
    pub xy9: bool,
    /// RF6 (shape B, `fs6::params::B_FROB6`): the input end sends no slices after its slot rounds; the value the
    /// rounds end on goes into the Frobenius bundle (`Openings::input_end`).
    pub frob6: bool,
    /// RF8 (shape B, `fs6::params::B_ACC8`): a ride carries the accumulator rider and its product tree ([`Ride`]).
    pub acc8: bool,
}

impl UnpackedMode {
    /// `P17` Steps 1..15 (`Strike 2B-RMFE` / `CONV-CROWN-24`): caller sends `E(25)`, layer tails send `E(3)`,
    /// full middle opening sends `c_out`, input opening sends all 64 slices.
    pub const P17_STEP: Self = Self {
        send_y: false,
        derive_t0: false,
        derive_mid: false,
        derive_c_out: false,
        derive_slice0: false,
        xy9: false,
        frob6: false,
        acc8: false,
    };

    /// Shape B Step 16 (`CONV-CROWN-24`): core sends `y` (`E(1)`), `layer-t0` (`E(2)`), `b1-mid`, `cout`, `slice0`.
    pub const SHAPE_B: Self = Self {
        send_y: true,
        derive_t0: true,
        derive_mid: true,
        derive_c_out: true,
        derive_slice0: true,
        xy9: true,
        frob6: true,
        acc8: true,
    };
}

/// Default compile-time mode constants (kept for tests and backwards compatibility).
pub const DERIVE_C_OUT: bool = !cfg!(feature = "every");
pub const DERIVE_T0: bool = !cfg!(feature = "every");
pub const DERIVE_SLICE0: bool = !cfg!(feature = "every");
pub const DERIVE_MID: bool = !cfg!(feature = "every");

/// Run all `shape.depth` unpacked (`packBits = 0`) Keccak GKR layers, reusing one `UnpackedScratch`
/// and releasing it immediately afterward.
pub(crate) fn prove_layers_unpacked(
    ps: &mut ProverState,
    witness: &Witness,
    first: &UnpackedClaim,
    derive_t0: bool,
    xy9: Option<(&[F128], &[F128])>,
    mut ride: Option<&mut Ride<'_>>,
) -> UnpackedClaim {
    let shape = witness.shape;
    assert!(ride.is_none() || shape.depth == 4, "RF7: a ride is on a three-layer core");
    let mut claim = first.clone();
    let mut scratch = UnpackedScratch::new(shape);
    for step in 0..shape.depth {
        // RF8: layer 0 hosts the accumulator rider (RF7: it had no rider)
        let r = ride.as_deref_mut();
        claim = tracing::info_span!("Layer", step)
            .in_scope(|| prove_layer_unpacked(ps, witness, &mut scratch, step, &claim, derive_t0, xy9, r));
    }
    primitives::release::give(scratch.src);
    primitives::release::give(scratch.dst);
    claim
}

pub(crate) fn prove_unpacked(
    witness: &Witness,
    ps: &mut ProverState,
    committed: &[F64],
    output: &OutputClaim,
) -> (Openings, Vec<F128>) {
    let mode = if cfg!(feature = "every") { UnpackedMode::P17_STEP } else { UnpackedMode::SHAPE_B };
    let (openings, lanes, _) = prove_unpacked_with(witness, ps, committed, output, mode, None);
    (openings, lanes)
}

pub(crate) fn prove_unpacked_with(
    witness: &Witness,
    ps: &mut ProverState,
    committed: &[F64],
    output: &OutputClaim,
    mode: UnpackedMode,
    rider: Option<&mut dyn fiat_shamir::Rider<F128>>,
) -> (Openings, Vec<F128>, Option<RideOut>) {
    let shape = witness.shape;
    assert_eq!(committed.len(), 1 << shape.stack_log(), "whole committed block");
    // RF7: shape B's typed phase rides layers 1 and 2 and the slot rounds; RF8: its accumulator rider layers 0 and 1
    assert!(rider.is_none() || (mode.xy9 && mode.frob6 && mode.derive_mid && mode.acc8), "RF7, RF8: a ride is on shape B's core");
    let mut ride = rider.map(Ride::new);
    assert_eq!(output.instance.len(), shape.n_log);

    // `xy9`: the lane point is `r_x ‖ r_y` (3 + 3 coordinates, lane `l = x + 5y`), one group of 9 draws
    let lane_vars = if mode.xy9 { 6 } else { LANE_BITS };
    ps.grind(fiat_shamir::grinding_bits((shape.seg_log() + lane_vars) as u128));
    let (segment, r_lane) = (ps.sample_vec(shape.seg_log()), ps.sample_vec(lane_vars));

    let lanes_eq = if mode.xy9 { xy9_lane_weights(&r_lane[..3], &r_lane[3..]).to_vec() } else { eq_table(&r_lane) };
    // Both Y and the middle states are committed before this group is drawn.
    let y = dot(&lanes_eq[..STATE_LANES], &output.lanes);
    if mode.send_y && !mode.xy9 {
        ps.add_scalar(y);
    }
    let last = sponge_segment_weights(shape, &segment)[shape.segments() - 1] * y;
    let mut first = UnpackedClaim {
        value: last,
        point: [&output.instance[..], &segment[..]].concat(),
        weights: (0..BITS)
            .map(|j| lanes_eq[j / 64] * F128::new(1 << (j % 64), 0))
            .collect(),
    };

    let instance = &output.instance;
    let n = shape.n();
    let (folded, committed_value) = tracing::info_span!("Outputs").in_scope(|| {
        let total_slots = 1usize << shape.slot_log();
        let eq = packed_eq(instance);
        // SAFETY: `F128` is POD and every index `4 * g .. 4 * g + 4` is written below before read.
        let mut words: Vec<F128> = unsafe { primitives::uninit_vec(total_slots) };
        let vals: Vec<[F128; 4]> = parallel::map_collect(total_slots / 4, |g| {
            let base = 4 * g;
            let slices: [&[F64]; 4] = std::array::from_fn(|k| &committed[(base + k) * n..][..n]);
            let live: [bool; 4] = std::array::from_fn(|k| slices[k].iter().any(|w| w.0 != 0));
            if !live[0] && !live[1] && !live[2] && !live[3] {
                return [F128::ZERO; 4];
            }
            if live[0] && live[1] && live[2] && live[3] {
                return dot_base4(&eq, slices).map(F128Unreduced::reduce);
            }
            std::array::from_fn(|k| if live[k] { dot_base(&eq, slices[k]).reduce() } else { F128::ZERO })
        });
        for (g, v) in vals.into_iter().enumerate() {
            words[4 * g] = v[0];
            words[4 * g + 1] = v[1];
            words[4 * g + 2] = v[2];
            words[4 * g + 3] = v[3];
        }
        let value = dot(&words, &word_weights_unpacked(shape, &first));
        (words, value)
    });
    first.value += committed_value;
    if mode.xy9 {
        // unified `c_tot` (Lean `kHead6Multi`): the middle states' and the output's weighted sum, one scalar
        assert!(shape.segments() > 1 && mode.derive_mid, "c_tot needs committed middle states and no middle opening");
        ps.add_scalar(first.value);
    } else if shape.segments() > 1 {
        ps.add_scalar(committed_value);
    }

    let xy9 = mode.xy9.then(|| (&r_lane[..3], &r_lane[3..]));
    let claim = prove_layers_unpacked(ps, witness, &first, mode.derive_t0, xy9, ride.as_mut());

    let _span = tracing::info_span!("Openings").entered();
    // `xy9`: the point is `r ‖ r_seg ‖ r_x ‖ r_y` and the value `c_tot` (the caller builds the weight)
    let outputs = (shape.segments() > 1 && mode.derive_mid).then(|| WordOpening {
        point: [instance.as_slice(), &segment, &r_lane].concat(),
        value: if mode.xy9 { first.value } else { committed_value },
    });
    let outputs = outputs.or_else(|| (shape.segments() > 1).then(|| {
        let mut val = committed_value;
        let (word, _, slot) =
            prove_rounds(ps, folded, word_weights_unpacked(shape, &first), 1, F128::ONE, &mut val);
        let word = word[0];
        if !mode.derive_c_out {
            ps.add_scalar(word);
        }
        WordOpening {
            point: [instance.as_slice(), &slot].concat(),
            value: word,
        }
    }));

    let inst_end = &claim.point[..shape.n_log];
    let at_instance = all_slices(shape, committed, inst_end);
    let weights = slot_weights_unpacked(shape, &claim, 0, shape.segments());
    let mut value = claim.value;
    assert_eq!(dot(&at_instance, &weights), value, "input claim on real checkpoints");
    if mode.xy9 && shape.depth == 4 {
        let o = Opening { point: claim.point, slices: at_instance };
        return (Openings {outputs, inputs:o, input_end:Some((claim.weights, value))}, lanes_eq, ride.map(|r| r.out));
    }
    // RF7: `ρ₃`, then the wiring's last rounds ride the slot rounds; `w_fin` after them
    if let Some(r) = ride.as_mut() {
        r.resume(ps, value);
    }
    let (slices, omega, slot) = prove_rounds_ride(ps, at_instance, weights, 64, F128::ONE, &mut value, ride.as_mut());
    let ride_out = ride.map(|r| r.finish(ps, value));
    if !mode.frob6 {
        ps.add_scalars(&slices[usize::from(mode.derive_slice0)..]);
    }
    debug_assert_eq!(dot(&slices, &omega), value);
    let inputs = Opening {
        point: [inst_end, &slot].concat(),
        slices,
    };

    (Openings { outputs, inputs, input_end: Some((omega, value)) }, lanes_eq, ride_out)
}

#[cfg(test)]
mod pack_v5_unpacked_tests {
    use super::*;

    fn next_u64(s: &mut u64) -> u64 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *s ^ (*s >> 27)
    }

    #[test]
    fn pack_weights_into_and_zero_allocs_match_reference() {
        let mut seed = 0x58B3_0001u64;
        let weights: Vec<F128> = (0..BITS)
            .map(|_| F128::new(next_u64(&mut seed), next_u64(&mut seed)))
            .collect();

        let mut w_box = alloc_zeroed_box_f128x8_row();
        let mut wc_box = alloc_zeroed_box_f128x8_row();
        for v in 0..VEC_ROW {
            assert_eq!(w_box[v].to_array(), [F128::ZERO; 8]);
            assert_eq!(wc_box[v].to_array(), [F128::ZERO; 8]);
        }

        pack_weights_vec_into(&weights, &mut w_box, &mut wc_box);
        for v in 0..VEC_ROW {
            let base = 8 * v;
            let got_w = w_box[v].to_array();
            let got_wc = wc_box[v].to_array();
            for k in 0..8 {
                assert_eq!(got_w[k], weights[base + k]);
                assert_eq!(got_wc[k], weights[base + k] + weights[along(base + k, 2)]);
            }
        }

        let rows = alloc_zeroed_vec_f128x8_rows(4);
        assert_eq!(rows.len(), 4);
        for r in &rows {
            for v in 0..VEC_ROW {
                assert_eq!(r[v].to_array(), [F128::ZERO; 8]);
            }
        }

        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "avx512vbmi",
            target_feature = "gfni",
            target_feature = "vpclmulqdq"
        ))]
        {
            let ry = alloc_zeroed_box_row_y();
            for r in ry.iter() {
                for x in r.iter() {
                    assert_eq!(x.to_array(), [F128::ZERO; 8]);
                }
            }
        }
    }

    #[test]
    fn single_row_f0_matches_quad_sums_vec() {
        let mut seed = 0x71C2_0001u64;
        let mut w_box = alloc_zeroed_box_f128x8_row();
        let mut wc_box = alloc_zeroed_box_f128x8_row();
        let mut row_box = alloc_zeroed_box_f128x8_row();
        for _ in 0..8 {
            let weights: Vec<F128> = (0..BITS)
                .map(|_| F128::new(next_u64(&mut seed), next_u64(&mut seed)))
                .collect();
            pack_weights_vec_into(&weights, &mut w_box, &mut wc_box);
            for v in 0..VEC_ROW {
                let vals: [F128; 8] =
                    std::array::from_fn(|_| F128::new(next_u64(&mut seed), next_u64(&mut seed)));
                row_box[v] = F128x8::from_array(&vals);
            }
            let got = single_row_f0(&w_box, &wc_box, &row_box);
            let full = quad_sums_vec(&w_box, &wc_box, [&*row_box; 4]);
            assert_eq!(got, full[0]);
            assert_eq!(full[1], F128::ZERO);
            assert_eq!(full[2], got);
            assert_eq!(full[3], F128::ZERO);
            assert_eq!(full[4], got);
            assert_eq!(full[5], F128::ZERO);
            assert_eq!(full[6], F128::ZERO);
            assert_eq!(full[7], F128::ZERO);
        }
    }

    #[test]
    fn pack13_svo_helpers_match_reference() {
        let mut seed = 0x078C_5555_1234_5678u64;
        // 1. `fill_eq_small` vs `eq_table` for all lengths 0..=4.
        for len in 0..=4 {
            let pt: Vec<F128> = (0..len)
                .map(|_| F128::new(next_u64(&mut seed), next_u64(&mut seed)))
                .collect();
            let want = eq_table(&pt);
            let mut buf = [F128::ONE; 16];
            let got_len = fill_eq_small(&pt, &mut buf);
            assert_eq!(got_len, want.len(), "len={len}");
            assert_eq!(&buf[..got_len], want.as_slice(), "eq mismatch len={len}");
        }
        // 2. `fold_svo_in_place` vs allocating fold across SVO5 (`243 -> 81 -> 27 -> 9 -> 3 -> 1`).
        let init: Vec<F128> = (0..243)
            .map(|_| F128::new(next_u64(&mut seed), next_u64(&mut seed)))
            .collect();
        let mut ref_s = init.clone();
        let mut got_s = init;
        for step in 0..5 {
            let chal = F128::new(next_u64(&mut seed), next_u64(&mut seed));
            ref_s = ref_s
                .as_chunks::<3>()
                .0
                .iter()
                .map(|v| v[0] + chal * (v[0] + v[1]) + (chal.square() + chal) * v[2])
                .collect();
            fold_svo_in_place(&mut got_s, chal);
            assert_eq!(got_s, ref_s, "fold_svo_in_place mismatch step={step}");
        }
        assert_eq!(got_s.len(), 1);
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vbmi",
        target_feature = "gfni",
        target_feature = "vpclmulqdq"
    ))]
    #[test]
    fn pack17_unpacked_bcast_all_7_kernels_match_vpermb() {
        let mut seed = 0x092C_0777_9999_1234u64;
        let mut rf = || F128::new(next_u64(&mut seed), next_u64(&mut seed));
        let blk0: Vec<u64> = (0..BITS * BLOCK_WORDS).map(|_| next_u64(&mut seed)).collect();
        let blk1: Vec<u64> = (0..BITS * BLOCK_WORDS).map(|_| next_u64(&mut seed)).collect();

        // 1. fill_quad45_row_y
        let eq4: Vec<F128> = (0..16).map(|_| rf()).collect();
        let mats4 = gfni_lut::PackedByteMats::<2>::new(&eq4);
        let mut tb_leg = alloc_zeroed_box_tbuf_y();
        let mut tb_bc = gfni_lut::alloc_zeroed_box_tbuf_y_bcast();
        let mut r_leg = alloc_zeroed_box_row_y();
        let mut r_bc = alloc_zeroed_box_row_y();
        for row_y in 0..5 {
            unsafe {
                gfni_lut::transpose_row_y(&blk0, row_y, &mut tb_leg);
                gfni_lut::transpose_row_y_bcast(&blk0, row_y, &mut tb_bc);
            }
            for wi in 0..BLOCK_WORDS {
                unsafe {
                    gfni_lut::fill_quad45_row_y(&mats4, &tb_leg[wi], &mut r_leg);
                    gfni_lut::fill_quad45_row_y_bcast(&mats4, &tb_bc, wi, &mut r_bc);
                }
                for r in 0..4 {
                    for v in 0..40 {
                        assert_eq!(r_bc[r][v].to_array(), r_leg[r][v].to_array(), "quad45 row_y={row_y} wi={wi}");
                    }
                }
            }
        }

        // 2. fill_quad56_row_y
        let eq5: Vec<F128> = (0..32).map(|_| rf()).collect();
        let mats5 = gfni_lut::PackedByteMats::<4>::new(&eq5);
        for row_y in 0..5 {
            unsafe {
                gfni_lut::transpose_row_y(&blk0, row_y, &mut tb_leg);
                gfni_lut::transpose_row_y_bcast(&blk0, row_y, &mut tb_bc);
            }
            for q_sub in 0..4 {
                unsafe {
                    gfni_lut::fill_quad56_row_y(&mats5, &tb_leg[2 * q_sub], &tb_leg[2 * q_sub + 1], &mut r_leg);
                    gfni_lut::fill_quad56_row_y_bcast(&mats5, &tb_bc, q_sub, &mut r_bc);
                }
                for r in 0..4 {
                    for v in 0..40 {
                        assert_eq!(r_bc[r][v].to_array(), r_leg[r][v].to_array(), "quad56 row_y={row_y} q_sub={q_sub}");
                    }
                }
            }
        }

        // 3. fill_quad78_row_y
        let eq7: Vec<F128> = (0..128).map(|_| rf()).collect();
        let mats7 = gfni_lut::PackedByteMats::<16>::new(&eq7);
        for row_y in 0..5 {
            unsafe {
                gfni_lut::fill_quad78_row_y_vpermb(&mats7, &blk0, row_y, &mut r_leg);
                gfni_lut::fill_quad78_row_y_bcast(&mats7, &blk0, row_y, &mut r_bc);
            }
            for r in 0..4 {
                for v in 0..40 {
                    assert_eq!(r_bc[r][v].to_array(), r_leg[r][v].to_array(), "quad78 row_y={row_y}");
                }
            }
        }

        // 4. fill_block67
        let eq6: Vec<F128> = (0..64).map(|_| rf()).collect();
        let mats6 = gfni_lut::PackedByteMats::<8>::new(&eq6);
        let mut o6_leg = alloc_zeroed_vec_f128x8_rows(8);
        let mut o6_bc = alloc_zeroed_vec_f128x8_rows(8);
        unsafe {
            gfni_lut::fill_block67_vpermb(&mats6, &blk0, &mut o6_leg);
            gfni_lut::fill_block67_bcast(&mats6, &blk0, &mut o6_bc);
        }
        for r in 0..8 {
            for v in 0..VEC_ROW {
                assert_eq!(o6_bc[r][v].to_array(), o6_leg[r][v].to_array(), "block67 r={r} v={v}");
            }
        }

        // 5. fill_block8
        let eq8: Vec<F128> = (0..256).map(|_| rf()).collect();
        let mats8 = gfni_lut::PackedByteMats::<32>::new(&eq8);
        let mut o8_leg = alloc_zeroed_vec_f128x8_rows(2);
        let mut o8_bc = alloc_zeroed_vec_f128x8_rows(2);
        unsafe {
            gfni_lut::fill_block8_vpermb(&mats8, &blk0, &mut o8_leg);
            gfni_lut::fill_block8_bcast(&mats8, &blk0, &mut o8_bc);
        }
        for r in 0..2 {
            for v in 0..VEC_ROW {
                assert_eq!(o8_bc[r][v].to_array(), o8_leg[r][v].to_array(), "block8 r={r} v={v}");
            }
        }

        // 6. fill_block9
        let eq9: Vec<F128> = (0..512).map(|_| rf()).collect();
        let mats9 = [
            gfni_lut::PackedByteMats::<32>::new(&eq9[0..256]),
            gfni_lut::PackedByteMats::<32>::new(&eq9[256..512]),
        ];
        let mut o9_leg = alloc_zeroed_box_f128x8_row();
        let mut o9_bc = alloc_zeroed_box_f128x8_row();
        unsafe {
            gfni_lut::fill_block9_vpermb(&mats9, &blk0, &mut o9_leg);
            gfni_lut::fill_block9_bcast(&mats9, &blk0, &mut o9_bc);
        }
        for v in 0..VEC_ROW {
            assert_eq!(o9_bc[v].to_array(), o9_leg[v].to_array(), "block9 v={v}");
        }

        // 7. fill_block10_pair
        let eq10: Vec<F128> = (0..1024).map(|_| rf()).collect();
        let mats10 = [
            gfni_lut::PackedByteMats::<32>::new(&eq10[0..256]),
            gfni_lut::PackedByteMats::<32>::new(&eq10[256..512]),
            gfni_lut::PackedByteMats::<32>::new(&eq10[512..768]),
            gfni_lut::PackedByteMats::<32>::new(&eq10[768..1024]),
        ];
        let mut o10_leg = alloc_zeroed_box_f128x8_row();
        let mut o10_bc = alloc_zeroed_box_f128x8_row();
        unsafe {
            gfni_lut::fill_block10_pair_vpermb(&mats10, &blk0, &blk1, &mut o10_leg);
            gfni_lut::fill_block10_pair_bcast(&mats10, &blk0, &blk1, &mut o10_bc);
        }
        for v in 0..VEC_ROW {
            assert_eq!(o10_bc[v].to_array(), o10_leg[v].to_array(), "block10_pair v={v}");
        }
    }
}
