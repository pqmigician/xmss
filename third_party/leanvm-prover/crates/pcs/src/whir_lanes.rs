//! Level 0's fold rounds, on the weight's terms and the lanes' projections onto them.
//!
//! The weight is never written out over the stack: it stays `b(l, x) = sum_t A(l, t) K_t(x)`, and a round's table
//! is the rows of `A` against the projections `P(l, t) = sum_x lane(l, x) K_t(x)` of the lanes it needs (see the
//! `basis` module of `stack_open`). Round 1 projects the stack and `X` times its even lanes. A later round projects
//! `X F` and fills in missing cross terms from the newly folded lanes.
//!
//! A fold folds `A` and the projections only. Its lanes are written by the next round's table: one pass folds the
//! round's pairs `(F, G)` into `P = G + alpha F + beta X F`, writes them out as the next round's pairs, and projects
//! `X` times each pair's first. Round 1's pairs are the stack's lanes, read in place. The last fold's one lane is
//! written out at the end, and the weight is lifted for it.
//!
//! The stack's absent lanes are zero, so they take no projection, but `A` keeps a row for every lane: a claim's weight
//! may reach past the committed lanes. A lane without a partner folds against zero, its row of `A` against its
//! partner's.
//!
//! For each pair, only terms weighted by one or both rows of `A` contribute. The carried projections
//! cover every term with nonzero weight on its own lane, since interpolation of two zeros is zero.
//! When a term is weighted only by the other lane, project this lane on demand in the same pass that
//! writes its coefficients. The invariant covers point, lane and ring terms, including cancellation.
//!
//! Where the stack's blocks under a lane `X F` repeat, its blocks repeat past their first few words (one more per
//! round, from multiplying by `X`), so a block of `X F` is a repeat when those words are too.

use std::cell::RefCell;
use std::sync::OnceLock;

use primitives::field::{Acc8Raw, Dot8Raw, F64, F64x8, F128, F128x8, Prod8};
use primitives::multilinear::interp;
use primitives::stream::Stream;

use crate::stack_open::{SWEEP, Terms};
use crate::whir::{FoldChallenges, FoldTable, InitialBasis};
use crate::xmul::{exponents8, mul_x_block, multiples, sums8, x_at, x2_at, x3_at};

/// Runtime control for Lazy Base4 / Base8 affine WHIR (`Pairs::Stack2` / `Pairs::Stack4`):
/// - `0`: materialize every round via `Pairs::Stored` (original Base2)
/// - `4` (default): Lazy Base4 (skip round 2's `Pairs::Stored` write, fold 4 base lanes directly in round 3)
/// - `8`: Lazy Base8 (skip round 2 & round 3's `Pairs::Stored` writes, fold 8 base lanes directly in round 4)
#[inline(always)]
fn lazy_base() -> usize {
    static BASE: OnceLock<usize> = OnceLock::new();
    *BASE.get_or_init(|| match std::env::var("LVM6_LAZY_WHIR").as_deref() {
        Ok("0") => 0,
        Ok("8") => 8,
        _ => 4,
    })
}

/// Runtime toggle (`LVM6_PACK12_WHIR=1|0`, default `1`) for Idea 076 Part A:
/// Zero-`x0` algebraic collapse in `Pairs::Stack2`, vectorized `sums8`/`v2`, peeled `q = 0`,
/// and proven-in-bounds `get_unchecked` + `store_into` in `Folded::block`.
#[inline(always)]
fn use_pack12_whir() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| std::env::var_os("LVM6_PACK12_WHIR").is_none_or(|v| v != "0"))
}

/// Runtime toggle (`LVM6_PACK21_WHIR_LANES=1|0`, default `1`) for Idea 098 Component 21C:
/// fused single-pass `dot_table4` (`4x Dot8Raw`, `a0+a1`), 8-wide `Acc8Raw` `fold8`,
/// zero heap `zero: Vec<F128>` allocations, `reduce_lanes_xor`, and boxed `FoldedPlan::Direct`.
#[inline(always)]
fn use_pack21_whir_lanes() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| {
        std::env::var("LVM6_PACK21_WHIR_LANES")
            .ok()
            .is_none_or(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
    })
}

/// Runtime toggle (`LVM6_PACK24_STACK4=1|0`, default `1`) for Idea 102 Part 24C.2:
/// fused single-pass register-resident Zero-`x0` `Stack4` (deletes `48 KiB` `bsc.acc` & `bsc.x2`,
/// runs one `mul_x_block` on `s0`, peeled `q = 0` + `get_unchecked` + `store_into`).
#[inline(always)]
fn use_pack24_stack4() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| std::env::var_os("LVM6_PACK24_STACK4").is_none_or(|v| v != "0"))
}

/// Vectorized `sums8` over one aligned octet `b` given precomputed lane-0 sum `s0`.
/// Returns `[s0, b0+b1, b1+b3, b2+b3, b3+b7, b4+b5, b5+b7, b6+b7]`.
#[inline(always)]
fn sums8_vec(b: &[F64; 8], s0: F64) -> F64x8 {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    {
        use core::arch::x86_64::*;
        // SAFETY: avx512f is enabled at compile time; `b` is 64 readable bytes.
        unsafe {
            let v = _mm512_loadu_si512(b.as_ptr().cast());
            let idx_l = _mm512_setr_epi64(0, 0, 1, 2, 3, 4, 5, 6);
            let idx_r = _mm512_setr_epi64(0, 1, 3, 3, 7, 5, 7, 7);
            let ss = _mm512_xor_si512(
                _mm512_permutexvar_epi64(idx_l, v),
                _mm512_permutexvar_epi64(idx_r, v),
            );
            let ss = _mm512_mask_set1_epi64(ss, 1, s0.0 as i64);
            F64x8::from_m512i(ss)
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
    {
        F64x8::from_array(&[
            s0,
            b[0] + b[1],
            b[1] + b[3],
            b[2] + b[3],
            b[3] + b[7],
            b[4] + b[5],
            b[5] + b[7],
            b[6] + b[7],
        ])
    }
}

/// Fused vectorized `ss0 = sums8(b, s0)` and Zero-`x0` degree-2 vector
/// `v2 = [sx0_0, ss0[0], ss0[1]+ss0[3], ss0[2], ss0[3]+ss0[7], ss0[4], ss0[5]+ss0[7], ss0[6]]`.
/// On AVX-512 this reuses the same two constant index registers (`idx_l`, `idx_r`) for both `ss0` and `v2`.
#[inline(always)]
fn sums8_and_v2_vec(b: &[F64; 8], s0: F64, sx0_0: F64) -> (F64x8, F64x8) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    {
        use core::arch::x86_64::*;
        // SAFETY: avx512f is enabled at compile time; `b` is 64 readable bytes.
        unsafe {
            let v = _mm512_loadu_si512(b.as_ptr().cast());
            let idx_l = _mm512_setr_epi64(0, 0, 1, 2, 3, 4, 5, 6);
            let idx_r = _mm512_setr_epi64(0, 1, 3, 3, 7, 5, 7, 7);
            let ss = _mm512_xor_si512(
                _mm512_permutexvar_epi64(idx_l, v),
                _mm512_permutexvar_epi64(idx_r, v),
            );
            let ss = _mm512_mask_set1_epi64(ss, 1, s0.0 as i64);
            // Lanes 2, 4, 6 of `idx_r` are `[3, 7, 7]`, matching `ss[1]^ss[3]`, `ss[3]^ss[7]`, `ss[5]^ss[7]`.
            let va = _mm512_permutexvar_epi64(idx_l, ss);
            let vb = _mm512_permutexvar_epi64(idx_r, ss);
            let v2 = _mm512_mask_xor_epi64(va, 0x54, va, vb);
            let v2 = _mm512_mask_set1_epi64(v2, 1, sx0_0.0 as i64);
            (F64x8::from_m512i(ss), F64x8::from_m512i(v2))
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
    {
        let ss = [
            s0,
            b[0] + b[1],
            b[1] + b[3],
            b[2] + b[3],
            b[3] + b[7],
            b[4] + b[5],
            b[5] + b[7],
            b[6] + b[7],
        ];
        let v2 = [
            sx0_0,
            ss[0],
            ss[1] + ss[3],
            ss[2],
            ss[3] + ss[7],
            ss[4],
            ss[5] + ss[7],
            ss[6],
        ];
        (F64x8::from_array(&ss), F64x8::from_array(&v2))
    }
}

/// Per-thread reusable scratch for `project_stack`, `write_pairs`, and `project_lazy_pairs`,
/// avoiding per-task heap allocations and zeroing on the single global glibc arena.
#[derive(Default)]
struct LaneScratch {
    x: Vec<F64>,
    pa: Vec<F128>,
    pb: Vec<F128>,
    xf: Vec<F128>,
    limbs: [[Vec<F64>; 2]; 3],
}

/// Dedicated per-thread scratch for `Folded::block` (`Pairs::Stack2` / `Pairs::Stack4`), kept
/// separate from `LANE_SCRATCH` because `Folded::block` is called from inside `LANE_SCRATCH` borrows.
#[derive(Default)]
struct BlockScratch {
    x1: Vec<F64>,
    x2: Vec<F64>,
    acc: Vec<Prod8>,
}

thread_local! {
    static LANE_SCRATCH: RefCell<LaneScratch> = RefCell::new(LaneScratch::default());
    static BLOCK_SCRATCH: RefCell<BlockScratch> = RefCell::new(BlockScratch::default());
}

#[inline(always)]
fn ensure_len<T: Copy + Default>(v: &mut Vec<T>, len: usize) {
    if v.len() < len {
        v.resize(len, T::default());
    }
}

/// The words of a block of a round-`r` lane `X F` that can differ from the block before when the stack's blocks under
/// it repeat: its first `r`. Later rounds skip no blocks.
const HEAD: usize = 8;

/// Coefficients per task where the last lane is written out.
const COLS: usize = 1 << 13;

/// A later round's projection slots per pair: the limbs of `X F`, of its first lane and of its second.
const SLOTS: usize = 6;

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
#[inline]
unsafe fn split_f128_limbs(values: &[F128], lo: &mut [F64], hi: &mut [F64]) {
    use core::arch::x86_64::*;
    debug_assert_eq!(values.len(), lo.len());
    debug_assert_eq!(values.len(), hi.len());
    debug_assert!(values.len().is_multiple_of(8));
    unsafe {
        let idx_lo = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
        let idx_hi = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
        let src = values.as_ptr().cast::<u64>();
        let dlo = lo.as_mut_ptr().cast::<u64>();
        let dhi = hi.as_mut_ptr().cast::<u64>();
        let n = values.len();
        let mut i = 0usize;
        while i < n {
            let a = _mm512_loadu_si512(src.add(2 * i).cast());
            let b = _mm512_loadu_si512(src.add(2 * i + 8).cast());
            let vlo = _mm512_permutex2var_epi64(a, idx_lo, b);
            let vhi = _mm512_permutex2var_epi64(a, idx_hi, b);
            _mm512_storeu_si512(dlo.add(i).cast(), vlo);
            _mm512_storeu_si512(dhi.add(i).cast(), vhi);
            i += 8;
        }
    }
}

/// Inline 4x-unrolled 64-byte ZMM zeroing for `F128` slices.
/// Under `LVM6_PACK21_MASKED_MEM=1` (default), uses branchless AVX-512F masked tail eliminating
/// `vzeroupper; callq memset@PLT`.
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
        // SAFETY: `F128` is `#[repr(C)]` `(u64, u64)` where all-bits-zero is `F128::ZERO`,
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

/// Inline 4x-unrolled 64-byte ZMM copy for equal-length `F128` slices.
/// Under `LVM6_PACK21_MASKED_MEM=1` (default), uses branchless AVX-512F masked tail eliminating
/// `vzeroupper; callq memcpy@PLT`.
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
        // SAFETY: `dst` and `src` are disjoint valid slices of equal length of 16-byte POD
        // `F128` elements, and `avx512f` is enabled at compile time.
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

/// `sum_t a[t] * p[t]`.
fn dot(a: &[F128], p: &[F128]) -> F128 {
    let n = a.len().min(p.len());
    let ((a8, a_r), (p8, p_r)) = (a[..n].as_chunks::<8>(), p[..n].as_chunks::<8>());
    let mut acc = Prod8::ZERO;
    for (ac, pc) in a8.iter().zip(p8) {
        let av = F128x8::from_array(ac);
        if !av.is_all_zero() {
            acc ^= av.mul_unreduced(F128x8::from_array(pc));
        }
    }
    let mut sum = acc.reduce();
    for (&x, &y) in a_r.iter().zip(p_r) {
        if !x.is_zero() {
            sum += x * y;
        }
    }
    sum
}

/// Idea 098 Component 21C: fused single-pass inner products
/// `[dot(a0, g), dot(a0 + a1, f), dot(a0, xf), dot(a1, xf)]` using `4 x Dot8Raw` with reused
/// Karatsuba sums and zero heap allocations for absent `a1` or `g` rows.
fn dot_table4(a0: &[F128], a1: Option<&[F128]>, f: &[F128], g: Option<&[F128]>, xf: &[F128]) -> [F128; 4] {
    let n = f.len();
    assert_eq!(a0.len(), n);
    assert_eq!(xf.len(), n);
    if let Some(a1) = a1 {
        assert_eq!(a1.len(), n);
    }
    if let Some(g) = g {
        assert_eq!(g.len(), n);
    }
    let ((a0_8, a0_r), (f_8, f_r), (xf_8, xf_r)) = (a0.as_chunks::<8>(), f.as_chunks::<8>(), xf.as_chunks::<8>());
    let mut d0 = Dot8Raw::ZERO;
    let mut d1 = Dot8Raw::ZERO;
    let mut d2 = Dot8Raw::ZERO;
    let mut d3 = Dot8Raw::ZERO;
    let mut t0 = F128::ZERO;
    let mut t1 = F128::ZERO;
    let mut t2 = F128::ZERO;
    let mut t3 = F128::ZERO;

    match (a1, g) {
        (Some(a1), Some(g)) => {
            let ((a1_8, a1_r), (g_8, g_r)) = (a1.as_chunks::<8>(), g.as_chunks::<8>());
            for i in 0..a0_8.len() {
                let a0v = F128x8::from_array(&a0_8[i]);
                let a1v = F128x8::from_array(&a1_8[i]);
                let a0_nz = !a0v.is_all_zero();
                let a1_nz = !a1v.is_all_zero();
                if !a0_nz && !a1_nz {
                    continue;
                }
                let fv = F128x8::from_array(&f_8[i]);
                let xfv = F128x8::from_array(&xf_8[i]);
                #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
                {
                    let f_s = fv.karatsuba_sum();
                    let xf_s = xfv.karatsuba_sum();
                    if a0_nz && a1_nz {
                        let gv = F128x8::from_array(&g_8[i]);
                        let a0_s = a0v.karatsuba_sum();
                        let a1_s = a1v.karatsuba_sum();
                        let a01v = a0v + a1v;
                        let a01_s = [
                            primitives::simd::xor(a0_s[0], a1_s[0]),
                            primitives::simd::xor(a0_s[1], a1_s[1]),
                        ];
                        d0.add_mul_presum(a0v, a0_s, gv, gv.karatsuba_sum());
                        d1.add_mul_presum(a01v, a01_s, fv, f_s);
                        d2.add_mul_presum(a0v, a0_s, xfv, xf_s);
                        d3.add_mul_presum(a1v, a1_s, xfv, xf_s);
                    } else if a0_nz {
                        let gv = F128x8::from_array(&g_8[i]);
                        let a0_s = a0v.karatsuba_sum();
                        d0.add_mul_presum(a0v, a0_s, gv, gv.karatsuba_sum());
                        d1.add_mul_presum(a0v, a0_s, fv, f_s);
                        d2.add_mul_presum(a0v, a0_s, xfv, xf_s);
                    } else {
                        let a1_s = a1v.karatsuba_sum();
                        d1.add_mul_presum(a1v, a1_s, fv, f_s);
                        d3.add_mul_presum(a1v, a1_s, xfv, xf_s);
                    }
                }
                #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
                {
                    if a0_nz && a1_nz {
                        let gv = F128x8::from_array(&g_8[i]);
                        d0.add_mul(a0v, gv);
                        d1.add_mul(a0v + a1v, fv);
                        d2.add_mul(a0v, xfv);
                        d3.add_mul(a1v, xfv);
                    } else if a0_nz {
                        let gv = F128x8::from_array(&g_8[i]);
                        d0.add_mul(a0v, gv);
                        d1.add_mul(a0v, fv);
                        d2.add_mul(a0v, xfv);
                    } else {
                        d1.add_mul(a1v, fv);
                        d3.add_mul(a1v, xfv);
                    }
                }
            }
            for i in 0..a0_r.len() {
                let (x0, x1) = (a0_r[i], a1_r[i]);
                let x01 = x0 + x1;
                if !x0.is_zero() {
                    t0 += x0 * g_r[i];
                    t2 += x0 * xf_r[i];
                }
                if !x01.is_zero() {
                    t1 += x01 * f_r[i];
                }
                if !x1.is_zero() {
                    t3 += x1 * xf_r[i];
                }
            }
            [d0.reduce() + t0, d1.reduce() + t1, d2.reduce() + t2, d3.reduce() + t3]
        }
        (Some(a1), None) => {
            let (a1_8, a1_r) = a1.as_chunks::<8>();
            for i in 0..a0_8.len() {
                let a0v = F128x8::from_array(&a0_8[i]);
                let a1v = F128x8::from_array(&a1_8[i]);
                let a0_nz = !a0v.is_all_zero();
                let a1_nz = !a1v.is_all_zero();
                if !a0_nz && !a1_nz {
                    continue;
                }
                let fv = F128x8::from_array(&f_8[i]);
                let xfv = F128x8::from_array(&xf_8[i]);
                #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
                {
                    let f_s = fv.karatsuba_sum();
                    let xf_s = xfv.karatsuba_sum();
                    if a0_nz && a1_nz {
                        let a0_s = a0v.karatsuba_sum();
                        let a1_s = a1v.karatsuba_sum();
                        let a01v = a0v + a1v;
                        let a01_s = [
                            primitives::simd::xor(a0_s[0], a1_s[0]),
                            primitives::simd::xor(a0_s[1], a1_s[1]),
                        ];
                        d1.add_mul_presum(a01v, a01_s, fv, f_s);
                        d2.add_mul_presum(a0v, a0_s, xfv, xf_s);
                        d3.add_mul_presum(a1v, a1_s, xfv, xf_s);
                    } else if a0_nz {
                        let a0_s = a0v.karatsuba_sum();
                        d1.add_mul_presum(a0v, a0_s, fv, f_s);
                        d2.add_mul_presum(a0v, a0_s, xfv, xf_s);
                    } else {
                        let a1_s = a1v.karatsuba_sum();
                        d1.add_mul_presum(a1v, a1_s, fv, f_s);
                        d3.add_mul_presum(a1v, a1_s, xfv, xf_s);
                    }
                }
                #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
                {
                    if a0_nz && a1_nz {
                        d1.add_mul(a0v + a1v, fv);
                        d2.add_mul(a0v, xfv);
                        d3.add_mul(a1v, xfv);
                    } else if a0_nz {
                        d1.add_mul(a0v, fv);
                        d2.add_mul(a0v, xfv);
                    } else {
                        d1.add_mul(a1v, fv);
                        d3.add_mul(a1v, xfv);
                    }
                }
            }
            for i in 0..a0_r.len() {
                let (x0, x1) = (a0_r[i], a1_r[i]);
                let x01 = x0 + x1;
                if !x0.is_zero() {
                    t2 += x0 * xf_r[i];
                }
                if !x01.is_zero() {
                    t1 += x01 * f_r[i];
                }
                if !x1.is_zero() {
                    t3 += x1 * xf_r[i];
                }
            }
            [F128::ZERO, d1.reduce() + t1, d2.reduce() + t2, d3.reduce() + t3]
        }
        (None, Some(g)) => {
            let (g_8, g_r) = g.as_chunks::<8>();
            for i in 0..a0_8.len() {
                let a0v = F128x8::from_array(&a0_8[i]);
                if a0v.is_all_zero() {
                    continue;
                }
                let fv = F128x8::from_array(&f_8[i]);
                let gv = F128x8::from_array(&g_8[i]);
                let xfv = F128x8::from_array(&xf_8[i]);
                #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
                {
                    let a0_s = a0v.karatsuba_sum();
                    d0.add_mul_presum(a0v, a0_s, gv, gv.karatsuba_sum());
                    d1.add_mul_presum(a0v, a0_s, fv, fv.karatsuba_sum());
                    d2.add_mul_presum(a0v, a0_s, xfv, xfv.karatsuba_sum());
                }
                #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
                {
                    d0.add_mul(a0v, gv);
                    d1.add_mul(a0v, fv);
                    d2.add_mul(a0v, xfv);
                }
            }
            for i in 0..a0_r.len() {
                let x0 = a0_r[i];
                if !x0.is_zero() {
                    t0 += x0 * g_r[i];
                    t1 += x0 * f_r[i];
                    t2 += x0 * xf_r[i];
                }
            }
            [d0.reduce() + t0, d1.reduce() + t1, d2.reduce() + t2, F128::ZERO]
        }
        (None, None) => {
            for i in 0..a0_8.len() {
                let a0v = F128x8::from_array(&a0_8[i]);
                if a0v.is_all_zero() {
                    continue;
                }
                let fv = F128x8::from_array(&f_8[i]);
                let xfv = F128x8::from_array(&xf_8[i]);
                #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
                {
                    let a0_s = a0v.karatsuba_sum();
                    d1.add_mul_presum(a0v, a0_s, fv, fv.karatsuba_sum());
                    d2.add_mul_presum(a0v, a0_s, xfv, xfv.karatsuba_sum());
                }
                #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
                {
                    d1.add_mul(a0v, fv);
                    d2.add_mul(a0v, xfv);
                }
            }
            for i in 0..a0_r.len() {
                let x0 = a0_r[i];
                if !x0.is_zero() {
                    t1 += x0 * f_r[i];
                    t2 += x0 * xf_r[i];
                }
            }
            [F128::ZERO, d1.reduce() + t1, d2.reduce() + t2, F128::ZERO]
        }
    }
}

/// Idea 098 Component 21C: 8-wide `Acc8Raw` fold `dst[t] = g[t] + alpha * f[t] + beta * xf[t]`
/// (with `g = None` meaning zero, eliminating heap `zero: Vec<F128>` allocation).
fn fold_row_p8(dst: &mut [F128], f: &[F128], g: Option<&[F128]>, xf: &[F128], alpha: F128, beta: F128) {
    let n = f.len();
    debug_assert_eq!(dst.len(), n);
    debug_assert_eq!(xf.len(), n);
    let alpha_v = F128x8::splat(alpha);
    let beta_v = F128x8::splat(beta);
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
    let (alpha_s, beta_s) = (alpha_v.karatsuba_sum(), beta_v.karatsuba_sum());
    let ((d8, dr), (f8, fr), (xf8, xfr)) = (dst.as_chunks_mut::<8>(), f.as_chunks::<8>(), xf.as_chunks::<8>());
    if let Some(g) = g {
        debug_assert_eq!(g.len(), n);
        let (g8, gr) = g.as_chunks::<8>();
        for i in 0..d8.len() {
            let fv = F128x8::from_array(&f8[i]);
            let xfv = F128x8::from_array(&xf8[i]);
            let gv = F128x8::from_array(&g8[i]);
            #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
            let out = {
                let mut acc = Acc8Raw::from_mul_presum(alpha_v, alpha_s, fv, fv.karatsuba_sum());
                acc.add_mul_presum(beta_v, beta_s, xfv, xfv.karatsuba_sum());
                acc.reduce_lanes_xor(gv)
            };
            #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
            let out = {
                let mut acc = Acc8Raw::from_mul(alpha_v, fv);
                acc.add_mul(beta_v, xfv);
                acc.reduce_lanes_xor(gv)
            };
            out.store_into(&mut d8[i]);
        }
        for i in 0..dr.len() {
            dr[i] = gr[i] + alpha * fr[i] + beta * xfr[i];
        }
    } else {
        for i in 0..d8.len() {
            let fv = F128x8::from_array(&f8[i]);
            let xfv = F128x8::from_array(&xf8[i]);
            #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
            let out = {
                let mut acc = Acc8Raw::from_mul_presum(alpha_v, alpha_s, fv, fv.karatsuba_sum());
                acc.add_mul_presum(beta_v, beta_s, xfv, xfv.karatsuba_sum());
                acc.reduce_lanes()
            };
            #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
            let out = {
                let mut acc = Acc8Raw::from_mul(alpha_v, fv);
                acc.add_mul(beta_v, xfv);
                acc.reduce_lanes()
            };
            out.store_into(&mut d8[i]);
        }
        for i in 0..dr.len() {
            dr[i] = alpha * fr[i] + beta * xfr[i];
        }
    }
}

/// Idea 098 Component 21C: 8-wide fold `dst[t] = a0[t] + alpha * (a0[t] + a1[t])` (`a1 = None` -> zero).
fn fold_row_a8(dst: &mut [F128], a0: &[F128], a1: Option<&[F128]>, alpha: F128) {
    let n = a0.len();
    debug_assert_eq!(dst.len(), n);
    let alpha_v = F128x8::splat(alpha);
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
    let alpha_s = alpha_v.karatsuba_sum();
    let ((d8, dr), (a0_8, a0_r)) = (dst.as_chunks_mut::<8>(), a0.as_chunks::<8>());
    if let Some(a1) = a1 {
        debug_assert_eq!(a1.len(), n);
        let (a1_8, a1_r) = a1.as_chunks::<8>();
        for i in 0..d8.len() {
            let v0 = F128x8::from_array(&a0_8[i]);
            let diff = v0 + F128x8::from_array(&a1_8[i]);
            #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
            let out = Acc8Raw::from_mul_presum(alpha_v, alpha_s, diff, diff.karatsuba_sum()).reduce_lanes_xor(v0);
            #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
            let out = Acc8Raw::from_mul(alpha_v, diff).reduce_lanes_xor(v0);
            out.store_into(&mut d8[i]);
        }
        for i in 0..dr.len() {
            dr[i] = interp(a0_r[i], a1_r[i], alpha);
        }
    } else {
        for i in 0..d8.len() {
            let v0 = F128x8::from_array(&a0_8[i]);
            #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
            let out = Acc8Raw::from_mul_presum(alpha_v, alpha_s, v0, v0.karatsuba_sum()).reduce_lanes_xor(v0);
            #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
            let out = Acc8Raw::from_mul(alpha_v, v0).reduce_lanes_xor(v0);
            out.store_into(&mut d8[i]);
        }
        for i in 0..dr.len() {
            dr[i] = interp(a0_r[i], F128::ZERO, alpha);
        }
    }
}

/// A lane's coefficient `c`, zero past it.
fn outside<T: Copy + Default>(lane: &[T]) -> impl Fn(usize) -> T + '_ {
    |c| lane.get(c).copied().unwrap_or_default()
}

fn make_cx_vecs(c: F128) -> [F128x8; 32] {
    let cx = multiples(c);
    let mut base = exponents8(0).map(|t| cx[t]);
    std::array::from_fn(|t0| {
        base[0] = cx[t0];
        F128x8::from_array(&base)
    })
}

/// Fill `[F128x8; 32]` directly on the heap, avoiding a 4,096 B stack frame and `memcpy` in [`LaneRounds::view`].
fn make_cx_vecs_boxed(c: F128) -> Box<[F128x8; 32]> {
    let cx = multiples(c);
    let mut base = exponents8(0).map(|t| cx[t]);
    // SAFETY: every slot `0..32` is initialized before read.
    let v = unsafe {
        primitives::filled_vec(32, |dst: &mut [F128x8]| {
            for (t0, slot) in dst.iter_mut().enumerate() {
                base[0] = cx[t0];
                *slot = F128x8::from_array(&base);
            }
        })
    };
    v.into_boxed_slice().try_into().ok().expect("len 32")
}

/// Zero-`x0` algebraic collapse tables for `a * (X u) + b * (X^2 u)` in characteristic 2:
/// `c1_m[t0] = [a*A_{t0}, a+b, a*A_1, a+b, a*A_2, a+b, a*A_1, a+b]`
/// `c2_m[t0] = [b*A_{t0}, b*A_{t0}, b*A_1, b*A_1, b*A_2, b*A_2, b*A_1, b*A_1]`
fn make_zero_x0_vecs(a: F128, b: F128) -> ([F128x8; 32], [F128x8; 32]) {
    let m1 = multiples(a);
    let m2 = multiples(b);
    let ab = a + b;
    let c1_m = std::array::from_fn(|t0| {
        F128x8::from_array(&[m1[t0], ab, m1[1], ab, m1[2], ab, m1[1], ab])
    });
    let c2_m = std::array::from_fn(|t0| {
        F128x8::from_array(&[m2[t0], m2[t0], m2[1], m2[1], m2[2], m2[2], m2[1], m2[1]])
    });
    (c1_m, c2_m)
}

/// A round's pairs `(F, G)`.
enum Pairs {
    /// Round 1's: the committed lanes two by two.
    Stack,
    /// Round 2's (Lazy Base4): round 1's folded lanes, unmaterialized from `stack` + `ch1`.
    Stack2 { ch1: FoldChallenges },
    /// Round 3's (Lazy Base8): round 2's folded lanes, unmaterialized from `stack` + `ch1, ch2`.
    Stack4 { ch1: FoldChallenges, ch2: FoldChallenges },
    /// A later round's, `len` coefficients each, a missing `G` zero.
    Stored { f: Vec<F128>, g: Vec<F128>, len: usize },
}

/// Precomputed scalar and `X`-multiplied challenge vectors for direct Base4 (`Pairs::Stack2`) evaluation.
struct Stack2Plan {
    a1: F128,
    b1: F128,
    a2: F128,
    b2: F128,
    c0: F128,
    c1: F128,
    c2: F128,
    a1_v: F128x8,
    a2_v: F128x8,
    c0_v: F128x8,
    c1_v: F128x8,
    b1_x: [F128x8; 32],
    b2_x: [F128x8; 32],
    c2_x: [F128x8; 32],
    /// Zero-`x0` algebraic collapse tables for `c1 * (X s0) + c2 * (X^2 s0)` in characteristic 2:
    /// `c1_m[t0] = [c1*A_{t0}, c1+c2, c1*A_1, c1+c2, c1*A_2, c1+c2, c1*A_1, c1+c2]`
    /// `c2_m[t0] = [c2*A_{t0}, c2*A_{t0}, c2*A_1, c2*A_1, c2*A_2, c2*A_2, c2*A_1, c2*A_1]`
    c1_m: [F128x8; 32],
    c2_m: [F128x8; 32],
}

impl Stack2Plan {
    fn new(ch1: FoldChallenges, ch2: FoldChallenges) -> Self {
        let (a1, b1) = (ch1.alpha, ch1.beta);
        let (a2, b2) = (ch2.alpha, ch2.beta);
        let c0 = a2 * a1;
        let c1 = a2 * b1 + b2 * a1;
        let c2 = b2 * b1;
        let (c1_m, c2_m) = make_zero_x0_vecs(c1, c2);
        Self {
            a1,
            b1,
            a2,
            b2,
            c0,
            c1,
            c2,
            a1_v: F128x8::splat(a1),
            a2_v: F128x8::splat(a2),
            c0_v: F128x8::splat(c0),
            c1_v: F128x8::splat(c1),
            b1_x: make_cx_vecs(b1),
            b2_x: make_cx_vecs(b2),
            c2_x: make_cx_vecs(c2),
            c1_m,
            c2_m,
        }
    }
}

/// Precomputed polynomial coefficients and `X`-scaled vectors for direct Base8 (`Pairs::Stack4`) evaluation.
struct Stack4Plan {
    /// `c[k][d]` is the coefficient of `X^d s_{8i + k}` for `0 <= k < 8`, `0 <= d <= 3`.
    c: [[F128; 4]; 8],
    c_v: [[F128x8; 4]; 8],
    /// Highest-power `X`-multiplied vectors for `k in 0..7`: `k=0` uses `c[0][3]`, `k in {1,2,4}` use `c[k][2]`, `k in {3,5,6}` use `c[k][1]`.
    top_x: [[F128x8; 32]; 7],
    /// Zero-`x0` collapse tables for `k = 0` applied to `x1 = X s0`: `c[0][2]*(X x1) + c[0][3]*(X^2 x1)`.
    k0_c2_m: [F128x8; 32],
    k0_c3_m: [F128x8; 32],
    /// Zero-`x0` collapse tables for `k in [1, 2, 4]` applied directly to `sk`: `c[k][1]*(X sk) + c[k][2]*(X^2 sk)`.
    deg2_c1_m: [[F128x8; 32]; 3],
    deg2_c2_m: [[F128x8; 32]; 3],
}

impl Stack4Plan {
    fn new(ch1: FoldChallenges, ch2: FoldChallenges, ch3: FoldChallenges) -> Self {
        let chs = [ch1, ch2, ch3];
        let mut c = [[F128::ZERO; 4]; 8];
        for (k, row) in c.iter_mut().enumerate() {
            row[0] = F128::ONE;
            let mut deg = 0usize;
            for (r, ch) in chs.iter().enumerate() {
                if (k >> r) & 1 == 0 {
                    let (a, b) = (ch.alpha, ch.beta);
                    for j in (0..=deg).rev() {
                        let v = row[j];
                        row[j + 1] += b * v;
                        row[j] = a * v;
                    }
                    deg += 1;
                }
            }
        }
        let c_v = std::array::from_fn(|k| std::array::from_fn(|d| F128x8::splat(c[k][d])));
        let top_x = std::array::from_fn(|k| {
            let deg = 3 - k.count_ones() as usize;
            make_cx_vecs(c[k][deg])
        });
        let (k0_c2_m, k0_c3_m) = make_zero_x0_vecs(c[0][2], c[0][3]);
        let deg2_ks = [1usize, 2, 4];
        let mut deg2_c1_m = [[F128x8::splat(F128::ZERO); 32]; 3];
        let mut deg2_c2_m = [[F128x8::splat(F128::ZERO); 32]; 3];
        for (idx, &k) in deg2_ks.iter().enumerate() {
            let (m1, m2) = make_zero_x0_vecs(c[k][1], c[k][2]);
            deg2_c1_m[idx] = m1;
            deg2_c2_m[idx] = m2;
        }
        Self { c, c_v, top_x, k0_c2_m, k0_c3_m, deg2_c1_m, deg2_c2_m }
    }
}

enum FoldedPlan {
    Direct(Box<[F128x8; 32]>),
    Stack2(Box<Stack2Plan>),
    Stack4(Box<Stack4Plan>),
}

/// A round's folded lanes `P = G + alpha F + beta X F`, one coefficient longer than its pairs, read anywhere.
struct Folded<'a> {
    pairs: &'a Pairs,
    stack: &'a [F64],
    lane_block: usize,
    n_stack: usize,
    ch: FoldChallenges,
    plan: FoldedPlan,
    pack12_whir: bool,
    pack21_whir: bool,
    pack24_stack4: bool,
}

impl Folded<'_> {
    fn count(&self) -> usize {
        match self.pairs {
            Pairs::Stack => self.n_stack.div_ceil(2),
            Pairs::Stack2 { .. } => self.n_stack.div_ceil(4),
            Pairs::Stack4 { .. } => self.n_stack.div_ceil(8),
            Pairs::Stored { f, len, .. } => f.len() / len,
        }
    }

    fn len(&self) -> usize {
        1 + match self.pairs {
            Pairs::Stack => self.lane_block,
            Pairs::Stack2 { .. } => self.lane_block + 1,
            Pairs::Stack4 { .. } => self.lane_block + 2,
            Pairs::Stored { len, .. } => *len,
        }
    }

    fn stack_lane(&self, l: usize) -> Option<&[F64]> {
        (l < self.n_stack).then(|| &self.stack[l * self.lane_block..(l + 1) * self.lane_block])
    }

    /// `P_i[c]`, zero past the lanes.
    fn at(&self, i: usize, c: usize) -> F128 {
        let FoldChallenges { alpha, beta } = self.ch;
        match (&self.pairs, &self.plan) {
            (Pairs::Stack, _) => self.stack_lane(2 * i).map_or(F128::ZERO, |f| {
                let g = self.stack_lane(2 * i + 1).map_or(F64::ZERO, |g| outside(g)(c));
                F128::from(g) + alpha.mul_base(outside(f)(c)) + beta.mul_base(x_at(f, c))
            }),
            (Pairs::Stack2 { .. }, FoldedPlan::Stack2(p)) => {
                let Some(s0) = self.stack_lane(4 * i) else {
                    return F128::ZERO;
                };
                let mut v = p.c0.mul_base(outside(s0)(c))
                    + p.c1.mul_base(x_at(s0, c))
                    + p.c2.mul_base(x2_at(s0, c));
                if let Some(s1) = self.stack_lane(4 * i + 1) {
                    v += p.a2.mul_base(outside(s1)(c)) + p.b2.mul_base(x_at(s1, c));
                }
                if let Some(s2) = self.stack_lane(4 * i + 2) {
                    v += p.a1.mul_base(outside(s2)(c)) + p.b1.mul_base(x_at(s2, c));
                }
                if let Some(s3) = self.stack_lane(4 * i + 3) {
                    v += F128::from(outside(s3)(c));
                }
                v
            }
            (Pairs::Stack4 { .. }, FoldedPlan::Stack4(p)) => {
                let mut v = F128::ZERO;
                for k in 0..8 {
                    let Some(sk) = self.stack_lane(8 * i + k) else {
                        break;
                    };
                    let deg = 3 - k.count_ones() as usize;
                    let row = &p.c[k];
                    v += row[0].mul_base(outside(sk)(c));
                    if deg >= 1 {
                        v += row[1].mul_base(x_at(sk, c));
                    }
                    if deg >= 2 {
                        v += row[2].mul_base(x2_at(sk, c));
                    }
                    if deg >= 3 {
                        v += row[3].mul_base(x3_at(sk, c));
                    }
                }
                v
            }
            (Pairs::Stored { f, g, len }, _) => match (f.get(i * len..(i + 1) * len), g.get(i * len..(i + 1) * len)) {
                (Some(f), Some(g)) => outside(g)(c) + alpha * outside(f)(c) + beta * x_at(f, c),
                _ => F128::ZERO,
            },
            _ => unreachable!(),
        }
    }

    /// `P_i` over the `out.len()` coefficients from `first`, a power of two that divides `first`, inside the low part.
    ///
    /// `X` multiplies column `c` by `A_t` after summing two coefficients, so a multiple of `X` enters as the sums, the
    /// `A_t` folded into its challenge.
    fn block(&self, i: usize, first: usize, out: &mut [F128]) {
        self.block_with(i, first, out, self.pack12_whir);
    }

    fn block_with(&self, i: usize, first: usize, out: &mut [F128], pack12: bool) {
        let n = out.len();
        let alpha = F128x8::splat(self.ch.alpha);
        let out = out.as_chunks_mut::<8>().0;
        match (&self.pairs, &self.plan) {
            (Pairs::Stack, FoldedPlan::Direct(cx_vecs)) => {
                let f = self.stack_lane(2 * i).expect("a folded lane has its first");
                let (fb, f8) = (&f[first..first + n], f[first..first + n].as_chunks::<8>().0);
                if pack12 {
                    assert!(
                        n >= 8
                            && n.is_power_of_two()
                            && first.is_multiple_of(n)
                            && first + n <= self.lane_block
                            && self.lane_block <= (1usize << 31)
                    );
                    let n8 = out.len();
                    let (s0_0, t0_0) = if first == 0 {
                        (F64::ZERO, 0usize)
                    } else {
                        let t = first.trailing_zeros() as usize;
                        let far = first + (1usize << t) - 1;
                        (outside(f)(first - 1) + outside(f)(far), t)
                    };
                    if let Some(g) = self.stack_lane(2 * i + 1) {
                        let g8 = g[first..first + n].as_chunks::<8>().0;
                        // Peeled q = 0
                        {
                            let sf = sums8_vec(&f8[0], s0_0);
                            let sum = alpha.mul_base_unreduced(F64x8::from_array(&f8[0]))
                                ^ cx_vecs[t0_0].mul_base_unreduced(sf);
                            let gv = F128x8::from(F64x8::from_array(&g8[0]));
                            let out0 = if self.pack21_whir {
                                sum.reduce_lanes_xor(gv)
                            } else {
                                sum.reduce_lanes() + gv
                            };
                            out0.store_into(&mut out[0]);
                        }
                        // Proven-in-bounds q in 1..n8: `t0 = 3 + q.trailing_zeros()`, `8q + 2^t0 - 1 < n`.
                        for q in 1..n8 {
                            let t0 = 3 + q.trailing_zeros() as usize;
                            let prev = 8 * q - 1;
                            let far = 8 * q + (1usize << t0) - 1;
                            // SAFETY: `n` is a power of two >= 8, `1 <= q < n/8`, so `prev < far < n`,
                            // `q < n8 = f8.len() = g8.len() = out.len()`, and `t0 < 32`.
                            unsafe {
                                let s0 = *fb.get_unchecked(prev) + *fb.get_unchecked(far);
                                let fq = f8.get_unchecked(q);
                                let sf = sums8_vec(fq, s0);
                                let sum = alpha.mul_base_unreduced(F64x8::from_array(fq))
                                    ^ cx_vecs.get_unchecked(t0).mul_base_unreduced(sf);
                                let gv = F128x8::from(F64x8::from_array(g8.get_unchecked(q)));
                                let outq = if self.pack21_whir {
                                    sum.reduce_lanes_xor(gv)
                                } else {
                                    sum.reduce_lanes() + gv
                                };
                                outq.store_into(out.get_unchecked_mut(q));
                            }
                        }
                    } else {
                        {
                            let sf = sums8_vec(&f8[0], s0_0);
                            let sum = alpha.mul_base_unreduced(F64x8::from_array(&f8[0]))
                                ^ cx_vecs[t0_0].mul_base_unreduced(sf);
                            sum.reduce_lanes().store_into(&mut out[0]);
                        }
                        for q in 1..n8 {
                            let t0 = 3 + q.trailing_zeros() as usize;
                            let prev = 8 * q - 1;
                            let far = 8 * q + (1usize << t0) - 1;
                            // SAFETY: `n` is a power of two >= 8, `1 <= q < n/8`, so `prev < far < n`,
                            // `q < n8 = f8.len() = out.len()`, and `t0 < 32`.
                            unsafe {
                                let s0 = *fb.get_unchecked(prev) + *fb.get_unchecked(far);
                                let fq = f8.get_unchecked(q);
                                let sf = sums8_vec(fq, s0);
                                let sum = alpha.mul_base_unreduced(F64x8::from_array(fq))
                                    ^ cx_vecs.get_unchecked(t0).mul_base_unreduced(sf);
                                sum.reduce_lanes().store_into(out.get_unchecked_mut(q));
                            }
                        }
                    }
                    return;
                }
                if let Some(g) = self.stack_lane(2 * i + 1) {
                    let g8 = g[first..first + n].as_chunks::<8>().0;
                    for (q, o) in out.iter_mut().enumerate() {
                        let (sf, t0) = sums8(fb, q, first, outside(f));
                        let sum = alpha.mul_base_unreduced(F64x8::from_array(&f8[q]))
                            ^ cx_vecs[t0].mul_base_unreduced(F64x8::from_array(&sf));
                        *o = (sum.reduce_lanes() + F128x8::from(F64x8::from_array(&g8[q]))).to_array();
                    }
                } else {
                    for (q, o) in out.iter_mut().enumerate() {
                        let (sf, t0) = sums8(fb, q, first, outside(f));
                        let sum = alpha.mul_base_unreduced(F64x8::from_array(&f8[q]))
                            ^ cx_vecs[t0].mul_base_unreduced(F64x8::from_array(&sf));
                        *o = sum.reduce_lanes().to_array();
                    }
                }
            }
            (Pairs::Stack2 { .. }, FoldedPlan::Stack2(p)) => {
                let s0 = self.stack_lane(4 * i).expect("a folded lane has its first");
                let s0b = &s0[first..first + n];
                let s0_8 = s0b.as_chunks::<8>().0;
                if pack12 {
                    assert!(
                        n >= 8
                            && n.is_power_of_two()
                            && first.is_multiple_of(n)
                            && first + n <= self.lane_block
                            && self.lane_block <= (1usize << 31)
                    );
                    let n8 = out.len();
                    let (t0_0, s0_0, sx0_0) = if first == 0 {
                        (0usize, F64::ZERO, F64::ZERO)
                    } else {
                        let t = first.trailing_zeros() as usize;
                        let prev = first - 1;
                        let far = first + (1usize << t) - 1;
                        let out0 = outside(s0);
                        let p1 = out0(prev - 1);
                        let p0 = out0(prev);
                        let f1 = out0(far - 1);
                        let f0 = out0(far);
                        (t, p0 + f0, p1 + p0 + f1 + f0)
                    };
                    if let (Some(s1), Some(s2), Some(s3)) = (
                        self.stack_lane(4 * i + 1),
                        self.stack_lane(4 * i + 2),
                        self.stack_lane(4 * i + 3),
                    ) {
                        let (s1b, s2b) = (&s1[first..first + n], &s2[first..first + n]);
                        let (s1_8, s2_8, s3_8) = (
                            s1b.as_chunks::<8>().0,
                            s2b.as_chunks::<8>().0,
                            s3[first..first + n].as_chunks::<8>().0,
                        );
                        // Peeled q = 0
                        {
                            let (s1_0, s2_0) = if first == 0 {
                                (F64::ZERO, F64::ZERO)
                            } else {
                                let far = first + (1usize << t0_0) - 1;
                                (
                                    outside(s1)(first - 1) + outside(s1)(far),
                                    outside(s2)(first - 1) + outside(s2)(far),
                                )
                            };
                            let (v1, v2) = sums8_and_v2_vec(&s0_8[0], s0_0, sx0_0);
                            let ss1 = sums8_vec(&s1_8[0], s1_0);
                            let ss2 = sums8_vec(&s2_8[0], s2_0);
                            let sum = p.c0_v.mul_base_unreduced(F64x8::from_array(&s0_8[0]))
                                ^ p.c1_m[t0_0].mul_base_unreduced(v1)
                                ^ p.c2_m[t0_0].mul_base_unreduced(v2)
                                ^ p.a2_v.mul_base_unreduced(F64x8::from_array(&s1_8[0]))
                                ^ p.b2_x[t0_0].mul_base_unreduced(ss1)
                                ^ p.a1_v.mul_base_unreduced(F64x8::from_array(&s2_8[0]))
                                ^ p.b1_x[t0_0].mul_base_unreduced(ss2);
                            let s3v = F128x8::from(F64x8::from_array(&s3_8[0]));
                            let out0 = if self.pack21_whir {
                                sum.reduce_lanes_xor(s3v)
                            } else {
                                sum.reduce_lanes() + s3v
                            };
                            out0.store_into(&mut out[0]);
                        }
                        // Proven-in-bounds q in 1..n8: Zero-x0, shared (t0, prev, far), zero BLOCK_SCRATCH.
                        for q in 1..n8 {
                            let t0 = 3 + q.trailing_zeros() as usize;
                            let prev = 8 * q - 1;
                            let far = 8 * q + (1usize << t0) - 1;
                            // SAFETY: `n` is a power of two >= 8 and `1 <= q < n/8`, so
                            // `6 <= prev - 1 < prev < far - 1 < far < n`, `q < n8`, and `t0 < 32`.
                            unsafe {
                                let p1 = *s0b.get_unchecked(prev - 1);
                                let p0 = *s0b.get_unchecked(prev);
                                let f1 = *s0b.get_unchecked(far - 1);
                                let f0 = *s0b.get_unchecked(far);
                                let s0q = s0_8.get_unchecked(q);
                                let (v1, v2) = sums8_and_v2_vec(s0q, p0 + f0, p1 + p0 + f1 + f0);
                                let s1_0 = *s1b.get_unchecked(prev) + *s1b.get_unchecked(far);
                                let s1q = s1_8.get_unchecked(q);
                                let ss1 = sums8_vec(s1q, s1_0);
                                let s2_0 = *s2b.get_unchecked(prev) + *s2b.get_unchecked(far);
                                let s2q = s2_8.get_unchecked(q);
                                let ss2 = sums8_vec(s2q, s2_0);
                                let sum = p.c0_v.mul_base_unreduced(F64x8::from_array(s0q))
                                    ^ p.c1_m.get_unchecked(t0).mul_base_unreduced(v1)
                                    ^ p.c2_m.get_unchecked(t0).mul_base_unreduced(v2)
                                    ^ p.a2_v.mul_base_unreduced(F64x8::from_array(s1q))
                                    ^ p.b2_x.get_unchecked(t0).mul_base_unreduced(ss1)
                                    ^ p.a1_v.mul_base_unreduced(F64x8::from_array(s2q))
                                    ^ p.b1_x.get_unchecked(t0).mul_base_unreduced(ss2);
                                let s3v = F128x8::from(F64x8::from_array(s3_8.get_unchecked(q)));
                                let outq = if self.pack21_whir {
                                    sum.reduce_lanes_xor(s3v)
                                } else {
                                    sum.reduce_lanes() + s3v
                                };
                                outq.store_into(out.get_unchecked_mut(q));
                            }
                        }
                    } else {
                        let s1 = self.stack_lane(4 * i + 1);
                        let s2 = self.stack_lane(4 * i + 2);
                        let s3 = self.stack_lane(4 * i + 3);
                        let s1_pair = s1.map(|l| (&l[first..first + n], l[first..first + n].as_chunks::<8>().0));
                        let s2_pair = s2.map(|l| (&l[first..first + n], l[first..first + n].as_chunks::<8>().0));
                        let s3_8 = s3.map(|l| l[first..first + n].as_chunks::<8>().0);
                        // Peeled q = 0
                        {
                            let (v1, v2) = sums8_and_v2_vec(&s0_8[0], s0_0, sx0_0);
                            let mut sum = p.c0_v.mul_base_unreduced(F64x8::from_array(&s0_8[0]))
                                ^ p.c1_m[t0_0].mul_base_unreduced(v1)
                                ^ p.c2_m[t0_0].mul_base_unreduced(v2);
                            if let (Some(l1), Some((_, s1_8))) = (s1, s1_pair) {
                                let s1_0 = if first == 0 {
                                    F64::ZERO
                                } else {
                                    let far = first + (1usize << t0_0) - 1;
                                    outside(l1)(first - 1) + outside(l1)(far)
                                };
                                sum ^= p.a2_v.mul_base_unreduced(F64x8::from_array(&s1_8[0]))
                                    ^ p.b2_x[t0_0].mul_base_unreduced(sums8_vec(&s1_8[0], s1_0));
                            }
                            if let (Some(l2), Some((_, s2_8))) = (s2, s2_pair) {
                                let s2_0 = if first == 0 {
                                    F64::ZERO
                                } else {
                                    let far = first + (1usize << t0_0) - 1;
                                    outside(l2)(first - 1) + outside(l2)(far)
                                };
                                sum ^= p.a1_v.mul_base_unreduced(F64x8::from_array(&s2_8[0]))
                                    ^ p.b1_x[t0_0].mul_base_unreduced(sums8_vec(&s2_8[0], s2_0));
                            }
                            let mut res = sum.reduce_lanes();
                            if let Some(s3_8) = s3_8 {
                                res = res + F128x8::from(F64x8::from_array(&s3_8[0]));
                            }
                            res.store_into(&mut out[0]);
                        }
                        for q in 1..n8 {
                            let t0 = 3 + q.trailing_zeros() as usize;
                            let prev = 8 * q - 1;
                            let far = 8 * q + (1usize << t0) - 1;
                            // SAFETY: `n` is a power of two >= 8 and `1 <= q < n/8`, so
                            // `6 <= prev - 1 < prev < far - 1 < far < n`, `q < n8`, and `t0 < 32`.
                            unsafe {
                                let p1 = *s0b.get_unchecked(prev - 1);
                                let p0 = *s0b.get_unchecked(prev);
                                let f1 = *s0b.get_unchecked(far - 1);
                                let f0 = *s0b.get_unchecked(far);
                                let s0q = s0_8.get_unchecked(q);
                                let (v1, v2) = sums8_and_v2_vec(s0q, p0 + f0, p1 + p0 + f1 + f0);
                                let mut sum = p.c0_v.mul_base_unreduced(F64x8::from_array(s0q))
                                    ^ p.c1_m.get_unchecked(t0).mul_base_unreduced(v1)
                                    ^ p.c2_m.get_unchecked(t0).mul_base_unreduced(v2);
                                if let Some((s1b, s1_8)) = s1_pair {
                                    let s1_0 = *s1b.get_unchecked(prev) + *s1b.get_unchecked(far);
                                    let s1q = s1_8.get_unchecked(q);
                                    sum ^= p.a2_v.mul_base_unreduced(F64x8::from_array(s1q))
                                        ^ p.b2_x.get_unchecked(t0).mul_base_unreduced(sums8_vec(s1q, s1_0));
                                }
                                if let Some((s2b, s2_8)) = s2_pair {
                                    let s2_0 = *s2b.get_unchecked(prev) + *s2b.get_unchecked(far);
                                    let s2q = s2_8.get_unchecked(q);
                                    sum ^= p.a1_v.mul_base_unreduced(F64x8::from_array(s2q))
                                        ^ p.b1_x.get_unchecked(t0).mul_base_unreduced(sums8_vec(s2q, s2_0));
                                }
                                let mut res = sum.reduce_lanes();
                                if let Some(s3_8) = s3_8 {
                                    res = res + F128x8::from(F64x8::from_array(s3_8.get_unchecked(q)));
                                }
                                res.store_into(out.get_unchecked_mut(q));
                            }
                        }
                    }
                    return;
                }
                BLOCK_SCRATCH.with_borrow_mut(|bsc| {
                    ensure_len(&mut bsc.x1, n);
                    let x0 = &mut bsc.x1[..n];
                    mul_x_block(s0b, first, outside(s0), x0);
                    let x0_8 = x0.as_chunks::<8>().0;
                    let x0_out = |c: usize| x_at(s0, c);
                    if let (Some(s1), Some(s2), Some(s3)) = (
                        self.stack_lane(4 * i + 1),
                        self.stack_lane(4 * i + 2),
                        self.stack_lane(4 * i + 3),
                    ) {
                        let (s1b, s2b) = (&s1[first..first + n], &s2[first..first + n]);
                        let (s1_8, s2_8, s3_8) = (
                            s1b.as_chunks::<8>().0,
                            s2b.as_chunks::<8>().0,
                            s3[first..first + n].as_chunks::<8>().0,
                        );
                        for (q, o) in out.iter_mut().enumerate() {
                            let (sx0, t0_x0) = sums8(x0, q, first, x0_out);
                            let (ss1, t0_1) = sums8(s1b, q, first, outside(s1));
                            let (ss2, t0_2) = sums8(s2b, q, first, outside(s2));
                            let sum = p.c0_v.mul_base_unreduced(F64x8::from_array(&s0_8[q]))
                                ^ p.c1_v.mul_base_unreduced(F64x8::from_array(&x0_8[q]))
                                ^ p.c2_x[t0_x0].mul_base_unreduced(F64x8::from_array(&sx0))
                                ^ p.a2_v.mul_base_unreduced(F64x8::from_array(&s1_8[q]))
                                ^ p.b2_x[t0_1].mul_base_unreduced(F64x8::from_array(&ss1))
                                ^ p.a1_v.mul_base_unreduced(F64x8::from_array(&s2_8[q]))
                                ^ p.b1_x[t0_2].mul_base_unreduced(F64x8::from_array(&ss2));
                            *o = (sum.reduce_lanes() + F128x8::from(F64x8::from_array(&s3_8[q]))).to_array();
                        }
                    } else {
                        let s1 = self.stack_lane(4 * i + 1);
                        let s2 = self.stack_lane(4 * i + 2);
                        let s3 = self.stack_lane(4 * i + 3);
                        for (q, o) in out.iter_mut().enumerate() {
                            let (sx0, t0_x0) = sums8(x0, q, first, x0_out);
                            let mut sum = p.c0_v.mul_base_unreduced(F64x8::from_array(&s0_8[q]))
                                ^ p.c1_v.mul_base_unreduced(F64x8::from_array(&x0_8[q]))
                                ^ p.c2_x[t0_x0].mul_base_unreduced(F64x8::from_array(&sx0));
                            if let Some(s1) = s1 {
                                let s1b = &s1[first..first + n];
                                let (ss1, t0_1) = sums8(s1b, q, first, outside(s1));
                                sum ^= p.a2_v.mul_base_unreduced(F64x8::from_array(&s1b.as_chunks::<8>().0[q]))
                                    ^ p.b2_x[t0_1].mul_base_unreduced(F64x8::from_array(&ss1));
                            }
                            if let Some(s2) = s2 {
                                let s2b = &s2[first..first + n];
                                let (ss2, t0_2) = sums8(s2b, q, first, outside(s2));
                                sum ^= p.a1_v.mul_base_unreduced(F64x8::from_array(&s2b.as_chunks::<8>().0[q]))
                                    ^ p.b1_x[t0_2].mul_base_unreduced(F64x8::from_array(&ss2));
                            }
                            let mut res = sum.reduce_lanes();
                            if let Some(s3) = s3 {
                                res = res + F128x8::from(F64x8::from_array(&s3[first..first + n].as_chunks::<8>().0[q]));
                            }
                            *o = res.to_array();
                        }
                    }
                });
            }
            (Pairs::Stack4 { .. }, FoldedPlan::Stack4(p)) => {
                if !self.pack24_stack4 {
                    self.block_stack4_baseline(p, i, first, n, out);
                    return;
                }
                assert!(
                    n >= 8
                        && n.is_power_of_two()
                        && first.is_multiple_of(n)
                        && first + n <= self.lane_block
                        && self.lane_block <= (1usize << 31)
                );
                let n8 = out.len();
                let s0 = self.stack_lane(8 * i).expect("a folded lane has its first");
                let s0b = &s0[first..first + n];
                let s0_8 = s0b.as_chunks::<8>().0;
                BLOCK_SCRATCH.with_borrow_mut(|bsc| {
                    ensure_len(&mut bsc.x1, n);
                    let x1 = &mut bsc.x1[..n];
                    mul_x_block(s0b, first, outside(s0), x1);
                    let x1_8 = x1.as_chunks::<8>().0;
                    let (t0_0, x1_s0_0, x1_sx0_0) = if first == 0 {
                        (0usize, F64::ZERO, F64::ZERO)
                    } else {
                        let t = first.trailing_zeros() as usize;
                        let prev = first - 1;
                        let far = first + (1usize << t) - 1;
                        let p1 = x_at(s0, prev - 1);
                        let p0 = x_at(s0, prev);
                        let f1 = x_at(s0, far - 1);
                        let f0 = x_at(s0, far);
                        (t, p0 + f0, p1 + p0 + f1 + f0)
                    };
                    let deg2_q0 = |sk: &[F64]| -> (F64, F64) {
                        if first == 0 {
                            (F64::ZERO, F64::ZERO)
                        } else {
                            let prev = first - 1;
                            let far = first + (1usize << t0_0) - 1;
                            let o = outside(sk);
                            let (p1, p0, f1, f0) = (o(prev - 1), o(prev), o(far - 1), o(far));
                            (p0 + f0, p1 + p0 + f1 + f0)
                        }
                    };
                    let deg1_q0 = |sk: &[F64]| -> F64 {
                        if first == 0 {
                            F64::ZERO
                        } else {
                            let far = first + (1usize << t0_0) - 1;
                            outside(sk)(first - 1) + outside(sk)(far)
                        }
                    };
                    if let Some(s7) = self.stack_lane(8 * i + 7) {
                        let s1 = self.stack_lane(8 * i + 1).unwrap();
                        let s2 = self.stack_lane(8 * i + 2).unwrap();
                        let s3 = self.stack_lane(8 * i + 3).unwrap();
                        let s4 = self.stack_lane(8 * i + 4).unwrap();
                        let s5 = self.stack_lane(8 * i + 5).unwrap();
                        let s6 = self.stack_lane(8 * i + 6).unwrap();
                        let (s1b, s2b, s3b) = (&s1[first..first + n], &s2[first..first + n], &s3[first..first + n]);
                        let (s4b, s5b, s6b) = (&s4[first..first + n], &s5[first..first + n], &s6[first..first + n]);
                        let (s1_8, s2_8, s3_8) = (
                            s1b.as_chunks::<8>().0,
                            s2b.as_chunks::<8>().0,
                            s3b.as_chunks::<8>().0,
                        );
                        let (s4_8, s5_8, s6_8, s7_8) = (
                            s4b.as_chunks::<8>().0,
                            s5b.as_chunks::<8>().0,
                            s6b.as_chunks::<8>().0,
                            s7[first..first + n].as_chunks::<8>().0,
                        );
                        // Peeled q = 0
                        {
                            let (v1_0, v2_0) = sums8_and_v2_vec(&x1_8[0], x1_s0_0, x1_sx0_0);
                            let (s1_s0, s1_sx0) = deg2_q0(s1);
                            let (v1_1, v2_1) = sums8_and_v2_vec(&s1_8[0], s1_s0, s1_sx0);
                            let (s2_s0, s2_sx0) = deg2_q0(s2);
                            let (v1_2, v2_2) = sums8_and_v2_vec(&s2_8[0], s2_s0, s2_sx0);
                            let (s4_s0, s4_sx0) = deg2_q0(s4);
                            let (v1_4, v2_4) = sums8_and_v2_vec(&s4_8[0], s4_s0, s4_sx0);
                            let ss3 = sums8_vec(&s3_8[0], deg1_q0(s3));
                            let ss5 = sums8_vec(&s5_8[0], deg1_q0(s5));
                            let ss6 = sums8_vec(&s6_8[0], deg1_q0(s6));
                            let sum = p.c_v[0][0].mul_base_unreduced(F64x8::from_array(&s0_8[0]))
                                ^ p.c_v[0][1].mul_base_unreduced(F64x8::from_array(&x1_8[0]))
                                ^ p.k0_c2_m[t0_0].mul_base_unreduced(v1_0)
                                ^ p.k0_c3_m[t0_0].mul_base_unreduced(v2_0)
                                ^ p.c_v[1][0].mul_base_unreduced(F64x8::from_array(&s1_8[0]))
                                ^ p.deg2_c1_m[0][t0_0].mul_base_unreduced(v1_1)
                                ^ p.deg2_c2_m[0][t0_0].mul_base_unreduced(v2_1)
                                ^ p.c_v[2][0].mul_base_unreduced(F64x8::from_array(&s2_8[0]))
                                ^ p.deg2_c1_m[1][t0_0].mul_base_unreduced(v1_2)
                                ^ p.deg2_c2_m[1][t0_0].mul_base_unreduced(v2_2)
                                ^ p.c_v[4][0].mul_base_unreduced(F64x8::from_array(&s4_8[0]))
                                ^ p.deg2_c1_m[2][t0_0].mul_base_unreduced(v1_4)
                                ^ p.deg2_c2_m[2][t0_0].mul_base_unreduced(v2_4)
                                ^ p.c_v[3][0].mul_base_unreduced(F64x8::from_array(&s3_8[0]))
                                ^ p.top_x[3][t0_0].mul_base_unreduced(ss3)
                                ^ p.c_v[5][0].mul_base_unreduced(F64x8::from_array(&s5_8[0]))
                                ^ p.top_x[5][t0_0].mul_base_unreduced(ss5)
                                ^ p.c_v[6][0].mul_base_unreduced(F64x8::from_array(&s6_8[0]))
                                ^ p.top_x[6][t0_0].mul_base_unreduced(ss6);
                            let s7v = F128x8::from(F64x8::from_array(&s7_8[0]));
                            let out0 = if self.pack21_whir {
                                sum.reduce_lanes_xor(s7v)
                            } else {
                                sum.reduce_lanes() + s7v
                            };
                            out0.store_into(&mut out[0]);
                        }
                        for q in 1..n8 {
                            let t0 = 3 + q.trailing_zeros() as usize;
                            let prev = 8 * q - 1;
                            let far = 8 * q + (1usize << t0) - 1;
                            // SAFETY: `n` is a power of two >= 8 and `1 <= q < n/8`, so
                            // `6 <= prev - 1 < prev < far - 1 < far < n`, `q < n8`, and `t0 < 32`.
                            unsafe {
                                let xp1 = *x1.get_unchecked(prev - 1);
                                let xp0 = *x1.get_unchecked(prev);
                                let xf1 = *x1.get_unchecked(far - 1);
                                let xf0 = *x1.get_unchecked(far);
                                let x1q = x1_8.get_unchecked(q);
                                let (v1_0, v2_0) = sums8_and_v2_vec(x1q, xp0 + xf0, xp1 + xp0 + xf1 + xf0);
                                let mut sum = p.c_v[0][0].mul_base_unreduced(F64x8::from_array(s0_8.get_unchecked(q)))
                                    ^ p.c_v[0][1].mul_base_unreduced(F64x8::from_array(x1q))
                                    ^ p.k0_c2_m.get_unchecked(t0).mul_base_unreduced(v1_0)
                                    ^ p.k0_c3_m.get_unchecked(t0).mul_base_unreduced(v2_0);

                                let (p1, p0, f1, f0) = (
                                    *s1b.get_unchecked(prev - 1),
                                    *s1b.get_unchecked(prev),
                                    *s1b.get_unchecked(far - 1),
                                    *s1b.get_unchecked(far),
                                );
                                let s1q = s1_8.get_unchecked(q);
                                let (v1, v2) = sums8_and_v2_vec(s1q, p0 + f0, p1 + p0 + f1 + f0);
                                sum ^= p.c_v[1][0].mul_base_unreduced(F64x8::from_array(s1q))
                                    ^ p.deg2_c1_m[0].get_unchecked(t0).mul_base_unreduced(v1)
                                    ^ p.deg2_c2_m[0].get_unchecked(t0).mul_base_unreduced(v2);

                                let (p1, p0, f1, f0) = (
                                    *s2b.get_unchecked(prev - 1),
                                    *s2b.get_unchecked(prev),
                                    *s2b.get_unchecked(far - 1),
                                    *s2b.get_unchecked(far),
                                );
                                let s2q = s2_8.get_unchecked(q);
                                let (v1, v2) = sums8_and_v2_vec(s2q, p0 + f0, p1 + p0 + f1 + f0);
                                sum ^= p.c_v[2][0].mul_base_unreduced(F64x8::from_array(s2q))
                                    ^ p.deg2_c1_m[1].get_unchecked(t0).mul_base_unreduced(v1)
                                    ^ p.deg2_c2_m[1].get_unchecked(t0).mul_base_unreduced(v2);

                                let (p1, p0, f1, f0) = (
                                    *s4b.get_unchecked(prev - 1),
                                    *s4b.get_unchecked(prev),
                                    *s4b.get_unchecked(far - 1),
                                    *s4b.get_unchecked(far),
                                );
                                let s4q = s4_8.get_unchecked(q);
                                let (v1, v2) = sums8_and_v2_vec(s4q, p0 + f0, p1 + p0 + f1 + f0);
                                sum ^= p.c_v[4][0].mul_base_unreduced(F64x8::from_array(s4q))
                                    ^ p.deg2_c1_m[2].get_unchecked(t0).mul_base_unreduced(v1)
                                    ^ p.deg2_c2_m[2].get_unchecked(t0).mul_base_unreduced(v2);

                                let s3q = s3_8.get_unchecked(q);
                                let ss3 = sums8_vec(s3q, *s3b.get_unchecked(prev) + *s3b.get_unchecked(far));
                                sum ^= p.c_v[3][0].mul_base_unreduced(F64x8::from_array(s3q))
                                    ^ p.top_x[3].get_unchecked(t0).mul_base_unreduced(ss3);

                                let s5q = s5_8.get_unchecked(q);
                                let ss5 = sums8_vec(s5q, *s5b.get_unchecked(prev) + *s5b.get_unchecked(far));
                                sum ^= p.c_v[5][0].mul_base_unreduced(F64x8::from_array(s5q))
                                    ^ p.top_x[5].get_unchecked(t0).mul_base_unreduced(ss5);

                                let s6q = s6_8.get_unchecked(q);
                                let ss6 = sums8_vec(s6q, *s6b.get_unchecked(prev) + *s6b.get_unchecked(far));
                                sum ^= p.c_v[6][0].mul_base_unreduced(F64x8::from_array(s6q))
                                    ^ p.top_x[6].get_unchecked(t0).mul_base_unreduced(ss6);

                                let s7v = F128x8::from(F64x8::from_array(s7_8.get_unchecked(q)));
                                let outq = if self.pack21_whir {
                                    sum.reduce_lanes_xor(s7v)
                                } else {
                                    sum.reduce_lanes() + s7v
                                };
                                outq.store_into(out.get_unchecked_mut(q));
                            }
                        }
                    } else {
                        let deg2_lanes: [(usize, Option<(&[F64], &[F64], &[[F64; 8]])>); 3] =
                            [1usize, 2, 4].map(|k| {
                                (
                                    k,
                                    self.stack_lane(8 * i + k).map(|l| {
                                        let lb = &l[first..first + n];
                                        (l, lb, lb.as_chunks::<8>().0)
                                    }),
                                )
                            });
                        let deg1_lanes: [(usize, Option<(&[F64], &[F64], &[[F64; 8]])>); 3] =
                            [3usize, 5, 6].map(|k| {
                                (
                                    k,
                                    self.stack_lane(8 * i + k).map(|l| {
                                        let lb = &l[first..first + n];
                                        (l, lb, lb.as_chunks::<8>().0)
                                    }),
                                )
                            });
                        {
                            let (v1_0, v2_0) = sums8_and_v2_vec(&x1_8[0], x1_s0_0, x1_sx0_0);
                            let mut sum = p.c_v[0][0].mul_base_unreduced(F64x8::from_array(&s0_8[0]))
                                ^ p.c_v[0][1].mul_base_unreduced(F64x8::from_array(&x1_8[0]))
                                ^ p.k0_c2_m[t0_0].mul_base_unreduced(v1_0)
                                ^ p.k0_c3_m[t0_0].mul_base_unreduced(v2_0);
                            for (idx, &(k, opt)) in deg2_lanes.iter().enumerate() {
                                if let Some((sk, _, sk_8)) = opt {
                                    let (s0k, sx0k) = deg2_q0(sk);
                                    let (v1, v2) = sums8_and_v2_vec(&sk_8[0], s0k, sx0k);
                                    sum ^= p.c_v[k][0].mul_base_unreduced(F64x8::from_array(&sk_8[0]))
                                        ^ p.deg2_c1_m[idx][t0_0].mul_base_unreduced(v1)
                                        ^ p.deg2_c2_m[idx][t0_0].mul_base_unreduced(v2);
                                }
                            }
                            for &(k, opt) in &deg1_lanes {
                                if let Some((sk, _, sk_8)) = opt {
                                    let ssk = sums8_vec(&sk_8[0], deg1_q0(sk));
                                    sum ^= p.c_v[k][0].mul_base_unreduced(F64x8::from_array(&sk_8[0]))
                                        ^ p.top_x[k][t0_0].mul_base_unreduced(ssk);
                                }
                            }
                            sum.reduce_lanes().store_into(&mut out[0]);
                        }
                        for q in 1..n8 {
                            let t0 = 3 + q.trailing_zeros() as usize;
                            let prev = 8 * q - 1;
                            let far = 8 * q + (1usize << t0) - 1;
                            unsafe {
                                let xp1 = *x1.get_unchecked(prev - 1);
                                let xp0 = *x1.get_unchecked(prev);
                                let xf1 = *x1.get_unchecked(far - 1);
                                let xf0 = *x1.get_unchecked(far);
                                let x1q = x1_8.get_unchecked(q);
                                let (v1_0, v2_0) = sums8_and_v2_vec(x1q, xp0 + xf0, xp1 + xp0 + xf1 + xf0);
                                let mut sum = p.c_v[0][0].mul_base_unreduced(F64x8::from_array(s0_8.get_unchecked(q)))
                                    ^ p.c_v[0][1].mul_base_unreduced(F64x8::from_array(x1q))
                                    ^ p.k0_c2_m.get_unchecked(t0).mul_base_unreduced(v1_0)
                                    ^ p.k0_c3_m.get_unchecked(t0).mul_base_unreduced(v2_0);
                                for (idx, &(k, opt)) in deg2_lanes.iter().enumerate() {
                                    if let Some((_, skb, sk_8)) = opt {
                                        let (p1, p0, f1, f0) = (
                                            *skb.get_unchecked(prev - 1),
                                            *skb.get_unchecked(prev),
                                            *skb.get_unchecked(far - 1),
                                            *skb.get_unchecked(far),
                                        );
                                        let skq = sk_8.get_unchecked(q);
                                        let (v1, v2) = sums8_and_v2_vec(skq, p0 + f0, p1 + p0 + f1 + f0);
                                        sum ^= p.c_v[k][0].mul_base_unreduced(F64x8::from_array(skq))
                                            ^ p.deg2_c1_m[idx].get_unchecked(t0).mul_base_unreduced(v1)
                                            ^ p.deg2_c2_m[idx].get_unchecked(t0).mul_base_unreduced(v2);
                                    }
                                }
                                for &(k, opt) in &deg1_lanes {
                                    if let Some((_, skb, sk_8)) = opt {
                                        let skq = sk_8.get_unchecked(q);
                                        let ssk = sums8_vec(skq, *skb.get_unchecked(prev) + *skb.get_unchecked(far));
                                        sum ^= p.c_v[k][0].mul_base_unreduced(F64x8::from_array(skq))
                                            ^ p.top_x[k].get_unchecked(t0).mul_base_unreduced(ssk);
                                    }
                                }
                                sum.reduce_lanes().store_into(out.get_unchecked_mut(q));
                            }
                        }
                    }
                });
            }
            (Pairs::Stored { f, g, len }, FoldedPlan::Direct(cx_vecs)) => {
                let (f, g) = (&f[i * len..(i + 1) * len], &g[i * len..(i + 1) * len]);
                let fb = &f[first..first + n];
                let (f8, g8) = (fb.as_chunks::<8>().0, g[first..first + n].as_chunks::<8>().0);
                for (q, o) in out.iter_mut().enumerate() {
                    let (sf, t0) = sums8(fb, q, first, outside(f));
                    let sum =
                        alpha.mul_unreduced(F128x8::from_array(&f8[q])) ^ cx_vecs[t0].mul_unreduced(F128x8::from_array(&sf));
                    let gv = F128x8::from_array(&g8[q]);
                    if self.pack21_whir {
                        sum.reduce_lanes_xor(gv).store_into(o);
                    } else {
                        (gv + sum.reduce_lanes()).store_into(o);
                    }
                }
            }
            _ => unreachable!(),
        }
    }

    #[cold]
    #[inline(never)]
    fn block_stack4_baseline(&self, p: &Stack4Plan, i: usize, first: usize, n: usize, out: &mut [[F128; 8]]) {
        let n8 = out.len();
        BLOCK_SCRATCH.with_borrow_mut(|bsc| {
            ensure_len(&mut bsc.x1, n);
            ensure_len(&mut bsc.x2, n);
            if bsc.acc.len() < n8 {
                bsc.acc.resize(n8, Prod8::ZERO);
            }
            let acc = &mut bsc.acc[..n8];
            let x1 = &mut bsc.x1[..n];
            let x2 = &mut bsc.x2[..n];

            let s0 = self.stack_lane(8 * i).expect("a folded lane has its first");
            let s0b = &s0[first..first + n];
            mul_x_block(s0b, first, outside(s0), x1);
            mul_x_block(x1, first, |c| x_at(s0, c), x2);
            let (s0_8, x1_8, x2_8) = (s0b.as_chunks::<8>().0, x1.as_chunks::<8>().0, x2.as_chunks::<8>().0);
            let x2_out = |c: usize| x2_at(s0, c);
            for (q, a) in acc.iter_mut().enumerate() {
                let (sx2, t0) = sums8(x2, q, first, x2_out);
                *a = p.c_v[0][0].mul_base_unreduced(F64x8::from_array(&s0_8[q]))
                    ^ p.c_v[0][1].mul_base_unreduced(F64x8::from_array(&x1_8[q]))
                    ^ p.c_v[0][2].mul_base_unreduced(F64x8::from_array(&x2_8[q]))
                    ^ p.top_x[0][t0].mul_base_unreduced(F64x8::from_array(&sx2));
            }

            for k in [1usize, 2, 4] {
                let Some(sk) = self.stack_lane(8 * i + k) else {
                    continue;
                };
                let skb = &sk[first..first + n];
                mul_x_block(skb, first, outside(sk), x1);
                let (sk_8, x1_8) = (skb.as_chunks::<8>().0, x1.as_chunks::<8>().0);
                let x1_out = |c: usize| x_at(sk, c);
                let (c0, c1, tx) = (p.c_v[k][0], p.c_v[k][1], &p.top_x[k]);
                for (q, a) in acc.iter_mut().enumerate() {
                    let (sx1, t0) = sums8(x1, q, first, x1_out);
                    *a ^= c0.mul_base_unreduced(F64x8::from_array(&sk_8[q]))
                        ^ c1.mul_base_unreduced(F64x8::from_array(&x1_8[q]))
                        ^ tx[t0].mul_base_unreduced(F64x8::from_array(&sx1));
                }
            }

            for k in [3usize, 5, 6] {
                let Some(sk) = self.stack_lane(8 * i + k) else {
                    continue;
                };
                let skb = &sk[first..first + n];
                let sk_8 = skb.as_chunks::<8>().0;
                let (c0, tx) = (p.c_v[k][0], &p.top_x[k]);
                for (q, a) in acc.iter_mut().enumerate() {
                    let (ssk, t0) = sums8(skb, q, first, outside(sk));
                    *a ^= c0.mul_base_unreduced(F64x8::from_array(&sk_8[q]))
                        ^ tx[t0].mul_base_unreduced(F64x8::from_array(&ssk));
                }
            }

            if let Some(s7) = self.stack_lane(8 * i + 7) {
                let s7_8 = s7[first..first + n].as_chunks::<8>().0;
                for ((o, a), s7q) in out.iter_mut().zip(acc.iter()).zip(s7_8) {
                    let s7v = F128x8::from(F64x8::from_array(s7q));
                    if self.pack21_whir {
                        a.reduce_lanes_xor(s7v).store_into(o);
                    } else {
                        (a.reduce_lanes() + s7v).store_into(o);
                    }
                }
            } else {
                for (o, a) in out.iter_mut().zip(acc.iter()) {
                    a.reduce_lanes().store_into(o);
                }
            }
        });
    }
}

/// What a round's table leaves for its fold: the projections of `X F` per pair, and the pairs.
struct Pending {
    pxf: Vec<F128>,
    pairs: Pairs,
}

struct CachedColumns {
    first: usize,
    width: usize,
    values: Vec<F128>,
    shifted: bool,
}

pub(crate) struct LaneRounds {
    /// The committed lanes, read until round 2's table (or `finish` after one round), then freed unless `keep_stack`.
    stack: Vec<F64>,
    keep_stack: bool,
    lane_block: usize,
    n_stack: usize,
    pub(crate) terms: Terms,
    n_terms: usize,
    /// The current lanes that carry data: their count and their projections; `A` has a row for every lane.
    n_lanes: usize,
    a: Vec<F128>,
    p: Vec<F128>,
    /// The pairs the last fold folded and its challenges; before round 1, the lanes are the stack's.
    folded: Option<(Pairs, FoldChallenges)>,
    pending: Option<Pending>,
    // Original lanes or their X products. Consumed once in round 1.
    cached: Vec<CachedColumns>,
    /// Rounds whose tables are taken.
    round: usize,
    /// Hoisted lazy WHIR base (`LVM6_LAZY_WHIR`: `0`, `4`, or `8`).
    lazy_mode: usize,
    /// Hoisted per-sweep live-support skip flag (`LVM6_SWEEP_SKIP`: `1` or `0`).
    sweep_skip: bool,
    /// Hoisted Idea 076 Part A Zero-`x0` `Folded::block` flag (`LVM6_PACK12_WHIR`: `1` or `0`).
    pack12_whir: bool,
    /// Hoisted Idea 098 Component 21C flag (`LVM6_PACK21_WHIR_LANES`: `1` or `0`).
    pack21_whir: bool,
    /// Hoisted Idea 102 Part 24C.2 fused `Stack4` flag (`LVM6_PACK24_STACK4`: `1` or `0`).
    pack24_stack4: bool,
}

impl LaneRounds {
    pub(crate) fn new(stack: Vec<F64>, basis: InitialBasis, lane_block: usize, keep_stack: bool) -> Self {
        let InitialBasis { a, n_terms, terms } = basis;
        assert!(lane_block > 0 && stack.len().is_multiple_of(lane_block));
        assert_eq!(lane_block, 1 << terms.lane_vars());
        let n_lanes = stack.len() / lane_block;
        assert!(a.len().is_multiple_of(n_terms) && a.len() >= n_lanes * n_terms);
        Self {
            stack,
            keep_stack,
            lane_block,
            n_stack: n_lanes,
            terms,
            n_terms,
            n_lanes,
            a,
            p: Vec::new(),
            folded: None,
            pending: None,
            cached: Vec::new(),
            round: 0,
            lazy_mode: lazy_base(),
            sweep_skip: Terms::default_sweep_skip(),
            pack12_whir: use_pack12_whir(),
            pack21_whir: use_pack21_whir_lanes(),
            pack24_stack4: use_pack24_stack4(),
        }
    }

    #[cfg(test)]
    fn with_options(mut self, lazy_mode: usize, sweep_skip: bool) -> Self {
        self.lazy_mode = lazy_mode;
        self.sweep_skip = sweep_skip;
        self
    }

    #[cfg(test)]
    fn with_pack12(mut self, pack12_whir: bool) -> Self {
        self.pack12_whir = pack12_whir;
        self
    }

    #[cfg(test)]
    fn with_pack21(mut self, pack21_whir: bool) -> Self {
        self.pack21_whir = pack21_whir;
        self
    }

    fn row<'a>(&self, t: &'a [F128], l: usize) -> Option<&'a [F128]> {
        t.get(l * self.n_terms..(l + 1) * self.n_terms)
    }

    fn view<'a>(&'a self, pairs: &'a Pairs, ch: FoldChallenges) -> Folded<'a> {
        let plan = match pairs {
            Pairs::Stack | Pairs::Stored { .. } => FoldedPlan::Direct(make_cx_vecs_boxed(ch.beta)),
            Pairs::Stack2 { ch1 } => FoldedPlan::Stack2(Box::new(Stack2Plan::new(*ch1, ch))),
            Pairs::Stack4 { ch1, ch2 } => FoldedPlan::Stack4(Box::new(Stack4Plan::new(*ch1, *ch2, ch))),
        };
        Folded {
            pairs,
            stack: &self.stack,
            lane_block: self.lane_block,
            n_stack: self.n_stack,
            ch,
            plan,
            pack12_whir: self.pack12_whir,
            pack21_whir: self.pack21_whir,
            pack24_stack4: self.pack24_stack4,
        }
    }

    pub(crate) fn cache(&mut self, first: usize, width: usize, values: Vec<F128>, shifted: bool) {
        assert_eq!(self.round, 0);
        assert!(first + width <= self.n_terms);
        let count = if shifted { self.n_lanes.div_ceil(2) } else { self.n_lanes };
        assert_eq!(values.len(), width * count);
        self.cached.push(CachedColumns { first, width, values, shifted });
    }

    /// Round 1's projections, each pair's onto the terms `needs` marks for it: every lane's into `p`, and `X F`'s per
    /// pair.
    fn project_stack(&mut self, needs: &[bool]) -> Vec<F128> {
        let (nt, n, lb) = (self.n_terms, self.n_lanes, self.lane_block);
        let (stack, terms) = (&self.stack, &self.terms);
        let low = terms.low_vars();
        // Keep the original and X masks independent. Later rounds retain
        // the ordinary pair-support rules, including cancellation handling.
        let mut masks = [needs.to_vec(), needs.to_vec()];
        for c in &self.cached {
            for pair in masks[c.shifted as usize].chunks_exact_mut(nt) {
                pair[c.first..c.first + c.width].fill(false);
            }
        }
        let sweep_skip = self.sweep_skip;
        let rows = tracing::info_span!("Project", lanes = n + n.div_ceil(2)).in_scope(|| {
            terms.project_rows_sweep(
                n,
                2,
                sweep_skip,
                |l, slot| &masks[slot][l / 2 * nt..][..nt],
                |l, blocks, ctx| {
                    let lane = &stack[l * lb..(l + 1) * lb];
                    let tags = terms.lane_repeats(l, blocks.clone());
                    let mut x_tags = [false; SWEEP];
                    // The block before's first word of `X F`.
                    let mut last = None;
                    LANE_SCRATCH.with_borrow_mut(|sc| {
                        if l % 2 == 0 && (!sweep_skip || ctx.is_slot_live(1)) {
                            ensure_len(&mut sc.x, SWEEP << low);
                        }
                        for start in blocks.clone().step_by(SWEEP) {
                            let sweep = start..(start + SWEEP).min(blocks.end);
                            let words = sweep.start << low..sweep.end << low;
                            if ctx.any_active(0, sweep.start, sweep.end) {
                                ctx.feed(0, start, &lane[words.clone()], terms.lane_repeats(l, sweep.clone()));
                            }
                            if l % 2 != 0 {
                                continue;
                            }
                            if !ctx.any_active(1, sweep.start, sweep.end) {
                                last = None;
                                continue;
                            }
                            for (k, b) in sweep.clone().enumerate() {
                                let (first, out) = (b << low, &mut sc.x[k << low..(k + 1) << low]);
                                mul_x_block(&lane[first..first + out.len()], first, outside(lane), out);
                                x_tags[k] = last == Some(out[0]) && tags.get(b - blocks.start) == Some(&true);
                                last = Some(out[0]);
                            }
                            ctx.feed(1, start, &sc.x[..words.len()], &x_tags[..sweep.len()]);
                        }
                    });
                },
            )
        });
        self.p = rows.chunks_exact(nt).step_by(2).flatten().copied().collect();
        // Lane `2m`'s second slot.
        let mut shifted: Vec<F128> = rows.chunks_exact(nt).skip(1).step_by(4).flatten().copied().collect();
        for c in self.cached.drain(..) {
            let dest = if c.shifted { &mut shifted } else { &mut self.p };
            for (row, src) in dest.chunks_exact_mut(nt).zip(c.values.chunks_exact(c.width)) {
                copy_f128_inline(&mut row[c.first..c.first + c.width], src);
            }
        }
        shifted
    }

    /// A later round's pairs, the last fold's lanes, written out, `X F`'s projection per pair onto the terms `needs`
    /// marks for it, and each lane's onto the terms `fresh` marks for it, as `(index into p, value)`.
    fn write_pairs(&self, folded: &Folded, needs: &[bool], fresh: &[bool]) -> (Pairs, Vec<F128>, Vec<(usize, F128)>) {
        let (nt, lb, terms) = (self.n_terms, self.lane_block, &self.terms);
        let (count, len) = (folded.count(), folded.len());
        let n_pairs = count.div_ceil(2);
        let (low, block) = (terms.low_vars(), 1usize << terms.low_vars());
        // The stack lanes under a pair's `F`, and the words of `X F` a repeat of theirs leaves free.
        let (group, head) = (1usize << (self.round - 1), self.round);
        // SAFETY: the pass writes every low coefficient and the loop after it every high one, before any is read.
        let (mut f, mut g) = unsafe {
            (
                primitives::uninit_vec(n_pairs * len),
                primitives::uninit_vec(n_pairs * len),
            )
        };
        let (fp, gp) = (parallel::SendPtr(f.as_mut_ptr()), parallel::SendPtr(g.as_mut_ptr()));
        let live = |m: usize, slot: usize| match slot {
            0 | 1 => &needs[m * nt..][..nt],
            _ => &fresh[(2 * m + (slot - 2) / 2) * nt..][..nt],
        };
        let use_stream = 2 * n_pairs * len * std::mem::size_of::<F128>() >= (24 << 20);
        let sweep_skip = self.sweep_skip;
        let rows = tracing::info_span!("Project", lanes = n_pairs).in_scope(|| {
            terms.project_rows_sweep(n_pairs, SLOTS, sweep_skip, live, |m, blocks, ctx| {
                let stream = use_stream.then(Stream::new);
                let live_slots = [0, 2, 4].map(|slot| live(m, slot).contains(&true));
                let mut tags = [false; SWEEP];
                let stacked = 2 * m * group..((2 * m + 1) * group).min(self.n_stack);
                let repeats = |b: usize| {
                    head <= HEAD
                        && stacked
                            .clone()
                            .all(|l| terms.lane_repeats(l, b..b + 1).first() == Some(&true))
                };
                // The block before's last `F` coefficient and first words of `X F`.
                let mut last: Option<(F128, [F128; HEAD])> = None;
                LANE_SCRATCH.with_borrow_mut(|sc| {
                    ensure_len(&mut sc.pa, block);
                    ensure_len(&mut sc.pb, block);
                    ensure_len(&mut sc.xf, block);
                    for (need, pair) in live_slots.iter().zip(&mut sc.limbs) {
                        if *need {
                            ensure_len(&mut pair[0], SWEEP << low);
                            ensure_len(&mut pair[1], SWEEP << low);
                        }
                    }
                    let (pa, pb, xf) = (&mut sc.pa[..block], &mut sc.pb[..block], &mut sc.xf[..block]);
                    for start in blocks.clone().step_by(SWEEP) {
                        let sweep = start..(start + SWEEP).min(blocks.end);
                        let s0 = live_slots[0] && ctx.any_active(0, sweep.start, sweep.end);
                        let s2 = live_slots[1] && ctx.any_active(2, sweep.start, sweep.end);
                        let s4 = live_slots[2] && ctx.any_active(4, sweep.start, sweep.end);
                        debug_assert_eq!(
                            ctx.any_active(0, sweep.start, sweep.end),
                            ctx.any_active(1, sweep.start, sweep.end)
                        );
                        debug_assert_eq!(
                            ctx.any_active(2, sweep.start, sweep.end),
                            ctx.any_active(3, sweep.start, sweep.end)
                        );
                        debug_assert_eq!(
                            ctx.any_active(4, sweep.start, sweep.end),
                            ctx.any_active(5, sweep.start, sweep.end)
                        );
                        let sweep_live = [s0, s2, s4];
                        let run_x = !sweep_skip || s0;
                        if !run_x {
                            last = None;
                        }
                        for (k, b) in sweep.clone().enumerate() {
                            let first = b << low;
                            folded.block(2 * m, first, pa);
                            if 2 * m + 1 < count {
                                folded.block(2 * m + 1, first, pb);
                            } else {
                                zero_f128_inline(pb);
                            }
                            // SAFETY: each task owns its blocks of its pair.
                            unsafe {
                                let fd = fp.slice(m * len + first, block);
                                let gd = gp.slice(m * len + first, block);
                                if let Some(ref s) = stream {
                                    s.copy(fd, pa);
                                    s.copy(gd, pb);
                                } else {
                                    copy_f128_inline(fd, pa);
                                    copy_f128_inline(gd, pb);
                                }
                            }
                            if run_x {
                                let outside = |c: usize| match last {
                                    Some((before, _)) if c + 1 == first => before,
                                    _ => folded.at(2 * m, c),
                                };
                                mul_x_block(pa, first, outside, xf);
                                let words: [F128; HEAD] = xf[..HEAD].try_into().expect("a block holds its head");
                                tags[k] = last.is_some_and(|(_, w)| w == words) && repeats(b);
                                last = Some((pa[block - 1], words));
                            }
                            for ((&need, [lo, hi]), values) in sweep_live.iter().zip(&mut sc.limbs).zip([&*xf, &*pa, &*pb]) {
                                if need {
                                    let lo_dst = &mut lo[k << low..(k + 1) << low];
                                    let hi_dst = &mut hi[k << low..(k + 1) << low];
                                    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
                                    unsafe {
                                        split_f128_limbs(values, lo_dst, hi_dst);
                                    }
                                    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
                                    for ((lo, hi), v) in lo_dst.iter_mut().zip(hi_dst).zip(values) {
                                        let [l, h] = v.to_limbs();
                                        (*lo, *hi) = (F64(l), F64(h));
                                    }
                                }
                            }
                        }
                        let words = sweep.len() << low;
                        for (slot, (&need, [lo, hi])) in (0..).step_by(2).zip(sweep_live.iter().zip(&sc.limbs)) {
                            if need {
                                // Only `X F` has repeat tags.
                                let tags = if slot == 0 { &tags[..sweep.len()] } else { &[] };
                                ctx.feed(slot, start, &lo[..words], tags);
                                ctx.feed(slot + 1, start, &hi[..words], tags);
                            }
                        }
                    }
                });
            })
        });
        for m in 0..n_pairs {
            for c in lb..len {
                f[m * len + c] = folded.at(2 * m, c);
                g[m * len + c] = folded.at(2 * m + 1, c);
            }
        }
        // A projection from its limbs' in slots `slot` and `slot + 1` of pair `m`.
        let join = |m: usize, slot: usize, t: usize| {
            rows[(m * SLOTS + slot) * nt + t] + F128::Y * rows[(m * SLOTS + slot + 1) * nt + t]
        };
        let pxf = (0..n_pairs * nt).map(|i| join(i / nt, 0, i % nt)).collect();
        let own = (0..fresh.len())
            .filter(|&i| fresh[i])
            .map(|i| {
                let (l, t) = (i / nt, i % nt);
                (i, join(l / 2, 2 + 2 * (l % 2), t))
            })
            .collect();
        (Pairs::Stored { f, g, len }, pxf, own)
    }

    /// Lazy Base4/Base8 projection pass: projects `X F` (and any `fresh` cross-terms) on the fly
    /// directly from `folded` WITHOUT allocating or writing `Pairs::Stored`, skipping `pb` (`G`)
    /// computation altogether whenever no fresh odd-lane term is live.
    fn project_lazy_pairs(&self, folded: &Folded, needs: &[bool], fresh: &[bool]) -> (Vec<F128>, Vec<(usize, F128)>) {
        let (nt, terms) = (self.n_terms, &self.terms);
        let count = folded.count();
        let n_pairs = count.div_ceil(2);
        let (low, block) = (terms.low_vars(), 1usize << terms.low_vars());
        let (group, head) = (1usize << (self.round - 1), self.round);
        let live = |m: usize, slot: usize| match slot {
            0 | 1 => &needs[m * nt..][..nt],
            _ => &fresh[(2 * m + (slot - 2) / 2) * nt..][..nt],
        };
        let sweep_skip = self.sweep_skip;
        let rows = tracing::info_span!("ProjectLazy", lanes = n_pairs).in_scope(|| {
            terms.project_rows_sweep(n_pairs, SLOTS, sweep_skip, live, |m, blocks, ctx| {
                let live_slots = [0, 2, 4].map(|slot| live(m, slot).contains(&true));
                if !live_slots[0] && !live_slots[1] && !live_slots[2] {
                    return;
                }
                let mut tags = [false; SWEEP];
                let stacked = 2 * m * group..((2 * m + 1) * group).min(self.n_stack);
                let repeats = |b: usize| {
                    head <= HEAD
                        && stacked
                            .clone()
                            .all(|l| terms.lane_repeats(l, b..b + 1).first() == Some(&true))
                };
                let mut last: Option<(F128, [F128; HEAD])> = None;
                LANE_SCRATCH.with_borrow_mut(|sc| {
                    ensure_len(&mut sc.pa, block);
                    ensure_len(&mut sc.pb, block);
                    ensure_len(&mut sc.xf, block);
                    for (need, pair) in live_slots.iter().zip(&mut sc.limbs) {
                        if *need {
                            ensure_len(&mut pair[0], SWEEP << low);
                            ensure_len(&mut pair[1], SWEEP << low);
                        }
                    }
                    let (pa, pb, xf) = (&mut sc.pa[..block], &mut sc.pb[..block], &mut sc.xf[..block]);
                    for start in blocks.clone().step_by(SWEEP) {
                        let sweep = start..(start + SWEEP).min(blocks.end);
                        let s0 = live_slots[0] && ctx.any_active(0, sweep.start, sweep.end);
                        let s2 = live_slots[1] && ctx.any_active(2, sweep.start, sweep.end);
                        let s4 = live_slots[2] && ctx.any_active(4, sweep.start, sweep.end);
                        debug_assert_eq!(
                            ctx.any_active(0, sweep.start, sweep.end),
                            ctx.any_active(1, sweep.start, sweep.end)
                        );
                        debug_assert_eq!(
                            ctx.any_active(2, sweep.start, sweep.end),
                            ctx.any_active(3, sweep.start, sweep.end)
                        );
                        debug_assert_eq!(
                            ctx.any_active(4, sweep.start, sweep.end),
                            ctx.any_active(5, sweep.start, sweep.end)
                        );
                        if !s0 && !s2 && !s4 {
                            last = None;
                            continue;
                        }
                        if !s0 {
                            last = None;
                        }
                        let sweep_live = [s0, s2, s4];
                        for (k, b) in sweep.clone().enumerate() {
                            let first = b << low;
                            if s0 || s2 {
                                folded.block(2 * m, first, pa);
                            }
                            if s4 {
                                if 2 * m + 1 < count {
                                    folded.block(2 * m + 1, first, pb);
                                } else {
                                    zero_f128_inline(pb);
                                }
                            }
                            if s0 {
                                let outside = |c: usize| match last {
                                    Some((before, _)) if c + 1 == first => before,
                                    _ => folded.at(2 * m, c),
                                };
                                mul_x_block(pa, first, outside, xf);
                                let words: [F128; HEAD] = xf[..HEAD].try_into().expect("a block holds its head");
                                tags[k] = last.is_some_and(|(_, w)| w == words) && repeats(b);
                                last = Some((pa[block - 1], words));
                            }
                            for ((&need, [lo, hi]), values) in
                                sweep_live.iter().zip(&mut sc.limbs).zip([&*xf, &*pa, &*pb])
                            {
                                if need {
                                    let lo_dst = &mut lo[k << low..(k + 1) << low];
                                    let hi_dst = &mut hi[k << low..(k + 1) << low];
                                    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
                                    unsafe {
                                        split_f128_limbs(values, lo_dst, hi_dst);
                                    }
                                    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
                                    for ((lo, hi), v) in lo_dst.iter_mut().zip(hi_dst).zip(values) {
                                        let [l, h] = v.to_limbs();
                                        (*lo, *hi) = (F64(l), F64(h));
                                    }
                                }
                            }
                        }
                        let words = sweep.len() << low;
                        for (slot, (&need, [lo, hi])) in (0..).step_by(2).zip(sweep_live.iter().zip(&sc.limbs)) {
                            if need {
                                let tags = if slot == 0 { &tags[..sweep.len()] } else { &[] };
                                ctx.feed(slot, start, &lo[..words], tags);
                                ctx.feed(slot + 1, start, &hi[..words], tags);
                            }
                        }
                    }
                });
            })
        });
        let join = |m: usize, slot: usize, t: usize| {
            rows[(m * SLOTS + slot) * nt + t] + F128::Y * rows[(m * SLOTS + slot + 1) * nt + t]
        };
        let pxf = (0..n_pairs * nt).map(|i| join(i / nt, 0, i % nt)).collect();
        let own = (0..fresh.len())
            .filter(|&i| fresh[i])
            .map(|i| {
                let (l, t) = (i / nt, i % nt);
                (i, join(l / 2, 2 + 2 * (l % 2), t))
            })
            .collect();
        (pxf, own)
    }

    /// The round's table.
    pub(crate) fn table(&mut self) -> FoldTable {
        let (nt, n_pairs) = (self.n_terms, self.n_lanes.div_ceil(2));
        self.round += 1;
        // Each table entry pairs a projection of F, G or X F with one of
        // the two rows of A. This applies to point and lane terms just as
        // it does to ring coordinates. Skip a term when both weights vanish.
        let weighs = |l: usize, t: usize| self.a.get(l * nt + t).is_some_and(|a| !a.is_zero());
        let needs: Vec<bool> = (0..n_pairs * nt)
            .map(|i| {
                let (m, t) = (i / nt, i % nt);
                weighs(2 * m, t) || weighs(2 * m + 1, t)
            })
            .collect();
        let (pairs, pxf) = match self.folded.take() {
            None => (Pairs::Stack, self.project_stack(&needs)),
            Some((pairs, ch)) => {
                // A nonzero folded weight implies at least one nonzero parent
                // weight, so its projection was computed by the previous pair.
                // If only the partner has weight, project this lane directly
                // from the folded coefficients before taking the cross terms.
                let fresh: Vec<bool> = (0..2 * n_pairs * nt)
                    .map(|i| {
                        let (l, t) = (i / nt, i % nt);
                        l < self.n_lanes && needs[l / 2 * nt + t] && !weighs(l, t)
                    })
                    .collect();
                let next_lazy = match (&pairs, self.lazy_mode) {
                    (Pairs::Stack, 4 | 8) => Some(Pairs::Stack2 { ch1: ch }),
                    (Pairs::Stack2 { ch1 }, 8) => Some(Pairs::Stack4 { ch1: *ch1, ch2: ch }),
                    _ => None,
                };
                if let Some(lazy_pairs) = next_lazy {
                    let (pxf, own) = self.project_lazy_pairs(&self.view(&pairs, ch), &needs, &fresh);
                    for (i, value) in own {
                        self.p[i] = value;
                    }
                    (lazy_pairs, pxf)
                } else {
                    let (written, pxf, own) = self.write_pairs(&self.view(&pairs, ch), &needs, &fresh);
                    for (i, value) in own {
                        self.p[i] = value;
                    }
                    // This round read the stack-backed pairs last.
                    if matches!(pairs, Pairs::Stack | Pairs::Stack2 { .. } | Pairs::Stack4 { .. }) && !self.keep_stack {
                        // lvm6 `release-more`: dead for the rest of the process, so to the prover's release hook (its
                        // pages go back to the kernel off the critical path; freed as before without a hook)
                        primitives::release::give(std::mem::take(&mut self.stack));
                    }
                    (written, pxf)
                }
            }
        };

        let mut table = [F128::ZERO; 4];
        if self.pack21_whir {
            for m in 0..n_pairs {
                let f = self.row(&self.p, 2 * m).expect("a pair's first lane is present");
                let g = self.row(&self.p, 2 * m + 1);
                let a0 = self.row(&self.a, 2 * m).expect("a pair's first lane is present");
                let a1 = self.row(&self.a, 2 * m + 1);
                let xf = &pxf[m * nt..][..nt];
                let t = dot_table4(a0, a1, f, g, xf);
                for (s, v) in table.iter_mut().zip(t) {
                    *s += v;
                }
            }
        } else {
            // SAFETY: `F128` is POD and `zero_f128_inline` initializes every entry before read.
            let mut zero: Vec<F128> = unsafe { primitives::uninit_vec(nt) };
            zero_f128_inline(&mut zero);
            for m in 0..n_pairs {
                let f = self.row(&self.p, 2 * m).expect("a pair's first lane is present");
                let g = self.row(&self.p, 2 * m + 1).unwrap_or(&zero);
                let a0 = self.row(&self.a, 2 * m).expect("a pair's first lane is present");
                let a1 = self.row(&self.a, 2 * m + 1).unwrap_or(&zero);
                let xf = &pxf[m * nt..][..nt];
                for (s, v) in table
                    .iter_mut()
                    .zip([dot(a0, g), dot(a0, f) + dot(a1, f), dot(a0, xf), dot(a1, xf)])
                {
                    *s += v;
                }
            }
        }
        self.pending = Some(Pending { pxf, pairs });
        table
    }

    /// The round's fold: `A`'s rows at `alpha`, and the projections of the lanes `P = G + alpha F + beta X F`, which
    /// the next table writes out.
    pub(crate) fn fold(&mut self, ch: &FoldChallenges) {
        let Pending { pxf, pairs } = self.pending.take().expect("a table before its fold");
        let (nt, n_pairs) = (self.n_terms, self.n_lanes.div_ceil(2));
        let FoldChallenges { alpha, beta } = *ch;
        if self.pack21_whir {
            let a_rows = self.a.len() / nt;
            let a_pairs = a_rows.div_ceil(2);
            // SAFETY: `fold_row_a8` writes every entry of `next_a[0..a_pairs * nt]` before read.
            let mut next_a: Vec<F128> = unsafe { primitives::uninit_vec(a_pairs * nt) };
            for m in 0..a_pairs {
                let a0 = &self.a[2 * m * nt..(2 * m + 1) * nt];
                let a1 = self.row(&self.a, 2 * m + 1);
                fold_row_a8(&mut next_a[m * nt..(m + 1) * nt], a0, a1, alpha);
            }
            self.a = next_a;
            // SAFETY: `fold_row_p8` writes every entry of `p[0..n_pairs * nt]` before read.
            let mut p: Vec<F128> = unsafe { primitives::uninit_vec(n_pairs * nt) };
            for (m, xf) in pxf.chunks_exact(nt).enumerate() {
                let f = self.row(&self.p, 2 * m).expect("a pair's first lane is present");
                let g = self.row(&self.p, 2 * m + 1);
                fold_row_p8(&mut p[m * nt..(m + 1) * nt], f, g, xf, alpha, beta);
            }
            self.p = p;
        } else {
            self.a = (0..(self.a.len() / nt).div_ceil(2) * nt)
                .map(|i| {
                    let (m, t) = (i / nt, i % nt);
                    let a1 = self.a.get((2 * m + 1) * nt + t).copied().unwrap_or(F128::ZERO);
                    interp(self.a[2 * m * nt + t], a1, alpha)
                })
                .collect();
            // SAFETY: `F128` is POD and `zero_f128_inline` initializes every entry before read.
            let mut zero: Vec<F128> = unsafe { primitives::uninit_vec(nt) };
            zero_f128_inline(&mut zero);
            let mut p = Vec::with_capacity(n_pairs * nt);
            for (m, xf) in pxf.chunks_exact(nt).enumerate() {
                let f = self.row(&self.p, 2 * m).expect("a pair's first lane is present");
                let g = self.row(&self.p, 2 * m + 1).unwrap_or(&zero);
                p.extend(f.iter().zip(g).zip(xf).map(|((&f, &g), &xf)| g + alpha * f + beta * xf));
            }
            self.p = p;
        }
        self.folded = Some((pairs, *ch));
        self.n_lanes = n_pairs;
    }

    /// The one lane left, low coefficients then high, the weight lifted over its low coefficients, and the committed
    /// lanes if `keep_stack`.
    pub(crate) fn finish(self) -> (Vec<F128>, Vec<F128>, Vec<F64>) {
        assert_eq!(
            (self.n_lanes, self.a.len()),
            (1, self.n_terms),
            "every lane variable is folded"
        );
        let (pairs, ch) = self.folded.as_ref().expect("a fold before the end");
        let folded = self.view(pairs, *ch);
        let (len, lb) = (folded.len(), self.lane_block);
        let lane = tracing::info_span!("Lanes", len).in_scope(|| {
            let cols = COLS.min(lb);
            // SAFETY: the fill writes every element, and reads none.
            unsafe {
                primitives::filled_vec(len, |out: &mut [F128]| {
                    let (low, high) = out.split_at_mut(lb);
                    parallel::chunks_mut(low, cols, |t, out| {
                        folded.block(0, t * cols, out);
                    });
                    for (c, o) in (lb..).zip(high) {
                        *o = folded.at(0, c);
                    }
                })
            }
        });
        let w = tracing::info_span!("Lift").in_scope(|| self.terms.lift(&self.a));
        (lane, w, if self.keep_stack { self.stack } else { Vec::new() })
    }
}

#[cfg(test)]
mod pack_v7_whir_lanes_tests {
    use super::*;

    fn next_u64(s: &mut u64) -> u64 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *s ^ (*s >> 27)
    }

    #[test]
    fn zero_and_copy_f128_inline_match_slice_ops() {
        let mut seed = 0x71C1_0001u64;
        for len in [0usize, 1, 2, 3, 4, 5, 7, 15, 16, 17, 31, 32, 64, 257, 1024] {
            let src: Vec<F128> = (0..len)
                .map(|_| F128::new(next_u64(&mut seed), next_u64(&mut seed)))
                .collect();
            let mut dst = vec![F128::new(0xDEAD_BEEF, 0xCAFE_BABE); len];
            copy_f128_inline(&mut dst, &src);
            assert_eq!(dst, src, "copy mismatch at len={len}");
            zero_f128_inline(&mut dst);
            assert!(dst.iter().all(|&x| x == F128::ZERO), "zero mismatch at len={len}");
        }
    }

    #[test]
    fn sweep_skip_matches_baseline_across_sparse_dense_alternating_single_and_wide() {
        use crate::stack_open::six::{LaneTerm, PointTerm, RingTerm, initial_basis6, low_vars};
        use crate::tensor_algebra::DEGREE_E;

        let ext = |s: &mut u64| F128::new(next_u64(s), next_u64(s));
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;

        struct Case {
            name: &'static str,
            lane_vars: usize,
            n_lanes: usize,
            rounds: usize,
            include_dense: bool,
            include_ring: bool,
            alternating_gap: bool,
            empty_lane: bool,
        }

        let cases = [
            Case {
                name: "sparse_gap_repeats_and_nonzero_ring",
                lane_vars: 17,
                n_lanes: 8,
                rounds: 3,
                include_dense: false,
                include_ring: true,
                alternating_gap: false,
                empty_lane: true,
            },
            Case {
                name: "alternating_gap_cross_terms",
                lane_vars: 17,
                n_lanes: 8,
                rounds: 3,
                include_dense: false,
                include_ring: true,
                alternating_gap: true,
                empty_lane: false,
            },
            Case {
                name: "odd_lanes_zero_pb_and_dense_plus_sparse",
                lane_vars: 17,
                n_lanes: 5,
                rounds: 3,
                include_dense: true,
                include_ring: true,
                alternating_gap: true,
                empty_lane: true,
            },
            Case {
                name: "single_sweep_lane",
                lane_vars: 15,
                n_lanes: 4,
                rounds: 2,
                include_dense: false,
                include_ring: false,
                alternating_gap: false,
                empty_lane: true,
            },
            Case {
                name: "wide_overflow_bitmap_512_blocks",
                lane_vars: 19,
                n_lanes: 2,
                rounds: 1,
                include_dense: false,
                include_ring: true,
                alternating_gap: true,
                empty_lane: false,
            },
        ];

        for case in &cases {
            let lv = low_vars(case.lane_vars);
            let block_len = 1usize << lv;
            let n_blocks = 1usize << (case.lane_vars - lv);
            let lane_len = 1usize << case.lane_vars;
            let n_lanes_pow2 = case.n_lanes.next_power_of_two();
            let log_n = case.lane_vars + n_lanes_pow2.trailing_zeros() as usize;

            let mut stack: Vec<F64> = (0..case.n_lanes * lane_len).map(|_| F64(next_u64(&mut seed))).collect();
            // Inject repeated blocks across sweep boundaries so gap resumption with `repeats[0] == true`
            // is aggressively tested on both stack lanes and `X F` lanes.
            for l in 0..case.n_lanes {
                let base = l * lane_len;
                if n_blocks >= 72 {
                    for b in 8..=33 {
                        stack.copy_within(base + 7 * block_len..base + 8 * block_len, base + b * block_len);
                    }
                    for b in 41..=66 {
                        stack.copy_within(base + 40 * block_len..base + 41 * block_len, base + b * block_len);
                    }
                } else if n_blocks >= 8 {
                    for b in 4..=6 {
                        stack.copy_within(base + 3 * block_len..base + 4 * block_len, base + b * block_len);
                    }
                }
            }

            let mut points = Vec::new();
            if case.include_dense {
                let ood_pt: Vec<F128> = (0..log_n).map(|_| ext(&mut seed)).collect();
                points.push(PointTerm { offset: 0, point: ood_pt, lambda: ext(&mut seed) });
            }
            // Sub-lane point claim supported on a single 16-block slice (half of sweep 0 or sweep 2).
            if n_blocks >= 80 {
                let sub_pt: Vec<F128> = (0..14).map(|_| ext(&mut seed)).collect();
                points.push(PointTerm {
                    offset: (1 * lane_len) + (64 * block_len),
                    point: sub_pt,
                    lambda: ext(&mut seed),
                });
            }

            let low_a: Vec<F128> = (0..block_len).map(|_| ext(&mut seed)).collect();
            let low_b: Vec<F128> = (0..block_len).map(|_| ext(&mut seed)).collect();
            let mut lane_terms = Vec::new();
            for l in 0..case.n_lanes {
                if case.empty_lane && l == case.n_lanes - 1 {
                    // Empty-support claim (all-zero gamma) on the last lane.
                    lane_terms.push(LaneTerm {
                        lane: l,
                        low: low_a.clone(),
                        gamma: vec![F128::ZERO; n_blocks],
                        lambda: ext(&mut seed),
                    });
                    continue;
                }
                let mut gamma = vec![F128::ZERO; n_blocks];
                if case.alternating_gap {
                    let n_sweeps = n_blocks.div_ceil(SWEEP);
                    for s in 0..n_sweeps {
                        // Even lanes active on sweeps 0, 2, 15; odd lanes active on sweeps 1, 3, 7.
                        let active = if n_sweeps > 4 {
                            (l % 2 == 0 && (s == 0 || s == 15)) || (l % 2 == 1 && (s == 2 || s == 7))
                        } else {
                            (s % 2) == (l % 2)
                        };
                        if active {
                            let lo = s * SWEEP;
                            let hi = (lo + 8).min(n_blocks);
                            for h in lo..hi {
                                gamma[h] = ext(&mut seed);
                            }
                        }
                    }
                } else {
                    // Sparse gap: active [0..8) and [64..72), dead on sweep 1 [32..64) and sweep 3 [96..128).
                    for h in 0..8usize.min(n_blocks) {
                        gamma[h] = ext(&mut seed);
                    }
                    if n_blocks >= 72 && l % 2 == 0 {
                        for h in 64..72 {
                            gamma[h] = ext(&mut seed);
                        }
                    }
                }
                lane_terms.push(LaneTerm {
                    lane: l,
                    low: if l % 2 == 0 { low_a.clone() } else { low_b.clone() },
                    gamma,
                    lambda: ext(&mut seed),
                });
            }

            let mut rings = Vec::new();
            if case.include_ring && n_blocks >= 80 {
                // Nonzero-offset ring covering blocks [64..80) on lane 0 (and overflow blocks [384..400) if wide).
                let r_off = if n_blocks >= 512 { 384 * block_len } else { 64 * block_len };
                let r_pt: Vec<F128> = (0..14).map(|_| ext(&mut seed)).collect();
                let r_w: [F128; DEGREE_E] = std::array::from_fn(|_| ext(&mut seed));
                rings.push(RingTerm { offset: r_off, point: r_pt, weights: r_w, lane_weights: None });
            }

            let chs: Vec<FoldChallenges> = (0..case.rounds)
                .map(|_| FoldChallenges { alpha: ext(&mut seed), beta: ext(&mut seed) })
                .collect();

            let run_full = |lazy_mode: usize, sweep_skip: bool| {
                let basis = initial_basis6(&stack, log_n, case.lane_vars, &points, &lane_terms, &rings);
                let mut lr = LaneRounds::new(stack.clone(), basis, lane_len, false).with_options(lazy_mode, sweep_skip);
                let mut tables = Vec::with_capacity(case.rounds);
                for ch in &chs {
                    tables.push(lr.table());
                    lr.fold(ch);
                }
                let (lane, w, _) = lr.finish();
                (tables, lane, w)
            };

            let modes: &[usize] = if case.rounds >= 3 { &[0, 4, 8] } else if case.rounds == 2 { &[0, 4] } else { &[0] };
            let (ref_tables, ref_lane, ref_w) = run_full(0, false);
            for &lazy_mode in modes {
                let (base_t, base_l, base_w) = run_full(lazy_mode, false);
                let (skip_t, skip_l, skip_w) = run_full(lazy_mode, true);
                assert_eq!(base_t, ref_tables, "case={} lazy={lazy_mode} base tables mismatch", case.name);
                assert_eq!(skip_t, base_t, "case={} lazy={lazy_mode} skip tables mismatch", case.name);
                assert_eq!(skip_l, base_l, "case={} lazy={lazy_mode} skip lane mismatch", case.name);
                assert_eq!(skip_w, base_w, "case={} lazy={lazy_mode} skip lift mismatch", case.name);
                assert_eq!(skip_l, ref_lane, "case={} lazy={lazy_mode} skip vs base0 lane mismatch", case.name);
                assert_eq!(skip_w, ref_w, "case={} lazy={lazy_mode} skip vs base0 lift mismatch", case.name);
            }
        }
    }

    #[test]
    fn sweep_skip_matches_baseline_with_cached_ood_and_ring_reuse() {
        use crate::stack_open::six::{LaneTerm, PointTerm, RingTerm, initial_basis6, low_vars};
        use crate::tensor_algebra::DEGREE_E;
        use primitives::multilinear::eq_table;

        let ext = |s: &mut u64| F128::new(next_u64(s), next_u64(s));
        let mut seed = 0x243F_6A88_85A3_08D3u64;

        // Model real M=22 P17_EVERY structure on 8 lanes (lane_vars=17, 128 blocks = 4 sweeps/lane):
        // - Full-stack OOD point cached on slot 0 in Round 1
        // - Ring on lanes 0..4 cached on both slots 0 and 1 in Round 1
        // - Sparse sub-lane claims on lanes 4..7 (each touching only 1 or 2 sweeps out of 4)
        let lane_vars = 17usize;
        let lv = low_vars(lane_vars);
        let block_len = 1usize << lv;
        let n_blocks = 1usize << (lane_vars - lv);
        let lane_len = 1usize << lane_vars;
        let n_lanes = 8usize;
        let log_n = lane_vars + 3;

        let mut stack: Vec<F64> = (0..n_lanes * lane_len).map(|_| F64(next_u64(&mut seed))).collect();
        // Repeat blocks across sweep boundaries on lanes 4..7.
        for l in 4..n_lanes {
            let base = l * lane_len;
            for b in 30..=65 {
                stack.copy_within(base + 29 * block_len..base + 30 * block_len, base + b * block_len);
            }
        }

        let ood_pt: Vec<F128> = (0..log_n).map(|_| ext(&mut seed)).collect();
        let ood_eq_low = eq_table(&ood_pt[..lane_vars]);
        let ood_lanes: Vec<F128> = (0..n_lanes)
            .map(|l| {
                stack[l * lane_len..(l + 1) * lane_len]
                    .iter()
                    .zip(&ood_eq_low)
                    .fold(F128::ZERO, |acc, (&w, &e)| acc + e * F128::from(w))
            })
            .collect();

        // Ring on [0, 2^19) (lanes 0..4).
        let ring_pt: Vec<F128> = (0..lane_vars + 2).map(|_| ext(&mut seed)).collect();
        let ring_w: [F128; DEGREE_E] = std::array::from_fn(|_| ext(&mut seed));

        // Sparse sub-lane claims mimicking SP tail (sweep 0), X (sweep 1), STREAM (sweeps 2..3), com piece (sweep 2).
        let low_sp: Vec<F128> = (0..block_len).map(|_| ext(&mut seed)).collect();
        let low_com: Vec<F128> = (0..block_len).map(|_| ext(&mut seed)).collect();
        let make_gamma = |lo: usize, hi: usize, s: &mut u64| {
            let mut g = vec![F128::ZERO; n_blocks];
            for v in &mut g[lo..hi] {
                *v = ext(s);
            }
            g
        };
        let lane_terms = vec![
            LaneTerm { lane: 4, low: low_sp.clone(), gamma: make_gamma(0, 32, &mut seed), lambda: ext(&mut seed) },
            LaneTerm { lane: 5, low: low_sp, gamma: make_gamma(32, 49, &mut seed), lambda: ext(&mut seed) },
            LaneTerm { lane: 6, low: low_com.clone(), gamma: make_gamma(64, 128, &mut seed), lambda: ext(&mut seed) },
            LaneTerm { lane: 7, low: low_com, gamma: make_gamma(64, 96, &mut seed), lambda: ext(&mut seed) },
        ];
        let points = vec![PointTerm { offset: 0, point: ood_pt.clone(), lambda: ext(&mut seed) }];
        let rings = vec![RingTerm { offset: 0, point: ring_pt.clone(), weights: ring_w, lane_weights: None }];

        // Supply exact cached `ood_lanes` via `cache(ood_col, 1, ood_lanes, false)` and verify `sweep_skip=true`
        // matches `sweep_skip=false` bit-for-bit across all 3 rounds and lazy_mode in {0, 4, 8}.
        let chs: Vec<FoldChallenges> = (0..3)
            .map(|_| FoldChallenges { alpha: ext(&mut seed), beta: ext(&mut seed) })
            .collect();

        let run = |lazy_mode: usize, sweep_skip: bool| {
            let basis = initial_basis6(&stack, log_n, lane_vars, &points, &lane_terms, &rings);
            let ood_col = basis.terms.point_column(&ood_pt);
            let mut lr = LaneRounds::new(stack.clone(), basis, lane_len, false).with_options(lazy_mode, sweep_skip);
            lr.cache(ood_col, 1, ood_lanes.clone(), false);
            let mut tables = Vec::with_capacity(3);
            for ch in &chs {
                tables.push(lr.table());
                lr.fold(ch);
            }
            let (lane, w, _) = lr.finish();
            (tables, lane, w)
        };

        let (ref_t, ref_l, ref_w) = run(0, false);
        for &lazy_mode in &[0usize, 4, 8] {
            let (bt, bl, bw) = run(lazy_mode, false);
            let (st, sl, sw) = run(lazy_mode, true);
            assert_eq!(bt, ref_t, "lazy={lazy_mode} base vs ref tables");
            assert_eq!(st, bt, "lazy={lazy_mode} skip vs base tables");
            assert_eq!(sl, bl, "lazy={lazy_mode} skip vs base lane");
            assert_eq!(sw, bw, "lazy={lazy_mode} skip vs base lift");
            assert_eq!(sl, ref_l, "lazy={lazy_mode} skip vs ref lane");
            assert_eq!(sw, ref_w, "lazy={lazy_mode} skip vs ref lift");
        }
    }

    #[test]
    fn pack12_zero_x0_stack2_matches_baseline() {
        let ext = |s: &mut u64| F128::new(next_u64(s), next_u64(s));
        let mut seed = 0x76A0_1212_CAFE_BABEu64;
        // Exercise full 4-lane groups and all partial tails (1, 2, 3 lanes) across lane lengths 64..=512,
        // block sizes 8..=64, and every aligned offset (including first = 0 and boundary first = len - n).
        for &n_stack in &[1usize, 2, 3, 4, 5, 6, 7, 8] {
            for &lane_block in &[64usize, 128, 256, 512] {
                let stack: Vec<F64> = (0..n_stack * lane_block).map(|_| F64(next_u64(&mut seed))).collect();
                let ch1 = FoldChallenges { alpha: ext(&mut seed), beta: ext(&mut seed) };
                let ch2 = FoldChallenges { alpha: ext(&mut seed), beta: ext(&mut seed) };

                // 1. Pairs::Stack (Round 1)
                let p_stack = Pairs::Stack;
                let f_stack = Folded {
                    pairs: &p_stack,
                    stack: &stack,
                    lane_block,
                    n_stack,
                    ch: ch1,
                    plan: FoldedPlan::Direct(make_cx_vecs_boxed(ch1.beta)),
                    pack12_whir: true,
                    pack21_whir: true,
                };
                for i in 0..f_stack.count() {
                    for &blk in &[8usize, 16, 32, 64] {
                        for first in (0..lane_block).step_by(blk) {
                            let mut fast = vec![F128::ZERO; blk];
                            let mut base = vec![F128::ZERO; blk];
                            f_stack.block_with(i, first, &mut fast, true);
                            f_stack.block_with(i, first, &mut base, false);
                            assert_eq!(fast, base, "Stack mismatch n_stack={n_stack} lb={lane_block} i={i} first={first} blk={blk}");
                            for j in 0..blk {
                                assert_eq!(
                                    fast[j],
                                    f_stack.at(i, first + j),
                                    "Stack vs at mismatch n_stack={n_stack} lb={lane_block} i={i} col={}",
                                    first + j
                                );
                            }
                        }
                    }
                }

                // 2. Pairs::Stack2 (Round 2 Lazy Base4)
                let p_stack2 = Pairs::Stack2 { ch1 };
                let f_stack2 = Folded {
                    pairs: &p_stack2,
                    stack: &stack,
                    lane_block,
                    n_stack,
                    ch: ch2,
                    plan: FoldedPlan::Stack2(Box::new(Stack2Plan::new(ch1, ch2))),
                    pack12_whir: true,
                    pack21_whir: true,
                };
                for i in 0..f_stack2.count() {
                    for &blk in &[8usize, 16, 32, 64] {
                        for first in (0..lane_block).step_by(blk) {
                            let mut fast = vec![F128::ZERO; blk];
                            let mut base = vec![F128::ZERO; blk];
                            f_stack2.block_with(i, first, &mut fast, true);
                            f_stack2.block_with(i, first, &mut base, false);
                            assert_eq!(fast, base, "Stack2 mismatch n_stack={n_stack} lb={lane_block} i={i} first={first} blk={blk}");
                            for j in 0..blk {
                                assert_eq!(
                                    fast[j],
                                    f_stack2.at(i, first + j),
                                    "Stack2 vs at mismatch n_stack={n_stack} lb={lane_block} i={i} col={}",
                                    first + j
                                );
                            }
                        }
                    }
                }
            }
        }

        // 3. Full multi-round LaneRounds end-to-end equivalence: pack12=true vs pack12=false (lazy_mode=4).
        use crate::stack_open::six::{PointTerm, initial_basis6};
        let lane_vars = 12usize;
        let lane_len = 1usize << lane_vars;
        let n_lanes = 6usize; // exercises both full 4-lane group and partial 2-lane tail
        let log_n = lane_vars + 3;
        let stack: Vec<F64> = (0..n_lanes * lane_len).map(|_| F64(next_u64(&mut seed))).collect();
        let pt: Vec<F128> = (0..log_n).map(|_| ext(&mut seed)).collect();
        let points = vec![PointTerm { offset: 0, point: pt, lambda: ext(&mut seed) }];
        let chs: Vec<FoldChallenges> = (0..3)
            .map(|_| FoldChallenges { alpha: ext(&mut seed), beta: ext(&mut seed) })
            .collect();
        let run = |pack12: bool| {
            let basis = initial_basis6(&stack, log_n, lane_vars, &points, &[], &[]);
            let mut lr = LaneRounds::new(stack.clone(), basis, lane_len, false)
                .with_options(4, true)
                .with_pack12(pack12);
            let mut tables = Vec::new();
            for ch in &chs {
                tables.push(lr.table());
                lr.fold(ch);
            }
            let (lane, w, _) = lr.finish();
            (tables, lane, w)
        };
        let (bt, bl, bw) = run(false);
        let (ft, fl, fw) = run(true);
        assert_eq!(ft, bt, "end-to-end LaneRounds tables mismatch");
        assert_eq!(fl, bl, "end-to-end LaneRounds final lane mismatch");
        assert_eq!(fw, bw, "end-to-end LaneRounds final weight mismatch");
    }

    #[test]
    fn pack21_whir_lanes_dot_table4_fold8_and_end_to_end_match_baseline() {
        let ext = |s: &mut u64| F128::new(next_u64(s), next_u64(s));
        let mut seed = 0x098C_2121_ABCD_EF01u64;

        // 1. Test `dot_table4`, `fold_row_p8`, and `fold_row_a8` across nt = 1..=33 (even, odd, sparse chunks).
        for nt in 1..=33usize {
            let zero = vec![F128::ZERO; nt];
            let mk = |seed: &mut u64, sparse: bool| -> Vec<F128> {
                (0..nt)
                    .map(|i| {
                        if sparse && ((i / 8) % 2 == 1) {
                            F128::ZERO
                        } else {
                            ext(seed)
                        }
                    })
                    .collect()
            };
            for &sparse in &[false, true] {
                let a0 = mk(&mut seed, sparse);
                let a1 = mk(&mut seed, sparse);
                let f = mk(&mut seed, false);
                let g = mk(&mut seed, false);
                let xf = mk(&mut seed, false);
                let alpha = ext(&mut seed);
                let beta = ext(&mut seed);

                for (a1_opt, g_opt) in [
                    (Some(&a1[..]), Some(&g[..])),
                    (Some(&a1[..]), None),
                    (None, Some(&g[..])),
                    (None, None),
                ] {
                    let a1_ref = a1_opt.unwrap_or(&zero);
                    let g_ref = g_opt.unwrap_or(&zero);
                    let want = [
                        dot(&a0, g_ref),
                        dot(&a0, &f) + dot(a1_ref, &f),
                        dot(&a0, &xf),
                        dot(a1_ref, &xf),
                    ];
                    let got = dot_table4(&a0, a1_opt, &f, g_opt, &xf);
                    assert_eq!(got, want, "dot_table4 mismatch nt={nt} sparse={sparse}");
                }

                for g_opt in [Some(&g[..]), None] {
                    let g_ref = g_opt.unwrap_or(&zero);
                    let want: Vec<F128> = (0..nt).map(|t| g_ref[t] + alpha * f[t] + beta * xf[t]).collect();
                    let mut got = vec![F128::new(0xDEAD, 0xBEEF); nt];
                    fold_row_p8(&mut got, &f, g_opt, &xf, alpha, beta);
                    assert_eq!(got, want, "fold_row_p8 mismatch nt={nt} has_g={}", g_opt.is_some());
                }

                for a1_opt in [Some(&a1[..]), None] {
                    let a1_ref = a1_opt.unwrap_or(&zero);
                    let want: Vec<F128> = (0..nt).map(|t| interp(a0[t], a1_ref[t], alpha)).collect();
                    let mut got = vec![F128::new(0xCAFE, 0xBABE); nt];
                    fold_row_a8(&mut got, &a0, a1_opt, alpha);
                    assert_eq!(got, want, "fold_row_a8 mismatch nt={nt} has_a1={}", a1_opt.is_some());
                }
            }
        }

        // 2. Full multi-round LaneRounds end-to-end equivalence across lazy modes 0, 4, 8 and odd/even lanes.
        use crate::stack_open::six::{PointTerm, initial_basis6};
        for &(n_lanes, lazy_mode) in &[(5usize, 0usize), (6, 4), (7, 8), (8, 4)] {
            let lane_vars = 12usize;
            let lane_len = 1usize << lane_vars;
            let log_n = lane_vars + n_lanes.next_power_of_two().trailing_zeros() as usize;
            let stack: Vec<F64> = (0..n_lanes * lane_len).map(|_| F64(next_u64(&mut seed))).collect();
            let pt: Vec<F128> = (0..log_n).map(|_| ext(&mut seed)).collect();
            let points = vec![PointTerm { offset: 0, point: pt, lambda: ext(&mut seed) }];
            let rounds = n_lanes.next_power_of_two().trailing_zeros() as usize;
            let chs: Vec<FoldChallenges> = (0..rounds)
                .map(|_| FoldChallenges { alpha: ext(&mut seed), beta: ext(&mut seed) })
                .collect();
            let run = |pack21: bool| {
                let basis = initial_basis6(&stack, log_n, lane_vars, &points, &[], &[]);
                let mut lr = LaneRounds::new(stack.clone(), basis, lane_len, false)
                    .with_options(lazy_mode, true)
                    .with_pack12(true)
                    .with_pack21(pack21);
                let mut tables = Vec::new();
                for ch in &chs {
                    tables.push(lr.table());
                    lr.fold(ch);
                }
                let (lane, w, _) = lr.finish();
                (tables, lane, w)
            };
            let (bt, bl, bw) = run(false);
            let (ft, fl, fw) = run(true);
            assert_eq!(ft, bt, "pack21 tables mismatch n_lanes={n_lanes} lazy={lazy_mode}");
            assert_eq!(fl, bl, "pack21 final lane mismatch n_lanes={n_lanes} lazy={lazy_mode}");
            assert_eq!(fw, bw, "pack21 final weight mismatch n_lanes={n_lanes} lazy={lazy_mode}");
        }
    }
}
