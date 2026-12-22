//! The audited unsafe surface of the AVX-512 code: vector constants, reinterprets and memory moves.
//!
//! A register intrinsic is safe inside a `#[target_feature]` function, so a kernel carries the attribute
//! and moves data through these functions, not through raw pointers. The functions are plain, so any
//! code compiled with `avx512f` calls them.

use core::arch::x86_64::*;
use core::mem::MaybeUninit;
use std::sync::OnceLock;

use crate::Plain;
use crate::field::{F64, F128};

/// Hoisted toggle (`LVM6_PACK21_MASKED_MEM=1|0`, default `0`) for Idea 098 Component 21D:
/// branchless AVX-512F masked-tail zeroing and copying eliminating `vzeroupper; memset/memcpy@GOTPCREL`.
#[inline]
pub fn use_pack21_masked_mem() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| {
        std::env::var("LVM6_PACK21_MASKED_MEM")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    })
}

/// The vector of eight words, the first in the low qword.
pub const fn from_words(w: [u64; 8]) -> __m512i {
    // SAFETY: both types are 64 bytes and every bit pattern is a valid vector.
    unsafe { core::mem::transmute::<[u64; 8], __m512i>(w) }
}

/// Register `i` of `src`: bytes `64 * i..64 * i + 64`, read unaligned.
#[inline(always)]
pub fn load<T: Plain>(src: &[T], i: usize) -> __m512i {
    assert!(i < size_of_val(src) / 64);
    // SAFETY: the assert keeps the 64 bytes inside `src`, and any bytes of a `Plain` type are readable.
    unsafe { _mm512_loadu_si512(src.as_ptr().cast::<u8>().wrapping_add(64 * i).cast()) }
}

/// Write `v` over register `i` of `dst`: bytes `64 * i..64 * i + 64`, unaligned.
#[inline(always)]
pub fn store<T: Plain>(dst: &mut [T], i: usize, v: __m512i) {
    assert!(i < size_of_val(dst) / 64);
    // SAFETY: the assert keeps the 64 bytes inside `dst`, and any bytes are a valid `Plain` value.
    unsafe { _mm512_storeu_si512(dst.as_mut_ptr().cast::<u8>().add(64 * i).cast(), v) }
}

/// The 8x8 transpose of qwords: qword `j` of `out[p]` is qword `p` of `r[j]`.
#[inline(always)]
pub fn transpose8(r: [__m512i; 8]) -> [__m512i; 8] {
    // SAFETY: the module is compiled only with avx512f enabled, and these intrinsics touch only registers.
    unsafe {
        // Pairs of words, then 128-bit lane picks to finish.
        let (a0, a1) = (_mm512_unpacklo_epi64(r[0], r[1]), _mm512_unpackhi_epi64(r[0], r[1]));
        let (a2, a3) = (_mm512_unpacklo_epi64(r[2], r[3]), _mm512_unpackhi_epi64(r[2], r[3]));
        let (a4, a5) = (_mm512_unpacklo_epi64(r[4], r[5]), _mm512_unpackhi_epi64(r[4], r[5]));
        let (a6, a7) = (_mm512_unpacklo_epi64(r[6], r[7]), _mm512_unpackhi_epi64(r[6], r[7]));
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

/// The bitwise XOR.
#[inline(always)]
pub fn xor(a: __m512i, b: __m512i) -> __m512i {
    // SAFETY: the module is compiled only with avx512f enabled.
    unsafe { _mm512_xor_si512(a, b) }
}

/// The first `n <= 8` words of register `i` of `src`, and zeros after them.
///
/// Only those words must lie inside `src`: a register may hang over its end, or start past it with `n == 0`.
#[inline(always)]
pub fn load_prefix<T: Plain>(src: &[T], i: usize, n: usize) -> __m512i {
    let words = size_of_val(src) / 8;
    assert!(n <= 8 && (n == 0 || (n <= words && i <= (words - n) / 8)));
    // SAFETY: the assert keeps the first `n` words inside `src`, which is readable for any `Plain` bytes.
    // The masked-out words are not accessed.
    unsafe {
        _mm512_maskz_loadu_epi64(
            ((1u16 << n) - 1) as u8,
            src.as_ptr().cast::<u8>().wrapping_add(64 * i).cast(),
        )
    }
}

/// Write the first `n <= 8` words of `v` over register `i` of `dst`, and leave the others as they are.
///
/// Only those words must lie inside `dst`.
#[inline(always)]
pub fn store_prefix<T: Plain>(dst: &mut [T], i: usize, n: usize, v: __m512i) {
    let words = size_of_val(dst) / 8;
    assert!(n <= 8 && (n == 0 || (n <= words && i <= (words - n) / 8)));
    // SAFETY: the assert keeps the first `n` words inside `dst`, and any bytes are a valid `Plain` value.
    unsafe {
        _mm512_mask_storeu_epi64(
            dst.as_mut_ptr().cast::<u8>().wrapping_add(64 * i).cast(),
            ((1u16 << n) - 1) as u8,
            v,
        )
    }
}

/// Port-balanced Zen-4 Stage-1 half-blend: returns `([a0..a3, b0..b3], [b4..b7, a4..a7])`.
/// Uses `valignq + vpblendmq` inside inline `asm!` so LLVM does not fold it back to `FP1`-bound `vshufi64x2`.
#[inline(always)]
unsafe fn blend_halves_zen4(a: __m512i, b: __m512i) -> (__m512i, __m512i) {
    let ab0: __m512i;
    let ab1: __m512i;
    let _brot: __m512i;
    let k_hi: u32 = 0xF0;
    let k_lo: u32 = 0x0F;
    // SAFETY: avx512f is enabled at compile time; `valignq`, `kmovw`, and `vpblendmq` are pure register ops.
    // Early-clobber `out(zmm_reg)` ensures `brot`, `ab0`, and `ab1` never alias `a` or `b` before they are read.
    unsafe {
        core::arch::asm!(
            "valignq {brot:z}, {b:z}, {b:z}, 4",
            "kmovw k1, {khi:e}",
            "kmovw k2, {klo:e}",
            "vpblendmq {ab0:z} {{k1}}, {a:z}, {brot:z}",
            "vpblendmq {ab1:z} {{k2}}, {a:z}, {brot:z}",
            a = in(zmm_reg) a,
            b = in(zmm_reg) b,
            brot = out(zmm_reg) _brot,
            ab0 = out(zmm_reg) ab0,
            ab1 = out(zmm_reg) ab1,
            khi = in(reg) k_hi,
            klo = in(reg) k_lo,
            out("k1") _,
            out("k2") _,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    (ab0, ab1)
}

/// Port-balanced Zen-4 Stage-2 pair-blend:
/// returns `([a0,a1, b0,b1, a4,a5, b4,b5], [b6,b7, a2,a3, b2,b3, a6,a7])`.
#[inline(always)]
unsafe fn blend_q2_zen4(a: __m512i, b: __m512i) -> (__m512i, __m512i) {
    let ab0: __m512i;
    let ab1: __m512i;
    let _brot: __m512i;
    let k_hi: u32 = 0xCC;
    let k_lo: u32 = 0x33;
    // SAFETY: avx512f is enabled at compile time; pure register ops with early-clobber ZMM outputs.
    unsafe {
        core::arch::asm!(
            "valignq {brot:z}, {b:z}, {b:z}, 6",
            "kmovw k1, {khi:e}",
            "kmovw k2, {klo:e}",
            "vpblendmq {ab0:z} {{k1}}, {a:z}, {brot:z}",
            "vpblendmq {ab1:z} {{k2}}, {a:z}, {brot:z}",
            a = in(zmm_reg) a,
            b = in(zmm_reg) b,
            brot = out(zmm_reg) _brot,
            ab0 = out(zmm_reg) ab0,
            ab1 = out(zmm_reg) ab1,
            khi = in(reg) k_hi,
            klo = in(reg) k_lo,
            out("k1") _,
            out("k2") _,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    (ab0, ab1)
}

/// Port-balanced Zen-4 8x8 qword transpose (Idea 090C / 098 Component 21B):
/// distributes Stage 1 & 2 across all 4 Zen-4 FP pipes (`FP0..FP3`) instead of saturating `FP1/FP2`.
#[inline(always)]
pub fn transpose8_zen4(r: [__m512i; 8]) -> [__m512i; 8] {
    // SAFETY: the module is compiled only with avx512f enabled, and these ops touch only registers.
    unsafe {
        let (a0, b0) = blend_halves_zen4(r[0], r[4]);
        let (a1, b1) = blend_halves_zen4(r[1], r[5]);
        let (a2, b2) = blend_halves_zen4(r[2], r[6]);
        let (a3, b3) = blend_halves_zen4(r[3], r[7]);

        let a01_lo = _mm512_shuffle_i64x2::<0x88>(a0, a1);
        let a01_hi = _mm512_shuffle_i64x2::<0xDD>(a0, a1);
        let b01_lo = _mm512_shuffle_i64x2::<0x88>(b0, b1);
        let b01_hi = _mm512_shuffle_i64x2::<0xDD>(b0, b1);
        let (a23_lo, a23_hi) = blend_q2_zen4(a2, a3);
        let (b23_lo, b23_hi) = blend_q2_zen4(b2, b3);

        [
            _mm512_permutex2var_epi64(a01_lo, _mm512_setr_epi64(0, 4, 8, 10, 2, 6, 12, 14), a23_lo),
            _mm512_permutex2var_epi64(a01_lo, _mm512_setr_epi64(1, 5, 9, 11, 3, 7, 13, 15), a23_lo),
            _mm512_permutex2var_epi64(a01_hi, _mm512_setr_epi64(0, 4, 10, 12, 2, 6, 14, 8), a23_hi),
            _mm512_permutex2var_epi64(a01_hi, _mm512_setr_epi64(1, 5, 11, 13, 3, 7, 15, 9), a23_hi),
            _mm512_permutex2var_epi64(b01_lo, _mm512_setr_epi64(2, 6, 12, 14, 0, 4, 8, 10), b23_lo),
            _mm512_permutex2var_epi64(b01_lo, _mm512_setr_epi64(3, 7, 13, 15, 1, 5, 9, 11), b23_lo),
            _mm512_permutex2var_epi64(b01_hi, _mm512_setr_epi64(2, 6, 14, 8, 0, 4, 10, 12), b23_hi),
            _mm512_permutex2var_epi64(b01_hi, _mm512_setr_epi64(3, 7, 15, 9, 1, 5, 11, 13), b23_hi),
        ]
    }
}

/// Idea 098 Component 21D: 4x-unrolled ZMM zeroing for `F128` slices with a branchless AVX-512F
/// masked tail (`_mm512_mask_storeu_epi64`), guaranteeing zero `vzeroupper; memset@PLT` calls.
#[inline(always)]
pub fn zero_f128_masked(dst: &mut [F128]) {
    const {
        assert!(core::mem::size_of::<F128>() == 16);
    }
    // SAFETY: `F128` is `#[repr(C)] (u64, u64)` where all-zero bits equal `F128::ZERO`,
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
        if n > 0 {
            let mask: u8 = ((1u32 << (2 * n)) - 1) as u8;
            _mm512_mask_storeu_epi64(p.cast(), mask, z);
        }
    }
}

/// Idea 098 Component 21D: 4x-unrolled ZMM copy for equal-length `F128` slices with a branchless
/// AVX-512F masked tail (`_mm512_maskz_loadu_epi64` + `_mm512_mask_storeu_epi64`).
#[inline(always)]
pub fn copy_f128_masked(dst: &mut [F128], src: &[F128]) {
    assert_eq!(dst.len(), src.len());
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
        if n > 0 {
            let mask: u8 = ((1u32 << (2 * n)) - 1) as u8;
            let v = _mm512_maskz_loadu_epi64(mask, s.cast());
            _mm512_mask_storeu_epi64(d.cast(), mask, v);
        }
    }
}

/// Idea 098 Component 21D: AVX-512F write into `MaybeUninit<F128>` with branchless masked tail.
#[inline(always)]
pub fn write_f128_uninit_masked(dst: &mut [MaybeUninit<F128>], src: &[F128]) {
    debug_assert_eq!(dst.len(), src.len());
    const {
        assert!(core::mem::size_of::<F128>() == 16);
        assert!(core::mem::size_of::<MaybeUninit<F128>>() == 16);
    }
    // SAFETY: `dst` and `src` are disjoint valid buffers of `src.len()` 16-byte POD elements;
    // masked tail writes strictly `2 * n` qwords inside `dst` without forming `&F128` to uninit memory.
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
        if n > 0 {
            let mask: u8 = ((1u32 << (2 * n)) - 1) as u8;
            let v = _mm512_maskz_loadu_epi64(mask, s.cast());
            _mm512_mask_storeu_epi64(d.cast(), mask, v);
        }
    }
}

/// Idea 098 Component 21D: 4x-unrolled ZMM zeroing for `u64` slices with branchless masked tail.
#[inline(always)]
pub fn zero_u64_masked(dst: &mut [u64]) {
    // SAFETY: `dst` is valid for `dst.len()` qwords and `avx512f` is enabled at compile time.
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
        if n > 0 {
            let mask: u8 = ((1u32 << n) - 1) as u8;
            _mm512_mask_storeu_epi64(p.cast(), mask, z);
        }
    }
}

/// Idea 098 Component 21D: 4x-unrolled ZMM copy for equal-length `u64` slices with branchless masked tail.
#[inline(always)]
pub fn copy_u64_masked(dst: &mut [u64], src: &[u64]) {
    assert_eq!(dst.len(), src.len());
    // SAFETY: `dst` and `src` are disjoint valid slices of equal length of `u64` and `avx512f` is enabled.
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
        if n > 0 {
            let mask: u8 = ((1u32 << n) - 1) as u8;
            let v = _mm512_maskz_loadu_epi64(mask, s.cast());
            _mm512_mask_storeu_epi64(d.cast(), mask, v);
        }
    }
}

/// Idea 098 Component 21D: masked-tail ZMM zeroing for `F64` slices (`repr(transparent)` over `u64`).
#[inline(always)]
pub fn zero_f64_masked(dst: &mut [F64]) {
    zero_u64_masked(crate::cast_slice_mut(dst));
}

/// Idea 098 Component 21D: masked-tail ZMM copy for equal-length `F64` slices (`repr(transparent)` over `u64`).
#[inline(always)]
pub fn copy_f64_masked(dst: &mut [F64], src: &[F64]) {
    copy_u64_masked(crate::cast_slice_mut(dst), crate::cast_slice(src));
}
