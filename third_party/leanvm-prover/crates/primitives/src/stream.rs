//! Streaming stores for x86 buffers written once and read in a later pass. Other targets use ordinary copies.

use std::marker::PhantomData;

use crate::Plain;

/// A region of streaming stores.
///
/// Streaming stores are weakly ordered, so nothing else may observe them until
/// an `sfence`. Dropping the region emits it, once for the whole region rather
/// than once per copy, which is what makes the small copies of a fold kernel
/// worth streaming at all. The type is neither `Send` nor `Sync`: a region
/// belongs to the thread that opened it, so a parallel kernel opens one per
/// task and its fence lands before the task returns.
pub struct Stream(PhantomData<*const ()>);

impl Default for Stream {
    fn default() -> Self {
        Self::new()
    }
}

impl Stream {
    pub fn new() -> Self {
        Self(PhantomData)
    }

    /// Copy `src` over `dst` without fetching `dst` first. Whole cache lines
    /// stream; a ragged head or tail is stored normally.
    #[inline]
    pub fn copy<T: Plain>(&self, dst: &mut [T], src: &[T]) {
        assert_eq!(dst.len(), src.len(), "a streaming copy is elementwise");
        // SAFETY: distinct slices are valid for `size_of_val(src)` bytes each
        // and cannot overlap.
        unsafe { copy_raw(dst.as_mut_ptr().cast(), src.as_ptr().cast(), size_of_val(src)) }
    }

    /// [`copy`](Self::copy) into a destination that is not yet initialised.
    ///
    /// # Safety
    /// `dst` must be valid for `src.len()` elements and disjoint from `src`.
    #[inline]
    pub unsafe fn copy_uninit<T: Plain>(&self, dst: *mut T, src: &[T]) {
        // SAFETY: forwarded to the caller's obligation.
        unsafe { copy_raw(dst.cast(), src.as_ptr().cast(), size_of_val(src)) }
    }

    /// Copy one value to `dst`, which must not be fetched first: streamed when it is whole, aligned cache
    /// lines, a compile-time fact that leaves no head or tail to store normally, and stored normally otherwise.
    ///
    /// # Safety
    /// `dst` must be valid, aligned for `T` and disjoint from `src`.
    #[inline(always)]
    pub unsafe fn copy_lines<T: Plain>(&self, dst: *mut T, src: &T) {
        // The non-temporal stores need whole, line-aligned lines; a value shaped otherwise,
        // and every target without them, takes the ordinary store.
        #[cfg(target_arch = "x86_64")]
        if const { align_of::<T>() >= 64 && size_of::<T>().is_multiple_of(64) } {
            // SAFETY: both pointers cover `size_of::<T>()` bytes, `dst` is line-aligned, and they do not overlap.
            unsafe { stream_lines(dst.cast(), core::ptr::from_ref(src).cast(), size_of::<T>()) };
            return;
        }
        // SAFETY: `dst` is valid and aligned for `T`, and disjoint from `src`.
        unsafe { dst.write(*src) };
    }
}

/// Copy `1 <= len < 64` bytes inline with a single AVX-512BW masked load/store (`vmovdqu8 {k1}`).
/// Emits zero `vzeroupper` and zero `callq memcpy`, and faults only on enabled lanes `0..len`.
///
/// # Safety
/// `dst` and `src` must be valid for `len` bytes (`1 <= len < 64`) and must not overlap.
#[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw"))]
#[inline(always)]
unsafe fn copy_short_lt64(dst: *mut u8, src: *const u8, len: usize) {
    use core::arch::x86_64::*;
    debug_assert!(len > 0 && len < 64);
    // `len < 64`, so `1u64 << len` cannot shift-overflow.
    let mask: __mmask64 = (1u64 << len) - 1;
    // SAFETY: AVX-512F and AVX-512BW are enabled at compile time; masked operations suppress faults
    // on masked-off lanes (`len..64`).
    unsafe {
        let v = _mm512_maskz_loadu_epi8(mask, src.cast());
        _mm512_mask_storeu_epi8(dst.cast(), mask, v);
    }
}

/// Portable x86-64 (`v2` tier without AVX-512BW) fallback for `1 <= len < 64` bytes.
///
/// # Safety
/// `dst` and `src` must be valid for `len` bytes (`1 <= len < 64`) and must not overlap.
#[cfg(all(target_arch = "x86_64", not(all(target_feature = "avx512f", target_feature = "avx512bw"))))]
#[inline(always)]
unsafe fn copy_short_lt64(dst: *mut u8, src: *const u8, len: usize) {
    debug_assert!(len > 0 && len < 64);
    // SAFETY: forwarded to the caller's obligation.
    unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
}

/// Cold fallback for streaming copies whose destination pointer is not 64-byte aligned.
///
/// On `v4`/`v4p` (AVX-512BW), both `head` and `tail` (`< 64 B`) use inline masked `vmovdqu8 {k1}`
/// via [`copy_short_lt64`] so even unaligned copies never emit `vzeroupper + callq memcpy`.
#[cfg(target_arch = "x86_64")]
#[cold]
#[inline(never)]
unsafe fn copy_unaligned_raw(dst: *mut u8, src: *const u8, bytes: usize) {
    const LINE: usize = 64;
    let head = dst.align_offset(LINE).min(bytes);
    let body = (bytes - head) & !(LINE - 1);
    let tail = bytes - head - body;
    // SAFETY: `align_offset(64) < 64`, so `head < 64` and `tail < 64`; the three runs partition `bytes`,
    // which both pointers cover, and `dst + head` is 64-byte aligned by construction.
    unsafe {
        if head != 0 {
            copy_short_lt64(dst, src, head);
        }
        if body != 0 {
            stream_lines(dst.add(head), src.add(head), body);
        }
        if tail != 0 {
            copy_short_lt64(dst.add(head + body), src.add(head + body), tail);
        }
    }
}

/// # Safety
/// `dst` and `src` must be valid for `bytes` and must not overlap.
#[inline(always)]
unsafe fn copy_raw(dst: *mut u8, src: *const u8, bytes: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if (dst as usize) & 63 == 0 {
            let body = bytes & !63;
            let tail = bytes & 63;
            // SAFETY: `dst` is 64-byte aligned, `body` is a multiple of 64, and `tail < 64`.
            // When `bytes` is a compile-time multiple of 64 (e.g. `Column::write`), `tail == 0` folds away.
            unsafe {
                if body != 0 {
                    stream_lines(dst, src, body);
                }
                if tail != 0 {
                    copy_short_lt64(dst.add(body), src.add(body), tail);
                }
            }
        } else {
            // SAFETY: forwarded to the caller's obligation.
            unsafe { copy_unaligned_raw(dst, src, bytes) };
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    // SAFETY: forwarded to the caller's obligation.
    unsafe {
        std::ptr::copy_nonoverlapping(src, dst, bytes)
    };
}

impl Drop for Stream {
    #[inline]
    fn drop(&mut self) {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `sfence` is unconditionally available on x86-64.
        unsafe {
            core::arch::x86_64::_mm_sfence()
        };
    }
}

/// Stream `bytes` (a multiple of 64) from `src` to the line-aligned `dst`.
///
/// # Safety
/// Both pointers must be valid for `bytes`, `dst` 64-byte aligned, and the
/// ranges must not overlap.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn stream_lines(dst: *mut u8, src: *const u8, bytes: usize) {
    use core::arch::x86_64::*;
    unsafe {
        let mut off = 0;
        while off < bytes {
            #[cfg(target_feature = "avx512f")]
            _mm512_stream_si512(dst.add(off).cast(), _mm512_loadu_si512(src.add(off).cast()));
            #[cfg(all(not(target_feature = "avx512f"), target_feature = "avx"))]
            {
                _mm256_stream_si256(dst.add(off).cast(), _mm256_loadu_si256(src.add(off).cast()));
                _mm256_stream_si256(dst.add(off + 32).cast(), _mm256_loadu_si256(src.add(off + 32).cast()));
            }
            #[cfg(not(any(target_feature = "avx512f", target_feature = "avx")))]
            for q in 0..4 {
                let o = off + 16 * q;
                _mm_stream_si128(dst.add(o).cast(), _mm_loadu_si128(src.add(o).cast()));
            }
            off += 64;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streamed_copy_matches_a_plain_one() {
        let src: Vec<u32> = (0..600u32).collect();
        for head in 0..20 {
            for len in [0, 1, 15, 16, 17, 64, 129, 500] {
                let mut got = vec![0u32; head + len];
                let mut want = got.clone();
                {
                    let stream = Stream::new();
                    stream.copy(&mut got[head..], &src[..len]);
                }
                want[head..].copy_from_slice(&src[..len]);
                assert_eq!(got, want, "head {head}, len {len}");
            }
        }
    }

    #[test]
    fn streamed_copy_bytes_all_alignments_and_tails() {
        #[repr(align(64))]
        struct Aligned([u8; 1024]);

        let mut src_buf = Aligned([0u8; 1024]);
        for (i, b) in src_buf.0.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(131) ^ (i >> 3) ^ 0x5A) & 0xFF) as u8;
        }
        const GUARD: u8 = 0xA5;
        let lens: Vec<usize> = (0..=130).chain([191, 192, 256, 368, 464, 512, 520]).collect();
        for dst_off in 0..64 {
            for &src_off in &[0usize, 1, 7, 16, 63] {
                for &len in &lens {
                    let mut dst_buf = Aligned([GUARD; 1024]);
                    {
                        let stream = Stream::new();
                        stream.copy(&mut dst_buf.0[dst_off..dst_off + len], &src_buf.0[src_off..src_off + len]);
                    }
                    assert!(
                        dst_buf.0[..dst_off].iter().all(|&b| b == GUARD),
                        "leading guard clobbered dst_off={dst_off} src_off={src_off} len={len}"
                    );
                    assert_eq!(
                        &dst_buf.0[dst_off..dst_off + len],
                        &src_buf.0[src_off..src_off + len],
                        "payload mismatch dst_off={dst_off} src_off={src_off} len={len}"
                    );
                    assert!(
                        dst_buf.0[dst_off + len..].iter().all(|&b| b == GUARD),
                        "trailing guard clobbered dst_off={dst_off} src_off={src_off} len={len}"
                    );
                }
            }
        }
    }
}
