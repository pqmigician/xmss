//! The butterfly sweeps of [`AdditiveNttF64`](super::AdditiveNttF64): portable, AVX2, AVX-512 and NEON.

#[cfg(all(target_arch = "x86_64", target_feature = "vpclmulqdq", target_feature = "avx512f"))]
use core::arch::x86_64::__m512i;
use primitives::field::F64;

/// Hoisted toggle (`LVM6_PACK11_NOSPILL=1|0`, default `1`) enabling spill-free `deg(tw) <= 59`
/// butterflies (`butterfly_half_nospill`) in `butterfly_interleaved_fused_3layer_masked` and
/// `butterfly_interleaved_fused_2layer_masked`.
#[cfg(all(target_arch = "x86_64", target_feature = "vpclmulqdq", target_feature = "avx512f"))]
#[inline]
fn use_pack11_nospill() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| std::env::var_os("LVM6_PACK11_NOSPILL").is_none_or(|v| v != "0"))
}

/// Visit every row group of a fused multi-layer block.
///
/// ```text
///     the block is N slabs of equal height
///
///     slab 0:     row 0   row 1   ...   row r   ...
///     slab 1:     row 0   row 1   ...   row r   ...
///     ...
///     slab N-1:   row 0   row 1   ...   row r   ...
///
///     group r  =  row r of every slab
/// ```
///
/// - Every group takes the same twiddles, so the kernel runs once on the slabs themselves (`flat-slabs`): word `w`
///   of each slab, for every `w`, is the groups' words in order.
/// - A source, when given, is a separate buffer of the block's length, cut the same way.
/// - With no source, the slabs are read in place.
#[inline(always)]
fn fused_rows<const N: usize>(
    block: &mut [F64],
    src: Option<&[F64]>,
    stride_rows: usize,
    num_ntts: usize,
    do_one: impl Fn(Option<[&[F64]; N]>, &mut [&mut [F64]; N]),
) {
    // `flat-slabs` (lvm6): every row of a slab takes the same twiddles (one set per block), and the butterflies pair
    // word `w` of one slab with word `w` of another, so a slab is one run of `stride_rows · num_ntts` words for the
    // kernel. Before, the kernel ran once per row: at 18 lanes (shape B's level 0) each row was two full vectors and a
    // masked one of 2 words. The same operations on the same words.
    let stride = block.len() / N;
    debug_assert_eq!(stride, stride_rows * num_ntts);
    let mut slabs = block.chunks_exact_mut(stride);
    let mut rows: [&mut [F64]; N] = std::array::from_fn(|_| slabs.next().unwrap());
    let srcs = src.map(|src| {
        debug_assert_eq!(src.len(), stride * N);
        let mut slabs = src.chunks_exact(stride);
        std::array::from_fn::<_, N, _>(|_| slabs.next().unwrap())
    });
    do_one(srcs, &mut rows);
}

/// The twelve butterflies of one radix-8 row group, as `butterfly(top row, bottom row, twiddle)` calls in order.
///
/// - Layer L: rows 4 apart, one twiddle for the whole block.
/// - Layer L+1: rows 2 apart, one twiddle per half.
/// - Layer L+2: adjacent rows, one twiddle per quarter.
///
/// The twiddles are breadth-first, as in [`butterfly_interleaved_fused_3layer`].
#[inline(always)]
fn radix8_schedule(mut butterfly: impl FnMut(usize, usize, usize)) {
    butterfly(0, 4, 0);
    butterfly(1, 5, 0);
    butterfly(2, 6, 0);
    butterfly(3, 7, 0);
    butterfly(0, 2, 1);
    butterfly(1, 3, 1);
    butterfly(4, 6, 2);
    butterfly(5, 7, 2);
    butterfly(0, 1, 3);
    butterfly(2, 3, 4);
    butterfly(4, 5, 5);
    butterfly(6, 7, 6);
}

/// The four butterflies of one radix-4 row group, as `butterfly(top row, bottom row, twiddle)` calls in order.
///
/// - Layer L: rows 2 apart, one twiddle for the block.
/// - Layer L+1: adjacent rows, one twiddle per half.
#[inline(always)]
fn radix4_schedule(mut butterfly: impl FnMut(usize, usize, usize)) {
    butterfly(0, 2, 0);
    butterfly(1, 3, 0);
    butterfly(0, 1, 1);
    butterfly(2, 3, 2);
}

/// Layers L, L+1 and L+2 fused into one sweep over a layer-L block.
///
/// ```text
///     a group is 8 rows, e = (block rows) / 8 apart:  r, r + e, ..., r + 7e
///
///     layer L     pairs rows 4e apart
///     layer L+1   pairs rows 2e apart
///     layer L+2   pairs rows  e apart
/// ```
///
/// - The eight rows stay in L1 across all twelve butterflies.
/// - The seven twiddles are breadth-first: one for layer L, two for L+1, four for L+2.
pub(super) fn butterfly_interleaved_fused_3layer(
    block: &mut [F64],
    src: Option<&[F64]>,
    t: &[F64; 7],
    eighth: usize,
    num_ntts: usize,
) {
    // On AVX-512 the whole sweep is one target-feature function, so each group's butterflies run on registers
    // inside the sweep's loop: a call per group would pass the vectors through memory.
    #[cfg(all(target_arch = "x86_64", target_feature = "vpclmulqdq", target_feature = "avx512f"))]
    {
        #[inline]
        #[target_feature(enable = "vpclmulqdq", enable = "avx512f", enable = "avx512bw")]
        fn sweep(block: &mut [F64], src: Option<&[F64]>, t: &[F64; 7], eighth: usize, num_ntts: usize) {
            fused_sweep_avx512::<8, 7>(
                block,
                src,
                eighth,
                num_ntts,
                t,
                #[inline(always)]
                |v, t, vectors| {
                    radix8_schedule(
                        #[inline(always)]
                        |top, bot, k| butterfly_regs(v, top, bot, t[k], vectors),
                    );
                },
            );
        }
        #[inline]
        #[target_feature(enable = "vpclmulqdq", enable = "avx512f", enable = "avx512bw")]
        fn sweep_nospill_tail(block: &mut [F64], src: Option<&[F64]>, t: &[F64; 7], eighth: usize, num_ntts: usize) {
            fused_sweep_avx512::<8, 7>(
                block,
                src,
                eighth,
                num_ntts,
                t,
                #[inline(always)]
                |v, t, vectors| {
                    radix8_schedule(
                        #[inline(always)]
                        |top, bot, k| {
                            if k == 0 {
                                butterfly_regs(v, top, bot, t[0], vectors)
                            } else {
                                butterfly_regs_nospill(v, top, bot, t[k], vectors)
                            }
                        },
                    );
                },
            );
        }
        #[inline]
        #[target_feature(enable = "vpclmulqdq", enable = "avx512f", enable = "avx512bw")]
        fn sweep_nospill_all(block: &mut [F64], src: Option<&[F64]>, t: &[F64; 7], eighth: usize, num_ntts: usize) {
            fused_sweep_avx512::<8, 7>(
                block,
                src,
                eighth,
                num_ntts,
                t,
                #[inline(always)]
                |v, t, vectors| {
                    radix8_schedule(
                        #[inline(always)]
                        |top, bot, k| butterfly_regs_nospill(v, top, bot, t[k], vectors),
                    );
                },
            );
        }
        // SAFETY: this code is compiled only where VPCLMULQDQ and AVX-512F are enabled, and `primitives`
        // refuses to build there without the AVX-512BW the sweep adds.
        if ((t[1].0 | t[2].0 | t[3].0 | t[4].0 | t[5].0 | t[6].0) >> 60) == 0 {
            if (t[0].0 >> 60) == 0 {
                unsafe { sweep_nospill_all(block, src, t, eighth, num_ntts) }
            } else {
                unsafe { sweep_nospill_tail(block, src, t, eighth, num_ntts) }
            }
        } else {
            unsafe { sweep(block, src, t, eighth, num_ntts) }
        }
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "vpclmulqdq",
        target_feature = "avx2",
        not(target_feature = "avx512f")
    ))]
    {
        #[inline]
        #[target_feature(enable = "vpclmulqdq", enable = "avx2")]
        fn sweep(block: &mut [F64], src: Option<&[F64]>, t: &[F64; 7], eighth: usize, num_ntts: usize) {
            avx2::fused_sweep::<8, 7>(
                block,
                src,
                eighth,
                num_ntts,
                t,
                #[inline(always)]
                |v, t| {
                    radix8_schedule(
                        #[inline(always)]
                        |top, bot, k| avx2::butterfly_regs(v, top, bot, t[k]),
                    );
                },
            );
        }
        // SAFETY: this code is compiled only where VPCLMULQDQ and AVX2 are enabled.
        unsafe { sweep(block, src, t, eighth, num_ntts) }
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "vpclmulqdq", target_feature = "avx512f"),
        all(
            target_arch = "x86_64",
            target_feature = "vpclmulqdq",
            target_feature = "avx2",
            not(target_feature = "avx512f")
        )
    )))]
    fused_rows::<8>(block, src, eighth, num_ntts, |src, rows| {
        radix8_butterflies(src, rows, t)
    });
}

/// Pruned radix-8 sweep: identical to [`butterfly_interleaved_fused_3layer`] on the output slabs whose bit
/// is set in `mask` (skipping dead butterflies and dead stores).
pub(super) fn butterfly_interleaved_fused_3layer_masked(
    block: &mut [F64],
    src: Option<&[F64]>,
    t: &[F64; 7],
    eighth: usize,
    num_ntts: usize,
    mask: u8,
) {
    #[cfg(all(target_arch = "x86_64", target_feature = "vpclmulqdq", target_feature = "avx512f"))]
    let nospill = use_pack11_nospill();
    #[cfg(not(all(target_arch = "x86_64", target_feature = "vpclmulqdq", target_feature = "avx512f")))]
    let nospill = false;
    butterfly_interleaved_fused_3layer_masked_with(block, src, t, eighth, num_ntts, mask, nospill);
}

fn butterfly_interleaved_fused_3layer_masked_with(
    block: &mut [F64],
    src: Option<&[F64]>,
    t: &[F64; 7],
    eighth: usize,
    num_ntts: usize,
    mask: u8,
    nospill: bool,
) {
    let _ = nospill;
    if mask == 0xff {
        butterfly_interleaved_fused_3layer(block, src, t, eighth, num_ntts);
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "vpclmulqdq", target_feature = "avx512f"))]
    {
        #[inline]
        #[target_feature(enable = "vpclmulqdq", enable = "avx512f", enable = "avx512bw")]
        fn sweep<const NS0: bool, const NS1: bool, const NS2: bool>(
            block: &mut [F64],
            src: Option<&[F64]>,
            t: &[F64; 7],
            eighth: usize,
            num_ntts: usize,
            mask: u8,
        ) {
            fused_rows::<8>(block, src, eighth, num_ntts, |src, rows| {
                fused_lanes_avx512_masked::<8, 7>(src, rows, t, mask, #[inline(always)] |v, tw, tw1, vectors| {
                    let (lo, hi) = (mask & 0x0f != 0, mask & 0xf0 != 0);
                    butterfly_half_opt::<8, NS0>(v, 0, 4, tw[0], tw1[0], lo, hi, vectors);
                    butterfly_half_opt::<8, NS0>(v, 1, 5, tw[0], tw1[0], lo, hi, vectors);
                    butterfly_half_opt::<8, NS0>(v, 2, 6, tw[0], tw1[0], lo, hi, vectors);
                    butterfly_half_opt::<8, NS0>(v, 3, 7, tw[0], tw1[0], lo, hi, vectors);
                    if lo {
                        let (a, b) = (mask & 0x03 != 0, mask & 0x0c != 0);
                        butterfly_half_opt::<8, NS1>(v, 0, 2, tw[1], tw1[1], a, b, vectors);
                        butterfly_half_opt::<8, NS1>(v, 1, 3, tw[1], tw1[1], a, b, vectors);
                        if a {
                            butterfly_half_opt::<8, NS2>(v, 0, 1, tw[3], tw1[3], mask & 1 != 0, mask & 2 != 0, vectors);
                        }
                        if b {
                            butterfly_half_opt::<8, NS2>(v, 2, 3, tw[4], tw1[4], mask & 4 != 0, mask & 8 != 0, vectors);
                        }
                    }
                    if hi {
                        let (a, b) = (mask & 0x30 != 0, mask & 0xc0 != 0);
                        butterfly_half_opt::<8, NS1>(v, 4, 6, tw[2], tw1[2], a, b, vectors);
                        butterfly_half_opt::<8, NS1>(v, 5, 7, tw[2], tw1[2], a, b, vectors);
                        if a {
                            butterfly_half_opt::<8, NS2>(
                                v,
                                4,
                                5,
                                tw[5],
                                tw1[5],
                                mask & 0x10 != 0,
                                mask & 0x20 != 0,
                                vectors,
                            );
                        }
                        if b {
                            butterfly_half_opt::<8, NS2>(
                                v,
                                6,
                                7,
                                tw[6],
                                tw1[6],
                                mask & 0x40 != 0,
                                mask & 0x80 != 0,
                                vectors,
                            );
                        }
                    }
                });
            });
        }
        // SAFETY: VPCLMULQDQ, AVX-512F, and AVX-512BW are enabled at compile time.
        if nospill {
            let ns0 = (t[0].0 >> 60) == 0;
            let ns1 = (((if mask & 0x0f != 0 { t[1].0 } else { 0 })
                | (if mask & 0xf0 != 0 { t[2].0 } else { 0 }))
                >> 60)
                == 0;
            let ns2 = (((if mask & 0x03 != 0 { t[3].0 } else { 0 })
                | (if mask & 0x0c != 0 { t[4].0 } else { 0 })
                | (if mask & 0x30 != 0 { t[5].0 } else { 0 })
                | (if mask & 0xc0 != 0 { t[6].0 } else { 0 }))
                >> 60)
                == 0;
            match (ns0, ns1, ns2) {
                (true, true, true) => unsafe { sweep::<true, true, true>(block, src, t, eighth, num_ntts, mask) },
                (false, true, true) => unsafe { sweep::<false, true, true>(block, src, t, eighth, num_ntts, mask) },
                (true, true, false) => unsafe { sweep::<true, true, false>(block, src, t, eighth, num_ntts, mask) },
                (false, false, true) => unsafe { sweep::<false, false, true>(block, src, t, eighth, num_ntts, mask) },
                _ => unsafe { sweep::<false, false, false>(block, src, t, eighth, num_ntts, mask) },
            }
        } else {
            unsafe { sweep::<false, false, false>(block, src, t, eighth, num_ntts, mask) }
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "vpclmulqdq", target_feature = "avx512f")))]
    butterfly_interleaved_fused_3layer(block, src, t, eighth, num_ntts);
}

/// Pruned radix-4 sweep: identical to [`butterfly_interleaved_fused_2layer`] on the output slabs whose bit
/// is set in `mask` (skipping dead butterflies and dead stores).
pub(super) fn butterfly_interleaved_fused_2layer_masked(
    block: &mut [F64],
    src: Option<&[F64]>,
    t: &[F64; 3],
    quarter: usize,
    num_ntts: usize,
    mask: u8,
) {
    #[cfg(all(target_arch = "x86_64", target_feature = "vpclmulqdq", target_feature = "avx512f"))]
    let nospill = use_pack11_nospill();
    #[cfg(not(all(target_arch = "x86_64", target_feature = "vpclmulqdq", target_feature = "avx512f")))]
    let nospill = false;
    butterfly_interleaved_fused_2layer_masked_with(block, src, t, quarter, num_ntts, mask, nospill);
}

fn butterfly_interleaved_fused_2layer_masked_with(
    block: &mut [F64],
    src: Option<&[F64]>,
    t: &[F64; 3],
    quarter: usize,
    num_ntts: usize,
    mask: u8,
    nospill: bool,
) {
    let _ = nospill;
    if mask == 0x0f {
        butterfly_interleaved_fused_2layer(block, src, t, quarter, num_ntts);
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "vpclmulqdq", target_feature = "avx512f"))]
    {
        #[inline]
        #[target_feature(enable = "vpclmulqdq", enable = "avx512f", enable = "avx512bw")]
        fn sweep<const NS0: bool, const NS1: bool>(
            block: &mut [F64],
            src: Option<&[F64]>,
            t: &[F64; 3],
            quarter: usize,
            num_ntts: usize,
            mask: u8,
        ) {
            fused_rows::<4>(block, src, quarter, num_ntts, |src, rows| {
                fused_lanes_avx512_masked::<4, 3>(src, rows, t, mask, #[inline(always)] |v, tw, tw1, vectors| {
                    let (lo, hi) = (mask & 0x03 != 0, mask & 0x0c != 0);
                    butterfly_half_opt::<4, NS0>(v, 0, 2, tw[0], tw1[0], lo, hi, vectors);
                    butterfly_half_opt::<4, NS0>(v, 1, 3, tw[0], tw1[0], lo, hi, vectors);
                    if lo {
                        butterfly_half_opt::<4, NS1>(v, 0, 1, tw[1], tw1[1], mask & 1 != 0, mask & 2 != 0, vectors);
                    }
                    if hi {
                        butterfly_half_opt::<4, NS1>(v, 2, 3, tw[2], tw1[2], mask & 4 != 0, mask & 8 != 0, vectors);
                    }
                });
            });
        }
        // SAFETY: VPCLMULQDQ, AVX-512F, and AVX-512BW are enabled at compile time.
        if nospill {
            let ns0 = (t[0].0 >> 60) == 0;
            let ns1 = (((if mask & 0x03 != 0 { t[1].0 } else { 0 })
                | (if mask & 0x0c != 0 { t[2].0 } else { 0 }))
                >> 60)
                == 0;
            match (ns0, ns1) {
                (true, true) => unsafe { sweep::<true, true>(block, src, t, quarter, num_ntts, mask) },
                (false, true) => unsafe { sweep::<false, true>(block, src, t, quarter, num_ntts, mask) },
                (true, false) => unsafe { sweep::<true, false>(block, src, t, quarter, num_ntts, mask) },
                (false, false) => unsafe { sweep::<false, false>(block, src, t, quarter, num_ntts, mask) },
            }
        } else {
            unsafe { sweep::<false, false>(block, src, t, quarter, num_ntts, mask) }
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "vpclmulqdq", target_feature = "avx512f")))]
    butterfly_interleaved_fused_2layer(block, src, t, quarter, num_ntts);
}

/// The sweep of [`fused_rows`] with `kernel` on registers: [`fused_lanes_avx512`] for each row group.
#[cfg(all(target_arch = "x86_64", target_feature = "vpclmulqdq", target_feature = "avx512f"))]
#[inline]
#[target_feature(enable = "vpclmulqdq", enable = "avx512f", enable = "avx512bw")]
fn fused_sweep_avx512<const N: usize, const T: usize>(
    block: &mut [F64],
    src: Option<&[F64]>,
    stride_rows: usize,
    num_ntts: usize,
    twiddles: &[F64; T],
    kernel: impl Fn(&mut RowVectors<N>, &[Twiddle; T], usize),
) {
    fused_rows::<N>(block, src, stride_rows, num_ntts, |src, rows| {
        fused_lanes_avx512(
            src,
            rows,
            twiddles,
            #[inline(always)]
            |v, t, vectors| kernel(v, t, vectors),
        )
    });
}

/// The twelve butterflies of one radix-8 row group, with its seven twiddles breadth-first.
#[cfg(not(any(
    all(target_arch = "x86_64", target_feature = "vpclmulqdq", target_feature = "avx512f"),
    all(
        target_arch = "x86_64",
        target_feature = "vpclmulqdq",
        target_feature = "avx2",
        not(target_feature = "avx512f")
    )
)))]
#[inline(always)]
fn radix8_butterflies(src: Option<[&[F64]; 8]>, rows: &mut [&mut [F64]; 8], t: &[F64; 7]) {
    copy_rows(src, rows);
    radix8_schedule(|top, bot, k| butterfly_rows(rows, top, bot, t[k]));
}

/// [`butterfly_lanes`] on rows `top` and `bot` of a row group.
#[cfg(not(any(
    all(target_arch = "x86_64", target_feature = "vpclmulqdq", target_feature = "avx512f"),
    all(
        target_arch = "x86_64",
        target_feature = "vpclmulqdq",
        target_feature = "avx2",
        not(target_feature = "avx512f")
    )
)))]
#[inline(always)]
fn butterfly_rows<const N: usize>(rows: &mut [&mut [F64]; N], top: usize, bot: usize, twiddle: F64) {
    let [top, bot] = rows.get_disjoint_mut([top, bot]).unwrap();
    butterfly_lanes(top, bot, twiddle);
}

/// Copy the rows that are read from a source into the rows that are written, where the two differ.
#[cfg(not(any(
    all(target_arch = "x86_64", target_feature = "vpclmulqdq", target_feature = "avx512f"),
    all(
        target_arch = "x86_64",
        target_feature = "vpclmulqdq",
        target_feature = "avx2",
        not(target_feature = "avx512f")
    )
)))]
#[inline(always)]
fn copy_rows<const N: usize>(src: Option<[&[F64]; N]>, rows: &mut [&mut [F64]; N]) {
    for (from, row) in src.iter().flatten().zip(rows.iter_mut()) {
        row.copy_from_slice(from);
    }
}

/// Layers L and L+1 fused into one sweep over a layer-L block, four rows at a time.
///
/// The three twiddles are breadth-first: one for layer L, two for L+1.
pub(super) fn butterfly_interleaved_fused_2layer(
    block: &mut [F64],
    src: Option<&[F64]>,
    t: &[F64; 3],
    quarter: usize,
    num_ntts: usize,
) {
    // On AVX-512 the sweep is one target-feature function, like the radix-8 one.
    #[cfg(all(target_arch = "x86_64", target_feature = "vpclmulqdq", target_feature = "avx512f"))]
    {
        #[inline]
        #[target_feature(enable = "vpclmulqdq", enable = "avx512f", enable = "avx512bw")]
        fn sweep(block: &mut [F64], src: Option<&[F64]>, t: &[F64; 3], quarter: usize, num_ntts: usize) {
            fused_sweep_avx512::<4, 3>(
                block,
                src,
                quarter,
                num_ntts,
                t,
                #[inline(always)]
                |v, t, vectors| {
                    radix4_schedule(
                        #[inline(always)]
                        |top, bot, k| butterfly_regs(v, top, bot, t[k], vectors),
                    );
                },
            );
        }
        #[inline]
        #[target_feature(enable = "vpclmulqdq", enable = "avx512f", enable = "avx512bw")]
        fn sweep_nospill(block: &mut [F64], src: Option<&[F64]>, t: &[F64; 3], quarter: usize, num_ntts: usize) {
            fused_sweep_avx512::<4, 3>(
                block,
                src,
                quarter,
                num_ntts,
                t,
                #[inline(always)]
                |v, t, vectors| {
                    radix4_schedule(
                        #[inline(always)]
                        |top, bot, k| butterfly_regs_nospill(v, top, bot, t[k], vectors),
                    );
                },
            );
        }
        // SAFETY: as in `butterfly_interleaved_fused_3layer`.
        if ((t[0].0 | t[1].0 | t[2].0) >> 60) == 0 {
            unsafe { sweep_nospill(block, src, t, quarter, num_ntts) }
        } else {
            unsafe { sweep(block, src, t, quarter, num_ntts) }
        }
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "vpclmulqdq",
        target_feature = "avx2",
        not(target_feature = "avx512f")
    ))]
    {
        #[inline]
        #[target_feature(enable = "vpclmulqdq", enable = "avx2")]
        fn sweep(block: &mut [F64], src: Option<&[F64]>, t: &[F64; 3], quarter: usize, num_ntts: usize) {
            avx2::fused_sweep::<4, 3>(
                block,
                src,
                quarter,
                num_ntts,
                t,
                #[inline(always)]
                |v, t| {
                    radix4_schedule(
                        #[inline(always)]
                        |top, bot, k| avx2::butterfly_regs(v, top, bot, t[k]),
                    );
                },
            );
        }
        // SAFETY: this code is compiled only where VPCLMULQDQ and AVX2 are enabled.
        unsafe { sweep(block, src, t, quarter, num_ntts) }
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "vpclmulqdq", target_feature = "avx512f"),
        all(
            target_arch = "x86_64",
            target_feature = "vpclmulqdq",
            target_feature = "avx2",
            not(target_feature = "avx512f")
        )
    )))]
    fused_rows::<4>(block, src, quarter, num_ntts, |src, rows| {
        radix4_butterflies(src, rows, t)
    });
}

/// The four butterflies of one radix-4 row group.
#[cfg(not(any(
    all(target_arch = "x86_64", target_feature = "vpclmulqdq", target_feature = "avx512f"),
    all(
        target_arch = "x86_64",
        target_feature = "vpclmulqdq",
        target_feature = "avx2",
        not(target_feature = "avx512f")
    )
)))]
#[inline(always)]
fn radix4_butterflies(src: Option<[&[F64]; 4]>, rows: &mut [&mut [F64]; 4], t: &[F64; 3]) {
    copy_rows(src, rows);
    radix4_schedule(|top, bot, k| butterfly_rows(rows, top, bot, t[k]));
}

#[inline]
pub(super) fn butterfly_interleaved_block(block: &mut [F64], twiddle: F64, block_size_half: usize, num_ntts: usize) {
    let half_offset = block_size_half * num_ntts;
    let (top, bot) = block.split_at_mut(half_offset);
    for r in 0..block_size_half {
        let off = r * num_ntts;
        butterfly_lanes(&mut top[off..off + num_ntts], &mut bot[off..off + num_ntts], twiddle);
    }
}

/// Butterfly all `num_ntts` lanes of one (top row, bottom row) pair with a
/// shared twiddle: new_u = u + v*t; new_v = v + new_u.
///
/// On NEON this processes eight lanes per iteration, and the scalar path handles the rest.
#[inline]
fn butterfly_lanes(top: &mut [F64], bot: &mut [F64], twiddle: F64) {
    debug_assert_eq!(top.len(), bot.len());
    // The lanes the vector kernels cover; the scalar loop at the end takes the rest.
    let done: usize;
    // Every layer's block 0 has twiddle zero: the butterfly is then `v' = v + u`, no product.
    if twiddle == F64::ZERO {
        for (v, &u) in bot.iter_mut().zip(top.iter()) {
            *v += u;
        }
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "vpclmulqdq", target_feature = "avx512f"))]
    {
        // SAFETY: this code is compiled only where VPCLMULQDQ and AVX-512F are enabled, and `primitives`
        // refuses to build there without the AVX-512BW the kernel adds.
        unsafe { butterfly_lanes_avx512(top, bot, twiddle.0) };
        done = top.len();
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "pclmulqdq",
        target_feature = "avx2",
        not(all(target_feature = "vpclmulqdq", target_feature = "avx512f"))
    ))]
    {
        // SAFETY: this code is compiled only where PCLMULQDQ and AVX2 are enabled, and every such
        // machine runs the kernel's features.
        unsafe { butterfly_lanes_avx2(top, bot, twiddle.0) };
        done = top.len();
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    {
        // SAFETY: the aes target feature is enabled at compile time, and NEON is in the aarch64 baseline.
        done = unsafe { butterfly_lanes_neon(top, bot, twiddle.0) };
    }
    #[cfg(not(any(
        all(target_arch = "aarch64", target_feature = "aes"),
        all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx2")
    )))]
    {
        done = 0;
    }
    for lane in done..top.len() {
        let v = bot[lane];
        let new_u = top[lane] + v * twiddle;
        top[lane] = new_u;
        bot[lane] = v + new_u;
    }
}

/// The transpose of [`butterfly_lanes`]: `s = u + v; u' = s; v' = s * t + v` over a pair of rows.
pub(crate) fn transpose_butterfly_lanes(top: &mut [F64], bot: &mut [F64], twiddle: F64) {
    debug_assert_eq!(top.len(), bot.len());
    #[cfg(all(target_arch = "x86_64", target_feature = "vpclmulqdq", target_feature = "avx512f"))]
    // SAFETY: as in `butterfly_lanes`.
    unsafe {
        transpose_butterfly_lanes_avx512(top, bot, twiddle.0)
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "vpclmulqdq",
        target_feature = "avx2",
        not(target_feature = "avx512f")
    ))]
    // SAFETY: this code is compiled only where VPCLMULQDQ and AVX2 are enabled.
    unsafe {
        avx2::transpose_butterfly_lanes(top, bot, twiddle.0)
    }
    // One pass beats routing through the forward vector kernel, whose two extra XOR passes cost more here.
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "vpclmulqdq", target_feature = "avx512f"),
        all(
            target_arch = "x86_64",
            target_feature = "vpclmulqdq",
            target_feature = "avx2",
            not(target_feature = "avx512f")
        )
    )))]
    for (u, v) in top.iter_mut().zip(bot.iter_mut()) {
        let s = *u + *v;
        *u = s;
        *v += s * twiddle;
    }
}

/// [`butterfly_lanes_avx512`] at half the width, for a machine with AVX2 but not both
/// VPCLMULQDQ and AVX-512.
///
/// A tail of fewer than four lanes goes through a zero-padded vector, where the butterfly of zeros is zero.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "pclmulqdq",
    target_feature = "avx2",
    not(all(target_feature = "vpclmulqdq", target_feature = "avx512f"))
))]
#[inline]
#[target_feature(enable = "pclmulqdq", enable = "avx2")]
#[cfg_attr(target_feature = "vpclmulqdq", target_feature(enable = "vpclmulqdq"))]
fn butterfly_lanes_avx2(top: &mut [F64], bot: &mut [F64], twiddle: u64) {
    use core::arch::x86_64::*;
    use primitives::{load_at, store_at};

    let vectors = top.len() / 4;
    for i in 0..vectors {
        let (new_u, new_v) = butterfly_ymm(load_at(top, 4 * i), load_at(bot, 4 * i), twiddle);
        store_at(top, 4 * i, new_u);
        store_at(bot, 4 * i, new_v);
    }
    let tail = top.len() - 4 * vectors;
    if tail != 0 {
        let (mut u, mut v) = ([F64::ZERO; 4], [F64::ZERO; 4]);
        u[..tail].copy_from_slice(&top[4 * vectors..]);
        v[..tail].copy_from_slice(&bot[4 * vectors..]);
        let (new_u, new_v) = butterfly_ymm(load_at::<_, __m256i>(&u, 0), load_at::<_, __m256i>(&v, 0), twiddle);
        store_at(&mut u, 0, new_u);
        store_at(&mut v, 0, new_v);
        top[4 * vectors..].copy_from_slice(&u[..tail]);
        bot[4 * vectors..].copy_from_slice(&v[..tail]);
    }
}

/// Four butterflies `u' = u + v * t`, `v' = v + u'` in registers: the products one per 128-bit
/// lane, even lanes then odd lanes as in `mul_xor_avx512`, then one shift-and-XOR reduction.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "pclmulqdq",
    target_feature = "avx2",
    not(all(target_feature = "vpclmulqdq", target_feature = "avx512f"))
))]
#[inline]
#[target_feature(enable = "pclmulqdq", enable = "avx2")]
#[cfg_attr(target_feature = "vpclmulqdq", target_feature(enable = "vpclmulqdq"))]
fn butterfly_ymm(
    u: core::arch::x86_64::__m256i,
    v: core::arch::x86_64::__m256i,
    twiddle: u64,
) -> (core::arch::x86_64::__m256i, core::arch::x86_64::__m256i) {
    use core::arch::x86_64::*;
    use primitives::field::gf2_64x2::x86_64::reduce_halves256;

    #[cfg(target_feature = "vpclmulqdq")]
    let (even, odd) = {
        let tw = _mm256_set1_epi64x(twiddle as i64);
        (
            _mm256_clmulepi64_epi128::<0x00>(v, tw),
            _mm256_clmulepi64_epi128::<0x11>(v, tw),
        )
    };
    // Four 128-bit multiplies; immediate bit 0 picks the qword of `v`.
    #[cfg(not(target_feature = "vpclmulqdq"))]
    let (even, odd) = {
        let tw = _mm_cvtsi64_si128(twiddle as i64);
        let (v01, v23) = (_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
        (
            _mm256_set_m128i(
                _mm_clmulepi64_si128::<0x00>(v23, tw),
                _mm_clmulepi64_si128::<0x00>(v01, tw),
            ),
            _mm256_set_m128i(
                _mm_clmulepi64_si128::<0x01>(v23, tw),
                _mm_clmulepi64_si128::<0x01>(v01, tw),
            ),
        )
    };
    let new_u = _mm256_xor_si256(u, reduce_halves256(even, odd));
    (new_u, _mm256_xor_si256(v, new_u))
}

/// The butterflies of one row pair that the NEON kernel covers: whole groups of eight lanes.
/// Returns how many lanes it did.
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[inline]
#[target_feature(enable = "neon,aes")]
fn butterfly_lanes_neon(top: &mut [F64], bot: &mut [F64], twiddle: u64) -> usize {
    let lanes = top.len() / 8 * 8;
    for (top, bot) in top
        .as_chunks_mut::<8>()
        .0
        .iter_mut()
        .zip(bot.as_chunks_mut::<8>().0.iter_mut())
    {
        butterfly_lanes_neon_8(top, bot, twiddle);
    }
    lanes
}

/// Eight F64 butterflies as four independent NEON lane-pair reductions.
/// Loading all four bottom vectors before reducing them gives the out-of-order
/// core four independent PMULL chains to schedule, while one call amortizes
/// loop control and the duplicated twiddle/reduction constants over 8 lanes.
///
/// `top` and `bot` are eight words each.
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[inline]
#[target_feature(enable = "neon,aes")]
fn butterfly_lanes_neon_8(top: &mut [F64], bot: &mut [F64], twiddle: u64) {
    use core::arch::aarch64::*;
    use primitives::field::gf2_64::aarch64::{pmull, pmull_hi, reduce_pair_pmull4};
    use primitives::{load_at, store_at};

    let v: [uint64x2_t; 4] = std::array::from_fn(|i| load_at(bot, 2 * i));
    let tw = vdupq_n_u64(twiddle);
    for i in 0..4 {
        // SAFETY: the function carries the aes target feature the helpers need.
        let prod = unsafe { reduce_pair_pmull4(pmull(vgetq_lane_u64::<0>(v[i]), twiddle), pmull_hi(v[i], tw)) };
        let new_u = veorq_u64(load_at(top, 2 * i), prod);
        store_at(top, 2 * i, new_u);
        store_at(bot, 2 * i, veorq_u64(v[i], new_u));
    }
}

/// `u ^ v * tw` in each of the eight 64-bit lanes of an AVX-512 register, for the two kernels below.
///
/// The even and odd lanes' products land one per 128-bit lane, and `reduce_halves_xor512` fuses the reduction
/// with `^ u` via `vpternlogq $0x96` rather than two more carry-less multiplies, the scarce unit on Zen 4/5.
#[cfg(all(target_arch = "x86_64", target_feature = "vpclmulqdq", target_feature = "avx512f"))]
#[inline]
#[target_feature(enable = "vpclmulqdq", enable = "avx512f", enable = "avx512bw")]
fn mul_xor_avx512(
    u: core::arch::x86_64::__m512i,
    v: core::arch::x86_64::__m512i,
    tw: core::arch::x86_64::__m512i,
) -> core::arch::x86_64::__m512i {
    use core::arch::x86_64::*;
    use primitives::field::gf2_64x2::x86_64::reduce_halves_xor512;

    let even = _mm512_clmulepi64_epi128::<0x00>(v, tw);
    let odd = _mm512_clmulepi64_epi128::<0x11>(v, tw);
    reduce_halves_xor512(u, even, odd)
}

/// Spill-free [`mul_xor_avx512`] when `deg(tw) <= 59` (`tw < 2^60`), so `hi >> 60 == 0` identically.
#[cfg(all(target_arch = "x86_64", target_feature = "vpclmulqdq", target_feature = "avx512f"))]
#[inline]
#[target_feature(enable = "vpclmulqdq", enable = "avx512f", enable = "avx512bw")]
fn mul_xor_nospill_avx512(
    u: core::arch::x86_64::__m512i,
    v: core::arch::x86_64::__m512i,
    tw: core::arch::x86_64::__m512i,
) -> core::arch::x86_64::__m512i {
    use core::arch::x86_64::*;
    use primitives::field::gf2_64x2::x86_64::reduce_halves_xor_nospill512;

    let even = _mm512_clmulepi64_epi128::<0x00>(v, tw);
    let odd = _mm512_clmulepi64_epi128::<0x11>(v, tw);
    reduce_halves_xor_nospill512(u, even, odd)
}

/// The butterflies of a pair of equal-length rows with a shared twiddle, eight lanes per AVX-512 register.
///
/// The last register is masked to the row's end.
#[cfg(all(target_arch = "x86_64", target_feature = "vpclmulqdq", target_feature = "avx512f"))]
#[inline]
#[target_feature(enable = "vpclmulqdq", enable = "avx512f", enable = "avx512bw")]
fn butterfly_lanes_avx512(top: &mut [F64], bot: &mut [F64], twiddle: u64) {
    use core::arch::x86_64::*;
    use primitives::simd::xor;

    let tw = _mm512_set1_epi64(twiddle as i64);
    // Butterfly top: u' = u + v * t. Bottom: v' = v + u'.
    if (twiddle >> 60) == 0 {
        pair_lanes_avx512(
            top,
            bot,
            #[inline(always)]
            |u, v| {
                let new_u = mul_xor_nospill_avx512(u, v, tw);
                (new_u, xor(v, new_u))
            },
        );
    } else {
        pair_lanes_avx512(
            top,
            bot,
            #[inline(always)]
            |u, v| {
                let new_u = mul_xor_avx512(u, v, tw);
                (new_u, xor(v, new_u))
            },
        );
    }
}

/// Map `op(u, v)` over a pair of equal-length rows, eight lanes per AVX-512 register, and store its two results.
///
/// The last register is masked to the rows' end.
#[cfg(all(target_arch = "x86_64", target_feature = "vpclmulqdq", target_feature = "avx512f"))]
#[inline]
#[target_feature(enable = "vpclmulqdq", enable = "avx512f", enable = "avx512bw")]
fn pair_lanes_avx512(top: &mut [F64], bot: &mut [F64], op: impl Fn(__m512i, __m512i) -> (__m512i, __m512i)) {
    use primitives::simd::{load_prefix, store_prefix};

    let step = |top: &mut [F64], bot: &mut [F64], i: usize, n: usize| {
        let (new_top, new_bot) = op(load_prefix(top, i, n), load_prefix(bot, i, n));
        store_prefix(top, i, n, new_top);
        store_prefix(bot, i, n, new_bot);
    };
    let vectors = top.len() / 8;
    for i in 0..vectors {
        step(top, bot, i, 8);
    }
    let tail = top.len() - 8 * vectors;
    if tail > 0 {
        step(top, bot, vectors, tail);
    }
}

/// Eight-lane vectors of every row that a register kernel keeps in flight.
///
/// One vector's butterflies form a dependent chain, so a second vector covers its latency.
#[cfg(all(target_arch = "x86_64", target_feature = "vpclmulqdq", target_feature = "avx512f"))]
const LANE_VECTORS: usize = 2;

/// A broadcast twiddle, and whether it is zero: the butterfly is then `v' = v + u`, with no product.
#[cfg(all(target_arch = "x86_64", target_feature = "vpclmulqdq", target_feature = "avx512f"))]
type Twiddle = (core::arch::x86_64::__m512i, bool);

/// The vectors of `N` rows held in registers: `v[row][k]` is vector `k` of the row.
#[cfg(all(target_arch = "x86_64", target_feature = "vpclmulqdq", target_feature = "avx512f"))]
type RowVectors<const N: usize> = [[core::arch::x86_64::__m512i; LANE_VECTORS]; N];

/// Butterfly rows `top` and `bot` of the first `vectors` vectors in flight.
#[cfg(all(target_arch = "x86_64", target_feature = "vpclmulqdq", target_feature = "avx512f"))]
#[inline]
#[target_feature(enable = "vpclmulqdq", enable = "avx512f", enable = "avx512bw")]
fn butterfly_regs<const N: usize>(v: &mut RowVectors<N>, top: usize, bot: usize, (tw, zero): Twiddle, vectors: usize) {
    for k in 0..vectors {
        let (u, w) = (v[top][k], v[bot][k]);
        let new_u = if zero { u } else { mul_xor_avx512(u, w, tw) };
        v[top][k] = new_u;
        v[bot][k] = primitives::simd::xor(w, new_u);
    }
}

/// Spill-free [`butterfly_regs`] when `deg(tw) <= 59` (`tw < 2^60`).
#[cfg(all(target_arch = "x86_64", target_feature = "vpclmulqdq", target_feature = "avx512f"))]
#[inline]
#[target_feature(enable = "vpclmulqdq", enable = "avx512f", enable = "avx512bw")]
fn butterfly_regs_nospill<const N: usize>(
    v: &mut RowVectors<N>,
    top: usize,
    bot: usize,
    (tw, zero): Twiddle,
    vectors: usize,
) {
    for k in 0..vectors {
        let (u, w) = (v[top][k], v[bot][k]);
        let new_u = if zero { u } else { mul_xor_nospill_avx512(u, w, tw) };
        v[top][k] = new_u;
        v[bot][k] = primitives::simd::xor(w, new_u);
    }
}

/// Runs `kernel` on `N` equal-length rows held in registers, [`LANE_VECTORS`] eight-lane vectors of every row at a time.
///
/// - The vectors load from `src`, or from `rows` when there is none, and store to `rows`.
/// - A vector is loaded and stored once, however many butterflies `kernel` applies to it.
/// - The kernel orders its butterflies breadth-first, so the vectors in flight hide each other's latency.
/// - The kernel runs on the first `vectors` vectors it is handed: all of them, but in the last chunk only those
///   that hold lanes. Their lanes past the row's end load as zeros and are not stored.
#[cfg(all(target_arch = "x86_64", target_feature = "vpclmulqdq", target_feature = "avx512f"))]
#[inline]
#[target_feature(enable = "vpclmulqdq", enable = "avx512f", enable = "avx512bw")]
fn fused_lanes_avx512<const N: usize, const T: usize>(
    src: Option<[&[F64]; N]>,
    rows: &mut [&mut [F64]; N],
    twiddles: &[F64; T],
    kernel: impl Fn(&mut RowVectors<N>, &[Twiddle; T], usize),
) {
    use core::arch::x86_64::*;
    use primitives::simd::{load, load_prefix, store, store_prefix};

    const CHUNK: usize = 8 * LANE_VECTORS;
    let len = rows[0].len();
    debug_assert!(rows.iter().all(|row| row.len() == len));
    debug_assert!(src.iter().flatten().all(|row| row.len() == len));
    let tw = twiddles.map(|t| (_mm512_set1_epi64(t.0 as i64), t == F64::ZERO));
    let mut lane = 0;
    while lane + CHUNK <= len {
        // The chunk of every row, as arrays: the loads and stores below need no bounds check of their own.
        let chunks: [&mut [F64; CHUNK]; N] = rows
            .each_mut()
            .map(|row| (&mut row[lane..lane + CHUNK]).try_into().unwrap());
        let mut v: RowVectors<N> = match &src {
            Some(src) => std::array::from_fn(|i| {
                let from: &[F64; CHUNK] = src[i][lane..lane + CHUNK].try_into().unwrap();
                std::array::from_fn(|k| load(from, k))
            }),
            None => std::array::from_fn(|i| std::array::from_fn(|k| load(&*chunks[i], k))),
        };
        kernel(&mut v, &tw, LANE_VECTORS);
        for i in 0..N {
            for k in 0..LANE_VECTORS {
                store(chunks[i], k, v[i][k]);
            }
        }
        lane += CHUNK;
    }
    if lane < len {
        let reg = lane / 8;
        // The lanes of vector `k` of the short chunk: all eight, or the row's last few.
        let n = |k: usize| (len - lane - 8 * k).min(8);
        let vectors = (len - lane).div_ceil(8);
        let mut v: RowVectors<N> = std::array::from_fn(|i| {
            std::array::from_fn(|k| match &src {
                _ if k >= vectors => _mm512_setzero_si512(),
                Some(src) => load_prefix(src[i], reg + k, n(k)),
                None => load_prefix(&*rows[i], reg + k, n(k)),
            })
        });
        // Each count is its own call, so the kernel's loops over the vectors unroll.
        match vectors {
            1 => kernel(&mut v, &tw, 1),
            _ => kernel(&mut v, &tw, LANE_VECTORS),
        }
        for i in 0..N {
            for k in 0..vectors {
                store_prefix(rows[i], reg + k, n(k), v[i][k]);
            }
        }
    }
}

/// Butterfly rows `top` and `bot`, computing only the live output(s) (`need_top`, `need_bot`).
#[cfg(all(target_arch = "x86_64", target_feature = "vpclmulqdq", target_feature = "avx512f"))]
#[inline]
#[target_feature(enable = "vpclmulqdq", enable = "avx512f", enable = "avx512bw")]
fn butterfly_half<const N: usize>(
    v: &mut RowVectors<N>,
    top: usize,
    bot: usize,
    tw: Twiddle,
    tw1: Twiddle,
    need_top: bool,
    need_bot: bool,
    vectors: usize,
) {
    if need_top && need_bot {
        butterfly_regs(v, top, bot, tw, vectors);
    } else if need_top {
        if !tw.1 {
            for k in 0..vectors {
                v[top][k] = mul_xor_avx512(v[top][k], v[bot][k], tw.0);
            }
        }
    } else if need_bot {
        if tw.1 {
            for k in 0..vectors {
                v[bot][k] = primitives::simd::xor(v[top][k], v[bot][k]);
            }
        } else if tw1.1 {
            for k in 0..vectors {
                v[bot][k] = v[top][k];
            }
        } else {
            for k in 0..vectors {
                v[bot][k] = mul_xor_avx512(v[top][k], v[bot][k], tw1.0);
            }
        }
    }
}

/// Spill-free [`butterfly_half`] when `deg(tw) <= 59` (`tw < 2^60`).
///
/// Since `tw1 = tw ^ 1` flips only bit 0, `(tw1 >> 60) == (tw >> 60) == 0` holds identically,
/// so both `tw` and `tw1` satisfy `deg <= 59` and `mul_xor_nospill_avx512` is bit-exact.
#[cfg(all(target_arch = "x86_64", target_feature = "vpclmulqdq", target_feature = "avx512f"))]
#[inline]
#[target_feature(enable = "vpclmulqdq", enable = "avx512f", enable = "avx512bw")]
fn butterfly_half_nospill<const N: usize>(
    v: &mut RowVectors<N>,
    top: usize,
    bot: usize,
    tw: Twiddle,
    tw1: Twiddle,
    need_top: bool,
    need_bot: bool,
    vectors: usize,
) {
    if need_top && need_bot {
        butterfly_regs_nospill(v, top, bot, tw, vectors);
    } else if need_top {
        if !tw.1 {
            for k in 0..vectors {
                v[top][k] = mul_xor_nospill_avx512(v[top][k], v[bot][k], tw.0);
            }
        }
    } else if need_bot {
        if tw.1 {
            for k in 0..vectors {
                v[bot][k] = primitives::simd::xor(v[top][k], v[bot][k]);
            }
        } else if tw1.1 {
            for k in 0..vectors {
                v[bot][k] = v[top][k];
            }
        } else {
            for k in 0..vectors {
                v[bot][k] = mul_xor_nospill_avx512(v[top][k], v[bot][k], tw1.0);
            }
        }
    }
}

/// Compile-time selector between [`butterfly_half_nospill`] and [`butterfly_half`].
#[cfg(all(target_arch = "x86_64", target_feature = "vpclmulqdq", target_feature = "avx512f"))]
#[inline]
#[target_feature(enable = "vpclmulqdq", enable = "avx512f", enable = "avx512bw")]
fn butterfly_half_opt<const N: usize, const NOSPILL: bool>(
    v: &mut RowVectors<N>,
    top: usize,
    bot: usize,
    tw: Twiddle,
    tw1: Twiddle,
    need_top: bool,
    need_bot: bool,
    vectors: usize,
) {
    if NOSPILL {
        butterfly_half_nospill(v, top, bot, tw, tw1, need_top, need_bot, vectors);
    } else {
        butterfly_half(v, top, bot, tw, tw1, need_top, need_bot, vectors);
    }
}

/// Masked variant of [`fused_lanes_avx512`] that stores only slabs with `(mask >> i) & 1 != 0`.
#[cfg(all(target_arch = "x86_64", target_feature = "vpclmulqdq", target_feature = "avx512f"))]
#[inline]
#[target_feature(enable = "vpclmulqdq", enable = "avx512f", enable = "avx512bw")]
fn fused_lanes_avx512_masked<const N: usize, const T: usize>(
    src: Option<[&[F64]; N]>,
    rows: &mut [&mut [F64]; N],
    twiddles: &[F64; T],
    mask: u8,
    kernel: impl Fn(&mut RowVectors<N>, &[Twiddle; T], &[Twiddle; T], usize),
) {
    use core::arch::x86_64::*;
    use primitives::simd::{load, load_prefix, store, store_prefix};

    const CHUNK: usize = 8 * LANE_VECTORS;
    let len = rows[0].len();
    debug_assert!(rows.iter().all(|row| row.len() == len));
    debug_assert!(src.iter().flatten().all(|row| row.len() == len));
    let tw = twiddles.map(|t| (_mm512_set1_epi64(t.0 as i64), t == F64::ZERO));
    let tw1 = twiddles.map(|t| {
        let t1 = t + F64::ONE;
        (_mm512_set1_epi64(t1.0 as i64), t1 == F64::ZERO)
    });
    let mut lane = 0;
    while lane + CHUNK <= len {
        let chunks: [&mut [F64; CHUNK]; N] = rows
            .each_mut()
            .map(|row| (&mut row[lane..lane + CHUNK]).try_into().unwrap());
        let mut v: RowVectors<N> = match &src {
            Some(src) => std::array::from_fn(|i| {
                let from: &[F64; CHUNK] = src[i][lane..lane + CHUNK].try_into().unwrap();
                std::array::from_fn(|k| load(from, k))
            }),
            None => std::array::from_fn(|i| std::array::from_fn(|k| load(&*chunks[i], k))),
        };
        kernel(&mut v, &tw, &tw1, LANE_VECTORS);
        for i in 0..N {
            if (mask >> i) & 1 != 0 {
                for k in 0..LANE_VECTORS {
                    store(chunks[i], k, v[i][k]);
                }
            }
        }
        lane += CHUNK;
    }
    if lane < len {
        let reg = lane / 8;
        let n = |k: usize| (len - lane - 8 * k).min(8);
        let vectors = (len - lane).div_ceil(8);
        let mut v: RowVectors<N> = std::array::from_fn(|i| {
            std::array::from_fn(|k| match &src {
                _ if k >= vectors => _mm512_setzero_si512(),
                Some(src) => load_prefix(src[i], reg + k, n(k)),
                None => load_prefix(&*rows[i], reg + k, n(k)),
            })
        });
        match vectors {
            1 => kernel(&mut v, &tw, &tw1, 1),
            _ => kernel(&mut v, &tw, &tw1, LANE_VECTORS),
        }
        for i in 0..N {
            if (mask >> i) & 1 != 0 {
                for k in 0..vectors {
                    store_prefix(rows[i], reg + k, n(k), v[i][k]);
                }
            }
        }
    }
}

/// [`butterfly_lanes_avx512`] transposed: `s = u + v; u' = s; v' = s * t + v`.
#[cfg(all(target_arch = "x86_64", target_feature = "vpclmulqdq", target_feature = "avx512f"))]
#[inline]
#[target_feature(enable = "vpclmulqdq", enable = "avx512f", enable = "avx512bw")]
fn transpose_butterfly_lanes_avx512(top: &mut [F64], bot: &mut [F64], twiddle: u64) {
    use core::arch::x86_64::*;
    use primitives::simd::xor;

    let tw = _mm512_set1_epi64(twiddle as i64);
    pair_lanes_avx512(
        top,
        bot,
        #[inline(always)]
        |u, v| {
            let s = xor(u, v);
            (s, mul_xor_avx512(v, s, tw))
        },
    );
}

/// The AVX-512 register kernels at half the width, for a machine with VPCLMULQDQ but no AVX-512.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "vpclmulqdq",
    target_feature = "avx2",
    not(target_feature = "avx512f")
))]
mod avx2 {
    use core::arch::x86_64::*;

    use primitives::field::F64;
    use primitives::field::gf2_64x2::x86_64::reduce_halves256;
    use primitives::{load_at, store_at};

    use super::fused_rows;

    /// Four-lane vectors of every row that a register kernel keeps in flight, as on AVX-512.
    const LANE_VECTORS: usize = 2;

    /// A broadcast twiddle, and whether it is zero: the butterfly is then `v' = v + u`, with no product.
    pub(super) type Twiddle = (__m256i, bool);

    /// The vectors of `N` rows held in registers: `v[row][k]` is vector `k` of the row.
    pub(super) type RowVectors<const N: usize> = [[__m256i; LANE_VECTORS]; N];

    /// `u ^ v * tw` in each of the four lanes, as `mul_xor_avx512`.
    #[inline]
    #[target_feature(enable = "vpclmulqdq", enable = "avx2")]
    fn mul_xor(u: __m256i, v: __m256i, tw: __m256i) -> __m256i {
        let even = _mm256_clmulepi64_epi128::<0x00>(v, tw);
        let odd = _mm256_clmulepi64_epi128::<0x11>(v, tw);
        _mm256_xor_si256(u, reduce_halves256(even, odd))
    }

    /// Words `4i..4i + n` of `src`, then zeros.
    ///
    /// A short tail goes through a padded copy rather than `vpmaskmovq`, which AMD lets fault on masked-out words.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn load_prefix(src: &[F64], i: usize, n: usize) -> __m256i {
        if n == 0 {
            return _mm256_setzero_si256();
        }
        assert!(n <= 4 && 4 * i + n <= src.len());
        if n == 4 {
            return load_at(src, 4 * i);
        }
        let mut words = [F64::ZERO; 4];
        words[..n].copy_from_slice(&src[4 * i..4 * i + n]);
        load_at(&words, 0)
    }

    /// Store the first `n` words of `v` at word `4i` of `dst`, as [`load_prefix`] reads them.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn store_prefix(dst: &mut [F64], i: usize, n: usize, v: __m256i) {
        if n == 0 {
            return;
        }
        assert!(n <= 4 && 4 * i + n <= dst.len());
        if n == 4 {
            return store_at(dst, 4 * i, v);
        }
        let mut words = [F64::ZERO; 4];
        store_at(&mut words, 0, v);
        dst[4 * i..4 * i + n].copy_from_slice(&words[..n]);
    }

    /// Butterfly rows `top` and `bot` of every vector in flight.
    #[inline]
    #[target_feature(enable = "vpclmulqdq", enable = "avx2")]
    pub(super) fn butterfly_regs<const N: usize>(v: &mut RowVectors<N>, top: usize, bot: usize, (tw, zero): Twiddle) {
        for k in 0..LANE_VECTORS {
            let (u, w) = (v[top][k], v[bot][k]);
            let new_u = if zero { u } else { mul_xor(u, w, tw) };
            v[top][k] = new_u;
            v[bot][k] = _mm256_xor_si256(w, new_u);
        }
    }

    /// The sweep of [`fused_rows`] with `kernel` on registers: [`fused_lanes`] for each row group.
    #[inline]
    #[target_feature(enable = "vpclmulqdq", enable = "avx2")]
    pub(super) fn fused_sweep<const N: usize, const T: usize>(
        block: &mut [F64],
        src: Option<&[F64]>,
        stride_rows: usize,
        num_ntts: usize,
        twiddles: &[F64; T],
        kernel: impl Fn(&mut RowVectors<N>, &[Twiddle; T]),
    ) {
        fused_rows::<N>(block, src, stride_rows, num_ntts, |src, rows| {
            fused_lanes(
                src,
                rows,
                twiddles,
                #[inline(always)]
                |v, t| kernel(v, t),
            )
        });
    }

    /// `fused_lanes_avx512` at half the width: [`LANE_VECTORS`] four-lane vectors of every row at a time.
    #[inline]
    #[target_feature(enable = "vpclmulqdq", enable = "avx2")]
    fn fused_lanes<const N: usize, const T: usize>(
        src: Option<[&[F64]; N]>,
        rows: &mut [&mut [F64]; N],
        twiddles: &[F64; T],
        kernel: impl Fn(&mut RowVectors<N>, &[Twiddle; T]),
    ) {
        const CHUNK: usize = 4 * LANE_VECTORS;
        let len = rows[0].len();
        debug_assert!(rows.iter().all(|row| row.len() == len));
        debug_assert!(src.iter().flatten().all(|row| row.len() == len));
        let tw = twiddles.map(|t| (_mm256_set1_epi64x(t.0 as i64), t == F64::ZERO));
        let mut lane = 0;
        while lane + CHUNK <= len {
            let chunks: [&mut [F64; CHUNK]; N] = rows
                .each_mut()
                .map(|row| (&mut row[lane..lane + CHUNK]).try_into().unwrap());
            let mut v: RowVectors<N> = match &src {
                Some(src) => std::array::from_fn(|i| {
                    let from: &[F64; CHUNK] = src[i][lane..lane + CHUNK].try_into().unwrap();
                    std::array::from_fn(|k| load_at(from, 4 * k))
                }),
                None => std::array::from_fn(|i| std::array::from_fn(|k| load_at(&*chunks[i], 4 * k))),
            };
            kernel(&mut v, &tw);
            for i in 0..N {
                for k in 0..LANE_VECTORS {
                    store_at(chunks[i], 4 * k, v[i][k]);
                }
            }
            lane += CHUNK;
        }
        if lane < len {
            let reg = lane / 4;
            // The lanes of vector `k` of the short chunk: all four, the row's last few, or none.
            let n = |k: usize| len.saturating_sub(lane + 4 * k).min(4);
            let mut v: RowVectors<N> = std::array::from_fn(|i| {
                std::array::from_fn(|k| match &src {
                    Some(src) => load_prefix(src[i], reg + k, n(k)),
                    None => load_prefix(&*rows[i], reg + k, n(k)),
                })
            });
            kernel(&mut v, &tw);
            for i in 0..N {
                for k in 0..LANE_VECTORS {
                    store_prefix(rows[i], reg + k, n(k), v[i][k]);
                }
            }
        }
    }

    /// `transpose_butterfly_lanes_avx512` at half the width: `s = u + v; u' = s; v' = s * t + v`.
    #[inline]
    #[target_feature(enable = "vpclmulqdq", enable = "avx2")]
    pub(super) fn transpose_butterfly_lanes(top: &mut [F64], bot: &mut [F64], twiddle: u64) {
        let tw = _mm256_set1_epi64x(twiddle as i64);
        let vectors = top.len() / 4;
        for i in 0..vectors {
            let (u, v): (__m256i, __m256i) = (load_at(top, 4 * i), load_at(bot, 4 * i));
            let s = _mm256_xor_si256(u, v);
            store_at(top, 4 * i, s);
            store_at(bot, 4 * i, mul_xor(v, s, tw));
        }
        let tail = top.len() - 4 * vectors;
        if tail > 0 {
            let (u, v) = (load_prefix(top, vectors, tail), load_prefix(bot, vectors, tail));
            let s = _mm256_xor_si256(u, v);
            store_prefix(top, vectors, tail, s);
            store_prefix(bot, vectors, tail, mul_xor(v, s, tw));
        }
    }
}

#[cfg(test)]
mod pack11_kernels_tests {
    use super::*;
    use crate::ntt::twiddles::AdditiveNttF64;

    fn next_u64(s: &mut u64) -> u64 {
        *s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = *s;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[test]
    fn pack11_masked_nospill_matches_baseline_across_dims_and_masks() {
        let mut seed = 0x1107_3002_a55a_beefu64;
        // Verify twiddle invariant `tw1 = tw ^ 1 => (tw1 >> 60) == (tw >> 60)` and
        // bit-exact equivalence across dim=20..=25, bottom & top layers, and diverse masks.
        for dim in [17usize, 20, 22, 24, 25] {
            let ntt = AdditiveNttF64::standard(dim);
            // Bottom two layers are always 100% deg <= 59 on standard NTTs.
            for block in [0usize, 1, 7, 19, (1usize << (dim - 3)) - 1] {
                let tw_last = ntt.twiddle(dim - 1, block);
                let tw_prev = ntt.twiddle(dim - 2, block >> 1);
                assert_eq!(tw_last.0 >> 60, 0, "dim={dim} L=dim-1 block={block}");
                assert_eq!((tw_last + F64::ONE).0 >> 60, 0);
                assert_eq!(tw_prev.0 >> 60, 0, "dim={dim} L=dim-2");
                assert_eq!((tw_prev + F64::ONE).0 >> 60, 0);
            }
            for &num_ntts in &[16usize, 29, 32, 58] {
                let eighth = 2usize;
                let n8 = 8 * eighth * num_ntts;
                let src8: Vec<F64> = (0..n8).map(|_| F64(next_u64(&mut seed))).collect();
                for &(layer, block) in &[(0usize, 0usize), (dim - 3, 0), (dim - 3, 3), (dim - 3, 17)] {
                    let t = ntt.radix8(layer, block);
                    let mut full = src8.clone();
                    butterfly_interleaved_fused_3layer(&mut full, None, &t, eighth, num_ntts);
                    for &mask in &[0x01u8, 0x05, 0x18, 0x33, 0x73, 0x80, 0xfe, 0xff] {
                        let mut base = vec![F64(0xdead_beef_cafe_babe); n8];
                        let mut fast = vec![F64(0xdead_beef_cafe_babe); n8];
                        butterfly_interleaved_fused_3layer_masked_with(
                            &mut base,
                            Some(&src8),
                            &t,
                            eighth,
                            num_ntts,
                            mask,
                            false,
                        );
                        butterfly_interleaved_fused_3layer_masked_with(
                            &mut fast,
                            Some(&src8),
                            &t,
                            eighth,
                            num_ntts,
                            mask,
                            true,
                        );
                        let slab = eighth * num_ntts;
                        for s in 0..8 {
                            if (mask >> s) & 1 != 0 {
                                assert_eq!(
                                    &fast[s * slab..(s + 1) * slab],
                                    &full[s * slab..(s + 1) * slab],
                                    "3layer_masked fast vs full dim={dim} L={layer} mask={mask:#x} slab={s}"
                                );
                                assert_eq!(
                                    &fast[s * slab..(s + 1) * slab],
                                    &base[s * slab..(s + 1) * slab],
                                    "3layer_masked fast vs base dim={dim} L={layer} mask={mask:#x} slab={s}"
                                );
                            }
                        }
                    }
                }

                let quarter = 2usize;
                let n4 = 4 * quarter * num_ntts;
                let src4: Vec<F64> = (0..n4).map(|_| F64(next_u64(&mut seed))).collect();
                for &(layer, block) in &[(0usize, 0usize), (dim - 2, 0), (dim - 2, 5)] {
                    let t = [
                        ntt.twiddle(layer, block),
                        ntt.twiddle(layer + 1, 2 * block),
                        ntt.twiddle(layer + 1, 2 * block + 1),
                    ];
                    let mut full = src4.clone();
                    butterfly_interleaved_fused_2layer(&mut full, None, &t, quarter, num_ntts);
                    for &mask in &[0x01u8, 0x02, 0x06, 0x0a, 0x0e, 0x0f] {
                        let mut base = src4.clone();
                        let mut fast = src4.clone();
                        butterfly_interleaved_fused_2layer_masked_with(&mut base, None, &t, quarter, num_ntts, mask, false);
                        butterfly_interleaved_fused_2layer_masked_with(&mut fast, None, &t, quarter, num_ntts, mask, true);
                        let slab = quarter * num_ntts;
                        for s in 0..4 {
                            if (mask >> s) & 1 != 0 {
                                assert_eq!(
                                    &fast[s * slab..(s + 1) * slab],
                                    &full[s * slab..(s + 1) * slab],
                                    "2layer_masked fast vs full dim={dim} L={layer} mask={mask:#x} slab={s}"
                                );
                                assert_eq!(
                                    &fast[s * slab..(s + 1) * slab],
                                    &base[s * slab..(s + 1) * slab],
                                    "2layer_masked fast vs base dim={dim} L={layer} mask={mask:#x} slab={s}"
                                );
                            }
                        }
                    }
                }
            }
        }

        // Synthetic edge-case twiddles covering t=0 (tw.1), t=1 (tw1.1), deg<=59, and deg=63
        // across all (ns0, ns1, ns2) dispatch arms and tail vector counts (num_ntts = 1, 7, 13, 29).
        let synth7: [[F64; 7]; 5] = [
            [F64(0), F64(1), F64(0x0abc_def0_1234_5678), F64(1), F64(0), F64(0x0fff_ffff_ffff_ffff), F64(3)],
            [F64(1u64 << 63), F64(1), F64(7), F64(0), F64(1), F64(0x0123_4567_89ab_cdef), F64(0x0fff)],
            [F64(1), F64(0x0123), F64(0), F64(1u64 << 62), F64(1), F64(0), F64(1u64 << 60)],
            [F64(1u64 << 61), F64(1u64 << 63), F64(1u64 << 60), F64(1), F64(0), F64(0x0abc), F64(1)],
            [F64(1u64 << 63), F64(1u64 << 62), F64(1u64 << 61), F64(1u64 << 60), F64(1), F64(0), F64(7)],
        ];
        for &num_ntts in &[1usize, 7, 13, 29] {
            let eighth = 1usize;
            let n8 = 8 * eighth * num_ntts;
            let src8: Vec<F64> = (0..n8).map(|_| F64(next_u64(&mut seed))).collect();
            for t in &synth7 {
                let mut full = src8.clone();
                butterfly_interleaved_fused_3layer(&mut full, None, t, eighth, num_ntts);
                for &mask in &[0x01u8, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x55, 0xaa, 0x0f, 0xf0] {
                    let mut base = src8.clone();
                    let mut fast = src8.clone();
                    butterfly_interleaved_fused_3layer_masked_with(&mut base, None, t, eighth, num_ntts, mask, false);
                    butterfly_interleaved_fused_3layer_masked_with(&mut fast, None, t, eighth, num_ntts, mask, true);
                    let slab = eighth * num_ntts;
                    for s in 0..8 {
                        if (mask >> s) & 1 != 0 {
                            assert_eq!(&fast[s * slab..(s + 1) * slab], &full[s * slab..(s + 1) * slab]);
                            assert_eq!(&fast[s * slab..(s + 1) * slab], &base[s * slab..(s + 1) * slab]);
                        }
                    }
                }
            }
        }
    }
}
