// CREDIT: https://github.com/succinctlabs/flock (`build_eq`), MIT OR Apache-2.0.
//! Multilinear-extension utilities: the equality polynomial, single-variable
//! folding, and MLE evaluation. Truth tables are indexed little-endian (variable
//! `k` is bit `k`). Sumchecks here consume variables from either end, so folding
//! and `eq`-marginalization come in low and high variants. Committed data is
//! `K`-valued (`F64`) while randomness is `E`-valued (`F128`), so the first
//! fold of a committed table also lifts it into `E`.

use crate::field::{F64, F128, F128Unreduced, F128x8, Weights8, dot_base, dot_base4, dot_base8, mul4};

/// Multilinear interpolation in one variable over `E`: `lo + t·(lo+hi)`, the
/// char-2 form of `(1−t)·lo + t·hi`.
#[inline]
pub fn interp(lo: F128, hi: F128, t: F128) -> F128 {
    lo + t * (lo + hi)
}

/// Mixed interpolation: two `K` endpoints against an `E` parameter, one
/// `mul_base` (`lo + t·(lo+hi)` with `lo, hi ∈ K`).
#[inline]
pub fn interp_k(lo: F64, hi: F64, t: F128) -> F128 {
    F128::from(lo) + t.mul_base(lo + hi)
}

/// `eq(r, x) = ∏_i (1 + r_i + x_i)`. For Boolean `r`, this is the indicator
/// of `x = r`; for arbitrary `r`, it is the multilinear interpolation weight.
pub fn eq_eval(r: &[F128], x: &[F128]) -> F128 {
    debug_assert_eq!(r.len(), x.len());
    r.iter().zip(x).map(|(&ri, &xi)| F128::ONE + ri + xi).product()
}

/// The `eq(r, ·)` table over `n = r.len()` variables. See [`fill_eq_table`].
pub fn eq_table(r: &[F128]) -> Vec<F128> {
    // SAFETY: the fill writes every element before it reads any.
    unsafe { crate::filled_vec(1usize << r.len(), |eq| fill_eq_table(r, F128::ONE, eq)) }
}

/// The `eq(r, ·)` table, built on the calling thread.
pub fn eq_table_serial(r: &[F128]) -> Vec<F128> {
    // SAFETY: the fill writes every element before it reads any.
    unsafe { crate::filled_vec(1usize << r.len(), |eq| fill_eq_doubling(r, F128::ONE, eq)) }
}

/// Fill `out` with `seed * eq(r, .)`, in LSB-first order. The old contents of `out` are never read.
///
/// A small table doubles a level at a time on the calling thread.
///
/// A large one is a tensor product, written in one parallel pass:
///
/// ```text
///     out[h * 2^L + l] = high[h] * low[l],    low = eq(r[..L]),  high = seed * eq(r[L..])
/// ```
///
/// `low` stays in L1, so each entry costs one product and one store, with no level-by-level rereads.
/// A caller inside a dispatch must keep the table below `EQ_PAR_LEN`.
pub fn fill_eq_table(r: &[F128], seed: F128, out: &mut [F128]) {
    assert_eq!(out.len(), 1usize << r.len(), "out must have length 2^r.len()");
    if out.len() < EQ_PAR_LEN {
        return fill_eq_doubling(r, seed, out);
    }
    let (r_low, r_high) = r.split_at(EQ_LOW_VARS);
    let low = eq_table(r_low);
    let low8: Vec<F128x8> = low.as_chunks::<8>().0.iter().map(F128x8::from_array).collect();
    // SAFETY: the fill writes every element before it reads any.
    let high = unsafe { crate::filled_vec(1usize << r_high.len(), |high| fill_eq_table(r_high, seed, high)) };
    let rows = parallel::recommended_chunk_size(high.len());
    parallel::chunks_mut(out, rows * low.len(), |c, chunk| {
        for (row, &w) in chunk.chunks_exact_mut(low.len()).zip(&high[c * rows..]) {
            let wv = F128x8::splat(w);
            for (dst, &src) in row.as_chunks_mut::<8>().0.iter_mut().zip(&low8) {
                *dst = (wv * src).to_array();
            }
        }
    });
}

/// Tables below this size are built on the calling thread.
const EQ_PAR_LEN: usize = 1 << 16;

/// The variables of the L1-resident factor of a large `eq` table.
const EQ_LOW_VARS: usize = 10;

/// The level-by-level `eq` build: each level writes the high half from the low half, then rewrites the low half.
///
/// In characteristic 2 the low child is the high child plus the parent, so each pair costs one product.
fn fill_eq_doubling(r: &[F128], seed: F128, out: &mut [F128]) {
    out[0] = seed;
    for (i, &rk) in r.iter().enumerate() {
        let half = 1usize << i;
        let (lo, hi) = out[..2 * half].split_at_mut(half);
        if half >= 8 {
            let rkv = F128x8::splat(rk);
            for (l, h) in lo.as_chunks_mut::<8>().0.iter_mut().zip(hi.as_chunks_mut::<8>().0) {
                let lv = F128x8::from_array(l);
                let p = rkv * lv;
                *h = p.to_array();
                *l = (lv + p).to_array();
            }
        } else if half == 4 {
            let l: &mut [F128; 4] = lo.try_into().unwrap();
            let h: &mut [F128; 4] = hi.try_into().unwrap();
            let p = mul4([rk; 4], *l);
            *h = p;
            for (l, p) in l.iter_mut().zip(p) {
                *l += p;
            }
        } else {
            for (l, h) in lo.iter_mut().zip(hi) {
                let p = *l * rk;
                *h = p;
                *l += p;
            }
        }
    }
}

/// Below this a parallel dispatch costs more than the fold it replaces.
const PAR_THRESHOLD: usize = 1 << 12;

/// The mixed fold: bind the lowest variable of a `K`-table to an
/// `E`-challenge, producing the `E`-table the remaining rounds fold. One
/// `mul_base` per output entry.
fn fold_low_k(table: &[F64], chi: F128) -> Vec<F128> {
    debug_assert_eq!(table.len() % 2, 0);
    (0..table.len() / 2)
        .map(|i| interp_k(table[2 * i], table[2 * i + 1], chi))
        .collect()
}

/// Marginalize the highest variable out of an `eq` table (in place), for a top-down sumcheck.
/// `eq(r, 0) + eq(r, 1) = 1`, so summing the two halves drops `r` with no multiplies.
pub fn shrink_eq_high(table: &mut Vec<F128>) {
    let half = table.len() / 2;
    {
        // Split once, so the loop pays no reload or bounds check.
        let (lo, hi) = (**table).split_at_mut(half);
        for (l, h) in lo.iter_mut().zip(&*hi) {
            *l += *h;
        }
    }
    table.truncate(half);
}

/// A polynomial at `point`, by Horner over its coefficients, constant first.
#[inline]
pub fn poly_eval(coeffs: &[F128], point: F128) -> F128 {
    coeffs.iter().rev().fold(F128::ZERO, |acc, &c| acc * point + c)
}

/// Evaluate the MLE of a `K`-valued truth table at an `E`-point (length `log2(len)`).
///
/// The `eq` weights factor into a low and a high table:
///
/// ```text
///     f(point) = sum_h eq(point_high, h) * sum_l eq(point_low, l) * f[h * 2^L + l]
/// ```
///
/// Each row's inner sum is one [`dot_base`] against the packed low table, reduced once.
/// The table is read once and never lifted into `E`.
pub fn mle_eval(table: &[F64], point: &[F128]) -> F128 {
    assert_eq!(table.len(), 1 << point.len());
    if point.len() < 3 {
        return match point.split_first() {
            None => F128::from(table[0]),
            Some((&p0, rest)) => fold_ladder(fold_low_k(table, p0), rest),
        };
    }
    let low_vars = point.len().min(MLE_LOW_VARS);
    let low = packed_eq(&point[..low_vars]);
    let rows = table
        .chunks_exact(1 << low_vars)
        .map(|row| dot_base(&low, row).reduce())
        .collect();
    fold_ladder(rows, &point[low_vars..])
}

/// [`mle_eval`] with the rows spread over the worker pool. A shorter `table` is zero past its end, which must be a
/// whole number of rows.
/// A caller already inside a dispatch must use [`mle_eval`] to avoid nesting.
pub fn mle_eval_par(table: &[F64], point: &[F128]) -> F128 {
    assert!(table.len() <= 1 << point.len());
    if table.len() == 1 << point.len() && table.len() < PAR_THRESHOLD {
        return mle_eval(table, point);
    }
    // Below three variables a whole number of rows is the full table, taken above, or none.
    if table.is_empty() {
        return F128::ZERO;
    }
    let low_vars = point.len().min(MLE_LOW_VARS);
    assert!(low_vars >= 3 && table.len().is_multiple_of(1 << low_vars));
    let low = packed_eq(&point[..low_vars]);
    let high = eq_table(&point[low_vars..]);
    let n_rows = table.len() >> low_vars;
    let row_len = 1usize << low_vars;
    if n_rows.is_multiple_of(8) {
        let eval8 = |g: usize| {
            let r0 = g << 3;
            let ds = dot_base8(
                &low,
                std::array::from_fn(|j| &table[(r0 + j) * row_len..(r0 + j + 1) * row_len]),
            );
            let vals = F128x8::from_array(&ds.map(F128Unreduced::reduce));
            let hs = F128x8::from_array(high[r0..r0 + 8].try_into().unwrap());
            hs.mul_unreduced(vals).reduce()
        };
        parallel::map_reduce(n_rows >> 3, || F128::ZERO, eval8, |a, b| a + b)
    } else if n_rows.is_multiple_of(4) {
        let eval4 = |g: usize| {
            let r0 = g << 2;
            let ds = dot_base4(
                &low,
                [
                    &table[r0 * row_len..(r0 + 1) * row_len],
                    &table[(r0 + 1) * row_len..(r0 + 2) * row_len],
                    &table[(r0 + 2) * row_len..(r0 + 3) * row_len],
                    &table[(r0 + 3) * row_len..(r0 + 4) * row_len],
                ],
            );
            high[r0] * ds[0].reduce()
                + high[r0 + 1] * ds[1].reduce()
                + high[r0 + 2] * ds[2].reduce()
                + high[r0 + 3] * ds[3].reduce()
        };
        parallel::map_reduce(n_rows >> 2, || F128::ZERO, eval4, |a, b| a + b)
    } else {
        let eval = |row: usize| high[row] * dot_base(&low, &table[row << low_vars..(row + 1) << low_vars]).reduce();
        parallel::map_reduce(n_rows, || F128::ZERO, eval, |a, b| a + b)
    }
}

/// Evaluate one point while retaining its unweighted per-lane projections.
/// Each group still uses the same eight-way packed dot as mle_eval_par.
pub fn mle_eval_lanes(table: &[F64], point: &[F128], lane_vars: usize) -> (F128, Vec<F128>) {
    mle_eval_lanes_masked(table, point, lane_vars, 0)
}

/// Evaluate lane-major coefficients, omitting columns the caller already checked to be zero.
/// Bit `i` denotes coefficient lane `i` in the input table. The output retains every lane.
pub fn mle_eval_lanes_masked(table: &[F64], point: &[F128], lane_vars: usize, zero_lanes: u64) -> (F128, Vec<F128>) {
    const GROUP_LOG: usize = MLE_LOW_VARS + 3;
    assert!((GROUP_LOG..=point.len()).contains(&lane_vars));
    assert!(table.len().is_multiple_of(1 << lane_vars) && table.len() <= 1 << point.len());
    let low = packed_eq(&point[..MLE_LOW_VARS]);
    let high = eq_table(&point[MLE_LOW_VARS..lane_vars]);
    let per_lane = 1 << (lane_vars - GROUP_LOG);
    let groups = parallel::map_collect(table.len() >> GROUP_LOG, |g| {
        let lane = g / per_lane;
        if lane < u64::BITS as usize && zero_lanes & (1u64 << lane) != 0 {
            return F128::ZERO;
        }
        let base = g << GROUP_LOG;
        let ds = dot_base8(&low, std::array::from_fn(|j| {
            &table[base + (j << MLE_LOW_VARS)..][..1 << MLE_LOW_VARS]
        }));
        let vals = F128x8::from_array(&ds.map(F128Unreduced::reduce));
        let hs = F128x8::from_array(high[(g % per_lane) * 8..][..8].try_into().unwrap());
        hs.mul_unreduced(vals).reduce()
    });
    let lanes: Vec<F128> = groups.chunks_exact(per_lane).map(|g| g.iter().copied().sum()).collect();
    let value = lanes.iter().zip(eq_table(&point[lane_vars..])).map(|(&x, w)| x * w).sum();
    (value, lanes)
}

/// The variables of the L1-resident low `eq` table of an MLE evaluation.
const MLE_LOW_VARS: usize = 10;

/// `eq(r, .)` packed eight weights at a time for [`dot_base`]. Needs `r.len() >= 3`.
pub fn packed_eq(r: &[F128]) -> Vec<Weights8> {
    eq_table(r).as_chunks::<8>().0.iter().map(Weights8::new).collect()
}

/// Bind the remaining variables of a half-folded `E`-table, LSB-first.
fn fold_ladder(mut cur: Vec<F128>, point: &[F128]) -> F128 {
    let mut len = cur.len();
    for &p in point {
        len /= 2;
        for i in 0..len {
            cur[i] = interp(cur[2 * i], cur[2 * i + 1], p);
        }
    }
    cur[0]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_mle_matches_folding() {
        for n in [0, 1, 2, 3, 4, 5, 9, 11, 12, 13, 16] {
            let table: Vec<_> = (0..1 << n)
                .map(|i: u64| F64(i.wrapping_mul(0x9E37_79B9_7F4A_7C15)))
                .collect();
            // The plain fold, one variable at a time, is the reference.
            let fold = |point: &[F128]| match point.split_first() {
                None => F128::from(table[0]),
                Some((&p0, rest)) => fold_ladder(fold_low_k(&table, p0), rest),
            };
            let point: Vec<_> = (0..n).map(|i| F128::new(17 + i, 231 + 3 * i)).collect();
            assert_eq!(mle_eval(&table, &point), fold(&point));
            assert_eq!(mle_eval_par(&table, &point), fold(&point));
            assert_eq!(mle_eval_par(&[], &point), F128::ZERO);
            let point: Vec<_> = (0..n).map(|i| F128::from(F64(i % 2))).collect();
            assert_eq!(mle_eval(&table, &point), fold(&point));
            assert_eq!(mle_eval_par(&table, &point), fold(&point));
        }
    }
}

/// L11a B_OOD2 (study): `(mle(table, z), mle(table, z2))` in one pass over `table`, where `z2` shares its first `m`
/// coordinates with `z` (`m = 0`: two independent points; `m ≤ 10`). With `m ≥ 1` each run of `2^m` words is folded
/// once by `eq(z[..m])` (a base-by-extension dot), and both points' other low variables are dotted with the folded
/// values (two extension products per run): about `1 + 2·2^-m·c` evaluations, `c` the extension/base product ratio.
/// `table.len()` must be a whole number of 1,024-word rows (a shorter table is zero past its end).
pub fn mle_eval_pair_par(table: &[F64], z: &[F128], z2: &[F128], m: usize) -> (F128, F128) {
    use crate::field::F128Unreduced;
    assert_eq!(z.len(), z2.len());
    assert!(z[..m] == z2[..m], "the points share their first m coordinates");
    let low_vars = z.len().min(MLE_LOW_VARS);
    assert!(low_vars >= 3 && m <= low_vars && table.len() <= 1 << z.len() && table.len().is_multiple_of(1 << low_vars));
    let row_len = 1usize << low_vars;
    let n_rows = table.len() >> low_vars;
    let (high1, high2) = (eq_table(&z[low_vars..]), eq_table(&z2[low_vars..]));
    let add = |a: (F128, F128), b: (F128, F128)| (a.0 + b.0, a.1 + b.1);
    let zero = || (F128::ZERO, F128::ZERO);
    if m == 0 {
        let (l1, l2) = (packed_eq(&z[..low_vars]), packed_eq(&z2[..low_vars]));
        if n_rows.is_multiple_of(4) {
            return parallel::map_reduce(
                n_rows >> 2,
                zero,
                |g: usize| {
                    let r0 = g << 2;
                    let rows: [&[F64]; 4] = std::array::from_fn(|k| &table[(r0 + k) * row_len..(r0 + k + 1) * row_len]);
                    let (a, b) = (dot_base4(&l1, rows), dot_base4(&l2, rows));
                    (0..4).fold(zero(), |acc, k| {
                        add(acc, (high1[r0 + k] * a[k].reduce(), high2[r0 + k] * b[k].reduce()))
                    })
                },
                add,
            );
        }
        return parallel::map_reduce(
            n_rows,
            zero,
            |r: usize| {
                let t = &table[r * row_len..(r + 1) * row_len];
                (high1[r] * dot_base(&l1, t).reduce(), high2[r] * dot_base(&l2, t).reduce())
            },
            add,
        );
    }
    let rest = 1usize << (low_vars - m);
    let (e1, e2) = (eq_table(&z[m..low_vars]), eq_table(&z2[m..low_vars]));
    let lb = (m >= 3).then(|| packed_eq(&z[..m]));
    let eb = eq_table(&z[..m]);
    let run = 1usize << m;
    parallel::map_reduce(
        n_rows,
        zero,
        |r: usize| {
            let t = &table[r * row_len..(r + 1) * row_len];
            let (mut a1, mut a2) = (F128Unreduced::ZERO, F128Unreduced::ZERO);
            let mut y = 0;
            if let Some(lb) = &lb {
                while y + 4 <= rest {
                    let gs: [&[F64]; 4] = std::array::from_fn(|k| &t[(y + k) * run..(y + k + 1) * run]);
                    let s4 = dot_base4(lb, gs);
                    for k in 0..4 {
                        let s = s4[k].reduce();
                        a1 ^= e1[y + k].mul_unreduced(s);
                        a2 ^= e2[y + k].mul_unreduced(s);
                    }
                    y += 4;
                }
            }
            while y < rest {
                let g = &t[y * run..(y + 1) * run];
                let s = match &lb {
                    Some(lb) => dot_base(lb, g).reduce(),
                    None => g.iter().zip(&eb).fold(F128Unreduced::ZERO, |acc, (&k, w)| acc ^ w.mul_base_unreduced(k)).reduce(),
                };
                a1 ^= e1[y].mul_unreduced(s);
                a2 ^= e2[y].mul_unreduced(s);
                y += 1;
            }
            (high1[r] * a1.reduce(), high2[r] * a2.reduce())
        },
        add,
    )
}

/// Idea 104 Part 26A-2: single-pass 2-OOD MLE evaluation returning BOTH `((y0, lanes0), (y1, lanes1))`
/// using `dot_base8` (8 rows/group per lane, matching `mle_eval_lanes`) so `Level0::new` reuses both OOD lane vectors.
pub fn mle_eval_pair_lanes(
    table: &[F64],
    z0: &[F128],
    z1: &[F128],
    m: usize,
    lane_vars: usize,
) -> ((F128, Vec<F128>), (F128, Vec<F128>)) {
    const GROUP_LOG: usize = MLE_LOW_VARS + 3;
    assert_eq!(z0.len(), z1.len());
    assert!(z0[..m] == z1[..m] && m <= MLE_LOW_VARS);
    assert!((GROUP_LOG..=z0.len()).contains(&lane_vars));
    assert!(table.len().is_multiple_of(1 << lane_vars) && table.len() <= (1 << z0.len()));

    let hi0 = eq_table(&z0[MLE_LOW_VARS..lane_vars]);
    let hi1 = eq_table(&z1[MLE_LOW_VARS..lane_vars]);
    let per_lane = 1usize << (lane_vars - GROUP_LOG);
    let n_groups = table.len() >> GROUP_LOG;

    let groups: Vec<(F128, F128)> = if m == 0 {
        let l0 = packed_eq(&z0[..MLE_LOW_VARS]);
        let l1 = packed_eq(&z1[..MLE_LOW_VARS]);
        parallel::map_collect(n_groups, |g| {
            let base = g << GROUP_LOG;
            let rows: [&[F64]; 8] = std::array::from_fn(|j| {
                &table[base + (j << MLE_LOW_VARS)..][..1 << MLE_LOW_VARS]
            });
            let d0 = F128x8::from_array(&dot_base8(&l0, rows).map(F128Unreduced::reduce));
            let d1 = F128x8::from_array(&dot_base8(&l1, rows).map(F128Unreduced::reduce));
            let off = (g % per_lane) * 8;
            let h0 = F128x8::from_array(hi0[off..off + 8].try_into().unwrap());
            let h1 = F128x8::from_array(hi1[off..off + 8].try_into().unwrap());
            (h0.mul_unreduced(d0).reduce(), h1.mul_unreduced(d1).reduce())
        })
    } else {
        let run = 1usize << m;
        let rest = 1usize << (MLE_LOW_VARS - m);
        let lb = (m >= 3).then(|| packed_eq(&z0[..m]));
        let eb = eq_table(&z0[..m]);
        let e0 = eq_table(&z0[m..MLE_LOW_VARS]);
        let e1 = eq_table(&z1[m..MLE_LOW_VARS]);
        parallel::map_collect(n_groups, |g| {
            let base = g << GROUP_LOG;
            let off = (g % per_lane) * 8;
            let (mut s0, mut s1) = (F128::ZERO, F128::ZERO);
            for j in 0..8 {
                let row = &table[base + (j << MLE_LOW_VARS)..][..1 << MLE_LOW_VARS];
                let (mut a0, mut a1) = (F128Unreduced::ZERO, F128Unreduced::ZERO);
                if let Some(lb) = &lb {
                    for y in (0..rest).step_by(8) {
                        let gs: [&[F64]; 8] = std::array::from_fn(|k| &row[(y + k) * run..][..run]);
                        let vals = dot_base8(lb, gs);
                        for k in 0..8 {
                            let s = vals[k].reduce();
                            a0 ^= e0[y + k].mul_unreduced(s);
                            a1 ^= e1[y + k].mul_unreduced(s);
                        }
                    }
                } else {
                    for y in 0..rest {
                        let mut s = F128Unreduced::ZERO;
                        for i in 0..run {
                            s ^= eb[i].mul_base_unreduced(row[y * run + i]);
                        }
                        let s = s.reduce();
                        a0 ^= e0[y].mul_unreduced(s);
                        a1 ^= e1[y].mul_unreduced(s);
                    }
                }
                s0 += hi0[off + j] * a0.reduce();
                s1 += hi1[off + j] * a1.reduce();
            }
            (s0, s1)
        })
    };

    let mut lanes0 = Vec::with_capacity(n_groups / per_lane);
    let mut lanes1 = Vec::with_capacity(n_groups / per_lane);
    for ch in groups.chunks_exact(per_lane) {
        let (a, b) = ch.iter().fold((F128::ZERO, F128::ZERO), |(x0, x1), &(y0, y1)| (x0 + y0, x1 + y1));
        lanes0.push(a);
        lanes1.push(b);
    }
    let y0 = lanes0.iter().zip(eq_table(&z0[lane_vars..])).map(|(&x, w)| x * w).sum();
    let y1 = lanes1.iter().zip(eq_table(&z1[lane_vars..])).map(|(&x, w)| x * w).sum();
    ((y0, lanes0), (y1, lanes1))
}
