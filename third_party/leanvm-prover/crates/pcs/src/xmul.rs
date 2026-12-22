//! Multiplication by `X` in the novel polynomial basis of Annex D: the `beta X` of the affine fold.
//!
//! `X_c = prod_{i: c_i = 1} What_i` and `What_i^2 = What_i + a_i What_(i+1)`, with
//! `a_i = W_(i+1)(beta_(i+1)) / W_i(beta_i)^2`. With `A_t = a_0 ... a_(t-1)` and `t` the trailing zeros of `c`,
//!
//! ```text
//!     (X h)[0] = 0,    (X h)[c] = A_t (h[c - 1] + h[c + 2^t - 1]),
//! ```
//!
//! reading zero past the end of `h`, so `X h` has one coefficient more than `h`. It pulls each entry from two, so
//! any range of it is computed from `h` alone, and an entry at or above `2^mu` only feeds entries at or above `2^mu`.

use std::sync::OnceLock;

use primitives::field::{F64, F64x8, F128, F128x8};

/// A coefficient: `K` or `E`, scaled by the `K` constants `A_t`.
pub(crate) trait Coef: Copy + Send + Sync + std::ops::Add<Output = Self> {
    const ZERO: Self;
    fn scale(self, k: F64) -> Self;
    /// `v[j] * k[j]`, where `k[j]` is one at every odd `j`.
    fn scale8(v: [Self; 8], k: [F64; 8]) -> [Self; 8];
}

impl Coef for F64 {
    const ZERO: Self = F64::ZERO;
    #[inline(always)]
    fn scale(self, k: F64) -> Self {
        self * k
    }
    #[inline(always)]
    fn scale8(v: [Self; 8], k: [F64; 8]) -> [Self; 8] {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
        {
            primitives::field::x8::F64x8::load(&v)
                .mul_even(primitives::field::x8::F64x8::load(&k))
                .to_array()
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
        {
            std::array::from_fn(|j| if j % 2 == 0 { v[j] * k[j] } else { v[j] })
        }
    }
}

impl Coef for F128 {
    const ZERO: Self = F128::ZERO;
    #[inline(always)]
    fn scale(self, k: F64) -> Self {
        self.mul_base(k)
    }
    #[inline(always)]
    fn scale8(v: [Self; 8], k: [F64; 8]) -> [Self; 8] {
        F128x8::from_array(&v)
            .mul_base_even(F64x8::from_array(&k))
            .to_array()
    }
}

/// `A_t` for every `t < 64`.
fn constants() -> &'static [F64; 64] {
    static A: [OnceLock<[F64; 64]>;2] = [const {OnceLock::new()};2];
    A[usize::from(verifier::subdomain::active())].get_or_init(|| {
        let roots = crate::whir_induce::eval_sk_at_vks(63);
        let mut a = [F64::ONE; 64];
        for t in 1..64 {
            a[t] = a[t - 1] * roots[t] * roots[t - 1].square().inv();
        }
        a
    })
}

/// The constant `(X h)[c]` scales its two inputs by, `c >= 1`.
#[inline(always)]
pub(crate) fn coeff(c: usize) -> F64 {
    constants()[c.trailing_zeros() as usize]
}

/// `out[i * (stride / step) + m] = (X h_(m step))[first + i]` for every `step`-th lane of `h`, stored column by column
/// (coefficient `c` of lane `l` at `c * stride + l`), over the columns `out` covers.
pub(crate) fn mul_x<T: Coef>(h: &[T], stride: usize, step: usize, first: usize, out: &mut [T]) {
    let width = stride / step;
    debug_assert!(h.len().is_multiple_of(stride) && out.len().is_multiple_of(width));
    let get = |c: usize, m: usize| h.get(c * stride + m * step).copied().unwrap_or(T::ZERO);
    for (i, col) in out.chunks_exact_mut(width).enumerate() {
        let c = first + i;
        if c == 0 {
            col.fill(T::ZERO);
        } else if c & 1 == 1 {
            for (m, o) in col.iter_mut().enumerate() {
                *o = get(c - 1, m) + get(c, m);
            }
        } else {
            let (a, far) = (coeff(c), c + (1 << c.trailing_zeros()) - 1);
            for (m, o) in col.iter_mut().enumerate() {
                *o = (get(c - 1, m) + get(far, m)).scale(a);
            }
        }
    }
}

/// Vectorized `F128` specialization of [`mul_x`] for `Dense` (`step == 2`), using 8-wide
/// `F128x8::even_odd` + `F128x8::mul_base_unreduced` across lanes (`width >= 8`) or batched across
/// even columns (`width in {1, 2, 4}`). Bit-identical to [`mul_x`] for all inputs.
pub(crate) fn mul_x_f128(h: &[F128], stride: usize, step: usize, first: usize, out: &mut [F128]) {
    let width = stride / step;
    debug_assert!(h.len().is_multiple_of(stride) && out.len().is_multiple_of(width));
    if step != 2 || out.is_empty() {
        mul_x(h, stride, step, first, out);
        return;
    }
    let n_cols = h.len() / stride;
    let out_cols = out.len() / width;

    if width >= 8 && width.is_multiple_of(8) {
        let load_even8 = |col_idx: usize, m0: usize| -> F128x8 {
            let base = col_idx * stride + 2 * m0;
            let a: &[F128; 8] = h[base..base + 8].try_into().unwrap();
            let b: &[F128; 8] = h[base + 8..base + 16].try_into().unwrap();
            F128x8::even_odd(F128x8::from_array(a), F128x8::from_array(b)).0
        };
        for (i, col) in out.chunks_exact_mut(width).enumerate() {
            let c = first + i;
            if c == 0 {
                col.fill(F128::ZERO);
            } else if c & 1 == 1 {
                let has_prev = c - 1 < n_cols;
                let has_cur = c < n_cols;
                for (q, o8) in col.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                    let m0 = 8 * q;
                    let v = match (has_prev, has_cur) {
                        (true, true) => load_even8(c - 1, m0) + load_even8(c, m0),
                        (true, false) => load_even8(c - 1, m0),
                        (false, true) => load_even8(c, m0),
                        (false, false) => F128x8::splat(F128::ZERO),
                    };
                    v.store_into(o8);
                }
            } else {
                let av = F64x8::splat(coeff(c));
                let far = c + (1usize << c.trailing_zeros()) - 1;
                let has_prev = c - 1 < n_cols;
                let has_far = far < n_cols;
                for (q, o8) in col.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                    let m0 = 8 * q;
                    let s = match (has_prev, has_far) {
                        (true, true) => load_even8(c - 1, m0) + load_even8(far, m0),
                        (true, false) => load_even8(c - 1, m0),
                        (false, true) => load_even8(far, m0),
                        (false, false) => {
                            *o8 = [F128::ZERO; 8];
                            continue;
                        }
                    };
                    s.mul_base_unreduced(av).reduce_lanes().store_into(o8);
                }
            }
        }
        return;
    }

    if matches!(width, 1 | 2 | 4) {
        let get = |c: usize, m: usize| -> F128 {
            if c < n_cols {
                h[c * stride + 2 * m]
            } else {
                F128::ZERO
            }
        };
        let scalar_col = |c: usize, col: &mut [F128]| {
            if c == 0 {
                col.fill(F128::ZERO);
            } else if c & 1 == 1 {
                for (m, o) in col.iter_mut().enumerate() {
                    *o = get(c - 1, m) + get(c, m);
                }
            } else {
                let (a, far) = (coeff(c), c + (1usize << c.trailing_zeros()) - 1);
                for (m, o) in col.iter_mut().enumerate() {
                    *o = (get(c - 1, m) + get(far, m)).mul_base(a);
                }
            }
        };
        let even_batch = 8 / width;
        let span = 2 * even_batch;
        let mut i = 0usize;
        // Align to an even column `c >= 2`.
        while i < out_cols && (first + i == 0 || (first + i) & 1 == 1) {
            let c = first + i;
            scalar_col(c, &mut out[i * width..(i + 1) * width]);
            i += 1;
        }
        while i + span <= out_cols {
            let mut sums = [F128::ZERO; 8];
            let mut ks = [F64::ZERO; 8];
            for k in 0..even_batch {
                let ce = first + i + 2 * k;
                let a = coeff(ce);
                let far = ce + (1usize << ce.trailing_zeros()) - 1;
                let base = k * width;
                for m in 0..width {
                    sums[base + m] = get(ce - 1, m) + get(far, m);
                    ks[base + m] = a;
                }
                let co = ce + 1;
                let odd_out = &mut out[(i + 2 * k + 1) * width..(i + 2 * k + 2) * width];
                for (m, o) in odd_out.iter_mut().enumerate() {
                    *o = get(co - 1, m) + get(co, m);
                }
            }
            let scaled = F128x8::from_array(&sums)
                .mul_base_unreduced(F64x8::from_array(&ks))
                .reduce_lanes()
                .to_array();
            for k in 0..even_batch {
                let base = k * width;
                out[(i + 2 * k) * width..(i + 2 * k + 1) * width]
                    .copy_from_slice(&scaled[base..base + width]);
            }
            i += span;
        }
        while i < out_cols {
            let c = first + i;
            scalar_col(c, &mut out[i * width..(i + 1) * width]);
            i += 1;
        }
        return;
    }

    mul_x(h, stride, step, first, out);
}

/// The exponents `t` of the columns `c0 + j` of an aligned eight, `(X h)[c] = A_t s[c]`: the trailing zeros of an even
/// column, zero for an odd one, and `t0` for `c0`.
#[inline(always)]
pub(crate) fn exponents8(t0: usize) -> [usize; 8] {
    [t0, 0, 1, 0, 2, 0, 1, 0]
}

/// `A_t` for each exponent.
#[inline(always)]
pub(crate) fn multipliers8(t: [usize; 8]) -> [F64; 8] {
    let a = constants();
    t.map(|t| a[t])
}

/// `c A_t` for every `t`.
pub(crate) fn multiples(c: F128) -> [F128; 64] {
    constants().map(|a| c.mul_base(a))
}

/// The sums `s` of columns `8q..8q + 8` of a block of a lane `h`, `(X h)[c] = A_t s[c]` with `t` from [`exponents8`],
/// and `t0`. `block[i] = h[first + i]`, and `outside(c)` gives the coefficients outside the block that the first column
/// reads; the block's length is a power of two that divides `first`.
#[inline(always)]
pub(crate) fn sums8<T: Coef>(block: &[T], q: usize, first: usize, outside: impl Fn(usize) -> T) -> ([T; 8], usize) {
    let b = &block[8 * q..8 * q + 8];
    let (s0, t0) = match (q, first) {
        (0, 0) => (T::ZERO, 0),
        (0, _) => {
            let t = first.trailing_zeros() as usize;
            let far = (1usize << t) - 1;
            (
                outside(first - 1) + block.get(far).copied().unwrap_or_else(|| outside(first + far)),
                t,
            )
        }
        _ => {
            let t = 3 + q.trailing_zeros() as usize;
            (block[8 * q - 1] + block[8 * q + (1 << t) - 1], t)
        }
    };
    let s = [
        s0,
        b[0] + b[1],
        b[1] + b[3],
        b[2] + b[3],
        b[3] + b[7],
        b[4] + b[5],
        b[5] + b[7],
        b[6] + b[7],
    ];
    (s, t0)
}

/// [`mul_x`] over one block of one lane `h`: `out[i] = (X h)[first + i]` from `block[i] = h[first + i]`, `outside(c)`
/// giving the coefficients outside the block that the first entry reads. The block's length is a power of two, at least
/// 8, that divides `first`.
pub(crate) fn mul_x_block<T: Coef>(block: &[T], first: usize, outside: impl Fn(usize) -> T, out: &mut [T]) {
    debug_assert!(block.len() >= 8 && block.len().is_power_of_two() && first.is_multiple_of(block.len()));
    for (q, out) in out.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        let (s, t0) = sums8(block, q, first, &outside);
        *out = T::scale8(s, multipliers8(exponents8(t0)));
    }
}

/// `h[c + 2^t - 1]`, `t` the trailing zeros of the even `c`, or zero past `h`.
#[inline(always)]
fn far<T: Coef>(h: &[T], c: usize) -> T {
    h.get(c + (1 << c.trailing_zeros()) - 1).copied().unwrap_or(T::ZERO)
}

/// `(X h)[c]` for one column, reading zero past `h`.
#[inline]
pub(crate) fn x_at<T: Coef>(h: &[T], c: usize) -> T {
    if c == 0 {
        return T::ZERO;
    }
    let prev = h.get(c - 1).copied().unwrap_or(T::ZERO);
    if c & 1 == 1 {
        prev + h.get(c).copied().unwrap_or(T::ZERO)
    } else {
        (prev + far(h, c)).scale(coeff(c))
    }
}

/// `(X^2 h)[c]` for one column, reading zero past `h`.
#[inline]
pub(crate) fn x2_at<T: Coef>(h: &[T], c: usize) -> T {
    if c == 0 {
        return T::ZERO;
    }
    let prev = x_at(h, c - 1);
    if c & 1 == 1 {
        prev + x_at(h, c)
    } else {
        (prev + x_at(h, c + (1usize << c.trailing_zeros()) - 1)).scale(coeff(c))
    }
}

/// `(X^3 h)[c]` for one column, reading zero past `h`.
#[inline]
pub(crate) fn x3_at<T: Coef>(h: &[T], c: usize) -> T {
    if c == 0 {
        return T::ZERO;
    }
    let prev = x2_at(h, c - 1);
    if c & 1 == 1 {
        prev + x2_at(h, c)
    } else {
        (prev + x2_at(h, c + (1usize << c.trailing_zeros()) - 1)).scale(coeff(c))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ntt::AdditiveNttF64;
    use primitives::test_rng::Rng;

    /// `X h` in evaluation form: encode `h` on a domain of `2^log_d` points, multiply each by its point, decode.
    fn by_evaluation(h: &[F64], log_d: usize) -> Vec<F64> {
        let mut data = h.to_vec();
        data.resize(1 << log_d, F64::ZERO);
        let ntt = AdditiveNttF64::standard(log_d);
        ntt.encode_interleaved_in_place(&mut data, 1, 0);
        for (q, v) in data.iter_mut().enumerate() {
            *v *= F64(q as u64);
        }
        ntt.inverse_transform(&mut data);
        data
    }

    fn random_k(rng: &mut Rng, n: usize) -> Vec<F64> {
        (0..n).map(|_| F64(rng.next_u64())).collect()
    }

    /// On `K` and `E` data, one lane and interleaved lanes, whole and in ranges, with a high part.
    #[test]
    fn mul_x_matches_multiplication_in_evaluation_form() {
        let mut rng = Rng::new(0x3);
        for mu in 0..=11 {
            for high in [0usize, 1, 3, 6] {
                let n = (1usize << mu) + high;
                if n + 1 > 2 << mu {
                    continue;
                }
                let h = random_k(&mut rng, n);
                let want = by_evaluation(&h, mu + 1);
                assert!(want[n + 1..].iter().all(|v| v.is_zero()), "mu={mu}, high={high}");
                let mut got = vec![F64(7); n + 1];
                mul_x(&h, 1, 1, 0, &mut got);
                assert_eq!(got, want[..n + 1], "strided, mu={mu}, high={high}");
                for (first, len) in [(0, 1), (1, n), (2, n - 1), (n / 2, n + 1 - n / 2), (n, 1)] {
                    let mut got = vec![F64(7); len];
                    mul_x(&h, 1, 1, first, &mut got);
                    assert_eq!(
                        got,
                        want[first..first + len],
                        "range {first}+{len}, mu={mu}, high={high}"
                    );
                }

                for log_block in 3..=mu {
                    let n_block = 1usize << log_block;
                    for first in (0..1usize << mu).step_by(n_block) {
                        let mut got = vec![F64(7); n_block];
                        let outside = |c: usize| h.get(c).copied().unwrap_or(F64::ZERO);
                        mul_x_block(&h[first..first + n_block], first, outside, &mut got);
                        assert_eq!(got, want[first..first + n_block], "block {first}+{n_block}, mu={mu}");
                    }
                }

                // Interleaved E lanes: each limb of each lane is multiplied on its own.
                let stride = 1usize << (mu % 4);
                let lanes: Vec<[Vec<F64>; 2]> = (0..stride)
                    .map(|_| [random_k(&mut rng, n), random_k(&mut rng, n)])
                    .collect();
                let h: Vec<F128> = (0..n * stride)
                    .map(|i| {
                        let [lo, hi] = &lanes[i % stride];
                        F128::new(lo[i / stride].0, hi[i / stride].0)
                    })
                    .collect();
                let mut got = vec![F128::ONE; (n + 1) * stride];
                mul_x(&h, stride, 1, 0, &mut got);
                for (l, [lo, hi]) in lanes.iter().enumerate() {
                    let (lo, hi) = (by_evaluation(lo, mu + 1), by_evaluation(hi, mu + 1));
                    for c in 0..=n {
                        assert_eq!(
                            got[c * stride + l],
                            F128::new(lo[c].0, hi[c].0),
                            "E lane {l}, column {c}"
                        );
                    }
                }
                let first = n / 2;
                let mut part = vec![F128::ONE; (n + 1 - first) * stride];
                mul_x(&h, stride, 1, first, &mut part);
                assert_eq!(part, got[first * stride..], "E range, mu={mu}, high={high}");
            }
        }
    }

    #[test]
    fn pack19_mul_x_f128_matches_scalar_all_strides() {
        let mut rng = Rng::new(0x19_0087_B0);
        for log_stride in 1..=5 {
            let stride = 1usize << log_stride;
            let width = stride / 2;
            for &(low, high) in &[(1usize, 0usize), (4, 1), (16, 3), (32, 5), (64, 4)] {
                let n_cols = low + high;
                let h = rng.ext_vec(n_cols * stride);
                for &(first, out_cols) in &[
                    (0, n_cols + 1),
                    (0, low),
                    (1, n_cols),
                    (2, n_cols.saturating_sub(1)),
                    (3, n_cols.saturating_sub(2)),
                    (n_cols / 2, n_cols + 1 - n_cols / 2),
                    (n_cols, 1),
                ] {
                    if out_cols == 0 {
                        continue;
                    }
                    let mut want = vec![F128::ONE; out_cols * width];
                    let mut got = vec![F128::ONE; out_cols * width];
                    mul_x(&h, stride, 2, first, &mut want);
                    mul_x_f128(&h, stride, 2, first, &mut got);
                    assert_eq!(
                        got, want,
                        "mul_x_f128 mismatch stride={stride} n_cols={n_cols} first={first} out_cols={out_cols}"
                    );
                }
            }
        }
    }
}
