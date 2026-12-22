//! The wiring check: one linear claim on the committed stack, reduced to a point claim by a sumcheck.
//!
//! After the Keccak reduction the verifier holds the claimed output lanes `out_j(r)`, `j < 4`, at the
//! instance point `r`. It draws `β`, `α_0..α_3` and a point `t` of the stack's variables and checks
//!
//! ```text
//!   Σ_i W(i) · stack(i) = β · Σ_{(x, l) const} eq(t, (l, x)) · c(x, l)
//!                       + Σ_j α_j · (out_j(r) + Σ_{y public} eq(r, y) · D(y)_j)
//! ```
//!
//! where `W(l·n + x) = β · eq(t, (l, x))` on every constant lane, plus `α_j · eq(r, y)` on the committed
//! words that sum to digest word `D(y)_j` of every wired row `y`. The first part says every constant lane
//! holds its constant; the second that the output claim's digest lanes are the wired words (an MLE at `r`,
//! drawn after the commitment). A sumcheck over `stack · W` leaves `stack` at a point, one more claim for
//! the stacked opening, and `W` at that point, which the verifier evaluates in `O(rows)`.

use primitives::field::{F64, F128};
use primitives::multilinear::eq_table;
use primitives::transcript::ProverState;
use verifier::E;

use crate::circuit::{Circuit, PADDING, Row, SLOT_BMA, SLOT_BMB, Use, padding_digest};

/// The challenges of the check.
pub(crate) struct Challenges<T> {
    pub beta: T,
    pub alpha: [T; 4],
    pub t: Vec<T>,
}

/// The committed slots whose sum is digest word `j` of a row with use `u`, and that row.
fn wired_slots(u: Use, j: usize) -> Option<(usize, [Option<usize>; 2])> {
    match u {
        Use::Unset | Use::Public(_) => None,
        Use::Key(x) => Some((x as usize, [Some(4 + j), None])),
        Use::A(x) => Some((x as usize, [Some(8 + j), Some(SLOT_BMA + j)])),
        Use::B(x) => Some((x as usize, [Some(12 + j), Some(SLOT_BMB + j)])),
        Use::BmA(x) => Some((x as usize, [Some(SLOT_BMA + j), None])),
        Use::BmB(x) => Some((x as usize, [Some(SLOT_BMB + j), None])),
    }
}

fn row(c: &Circuit, x: usize) -> &Row {
    c.rows.get(x).unwrap_or(&PADDING)
}

fn use_of(c: &Circuit, y: usize, pad: [u64; 4]) -> Use {
    c.uses.get(y).copied().unwrap_or(Use::Public(pad))
}

// ---------------------------------------------------------------------------------------------------
// Prover
// ---------------------------------------------------------------------------------------------------

/// The dense weight `W` over the `slots · n` stack.
pub(crate) fn weights(
    c: &Circuit,
    n_log: usize,
    slot_log: usize,
    ch: &Challenges<F128>,
    r: &[F128],
) -> Vec<F128> {
    let n = 1usize << n_log;
    let mut w = vec![F128::ZERO; n << slot_log];
    let eq_tx = eq_table(&ch.t[..n_log]);
    let eq_ts = eq_table(&ch.t[n_log..]);
    let beta_ts: Vec<F128> = eq_ts.iter().map(|&e| ch.beta * e).collect();
    // Slot `l` is the chunk `w[l·n ..][..n]`: one task per slot.
    parallel::chunks_mut(&mut w, n, |l, col| {
        if l >= 32 {
            return;
        }
        for (x, v) in col.iter_mut().enumerate() {
            if row(c, x).mask >> l & 1 == 1 {
                *v += beta_ts[l] * eq_tx[x];
            }
        }
    });
    let eq_r = eq_table(r);
    let pad = padding_digest();
    for (y, &e) in eq_r.iter().enumerate() {
        let u = use_of(c, y, pad);
        for j in 0..4 {
            if let Some((x, slots)) = wired_slots(u, j) {
                let v = ch.alpha[j] * e;
                for s in slots.into_iter().flatten() {
                    w[s * n + x] += v;
                }
            }
        }
    }
    w
}

/// Sum `stack · w` over the hypercube, binding the variables low first. Returns the point and `stack` at it.
pub(crate) fn sumcheck(ps: &mut ProverState, stack: &[F64], mut w: Vec<F128>) -> (Vec<F128>, F128) {
    assert_eq!(stack.len(), w.len());
    let vars = stack.len().ilog2() as usize;
    let mut point = Vec::with_capacity(vars);

    // Round one: the stack is still in the base field.
    let half = stack.len() / 2;
    let [c0, c1, c2] = round_coeffs(half, |k| {
        let (s0, s1) = (F128::from(stack[2 * k]), F128::from(stack[2 * k + 1]));
        (s0, s1, w[2 * k], w[2 * k + 1])
    });
    ps.add_round_poly(&[c0, c1, c2], false);
    let rho = ps.sample();
    point.push(rho);
    let mut s = vec![F128::ZERO; half];
    parallel::chunks_mut(&mut s, FOLD_CHUNK, |c, out| {
        for (i, o) in out.iter_mut().enumerate() {
            let k = c * FOLD_CHUNK + i;
            let s0 = stack[2 * k];
            *o = F128::from(s0) + rho.mul_base(s0 + stack[2 * k + 1]);
        }
    });
    fold(&mut w, rho);

    for _ in 1..vars {
        let half = s.len() / 2;
        let [c0, c1, c2] = round_coeffs(half, |k| (s[2 * k], s[2 * k + 1], w[2 * k], w[2 * k + 1]));
        ps.add_round_poly(&[c0, c1, c2], false);
        let rho = ps.sample();
        point.push(rho);
        fold(&mut s, rho);
        fold(&mut w, rho);
    }
    (point, s[0])
}

/// The coefficients of `Σ_k (s0 + X·(s0 + s1)) · (w0 + X·(w0 + w1))`.
fn round_coeffs(half: usize, pair: impl Fn(usize) -> (F128, F128, F128, F128) + Sync) -> [F128; 3] {
    const CHUNK: usize = 1 << 12;
    let tasks = half.div_ceil(CHUNK);
    parallel::fold_reduce(
        tasks,
        || [F128::ZERO; 3],
        |acc, task| {
            for k in task * CHUNK..((task + 1) * CHUNK).min(half) {
                let (s0, s1, w0, w1) = pair(k);
                let (ds, dw) = (s0 + s1, w0 + w1);
                acc[0] += s0 * w0;
                acc[1] += s0 * dw + ds * w0;
                acc[2] += ds * dw;
            }
        },
        |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2]],
    )
}

const FOLD_CHUNK: usize = 1 << 12;

fn fold(v: &mut Vec<F128>, rho: F128) {
    let half = v.len() / 2;
    if half < FOLD_CHUNK {
        for k in 0..half {
            let (a, b) = (v[2 * k], v[2 * k + 1]);
            v[k] = a + rho * (a + b);
        }
        v.truncate(half);
        return;
    }
    let mut out = vec![F128::ZERO; half];
    let src = &v[..];
    parallel::chunks_mut(&mut out, FOLD_CHUNK, |c, chunk| {
        for (i, o) in chunk.iter_mut().enumerate() {
            let k = c * FOLD_CHUNK + i;
            let (a, b) = (src[2 * k], src[2 * k + 1]);
            *o = a + rho * (a + b);
        }
    });
    *v = out;
}

// ---------------------------------------------------------------------------------------------------
// Verifier
// ---------------------------------------------------------------------------------------------------

const E_ONE: E = E::new(1, 0);

fn e_word(w: u64) -> E {
    E::new(w, 0)
}

/// `eq(r, ·)` over `r.len()` variables, low variable first.
pub(crate) fn eq_table_e(r: &[E]) -> Vec<E> {
    let mut t = vec![E_ONE];
    for &ri in r {
        let lo = E_ONE + ri;
        let mut next = Vec::with_capacity(t.len() * 2);
        next.extend(t.iter().map(|&v| v * lo));
        next.extend(t.iter().map(|&v| v * ri));
        t = next;
    }
    t
}

pub(crate) fn eq_eval_e(a: &[E], b: &[E]) -> E {
    a.iter()
        .zip(b)
        .fold(E_ONE, |acc, (&x, &y)| acc * (E_ONE + x + y))
}

/// The claimed sum: the constants' part and the digests' part.
pub(crate) fn target(c: &Circuit, n_log: usize, ch: &Challenges<E>, r: &[E], out: &[E]) -> E {
    let n = 1usize << n_log;
    let eq_tx = eq_table_e(&ch.t[..n_log]);
    let eq_ts = eq_table_e(&ch.t[n_log..]);
    let mut constants = E::new(0, 0);
    for (x, &ex) in eq_tx.iter().enumerate().take(n) {
        let row = row(c, x);
        let mut acc = E::new(0, 0);
        let mut mask = row.mask;
        while mask != 0 {
            let l = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if row.consts[l] != 0 {
                acc += eq_ts[l] * e_word(row.consts[l]);
            }
        }
        constants += acc * ex;
    }
    let eq_r = eq_table_e(r);
    let pad = padding_digest();
    let mut digests = [E::new(0, 0); 4];
    for (y, &e) in eq_r.iter().enumerate() {
        if let Use::Public(d) = use_of(c, y, pad) {
            for j in 0..4 {
                digests[j] += e * e_word(d[j]);
            }
        }
    }
    let mut total = ch.beta * constants;
    for j in 0..4 {
        total += ch.alpha[j] * (out[j] + digests[j]);
    }
    total
}

/// `W` at the point `z` the sumcheck ends at.
pub(crate) fn weight_at(c: &Circuit, n_log: usize, ch: &Challenges<E>, r: &[E], z: &[E]) -> E {
    let n = 1usize << n_log;
    let (eq_tx, eq_ts) = (eq_table_e(&ch.t[..n_log]), eq_table_e(&ch.t[n_log..]));
    let (eq_zx, eq_zs) = (eq_table_e(&z[..n_log]), eq_table_e(&z[n_log..]));
    let ts_zs: Vec<E> = eq_ts.iter().zip(&eq_zs).map(|(&a, &b)| a * b).collect();
    // Rows share a handful of masks.
    let mut mask_cache: Vec<(u32, E)> = Vec::new();
    let mut constants = E::new(0, 0);
    for x in 0..n {
        let mask = row(c, x).mask;
        let m = match mask_cache.iter().find(|(k, _)| *k == mask) {
            Some(&(_, v)) => v,
            None => {
                let mut v = E::new(0, 0);
                let mut bits = mask;
                while bits != 0 {
                    let l = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    v += ts_zs[l];
                }
                mask_cache.push((mask, v));
                v
            }
        };
        constants += eq_tx[x] * eq_zx[x] * m;
    }
    let eq_r = eq_table_e(r);
    let pad = padding_digest();
    let mut wires = E::new(0, 0);
    for (y, &e) in eq_r.iter().enumerate() {
        let u = use_of(c, y, pad);
        let mut acc = E::new(0, 0);
        let mut row_x = None;
        for j in 0..4 {
            if let Some((x, slots)) = wired_slots(u, j) {
                row_x = Some(x);
                let s: E = E::sum(slots.into_iter().flatten().map(|s| eq_zs[s]));
                acc += ch.alpha[j] * s;
            }
        }
        if let Some(x) = row_x {
            wires += e * eq_zx[x] * acc;
        }
    }
    ch.beta * constants + wires
}
