//! lvm6 (WP R5, PATCHES.md): leanVM's own opening machinery, for FORMAT6 §6.6's prover (`r3core::open6`), which
//! drives it through the v6 transcript. The pieces are those of `whir::recursive_prover_with_prepared_basis`,
//! unchanged:
//!
//! - [`Level0`]: level 0's fold rounds on the weight's terms (`whir_lanes::LaneRounds` over
//!   `stack_open::basis`'s projections), the weight never written out over the stack; the terms are FORMAT6 §6.5's
//!   list ([`PointTerm`], [`LaneTerm`], [`RingTerm`], `stack_open::basis::six`);
//! - [`Rounds`]: a later level's dense fold rounds (`whir::Dense`);
//! - [`induce`]: the queries' batched column weight (`whir_induce::induce_basis_auto`).
//!
//! FORMAT6 orders the messages differently from leanVM's PCS (the level commitment, the OOD draw, the query
//! positions and the tail), so the transcript stays with the caller; every value here is a function of its
//! inputs alone (the thread count changes no byte).

use primitives::field::{F64, F128};

pub use crate::stack_open::six::{LaneTerm, PointTerm, RingTerm, low_vars};
pub use crate::tensor_algebra::DEGREE_E;

/// Entry of X times a lane in the novel basis. Used for the rows where a
/// carry crosses a 16-word boundary during the input opening.
#[inline]
pub fn shifted_word(lane: &[F64], c: usize) -> F64 {
    crate::xmul::x_at(lane, c)
}

/// Unweighted coordinate projections of X times an even lane. The first
/// sixteen rows are bit MLEs, one per low nibble, at all the other row
/// coordinates. Row 16 is the same MLE of (X lane)[16 j].
///
/// For i != 0, t = v2(i) < 4, both operands of the recurrence in xmul.rs
/// stay inside the same group of 16. Group by t and apply A_t *after*
/// transposition, when the word bits are the bits of a base-field value.
pub fn shifted_projection(s: &[[F128; 64]; 17], low: &[F128]) -> [F64; DEGREE_E] {
    use crate::tensor_algebra::transpose_s_hat;
    assert_eq!(low.len(), 16);
    let mut out = transpose_s_hat(&s[16].map(|x| x * low[0]));
    for t in 0..4 {
        let step = 1 << t;
        let mut sum = [F128::ZERO; 64];
        for i in (step..16).step_by(2 * step) {
            for (z, dst) in sum.iter_mut().enumerate() {
                *dst += low[i] * (s[i - 1][z] + s[i + step - 1][z]);
            }
        }
        let a = crate::xmul::coeff(step);
        for (v, x) in out.iter_mut().zip(transpose_s_hat(&sum)) {
            *v += x * a;
        }
    }
    out
}

/// The `w`-th `F₂`-coordinate basis element of `E` (the order of a ring term's weights).
pub fn coordinate_basis(w: usize) -> F128 {
    crate::ring_switch::coordinate_basis(w)
}
use crate::whir::{Dense, FoldChallenges};
use crate::whir_lanes::LaneRounds;

/// A round's message `[u0, w, c0, c1]` (`whir::FoldTable`).
pub type Table = [F128; 4];

/// Level 0's fold rounds on the terms of the batched weight.
pub struct Level0(LaneRounds);

impl Level0 {
    /// `stack`: the committed lanes (whole lane blocks of `2^lane_vars` words, zero past them), of a stack of
    /// `2^log_n` words.
    pub fn new(
        stack: Vec<F64>,
        log_n: usize,
        lane_vars: usize,
        points: &[PointTerm],
        lanes: &[LaneTerm],
        rings: &[RingTerm],
        keep_stack: bool,
    ) -> Self {
        let basis = crate::stack_open::six::initial_basis6(&stack, log_n, lane_vars, points, lanes, rings);
        Self(LaneRounds::new(stack, basis, 1 << lane_vars, keep_stack))
    }

    /// Supply all original lanes evaluated at the row prefix of a point term.
    /// The caller must use the very same stack and point as the opening.
    pub fn reuse_point(&mut self, point: &[F128], lanes: &[F128]) {
        let c = self.0.terms.point_column(point);
        self.0.cache(c, 1, lanes.to_vec(), false);
    }

    /// Supply the corresponding 64 bit-slice evaluations for a ring term.
    /// Transposition turns slices into the 128 unweighted coordinate columns.
    pub fn reuse_ring(&mut self, point: &[F128], lanes: &[[F128; 64]], shifted: &[[F64; DEGREE_E]]) {
        let c = self.0.terms.ring_column(point);
        let values = lanes.iter().flat_map(crate::tensor_algebra::transpose_s_hat).map(F128::from).collect();
        self.0.cache(c, DEGREE_E, values, false);
        let products = shifted.as_flattened().iter().copied().map(F128::from).collect();
        self.0.cache(c, DEGREE_E, products, true);
    }

    pub fn table(&mut self) -> Table {
        self.0.table()
    }

    pub fn fold(&mut self, alpha: F128, beta: F128) {
        self.0.fold(&FoldChallenges { alpha, beta });
    }

    /// The folded lane (low coefficients, then the rounds' high ones) and the weight over its low part.
    pub fn finish(self) -> (Vec<F128>, Vec<F128>) {
        let (p, w, _) = self.0.finish();
        (p, w)
    }

    /// Same as [`Self::finish`], returning the lane-major `stack` buffer for [`Deferred::rows`] under `LaneKeep::Nothing`.
    pub fn finish_with_stack(self) -> (Vec<F128>, Vec<F128>, Vec<F64>) {
        self.0.finish()
    }
}

/// A later level's dense fold rounds: lanes coefficient by coefficient (`f[c·stride + lane]`), the weight over the
/// low coefficients in the same order.
pub struct Rounds(Dense);

impl Rounds {
    pub fn new(f: Vec<F128>, w: Vec<F128>, stride: usize) -> Self {
        Self(Dense::new(f, w, stride))
    }

    pub fn table(&self) -> Table {
        self.0.table()
    }

    pub fn fold(&mut self, alpha: F128, beta: F128) {
        self.0.fold(&FoldChallenges { alpha, beta });
    }

    pub fn stride(&self) -> usize {
        self.0.stride
    }

    pub fn into_parts(self) -> (Vec<F128>, Vec<F128>) {
        (self.0.f, self.0.w)
    }
}

/// `Σ_q weights[q]·X_·(x_q)` over the `2^log_msg_cols` novel-basis coefficients, `x_q` = query `q`'s domain point
/// of a codeword of `2^(log_msg_cols + log_inv_rate)` rows.
pub fn induce(log_msg_cols: usize, log_inv_rate: usize, queries: &[usize], weights: &[F128]) -> Vec<F128> {
    crate::whir_induce::induce_basis_auto(log_msg_cols, log_inv_rate, queries, weights)
}

/// What [`Deferred::encode_lane_major`] retains of the codeword buffer.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum LaneKeep {
    Whole,
    BeforeDeep,
    Nothing,
}

/// `defer-deep` (lvm6): an RS encode of a row-major message whose deep layers are not written back, as leanVM's own
/// `whir::ligero_commit_ext` does (`primitives::REBUILD_OVER_STORE`): every finished block of rows goes to `on_rows`
/// (from the pool task, in cache), and [`Deferred::rows`] finishes the deep layers again on the rows a query reads.
pub struct Deferred {
    ntt: crate::ntt::AdditiveNttF64,
    codeword: crate::ntt::Codeword,
}

impl Deferred {
    /// `msg`: `2^log_msg` rows of `num_ntts` words; the codeword has `2^(log_msg + log_inv_rate)` rows.
    pub fn encode(msg: &[F64], num_ntts: usize, log_inv_rate: usize, on_rows: &(dyn Fn(usize, &[F64]) + Sync)) -> Self {
        let log_d = primitives::log2_strict_usize(msg.len() / num_ntts) + log_inv_rate;
        let ntt = crate::ntt::AdditiveNttF64::standard(log_d);
        // `coset-deep`: every layer in the deep pass, a coset per sub-block built from the (small) message in
        // scratch: no codeword buffer is written or read at all
        let codeword = ntt.encode_interleaved_deep_only(msg, num_ntts, log_inv_rate, on_rows);
        Self { ntt, codeword }
    }

    /// Encode `data` in place with deferred deep pass, keeping `BeforeDeep` in `data`.
    pub fn encode_in_place(
        data: Vec<F64>,
        num_ntts: usize,
        log_inv_rate: usize,
        on_rows: &(dyn Fn(usize, &[F64]) + Sync),
    ) -> Self {
        let log_d = primitives::log2_strict_usize(data.len() / num_ntts);
        let ntt = crate::ntt::AdditiveNttF64::standard(log_d);
        let codeword = ntt.encode_interleaved_in_place_deferred(data, num_ntts, log_inv_rate, on_rows);
        Self { ntt, codeword }
    }

    /// Encode a lane-major message directly into a 64B-aligned codeword buffer (skipping row-major transpose).
    pub fn encode_lane_major(
        msg: &[F64],
        n_lanes: usize,
        num_ntts: usize,
        log_inv_rate: usize,
        keep: LaneKeep,
        on_rows: &(dyn Fn(usize, &[F64]) + Sync),
    ) -> Self {
        let log_d = primitives::log2_strict_usize(msg.len() / n_lanes) + log_inv_rate;
        let ntt = crate::ntt::AdditiveNttF64::standard(log_d);
        let k = match keep {
            LaneKeep::Whole => crate::ntt::Keep::Whole,
            LaneKeep::BeforeDeep => crate::ntt::Keep::BeforeDeep,
            LaneKeep::Nothing => crate::ntt::Keep::Nothing,
        };
        let codeword = ntt.encode_lane_major(msg, n_lanes, num_ntts, log_inv_rate, k, on_rows);
        Self { ntt, codeword }
    }

    /// Encode an explicitly selected subset of lane blocks (`slots`, omitting identically-zero half-slots)
    /// into a compact `BeforeDeepAligned` codeword buffer, handing finished compact rows to `on_rows`.
    pub fn encode_lane_major_selected(
        msg: &[F64],
        msg_rows: usize,
        slots: &[usize],
        log_inv_rate: usize,
        on_rows: &(dyn Fn(usize, &[F64]) + Sync),
    ) -> Self {
        let log_d = primitives::log2_strict_usize(msg_rows) + log_inv_rate;
        let ntt = crate::ntt::AdditiveNttF64::standard(log_d);
        let codeword = ntt.encode_lane_major_selected(msg, msg_rows, slots, log_inv_rate, on_rows);
        Self { ntt, codeword }
    }

    /// Encode `msg` `held` cosets at a time with deferred deep pass, keeping only `msg`.
    pub fn encode_coset(
        msg: Vec<F64>,
        num_ntts: usize,
        log_inv_rate: usize,
        held: usize,
        on_rows: &(dyn Fn(usize, &[F64]) + Sync),
    ) -> Self {
        let log_d = primitives::log2_strict_usize(msg.len() / num_ntts) + log_inv_rate;
        let ntt = crate::ntt::AdditiveNttF64::standard(log_d);
        let codeword = ntt.encode_rows_coset(msg, num_ntts, log_inv_rate, held, on_rows);
        Self { ntt, codeword }
    }

    /// True when the codeword was encoded with [`LaneKeep::Nothing`] and [`Self::rows`] needs `msg`.
    pub fn needs_msg(&self) -> bool {
        matches!(self.codeword, crate::ntt::Codeword::Nothing(..))
    }

    /// The rows at the sorted, distinct `positions`, `num_ntts` words each, back to back.
    /// `msg` is the lane-major message when encoded with [`LaneKeep::Nothing`] (unused otherwise).
    pub fn rows(&self, msg: &[F64], positions: &[usize]) -> Vec<F64> {
        self.ntt.rows(&self.codeword, msg, positions)
    }

    /// The buffer it keeps (the gathered passes' result, or a copy of the message), to be dropped or released.
    pub fn into_words(self) -> Vec<F64> {
        match self.codeword {
            crate::ntt::Codeword::Whole(w, _)
            | crate::ntt::Codeword::WholeAligned(w, _, _)
            | crate::ntt::Codeword::BeforeDeep(w, _)
            | crate::ntt::Codeword::BeforeDeepAligned(w, _, _) => w,
            crate::ntt::Codeword::RowsWindow { msg, tail, .. } => {
                primitives::release::give(msg);
                tail
            }
            crate::ntt::Codeword::Nothing(..) => Vec::new(),
        }
    }
}
