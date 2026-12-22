//! Position rounds of the four-checkpoint Keccak reduction.
use primitives::field::F128;
use primitives::multilinear::{eq_table_serial, interp};
use verifier::keccak::{BITS, along};

const HALF: usize = 512;
const CYCLE_AFFINE: usize = 960;
const CROSS_AFFINE: usize = 1600;

#[derive(Clone)]
pub struct PositionTables {
    pub a: Vec<F128>,
    pub b: Vec<F128>,
}

impl PositionTables {
    fn new(halves: usize) -> Self {
        Self { a: vec![F128::ZERO; halves * HALF], b: vec![F128::ZERO; halves * HALF] }
    }

    /// The two-half cover of the five-cycle, with a direct claim on the same source.
    pub fn cycle(weights: &[F128], direct: &[F128], t: &[F128]) -> Self {
        assert_eq!((weights.len(), direct.len(), t.len()), (BITS, BITS, BITS));
        let mut out = Self::new(2);
        out.a[CYCLE_AFFINE] = F128::ONE;
        for row in 0..320 {
            let at = |x: usize| 64 * (5 * (row / 64) + x) + row % 64;
            for k in 0..3 {
                out.a[320 * k + row] = t[at(2 * k)];
            }
            out.b[row] = weights[at(4)] * t[at(1)];
            out.b[320 + row] = weights[at(0)] * t[at(1)] + weights[at(1)] * t[at(3)];
            out.b[640 + row] = weights[at(2)] * t[at(3)] + weights[at(3)] * t[at(0)];
            for x in 0..5 {
                let j = at(x);
                out.b[CYCLE_AFFINE] += (direct[j] + weights[j] + weights[at((x + 3) % 5)]) * t[j];
            }
        }
        out
    }

    /// The two sources of an inverse chi. Its affine slot adds both linear terms.
    pub fn cross(weights: &[F128], y: &[F128], z: &[F128]) -> Self {
        assert_eq!((weights.len(), y.len(), z.len()), (BITS, BITS, BITS));
        let mut out = Self::new(4);
        out.a[CROSS_AFFINE] = F128::ONE;
        for j in 0..BITS {
            let next_z = z[along(j, 2)];
            out.a[j] = y[along(j, 1)];
            out.b[j] = weights[j] * next_z;
            out.b[CROSS_AFFINE] += weights[j] * (y[j] + next_z);
        }
        out
    }

    pub fn append(&mut self, other: Self) {
        self.a.extend(other.a);
        self.b.extend(other.b);
    }

    /// At Boolean points of an equality-hosted block, divide A by the host weight.
    pub fn mask_a(&mut self, inverse: &[F128]) {
        assert_eq!(inverse.len(), HALF);
        for half in self.a.chunks_exact_mut(HALF) {
            for (value, &weight) in half.iter_mut().zip(inverse) {
                *value *= weight;
            }
        }
    }

    /// The constant, linear and quadratic coefficients of the next position round.
    /// Each half has the same current width. Weights belong to the still-unbound suffix.
    pub fn round(&self, suffix: &[F128]) -> [F128; 3] {
        let pairs = suffix.len();
        assert!(pairs > 0 && self.a.len().is_multiple_of(2 * pairs));
        let mut f = [F128::ZERO; 3];
        for (ah, bh) in self.a.chunks_exact(2 * pairs).zip(self.b.chunks_exact(2 * pairs)) {
            for (k, &weight) in suffix.iter().enumerate() {
                let (a, b) = (ah[2*k], bh[2*k]);
                let da = a + ah[2*k+1];
                let db = b + bh[2*k+1];
                f[0] += weight * (a * b);
                f[1] += weight * (a * db + da * b);
                f[2] += weight * (da * db);
            }
        }
        f
    }

    pub fn bind(&mut self, x: F128) {
        fn fold(table: &mut Vec<F128>, x: F128) {
            for k in 0..table.len()/2 {
                table[k] = interp(table[2*k], table[2*k+1], x);
            }
            table.truncate(table.len()/2);
        }
        fold(&mut self.a, x);
        fold(&mut self.b, x);
    }
}

/// A Boolean table's reciprocal equality weights. Only the 18 coordinate factors are inverted.
pub fn inverse_equality(r: &[F128]) -> Vec<F128> {
    assert_eq!(r.len(), 9);
    let mut weights = vec![F128::ONE];
    for &x in r {
        assert!(x != F128::ZERO && x != F128::ONE);
        let (low, high) = ((F128::ONE + x).inv(), x.inv());
        let n = weights.len();
        weights.resize(2*n, F128::ZERO);
        for k in 0..n {
            weights[n+k] = weights[k] * high;
            weights[k] *= low;
        }
    }
    weights
}

/// Coefficients of all entries in the pivoted linear functional.
pub fn pivot_weights(p: &[F128], m: &[F128], beta: F128, inverse: Option<&[F128]>) -> (Vec<F128>, Vec<F128>) {
    assert_eq!(p.len(), 9);
    let eq = eq_table_serial(p);
    let mut a = Vec::with_capacity(m.len() * HALF);
    let mut b = Vec::with_capacity(m.len() * HALF);
    let mut power = beta;
    for &sent in m {
        for (i, &e) in eq.iter().enumerate() {
            let coeff = power * e;
            a.push(inverse.map_or(coeff, |v| coeff * v[i]));
            b.push(sent * e);
        }
        power *= beta;
    }
    (a, b)
}

pub fn cycle_pullback(a: &[F128], b: &[F128], w: &[F128], direct: &[F128]) -> (Vec<F128>, F128) {
    let mut out: Vec<_> = (0..BITS)
        .map(|j| b[CYCLE_AFFINE] * (w[j] + w[along(j,3)] + direct[j]))
        .collect();
    for row in 0..320 {
        let at = |x: usize| 64 * (5 * (row / 64) + x) + row % 64;
        for k in 0..3 {
            out[at(2 * k)] += a[320 * k + row];
        }
        out[at(1)] += b[row] * w[at(4)] + b[320+row] * w[at(0)];
        out[at(3)] += b[320+row] * w[at(1)] + b[640+row] * w[at(2)];
        out[at(0)] += b[640+row] * w[at(3)];
    }
    (out, a[CYCLE_AFFINE])
}

pub fn cross_pullback(a: &[F128], b: &[F128], w: &[F128]) -> (Vec<F128>, Vec<F128>, F128) {
    let y = (0..BITS).map(|j| a[along(j, 4)] + b[CROSS_AFFINE] * w[j]).collect();
    let z = (0..BITS).map(|j| {
        let prev = along(j, 3);
        (b[prev] + b[CROSS_AFFINE]) * w[prev]
    }).collect();
    (y, z, a[CROSS_AFFINE])
}

/// Public linear claim entering a layer. On odd layers the backward claim also
/// has direct weights on y besides its weights on chi(y).
pub struct LayerWeights {
    pub forward: Vec<F128>,
    pub backward: Vec<F128>,
    pub direct: Vec<F128>,
}

impl LayerWeights {
    pub fn first(lane_point: &[F128]) -> Self {
        assert_eq!(lane_point.len(), 5);
        let lanes = eq_table_serial(lane_point);
        let forward: Vec<_> = (0..BITS)
            .map(|j| lanes[j/64] * F128::new(1 << (j%64), 0))
            .collect();
        Self { backward: forward.clone(), forward, direct: vec![F128::ZERO; BITS] }
    }

    /// The public weights of the backward input after transporting through the linear map.
    pub fn local_backward(&self, layer: usize) -> Vec<F128> {
        if layer.is_multiple_of(2) {
            verifier::keccak::inverse_linear_transpose(&self.backward)
        } else {
            self.backward.clone()
        }
    }

    /// Transport the complete position pivot into a claim on the next two state
    /// families. The returned scalar is the public contribution of affine slots
    /// and, on odd layers, of removing iota from the successor checkpoint.
    pub fn exit(&self, layer: usize, backward: &[F128], sent: &[F128], point: &[F128],
        beta: F128, inverse: Option<&[F128]>, next_segment: &[F128]) -> (Self, F128) {
        assert!(layer < 4);
        let (aw, bw) = pivot_weights(point, sent, beta, inverse);
        let (fa, ba) = aw.split_at(1024);
        let (fb, bb) = bw.split_at(1024);
        let zero = vec![F128::ZERO; BITS];
        let (fw, fc) = cycle_pullback(fa, fb, &self.forward, &zero);
        let forward = verifier::keccak::linear_transpose(&fw);
        if layer.is_multiple_of(2) {
            assert_eq!(sent.len(), 6);
            let (direct, backward, c) = cross_pullback(ba, bb, backward);
            (Self { forward, backward, direct }, fc + c)
        } else {
            assert_eq!(sent.len(), 4);
            let (backward, c) = cycle_pullback(ba, bb, backward, &self.direct);
            let rc = segment_iota(&backward, next_segment, 4 + layer/2);
            (Self { forward, backward, direct: zero }, fc + c + rc)
        }
    }
}

/// All row instances of one segment have the same Keccak round constant.
/// The upper selector bit duplicates the lower four states and sums out.
pub fn segment_iota(weights: &[F128], selector: &[F128], round_offset: usize) -> F128 {
    assert_eq!(selector.len(), 3);
    assert!(round_offset < 6);
    let segments = eq_table_serial(&selector[..2]);
    segments.iter().enumerate().map(|(m, &weight)| {
        let mut rc = primitives::hash::RC[6*m + round_offset];
        let mut selected = F128::ZERO;
        while rc != 0 {
            selected += weights[rc.trailing_zeros() as usize];
            rc &= rc - 1;
        }
        weight * selected
    }).sum()
}

/// Three bit-table MLEs at a fixed instance prefix. The third table is present
/// on cross layers; cycle layers use just one backward table.
pub struct InstanceTables {
    pub forward: Vec<F128>,
    pub backward: Vec<F128>,
    pub auxiliary: Vec<F128>,
}

impl InstanceTables {
    pub fn rows(&self) -> usize {
        assert!(self.forward.len().is_multiple_of(BITS));
        assert_eq!(self.forward.len(), self.backward.len());
        assert!(self.auxiliary.is_empty() || self.auxiliary.len() == self.forward.len());
        self.forward.len() / BITS
    }

    /// Constant and leading coefficients of the instance round, before
    /// multiplication by the host equality polynomial. The third coefficient
    /// follows from the previous claim at any admissible host coordinate.
    pub fn round(&self, weights: &LayerWeights, local: &[F128], suffix: &[F128]) -> [F128; 2] {
        assert_eq!(self.rows(), 2 * suffix.len());
        let cross = !self.auxiliary.is_empty();
        let other = if cross { &self.auxiliary } else { &self.backward };
        let mut sums = [F128::ZERO; 2];
        for (pair, &eq) in suffix.iter().enumerate() {
            let lo = pair*2*BITS;
            let hi = lo + BITS;
            let mut constant = F128::ZERO;
            let mut quadratic = F128::ZERO;
            for j in 0..BITS {
                let j1 = along(j,1);
                let j2 = along(j,2);
                let f1 = self.forward[lo+j1];
                let f2 = self.forward[lo+j2];
                let b1 = self.backward[lo+j1];
                let b2 = other[lo+j2];
                constant += weights.forward[j] * (self.forward[lo+j] + (F128::ONE+f1)*f2)
                    + local[j] * (self.backward[lo+j] + (F128::ONE+b1)*b2);
                quadratic += weights.forward[j] * ((f1+self.forward[hi+j1])*(f2+self.forward[hi+j2]))
                    + local[j] * ((b1+self.backward[hi+j1])*(b2+other[hi+j2]));
                if !cross {
                    constant += weights.direct[j] * self.backward[lo+j];
                }
            }
            sums[0] += eq * constant;
            sums[1] += eq * quadratic;
        }
        sums
    }

    pub fn bind(&mut self, challenge: F128) {
        for table in [&mut self.forward, &mut self.backward, &mut self.auxiliary] {
            for pair in 0..table.len()/(2*BITS) {
                for j in 0..BITS {
                    let lo = 2*pair*BITS+j;
                    table[pair*BITS+j] = interp(table[lo], table[lo+BITS], challenge);
                }
            }
            table.truncate(table.len()/2);
        }
    }

    pub fn positions(&self, weights: &LayerWeights, local: &[F128]) -> PositionTables {
        assert_eq!(self.rows(), 1);
        let mut tables = PositionTables::cycle(&weights.forward, &vec![F128::ZERO; BITS], &self.forward);
        let second = if self.auxiliary.is_empty() {
            PositionTables::cycle(local, &weights.direct, &self.backward)
        } else {
            PositionTables::cross(local, &self.backward, &self.auxiliary)
        };
        tables.append(second);
        tables
    }
}

mod packed;
pub use packed::PackedInstances;
