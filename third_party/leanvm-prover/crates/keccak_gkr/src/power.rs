//! The field in the power basis of a challenge `s`: an element is its 128 coefficients on
//! `1, s, ..., s^127`, and a product is a carry-less one reduced modulo the minimal polynomial
//! of `s`.
//!
//! The rounds after the bit-level ones stay in this basis. Their tables come out of carry-less
//! sums already in it, and moving every entry to the standard basis would cost more than
//! reducing by a dense modulus does.
//!
//! A table row is laid out by word: word `k` of entry `j` at `k * width + j`.

use primitives::field::F128;
use primitives::field::gf2_64::mul_wide;

use crate::basis::{PolyEval, PowerBasis, add_mul};

pub type Element = [u64; 2];

/// A row kernel's vector form, where one is compiled and its first argument (a row's or a run's width) is whole
/// vectors of it, else `portable`. The caller bounds every row.
macro_rules! row_kernel {
    ($width:expr, $kernel:ident($($arg:expr),*), $portable:expr) => {
        cfg_select! {
            all(target_arch = "x86_64", target_feature = "avx2", target_feature = "pclmulqdq") => {
                if $width.is_multiple_of(x86::STEP) {
                    // SAFETY: the features are enabled at compile time, and the caller bounds every row.
                    unsafe { x86::$kernel($($arg),*) }
                } else {
                    $portable
                }
            }
            all(target_arch = "aarch64", target_feature = "aes") => {
                if $width.is_multiple_of(2) {
                    // SAFETY: the feature is enabled at compile time, and the caller bounds every row.
                    unsafe { neon::$kernel($($arg),*) }
                } else {
                    $portable
                }
            }
            _ => $portable,
        }
    };
}

// Fixed (25 lanes x 64 positions) quad with an explicit C ABI. Do not pass Rust fat
// pointers or depend on the field order of PowerField. Other widths keep the generic path.
#[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
core::arch::global_asm!(include_str!("chi_quad_x86.s"), options(att_syntax, raw));
#[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
unsafe extern "C" {
    fn rf_chi_quad(a: *const u64, c: *const u64, rows: *const *const u64, reduction: *const u64, sums: *mut u64);
}

pub struct PowerField {
    pub basis: PowerBasis,
    /// `s^128`, the modulus without its leading term.
    modulus: Element,
    /// `s^128` in the standard basis (for Horner evaluation of wider polynomials via `self.eval`).
    s128: F128,
    /// `floor(x^256 / modulus)` without its leading term, for Barrett's reduction.
    barrett: Element,
    eval: PolyEval,
}

/// The carry-less product of two elements, four words.
#[inline(always)]
fn mul_wide2(a: &Element, b: &Element) -> [u64; 4] {
    let mut out = [0u64; 4];
    add_mul(&mut out, a, b);
    out
}

impl PowerField {
    /// `None` when `s` lies in a proper subfield.
    pub fn new(s: F128) -> Option<Self> {
        let basis = PowerBasis::new(s)?;
        let mut power = F128::ONE;
        for _ in 0..128 {
            power *= s;
        }
        let modulus = basis.to_poly(power);
        // Long division of `x^256` by `x^128 + modulus`.
        let mut dividend = [0u64; 5];
        dividend[4] = 1;
        let mut barrett = [0u64; 2];
        for bit in (128..=256).rev() {
            if dividend[bit / 64] >> (bit % 64) & 1 == 1 {
                let shift = bit - 128;
                if shift < 128 {
                    barrett[shift / 64] |= 1 << (shift % 64);
                }
                dividend[bit / 64] ^= 1 << (bit % 64);
                let (words, bits) = (shift / 64, shift % 64);
                for (i, &m) in modulus.iter().enumerate() {
                    dividend[words + i] ^= m << bits;
                    if bits > 0 {
                        dividend[words + i + 1] ^= m >> (64 - bits);
                    }
                }
            }
        }
        Some(Self {
            basis,
            modulus,
            s128: power,
            barrett,
            eval: PolyEval::new(s, 16),
        })
    }

    #[inline]
    pub fn to_poly(&self, a: F128) -> Element {
        self.basis.to_poly(a)
    }

    #[inline]
    pub fn to_poly_8(&self, a: &[F128; 8]) -> [Element; 8] {
        self.basis.to_poly_8(a)
    }

    #[inline]
    pub fn to_field(&self, a: &Element) -> F128 {
        self.eval.eval(a)
    }

    #[inline]
    pub fn to_field_8(&self, a: &[Element; 8]) -> [F128; 8] {
        self.eval.eval_8(a)
    }

    /// Evaluate a 5-word polynomial in `s` via Horner's rule over `self.eval` (no 40-byte `PolyEval` table build).
    #[inline]
    pub fn eval5(&self, w: &[u64; 5]) -> F128 {
        let hi = self.eval.eval(&[w[4], 0]);
        let mid = self.eval.eval(&[w[2], w[3]]) + self.s128 * hi;
        self.eval.eval(&[w[0], w[1]]) + self.s128 * mid
    }

    /// A polynomial of at most 256 coefficients, modulo the minimal polynomial.
    #[inline(always)]
    pub fn reduce(&self, p: &[u64; 4]) -> Element {
        let high: Element = [p[2], p[3]];
        // The quotient: `high`, plus the top half of `high * barrett`.
        let t = mul_wide2(&high, &self.barrett);
        let q: Element = [high[0] ^ t[2], high[1] ^ t[3]];
        let r = mul_wide2(&q, &self.modulus);
        [p[0] ^ r[0], p[1] ^ r[1]]
    }

    /// [`Self::reduce`] of a polynomial of three words, whose high half is its word 2 alone: most of the products
    /// vanish.
    #[inline(always)]
    fn reduce3(&self, p: &[u64; 3]) -> Element {
        let q = p[2] ^ (mul_wide(p[2], self.barrett[1]) >> 64) as u64;
        let mut r = [0u64; 3];
        add_mul(&mut r, &[q], &self.modulus);
        [p[0] ^ r[0], p[1] ^ r[1]]
    }

    /// The split constants of `c`: `c` and `c * x^64`, reduced. A product by `c` is then the other factor's words
    /// times these, three words reduced once, where a product of two elements is four words and a full reduction.
    /// The table's passes multiply this way, by what is fixed for the pass: a fold by its challenge, a round's
    /// factor by the position weights.
    #[inline(always)]
    pub fn split(&self, c: &Element) -> [Element; 2] {
        if self.modulus[1] == 0 && self.barrett[1] == 0 {
            let p = mul_wide(c[1], self.modulus[0]);
            [*c, [p as u64, c[0] ^ (p >> 64) as u64]]
        } else {
            [*c, self.reduce3(&[0, c[0], c[1]])]
        }
    }

    /// Sparse modulus `modulus[0]` when `modulus[1] == 0 && barrett[1] == 0 && (modulus[0] >> 56) == 0` (`X^128 = 0x87`).
    #[allow(dead_code)]
    #[inline(always)]
    pub(crate) fn sparse_mod0(&self) -> Option<u64> {
        if self.modulus[1] == 0 && self.barrett[1] == 0 && (self.modulus[0] >> 56) == 0 {
            Some(self.modulus[0])
        } else {
            None
        }
    }

    /// The split constants of a row's entries, a row each.
    #[allow(dead_code)]
    pub fn split_row(&self, row: &[u64], width: usize) -> Vec<u64> {
        let mut out = vec![0u64; 4 * width];
        // lvm6 `par-kernel`: the positions' split constants on the pool (the same words), set in order
        let splits: Vec<[Element; 2]> = if parallel::in_task() {
            (0..width).map(|j| self.split(&get(row, width, j))).collect()
        } else {
            parallel::map_collect(width, |j| self.split(&get(row, width, j)))
        };
        for (j, split) in splits.iter().enumerate() {
            for (out, c) in out.chunks_exact_mut(2 * width).zip(split) {
                set(out, width, j, c);
            }
        }
        out
    }

    /// `a` times the element whose split constants are `split`.
    #[inline(always)]
    fn mul_split(&self, a: &Element, split: &[Element; 2]) -> Element {
        let mut product = [0u64; 3];
        add_split(&mut product, a, split);
        self.reduce3(&product)
    }

    /// The sums over a quad of rows `t0..t3` that the two rounds folding it into one row take, unreduced. With
    /// `F(t) = sum of B[j] * T2[j]`, where `B[j] = a[j] * T1[j] + c[j]`, reduced, `a` given by its split constants
    /// ([`Self::split_row`]), and `Q` the same without `c`: `F(t0)`, `Q(t0 + t1)`, `F(t2)`, `Q(t2 + t3)`, `F(t1)`,
    /// `Q(t0 + t2)`, `Q(t1 + t3)` and `Q(t0 + t1 + t2 + t3)`. `T1` and `T2` read their row a run of `run` entries
    /// at a time: `T1[r + o] = t[s1 + o]` and `T2[r + o] = t[s2 + o]`, `(s1, s2)` the `r / run`-th of `sources`.
    #[inline]
    pub(crate) fn chi_quad(&self, weights: &[u64], constants: &[u64], rows: [&[u64]; 4]) -> [[u64; 4]; 8] {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
        {
            assert!(weights.len() >= 6400 && constants.len() >= 3200 && rows.iter().all(|r| r.len() >= 3200));
            let ptrs = rows.map(|r| r.as_ptr());
            // The assembly's one-product reduction requires a modulus
            // X^128 + c where c fits in the low word.
            assert_eq!((self.modulus[1], self.barrett[1]), (0, 0));
            let reduction = [self.modulus[0]];
            let mut out = [[0u64; 4]; 8];
            // SAFETY: statically generated source offsets describe a cyclic shift by one
            // and two in each 5-lane row; each source run stays within 1600 positions.
            unsafe {
                rf_chi_quad(
                    weights.as_ptr(),
                    constants.as_ptr(),
                    ptrs.as_ptr(),
                    reduction.as_ptr(),
                    out.as_mut_ptr().cast(),
                );
            }
            out
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
        {
            const SHIFTED: [(usize, usize); 25] = {
                let mut out = [(0usize, 0usize); 25];
                let mut i = 0;
                while i < 25 {
                    let base = 5 * (i / 5);
                    out[i] = (64 * ((i + 1) % 5 + base), 64 * ((i + 2) % 5 + base));
                    i += 1;
                }
                out
            };
            self.quad_sums(weights, constants, rows, 1600, 64, &SHIFTED)
        }
    }

    pub fn quad_sums(
        &self,
        a: &[u64],
        c: &[u64],
        t: [&[u64]; 4],
        width: usize,
        run: usize,
        sources: &[(usize, usize)],
    ) -> [[u64; 4]; 8] {
        assert!(a.len() >= 4 * width && t.iter().chain([&c]).all(|row| row.len() >= 2 * width));
        assert!(width.is_multiple_of(run));
        assert!(sources.len() == width / run && sources.iter().all(|&(s1, s2)| s1.max(s2) + run <= width));
        row_kernel!(
            run,
            quad_sums(self, a, c, t, width, run, sources),
            self.quad_sums_portable(a, c, t, width, run, sources)
        )
    }

    pub fn quad_sums_portable(
        &self,
        a: &[u64],
        c: &[u64],
        t: [&[u64]; 4],
        width: usize,
        run: usize,
        sources: &[(usize, usize)],
    ) -> [[u64; 4]; 8] {
        let mut sums = [[0u64; 4]; 8];
        for (r, &(s1, s2)) in (0..width).step_by(run).zip(sources) {
            for o in 0..run {
                let w = [0, 1].map(|k| get(&a[2 * k * width..], width, r + o));
                let b = t.map(|t| self.mul_split(&get(t, width, s1 + o), &w));
                let y = t.map(|t| get(t, width, s2 + o));
                let terms = quad_terms(b, y, get(c, width, r + o), |a, b| add(&a, &b));
                for (sum, (b, y)) in sums.iter_mut().zip(terms) {
                    add_mul(sum, &b, &y);
                }
            }
        }
        sums
    }

    /// `dst[j] = lo[j] + sum over others of weight * (lo[j] + row[j])`: the rows' sum at weights that sum to one,
    /// `lo` at the weight left out. The products are summed before they are reduced, once.
    pub fn fold_row<const N: usize>(&self, dst: &mut [u64], lo: &[u64], others: [(&[u64], &Element); N], width: usize) {
        assert!(dst.len() >= 2 * width && lo.len() >= 2 * width);
        assert!(others.iter().all(|(row, _)| row.len() >= 2 * width));
        row_kernel!(
            width,
            fold_row(self, dst, lo, others, width),
            self.fold_row_portable(dst, lo, others, width)
        )
    }

    /// `dst[j] = wide[j]` reduced, for a row of three-word polynomials laid out by word.
    pub fn reduce_row(&self, dst: &mut [u64], wide: &[u64], width: usize) {
        assert!(dst.len() >= 2 * width && wide.len() >= 3 * width);
        row_kernel!(
            width,
            reduce_row(self, dst, wide, width),
            self.reduce_row_portable(dst, wide, width)
        )
    }

    pub fn reduce_row_portable(&self, dst: &mut [u64], wide: &[u64], width: usize) {
        for j in 0..width {
            let p = [wide[j], wide[width + j], wide[2 * width + j], 0];
            set(dst, width, j, &self.reduce(&p));
        }
    }

    pub fn fold_row_portable<const N: usize>(
        &self,
        dst: &mut [u64],
        lo: &[u64],
        others: [(&[u64], &Element); N],
        width: usize,
    ) {
        let others = others.map(|(row, weight)| (row, self.split(weight)));
        for j in 0..width {
            let l = get(lo, width, j);
            let mut product = [0u64; 3];
            for (row, split) in &others {
                add_split(&mut product, &add(&l, &get(row, width, j)), split);
            }
            set(dst, width, j, &add(&l, &self.reduce3(&product)));
        }
    }
}

#[inline(always)]
fn add(a: &Element, b: &Element) -> Element {
    [a[0] ^ b[0], a[1] ^ b[1]]
}

/// `product += a * c`, unreduced, for `c` given by its split constants.
#[inline(always)]
fn add_split(product: &mut [u64; 3], a: &Element, split: &[Element; 2]) {
    for (&a, c) in a.iter().zip(split) {
        add_mul(product, &[a], c);
    }
}

/// The factors whose products [`PowerField::quad_sums`] sums, in its order, from the four rows' `b = a * T1` and
/// `y = T2` at an entry: `c` is in every row's `B`, so not in a sum of two.
#[inline(always)]
fn quad_terms<T: Copy>(b: [T; 4], y: [T; 4], c: T, add: impl Fn(T, T) -> T) -> [(T, T); 8] {
    let (b02, b13, y02, y13) = (add(b[0], b[2]), add(b[1], b[3]), add(y[0], y[2]), add(y[1], y[3]));
    [
        (add(b[0], c), y[0]),
        (add(b[0], b[1]), add(y[0], y[1])),
        (add(b[2], c), y[2]),
        (add(b[2], b[3]), add(y[2], y[3])),
        (add(b[1], c), y[1]),
        (b02, y02),
        (b13, y13),
        (add(b02, b13), add(y02, y13)),
    ]
}

/// Entry `j` of a row.
#[inline(always)]
pub fn get(row: &[u64], width: usize, j: usize) -> Element {
    [row[j], row[width + j]]
}

#[inline(always)]
pub fn set(row: &mut [u64], width: usize, j: usize, value: &Element) {
    for k in 0..2 {
        row[k * width + j] = value[k];
    }
}

/// The x86 kernels on a register of [`Vector`](crate::clmul::Vector) lanes, two entries to a lane.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "pclmulqdq"))]
mod x86 {
    use super::*;
    use crate::clmul::{V, Vector};

    /// Entries to a register.
    pub const STEP: usize = 2 * V::N;

    #[inline(always)]
    unsafe fn load2(row: &[u64], width: usize, j: usize) -> [V; 2] {
        unsafe { std::array::from_fn(|k| V::load(row.as_ptr().add(k * width + j))) }
    }

    #[inline(always)]
    unsafe fn store2(row: &mut [u64], width: usize, j: usize, value: [V; 2]) {
        for (k, v) in value.into_iter().enumerate() {
            unsafe { V::store(row.as_mut_ptr().add(k * width + j), v) };
        }
    }

    #[inline(always)]
    fn xor2(a: &[V; 2], b: &[V; 2]) -> [V; 2] {
        std::array::from_fn(|k| a[k].xor(b[k]))
    }

    /// Word `w` of a product from its partial sums by offset, in the low word of each lane.
    #[inline(always)]
    fn word(sums: &[V; 3], w: usize) -> V {
        let low = if w < 3 { sums[w] } else { V::zero() };
        let high = if w > 0 { sums[w - 1].high() } else { V::zero() };
        low.xor(high)
    }

    /// [`PowerField::reduce3`] of the polynomials given by their words in the low word of each lane,
    /// using pre-splatted `barrett[1]` and `modulus[0..2]`.
    #[inline(always)]
    fn reduce3_with(barrett1: V, mod0: V, mod1: V, p: &[V; 3]) -> [V; 2] {
        let q = p[2].xor(p[2].clmul::<0x00>(barrett1).high());
        let r0 = q.clmul::<0x00>(mod0);
        let r1 = q.clmul::<0x00>(mod1);
        [r0.xor(p[0]), r1.xor3(r0.high(), p[1])]
    }

    /// `sums += a * c`, for the entries of `a` and the elements `c` whose split constants are `split`
    /// ([`PowerField::split`]): word `k` of an entry times constant `k`, summed by word offset for the even and
    /// the odd entries.
    #[inline(always)]
    fn add_split(sums: &mut [[V; 3]; 2], a: &[V; 2], split: &[[V; 2]; 2]) {
        for (a, c) in a.iter().zip(split) {
            for (m, &c) in c.iter().enumerate() {
                sums[0][m] = sums[0][m].xor(a.clmul::<0x00>(c));
                sums[1][m] = sums[1][m].xor(a.clmul::<0x11>(c));
            }
        }
    }

    /// The even and the odd entries' reductions, interleaved back.
    #[inline(always)]
    fn reduce_pair_with(barrett1: V, mod0: V, mod1: V, sums: &[[V; 3]; 2]) -> [V; 2] {
        let [even, odd] = sums.map(|sums| reduce3_with(barrett1, mod0, mod1, &std::array::from_fn(|w| word(&sums, w))));
        std::array::from_fn(|k| even[k].unpacklo(odd[k]))
    }

    #[inline(always)]
    fn mul_split_with(barrett1: V, mod0: V, mod1: V, a: &[V; 2], split: &[[V; 2]; 2]) -> [V; 2] {
        let mut sums = [[V::zero(); 3]; 2];
        add_split(&mut sums, a, split);
        reduce_pair_with(barrett1, mod0, mod1, &sums)
    }

    #[inline(always)]
    fn add_prod(acc: &mut [V; 3], b: [V; 2], y: [V; 2]) {
        let b01 = b[0].xor(b[1]);
        let y01 = y[0].xor(y[1]);
        acc[0] = acc[0].xor3(b[0].clmul::<0x00>(y[0]), b[0].clmul::<0x11>(y[0]));
        acc[1] = acc[1].xor3(b01.clmul::<0x00>(y01), b01.clmul::<0x11>(y01));
        acc[2] = acc[2].xor3(b[1].clmul::<0x00>(y[1]), b[1].clmul::<0x11>(y[1]));
    }

    pub unsafe fn quad_sums(
        field: &PowerField,
        a: &[u64],
        c: &[u64],
        t: [&[u64]; 4],
        width: usize,
        run: usize,
        sources: &[(usize, usize)],
    ) -> [[u64; 4]; 8] {
        // Tile into L1-resident chunks of `TILE` vector steps (1 full 64-element lane = 4 KiB on AVX-512)
        // and split Pass 1 (`mul_split`) from Pass 2a (`acc[0..4]`) and Pass 2b (`acc[4..8]`) so peak live
        // registers stay <= 26 ZMMs (eliminating register spills on every iteration).
        const TILE: usize = 8;
        let barrett1 = V::splat(field.barrett[1]);
        let mod0 = V::splat(field.modulus[0]);
        let mod1 = V::splat(field.modulus[1]);
        let mut acc_lo = [[V::zero(); 3]; 4];
        let mut acc_hi = [[V::zero(); 3]; 4];
        let mut b_buf = [core::mem::MaybeUninit::<[[V; 2]; 4]>::uninit(); TILE];
        for (r, &(s1, s2)) in (0..width).step_by(run).zip(sources) {
            for tile_o in (0..run).step_by(TILE * STEP) {
                let n_chunks = ((run - tile_o) / STEP).min(TILE);
                // Pass 1: compute `b[row] = mul_split(t[row], w)` one row at a time into L1 `b_buf`.
                for (k, slot) in b_buf[..n_chunks].iter_mut().enumerate() {
                    let o = tile_o + k * STEP;
                    // SAFETY: the caller bounds every row and run, `a` at two rows, one to each constant.
                    let w = unsafe { [0, 1].map(|m| load2(&a[2 * m * width..], width, r + o)) };
                    let b: [[V; 2]; 4] = std::array::from_fn(|row| {
                        // SAFETY: caller bounds `s1 + run <= width`.
                        let x = unsafe { load2(t[row], width, s1 + o) };
                        mul_split_with(barrett1, mod0, mod1, &x, &w)
                    });
                    slot.write(b);
                }
                // Pass 2a: accumulate terms 0..4 into `acc_lo` (12 accumulator regs).
                for (k, slot) in b_buf[..n_chunks].iter().enumerate() {
                    let o = tile_o + k * STEP;
                    // SAFETY: Pass 1 initialized `b_buf[..n_chunks]`, and caller bounds `r + run <= width`, `s2 + run <= width`.
                    unsafe {
                        let b = slot.assume_init_ref();
                        let cv = load2(c, width, r + o);
                        let (y0, y1) = (load2(t[0], width, s2 + o), load2(t[1], width, s2 + o));
                        add_prod(&mut acc_lo[0], xor2(&b[0], &cv), y0);
                        add_prod(&mut acc_lo[1], xor2(&b[0], &b[1]), xor2(&y0, &y1));
                        let (y2, y3) = (load2(t[2], width, s2 + o), load2(t[3], width, s2 + o));
                        add_prod(&mut acc_lo[2], xor2(&b[2], &cv), y2);
                        add_prod(&mut acc_lo[3], xor2(&b[2], &b[3]), xor2(&y2, &y3));
                    }
                }
                // Pass 2b: accumulate terms 4..8 into `acc_hi` (12 accumulator regs).
                for (k, slot) in b_buf[..n_chunks].iter().enumerate() {
                    let o = tile_o + k * STEP;
                    // SAFETY: Pass 1 initialized `b_buf[..n_chunks]`, and caller bounds `r + run <= width`, `s2 + run <= width`.
                    unsafe {
                        let b = slot.assume_init_ref();
                        let cv = load2(c, width, r + o);
                        let y1 = load2(t[1], width, s2 + o);
                        add_prod(&mut acc_hi[0], xor2(&b[1], &cv), y1);
                        let y3 = load2(t[3], width, s2 + o);
                        let b13 = xor2(&b[1], &b[3]);
                        let y13 = xor2(&y1, &y3);
                        add_prod(&mut acc_hi[2], b13, y13);
                        let (y0, y2) = (load2(t[0], width, s2 + o), load2(t[2], width, s2 + o));
                        let b02 = xor2(&b[0], &b[2]);
                        let y02 = xor2(&y0, &y2);
                        add_prod(&mut acc_hi[1], b02, y02);
                        add_prod(&mut acc_hi[3], xor2(&b02, &b13), xor2(&y02, &y13));
                    }
                }
            }
        }
        let finish = |acc: [V; 3]| {
            let p0 = acc[0];
            let p1 = acc[2];
            let mid = acc[1].xor3(p0, p1);
            let mut out = [0u64; 4];
            for (s, sum) in [p0, mid, p1].iter().enumerate() {
                let sum = sum.sum();
                out[s] ^= sum as u64;
                out[s + 1] ^= (sum >> 64) as u64;
            }
            out
        };
        [
            finish(acc_lo[0]),
            finish(acc_lo[1]),
            finish(acc_lo[2]),
            finish(acc_lo[3]),
            finish(acc_hi[0]),
            finish(acc_hi[1]),
            finish(acc_hi[2]),
            finish(acc_hi[3]),
        ]
    }

    pub unsafe fn reduce_row(field: &PowerField, dst: &mut [u64], wide: &[u64], width: usize) {
        let barrett1 = V::splat(field.barrett[1]);
        let mod0 = V::splat(field.modulus[0]);
        let mod1 = V::splat(field.modulus[1]);
        for j in (0..width).step_by(STEP) {
            let w: [V; 3] = std::array::from_fn(|k| unsafe { V::load(wide.as_ptr().add(k * width + j)) });
            let [even, odd] = [0, 1].map(|half| {
                let at = |x: V| if half == 0 { x } else { x.high() };
                reduce3_with(barrett1, mod0, mod1, &w.map(at))
            });
            unsafe { store2(dst, width, j, std::array::from_fn(|k| even[k].unpacklo(odd[k]))) };
        }
    }

    fn use_fold_karatsuba() -> bool {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| std::env::var_os("LVM6_FOLD_KARATSUBA").is_none_or(|v| v != "0"))
    }

    pub unsafe fn fold_row<const N: usize>(
        field: &PowerField,
        dst: &mut [u64],
        lo: &[u64],
        others: [(&[u64], &Element); N],
        width: usize,
    ) {
        let mod0 = V::splat(field.modulus[0]);
        if const { N >= 2 }
            && field.modulus[1] == 0
            && field.barrett[1] == 0
            && (field.modulus[0] >> 56) == 0
            && use_fold_karatsuba()
        {
            // Karatsuba-3 across all `N` rows + 2-CLMUL sparse-modulus reduction per half:
            // for `N = 3`, cuts `vpclmulqdq` from 26 -> 22 (-15.4%) and live weight regs from 12 -> 9.
            let weights = others.map(|(row, w)| {
                let w0 = V::splat(w[0]);
                let w1 = V::splat(w[1]);
                let w01 = V::splat(w[0] ^ w[1]);
                (row, [w0, w1, w01])
            });
            for j in (0..width).step_by(STEP) {
                let l = unsafe { load2(lo, width, j) };
                let mut s0 = [V::zero(); 2];
                let mut s1 = [V::zero(); 2];
                let mut s2 = [V::zero(); 2];
                for &(row, [w0, w1, w01]) in &weights {
                    let r = unsafe { load2(row, width, j) };
                    let d0 = l[0].xor(r[0]);
                    let d1 = l[1].xor(r[1]);
                    let d01 = d0.xor(d1);
                    s0[0] = s0[0].xor(d0.clmul::<0x00>(w0));
                    s0[1] = s0[1].xor(d0.clmul::<0x11>(w0));
                    s2[0] = s2[0].xor(d1.clmul::<0x00>(w1));
                    s2[1] = s2[1].xor(d1.clmul::<0x11>(w1));
                    s1[0] = s1[0].xor(d01.clmul::<0x00>(w01));
                    s1[1] = s1[1].xor(d01.clmul::<0x11>(w01));
                }
                let [even, odd] = [0, 1].map(|h| {
                    let (a, b, c) = (s0[h], s1[h], s2[h]);
                    let mid = b.xor3(a, c);
                    // hi(c) * mod0 has degree <= 62 + 55 = 117 < 128.
                    let r3 = c.clmul::<0x01>(mod0);
                    // w2 = hi(mid) ^ lo(c) ^ hi(r3) in the low 64 bits of each lane.
                    let w2 = mid.high().xor3(c, r3.high());
                    // w2 * mod0 has degree <= 63 + 55 = 118 < 128 (zero carry past X^128).
                    let r2 = w2.clmul::<0x00>(mod0);
                    let out0 = a.xor(r2);
                    let out1 = a.high().xor3(mid, r3).xor(r2.high());
                    [out0, out1]
                });
                let reduced = std::array::from_fn(|k| even[k].unpacklo(odd[k]));
                unsafe { store2(dst, width, j, xor2(&l, &reduced)) };
            }
            return;
        }
        let barrett1 = V::splat(field.barrett[1]);
        let mod1 = V::splat(field.modulus[1]);
        let others = others.map(|(row, weight)| (row, field.split(weight).map(|c| c.map(V::splat))));
        for j in (0..width).step_by(STEP) {
            let l = unsafe { load2(lo, width, j) };
            let mut sums = [[V::zero(); 3]; 2];
            for (row, split) in &others {
                add_split(&mut sums, &xor2(&l, &unsafe { load2(row, width, j) }), split);
            }
            let reduced = if field.modulus[1] == 0 && field.barrett[1] == 0 {
                // A + X^64 B = (A + c * hi(B)) + X^64 lo(B).
                let [even, odd] = sums.map(|[a, b, _]| {
                    let v = a.xor(b.clmul::<0x01>(mod0));
                    [v, b.xor(v.high())]
                });
                std::array::from_fn(|k| even[k].unpacklo(odd[k]))
            } else {
                reduce_pair_with(barrett1, mod0, mod1, &sums)
            };
            unsafe { store2(dst, width, j, xor2(&l, &reduced)) };
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
mod neon {
    use core::arch::aarch64::*;

    use primitives::field::gf2_64::aarch64::{pmull_hi_asm as mul_hi, pmull_lo_asm as mul_lo};

    use super::*;

    /// Entries `j` and `j + 1` of a row, a lane each, by word.
    #[inline(always)]
    unsafe fn load2(row: &[u64], width: usize, j: usize) -> [uint64x2_t; 2] {
        unsafe { std::array::from_fn(|k| vld1q_u64(row.as_ptr().add(k * width + j))) }
    }

    #[inline(always)]
    unsafe fn xor2(a: &[uint64x2_t; 2], b: &[uint64x2_t; 2]) -> [uint64x2_t; 2] {
        unsafe { std::array::from_fn(|k| veorq_u64(a[k], b[k])) }
    }

    /// The products `a[i] * b[k]` of the listed word pairs, of each lane, as 128-bit sums by
    /// offset `i + k`.
    #[inline(always)]
    unsafe fn partial<const N: usize>(
        a: &[uint64x2_t; 2],
        b: &[uint64x2_t; 2],
        terms: [(usize, usize); N],
    ) -> [[uint64x2_t; 3]; 2] {
        unsafe {
            let mut out = [[vdupq_n_u64(0); 3]; 2];
            for (i, k) in terms {
                out[0][i + k] = veorq_u64(out[0][i + k], mul_lo(a[i], b[k]));
                out[1][i + k] = veorq_u64(out[1][i + k], mul_hi(a[i], b[k]));
            }
            out
        }
    }

    const ALL: [(usize, usize); 4] = [(0, 0), (0, 1), (1, 0), (1, 1)];

    /// Word `w` of each lane's product: the low half of its sum `w` and the high half of its
    /// sum `w - 1`.
    #[inline(always)]
    unsafe fn word(sums: &[[uint64x2_t; 3]; 2], w: usize) -> uint64x2_t {
        unsafe {
            let low = if w < 3 {
                vzip1q_u64(sums[0][w], sums[1][w])
            } else {
                vdupq_n_u64(0)
            };
            let high = if w > 0 {
                vzip2q_u64(sums[0][w - 1], sums[1][w - 1])
            } else {
                vdupq_n_u64(0)
            };
            veorq_u64(low, high)
        }
    }

    /// [`PowerField::reduce3`] of two polynomials, a lane each, given by their three words.
    #[inline(always)]
    unsafe fn reduce3(field: &PowerField, p: &[uint64x2_t; 3]) -> [uint64x2_t; 2] {
        unsafe {
            let barrett = vdupq_n_u64(field.barrett[1]);
            let q = veorq_u64(p[2], vzip2q_u64(mul_lo(p[2], barrett), mul_hi(p[2], barrett)));
            let modulus: [uint64x2_t; 2] = std::array::from_fn(|k| vdupq_n_u64(field.modulus[k]));
            let r = partial(&[q; 2], &modulus, [(0, 0), (0, 1)]);
            std::array::from_fn(|k| veorq_u64(p[k], word(&r, k)))
        }
    }

    #[inline(always)]
    unsafe fn store2(row: &mut [u64], width: usize, j: usize, value: &[uint64x2_t; 2]) {
        unsafe {
            for (k, &v) in value.iter().enumerate() {
                vst1q_u64(row.as_mut_ptr().add(k * width + j), v);
            }
        }
    }

    /// `sums += a * c`, for two entries of `a`, a lane each, and the elements `c` whose split constants are
    /// `split` ([`PowerField::split`]): word `k` of an entry times constant `k`, summed by word offset.
    #[inline(always)]
    unsafe fn add_split(sums: &mut [[uint64x2_t; 3]; 2], a: &[uint64x2_t; 2], split: &[[uint64x2_t; 2]; 2]) {
        unsafe {
            for (&a, c) in a.iter().zip(split) {
                for (m, &c) in c.iter().enumerate() {
                    sums[0][m] = veorq_u64(sums[0][m], mul_lo(a, c));
                    sums[1][m] = veorq_u64(sums[1][m], mul_hi(a, c));
                }
            }
        }
    }

    #[inline(always)]
    unsafe fn mul_split(field: &PowerField, a: &[uint64x2_t; 2], split: &[[uint64x2_t; 2]; 2]) -> [uint64x2_t; 2] {
        unsafe {
            let mut sums = [[vdupq_n_u64(0); 3]; 2];
            add_split(&mut sums, a, split);
            reduce3(field, &std::array::from_fn(|w| word(&sums, w)))
        }
    }

    pub unsafe fn quad_sums(
        field: &PowerField,
        a: &[u64],
        c: &[u64],
        t: [&[u64]; 4],
        width: usize,
        run: usize,
        sources: &[(usize, usize)],
    ) -> [[u64; 4]; 8] {
        unsafe {
            let mut acc = [[vdupq_n_u64(0); 3]; 8];
            for (r, &(s1, s2)) in (0..width).step_by(run).zip(sources) {
                for o in (0..run).step_by(2) {
                    // The caller bounds `a` at two rows, one to each constant.
                    let w = [0, 1].map(|k| load2(&a[2 * k * width..], width, r + o));
                    let b = t.map(|t| mul_split(field, &load2(t, width, s1 + o), &w));
                    let y = t.map(|t| load2(t, width, s2 + o));
                    let terms = quad_terms(b, y, load2(c, width, r + o), |a, b| xor2(&a, &b));
                    for (acc, (b, y)) in acc.iter_mut().zip(terms) {
                        let p = partial(&b, &y, ALL);
                        for s in 0..3 {
                            acc[s] = veorq_u64(acc[s], veorq_u64(p[0][s], p[1][s]));
                        }
                    }
                }
            }
            let finish = |acc: [uint64x2_t; 3]| {
                let mut out = [0u64; 4];
                for (s, &sum) in acc.iter().enumerate() {
                    out[s] ^= vgetq_lane_u64(sum, 0);
                    out[s + 1] ^= vgetq_lane_u64(sum, 1);
                }
                out
            };
            acc.map(finish)
        }
    }

    pub unsafe fn reduce_row(field: &PowerField, dst: &mut [u64], wide: &[u64], width: usize) {
        unsafe {
            for j in (0..width).step_by(2) {
                let w: [uint64x2_t; 3] = std::array::from_fn(|k| vld1q_u64(wide.as_ptr().add(k * width + j)));
                store2(dst, width, j, &reduce3(field, &w));
            }
        }
    }

    pub unsafe fn fold_row<const N: usize>(
        field: &PowerField,
        dst: &mut [u64],
        lo: &[u64],
        others: [(&[u64], &Element); N],
        width: usize,
    ) {
        unsafe {
            let others = others.map(|(row, weight)| (row, field.split(weight).map(|c| c.map(|x| vdupq_n_u64(x)))));
            for j in (0..width).step_by(2) {
                let l = load2(lo, width, j);
                let mut sums = [[vdupq_n_u64(0); 3]; 2];
                for (row, split) in &others {
                    add_split(&mut sums, &xor2(&l, &load2(row, width, j)), split);
                }
                let folded = reduce3(field, &std::array::from_fn(|w| word(&sums, w)));
                store2(dst, width, j, &xor2(&l, &folded));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use primitives::test_rng::Rng;

    #[test]
    fn arithmetic_matches_the_standard_basis() {
        let mut rng = Rng::new(41);
        let s = rng.ext();
        let field = PowerField::new(s).unwrap();
        let width = 16;
        let elements = |rng: &mut Rng| -> (Vec<F128>, Vec<u64>) {
            let values = rng.ext_vec(width);
            let mut row = vec![0u64; 2 * width];
            for (j, &v) in values.iter().enumerate() {
                set(&mut row, width, j, &field.to_poly(v));
            }
            (values, row)
        };
        let ((a0, ra0), (a1, ra1), (b0, rb0), (b1, rb1)) = (
            elements(&mut rng),
            elements(&mut rng),
            elements(&mut rng),
            elements(&mut rng),
        );
        // Runs of eight, `T1` read from the other run and `T2` from its own.
        let sources: Vec<_> = (0..width).step_by(8).map(|r| ((r + 8) % width, r)).collect();
        let split = field.split_row(&ra0, width);
        let rows: [&[u64]; 4] = [&rb0, &rb1, &ra0, &ra1];
        let sums = field.quad_sums(&split, &ra1, rows, width, 8, &sources);
        assert_eq!(sums, field.quad_sums_portable(&split, &ra1, rows, width, 8, &sources));
        // `F`, with the constant, and `Q`, without, of the sum of the rows picked.
        let value = |picked: &[usize], constant: F128| -> F128 {
            let t: Vec<F128> = (0..width)
                .map(|j| picked.iter().map(|&i| [&b0, &b1, &a0, &a1][i][j]).sum())
                .collect();
            (0..width)
                .map(|j| (a0[j] * t[(j + 8) % width] + constant * a1[j]) * t[j])
                .sum()
        };
        let (f, q) = (|i| value(&[i], F128::ONE), |picked| value(picked, F128::ZERO));
        let expected = [
            f(0),
            q(&[0, 1]),
            f(2),
            q(&[2, 3]),
            f(1),
            q(&[0, 2]),
            q(&[1, 3]),
            q(&[0, 1, 2, 3]),
        ];
        assert_eq!(sums.map(|sum| field.to_field(&field.reduce(&sum))), expected);

        let (challenge, weights) = (rng.ext(), rng.ext_vec(2));
        let [c, w0, w1] = [challenge, weights[0], weights[1]].map(|e| field.to_poly(e));
        let (mut fast, mut slow) = (vec![0u64; 2 * width], vec![0u64; 2 * width]);
        field.fold_row(&mut fast, &ra0, [(&ra1[..], &c)], width);
        field.fold_row_portable(&mut slow, &ra0, [(&ra1[..], &c)], width);
        assert_eq!(fast, slow);
        for j in 0..width {
            assert_eq!(
                field.to_field(&get(&fast, width, j)),
                primitives::multilinear::interp(a0[j], a1[j], challenge)
            );
        }
        let others = [(&ra1[..], &c), (&rb0[..], &w0), (&rb1[..], &w1)];
        field.fold_row(&mut fast, &ra0, others, width);
        field.fold_row_portable(&mut slow, &ra0, others, width);
        assert_eq!(fast, slow);
        for j in 0..width {
            let expected =
                a0[j] + challenge * (a0[j] + a1[j]) + weights[0] * (a0[j] + b0[j]) + weights[1] * (a0[j] + b1[j]);
            assert_eq!(field.to_field(&get(&fast, width, j)), expected);
        }
        let wide: Vec<u64> = (0..3 * width).map(|_| rng.next_u64()).collect();
        field.reduce_row(&mut fast, &wide, width);
        field.reduce_row_portable(&mut slow, &wide, width);
        assert_eq!(fast, slow);
        let eval = PolyEval::new(s, 24);
        for j in 0..width {
            let p = [wide[j], wide[width + j], wide[2 * width + j]];
            assert_eq!(field.to_field(&get(&fast, width, j)), eval.eval(&p));
        }
    }
}
