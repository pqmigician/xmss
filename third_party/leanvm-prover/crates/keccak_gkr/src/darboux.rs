//! Idea 085 Part A (`pack-v16-085a-darboux`): Exact Darboux 5-Cycle Symplectic/Affine χ Normal Form.
//!
//! For each 5-bit Keccak χ quintet `(a0, a1, a2, a3, a4)` at `(y, z)` (`320` quintets/state),
//! whenever the two non-adjacent pivots satisfy `v0 = w4 != 0` and `v2 = w1 != 0` (100% of all
//! dense layers `step >= 1`, with automatic fallback to baseline `Round` on sparse `step == 0`),
//! an invertible upper-triangular affine coordinate change maps the 5-term weighted χ quadratic form
//! into canonical 2-pair Darboux normal form:
//!
//!   F(a) = u0 * u1 + u2 * u3 + (s4 * a4)^2 + d4 * a4 + d5
//!
//! Compounding wins:
//! 1. Frobenius collapse: `sum_g (s4_g * a4_g)^2 = (sum_g s4_g * a4_g)^2 = U4(R)^2`, so all 320
//!    squares collapse into 4 scalar unreduced squarings per quad.
//! 2. 4.58x fewer `vpclmulqdq` in `chi_quad_darboux` (`17,600 -> 3,840`/quad): zero weight loads,
//!    zero constant loads, zero sparse reductions, and two 12-accumulator loops with 0 spills.
//! 3. `a4` NT slab decoupling (`5.00 MiB` via `Stream::copy`) shrinks the active Pass-0 `M=22` Tree
//!    table from `25.00 MiB` (forced NT to DRAM) to `20.06 MiB < 24 MiB` (100% L3-resident across
//!    Pass 1, cutting DRAM round-trips 5.0x) and cuts `fold_row` work by `-20%` (`20` vs `25` lanes).
//! 4. Exact end-of-`Tail` recovery via `a4(r_tail) = sum eq_tail[i] * a4[i]` + closed-form `5x5` inverse.

use std::sync::OnceLock;

use primitives::field::F128;
use primitives::field::gf2_64::mul_wide;
use verifier::keccak::BITS;

use crate::basis::add_mul;
use crate::power::{Element, PowerField, get};

/// Number of 5-lane Keccak χ quintets per 1,600-bit state (`5 * 64`).
pub const QUINTETS: usize = 320;
/// Active Darboux lanes (`u0, u1, u2, u3` for each of `5` rows `y = 0..5`).
pub const DARBOUX_LANES: usize = 20;
/// Number of `F128` elements in the 20 active Darboux lanes (`20 * 64 = 1,280`).
pub const DARBOUX_WIDTH: usize = DARBOUX_LANES * 64;
/// Offset of `U4` (`Element`) inside a Darboux row (`2 * 1,280 = 2,560`).
pub const DARBOUX_U4_OFF: usize = 2 * DARBOUX_WIDTH;
/// Offset of `L` (`Element`) inside a Darboux row (`2,562`).
pub const DARBOUX_L_OFF: usize = DARBOUX_U4_OFF + 2;
/// Words (`u64`) per Darboux row (`2,568` `u64`s = `20,544 B = 321 * 64 B`, exact 64B-aligned).
pub const DARBOUX_ROW: usize = DARBOUX_U4_OFF + 8;
/// Number of `F128` elements in the decoupled `a4` slab per row (`5 * 64 = 320`).
pub const A4_WIDTH: usize = QUINTETS;
/// Words (`u64`) per decoupled `a4` row (`2 * 320 = 640` `u64`s = `5,120 B = 80 * 64 B`, 64B-aligned).
pub const A4_ROW: usize = 2 * A4_WIDTH;

/// Number of `F128` elements in one Keccak `y`-row (`5` lanes × `64` positions = `320`).
pub const ROW_Y_WIDTH: usize = 320;
/// Words (`u64`) per raw Keccak `y`-row (`2 * 320 = 640` `u64`s = `5,120 B`, 64B-aligned).
pub const ROW_Y: usize = 2 * ROW_Y_WIDTH;

/// Number of `F128` elements in one `(y, z16)` quintet tile (`5` lanes × `16` positions = `80`, `093 B1`).
pub const TILE_Z16_WIDTH: usize = 80;
/// Words (`u64`) per `(y, z16)` quintet tile row (`2 * 80 = 160` `u64`s = `1,280 B`, 64B-aligned).
pub const TILE_Z16_ROW: usize = 2 * TILE_Z16_WIDTH;

/// Hoisted env toggle (`LVM6_PACK20_QUINTET=1|0`, default `0`) for Idea 093 Part B1:
/// `(y, z16)` `5.0 KiB` 4-row quintet-tile fusion (`9.0 KiB` total L1d working set vs `36.0 KiB` in `y`-row `DARBOUX_V2`).
/// Strictly orthogonal to `LVM6_DARBOUX_V2` (`1`+`1` = Quintet, `1`+`0` = `DARBOUX_V2` y-row, `0` = legacy `V1`).
#[inline]
pub fn pack20_quintet_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LVM6_PACK20_QUINTET")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    })
}

/// Hoisted env toggle (`LVM6_DARBOUX_CHI=1|0`, default `0`, EPYC ABBA `+3.8 ms` flat).
#[inline]
pub fn darboux_chi_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LVM6_DARBOUX_CHI")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    })
}

/// Hoisted env toggle (`LVM6_DARBOUX_V2=1|0`, default `0`, EPYC ABBA `+6.3 ms` flat) for Idea 092 Part A:
/// single-stream `DarbouxSlice` + `y`-row fused 4-row quad encode + direct NT `a4` stores +
/// L1d-resident `chi_quad_pairs_per_p` / `chi_quad_pairs_v2`.
#[inline]
pub fn darboux_v2_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LVM6_DARBOUX_V2")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    })
}

/// Hoisted env toggle (`LVM6_PACK18_PER_P=1|0`, default `1`) for Idea 093 Part B2:
/// per-`p` `8.19 KiB` L1d-tiled `chi_quad_pairs_per_p` with zero-spill Pass-B scheduling barrier
/// (eliminating the `4` ZMM spills/slice observed in `chi_quad_pairs_v2`).
#[inline]
pub fn pack18_per_p_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("LVM6_PACK18_PER_P").map(|v| v != "0").unwrap_or(true))
}

/// Exact square root in `GF(2^128)` (`x -> x^(2^127)`) via a 16-byte precomputed linear table.
#[inline]
pub fn f128_sqrt(x: F128) -> F128 {
    static TBL: OnceLock<[[F128; 256]; 16]> = OnceLock::new();
    let tbl = TBL.get_or_init(|| {
        let mut basis_sqrt = [F128::ZERO; 128];
        for b in 0..128 {
            let mut v = if b < 64 { F128::new(1u64 << b, 0) } else { F128::new(0, 1u64 << (b - 64)) };
            for _ in 0..127 {
                v = v.square();
            }
            basis_sqrt[b] = v;
        }
        let mut out = [[F128::ZERO; 256]; 16];
        for (byte_idx, row) in out.iter_mut().enumerate() {
            for j in 1usize..256 {
                let bit = j.trailing_zeros() as usize;
                row[j] = row[j & (j - 1)] + basis_sqrt[8 * byte_idx + bit];
            }
        }
        out
    });
    let [lo, hi] = x.to_limbs();
    let b0 = lo.to_le_bytes();
    let b1 = hi.to_le_bytes();
    let mut acc = F128::ZERO;
    for i in 0..8 {
        acc += tbl[i][b0[i] as usize];
        acc += tbl[8 + i][b1[i] as usize];
    }
    acc
}

/// Unreduced square of a 128-bit binary polynomial `u = [u0, u1]` in `F2[X]` -> `[u64; 4]`.
#[inline(always)]
fn square_wide(u: &Element) -> [u64; 4] {
    let p0 = mul_wide(u[0], u[0]);
    let p1 = mul_wide(u[1], u[1]);
    [p0 as u64, (p0 >> 64) as u64, p1 as u64, (p1 >> 64) as u64]
}

#[inline(always)]
fn mul_poly(field: &PowerField, a: &Element, b: &Element) -> Element {
    let mut wide = [0u64; 4];
    add_mul(&mut wide, a, b);
    field.reduce(&wide)
}

#[inline(always)]
fn xor_elem(a: &Element, b: &Element) -> Element {
    [a[0] ^ b[0], a[1] ^ b[1]]
}

#[inline(always)]
fn xor4(a: &mut [u64; 4], b: &[u64; 4]) {
    for k in 0..4 {
        a[k] ^= b[k];
    }
}

/// Word-major Karatsuba multiplier table over `QUINTETS = 320` entries:
/// `[lo[0..320], hi[0..320], (lo ^ hi)[0..320]]`.
struct KaratCoeff {
    words: Vec<u64>,
}

impl KaratCoeff {
    fn new() -> Self {
        Self { words: vec![0u64; 3 * QUINTETS] }
    }

    #[inline(always)]
    fn set(&mut self, g: usize, e: Element) {
        self.words[g] = e[0];
        self.words[QUINTETS + g] = e[1];
        self.words[2 * QUINTETS + g] = e[0] ^ e[1];
    }

    #[inline(always)]
    fn get_elem(&self, g: usize) -> Element {
        [self.words[g], self.words[QUINTETS + g]]
    }
}

/// Idea 092 Part A1: Single-stream slice-interleaved Darboux coefficients (`8` consecutive quintets = `2,048 B` = `32`
/// contiguous 64-byte cache lines). Replaces `12` separate heap streams with ONE sequential HW prefetch stream (`80 KiB` total).
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct DarbouxSlice {
    pub c10: [[u64; 8]; 3],
    pub v0: [[u64; 8]; 3],
    pub v4: [[u64; 8]; 3],
    pub c32: [[u64; 8]; 3],
    pub v2: [[u64; 8]; 3],
    pub c140: [[u64; 8]; 3],
    pub s4: [[u64; 8]; 3],
    pub d4: [[u64; 8]; 3],
    pub d0: [[u64; 8]; 2],
    pub d1: [[u64; 8]; 2],
    pub d2: [[u64; 8]; 2],
    pub d3: [[u64; 8]; 2],
}

const _: () = assert!(std::mem::size_of::<DarbouxSlice>() == 2048 && std::mem::align_of::<DarbouxSlice>() == 64);

impl DarbouxSlice {
    const ZERO: Self = Self {
        c10: [[0; 8]; 3],
        v0: [[0; 8]; 3],
        v4: [[0; 8]; 3],
        c32: [[0; 8]; 3],
        v2: [[0; 8]; 3],
        c140: [[0; 8]; 3],
        s4: [[0; 8]; 3],
        d4: [[0; 8]; 3],
        d0: [[0; 8]; 2],
        d1: [[0; 8]; 2],
        d2: [[0; 8]; 2],
        d3: [[0; 8]; 2],
    };
}

/// Reusable per-layer Darboux normal-form precomputation (stored inside `Scratch`, zero per-layer allocs).
pub struct DarbouxPlan {
    // F128 inverse coefficients for end-of-Tail 5x5 recovery
    v0_inv: Vec<F128>,
    v2_inv: Vec<F128>,
    c10_f: Vec<F128>,
    v4_f: Vec<F128>,
    c32_f: Vec<F128>,
    c140_f: Vec<F128>,
    d0_f: Vec<F128>,
    d1_f: Vec<F128>,
    d2_f: Vec<F128>,
    d3_f: Vec<F128>,
    // Legacy 12-stream PowerField Karatsuba encode tables (kept for `LVM6_DARBOUX_V2=0` ABBA & single-row `encode_row`)
    c10: KaratCoeff,
    v0: KaratCoeff,
    v4: KaratCoeff,
    c32: KaratCoeff,
    v2: KaratCoeff,
    c140: KaratCoeff,
    s4: KaratCoeff,
    d4: KaratCoeff,
    // Additive offsets d0..d3 in PowerField ([lo[320], hi[320]])
    d0: Vec<u64>,
    d1: Vec<u64>,
    d2: Vec<u64>,
    d3: Vec<u64>,
    // Idea 092 Part A1: Single-stream slice-interleaved coefficients (`40` × `2,048 B` = `80 KiB`, 64B-aligned)
    slices: Vec<DarbouxSlice>,
    sum_d5: Element,
    /// Pre-encoded Darboux image of the all-zero raw state (used for unused segments, if any).
    pub zero_darboux: Vec<u64>,
}

/// Per-quad running `(U4, L)` Karatsuba accumulators carried across `y = 0..5` in `DARBOUX-V2` fused encoding.
pub struct DarbouxQuadAcc<const N: usize> {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "pclmulqdq"))]
    u4_v: [[crate::clmul::V; 3]; N],
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "pclmulqdq"))]
    l_v: [[crate::clmul::V; 3]; N],
    u4_p: [[u64; 4]; N],
    l_p: [[u64; 4]; N],
    nt_used: bool,
}

impl DarbouxPlan {
    pub fn new() -> Self {
        Self {
            v0_inv: vec![F128::ZERO; QUINTETS],
            v2_inv: vec![F128::ZERO; QUINTETS],
            c10_f: vec![F128::ZERO; QUINTETS],
            v4_f: vec![F128::ZERO; QUINTETS],
            c32_f: vec![F128::ZERO; QUINTETS],
            c140_f: vec![F128::ZERO; QUINTETS],
            d0_f: vec![F128::ZERO; QUINTETS],
            d1_f: vec![F128::ZERO; QUINTETS],
            d2_f: vec![F128::ZERO; QUINTETS],
            d3_f: vec![F128::ZERO; QUINTETS],
            c10: KaratCoeff::new(),
            v0: KaratCoeff::new(),
            v4: KaratCoeff::new(),
            c32: KaratCoeff::new(),
            v2: KaratCoeff::new(),
            c140: KaratCoeff::new(),
            s4: KaratCoeff::new(),
            d4: KaratCoeff::new(),
            d0: vec![0u64; 2 * QUINTETS],
            d1: vec![0u64; 2 * QUINTETS],
            d2: vec![0u64; 2 * QUINTETS],
            d3: vec![0u64; 2 * QUINTETS],
            slices: vec![DarbouxSlice::ZERO; QUINTETS / 8],
            sum_d5: [0, 0],
            zero_darboux: vec![0u64; DARBOUX_ROW],
        }
    }

    /// Populate all Darboux coefficients for `weights` and `kappa` in `field`.
    /// Returns `false` immediately if any quintet has a zero pivot (`v0 == 0 || v2 == 0`, e.g. sparse `step == 0`).
    pub fn prepare(&mut self, field: &PowerField, weights: &[F128], kappa: F128) -> bool {
        debug_assert_eq!(weights.len(), BITS);
        // 1. Pivot guard + collect all 640 pivots for 1-inversion Montgomery batch inversion.
        let mut pivots = [F128::ZERO; 2 * QUINTETS];
        for y in 0..5 {
            let y_base = 320 * y;
            let g_base = 64 * y;
            for z in 0..64 {
                let v0 = weights[y_base + 256 + z]; // w4
                let v2 = weights[y_base + 64 + z];  // w1
                if v0.is_zero() || v2.is_zero() {
                    return false;
                }
                pivots[g_base + z] = v0;
                pivots[QUINTETS + g_base + z] = v2;
            }
        }
        // 2. Montgomery batch inversion: 1 `F128::inv` + 1,917 `F128` muls for all 640 pivots.
        let mut prefix = [F128::ZERO; 2 * QUINTETS];
        prefix[0] = pivots[0];
        for i in 1..(2 * QUINTETS) {
            prefix[i] = prefix[i - 1] * pivots[i];
        }
        let mut inv_acc = prefix[2 * QUINTETS - 1].inv();
        for i in (1..(2 * QUINTETS)).rev() {
            let inv_i = inv_acc * prefix[i - 1];
            inv_acc *= pivots[i];
            if i < QUINTETS {
                self.v0_inv[i] = inv_i;
            } else {
                self.v2_inv[i - QUINTETS] = inv_i;
            }
        }
        self.v0_inv[0] = inv_acc;

        // 3. Compute exact Darboux parameters per quintet and pack into PowerField tables.
        let mut sum_d5_f = F128::ZERO;
        for y in 0..5 {
            let y_base = 320 * y;
            let g_base = 64 * y;
            let dy_base = 256 * y;
            for z in 0..64 {
                let g = g_base + z;
                let w0 = weights[y_base + z];
                let w1 = weights[y_base + 64 + z];
                let w2 = weights[y_base + 128 + z];
                let w3 = weights[y_base + 192 + z];
                let w4 = weights[y_base + 256 + z];
                let (v0, v1, v2, v3, v4) = (w4, w0, w1, w2, w3);
                let l0 = kappa * (w0 + w3);
                let l1 = kappa * (w1 + w4);
                let l2 = kappa * (w2 + w0);
                let l3 = kappa * (w3 + w1);
                let l4 = kappa * (w4 + w2);

                let v0i = self.v0_inv[g];
                let v2i = self.v2_inv[g];
                let c10 = v1 * v0i;
                let c32 = v3 * v2i;
                let c140 = c10 * v4;
                let c4 = c140 * c32;
                let s4 = f128_sqrt(c4);

                let d1 = l0;
                let d0 = l1 * v0i;
                let d3 = l2 + l0 * c10;
                let d2 = l3 * v2i;
                let d4 = l4 + d0 * v4 + d3 * c32 + d2 * c140;
                let d5 = d0 * d1 + d2 * d3;
                sum_d5_f += d5;

                self.c10_f[g] = c10;
                self.v4_f[g] = v4;
                self.c32_f[g] = c32;
                self.c140_f[g] = c140;
                self.d0_f[g] = d0;
                self.d1_f[g] = d1;
                self.d2_f[g] = d2;
                self.d3_f[g] = d3;

                let c10p = field.to_poly(c10);
                let v0p = field.to_poly(v0);
                let v4p = field.to_poly(v4);
                let c32p = field.to_poly(c32);
                let v2p = field.to_poly(v2);
                let c140p = field.to_poly(c140);
                let s4p = field.to_poly(s4);
                let d4p = field.to_poly(d4);
                self.c10.set(g, c10p);
                self.v0.set(g, v0p);
                self.v4.set(g, v4p);
                self.c32.set(g, c32p);
                self.v2.set(g, v2p);
                self.c140.set(g, c140p);
                self.s4.set(g, s4p);
                self.d4.set(g, d4p);

                let d0p = field.to_poly(d0);
                let d1p = field.to_poly(d1);
                let d2p = field.to_poly(d2);
                let d3p = field.to_poly(d3);
                self.d0[g] = d0p[0];
                self.d0[QUINTETS + g] = d0p[1];
                self.d1[g] = d1p[0];
                self.d1[QUINTETS + g] = d1p[1];
                self.d2[g] = d2p[0];
                self.d2[QUINTETS + g] = d2p[1];
                self.d3[g] = d3p[0];
                self.d3[QUINTETS + g] = d3p[1];

                // Pack single-stream `DarbouxSlice[g / 8]` lane `g % 8`.
                let sl = &mut self.slices[g >> 3];
                let ln = g & 7;
                macro_rules! pack3 {
                    ($dst:expr, $e:expr) => {{
                        $dst[0][ln] = $e[0];
                        $dst[1][ln] = $e[1];
                        $dst[2][ln] = $e[0] ^ $e[1];
                    }};
                }
                pack3!(sl.c10, c10p);
                pack3!(sl.v0, v0p);
                pack3!(sl.v4, v4p);
                pack3!(sl.c32, c32p);
                pack3!(sl.v2, v2p);
                pack3!(sl.c140, c140p);
                pack3!(sl.s4, s4p);
                pack3!(sl.d4, d4p);
                sl.d0[0][ln] = d0p[0];
                sl.d0[1][ln] = d0p[1];
                sl.d1[0][ln] = d1p[0];
                sl.d1[1][ln] = d1p[1];
                sl.d2[0][ln] = d2p[0];
                sl.d2[1][ln] = d2p[1];
                sl.d3[0][ln] = d3p[0];
                sl.d3[1][ln] = d3p[1];

                // Pre-encoded image of all-zero raw row (`u_k = d_k`, `U4 = 0`, `L = sum d5`).
                let p0 = dy_base + z;
                self.zero_darboux[p0] = d0p[0];
                self.zero_darboux[DARBOUX_WIDTH + p0] = d0p[1];
                self.zero_darboux[p0 + 64] = d1p[0];
                self.zero_darboux[DARBOUX_WIDTH + p0 + 64] = d1p[1];
                self.zero_darboux[p0 + 128] = d2p[0];
                self.zero_darboux[DARBOUX_WIDTH + p0 + 128] = d2p[1];
                self.zero_darboux[p0 + 192] = d3p[0];
                self.zero_darboux[DARBOUX_WIDTH + p0 + 192] = d3p[1];
            }
        }
        let sum_d5 = field.to_poly(sum_d5_f);
        self.sum_d5 = sum_d5;
        self.zero_darboux[DARBOUX_U4_OFF] = 0;
        self.zero_darboux[DARBOUX_U4_OFF + 1] = 0;
        self.zero_darboux[DARBOUX_L_OFF] = sum_d5[0];
        self.zero_darboux[DARBOUX_L_OFF + 1] = sum_d5[1];
        for k in (DARBOUX_L_OFF + 2)..DARBOUX_ROW {
            self.zero_darboux[k] = 0;
        }
        true
    }

    /// Encode one raw 1,600-element `PowerField` row (`3,200` `u64`s) into:
    /// - `dst_darboux` (`DARBOUX_ROW = 2,568` `u64`s: 20 active lanes + `U4` + `L` + 4 pad words),
    /// - `dst_a4` (`A4_ROW = 640` `u64`s: decoupled 5 `a4` lanes).
    #[inline]
    pub fn encode_row(&self, field: &PowerField, raw: &[u64], dst_darboux: &mut [u64], dst_a4: &mut [u64]) {
        debug_assert!(raw.len() >= 2 * BITS && dst_darboux.len() >= DARBOUX_ROW && dst_a4.len() >= A4_ROW);
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "pclmulqdq"))]
        if let Some(mod0) = field.sparse_mod0() {
            // SAFETY: AVX2+PCLMULQDQ (and AVX-512+VPCLMULQDQ on v4) enabled at compile time; bounds checked above.
            unsafe { x86::encode_row_sparse(self, field, mod0, raw, dst_darboux, dst_a4) };
            return;
        }
        self.encode_row_portable(field, raw, dst_darboux, dst_a4);
    }

    /// Initialize running `(U4, L)` accumulators for an `N`-row (`N = 4` or `2`) `y`-fused Darboux encode.
    #[inline]
    pub fn start_quad<const N: usize>(&self) -> DarbouxQuadAcc<N> {
        DarbouxQuadAcc {
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "pclmulqdq"))]
            u4_v: [[<crate::clmul::V as crate::clmul::Vector>::zero(); 3]; N],
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "pclmulqdq"))]
            l_v: [[<crate::clmul::V as crate::clmul::Vector>::zero(); 3]; N],
            u4_p: [[0u64; 4]; N],
            l_p: [[0u64; 4]; N],
            nt_used: false,
        }
    }

    /// Idea 092 Part A1: Encode one Keccak `y`-row (`y in 0..5`, `320` positions) across `N` rows (`N = 4` or `2`)
    /// directly from L1d-resident `raw_y` (`N * ROW_Y` `u64`s) using single-stream `DarbouxSlice` (`8` slices × `2 KiB`)
    /// and streaming `a4` directly to `dst_a4` via non-temporal stores when 64-byte aligned.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn encode_y_rows<const N: usize>(
        &self,
        field: &PowerField,
        y: usize,
        raw_y: &[u64],
        dst_darboux: &mut [u64],
        dst_a4: &mut [u64],
        acc: &mut DarbouxQuadAcc<N>,
    ) {
        debug_assert!(
            y < 5 && raw_y.len() >= N * ROW_Y && dst_darboux.len() >= N * DARBOUX_ROW && dst_a4.len() >= N * A4_ROW
        );
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "pclmulqdq"))]
        if let Some(mod0) = field.sparse_mod0() {
            let nt_a4 = ((dst_a4.as_ptr() as usize) & 63) == 0;
            acc.nt_used |= nt_a4;
            // SAFETY: AVX2+PCLMULQDQ (and AVX-512+VPCLMULQDQ on v4) enabled at compile time; bounds checked above.
            unsafe {
                x86::encode_y_rows_sparse::<N>(
                    &self.slices[8 * y..8 * (y + 1)],
                    mod0,
                    y,
                    raw_y,
                    dst_darboux,
                    dst_a4,
                    &mut acc.u4_v,
                    &mut acc.l_v,
                    nt_a4,
                );
            }
            return;
        }
        self.encode_y_rows_portable::<N>(field, y, raw_y, dst_darboux, dst_a4, &mut acc.u4_p, &mut acc.l_p);
    }

    /// Idea 093 Part B1 (`LVM6_PACK20_QUINTET`): encode ONE `(y, z16)` quintet tile (`2` slices = `16` quintets,
    /// `5.0 KiB` `raw_tile` + `4.0 KiB` `DarbouxSlice` = `9.0 KiB` L1d-resident) for `N` rows (`4` or `2`).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn encode_yz16_rows<const N: usize>(
        &self,
        field: &PowerField,
        y: usize,
        z16: usize,
        raw_tile: &[u64],
        dst_darboux: &mut [u64],
        dst_a4: &mut [u64],
        acc: &mut DarbouxQuadAcc<N>,
    ) {
        debug_assert!(
            y < 5
                && z16 < 4
                && raw_tile.len() >= N * TILE_Z16_ROW
                && dst_darboux.len() >= N * DARBOUX_ROW
                && dst_a4.len() >= N * A4_ROW
        );
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "pclmulqdq"))]
        if let Some(mod0) = field.sparse_mod0() {
            let nt_a4 = ((dst_a4.as_ptr() as usize) & 63) == 0;
            acc.nt_used |= nt_a4;
            let sl_base = 8 * y + 2 * z16;
            // SAFETY: AVX2+PCLMULQDQ (and AVX-512+VPCLMULQDQ on v4) enabled at compile time; bounds checked above.
            unsafe {
                x86::encode_yz16_rows_sparse::<N>(
                    &self.slices[sl_base..sl_base + 2],
                    mod0,
                    y,
                    z16,
                    raw_tile,
                    dst_darboux,
                    dst_a4,
                    &mut acc.u4_v,
                    &mut acc.l_v,
                    nt_a4,
                );
            }
            return;
        }
        self.encode_yz16_rows_portable::<N>(field, y, z16, raw_tile, dst_darboux, dst_a4, &mut acc.u4_p, &mut acc.l_p);
    }

    /// Finalize an `N`-row `y`-fused Darboux encode after `y = 0..5`: issue `_mm_sfence()` if NT stores were used,
    /// reduce `(U4, L)` once per row, and write the 8-word Darboux tail.
    #[inline]
    pub fn finish_quad<const N: usize>(
        &self,
        field: &PowerField,
        dst_darboux: &mut [u64],
        acc: DarbouxQuadAcc<N>,
    ) {
        debug_assert!(dst_darboux.len() >= N * DARBOUX_ROW);
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "pclmulqdq"))]
        if field.sparse_mod0().is_some() {
            // SAFETY: AVX2+PCLMULQDQ enabled at compile time; bounds checked above.
            unsafe {
                if acc.nt_used {
                    core::arch::x86_64::_mm_sfence();
                }
                for k in 0..N {
                    let row = &mut dst_darboux[k * DARBOUX_ROW..][..DARBOUX_ROW];
                    let u4 = field.reduce(&x86::finish_acc(acc.u4_v[k]));
                    let l = xor_elem(&field.reduce(&x86::finish_acc(acc.l_v[k])), &self.sum_d5);
                    row[DARBOUX_U4_OFF] = u4[0];
                    row[DARBOUX_U4_OFF + 1] = u4[1];
                    row[DARBOUX_L_OFF] = l[0];
                    row[DARBOUX_L_OFF + 1] = l[1];
                    for w in (DARBOUX_L_OFF + 2)..DARBOUX_ROW {
                        row[w] = 0;
                    }
                }
            }
            return;
        }
        let _ = acc.nt_used;
        for k in 0..N {
            let row = &mut dst_darboux[k * DARBOUX_ROW..][..DARBOUX_ROW];
            let u4 = field.reduce(&acc.u4_p[k]);
            let l = xor_elem(&field.reduce(&acc.l_p[k]), &self.sum_d5);
            row[DARBOUX_U4_OFF] = u4[0];
            row[DARBOUX_U4_OFF + 1] = u4[1];
            row[DARBOUX_L_OFF] = l[0];
            row[DARBOUX_L_OFF + 1] = l[1];
            for w in (DARBOUX_L_OFF + 2)..DARBOUX_ROW {
                row[w] = 0;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_y_rows_portable<const N: usize>(
        &self,
        field: &PowerField,
        y: usize,
        raw_y: &[u64],
        dst_darboux: &mut [u64],
        dst_a4: &mut [u64],
        acc_u4: &mut [[u64; 4]; N],
        acc_l: &mut [[u64; 4]; N],
    ) {
        let g_base = 64 * y;
        let dy_base = 256 * y;
        let slices = &self.slices[8 * y..8 * (y + 1)];
        for sl in 0..8 {
            let s = &slices[sl];
            for k in 0..N {
                let raw = &raw_y[k * ROW_Y..][..ROW_Y];
                let d_row = &mut dst_darboux[k * DARBOUX_ROW..][..DARBOUX_ROW];
                let a4_row = &mut dst_a4[k * A4_ROW..][..A4_ROW];
                for ln in 0..8 {
                    let z = 8 * sl + ln;
                    let g = g_base + z;
                    let a0 = [raw[z], raw[ROW_Y_WIDTH + z]];
                    let a1 = [raw[64 + z], raw[ROW_Y_WIDTH + 64 + z]];
                    let a2 = [raw[128 + z], raw[ROW_Y_WIDTH + 128 + z]];
                    let a3 = [raw[192 + z], raw[ROW_Y_WIDTH + 192 + z]];
                    let a4 = [raw[256 + z], raw[ROW_Y_WIDTH + 256 + z]];
                    a4_row[g] = a4[0];
                    a4_row[A4_WIDTH + g] = a4[1];

                    let c10 = [s.c10[0][ln], s.c10[1][ln]];
                    let v0 = [s.v0[0][ln], s.v0[1][ln]];
                    let v4 = [s.v4[0][ln], s.v4[1][ln]];
                    let c32 = [s.c32[0][ln], s.c32[1][ln]];
                    let v2 = [s.v2[0][ln], s.v2[1][ln]];
                    let c140 = [s.c140[0][ln], s.c140[1][ln]];
                    let s4 = [s.s4[0][ln], s.s4[1][ln]];
                    let d4 = [s.d4[0][ln], s.d4[1][ln]];
                    let d0 = [s.d0[0][ln], s.d0[1][ln]];
                    let d1 = [s.d1[0][ln], s.d1[1][ln]];
                    let d2 = [s.d2[0][ln], s.d2[1][ln]];
                    let d3 = [s.d3[0][ln], s.d3[1][ln]];

                    let u0 = xor_elem(&xor_elem(&a0, &mul_poly(field, &a2, &c10)), &d0);
                    let mut w1 = [0u64; 4];
                    add_mul(&mut w1, &a1, &v0);
                    add_mul(&mut w1, &a4, &v4);
                    let u1 = xor_elem(&field.reduce(&w1), &d1);
                    let u2 = xor_elem(&xor_elem(&a2, &mul_poly(field, &a4, &c32)), &d2);
                    let mut w3 = [0u64; 4];
                    add_mul(&mut w3, &a3, &v2);
                    add_mul(&mut w3, &a4, &c140);
                    let u3 = xor_elem(&field.reduce(&w3), &d3);

                    add_mul(&mut acc_u4[k], &a4, &s4);
                    add_mul(&mut acc_l[k], &a4, &d4);

                    let p0 = dy_base + z;
                    d_row[p0] = u0[0];
                    d_row[DARBOUX_WIDTH + p0] = u0[1];
                    d_row[p0 + 64] = u1[0];
                    d_row[DARBOUX_WIDTH + p0 + 64] = u1[1];
                    d_row[p0 + 128] = u2[0];
                    d_row[DARBOUX_WIDTH + p0 + 128] = u2[1];
                    d_row[p0 + 192] = u3[0];
                    d_row[DARBOUX_WIDTH + p0 + 192] = u3[1];
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_yz16_rows_portable<const N: usize>(
        &self,
        field: &PowerField,
        y: usize,
        z16: usize,
        raw_tile: &[u64],
        dst_darboux: &mut [u64],
        dst_a4: &mut [u64],
        acc_u4: &mut [[u64; 4]; N],
        acc_l: &mut [[u64; 4]; N],
    ) {
        let g_base = 64 * y;
        let dy_base = 256 * y;
        let slices = &self.slices[8 * y + 2 * z16..8 * y + 2 * z16 + 2];
        for sl_local in 0..2 {
            let s = &slices[sl_local];
            for k in 0..N {
                let raw = &raw_tile[k * TILE_Z16_ROW..][..TILE_Z16_ROW];
                let d_row = &mut dst_darboux[k * DARBOUX_ROW..][..DARBOUX_ROW];
                let a4_row = &mut dst_a4[k * A4_ROW..][..A4_ROW];
                for ln in 0..8 {
                    let sub16 = 8 * sl_local + ln;
                    let z = 16 * z16 + sub16;
                    let g = g_base + z;
                    let a0 = [raw[sub16], raw[TILE_Z16_WIDTH + sub16]];
                    let a1 = [raw[16 + sub16], raw[TILE_Z16_WIDTH + 16 + sub16]];
                    let a2 = [raw[32 + sub16], raw[TILE_Z16_WIDTH + 32 + sub16]];
                    let a3 = [raw[48 + sub16], raw[TILE_Z16_WIDTH + 48 + sub16]];
                    let a4 = [raw[64 + sub16], raw[TILE_Z16_WIDTH + 64 + sub16]];
                    a4_row[g] = a4[0];
                    a4_row[A4_WIDTH + g] = a4[1];

                    let c10 = [s.c10[0][ln], s.c10[1][ln]];
                    let v0 = [s.v0[0][ln], s.v0[1][ln]];
                    let v4 = [s.v4[0][ln], s.v4[1][ln]];
                    let c32 = [s.c32[0][ln], s.c32[1][ln]];
                    let v2 = [s.v2[0][ln], s.v2[1][ln]];
                    let c140 = [s.c140[0][ln], s.c140[1][ln]];
                    let s4 = [s.s4[0][ln], s.s4[1][ln]];
                    let d4 = [s.d4[0][ln], s.d4[1][ln]];
                    let d0 = [s.d0[0][ln], s.d0[1][ln]];
                    let d1 = [s.d1[0][ln], s.d1[1][ln]];
                    let d2 = [s.d2[0][ln], s.d2[1][ln]];
                    let d3 = [s.d3[0][ln], s.d3[1][ln]];

                    let u0 = xor_elem(&xor_elem(&a0, &mul_poly(field, &a2, &c10)), &d0);
                    let mut w1 = [0u64; 4];
                    add_mul(&mut w1, &a1, &v0);
                    add_mul(&mut w1, &a4, &v4);
                    let u1 = xor_elem(&field.reduce(&w1), &d1);
                    let u2 = xor_elem(&xor_elem(&a2, &mul_poly(field, &a4, &c32)), &d2);
                    let mut w3 = [0u64; 4];
                    add_mul(&mut w3, &a3, &v2);
                    add_mul(&mut w3, &a4, &c140);
                    let u3 = xor_elem(&field.reduce(&w3), &d3);

                    add_mul(&mut acc_u4[k], &a4, &s4);
                    add_mul(&mut acc_l[k], &a4, &d4);

                    let p0 = dy_base + z;
                    d_row[p0] = u0[0];
                    d_row[DARBOUX_WIDTH + p0] = u0[1];
                    d_row[p0 + 64] = u1[0];
                    d_row[DARBOUX_WIDTH + p0 + 64] = u1[1];
                    d_row[p0 + 128] = u2[0];
                    d_row[DARBOUX_WIDTH + p0 + 128] = u2[1];
                    d_row[p0 + 192] = u3[0];
                    d_row[DARBOUX_WIDTH + p0 + 192] = u3[1];
                }
            }
        }
    }

    fn encode_row_portable(&self, field: &PowerField, raw: &[u64], dst_darboux: &mut [u64], dst_a4: &mut [u64]) {
        let mut acc_u4 = [0u64; 4];
        let mut acc_l = [0u64; 4];
        for y in 0..5 {
            let y_base = 320 * y;
            let g_base = 64 * y;
            let dy_base = 256 * y;
            for z in 0..64 {
                let g = g_base + z;
                let a0 = get(raw, BITS, y_base + z);
                let a1 = get(raw, BITS, y_base + 64 + z);
                let a2 = get(raw, BITS, y_base + 128 + z);
                let a3 = get(raw, BITS, y_base + 192 + z);
                let a4 = get(raw, BITS, y_base + 256 + z);

                dst_a4[g] = a4[0];
                dst_a4[A4_WIDTH + g] = a4[1];

                let c10 = self.c10.get_elem(g);
                let v0 = self.v0.get_elem(g);
                let v4 = self.v4.get_elem(g);
                let c32 = self.c32.get_elem(g);
                let v2 = self.v2.get_elem(g);
                let c140 = self.c140.get_elem(g);
                let s4 = self.s4.get_elem(g);
                let d4 = self.d4.get_elem(g);

                let d0 = [self.d0[g], self.d0[QUINTETS + g]];
                let d1 = [self.d1[g], self.d1[QUINTETS + g]];
                let d2 = [self.d2[g], self.d2[QUINTETS + g]];
                let d3 = [self.d3[g], self.d3[QUINTETS + g]];

                let u0 = xor_elem(&xor_elem(&a0, &mul_poly(field, &a2, &c10)), &d0);
                let mut w1 = [0u64; 4];
                add_mul(&mut w1, &a1, &v0);
                add_mul(&mut w1, &a4, &v4);
                let u1 = xor_elem(&field.reduce(&w1), &d1);
                let u2 = xor_elem(&xor_elem(&a2, &mul_poly(field, &a4, &c32)), &d2);
                let mut w3 = [0u64; 4];
                add_mul(&mut w3, &a3, &v2);
                add_mul(&mut w3, &a4, &c140);
                let u3 = xor_elem(&field.reduce(&w3), &d3);

                add_mul(&mut acc_u4, &a4, &s4);
                add_mul(&mut acc_l, &a4, &d4);

                let p0 = dy_base + z;
                dst_darboux[p0] = u0[0];
                dst_darboux[DARBOUX_WIDTH + p0] = u0[1];
                dst_darboux[p0 + 64] = u1[0];
                dst_darboux[DARBOUX_WIDTH + p0 + 64] = u1[1];
                dst_darboux[p0 + 128] = u2[0];
                dst_darboux[DARBOUX_WIDTH + p0 + 128] = u2[1];
                dst_darboux[p0 + 192] = u3[0];
                dst_darboux[DARBOUX_WIDTH + p0 + 192] = u3[1];
            }
        }
        let u4 = field.reduce(&acc_u4);
        let l = xor_elem(&field.reduce(&acc_l), &self.sum_d5);
        dst_darboux[DARBOUX_U4_OFF] = u4[0];
        dst_darboux[DARBOUX_U4_OFF + 1] = u4[1];
        dst_darboux[DARBOUX_L_OFF] = l[0];
        dst_darboux[DARBOUX_L_OFF + 1] = l[1];
        for k in (DARBOUX_L_OFF + 2)..DARBOUX_ROW {
            dst_darboux[k] = 0;
        }
    }

    /// Evaluate the exact 8 `Quad` terms `[f0, q01, f2, q23, f1, q02, q13, q0123]` on 4 Darboux rows:
    /// pure 2-pair symplectic inner products (`3,840` `vpclmulqdq` on AVX-512) + 4 scalar Frobenius squares + `L`.
    #[inline]
    pub fn chi_quad(&self, rows: [&[u64]; 4]) -> [[u64; 4]; 8] {
        debug_assert!(rows.iter().all(|r| r.len() >= DARBOUX_ROW));
        let mut terms = {
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "pclmulqdq"))]
            {
                // SAFETY: AVX2+PCLMULQDQ (and AVX-512+VPCLMULQDQ on v4) enabled at compile time; bounds checked above.
                if darboux_v2_enabled() {
                    if pack18_per_p_enabled() {
                        unsafe { x86::chi_quad_pairs_per_p(rows) }
                    } else {
                        unsafe { x86::chi_quad_pairs_v2(rows) }
                    }
                } else {
                    unsafe { x86::chi_quad_pairs(rows) }
                }
            }
            #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "pclmulqdq")))]
            {
                chi_quad_pairs_portable(rows)
            }
        };
        let s0 = square_wide(&[rows[0][DARBOUX_U4_OFF], rows[0][DARBOUX_U4_OFF + 1]]);
        let s1 = square_wide(&[rows[1][DARBOUX_U4_OFF], rows[1][DARBOUX_U4_OFF + 1]]);
        let s2 = square_wide(&[rows[2][DARBOUX_U4_OFF], rows[2][DARBOUX_U4_OFF + 1]]);
        let s3 = square_wide(&[rows[3][DARBOUX_U4_OFF], rows[3][DARBOUX_U4_OFF + 1]]);
        let l0 = [rows[0][DARBOUX_L_OFF], rows[0][DARBOUX_L_OFF + 1], 0, 0];
        let l1 = [rows[1][DARBOUX_L_OFF], rows[1][DARBOUX_L_OFF + 1], 0, 0];
        let l2 = [rows[2][DARBOUX_L_OFF], rows[2][DARBOUX_L_OFF + 1], 0, 0];

        // [0] F(R0) = P(R0) + S0 + L0
        xor4(&mut terms[0], &s0);
        xor4(&mut terms[0], &l0);
        // [1] Q(R0 + R1) = P(R0 + R1) + S0 + S1
        xor4(&mut terms[1], &s0);
        xor4(&mut terms[1], &s1);
        // [2] F(R2) = P(R2) + S2 + L2
        xor4(&mut terms[2], &s2);
        xor4(&mut terms[2], &l2);
        // [3] Q(R2 + R3) = P(R2 + R3) + S2 + S3
        xor4(&mut terms[3], &s2);
        xor4(&mut terms[3], &s3);
        // [4] F(R1) = P(R1) + S1 + L1
        xor4(&mut terms[4], &s1);
        xor4(&mut terms[4], &l1);
        // [5] Q(R0 + R2) = P(R0 + R2) + S0 + S2
        xor4(&mut terms[5], &s0);
        xor4(&mut terms[5], &s2);
        // [6] Q(R1 + R3) = P(R1 + R3) + S1 + S3
        xor4(&mut terms[6], &s1);
        xor4(&mut terms[6], &s3);
        // [7] Q(R0 + R1 + R2 + R3) = P(R0 + R1 + R2 + R3) + S0 + S1 + S2 + S3
        xor4(&mut terms[7], &s0);
        xor4(&mut terms[7], &s1);
        xor4(&mut terms[7], &s2);
        xor4(&mut terms[7], &s3);
        terms
    }

    /// Affine fold of `N + 1` Darboux rows (`20` active lanes via `PowerField::fold_row` + 2 tail scalars `(U4, L)`).
    #[inline]
    pub fn fold_row<const N: usize>(
        field: &PowerField,
        dst: &mut [u64],
        lo: &[u64],
        others: [(&[u64], &Element); N],
    ) {
        let others20 = others.map(|(r, w)| (&r[..2 * DARBOUX_WIDTH], w));
        field.fold_row(&mut dst[..2 * DARBOUX_WIDTH], &lo[..2 * DARBOUX_WIDTH], others20, DARBOUX_WIDTH);
        let lo_u4 = [lo[DARBOUX_U4_OFF], lo[DARBOUX_U4_OFF + 1]];
        let lo_l = [lo[DARBOUX_L_OFF], lo[DARBOUX_L_OFF + 1]];
        let mut acc_u4 = [0u64; 4];
        let mut acc_l = [0u64; 4];
        for &(r, w) in &others {
            let du4 = [lo_u4[0] ^ r[DARBOUX_U4_OFF], lo_u4[1] ^ r[DARBOUX_U4_OFF + 1]];
            let dl = [lo_l[0] ^ r[DARBOUX_L_OFF], lo_l[1] ^ r[DARBOUX_L_OFF + 1]];
            add_mul(&mut acc_u4, &du4, w);
            add_mul(&mut acc_l, &dl, w);
        }
        let u4 = xor_elem(&lo_u4, &field.reduce(&acc_u4));
        let l = xor_elem(&lo_l, &field.reduce(&acc_l));
        dst[DARBOUX_U4_OFF] = u4[0];
        dst[DARBOUX_U4_OFF + 1] = u4[1];
        dst[DARBOUX_L_OFF] = l[0];
        dst[DARBOUX_L_OFF + 1] = l[1];
        for k in (DARBOUX_L_OFF + 2)..DARBOUX_ROW {
            dst[k] = 0;
        }
    }

    /// Recover all `1,600` standard-basis `t0` elements from the final folded Darboux row (`final_darboux`)
    /// and the decoupled `a4` slab (`a4_slab` + `a4_pads`) weighted by `eq_tail = eq(tail_challenges)`.
    pub fn recover_t0(
        &self,
        field: &PowerField,
        final_darboux: &[u64],
        a4_slab: &[u64],
        a4_pads: &[u64],
        m0: usize,
        live0: usize,
        active_segments: usize,
        eq_tail: &[F128],
        out_t0: &mut [F128],
    ) {
        debug_assert!(final_darboux.len() >= DARBOUX_ROW && out_t0.len() == BITS);
        // 1. Compute `a4_poly[0..320] = sum_{seg, r} eq_tail[seg * m0 + r] * a4[seg, r]` in `field`.
        let total_live = active_segments * live0;
        let dot_live = |lo: usize, hi: usize| -> Vec<[u64; 4]> {
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "pclmulqdq"))]
            {
                // SAFETY: AVX2+PCLMULQDQ enabled at compile time; row slices bounded by `total_live * A4_ROW`.
                unsafe { x86::a4_dot_range(field, a4_slab, eq_tail, m0, live0, lo, hi) }
            }
            #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "pclmulqdq")))]
            {
                a4_dot_range_portable(field, a4_slab, eq_tail, m0, live0, lo, hi)
            }
        };
        let mut a4_sums = if total_live >= 64 {
            let chunks = total_live.div_ceil(32);
            parallel::map_reduce(
                chunks,
                || vec![[0u64; 4]; QUINTETS],
                |c| dot_live(32 * c, (32 * (c + 1)).min(total_live)),
                |mut a, b| {
                    for (x, y) in a.iter_mut().zip(&b) {
                        xor4(x, y);
                    }
                    a
                },
            )
        } else {
            dot_live(0, total_live)
        };
        // Add padding rows for `r in live0..m0` per active segment (all equal to `a4_pads[seg]`).
        if live0 < m0 {
            for seg in 0..active_segments {
                let pad_eq: F128 = eq_tail[seg * m0 + live0..seg * m0 + m0].iter().copied().sum();
                if !pad_eq.is_zero() {
                    let w = field.to_poly(pad_eq);
                    let pad = &a4_pads[seg * A4_ROW..][..A4_ROW];
                    for g in 0..QUINTETS {
                        add_mul(&mut a4_sums[g], &[pad[g], pad[A4_WIDTH + g]], &w);
                    }
                }
            }
        }
        // 2. Closed-form 5x5 inverse in F128 across all 320 quintets (`1,920` F128 muls, ~3 us).
        for y in 0..5 {
            let y_base = 320 * y;
            let g_base = 64 * y;
            let dy_base = 256 * y;
            for z in 0..64 {
                let g = g_base + z;
                let a4 = field.to_field(&field.reduce(&a4_sums[g]));
                let p0 = dy_base + z;
                let u0 = field.to_field(&get(final_darboux, DARBOUX_WIDTH, p0));
                let u1 = field.to_field(&get(final_darboux, DARBOUX_WIDTH, p0 + 64));
                let u2 = field.to_field(&get(final_darboux, DARBOUX_WIDTH, p0 + 128));
                let u3 = field.to_field(&get(final_darboux, DARBOUX_WIDTH, p0 + 192));

                let a2 = u2 + self.c32_f[g] * a4 + self.d2_f[g];
                let a0 = u0 + self.c10_f[g] * a2 + self.d0_f[g];
                let a1 = self.v0_inv[g] * (u1 + self.v4_f[g] * a4 + self.d1_f[g]);
                let a3 = self.v2_inv[g] * (u3 + self.c140_f[g] * a4 + self.d3_f[g]);

                out_t0[y_base + z] = a0;
                out_t0[y_base + 64 + z] = a1;
                out_t0[y_base + 128 + z] = a2;
                out_t0[y_base + 192 + z] = a3;
                out_t0[y_base + 256 + z] = a4;
            }
        }
    }
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "pclmulqdq")))]
fn chi_quad_pairs_portable(rows: [&[u64]; 4]) -> [[u64; 4]; 8] {
    let mut sums = [[0u64; 4]; 8];
    for p in 0..10 {
        let oa = 128 * p;
        let ob = oa + 64;
        for o in 0..64 {
            let a = rows.map(|r| get(r, DARBOUX_WIDTH, oa + o));
            let b = rows.map(|r| get(r, DARBOUX_WIDTH, ob + o));
            let a02 = xor_elem(&a[0], &a[2]);
            let a13 = xor_elem(&a[1], &a[3]);
            let b02 = xor_elem(&b[0], &b[2]);
            let b13 = xor_elem(&b[1], &b[3]);
            add_mul(&mut sums[0], &a[0], &b[0]);
            add_mul(&mut sums[1], &xor_elem(&a[0], &a[1]), &xor_elem(&b[0], &b[1]));
            add_mul(&mut sums[2], &a[2], &b[2]);
            add_mul(&mut sums[3], &xor_elem(&a[2], &a[3]), &xor_elem(&b[2], &b[3]));
            add_mul(&mut sums[4], &a[1], &b[1]);
            add_mul(&mut sums[5], &a02, &b02);
            add_mul(&mut sums[6], &a13, &b13);
            add_mul(&mut sums[7], &xor_elem(&a02, &a13), &xor_elem(&b02, &b13));
        }
    }
    sums
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "pclmulqdq")))]
fn a4_dot_range_portable(
    field: &PowerField,
    a4_slab: &[u64],
    eq_tail: &[F128],
    m0: usize,
    live0: usize,
    lo: usize,
    hi: usize,
) -> Vec<[u64; 4]> {
    let mut acc = vec![[0u64; 4]; QUINTETS];
    for idx in lo..hi {
        let seg = idx / live0;
        let r = idx % live0;
        let e = eq_tail[seg * m0 + r];
        if e.is_zero() {
            continue;
        }
        let w = field.to_poly(e);
        let row = &a4_slab[idx * A4_ROW..][..A4_ROW];
        for g in 0..QUINTETS {
            add_mul(&mut acc[g], &[row[g], row[A4_WIDTH + g]], &w);
        }
    }
    acc
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "pclmulqdq"))]
mod x86 {
    use super::*;
    use crate::clmul::{V, Vector};

    const STEP: usize = 2 * V::N;

    #[inline(always)]
    unsafe fn load2(row: &[u64], width: usize, j: usize) -> [V; 2] {
        unsafe { [V::load(row.as_ptr().add(j)), V::load(row.as_ptr().add(width + j))] }
    }

    #[inline(always)]
    unsafe fn load3(coeff: &KaratCoeff, j: usize) -> [V; 3] {
        unsafe {
            let p = coeff.words.as_ptr();
            [V::load(p.add(j)), V::load(p.add(QUINTETS + j)), V::load(p.add(2 * QUINTETS + j))]
        }
    }

    #[inline(always)]
    unsafe fn store2(row: &mut [u64], width: usize, j: usize, v: [V; 2]) {
        unsafe {
            V::store(row.as_mut_ptr().add(j), v[0]);
            V::store(row.as_mut_ptr().add(width + j), v[1]);
        }
    }

    #[inline(always)]
    unsafe fn store2_nt(row: &mut [u64], width: usize, j: usize, v: [V; 2], nt: bool) {
        unsafe {
            let p0 = row.as_mut_ptr().add(j);
            let p1 = row.as_mut_ptr().add(width + j);
            if nt {
                cfg_select! {
                    all(target_feature = "avx512f", target_feature = "vpclmulqdq") => {
                        core::arch::x86_64::_mm512_stream_si512(p0.cast(), v[0]);
                        core::arch::x86_64::_mm512_stream_si512(p1.cast(), v[1]);
                        return;
                    }
                    target_feature = "vpclmulqdq" => {
                        core::arch::x86_64::_mm256_stream_si256(p0.cast(), v[0]);
                        core::arch::x86_64::_mm256_stream_si256(p1.cast(), v[1]);
                        return;
                    }
                    _ => {
                        core::arch::x86_64::_mm_stream_si128(p0.cast(), v[0]);
                        core::arch::x86_64::_mm_stream_si128(p1.cast(), v[1]);
                        return;
                    }
                }
            }
            V::store(p0, v[0]);
            V::store(p1, v[1]);
        }
    }

    #[inline(always)]
    unsafe fn load_slice3(c: &[[u64; 8]; 3], sub: usize) -> [V; 3] {
        unsafe { [V::load(c[0].as_ptr().add(sub)), V::load(c[1].as_ptr().add(sub)), V::load(c[2].as_ptr().add(sub))] }
    }

    #[inline(always)]
    unsafe fn load_slice2(d: &[[u64; 8]; 2], sub: usize) -> [V; 2] {
        unsafe { [V::load(d[0].as_ptr().add(sub)), V::load(d[1].as_ptr().add(sub))] }
    }

    #[inline(always)]
    fn xor2(a: &[V; 2], b: &[V; 2]) -> [V; 2] {
        [a[0].xor(b[0]), a[1].xor(b[1])]
    }

    #[inline(always)]
    fn mul_karat(x: [V; 2], c: [V; 3]) -> ([V; 2], [V; 2], [V; 2]) {
        let x01 = x[0].xor(x[1]);
        mul_karat_pre01(x, x01, c)
    }

    #[inline(always)]
    fn mul_karat_pre01(x: [V; 2], x01: V, c: [V; 3]) -> ([V; 2], [V; 2], [V; 2]) {
        let s0 = [x[0].clmul::<0x00>(c[0]), x[0].clmul::<0x11>(c[0])];
        let s2 = [x[1].clmul::<0x00>(c[1]), x[1].clmul::<0x11>(c[1])];
        let s1 = [x01.clmul::<0x00>(c[2]), x01.clmul::<0x11>(c[2])];
        (s0, s1, s2)
    }

    /// Exact 4-`vpclmulqdq` sparse-modulus Karatsuba reduction (matches `power.rs::fold_row` `X^128 = 0x87`).
    #[inline(always)]
    fn reduce_karat_sparse(s0: [V; 2], s1: [V; 2], s2: [V; 2], mod0: V) -> [V; 2] {
        let [even, odd] = [0, 1].map(|h| {
            let (a, b, c) = (s0[h], s1[h], s2[h]);
            let mid = b.xor3(a, c);
            let r3 = c.clmul::<0x01>(mod0);
            let w2 = mid.high().xor3(c, r3.high());
            let r2 = w2.clmul::<0x00>(mod0);
            let out0 = a.xor(r2);
            let out1 = a.high().xor3(mid, r3).xor(r2.high());
            [out0, out1]
        });
        [even[0].unpacklo(odd[0]), even[1].unpacklo(odd[1])]
    }

    #[inline(always)]
    fn add_prod(acc: &mut [V; 3], a: [V; 2], b: [V; 2]) {
        let a01 = a[0].xor(a[1]);
        let b01 = b[0].xor(b[1]);
        acc[0] = acc[0].xor3(a[0].clmul::<0x00>(b[0]), a[0].clmul::<0x11>(b[0]));
        acc[1] = acc[1].xor3(a01.clmul::<0x00>(b01), a01.clmul::<0x11>(b01));
        acc[2] = acc[2].xor3(a[1].clmul::<0x00>(b[1]), a[1].clmul::<0x11>(b[1]));
    }

    #[inline(always)]
    fn add_prod_pre01(acc: &mut [V; 3], a: [V; 2], a01: V, c: [V; 3]) {
        acc[0] = acc[0].xor3(a[0].clmul::<0x00>(c[0]), a[0].clmul::<0x11>(c[0]));
        acc[1] = acc[1].xor3(a01.clmul::<0x00>(c[2]), a01.clmul::<0x11>(c[2]));
        acc[2] = acc[2].xor3(a[1].clmul::<0x00>(c[1]), a[1].clmul::<0x11>(c[1]));
    }

    #[inline(always)]
    fn add_prod_with01(acc: &mut [V; 3], a: [V; 2], a01: V, b: [V; 2], b01: V) {
        acc[0] = acc[0].xor3(a[0].clmul::<0x00>(b[0]), a[0].clmul::<0x11>(b[0]));
        acc[1] = acc[1].xor3(a01.clmul::<0x00>(b01), a01.clmul::<0x11>(b01));
        acc[2] = acc[2].xor3(a[1].clmul::<0x00>(b[1]), a[1].clmul::<0x11>(b[1]));
    }

    #[inline(always)]
    pub(super) fn finish_acc(acc: [V; 3]) -> [u64; 4] {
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
    }

    /// Encode one raw 1,600-element state row in `64` `vpclmulqdq`/slice (`2,560`/row on AVX-512).
    #[inline(never)]
    pub unsafe fn encode_row_sparse(
        plan: &DarbouxPlan,
        field: &PowerField,
        mod0_scalar: u64,
        raw: &[u64],
        dst_darboux: &mut [u64],
        dst_a4: &mut [u64],
    ) {
        let mod0 = V::splat(mod0_scalar);
        let mut acc_u4 = [V::zero(); 3];
        let mut acc_l = [V::zero(); 3];
        for y in 0..5 {
            let y_base = 320 * y;
            let g_base = 64 * y;
            let dy_base = 256 * y;
            for z in (0..64).step_by(STEP) {
                let g = g_base + z;
                let a0 = unsafe { load2(raw, BITS, y_base + z) };
                let a1 = unsafe { load2(raw, BITS, y_base + 64 + z) };
                let a2 = unsafe { load2(raw, BITS, y_base + 128 + z) };
                let a3 = unsafe { load2(raw, BITS, y_base + 192 + z) };
                let a4 = unsafe { load2(raw, BITS, y_base + 256 + z) };
                unsafe { store2(dst_a4, A4_WIDTH, g, a4) };

                // u0 = a0 ^ (c10 * a2) ^ d0 (10 vpclmulqdq)
                let (s0, s1, s2) = mul_karat(a2, unsafe { load3(&plan.c10, g) });
                let d0 = unsafe { load2(&plan.d0, QUINTETS, g) };
                let u0 = xor2(&xor2(&a0, &reduce_karat_sparse(s0, s1, s2, mod0)), &d0);
                unsafe { store2(dst_darboux, DARBOUX_WIDTH, dy_base + z, u0) };

                // u1 = (v0 * a1 + v4 * a4) ^ d1 (16 vpclmulqdq, shared reduction)
                let (a_s0, a_s1, a_s2) = mul_karat(a1, unsafe { load3(&plan.v0, g) });
                let (b_s0, b_s1, b_s2) = mul_karat(a4, unsafe { load3(&plan.v4, g) });
                let d1 = unsafe { load2(&plan.d1, QUINTETS, g) };
                let u1 = xor2(
                    &reduce_karat_sparse(xor2(&a_s0, &b_s0), xor2(&a_s1, &b_s1), xor2(&a_s2, &b_s2), mod0),
                    &d1,
                );
                unsafe { store2(dst_darboux, DARBOUX_WIDTH, dy_base + 64 + z, u1) };

                // u2 = a2 ^ (c32 * a4) ^ d2 (10 vpclmulqdq)
                let (s0, s1, s2) = mul_karat(a4, unsafe { load3(&plan.c32, g) });
                let d2 = unsafe { load2(&plan.d2, QUINTETS, g) };
                let u2 = xor2(&xor2(&a2, &reduce_karat_sparse(s0, s1, s2, mod0)), &d2);
                unsafe { store2(dst_darboux, DARBOUX_WIDTH, dy_base + 128 + z, u2) };

                // u3 = (v2 * a3 + c140 * a4) ^ d3 (16 vpclmulqdq, shared reduction)
                let (a_s0, a_s1, a_s2) = mul_karat(a3, unsafe { load3(&plan.v2, g) });
                let (b_s0, b_s1, b_s2) = mul_karat(a4, unsafe { load3(&plan.c140, g) });
                let d3 = unsafe { load2(&plan.d3, QUINTETS, g) };
                let u3 = xor2(
                    &reduce_karat_sparse(xor2(&a_s0, &b_s0), xor2(&a_s1, &b_s1), xor2(&a_s2, &b_s2), mod0),
                    &d3,
                );
                unsafe { store2(dst_darboux, DARBOUX_WIDTH, dy_base + 192 + z, u3) };

                // U4 += s4 * a4, L += d4 * a4 (12 vpclmulqdq, reduced once at end of row)
                let a4_01 = a4[0].xor(a4[1]);
                add_prod_pre01(&mut acc_u4, a4, a4_01, unsafe { load3(&plan.s4, g) });
                add_prod_pre01(&mut acc_l, a4, a4_01, unsafe { load3(&plan.d4, g) });
            }
        }
        let u4 = field.reduce(&finish_acc(acc_u4));
        let l = xor_elem(&field.reduce(&finish_acc(acc_l)), &plan.sum_d5);
        dst_darboux[DARBOUX_U4_OFF] = u4[0];
        dst_darboux[DARBOUX_U4_OFF + 1] = u4[1];
        dst_darboux[DARBOUX_L_OFF] = l[0];
        dst_darboux[DARBOUX_L_OFF + 1] = l[1];
        for k in (DARBOUX_L_OFF + 2)..DARBOUX_ROW {
            dst_darboux[k] = 0;
        }
    }

    /// Idea 092 Part A1: `y`-row fused `N`-row (`N = 4` or `2`) sparse Darboux encoder reading ONE contiguous
    /// `DarbouxSlice` (`2.0 KiB`) per slice across all `N` rows (`4.0x` fewer L2 coefficient loads), reusing
    /// `a4_01 = a4[0] ^ a4[1]` across all `5` `a4` products, and streaming `a4` directly via NT stores.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn encode_y_rows_sparse<const N: usize>(
        slices: &[DarbouxSlice],
        mod0_scalar: u64,
        y: usize,
        raw_y: &[u64],
        dst_darboux: &mut [u64],
        dst_a4: &mut [u64],
        acc_u4: &mut [[V; 3]; N],
        acc_l: &mut [[V; 3]; N],
        nt_a4: bool,
    ) {
        let mod0 = V::splat(mod0_scalar);
        let g_base = 64 * y;
        let dy_base = 256 * y;
        for sl in 0..8 {
            // Opaque pointer keeps the 2.0 KiB `DarbouxSlice` L1d-hot across all `N` rows without LLVM
            // hoisting and spilling all 32 ZMMs onto the stack frame (`0` spills, `4.0x` fewer L2 loads).
            let sp: *const DarbouxSlice = core::hint::black_box(&slices[sl] as *const DarbouxSlice);
            for sub in (0..8).step_by(STEP) {
                let z = 8 * sl + sub;
                let g = g_base + z;
                let dp = dy_base + z;
                for k in 0..N {
                    let s = unsafe { &*sp };
                    let raw = &raw_y[k * ROW_Y..][..ROW_Y];
                    let d_row = &mut dst_darboux[k * DARBOUX_ROW..][..DARBOUX_ROW];
                    let a4_row = &mut dst_a4[k * A4_ROW..][..A4_ROW];

                    let a0 = unsafe { load2(raw, ROW_Y_WIDTH, z) };
                    let a1 = unsafe { load2(raw, ROW_Y_WIDTH, 64 + z) };
                    let a2 = unsafe { load2(raw, ROW_Y_WIDTH, 128 + z) };
                    let a3 = unsafe { load2(raw, ROW_Y_WIDTH, 192 + z) };
                    let a4 = unsafe { load2(raw, ROW_Y_WIDTH, 256 + z) };
                    let a4_01 = a4[0].xor(a4[1]);
                    unsafe { store2_nt(a4_row, A4_WIDTH, g, a4, nt_a4) };

                    // u0 = a0 ^ (c10 * a2) ^ d0 (10 vpclmulqdq)
                    let (s0, s1, s2) = mul_karat(a2, unsafe { load_slice3(&s.c10, sub) });
                    let d0 = unsafe { load_slice2(&s.d0, sub) };
                    let u0 = xor2(&xor2(&a0, &reduce_karat_sparse(s0, s1, s2, mod0)), &d0);
                    unsafe { store2(d_row, DARBOUX_WIDTH, dp, u0) };

                    // u1 = (v0 * a1 + v4 * a4) ^ d1 (16 vpclmulqdq, shared reduction, reuses a4_01)
                    let (a_s0, a_s1, a_s2) = mul_karat(a1, unsafe { load_slice3(&s.v0, sub) });
                    let (b_s0, b_s1, b_s2) = mul_karat_pre01(a4, a4_01, unsafe { load_slice3(&s.v4, sub) });
                    let d1 = unsafe { load_slice2(&s.d1, sub) };
                    let u1 = xor2(
                        &reduce_karat_sparse(xor2(&a_s0, &b_s0), xor2(&a_s1, &b_s1), xor2(&a_s2, &b_s2), mod0),
                        &d1,
                    );
                    unsafe { store2(d_row, DARBOUX_WIDTH, dp + 64, u1) };

                    // u2 = a2 ^ (c32 * a4) ^ d2 (10 vpclmulqdq, reuses a4_01)
                    let (s0, s1, s2) = mul_karat_pre01(a4, a4_01, unsafe { load_slice3(&s.c32, sub) });
                    let d2 = unsafe { load_slice2(&s.d2, sub) };
                    let u2 = xor2(&xor2(&a2, &reduce_karat_sparse(s0, s1, s2, mod0)), &d2);
                    unsafe { store2(d_row, DARBOUX_WIDTH, dp + 128, u2) };

                    // u3 = (v2 * a3 + c140 * a4) ^ d3 (16 vpclmulqdq, shared reduction, reuses a4_01)
                    let (a_s0, a_s1, a_s2) = mul_karat(a3, unsafe { load_slice3(&s.v2, sub) });
                    let (b_s0, b_s1, b_s2) = mul_karat_pre01(a4, a4_01, unsafe { load_slice3(&s.c140, sub) });
                    let d3 = unsafe { load_slice2(&s.d3, sub) };
                    let u3 = xor2(
                        &reduce_karat_sparse(xor2(&a_s0, &b_s0), xor2(&a_s1, &b_s1), xor2(&a_s2, &b_s2), mod0),
                        &d3,
                    );
                    unsafe { store2(d_row, DARBOUX_WIDTH, dp + 192, u3) };

                    // U4 += s4 * a4, L += d4 * a4 (12 vpclmulqdq, reuses a4_01)
                    add_prod_pre01(&mut acc_u4[k], a4, a4_01, unsafe { load_slice3(&s.s4, sub) });
                    add_prod_pre01(&mut acc_l[k], a4, a4_01, unsafe { load_slice3(&s.d4, sub) });
                }
            }
        }
    }

    /// Idea 093 Part B1 (`LVM6_PACK20_QUINTET`): `(y, z16)` quintet-tile `N`-row (`N = 4` or `2`) sparse Darboux
    /// encoder operating on a `5.0 KiB` (`N = 4`) / `2.5 KiB` (`N = 2`) L1d-hot quintet tile + `4.0 KiB`
    /// (`2 × DarbouxSlice`) plan slices (`9.0 KiB` total L1d footprint vs `36.0 KiB` in `y`-row `DARBOUX_V2`).
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn encode_yz16_rows_sparse<const N: usize>(
        slices: &[DarbouxSlice],
        mod0_scalar: u64,
        y: usize,
        z16: usize,
        raw_tile: &[u64],
        dst_darboux: &mut [u64],
        dst_a4: &mut [u64],
        acc_u4: &mut [[V; 3]; N],
        acc_l: &mut [[V; 3]; N],
        nt_a4: bool,
    ) {
        let mod0 = V::splat(mod0_scalar);
        let g_base = 64 * y;
        let dy_base = 256 * y;
        for sl_local in 0..2 {
            let sp: *const DarbouxSlice = core::hint::black_box(&slices[sl_local] as *const DarbouxSlice);
            for sub in (0..8).step_by(STEP) {
                let sub16 = 8 * sl_local + sub;
                let z = 16 * z16 + sub16;
                let g = g_base + z;
                let dp = dy_base + z;
                for k in 0..N {
                    let s = unsafe { &*sp };
                    let raw = &raw_tile[k * TILE_Z16_ROW..][..TILE_Z16_ROW];
                    let d_row = &mut dst_darboux[k * DARBOUX_ROW..][..DARBOUX_ROW];
                    let a4_row = &mut dst_a4[k * A4_ROW..][..A4_ROW];

                    let a0 = unsafe { load2(raw, TILE_Z16_WIDTH, sub16) };
                    let a1 = unsafe { load2(raw, TILE_Z16_WIDTH, 16 + sub16) };
                    let a2 = unsafe { load2(raw, TILE_Z16_WIDTH, 32 + sub16) };
                    let a3 = unsafe { load2(raw, TILE_Z16_WIDTH, 48 + sub16) };
                    let a4 = unsafe { load2(raw, TILE_Z16_WIDTH, 64 + sub16) };
                    let a4_01 = a4[0].xor(a4[1]);
                    unsafe { store2_nt(a4_row, A4_WIDTH, g, a4, nt_a4) };

                    let (s0, s1, s2) = mul_karat(a2, unsafe { load_slice3(&s.c10, sub) });
                    let d0 = unsafe { load_slice2(&s.d0, sub) };
                    let u0 = xor2(&xor2(&a0, &reduce_karat_sparse(s0, s1, s2, mod0)), &d0);
                    unsafe { store2(d_row, DARBOUX_WIDTH, dp, u0) };

                    let (a_s0, a_s1, a_s2) = mul_karat(a1, unsafe { load_slice3(&s.v0, sub) });
                    let (b_s0, b_s1, b_s2) = mul_karat_pre01(a4, a4_01, unsafe { load_slice3(&s.v4, sub) });
                    let d1 = unsafe { load_slice2(&s.d1, sub) };
                    let u1 = xor2(
                        &reduce_karat_sparse(xor2(&a_s0, &b_s0), xor2(&a_s1, &b_s1), xor2(&a_s2, &b_s2), mod0),
                        &d1,
                    );
                    unsafe { store2(d_row, DARBOUX_WIDTH, dp + 64, u1) };

                    let (s0, s1, s2) = mul_karat_pre01(a4, a4_01, unsafe { load_slice3(&s.c32, sub) });
                    let d2 = unsafe { load_slice2(&s.d2, sub) };
                    let u2 = xor2(&xor2(&a2, &reduce_karat_sparse(s0, s1, s2, mod0)), &d2);
                    unsafe { store2(d_row, DARBOUX_WIDTH, dp + 128, u2) };

                    let (a_s0, a_s1, a_s2) = mul_karat(a3, unsafe { load_slice3(&s.v2, sub) });
                    let (b_s0, b_s1, b_s2) = mul_karat_pre01(a4, a4_01, unsafe { load_slice3(&s.c140, sub) });
                    let d3 = unsafe { load_slice2(&s.d3, sub) };
                    let u3 = xor2(
                        &reduce_karat_sparse(xor2(&a_s0, &b_s0), xor2(&a_s1, &b_s1), xor2(&a_s2, &b_s2), mod0),
                        &d3,
                    );
                    unsafe { store2(d_row, DARBOUX_WIDTH, dp + 192, u3) };

                    add_prod_pre01(&mut acc_u4[k], a4, a4_01, unsafe { load_slice3(&s.s4, sub) });
                    add_prod_pre01(&mut acc_l[k], a4, a4_01, unsafe { load_slice3(&s.d4, sub) });
                }
            }
        }
    }

    /// Zero-spill scheduling barrier for `chi_quad_pairs_per_p` Pass B:
    /// prevents LLVM from hoisting `r0`/`r2` loads above the `(r1, r3)` phase (which caused 4 ZMM spills/slice).
    /// Intentionally omits `nomem`/`readonly`/`pure` so memory loads stay ordered across the fence.
    #[inline(always)]
    unsafe fn pass_b_barrier(a13: &mut [V; 2], b13: &mut [V; 2], a13_01: &mut V, b13_01: &mut V) {
        #[cfg(all(target_feature = "avx512f", target_feature = "vpclmulqdq"))]
        // SAFETY: AVX-512F + VPCLMULQDQ enabled at compile time (`V == __m512i`); empty asm emits 0 instructions.
        unsafe {
            core::arch::asm!(
                "/* {0} {1} {2} {3} {4} {5} */",
                inout(zmm_reg) a13[0],
                inout(zmm_reg) a13[1],
                inout(zmm_reg) b13[0],
                inout(zmm_reg) b13[1],
                inout(zmm_reg) *a13_01,
                inout(zmm_reg) *b13_01,
                options(nostack, preserves_flags),
            );
        }
        #[cfg(not(all(target_feature = "avx512f", target_feature = "vpclmulqdq")))]
        {
            let _ = (a13, b13, a13_01, b13_01);
        }
    }

    /// Idea 093 Part B2: Per-`p` (`8.19 KiB = 25%` Zen-4 L1d) zero-spill Darboux symplectic `Quad` kernel.
    /// - Cuts per-tile footprint `16.38 KiB -> 8.19 KiB` (`100%` L1d hits on Pass B with zero conflict misses).
    /// - Orders `(r1, r3)` before `(r0, r2)` in Pass B via [`pass_b_barrier`], keeping peak live ZMMs `<= 27 <= 32`
    ///   (`4 -> 0` ZMM spills/slice).
    #[inline(never)]
    pub unsafe fn chi_quad_pairs_per_p(rows: [&[u64]; 4]) -> [[u64; 4]; 8] {
        let [r0, r1, r2, r3] = rows;
        let mut acc_lo = [[V::zero(); 3]; 4];
        let mut acc_hi = [[V::zero(); 3]; 4];
        for p in 0..10 {
            let (oa, ob) = (128 * p, 128 * p + 64);
            // Pass A: 12 ZMM accumulators (`lo`), peak <= 21 ZMMs.
            let mut lo = acc_lo;
            for o in (0..64).step_by(STEP) {
                let (a0, b0) = unsafe { (load2(r0, DARBOUX_WIDTH, oa + o), load2(r0, DARBOUX_WIDTH, ob + o)) };
                let (a1, b1) = unsafe { (load2(r1, DARBOUX_WIDTH, oa + o), load2(r1, DARBOUX_WIDTH, ob + o)) };
                let (a0_01, b0_01) = (a0[0].xor(a0[1]), b0[0].xor(b0[1]));
                let (a1_01, b1_01) = (a1[0].xor(a1[1]), b1[0].xor(b1[1]));
                add_prod_with01(&mut lo[0], a0, a0_01, b0, b0_01);
                add_prod_with01(&mut lo[1], xor2(&a0, &a1), a0_01.xor(a1_01), xor2(&b0, &b1), b0_01.xor(b1_01));
                #[cfg(all(target_feature = "avx512f", target_feature = "vpclmulqdq"))]
                unsafe {
                    core::arch::asm!("", options(nostack, preserves_flags));
                }
                let (a2, b2) = unsafe { (load2(r2, DARBOUX_WIDTH, oa + o), load2(r2, DARBOUX_WIDTH, ob + o)) };
                let (a3, b3) = unsafe { (load2(r3, DARBOUX_WIDTH, oa + o), load2(r3, DARBOUX_WIDTH, ob + o)) };
                let (a2_01, b2_01) = (a2[0].xor(a2[1]), b2[0].xor(b2[1]));
                let (a3_01, b3_01) = (a3[0].xor(a3[1]), b3[0].xor(b3[1]));
                add_prod_with01(&mut lo[2], a2, a2_01, b2, b2_01);
                add_prod_with01(&mut lo[3], xor2(&a2, &a3), a2_01.xor(a3_01), xor2(&b2, &b3), b2_01.xor(b3_01));
            }
            acc_lo = lo;
            // Pass B: all `8.19 KiB` of `r0..r3` for pair `p` are L1d-hot; barrier keeps peak <= 27 ZMMs.
            let mut hi = acc_hi;
            for o in (0..64).step_by(STEP) {
                let (a1, b1) = unsafe { (load2(r1, DARBOUX_WIDTH, oa + o), load2(r1, DARBOUX_WIDTH, ob + o)) };
                let (a1_01, b1_01) = (a1[0].xor(a1[1]), b1[0].xor(b1[1]));
                add_prod_with01(&mut hi[0], a1, a1_01, b1, b1_01);
                let (a3, b3) = unsafe { (load2(r3, DARBOUX_WIDTH, oa + o), load2(r3, DARBOUX_WIDTH, ob + o)) };
                let mut a13 = xor2(&a1, &a3);
                let mut b13 = xor2(&b1, &b3);
                let mut a13_01 = a1_01.xor(a3[0].xor(a3[1]));
                let mut b13_01 = b1_01.xor(b3[0].xor(b3[1]));
                add_prod_with01(&mut hi[2], a13, a13_01, b13, b13_01);
                unsafe { pass_b_barrier(&mut a13, &mut b13, &mut a13_01, &mut b13_01) };
                let (a0, b0) = unsafe { (load2(r0, DARBOUX_WIDTH, oa + o), load2(r0, DARBOUX_WIDTH, ob + o)) };
                let (a2, b2) = unsafe { (load2(r2, DARBOUX_WIDTH, oa + o), load2(r2, DARBOUX_WIDTH, ob + o)) };
                let (a02, b02) = (xor2(&a0, &a2), xor2(&b0, &b2));
                let (a02_01, b02_01) = (a02[0].xor(a02[1]), b02[0].xor(b02[1]));
                add_prod_with01(&mut hi[1], a02, a02_01, b02, b02_01);
                add_prod_with01(
                    &mut hi[3],
                    xor2(&a02, &a13),
                    a02_01.xor(a13_01),
                    xor2(&b02, &b13),
                    b02_01.xor(b13_01),
                );
            }
            acc_hi = hi;
        }
        [
            finish_acc(acc_lo[0]),
            finish_acc(acc_lo[1]),
            finish_acc(acc_lo[2]),
            finish_acc(acc_lo[3]),
            finish_acc(acc_hi[0]),
            finish_acc(acc_hi[1]),
            finish_acc(acc_hi[2]),
            finish_acc(acc_hi[3]),
        ]
    }

    /// Idea 092 Part A2: `2`-pair-outer L1d-resident Darboux symplectic `Quad` kernel (`16 KiB = 50%` of Zen-4 L1d
    /// per outer tile -> `100%` L1d hits on Pass B, `-10.31 GB` L2 reloads + `-100.5M` `vpxorq` via `a0_01/b0_01` reuse).
    #[inline(never)]
    pub unsafe fn chi_quad_pairs_v2(rows: [&[u64]; 4]) -> [[u64; 4]; 8] {
        let [r0, r1, r2, r3] = rows;
        let mut acc_lo = [[V::zero(); 3]; 4];
        let mut acc_hi = [[V::zero(); 3]; 4];
        for p_blk in (0..10).step_by(2) {
            // Pass A: keep acc_lo (12 ZMMs) live in registers across 2 pairs (`16` iterations on AVX-512).
            let mut lo = acc_lo;
            for p in p_blk..(p_blk + 2) {
                let (oa, ob) = (128 * p, 128 * p + 64);
                for o in (0..64).step_by(STEP) {
                    let (a0, b0) = unsafe { (load2(r0, DARBOUX_WIDTH, oa + o), load2(r0, DARBOUX_WIDTH, ob + o)) };
                    let (a1, b1) = unsafe { (load2(r1, DARBOUX_WIDTH, oa + o), load2(r1, DARBOUX_WIDTH, ob + o)) };
                    let (a0_01, b0_01) = (a0[0].xor(a0[1]), b0[0].xor(b0[1]));
                    let (a1_01, b1_01) = (a1[0].xor(a1[1]), b1[0].xor(b1[1]));
                    add_prod_with01(&mut lo[0], a0, a0_01, b0, b0_01);
                    add_prod_with01(&mut lo[1], xor2(&a0, &a1), a0_01.xor(a1_01), xor2(&b0, &b1), b0_01.xor(b1_01));
                    let (a2, b2) = unsafe { (load2(r2, DARBOUX_WIDTH, oa + o), load2(r2, DARBOUX_WIDTH, ob + o)) };
                    let (a3, b3) = unsafe { (load2(r3, DARBOUX_WIDTH, oa + o), load2(r3, DARBOUX_WIDTH, ob + o)) };
                    let (a2_01, b2_01) = (a2[0].xor(a2[1]), b2[0].xor(b2[1]));
                    let (a3_01, b3_01) = (a3[0].xor(a3[1]), b3[0].xor(b3[1]));
                    add_prod_with01(&mut lo[2], a2, a2_01, b2, b2_01);
                    add_prod_with01(&mut lo[3], xor2(&a2, &a3), a2_01.xor(a3_01), xor2(&b2, &b3), b2_01.xor(b3_01));
                }
            }
            acc_lo = lo;
            // Pass B: all 16.0 KiB of r0..r3 for pairs `p_blk..p_blk+2` are 100% L1d-hot.
            let mut hi = acc_hi;
            for p in p_blk..(p_blk + 2) {
                let (oa, ob) = (128 * p, 128 * p + 64);
                for o in (0..64).step_by(STEP) {
                    let (a1, b1) = unsafe { (load2(r1, DARBOUX_WIDTH, oa + o), load2(r1, DARBOUX_WIDTH, ob + o)) };
                    let (a3, b3) = unsafe { (load2(r3, DARBOUX_WIDTH, oa + o), load2(r3, DARBOUX_WIDTH, ob + o)) };
                    let (a1_01, b1_01) = (a1[0].xor(a1[1]), b1[0].xor(b1[1]));
                    let (a13_01, b13_01) = (a1_01.xor(a3[0].xor(a3[1])), b1_01.xor(b3[0].xor(b3[1])));
                    let (a13, b13) = (xor2(&a1, &a3), xor2(&b1, &b3));
                    add_prod_with01(&mut hi[0], a1, a1_01, b1, b1_01);
                    add_prod_with01(&mut hi[2], a13, a13_01, b13, b13_01);
                    let (a0, b0) = unsafe { (load2(r0, DARBOUX_WIDTH, oa + o), load2(r0, DARBOUX_WIDTH, ob + o)) };
                    let (a2, b2) = unsafe { (load2(r2, DARBOUX_WIDTH, oa + o), load2(r2, DARBOUX_WIDTH, ob + o)) };
                    let (a02, b02) = (xor2(&a0, &a2), xor2(&b0, &b2));
                    let (a02_01, b02_01) = (a02[0].xor(a02[1]), b02[0].xor(b02[1]));
                    add_prod_with01(&mut hi[1], a02, a02_01, b02, b02_01);
                    add_prod_with01(&mut hi[3], xor2(&a02, &a13), a02_01.xor(a13_01), xor2(&b02, &b13), b02_01.xor(b13_01));
                }
            }
            acc_hi = hi;
        }
        [
            finish_acc(acc_lo[0]),
            finish_acc(acc_lo[1]),
            finish_acc(acc_lo[2]),
            finish_acc(acc_lo[3]),
            finish_acc(acc_hi[0]),
            finish_acc(acc_hi[1]),
            finish_acc(acc_hi[2]),
            finish_acc(acc_hi[3]),
        ]
    }

    /// Zero-spill 2-pass Darboux symplectic `Quad` kernel: `3,840` `vpclmulqdq`/quad on AVX-512 (`-78.2%` vs `rf_chi_quad`).
    /// Pass A holds 12 accumulators (`f0, q01, f2, q23`), Pass B holds 12 accumulators (`f1, q02, q13, q0123`) -> peak <= 26 ZMMs.
    #[inline(never)]
    pub unsafe fn chi_quad_pairs(rows: [&[u64]; 4]) -> [[u64; 4]; 8] {
        let [r0, r1, r2, r3] = rows;
        let mut acc_lo = [[V::zero(); 3]; 4];
        for p in 0..10 {
            let oa = 128 * p;
            let ob = oa + 64;
            for o in (0..64).step_by(STEP) {
                let (a0, b0) = unsafe { (load2(r0, DARBOUX_WIDTH, oa + o), load2(r0, DARBOUX_WIDTH, ob + o)) };
                let (a1, b1) = unsafe { (load2(r1, DARBOUX_WIDTH, oa + o), load2(r1, DARBOUX_WIDTH, ob + o)) };
                add_prod(&mut acc_lo[0], a0, b0);
                add_prod(&mut acc_lo[1], xor2(&a0, &a1), xor2(&b0, &b1));
                let (a2, b2) = unsafe { (load2(r2, DARBOUX_WIDTH, oa + o), load2(r2, DARBOUX_WIDTH, ob + o)) };
                let (a3, b3) = unsafe { (load2(r3, DARBOUX_WIDTH, oa + o), load2(r3, DARBOUX_WIDTH, ob + o)) };
                add_prod(&mut acc_lo[2], a2, b2);
                add_prod(&mut acc_lo[3], xor2(&a2, &a3), xor2(&b2, &b3));
            }
        }
        let mut acc_hi = [[V::zero(); 3]; 4];
        for p in 0..10 {
            let oa = 128 * p;
            let ob = oa + 64;
            for o in (0..64).step_by(STEP) {
                let (a1, b1) = unsafe { (load2(r1, DARBOUX_WIDTH, oa + o), load2(r1, DARBOUX_WIDTH, ob + o)) };
                add_prod(&mut acc_hi[0], a1, b1);
                let (a3, b3) = unsafe { (load2(r3, DARBOUX_WIDTH, oa + o), load2(r3, DARBOUX_WIDTH, ob + o)) };
                let (a13, b13) = (xor2(&a1, &a3), xor2(&b1, &b3));
                add_prod(&mut acc_hi[2], a13, b13);
                let (a0, b0) = unsafe { (load2(r0, DARBOUX_WIDTH, oa + o), load2(r0, DARBOUX_WIDTH, ob + o)) };
                let (a2, b2) = unsafe { (load2(r2, DARBOUX_WIDTH, oa + o), load2(r2, DARBOUX_WIDTH, ob + o)) };
                let (a02, b02) = (xor2(&a0, &a2), xor2(&b0, &b2));
                add_prod(&mut acc_hi[1], a02, b02);
                add_prod(&mut acc_hi[3], xor2(&a02, &a13), xor2(&b02, &b13));
            }
        }
        [
            finish_acc(acc_lo[0]),
            finish_acc(acc_lo[1]),
            finish_acc(acc_lo[2]),
            finish_acc(acc_lo[3]),
            finish_acc(acc_hi[0]),
            finish_acc(acc_hi[1]),
            finish_acc(acc_hi[2]),
            finish_acc(acc_hi[3]),
        ]
    }

    /// Vectorized Karatsuba `eq_tail · a4` range accumulator (L1-resident `40 * 6` ZMMs = `15 KiB`).
    #[inline(never)]
    pub unsafe fn a4_dot_range(
        field: &PowerField,
        a4_slab: &[u64],
        eq_tail: &[F128],
        m0: usize,
        live0: usize,
        lo: usize,
        hi: usize,
    ) -> Vec<[u64; 4]> {
        let n_slices = QUINTETS / STEP;
        let mut s0 = vec![[V::zero(); 2]; n_slices];
        let mut s1 = vec![[V::zero(); 2]; n_slices];
        let mut s2 = vec![[V::zero(); 2]; n_slices];
        for idx in lo..hi {
            let seg = idx / live0;
            let r = idx % live0;
            let e = eq_tail[seg * m0 + r];
            if e.is_zero() {
                continue;
            }
            let w = field.to_poly(e);
            let w0 = V::splat(w[0]);
            let w1 = V::splat(w[1]);
            let w01 = V::splat(w[0] ^ w[1]);
            let row = &a4_slab[idx * A4_ROW..][..A4_ROW];
            for sl in 0..n_slices {
                let g = sl * STEP;
                let a = unsafe { load2(row, A4_WIDTH, g) };
                let a01 = a[0].xor(a[1]);
                s0[sl][0] = s0[sl][0].xor(a[0].clmul::<0x00>(w0));
                s0[sl][1] = s0[sl][1].xor(a[0].clmul::<0x11>(w0));
                s2[sl][0] = s2[sl][0].xor(a[1].clmul::<0x00>(w1));
                s2[sl][1] = s2[sl][1].xor(a[1].clmul::<0x11>(w1));
                s1[sl][0] = s1[sl][0].xor(a01.clmul::<0x00>(w01));
                s1[sl][1] = s1[sl][1].xor(a01.clmul::<0x11>(w01));
            }
        }
        // Unpack per-lane 256-bit unreduced polynomials into `out[0..320]`.
        let mut out = vec![[0u64; 4]; QUINTETS];
        let mut buf_lo = [0u64; 8];
        let mut buf_mid = [0u64; 8];
        let mut buf_hi = [0u64; 8];
        for sl in 0..n_slices {
            let g = sl * STEP;
            for h in 0..2 {
                let p0 = s0[sl][h];
                let p1 = s2[sl][h];
                let mid = s1[sl][h].xor3(p0, p1);
                unsafe {
                    V::store(buf_lo.as_mut_ptr(), p0);
                    V::store(buf_mid.as_mut_ptr(), mid);
                    V::store(buf_hi.as_mut_ptr(), p1);
                }
                for lane in 0..V::N {
                    let elem = g + 2 * lane + h;
                    out[elem][0] = buf_lo[2 * lane];
                    out[elem][1] = buf_lo[2 * lane + 1] ^ buf_mid[2 * lane];
                    out[elem][2] = buf_mid[2 * lane + 1] ^ buf_hi[2 * lane];
                    out[elem][3] = buf_hi[2 * lane + 1];
                }
            }
        }
        out
    }
}

/// Self-test verifying `f128_sqrt`, zero-pivot fallback, sparse `X^128 = 0x87` & dense `PowerField`
/// `Quad` + multi-round `fold_row` + padding/multi-segment `a4` + `5x5` inverse `t0[0..1600]` recovery.
#[doc(hidden)]
pub fn self_test_internals() {
    use crate::basis::PolyEval;
    use primitives::multilinear::eq_table;
    use verifier::keccak::along;

    fn next_u64(st: &mut u64) -> u64 {
        *st = st.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = *st;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    fn rand_f128(st: &mut u64) -> F128 {
        F128::new(next_u64(st), next_u64(st))
    }

    let mut st = 0x085A_DA8B_0001u64;
    // 1. f128_sqrt on 0, 1, all 128 basis vectors, and 1,000 random elements.
    assert_eq!(f128_sqrt(F128::ZERO), F128::ZERO);
    assert_eq!(f128_sqrt(F128::ONE), F128::ONE);
    for b in 0..128 {
        let x = if b < 64 { F128::new(1u64 << b, 0) } else { F128::new(0, 1u64 << (b - 64)) };
        assert_eq!(f128_sqrt(x).square(), x, "sqrt failed on basis bit {b}");
    }
    for _ in 0..1_000 {
        let x = rand_f128(&mut st);
        assert_eq!(f128_sqrt(x).square(), x, "sqrt failed on random element");
    }

    // 2. Test BOTH sparse `X^128 = 0x87` (x86-64 table_field) AND arbitrary dense PowerField(s).
    const SPARSE_T: F128 = F128::new(0x2ecf5bb745ec6a45, 0x08e3172783a23f37);
    let dense_s = loop {
        let cand = rand_f128(&mut st);
        if PowerField::new(cand).is_some() {
            break cand;
        }
    };
    for (label, s) in [("sparse_0x87", SPARSE_T), ("dense_random", dense_s)] {
        let field = PowerField::new(s).expect("valid generator");
        let eval = PolyEval::new(s, 48);
        let eval4 = |w: &[u64; 4]| eval.eval(&[w[0], w[1], w[2], w[3], 0, 0]);
        let kappa = rand_f128(&mut st);

        // 2a. Zero-pivot guard test (sparse step == 0 weights + single zero v0 / v2).
        let mut plan = DarbouxPlan::new();
        let mut sparse_w = vec![F128::ZERO; BITS];
        for j in 0..256 {
            sparse_w[j] = rand_f128(&mut st);
        }
        assert!(!plan.prepare(&field, &sparse_w, kappa), "{label}: sparse step==0 must fall back");

        let mut dense_w: Vec<F128> = (0..BITS).map(|_| {
            loop {
                let x = rand_f128(&mut st);
                if !x.is_zero() {
                    break x;
                }
            }
        }).collect();
        // Force a single v0 == 0 (lane x = 4 of y = 3, z = 17)
        let saved = dense_w[320 * 3 + 256 + 17];
        dense_w[320 * 3 + 256 + 17] = F128::ZERO;
        assert!(!plan.prepare(&field, &dense_w, kappa), "{label}: single v0==0 must fall back");
        dense_w[320 * 3 + 256 + 17] = saved;
        // Force a single v2 == 0 (lane x = 1 of y = 2, z = 41)
        let saved2 = dense_w[320 * 2 + 64 + 41];
        dense_w[320 * 2 + 64 + 41] = F128::ZERO;
        assert!(!plan.prepare(&field, &dense_w, kappa), "{label}: single v2==0 must fall back");
        dense_w[320 * 2 + 64 + 41] = saved2;

        // 2b. Full dense prepare + 16-row (2 segments x m0=8, live0=6 + pad) Quad + fold + recover_t0!
        assert!(plan.prepare(&field, &dense_w, kappa), "{label}: dense weights must activate Darboux");

        // Verify zero_darboux gives exact F(0) = 0 and Q(0) = 0.
        let zq = plan.chi_quad([&plan.zero_darboux; 4]);
        for (k, t) in zq.iter().enumerate() {
            assert_eq!(eval4(t), F128::ZERO, "{label}: zero_darboux term {k} must be 0");
        }

        // Build baseline split weights + constant for PowerField::chi_quad.
        let mut raw_w = vec![0u64; 2 * BITS];
        let mut raw_c = vec![0u64; 2 * BITS];
        for j in 0..BITS {
            let wp = field.to_poly(dense_w[j]);
            let cp = field.to_poly(kappa * (dense_w[j] + dense_w[along(j, 2)]));
            raw_w[j] = wp[0];
            raw_w[BITS + j] = wp[1];
            raw_c[j] = cp[0];
            raw_c[BITS + j] = cp[1];
        }
        let split_w = field.split_row(&raw_w, BITS);

        // 2 segments x m0=8 rows, with live0=6 live rows and 2 padding rows per segment (`total = 16` logical rows).
        let (segs, m0, live0) = (2usize, 8usize, 6usize);
        let mut raw_live = vec![0u64; segs * live0 * 2 * BITS];
        let mut raw_pads = vec![0u64; segs * 2 * BITS];
        for x in raw_live.iter_mut().chain(raw_pads.iter_mut()) {
            *x = next_u64(&mut st);
        }
        let mut d_live = vec![0u64; segs * live0 * DARBOUX_ROW];
        let mut d_pads = vec![0u64; segs * DARBOUX_ROW];
        let mut a4_live = vec![0u64; segs * live0 * A4_ROW];
        let mut a4_pads = vec![0u64; segs * A4_ROW];
        for seg in 0..segs {
            for r in 0..live0 {
                let idx = seg * live0 + r;
                plan.encode_row(
                    &field,
                    &raw_live[idx * 2 * BITS..][..2 * BITS],
                    &mut d_live[idx * DARBOUX_ROW..][..DARBOUX_ROW],
                    &mut a4_live[idx * A4_ROW..][..A4_ROW],
                );
            }
            plan.encode_row(
                &field,
                &raw_pads[seg * 2 * BITS..][..2 * BITS],
                &mut d_pads[seg * DARBOUX_ROW..][..DARBOUX_ROW],
                &mut a4_pads[seg * A4_ROW..][..A4_ROW],
            );
        }

        // Verify Idea 092 Part A1 (`encode_y_rows::<4>` and `<2>`) matches single-row `encode_row` bit-for-bit!
        {
            let mut d_y4 = vec![0u64; 4 * DARBOUX_ROW];
            let mut a4_y4 = vec![0u64; 4 * A4_ROW];
            let mut acc4 = plan.start_quad::<4>();
            let mut raw_y4 = vec![0u64; 4 * ROW_Y];
            for y in 0..5 {
                for k in 0..4 {
                    let src = &raw_live[k * 2 * BITS..][..2 * BITS];
                    raw_y4[k * ROW_Y..][..ROW_Y_WIDTH].copy_from_slice(&src[320 * y..320 * (y + 1)]);
                    raw_y4[k * ROW_Y + ROW_Y_WIDTH..][..ROW_Y_WIDTH]
                        .copy_from_slice(&src[BITS + 320 * y..BITS + 320 * (y + 1)]);
                }
                plan.encode_y_rows::<4>(&field, y, &raw_y4, &mut d_y4, &mut a4_y4, &mut acc4);
            }
            plan.finish_quad::<4>(&field, &mut d_y4, acc4);
            assert_eq!(d_y4, d_live[..4 * DARBOUX_ROW], "{label}: DARBOUX-V2 encode_y_rows::<4> darboux mismatch!");
            assert_eq!(a4_y4, a4_live[..4 * A4_ROW], "{label}: DARBOUX-V2 encode_y_rows::<4> a4 mismatch!");

            let mut d_y2 = vec![0u64; 2 * DARBOUX_ROW];
            let mut a4_y2 = vec![0u64; 2 * A4_ROW];
            let mut acc2 = plan.start_quad::<2>();
            let mut raw_y2 = vec![0u64; 2 * ROW_Y];
            for y in 0..5 {
                for k in 0..2 {
                    let src = &raw_live[(4 + k) * 2 * BITS..][..2 * BITS];
                    raw_y2[k * ROW_Y..][..ROW_Y_WIDTH].copy_from_slice(&src[320 * y..320 * (y + 1)]);
                    raw_y2[k * ROW_Y + ROW_Y_WIDTH..][..ROW_Y_WIDTH]
                        .copy_from_slice(&src[BITS + 320 * y..BITS + 320 * (y + 1)]);
                }
                plan.encode_y_rows::<2>(&field, y, &raw_y2, &mut d_y2, &mut a4_y2, &mut acc2);
            }
            plan.finish_quad::<2>(&field, &mut d_y2, acc2);
            assert_eq!(
                d_y2,
                d_live[4 * DARBOUX_ROW..6 * DARBOUX_ROW],
                "{label}: DARBOUX-V2 encode_y_rows::<2> darboux mismatch!"
            );
            assert_eq!(
                a4_y2,
                a4_live[4 * A4_ROW..6 * A4_ROW],
                "{label}: DARBOUX-V2 encode_y_rows::<2> a4 mismatch!"
            );
        }

        // Check all 4 quads (including partial live + pad quads!) match PowerField::chi_quad bit-for-bit.
        let raw_row = |seg: usize, r: usize| -> &[u64] {
            if r < live0 { &raw_live[(seg * live0 + r) * 2 * BITS..][..2 * BITS] } else { &raw_pads[seg * 2 * BITS..][..2 * BITS] }
        };
        let d_row = |seg: usize, r: usize| -> &[u64] {
            if r < live0 { &d_live[(seg * live0 + r) * DARBOUX_ROW..][..DARBOUX_ROW] } else { &d_pads[seg * DARBOUX_ROW..][..DARBOUX_ROW] }
        };
        for seg in 0..segs {
            for q in 0..(m0 / 4) {
                let r_quad = std::array::from_fn(|k| raw_row(seg, 4 * q + k));
                let d_quad = std::array::from_fn(|k| d_row(seg, 4 * q + k));
                let want = field.chi_quad(&split_w, &raw_c, r_quad).map(|t| eval4(&t));
                let got = plan.chi_quad(d_quad).map(|t| eval4(&t));
                assert_eq!(got, want, "{label}: Pass-0 quad (seg={seg}, q={q}) mismatch");
                #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "pclmulqdq"))]
                {
                    let p_per_p = unsafe { x86::chi_quad_pairs_per_p(d_quad) };
                    let p_v2 = unsafe { x86::chi_quad_pairs_v2(d_quad) };
                    let p_v1 = unsafe { x86::chi_quad_pairs(d_quad) };
                    assert_eq!(p_per_p, p_v2, "{label}: chi_quad_pairs_per_p vs v2 mismatch (seg={seg}, q={q})");
                    assert_eq!(p_per_p, p_v1, "{label}: chi_quad_pairs_per_p vs v1 mismatch (seg={seg}, q={q})");
                }
            }
        }

        // Fold 16 -> 4 (2 challenges) -> 1 (2 challenges) and verify intermediate Quad + final t0[0..1600]!
        let ch: Vec<F128> = (0..4).map(|_| rand_f128(&mut st)).collect();
        let eq01: Vec<Element> = eq_table(&ch[0..2]).iter().map(|&e| field.to_poly(e)).collect();
        let eq23: Vec<Element> = eq_table(&ch[2..4]).iter().map(|&e| field.to_poly(e)).collect();

        let mut raw_mid = vec![0u64; 4 * 2 * BITS];
        let mut d_mid = vec![0u64; 4 * DARBOUX_ROW];
        for v in 0..4 {
            let seg = v / 2;
            let q = v % 2;
            let r4: [&[u64]; 4] = std::array::from_fn(|b| raw_row(seg, 4 * q + b));
            let d4: [&[u64]; 4] = std::array::from_fn(|b| d_row(seg, 4 * q + b));
            field.fold_row(
                &mut raw_mid[v * 2 * BITS..][..2 * BITS],
                r4[0],
                [(r4[1], &eq01[1]), (r4[2], &eq01[2]), (r4[3], &eq01[3])],
                BITS,
            );
            DarbouxPlan::fold_row(
                &field,
                &mut d_mid[v * DARBOUX_ROW..][..DARBOUX_ROW],
                d4[0],
                [(d4[1], &eq01[1]), (d4[2], &eq01[2]), (d4[3], &eq01[3])],
            );
        }
        // Check Pass-1 folded Quad matches bit-for-bit!
        let r_mid_quad = std::array::from_fn(|v| &raw_mid[v * 2 * BITS..][..2 * BITS]);
        let d_mid_quad = std::array::from_fn(|v| &d_mid[v * DARBOUX_ROW..][..DARBOUX_ROW]);
        let want_mid = field.chi_quad(&split_w, &raw_c, r_mid_quad).map(|t| eval4(&t));
        let got_mid = plan.chi_quad(d_mid_quad).map(|t| eval4(&t));
        assert_eq!(got_mid, want_mid, "{label}: Pass-1 folded quad mismatch");

        // Final fold 4 -> 1 and recover t0[0..1600]!
        let mut raw_fin = vec![0u64; 2 * BITS];
        let mut d_fin = vec![0u64; DARBOUX_ROW];
        field.fold_row(
            &mut raw_fin,
            r_mid_quad[0],
            [(r_mid_quad[1], &eq23[1]), (r_mid_quad[2], &eq23[2]), (r_mid_quad[3], &eq23[3])],
            BITS,
        );
        DarbouxPlan::fold_row(
            &field,
            &mut d_fin,
            d_mid_quad[0],
            [(d_mid_quad[1], &eq23[1]), (d_mid_quad[2], &eq23[2]), (d_mid_quad[3], &eq23[3])],
        );

        let want_t0: Vec<F128> = (0..BITS).map(|j| field.to_field(&get(&raw_fin, BITS, j))).collect();
        let eq_tail = eq_table(&ch);
        let mut got_t0 = vec![F128::ZERO; BITS];
        plan.recover_t0(&field, &d_fin, &a4_live, &a4_pads, m0, live0, segs, &eq_tail, &mut got_t0);
        assert_eq!(got_t0, want_t0, "{label}: recovered t0[0..1600] mismatch!");
    }
}
