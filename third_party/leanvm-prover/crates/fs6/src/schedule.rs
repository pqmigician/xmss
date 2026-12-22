//! FORMAT6 §6: the schedule as item lists, their counts (`|BODY|`, queries, nonces: §6's table and §7's `qS`), the
//! static length rule `fsLenOK` (§3), and a skeleton executor that runs a schedule on a [`Transcript`] with dummy
//! messages and real trees (every byte count, query, nonce and opening at the real shape, no proof mathematics).
//!
//! FORMAT6 v2.2. Frozen and here: §6.1, §6.2 (TOY2 passed), §6.3's core, §6.5, §6.6 (with the binds `B`). Not frozen (§T): the sponge
//! caller and link, the typed phases, the mini-bus, the claims after 16; the skeleton leaves them out.

use crate::codec::E;
use crate::merkle::{self, Tree6};
use crate::params::Shape;
use crate::transcript::{FORBIDDEN_CHAIN_LENGTHS, Transcript};
use crate::Digest;

/// A schedule item (FORMAT6 §6).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Item {
    /// `k` scalars read and absorbed.
    E(usize),
    /// `k` words.
    K(usize),
    /// Level `i`'s cap.
    Cap(usize),
    /// A ground group of `g` bits (nonce, one draw).
    G(u32),
    /// `k` further draws.
    D(usize),
    /// Level `i`'s openings (not absorbed).
    Open(usize),
    /// A bind draw (v2.2): value discarded, only the state moves.
    B,
}
use Item::*;

/// A sumcheck round `R(n, g)`: `E(n)` then `G(g)`.
fn round(v: &mut Vec<Item>, n: usize, g: u32) {
    v.push(E(n));
    v.push(G(g));
}

/// §6.1: `CAP(0) · B · G(g_ood[0]), D(24) → z₀ ∈ E^25 · E(1) → y₀`.
pub fn commitment(sh: &Shape) -> Vec<Item> {
    vec![Cap(0), B, G(sh.levels[0].grind_ood), D(sh.stack_log as usize - 1), E(1)]
}

/// §6.2 rows 6–10 (the reduction core) at batch `κ`: `G(3), D(5)`; `E(1)`; 12 layers of `E(47) · G(6) · (κ−3)` eq
/// rounds `R(2,2)` · 11 plain `R(3,2)` · `E(3) · G(2)`; 6 × `R(2,2)`, `E(1)`; `4 + top + 6` input rounds `R(2,2)`,
/// `E(64)`. With `top = false` and `κ_s` it is §6.3's core.
pub fn reduction_core(kappa: u32, top_bit: bool) -> Vec<Item> {
    let mut v = vec![G(3), D(5), E(1)];
    for _ in 0..12 {
        v.extend([E(47), G(6)]);
        for _ in 0..kappa - 3 {
            round(&mut v, 2, 2);
        }
        for _ in 0..11 {
            round(&mut v, 3, 2);
        }
        v.extend([E(3), G(2)]);
    }
    for _ in 0..6 {
        round(&mut v, 2, 2);
    }
    v.push(E(1));
    for _ in 0..10 + usize::from(top_bit) {
        round(&mut v, 2, 2);
    }
    v.push(E(64));
    v
}

/// Zero-RMFE Keccak reduction core (`D = 12, S = 2`, `packBits = 0`, `Lvm6Format.keccakCoreNoRmfe`):
/// `G(3), D(5), E(1)`; 12 layers of `(κ + 1)` eq rounds `R(2,2)` · 11 plain `R(3,2)` · `E(3), G(2)`;
/// 6 out rounds `R(2,2)`, `E(1)`; `6 + top` input rounds `R(2,2)`, `E(64)`.
pub fn reduction_core_no_rmfe(kappa: u32, top_bit: bool) -> Vec<Item> {
    let mut v = vec![G(3), D(5), E(1)];
    for _ in 0..12 {
        for _ in 0..kappa + 1 {
            round(&mut v, 2, 2);
        }
        for _ in 0..11 {
            round(&mut v, 3, 2);
        }
        v.extend([E(3), G(2)]);
    }
    for _ in 0..6 {
        round(&mut v, 2, 2);
    }
    v.push(E(1));
    for _ in 0..6 + usize::from(top_bit) {
        round(&mut v, 2, 2);
    }
    v.push(E(64));
    v
}

/// Zero-midstate Zero-RMFE §6.2 tree core (`D = 24, S = 1`, `packBits = 0`, `Lvm6Format.keccakCoreNoRmfe1`):
/// `G(3), D(4)` (5 `r_lane` coords only, no `c_st`), 24 layers × (`κ` eq `R(2, 2)` + 11 `R(3, 2)` + `E(3), G(2)`),
/// no `outR`/`c_out`, 4 plain input rounds (`top` + 3 slot bits for slots `0..7`), `E(64)`.
pub fn reduction_core_no_rmfe1(kappa: u32) -> Vec<Item> {
    let mut v = vec![G(3), D(4)];
    for _ in 0..24 {
        for _ in 0..kappa as usize {
            round(&mut v, 2, 2);
        }
        for _ in 0..11 {
            round(&mut v, 3, 2);
        }
        v.extend([E(3), G(2)]);
    }
    for _ in 0..4 {
        round(&mut v, 2, 2);
    }
    v.push(E(64));
    v
}

/// Zero-midstate `16:1` packed RMFE §6.2 tree core (`D = 24, S = 1`, `Shape.tape`, `packBits = 4`,
/// `Lvm6Format.keccakCoreTape`): `G(3), D(4)` (5 `r_lane` coords only, no `c_st`), 24 layers ×
/// (`E(47), G(6)` + `(κ - 4)` eq `R(2, 2)` + 11 `R(3, 2)` + `E(3), G(2)`), no `outR`/`c_out`,
/// 8 plain input rounds (4 low row bits + `top` + 3 slot bits for slots `0..7`), `E(64)`.
pub fn reduction_core_tape(kappa: u32) -> Vec<Item> {
    let mut v = vec![G(3), D(4)];
    for _ in 0..24 {
        v.extend([E(47), G(6)]);
        for _ in 0..(kappa - 4) as usize {
            round(&mut v, 2, 2);
        }
        for _ in 0..11 {
            round(&mut v, 3, 2);
        }
        v.extend([E(3), G(2)]);
    }
    for _ in 0..8 {
        round(&mut v, 2, 2);
    }
    v.push(E(64));
    v
}

/// §6.2: rows 1–5 (`K(4)`; `G(5), D(16)` → `ρ`; `E(8)`; `G(1)` → `u`; `E(21)`), then the core at `κ`.
pub fn tree_batch(sh: &Shape) -> Vec<Item> {
    let mut v = vec![K(4), G(5), D(sh.log_blocks as usize - 1), E(8), G(1), E(21)];
    if *sh == crate::params::P17_EVERY {
        v.extend(reduction_core_tape(sh.kappa));
    } else {
        v.extend(reduction_core(sh.kappa, true));
    }
    v
}

/// §6.3's core (`κ_s`, no top bit round).
/// Zero-RMFE multi-segment §6.3 core (`D = 3, S = 8`, `slot_log = 8`, `packBits = 0`, `Lvm6Format.spongeCoreMulti`).
pub fn sponge_core_multi(sh: &Shape) -> Vec<Item> {
    let mut v = vec![G(4), D(7), E(1)];
    for _ in 0..3 {
        for _ in 0..sh.kappa_s + 3 {
            round(&mut v, 2, 2);
        }
        for _ in 0..11 {
            round(&mut v, 3, 2);
        }
        v.extend([E(3), G(2)]);
    }
    for _ in 0..8 {
        round(&mut v, 2, 2);
    }
    v.push(E(1));
    for _ in 0..8 {
        round(&mut v, 2, 2);
    }
    v.push(E(64));
    v
}

/// §6.3's core (`D = 3, S = 8` for `P17_EVERY`, `D = 12, S = 2` otherwise).
pub fn sponge_core(sh: &Shape) -> Vec<Item> {
    if *sh == crate::params::P17_EVERY {
        sponge_core_multi(sh)
    } else {
        reduction_core(sh.kappa_s, false)
    }
}

/// §6.5: `B`, `G(17), D(32)`: the two ring-switch maps (16 each, the ground draw first) and `λ₀`.
pub fn ring_switch(sh: &Shape) -> Vec<Item> {
    vec![B, G(sh.grind_batch), D(32)]
}

/// §6.6 level `i`.
pub fn opening_level(sh: &Shape, i: usize) -> Vec<Item> {
    let l = &sh.levels[i];
    let mut v = Vec::new();
    for _ in 0..l.fold {
        v.extend([E(4), G(l.grind_fold), D(1)]);
    }
    let d = l.position_draws();
    let pre_cap_bind = *sh == crate::params::P17_EVERY;
    if i + 1 < sh.levels.len() {
        let nu = l.log_msg_cols as usize;
        // v2.2: the high part before the cap, a bind after it, and the OOD grind of the level the point binds (i + 1)
        let g_ood = sh.levels[i + 1].grind_ood;
        v.push(E(l.fold));
        if pre_cap_bind {
            v.push(B);
        }
        v.extend([Cap(i + 1), B, G(g_ood), D(nu - 1), E(1), G(l.grind_query), D(d - 1), D(1), Open(i)]);
    } else {
        v.push(E(sh.final_coeffs));
        if pre_cap_bind {
            v.push(B);
        }
        v.extend([G(l.grind_query), D(d - 1), Open(i)]);
        for _ in 0..sh.tail_rounds {
            round(&mut v, 2, sh.grind_tail);
        }
    }
    v
}

/// §6.3's caller (v2.4, `spCaller6 13`): `13 × G(1)` (the instance point `r`), `E(25)` (the output lanes `v`).
/// 13 draws, 13 nonces, 504 bytes.
pub fn sponge_caller(sh: &Shape) -> Vec<Item> {
    let mut v = vec![G(1); sh.kappa_s as usize];
    v.push(E(25));
    v
}

/// §6.3's link (v2.4, `ksLinkProgE2 13 xl rows`): `18 × G(1)` (`ρ ∈ E^13`, then the lane point `λ ∈ E^5`),
/// 13 plain `R(2, 2)` (the shift sumcheck), `E(4)` (`Y, in, M, X` at `ρ'`). 31 draws, 31 nonces, 728 bytes.
pub fn sponge_link(sh: &Shape) -> Vec<Item> {
    let hk = sh.kappa_s as usize;
    let mut v = vec![G(1); hk + 5];
    for _ in 0..hk {
        round(&mut v, 2, 2);
    }
    v.push(E(4));
    v
}

/// Shape B's §6.3 link: [`sponge_link`] with `E(3)` (`link-in`: the verifier derives `in`).
pub fn sponge_link_b(sh: &Shape) -> Vec<Item> {
    if crate::params::B_NOLINK {
        // `b1-link`: the coordinates only
        return vec![G(1); sh.kappa_s as usize + 5];
    }
    let mut v = sponge_link(sh);
    if crate::params::B_LINKIN {
        *v.last_mut().unwrap() = E(3);
    }
    v
}

/// §6.4a (v2.3), the typed phases: `20 × G(1)` (`τ`); 20 eq-mode `R(2, 2)`; `E(3)`; `G(2)` (`γ`); 21 plain
/// `R(2, 2)`; `E(4)`; `E(4)`; `sh.relayout` (19, `P17`: 18) plain `R(2, 2)`; `E(1)`; `2 × G(1)` (`κ`);
/// `E(phiVars + 1)`; `G(6)` (`t`). 84 draws, 84 nonces, 3,488 bytes (`P17`: 83, 83, 3,448).
pub fn typed_phases(sh: &Shape) -> Vec<Item> {
    use crate::params::{TY_X, TY_Y};
    let mut v = vec![G(1); TY_X];
    for _ in 0..TY_X {
        round(&mut v, 2, 2);
    }
    v.extend([E(3), G(2)]);
    for _ in 0..TY_Y {
        round(&mut v, 2, 2);
    }
    v.extend([E(4), E(4)]);
    for _ in 0..sh.relayout {
        round(&mut v, 2, 2);
    }
    if sh.relayout > 0 {
        v.push(E(1));
    }
    v.extend([G(1), G(1), E(sh.phi_vars + 1), G(6)]);
    v
}

/// §6.4b (v2.3), the mini-bus: `G(16), D(4)` (`α₀ … α₃, β`); `E(2)` (roots); steps `k = 0 … 5`: `G(2)` (`λ_k`),
/// `2k` eq-mode `R(4, 3)`, `E(4) × 3` (children), `G(2), D(1)` (`y_k`; the last step `G(3), D(1)`).
/// 53 draws, 43 nonces, 3,448 bytes. Empty for Strike 2A (`P17_EVERY`).
pub fn mini_bus(sh: &Shape) -> Vec<Item> {
    if *sh == crate::params::P17_EVERY {
        return Vec::new();
    }
    use crate::params::MB_STEPS;
    let mut v = vec![G(16), D(4), E(2)];
    for k in 0..MB_STEPS {
        v.push(G(2));
        for _ in 0..2 * k {
            round(&mut v, 4, 3);
        }
        v.extend([E(4), E(4), E(4), G(if k + 1 == MB_STEPS { 3 } else { 2 }), D(1)]);
    }
    v
}

/// The schedule in proof order (FORMAT6 v2.4, frozen): §6.1, §6.2, §6.3 (caller, core, link), §6.4a, §6.4b,
/// §6.5, §6.6 levels. `with_sponge_core = false` leaves out §6.3's core only (as before v2.4).
pub fn fixed_parts(sh: &Shape, with_sponge_core: bool) -> Vec<(String, Vec<Item>)> {
    let mut v = vec![("6.1".to_string(), commitment(sh)), ("6.2".to_string(), tree_batch(sh))];
    v.push(("6.3caller".to_string(), sponge_caller(sh)));
    if with_sponge_core {
        v.push(("6.3core".to_string(), sponge_core(sh)));
    }
    v.push(("6.3link".to_string(), sponge_link(sh)));
    v.push(("6.4ty".to_string(), typed_phases(sh)));
    v.push(("6.4mb".to_string(), mini_bus(sh)));
    v.push(("6.5".to_string(), ring_switch(sh)));
    for i in 0..sh.levels.len() {
        v.push((format!("6.6L{i}"), opening_level(sh, i)));
    }
    v
}

// ------------------------------------------------------------------ H6 shape B (`h6-work/SPEC-B.md`)

/// H6 shape B: `53 6C 76 6D 36 00 00 03`, version 3: the pure-node final proof (`params::PB`).
pub const MAGIC_B: [u8; 8] = [0x53, 0x6C, 0x76, 0x6D, 0x36, 0x00, 0x00, 0x03];

/// Shape B's §6.4a over `Q2 = Q ⊕ Q`, with the wiring's copy variable bound analytically (`t_y := t_x`, Lean
/// `Lvm6PhBTyWire.wireSumQ2`, `Lvm6FormatP17B.subTB.typed`): `21 × G(1)` (`τ`); 21 eq `R(2,2)`; `E(2)` (`abc₀`,
/// `abc₁`; `abc₂` derived); `G(2)` (`γ`); 21 plain `R(2,2)` over the copies' words combined at `t_x`
/// (`(1 + t_x)·z_A + t_x·z_B`); `E(16)` (the bit-plane slices). No matrix values `E(4)` and no `κ` (`2 × G(1)`): the
/// verifier evaluates `Φ_Q` at `(o, r_x, r_y)` for the four selectors itself (weights `1, γ, γ², γ²`, Lean `phiG4E`),
/// checks `Φ_Q(accIn.pt) = accIn.y` and computes `y_B = Φ_Q(p_B)` (`no-fold`).
pub fn typed_phases_b(_sh: &Shape) -> Vec<Item> {
    use crate::params::{B_ABC2, B_HOTWIRE, B_NOFOLD, B_ONEFOLD, TY_X, TY_Y};
    // the dev variants (Hotwire, line folds, a sent `abc₂`) have no 21-round form
    const _: () = assert!(!B_HOTWIRE && B_ABC2 && B_NOFOLD && B_ONEFOLD, "shape B's typed phase is the no-fold form");
    if crate::params::B_RIDE7 {
        // RF7 (Lean `Lvm6FormatP17B.subTB.typed`, `typedEndB`): the zerocheck's and the wiring's rounds ride the
        // sponge core's ([`sponge_core_b`]); what is left here is `v_W` (after the link)
        const _: () = assert!(crate::params::B_FROB6, "RF7 is on the Frobenius bus");
        return vec![E(1)];
    }
    let mut v = vec![G(1); TY_X + 1];
    for _ in 0..TY_X + 1 {
        round(&mut v, 2, 2);
    }
    // `abc2`: the verifier derives `abc₂`; then `γ`
    v.extend([E(2), G(2)]);
    for _ in 0..TY_Y {
        round(&mut v, 2, 2);
    }
    // RF6: one scalar `v_W` (the planes' part of the region total) instead of the sixteen plane slices
    v.push(E(if crate::params::B_FROB6 { 1 } else { 16 }));
    v
}

/// L7/C12: the Hotwire lookup's row side in shape B ([`crate::params::B_HOTWIRE`]), in the mini-bus's place: `G(1),
/// D(3)` (the fresh one-hot coefficients `α₀ … α₃`), `HOT_M` eq-factored rounds `R(4, 3)`, `E(28)` (seven of each pointer
/// chunk's eight bit-slices).
pub fn hot_rows_b() -> Vec<Item> {
    use crate::params::{G_HOT_ALPHA, G_HOT_ROW, HOT_BITS, HOT_D, HOT_M};
    let mut v = vec![G(G_HOT_ALPHA), D(HOT_D - 1)];
    for _ in 0..HOT_M {
        round(&mut v, HOT_D, G_HOT_ROW);
    }
    v.push(E(HOT_BITS - HOT_D));
    v
}

/// The mini-bus's fingerprint grind at walk depth `mu` (`G_AB`): PARAM's admission of the numerator `4·2^(mu+1)`
/// (16 at depth 12, P17; 17 at depth 13, shape B).
pub const fn mb_grind_ab(mu: usize) -> u32 {
    crate::params::grind_for(1u128 << (mu + 3))
}

/// §6.4b at walk depth `mu` (`gkrLayersG mu`): `G(g_ab), D(4)`; `E(2)`; at odd depth a root-most binary layer
/// `G(2), E(6), G(2)`; then two-level steps (rounds `0, 2, …` or `1, 3, …`): `G(2)`, `r × R(4, 3)`, `E(4) × 3`,
/// `G(2), D(1)` (the last step `G(3), D(1)`). At `mu = 12` this is [`mini_bus`].
pub fn mini_bus_at(mu: usize) -> Vec<Item> {
    let mut v = vec![G(mb_grind_ab(mu)), D(4), E(2)];
    let first = if mu % 2 == 1 {
        v.extend([G(2), E(6), G(if mu == 1 { 3 } else { 2 })]);
        1
    } else {
        0
    };
    let steps = (mu - first) / 2;
    for j in 0..steps {
        v.push(G(2));
        for _ in 0..first + 2 * j {
            round(&mut v, 4, 3);
        }
        v.extend([E(4), E(4), E(4), G(if j + 1 == steps { 3 } else { 2 }), D(1)]);
    }
    v
}

/// Shape B's mini-bus walk depth (the doubled tables: `⌈log₂ Σ (reads + seeds)·2^τ⌉`, P17's 12 plus one).
pub const MB_DEPTH_B: usize = 13;

/// Shape B's unpacked multi-segment §6.3 core (`D = 3, S = 8`, `slot_log = 8`, `packBits = 0`):
/// `E(1)` after the caller group and Y sum; 3 layers of `κ_s + 3` eq `R(2, 2)`, 11 plain `R(3, 2)`, `E(2), G(2)`
/// (`xy9`: `E(1)` is `c_tot`; a layer is `κ_s + 3` eq `R(2, 2)`, nine `(z, y)` rounds, `E(4), G(3)`);
/// 8 middle and 8 input rounds, with the middle opening and input slice zero derived (`b1-mid`: no middle rounds).
pub fn sponge_core_b(sh: &Shape) -> Vec<Item> {
    if crate::params::B_RIDE7 {
        return sponge_core_ride_b(sh);
    }
    let mut v = vec![E(1)];
    for layer in 0..3 {
        for _ in 0..sh.kappa_s + 3 {
            round(&mut v, 2, 2);
        }
        if crate::params::B_XY9 {
            // `xy9` (Lean `spongeLayerB0` / `spongeLayerB`): nine row-local `(z, y)` rounds, in equality mode at
            // layer 0 (`R(2, 2)`) and plain after it (`R(3, 2)`), then the five-column tail `E(4), G(3)`
            for _ in 0..9 {
                round(&mut v, if layer == 0 { 2 } else { 3 }, 2);
            }
            v.extend([E(4), G(3)]);
            continue;
        }
        for _ in 0..11 {
            round(&mut v, 3, 2);
        }
        // `layer-t0`: the verifier derives `t₀`
        v.extend([E(if crate::params::B_T0 { 2 } else { 3 }), G(2)]);
    }
    // `b1-mid`: `c_st` stays a weighted stack claim, no middle opening
    if !crate::params::B_NOMID {
        for _ in 0..8 {
            round(&mut v, 2, 2);
        }
        // `cout`: the verifier derives `c_out`
        if !crate::params::B_COUT {
            v.push(E(1));
        }
    }
    for _ in 0..8 {
        round(&mut v, 2, 2);
    }
    // RF6: no slices; the value the eight slot rounds end on is the sponge bundle's (`frob_bus_b`)
    if !crate::params::B_FROB6 {
        v.push(E(if crate::params::B_SLICE0 { 63 } else { 64 }));
    }
    v
}

/// RF7 (Lean `Lvm6FormatP17B.spongeCoreB`, `Lvm6.KBB.layer1R` / `layer2R` / `spongeEndR`): shape B's §6.3 core with
/// the typed phase's sumchecks riding its rounds. A rider's round polynomial is added to the host round's (same
/// challenge, one combined claim), so no round grows:
/// - `E(1)` (`c_tot`); layer 0 as before: `κ_s + 3` eq `R(2, 2)`, nine eq `R(2, 2)`, `E(4), G(3)`;
/// - layer 1: `5 × G(1)` (`τ'`: the zerocheck's last five coordinates; its first sixteen are layer 0's challenges),
///   `G(1)` (`μ`); `κ_s + 3` eq `R(2, 2)` (host + `μ`·zerocheck rounds 1–16); five plain `R(3, 2)` (zerocheck rounds
///   17–21); `E(3)` (`A, B, C`); `G(2)` (`γ`); `G(1)` (`ρ_w`); four plain `R(3, 2)` (wiring rounds 1–4); `E(5), G(3)`
///   (all five column values: the host's end value is `chiSum5`, the rest of the combined end value is the rider's);
/// - layer 2: `G(1)` (`ρ₂`); `κ_s + 3` eq `R(2, 2)` (the rider's claim rides as a constant); nine plain `R(3, 2)`
///   (wiring rounds 5–13); `E(5), G(3)`;
/// - the slot rounds: `G(1)` (`ρ₃`); eight plain `R(2, 2)` (wiring rounds 14–21); `E(1)` (`w_fin`, the wiring's end
///   value).
/// 96 draws and nonces, 4,016 bytes of `BODY` (86 and 3,840 before, with §6.4a's 64 and 1,904 now 0 and 16).
pub fn sponge_core_ride_b(sh: &Shape) -> Vec<Item> {
    use crate::params::{RIDE_TAU, RIDE_W1};
    const _: () = assert!(crate::params::B_XY9 && crate::params::B_NOMID && crate::params::B_FROB6);
    if crate::params::B_ACC8 {
        return sponge_core_acc8_b(sh);
    }
    let inst = sh.kappa_s as usize + 3;
    assert_eq!(inst + RIDE_TAU, crate::params::TY_X + 1, "the zerocheck's rounds: a layer's instance rounds, then RIDE_TAU");
    assert_eq!(RIDE_W1 + 9 + 8, crate::params::TY_Y, "the wiring's rounds: RIDE_W1 of layer 1, nine of layer 2, the slot rounds");
    let mut v = vec![E(1)];
    // layer 0
    for _ in 0..inst + 9 {
        round(&mut v, 2, 2);
    }
    v.extend([E(4), G(3)]);
    // layer 1: τ', μ; the instance rounds; the zerocheck's last rounds; A, B, C; γ, ρ_w; the wiring's first rounds
    v.extend(std::iter::repeat_n(G(1), RIDE_TAU + 1));
    for _ in 0..inst {
        round(&mut v, 2, 2);
    }
    for _ in 0..RIDE_TAU {
        round(&mut v, 3, 2);
    }
    v.extend([E(3), G(2), G(1)]);
    for _ in 0..RIDE_W1 {
        round(&mut v, 3, 2);
    }
    v.extend([E(5), G(3)]);
    // layer 2: ρ₂; the instance rounds; nine wiring rounds
    v.push(G(1));
    for _ in 0..inst {
        round(&mut v, 2, 2);
    }
    for _ in 0..9 {
        round(&mut v, 3, 2);
    }
    v.extend([E(5), G(3)]);
    // the slot rounds: ρ₃; eight wiring rounds; w_fin
    v.push(G(1));
    for _ in 0..8 {
        round(&mut v, 2, 2);
    }
    v.push(E(1));
    v
}

/// RF8 (DESIGN-RF8 §2; Lean `Lvm6FormatP17B.spongeLayerR0` / `R1` / `R2` / `spongeSlotR`, `Lvm6.KBB.layer0A`,
/// `layer1A`, `layer2A`, `spongeEndA`): RF7's core with the accumulator rider and its product tree riding too.
/// - `E(1)` (`c_tot`);
/// - layer 0: `G(1)` (`λ`), `G(1)` (`ρ_Φ`); `κ_s + 3` eq `R(2, 2)` and nine eq `R(2, 2)` (host + the accumulator
///   rider's rounds 0–24); `E(5), G(3)` (all five column values: `b₀` is no longer derived);
/// - layer 1: `5 × G(1)` (`τ'`), `G(1)` (`μ`), `G(1)` (`ρ₁`, joins layer 0's carry); `κ_s + 3` eq `R(2, 2)` (rider
///   rounds 25–40); two plain `R(3, 2)` (rider rounds 41, 42); `accEnd`: `E(8)` (the eight node values), `G(2), D(2)`
///   (the node point), `G(1)` (`σ_A`); three plain `R(3, 2)` (tree layer A); `E(3), G(2), G(1)` (`A, B, C`, `γ`, `ρ_w`);
///   `treeEnd` A: `E(2), G(1), G(1)` (`t₀, t₁`, `ρ'_A`, `σ_B`); four plain `R(3, 2)` (tree layer B); `E(5), G(3)`;
///   `treeEnd` B: `E(2), G(1), G(1)` (`ρ'_B`, `σ_C`);
/// - layer 2: `G(1)` (`ρ₂`); `κ_s + 3` eq `R(2, 2)`; five plain `R(3, 2)` (tree layer C); `treeEnd` C: `E(2), G(1),
///   G(1)` (`ρ'_C`, `σ_D`); four plain `R(3, 2)` (tree layer D's first four rounds); `E(5), G(3)`;
/// - the slot rounds: `G(1)` (`ρ₃`); two plain `R(3, 2)` (tree layer D's last two rounds: cubic, three values);
///   `treeLast`: `E(2), G(1)` (`ρ'_D`); six plain `R(2, 2)`; `E(1)` (`w_fin`).
/// 222 scalars, 108 nonces, 110 queries, 4,416 bytes of `BODY` (203, 96, 96 and 4,016 under RF7).
/// Q20 (Lean `Lvm6FormatP17B`, `WeightedFamily`): on the four-checkpoint layers the 20 position rounds that carried the
/// zerocheck or the product tree are quadratic too (homogeneous riders): 20 scalars, 320 bytes fewer.
pub fn sponge_core_acc8_b(sh: &Shape) -> Vec<Item> {
    use crate::params::{RIDE_TAU, RIDE_W1};
    const _: () = assert!(crate::params::B_RIDE7 && RIDE_TAU == 5 && RIDE_W1 == 4, "RF8 is on RF7's ride");
    let inst = sh.kappa_s as usize + 3;
    assert_eq!(inst + 9 + inst + 2, sh.phi_vars, "the accumulator rider's rounds: layer 0's 25, layer 1's 16 and two");
    let rounds = |v: &mut Vec<Item>, n: usize, e: usize| {
        for _ in 0..n {
            round(v, e, 2);
        }
    };
    let mut v = Vec::new();
    // layer 0: λ, ρ_Φ; 25 equality-mode rounds; the five column values, β₀
    v.extend([G(1), G(1)]);
    rounds(&mut v, inst + 9, 2);
    v.extend([E(7), G(3)]); /* four pivot */
    // layer 1: τ', μ, ρ₁; the instance rounds; two cubic rounds; accEnd; three cubic rounds; A, B, C, γ, ρ_w; treeEnd A;
    // four cubic rounds; the tail; treeEnd B
    v.extend(std::iter::repeat_n(G(1), RIDE_TAU + 2));
    rounds(&mut v, inst, 2);
    rounds(&mut v, 2, 2);
    v.extend([E(8), G(2), D(2), G(1)]);
    rounds(&mut v, RIDE_TAU - 2, 2);
    v.extend([E(3), G(2), G(1)]);
    v.extend([E(2), G(1), G(1)]);
    rounds(&mut v, RIDE_W1, 2);
    v.extend([E(1+4), G(3)]);
    v.extend([E(2), G(1), G(1)]);
    // layer 2: ρ₂; the instance rounds; five cubic rounds; treeEnd C; four cubic rounds; the tail
    v.push(G(1));
    rounds(&mut v, inst, 2);
    rounds(&mut v, 5, 2);
    v.extend([E(2), G(1), G(1)]);
    rounds(&mut v, 4, 2);
    v.extend([E(7), G(3)]); /* four pivot */
    v.push(G(1));
    rounds(&mut v, inst, 2);
    rounds(&mut v, 2, 2);
    v.extend([E(2), G(1)]);
    rounds(&mut v, 6, 2);
    v.push(E(1));
    rounds(&mut v, 1, 2);
    v.extend([E(4), G(3)]);
    v
}

/// RF6 (Lean `Lvm6FormatP17B.subTB.bus`, `Lvm6FrobK`): shape B's Frobenius bus in the mini-bus's place. `G(1)` (`μ`
/// merges the sponge bundle and the plane bundle, 64 conjugate stack functionals each), then six halvings, each
/// `E(1)` (`R_i`, the upper half's sum) and `G(1)` (`λ_i`): one ordinary stack claim is left. 7 draws, 7 nonces,
/// 6 scalars: 152 bytes of `BODY`.
pub fn frob_bus_b() -> Vec<Item> {
    let mut v = vec![G(1)];
    for _ in 0..crate::params::FROB_ROUNDS {
        v.extend([E(1), G(1)]);
    }
    v
}

/// Shape B's §6.1: [`commitment`]; B_OOD2 at level 0: a second point (`M` further draws, or `M − m` with `m` shared
/// coordinates) and its answer, `CAP(0) · B · G(g), D(2M − 1 − m) · E(2)`.
pub fn commitment_b(sh: &Shape) -> Vec<Item> {
    if crate::params::pb_ood_samples(0) == 1 {
        return commitment(sh);
    }
    let m = sh.stack_log as usize;
    vec![Cap(0), B, G(sh.levels[0].grind_ood), D(2 * m - 1 - crate::params::B_OOD2_L0M), E(2)]
}

/// Shape B's §6.6 level `i`: inserts a bind `B` right after `E(sh.final_coeffs)` on the final level so
/// `G(grind_query)` hashes a single-permutation 40-byte query.
pub fn opening_level_b(sh: &Shape, i: usize) -> Vec<Item> {
    let l = &sh.levels[i];
    let mut v = Vec::new();
    for _ in 0..l.fold {
        v.extend([E(4), G(l.grind_fold), D(1)]);
    }
    let d = l.position_draws();
    if i + 1 < sh.levels.len() {
        let nu = l.log_msg_cols as usize;
        let g_ood = sh.levels[i + 1].grind_ood;
        // B_OOD2: `s` OOD samples, `G(g), D(s·ν − 1), E(s)`
        let s = crate::params::pb_ood_samples(i + 1);
        v.extend([E(l.fold), Cap(i + 1), B, G(g_ood), D(s * nu - 1), E(s), G(l.grind_query), D(d - 1), D(1), Open(i), E(1)]);
    } else {
        v.extend([E(sh.final_coeffs), B, G(l.grind_query), D(d - 1), Open(i)]);
        for _ in 0..sh.tail_rounds {
            round(&mut v, 2, sh.grind_tail);
        }
    }
    v
}

/// §6.5 for Shape B (`CONV-CROWN-24`, `Lvm6FormatP17B.ringPartB`): `B`, `G(gRing), D(16)` (1 sponge ring-switch map + `λ₀`).
/// RF6 (Lean `ringPartB sh = [.G sh.gRing]`): `G(gRing)` (`λ₀` alone: there is no ring map, and no bind: the buffer
/// is empty after the bus's last `G(1)`, so the batch group's ground query is 40 bytes either way).
pub fn ring_switch_b(sh: &Shape) -> Vec<Item> {
    if crate::params::B_FROB6 {
        return vec![G(sh.grind_batch)];
    }
    vec![B, G(sh.grind_batch), D(16)]
}

/// Shape B's schedule in proof order (`Lvm6FormatP17B.sched6B`): `pB` (`E(43)`; RF8: `E(1)`, `y_B`), §6.1, §6.3 caller/core(`D=3,S=8`)/link at `κ_s = 13`,
/// §6.4a over `Q2`, empty `6.4mb` (zero Hotwire, zero mini-bus), §6.5 (`ring_switch_b`), §6.6 levels 0–2 (`opening_level_b`).
pub fn fixed_parts_b(sh: &Shape) -> Vec<(String, Vec<Item>)> {
    // RF8: `y_B` (one scalar) where child B's point `p_B` was (the points are committed stream cells)
    let pb = if crate::params::B_ACC8 { 1 } else { sh.phi_vars };
    let mut v = vec![("pB".to_string(), vec![E(pb)]), ("6.1".to_string(), commitment_b(sh))];
    // The unpacked caller uses the core's original segment and lane draw.
    let mut caller = vec![G(1); sh.kappa_s as usize];
    if crate::params::B_XY9 {
        // `xy9`: the start group draws `r_seg ‖ r_x ‖ r_y` (9 coordinates); `c_tot` is the core's `E(1)`
        caller.extend([G(4), D(7)]);
    } else {
        caller.extend([G(4), D(7), E(1)]);
    }
    v.push(("6.3caller".to_string(), caller));
    v.push(("6.3core".to_string(), sponge_core_b(sh)));
    v.push(("6.3link".to_string(), sponge_link_b(sh)));
    v.push(("6.4ty".to_string(), typed_phases_b(sh)));
    v.push(("6.4mb".to_string(), if crate::params::B_FROB6 { frob_bus_b() } else { Vec::new() }));
    v.push(("6.5".to_string(), ring_switch_b(sh)));
    for i in 0..sh.levels.len() {
        v.push((format!("6.6L{i}"), opening_level_b(sh, i)));
    }
    v
}

/// Where part `name` of shape B's schedule sits: its first byte in `BODY` (after `HDR`), its length, the trace index
/// of its first query (`q₀` and the seed are entries 0 and 1) and its number of queries.
pub fn part_position_b(sh: &Shape, name: &str) -> (usize, usize, usize, usize) {
    let (mut body, mut queries, mut pending, mut in_group) = (0, 2, 0, false);
    for (n, items) in fixed_parts_b(sh) {
        let (t, p) = tally_from(sh, &items, pending, in_group).expect("shape B's schedule");
        if n == name {
            return (body, t.body, queries, t.queries);
        }
        body += t.body;
        queries += t.queries;
        pending = p;
        for it in &items {
            match it {
                G(_) => in_group = true,
                B => in_group = false,
                _ => {}
            }
        }
    }
    panic!("no part {name} in shape B's schedule")
}

/// The item list of a final shape: shape B's for [`crate::params::PB`], else [`fixed_parts`].
pub fn parts_of(sh: &Shape) -> Vec<(String, Vec<Item>)> {
    if *sh == crate::params::PB { fixed_parts_b(sh) } else { fixed_parts(sh, true) }
}

/// H7: `hashedLen6`, the bytes of a proof's trace stream before padding (`0x54`, then per query `u64 |q| ‖ q ‖ a`):
/// `1 + 40·qS + Σ|q|` over `q₀` (7 B), the seed (`32 + |HDR|`), every chain query of [`parts_of`]'s items and every
/// opening query (a leaf's bytes, `64` per node). The sponge rows of the trace digest are `B = ⌊L/136⌋ + 1`
/// (`Shape::trace_rows` of the child's shape).
pub fn trace_len(sh: &Shape) -> usize {
    let mut pending = 0;
    let (mut qs, mut sum) = (2, 7 + 32 + sh.hdr_len());
    for (_, items) in parts_of(sh) {
        let (t, p) = tally_from(sh, &items, pending, false).expect("a schedule");
        pending = p;
        qs += t.queries;
        sum += t.chain_lengths.iter().sum::<usize>();
    }
    for l in sh.levels {
        sum += l.queries * (l.leaf_bytes + 64 * l.path());
    }
    1 + 40 * qs + sum
}

/// Counts of a list of items.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Tally {
    pub body: usize,
    pub queries: usize,
    pub nonces: usize,
    pub draws: usize,
    pub binds: usize,
    pub opening_queries: usize,
    /// `(g, |buf|)` at every ground query (v2.2.1 rule: `g ≥ 15 ⟹ |buf| ≤ 56`).
    pub ground_bufs: Vec<(u32, usize)>,
    /// Every chain query's length, in order (for the length rule).
    pub chain_lengths: Vec<usize>,
}

/// Count `items`, continuing from `pending` absorbed bytes and group state; `Err` if a further draw would have a
/// non-empty buffer or no group.
pub fn tally_from(sh: &Shape, items: &[Item], mut pending: usize, mut in_group: bool) -> Result<(Tally, usize), String> {
    let mut t = Tally::default();
    for (k, it) in items.iter().enumerate() {
        match *it {
            E(n) => {
                t.body += 16 * n;
                pending += 16 * n;
            }
            K(n) => {
                t.body += 8 * n;
                pending += 8 * n;
            }
            Cap(i) => {
                t.body += sh.levels[i].cap_bytes();
                pending += sh.levels[i].cap_bytes();
            }
            G(g) => {
                if !(1..=32).contains(&g) && !(crate::params::B_OOD2 && g == 0) {
                    return Err(format!("item {k}: G({g})"));
                }
                t.body += 8;
                t.ground_bufs.push((g, pending + 8));
                t.chain_lengths.push(32 + pending + 8);
                pending = 0;
                t.nonces += 1;
                t.queries += 1;
                t.draws += 1;
                in_group = true;
            }
            D(n) => {
                if n > 0 && (pending != 0 || !in_group) {
                    return Err(format!("item {k}: D({n}) with {pending} bytes pending or outside a group"));
                }
                t.chain_lengths.extend(std::iter::repeat_n(32, n));
                t.queries += n;
                t.draws += n;
            }
            B => {
                t.chain_lengths.push(32 + pending);
                pending = 0;
                t.queries += 1;
                t.binds += 1;
                in_group = false;
            }
            Open(i) => {
                let l = &sh.levels[i];
                t.body += l.queries * l.opening_bytes();
                t.queries += l.queries * (1 + l.path());
                t.opening_queries += l.queries * (1 + l.path());
            }
        }
    }
    Ok((t, pending))
}

/// `fsLenOK` of `P18` (and of `P17`: the same leaves): no chain query has length 64, 256 or 368 (and none exceeds `2^20`).
pub fn fs_len_ok(t: &Tally) -> bool {
    t.chain_lengths.iter().all(|l| !FORBIDDEN_CHAIN_LENGTHS.contains(l) && *l <= 1 << 20)
}

/// `fsLenOK` of any shape (FORMAT6 §3: per `Shape`): no chain query of a leaf's or a node's length.
pub fn fs_len_ok_for(sh: &Shape, t: &Tally) -> bool {
    let f = sh.forbidden_lengths();
    t.chain_lengths.iter().all(|l| !f.contains(l) && *l <= 1 << 20)
}

/// v2.2.1's cost rule (§4 "Rule for §T"): a group with `g ≥ 15` must grind on `|buf| ≤ 56` (`buf` with the
/// nonce). Returns the `(g, |buf|)` of the groups that do not (none in `P18`'s fixed parts; level 4's `G(13)` on
/// 200 bytes is below the threshold; at `P17` level 4's `G(18)` on 136 bytes, the one exception FORMAT6 v2.6 §4
/// lists). Not a soundness condition (`V` never checks it).
pub fn bind_rule_exceptions(t: &Tally) -> Vec<(u32, usize)> {
    t.ground_bufs.iter().copied().filter(|&(g, b)| g >= 15 && b > 56).collect()
}

// ------------------------------------------------------------------ skeleton executor

/// `splitmix64`.
pub fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Word `j` of leaf `p` of a skeleton tree seeded with `seed`.
fn leaf_word(seed: u64, p: usize, j: usize) -> u64 {
    mix(seed ^ mix(((p as u64) << 8) | j as u64))
}

/// The bytes of leaf `p` of a skeleton tree at level `i` (`leaf_bytes / 8` words).
pub fn skeleton_leaf(sh: &Shape, i: usize, seed: u64, p: usize, b: &mut Vec<u8>) {
    for j in 0..sh.levels[i].leaf_bytes / 8 {
        b.extend_from_slice(&leaf_word(seed, p, j).to_le_bytes());
    }
}

/// What a skeleton run did.
#[derive(Debug, Default)]
pub struct SkeletonReport {
    pub tree_s: f64,
    pub grind_candidates: u64,
}

/// Run `items` on `t` with dummy messages (functions of the chain state and a counter) and real trees over
/// skeleton leaves (seeded with the chain state when their cap is sent): every query and byte of the real schedule.
/// `extra_seed` enters every tree seed (the driver passes `σ_leaf`'s hash, so it is used as the real `STREAM` is).
pub fn run_skeleton(t: &mut Transcript, sh: &Shape, items: &[Item], extra_seed: u64) -> SkeletonReport {
    let mut rep = SkeletonReport::default();
    let mut trees: Vec<Option<(Tree6, u64)>> = (0..sh.levels.len()).map(|_| None).collect();
    let mut group: Vec<E> = Vec::new();
    let mut ctr = 0u64;
    let st_word = |t: &Transcript| crate::codec::digest_words(&t.state())[0];
    for it in items {
        match *it {
            E(n) => {
                let s = st_word(t);
                let es: Vec<E> = (0..n)
                    .map(|_| {
                        ctr += 2;
                        [mix(s ^ ctr), mix(s ^ (ctr + 1))]
                    })
                    .collect();
                t.absorb_e(&es);
            }
            K(n) => {
                let s = st_word(t);
                let ws: Vec<u64> = (0..n)
                    .map(|_| {
                        ctr += 1;
                        mix(s ^ ctr)
                    })
                    .collect();
                t.absorb_k(&ws);
            }
            Cap(i) => {
                let seed = mix(st_word(t) ^ extra_seed ^ (i as u64) << 56);
                let l = &sh.levels[i];
                let t0 = std::time::Instant::now();
                let tree = Tree6::build(t.oracle(), l.ht, l.lv, &|p, b: &mut Vec<u8>| skeleton_leaf(sh, i, seed, p, b));
                rep.tree_s += t0.elapsed().as_secs_f64();
                t.absorb_cap(tree.cap());
                trees[i] = Some((tree, seed));
            }
            G(g) => {
                group.clear();
                group.push(t.ground(g));
            }
            D(n) => group.extend(t.draws(n)),
            B => t.bind(),
            Open(i) => {
                let l = &sh.levels[i];
                let ps = merkle::positions(&group[..l.position_draws()], l.ht, l.queries);
                let (tree, seed) = trees[i].take().expect("a level is opened after its cap");
                t.open(&tree, &ps, &|p, b: &mut Vec<u8>| skeleton_leaf(sh, i, seed, p, b));
            }
        }
    }
    rep.grind_candidates = t.candidates;
    rep
}

/// `HDR` (§2, v2.2): magic, `b`, `n`, `h`, `c'`, `vk`, `accIn` (`v` points and `y`; zero unless given: §2.1).
pub fn header(sh: &Shape, b: u64, n: u64, h: &Digest, c_prev: &Digest, vk: &Digest, acc_in: Option<&[E]>) -> Vec<u8> {
    let mut v = Vec::with_capacity(sh.hdr_len());
    v.extend_from_slice(&MAGIC);
    v.extend_from_slice(&b.to_le_bytes());
    v.extend_from_slice(&n.to_le_bytes());
    v.extend_from_slice(h);
    v.extend_from_slice(c_prev);
    v.extend_from_slice(vk);
    let zero = vec![[0u64; 2]; sh.phi_vars + 1];
    let acc = acc_in.unwrap_or(&zero);
    assert_eq!(acc.len(), sh.phi_vars + 1, "accIn is v points and y");
    for &e in acc {
        crate::codec::put_e(&mut v, e);
    }
    assert_eq!(v.len(), sh.hdr_len());
    v
}

/// `53 6C 76 6D 36 00 00 01`: `"Slvm6"`, 0, 0, version 1.
pub const MAGIC: [u8; 8] = [0x53, 0x6C, 0x76, 0x6D, 0x36, 0x00, 0x00, 0x01];

/// P17F: `53 6C 76 6D 36 00 00 02`, version 2: the final step's shape (`params::P17F`). The magic is in the seed
/// `a₀ ‖ HDR`, so the two shapes' Fiat–Shamir chains are domain-separated; `b` stays `1` (node mode), and the
/// circuit `Q`'s public words are `HDR`'s with version 1's magic ([`hdr_pub`]), as `V` reads them (`hdrBytes`).
pub const MAGIC_F: [u8; 8] = [0x53, 0x6C, 0x76, 0x6D, 0x36, 0x00, 0x00, 0x02];

/// P17F: `HDR` with the magic `magic` (`MAGIC` or `MAGIC_F`).
pub fn header_magic(magic: &[u8; 8], sh: &Shape, b: u64, n: u64, h: &Digest, c_prev: &Digest, vk: &Digest, acc_in: Option<&[E]>) -> Vec<u8> {
    let mut v = header(sh, b, n, h, c_prev, vk, acc_in);
    v[..8].copy_from_slice(magic);
    v
}

/// P17F: the header bytes the circuit `Q` reads as its public words: `HDR` with version 1's magic.
pub fn hdr_pub(hdr: &[u8]) -> Vec<u8> {
    let mut v = hdr.to_vec();
    v[..8].copy_from_slice(&MAGIC);
    v
}

/// A parsed `HDR`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hdr {
    pub b: u64,
    pub n: u64,
    pub h: Digest,
    pub c_prev: Digest,
    pub vk: Digest,
    pub acc_in: Vec<E>,
}

/// `parseHdr`: magic, `b ∈ {0, 1}`, `b = 0 ⟹ c' = 0^32`; `None` otherwise (the `n` check is the caller's: `V_S`
/// rejects `n ≠ 2^log_blocks`). Returns the header and the rest (`BODY`).
pub fn parse_header<'a>(sh: &Shape, pi: &'a [u8]) -> Option<(Hdr, &'a [u8])> {
    if pi.len() < sh.hdr_len() || pi[..8] != MAGIC {
        return None;
    }
    let u = |o: usize| u64::from_le_bytes(pi[o..o + 8].try_into().unwrap());
    let (b, n) = (u(8), u(16));
    let h: Digest = pi[24..56].try_into().unwrap();
    let c_prev: Digest = pi[56..88].try_into().unwrap();
    let vk: Digest = pi[88..120].try_into().unwrap();
    if b > 1 || (b == 0 && c_prev != [0; 32]) {
        return None;
    }
    let acc_in = (0..=sh.phi_vars).map(|k| crate::codec::get_e(&pi[120 + 16 * k..])).collect();
    Some((Hdr { b, n, h, c_prev, vk, acc_in }, &pi[sh.hdr_len()..]))
}

/// `hdrOk vk c x` (§2, v2.2): `x.vk = vk` and the statement check: `L = leafStmt h n`; `b = 0`: `c = L`;
/// `b = 1`: `c = nodeStmt c' L` (`leafStmt h n = Keccak-256(0x4C ‖ h ‖ u64 n)`, `nodeStmt = Keccak-256(0x4E ‖ c' ‖ L)`).
pub fn hdr_ok(vk: &Digest, c: &Digest, x: &Hdr) -> bool {
    x.vk == *vk && hdr_statement(x) == *c
}

/// The statement a header proves.
pub fn hdr_statement(x: &Hdr) -> Digest {
    let l = keccak256::hash(&[&[0x4Cu8][..], &x.h, &x.n.to_le_bytes()].concat());
    if x.b == 0 { l } else { keccak256::hash(&[&[0x4Eu8][..], &x.c_prev, &l].concat()) }
}

/// L7 (ShortFront regeneration, ported from L6): the logical CompactB front of shape B word by word: `None` for a data
/// word (`HDR`, scalars, words, caps; always 8 bytes on the wire) and `Some(n)` for a nonce word of a `G(g)` group.
/// The openings (`Open`) are the payload's, not the front's.
pub fn front_words_b(sh: &Shape) -> Vec<Option<FrontNonce>> {
    let mut w = vec![None; sh.hdr_len() / 8];
    for (name, items) in fixed_parts_b(sh) {
        let opening = name.starts_with("6.6L");
        for (k, it) in items.iter().enumerate() {
            match *it {
                E(n) => w.extend(std::iter::repeat_n(None, 2 * n)),
                K(n) => w.extend(std::iter::repeat_n(None, n)),
                Cap(i) => w.extend(std::iter::repeat_n(None, sh.levels[i].cap_bytes() / 8)),
                G(g) => {
                    let prev_b = k > 0 && items[k - 1] == B;
                    let query = opening && k > 0 && matches!(items[k - 1], E(n) if n == 1 || n == sh.final_coeffs)
                        || opening && prev_b && k > 1 && items[k - 2] == E(sh.final_coeffs)
                        // B_OOD2: the query group after a level's two OOD answers (`D, E(2), G`; a tail round's
                        // `E(2)` follows a `G` or the openings)
                        || crate::params::B_OOD2 && opening && k > 1 && items[k - 1] == E(2) && matches!(items[k - 2], D(_));
                    let ood = opening && prev_b && !query;
                    let first_fold = opening && k == 1;
                    // the part's last ground group (the mini-bus's closing `G(3), D(1)`)
                    let last = !items[k + 1..].iter().any(|x| matches!(x, G(_)));
                    let idx = items[..k].iter().filter(|x| matches!(x, G(_))).count();
                    w.push(Some(FrontNonce { part: name.clone(), g, query, ood, first_fold, last, idx }));
                }
                D(_) | B | Open(_) => {}
            }
        }
    }
    w
}

/// L7: a nonce word of the logical front ([`front_words_b`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrontNonce {
    pub part: String,
    pub g: u32,
    /// §6.6's query grind (the step-16 adaptive PoW).
    pub query: bool,
    /// §6.6's OOD grind of the next level (after the bind `B`).
    pub ood: bool,
    /// §6.6's first fold round's grind.
    pub first_fold: bool,
    /// the part's last ground group.
    pub last: bool,
    /// the group's index among its part's ground groups.
    pub idx: usize,
}

/// L7: the run-length `(count, width)` table of the short front from [`front_words_b`] and a nonce width rule: data
/// words 8 bytes, a nonce `width(n)` bytes.
pub fn short_front_widths_b(sh: &Shape, width: impl Fn(&FrontNonce) -> usize) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::new();
    for w in front_words_b(sh) {
        let b = match &w {
            None => 8,
            Some(n) => width(n),
        };
        match out.last_mut() {
            Some((c, x)) if *x == b => *c += 1,
            _ => out.push((1, b)),
        }
    }
    out
}
