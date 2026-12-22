//! `docs/lvm6/wp/PARAM/params6.json` (frozen 2026-11-22) and FORMAT6's `Shape` as constants: the prover reads
//! every WHIR parameter from here, never from leanVM's `f64` search (FORMAT6 §9, P1 §5). `tests::matches_json`
//! checks these literals against the JSON file when it is present.

/// One WHIR level (FORMAT6 §5 table, `params6.json` `levels[i]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Level {
    /// `log2` of the positions (= leaves): `log_msg_cols + log_inv_rate`.
    pub ht: u32,
    /// `log2` of the cap.
    pub lv: u32,
    /// Bytes of one leaf: 368 at level 0 (46 `K` words), 256 at levels 1–4 (16 `E` values).
    pub leaf_bytes: usize,
    /// Openings `t`.
    pub queries: usize,
    /// Fold rounds `ℓ` (initial fold at level 0).
    pub fold: usize,
    pub log_msg_cols: u32,
    pub log_inv_rate: u32,
    pub agreement_end: u64,
    pub grind_fold: u32,
    pub grind_ood: u32,
    pub grind_query: u32,
}

impl Level {
    /// Path queries of one opening: `ht − lv` node queries.
    pub const fn path(&self) -> usize {
        (self.ht - self.lv) as usize
    }
    /// Positions one draw gives: `⌊128/ht⌋`.
    pub const fn per_draw(&self) -> usize {
        128 / self.ht as usize
    }
    /// Draws for the positions: `⌈t / ⌊128/ht⌋⌉`.
    pub const fn position_draws(&self) -> usize {
        self.queries.div_ceil(self.per_draw())
    }
    /// Bytes of one opening in `BODY`: the leaf and `ht − lv` siblings.
    pub const fn opening_bytes(&self) -> usize {
        self.leaf_bytes + 32 * self.path()
    }
    /// Cap bytes `32·2^lv`.
    pub const fn cap_bytes(&self) -> usize {
        32 << self.lv
    }
}

/// FORMAT6's `Shape` (the constants V_S, R1 and the prover share). Sub-schedules of §T are not frozen: their
/// counts are not here (see `schedule.rs`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    /// `log2 N★` (blocks of a leaf): 18 (`P18`), 17 (`P17`).
    pub log_blocks: u32,
    /// Stack variables `M`: 25 (`P18`), 24 (`P17`).
    pub stack_log: u32,
    /// Tree batch `κ` and sponge batch `κ_s`.
    pub kappa: u32,
    pub kappa_s: u32,
    /// Occupied stack lanes (slots): 46.
    pub lanes: usize,
    /// `v = phiVars` of the accumulator point in `HDR` (≤ 56). NOT FROZEN (§T, CD): provisional value.
    pub phi_vars: usize,
    /// The WHIR levels (FORMAT6 v2.2: generic in their number; `P18` has 5, refv's `T15` 3).
    pub levels: &'static [Level],
    /// `λ₀` batch grind (§6.5).
    pub grind_batch: u32,
    /// Final polynomial coefficients sent at level 4 (`2^3 + 4`).
    pub final_coeffs: usize,
    /// Tail sumcheck rounds after `OPEN(4)` and their grind.
    pub tail_rounds: usize,
    pub grind_tail: u32,
    /// `J₀`: `V_S` rejects more stacked claims.
    pub j0: usize,
    /// `qV` of `claim.json`.
    pub qv: usize,
    /// R9 (FORMAT6 v2.6): §6.4a's relayout rounds (`C_rec`'s window is `2^relayout` words: one stack slot).
    pub relayout: usize,
    /// R9: §6.3's `B = ⌊L/136⌋ + 1`, the sponge rows of the child's trace digest (`L = hashedLen6 (planOf sh)`).
    pub trace_rows: usize,
    /// R9: §7's `qS` and `|π|` (literals; `kat.rs` checks them against the schedule).
    pub qs: usize,
    pub pi_len: usize,
}

const fn level(
    ht: u32,
    lv: u32,
    leaf_bytes: usize,
    queries: usize,
    fold: usize,
    log_msg_cols: u32,
    log_inv_rate: u32,
    agreement_end: u64,
    grind_query: u32,
) -> Level {
    Level { ht, lv, leaf_bytes, queries, fold, log_msg_cols, log_inv_rate, agreement_end, grind_fold: 10, grind_ood: 18, grind_query }
}

const P18_LEVELS: [Level; 5] = [
    level(21, 7, 368, 110, 6, 19, 2, 1_053_300, 19),
    level(20, 6, 256, 45, 4, 15, 5, 188_173, 17),
    level(19, 5, 256, 28, 4, 11, 8, 34_227, 18),
    level(18, 5, 256, 21, 4, 7, 11, 6_525, 17),
    level(17, 5, 256, 18, 4, 3, 14, 1_548, 13),
];

/// `P18`, the season-6 shape before the port (rate ¼, `M = 25`).
pub const P18: Shape = Shape {
    log_blocks: 18,
    stack_log: 25,
    kappa: 19,
    kappa_s: 13,
    lanes: 46,
    phi_vars: PHI_VARS_PROVISIONAL,
    levels: &P18_LEVELS,
    grind_batch: 17,
    final_coeffs: 12,
    tail_rounds: 3,
    grind_tail: 2,
    j0: 1024,
    qv: 16384,
    relayout: 19,
    trace_rows: 4002,
    qs: 4349,
    pi_len: 238_152,
};

/// R9 (P17-freeze §1.1, FORMAT6 v2.6): the levels of `P17` (`M = 24`, `n = 2^17`). Queries, caps and folds as `P18`;
/// heights one lower; level 4's query grind 18 (no bind, v2.6 §4).
const P17_LEVELS: [Level; 5] = [
    level(20, 7, 368, 110, 6, 18, 2, 526_656, 19),
    level(19, 6, 256, 45, 4, 14, 5, 94_049, 17),
    level(18, 5, 256, 28, 4, 10, 8, 17_103, 18),
    level(17, 5, 256, 21, 4, 6, 11, 3_282, 17),
    level(16, 5, 256, 18, 4, 2, 14, 933, 18),
];

/// R9: `P17`, the shape at `n = 2^17` blocks a step (P17-freeze §1.1): `κ = 18`, `M = 24`, `tail = 2`,
/// `finalLen = 8`, 18 relayout rounds, `B = 3,816`; `qS = 4,106`, `|π| = 230,424`.
pub const P17: Shape = Shape {
    log_blocks: 17,
    stack_log: 24,
    kappa: 18,
    kappa_s: 13,
    lanes: 46,
    phi_vars: PHI_VARS_PROVISIONAL,
    levels: &P17_LEVELS,
    grind_batch: 17,
    final_coeffs: 8,
    tail_rounds: 2,
    grind_tail: 2,
    j0: 1024,
    qv: 16384,
    relayout: 18,
    trace_rows: 3816,
    qs: 4106,
    pi_len: 230_424,
};

/// P17F: one WHIR level of a final-step shape (its own fold, OOD and query grinds).
#[allow(clippy::too_many_arguments)]
const fn level_f(
    ht: u32,
    lv: u32,
    leaf_bytes: usize,
    queries: usize,
    fold: usize,
    log_msg_cols: u32,
    log_inv_rate: u32,
    agreement_end: u64,
    grind_fold: u32,
    grind_ood: u32,
    grind_query: u32,
) -> Level {
    Level { ht, lv, leaf_bytes, queries, fold, log_msg_cols, log_inv_rate, agreement_end, grind_fold, grind_ood, grind_query }
}

/// Four P17S commitments for steps 1–15 and the extra step-16 leaf.
/// Level 1 carries 32 extension-field values per row. The later rows carry 16.
const P17S_LEVELS: [Level; 4] = [
    level_f(20, 7, 368, 114, 6, 18, 2, 529_622, 10, 15, 16),
    level_f(16, 6, 512, 78, 5, 13, 3, 23_935, 10, 14, 15),
    level_f(15, 6, 256, 40, 4, 9, 6, 4_513, 10, 14, 14),
    level_f(13, 5, 256, 31, 4, 5, 8, 624, 10, 14, 13),
];

pub const P17S: Shape = Shape {
    levels: &P17S_LEVELS,
    grind_batch: if S_J0 { 12 } else { 17 },
    j0: if S_J0 { P17S_J0 } else { 1024 },
    trace_rows: P17S_TRACE_ROWS,
    qs: 4_176,
    final_coeffs: 36,
    tail_rounds: 5,
    pi_len: 262_920,
    ..P17
};
/// The child transcript has 555,152 bytes before padding.
const P17S_TRACE_ROWS: usize = 4_083;

/// The deployed batch has 53 claims and a first list bound of 49.
/// (53 + 3) * 49 = 2744 satisfies the 12-bit batch test.
pub const S_J0: bool = match env_usize(option_env!("LVM6_S_J0"), 1) {
    0 => false,
    1 => true,
    _ => panic!("LVM6_S_J0: 0 or 1"),
};
/// `J₀` of `P17S` under [`S_J0`].
pub const P17S_J0: usize = 53;

/// P17F (dev alternative, superseded by [`P17G`]): `P17` with the level-0 rate `1/16` (heights 22…18), five levels, so that its read
/// widths are `P17`'s item for item; caps `2^[6,5,5,6,5]` (level 3's and 4's caps are `P17`'s at the same
/// `(height, row width)`, the scheme's cap rule `capOfL`); queries `[53, 31, 22, 17, 15]`; fold grind 12, OOD grinds
/// `[19, 20, 20, 20, 19]`, query grinds `[23, 21, 20, 21, 22]`; batch grind 18 (`ℓ₀ = 166`). `p17f-work/model`
/// (`p17f4.json`): every ledger row passes the transcribed `Lvm6Params17` checks; `|π| = 176,840`, `qS = 3,273`.
const P17F_LEVELS: [Level; 5] = [
    level_f(22, 6, 368, 53, 6, 18, 4, 1_058_082, 12, 19, 23),
    level_f(21, 5, 256, 31, 4, 14, 7, 188_492, 12, 20, 21),
    level_f(20, 5, 256, 22, 4, 10, 10, 34_253, 12, 20, 20),
    level_f(19, 6, 256, 17, 4, 6, 13, 6_567, 12, 20, 21),
    level_f(18, 5, 256, 15, 4, 2, 16, 1_866, 12, 19, 22),
];

/// P17F (dev alternative): a final step's shape (`HDR` magic [`crate::schedule::MAGIC_F`], `b = 1`); every part before
/// the opening is `P17`'s, so the same layout, circuit `Q` and sub-schedules serve both.
pub const P17F: Shape = Shape { levels: &P17F_LEVELS, grind_batch: 18, qs: 3273, pi_len: 176_840, ..P17 };

/// P17G (the shipped final-step shape; lead decision 2026-11-26, LEAN's CONTRACT CHANGE REQUEST, Lean commit 611317c):
/// `P17F` with `P17`'s grinds where the WHIR layer freezes them, fold grind 10 and OOD grind 18 at every level, so that
/// `Whir.RowsOK` holds as is (`lean/Lvm6Params17G.lean`, `rowsOK_P17G`). Heights 22…18, caps `2^[6,5,5,6,5]`, read
/// widths and magic as `P17F`; queries `[54, 31, 22, 18, 15]`, query grinds `[22, 22, 21, 18, 22]`, batch grind 18
/// (`ℓ₀ = 136`); agreement ends from `p17f-work/lean-model/p17g.json`. `|π| = 178,392`, `qS = 3,304`.
const P17G_LEVELS: [Level; 5] = [
    level_f(22, 6, 368, 54, 6, 18, 4, 1_060_198, 10, 18, 22),
    level_f(21, 5, 256, 31, 4, 14, 7, 191_450, 10, 18, 22),
    level_f(20, 5, 256, 22, 4, 10, 10, 35_745, 10, 18, 21),
    level_f(19, 6, 256, 18, 4, 6, 13, 7_261, 10, 18, 18),
    level_f(18, 5, 256, 15, 4, 2, 16, 1_908, 10, 18, 22),
];
pub const P17G: Shape = Shape { levels: &P17G_LEVELS, grind_batch: 18, qs: 3304, pi_len: 178_392, ..P17 };

/// H3 (P17H, the shipped final-step shape): `P17G` without its level 4. Levels 0–3 are `P17G`'s (heights 22…19, caps
/// `2^[6,5,5,6]`, queries `[54,31,22,18]`, fold grind 10, OOD grind 18, query grinds `[22,22,21,18]`, batch 18); level 3
/// is the final level: its residual polynomial (6 variables) is sent in the clear, `2^6 + 4 = 68` coefficients, then
/// 6 tail rounds. Level 3's query row now has no next list (`ℓ' = 0`): 18 queries at grind 18 still pass.
/// `h3-work/model/price_h3.py`: every ledger row passes the transcribed checks; `|π| = 168,024`, `qS = 3,079`.
/// Read widths: `P17`'s up to level 3's fold rounds, then the final level's own (the union scheme's read rule needs the
/// statement-dependent `rw`).
const P17H_LEVELS: [Level; 4] = [P17G_LEVELS[0], P17G_LEVELS[1], P17G_LEVELS[2], P17G_LEVELS[3]];
pub const P17H: Shape =
    Shape { levels: &P17H_LEVELS, grind_batch: 18, final_coeffs: 68, tail_rounds: 6, qs: 3079, pi_len: 168_024, ..P17 };

/// Offsets into the committed row, before packing. Stack lane 29 is the unused
/// sponge range [232,240) in units of 2^14 words. The leaf stores slots 49 down to 0.
pub const PB_ZERO_OFFSET: usize = (50 - 1 - 29) * 8;

/// Shape B (`EV544-C5-232221`, `60L` = `480 B` raw L0, `zpB = 4`, `NO B_ONEFOLD` -> `no-fold` `3 x phiFast6`):
/// pure-node final proof over `EV-KING-544` (`d1341e7`) `Q`, `M = 22`, `60` occupied `2^16`-word lanes
/// (`480 B` L0 row, 4 zero lanes), `κ_s = 13` unpacked `D = 3, S = 8` multi-segment sponge,
/// zero Hotwire, zero mini-bus, zero SpongeTranspose, 1 ring-switch map (`ringPartB`), `no-fold` (`3 x phiFast6`),
/// 3-level WHIR over `Subfield32` with 224-bit bipartite-parity Merkle (`fold = [6, 4, 4]`, `R = [7, 10, 13]`,
/// `ht = [23, 22, 22]` (C352: level 2 at `R = 14`), `lv = [0, 0, 0]`, `q = [30, 21, 16]`, `tail = 8`, `final_coeffs = 260`, `J₀ = 7`, `trace_rows = 3,043`).
/// Certified against `wt-final-ev544-c5-232221` (`Lvm6FormatP17B.lean`, `Lvm6Params17BS.lean`, `BipartiteMerkle.lean`).
const PB_LEVELS: [Level; 3] = [
    level_f(23, 0, 344, 30, 6, 16, 7, 745_553, 12, 0, 24),
    level_f(22, 0, 256, 21, 4, 12, 10, 133_114, 12, 0, 24),
    level_f(22, 0, 256, 16, 4, 8, 14, 35_000, 12, 0, 18),
];
pub const PB: Shape = Shape {
    stack_log: 22,
    kappa_s: 13,
    lanes: 43,
    levels: &PB_LEVELS,
    grind_batch: 13,
    final_coeffs: 260,
    tail_rounds: 0,
    grind_tail: 2,
    j0: PB_CLAIMS,
    relayout: 0,
    // shape B's children are P17_EVERY proofs (`fs6::kat`): their trace stream rows
    trace_rows: P17_EVERY.trace_rows,
    qs: 1_961 - WIRE21_DELTA.1 - FROB6_DELTA.1 - RIDE7_DELTA.1 + ACC8_DELTA.1 + 17 - C330_DELTA.1 - C352_DELTA.1,
    pi_len: 83784 - WIRE21_DELTA.0 - FROB6_DELTA.0 - RIDE7_DELTA.0 - ACC8_DELTA.0 + 800 - C330_DELTA.0 - C352_DELTA.0 - Q20_DELTA.0,
    ..P17_EVERY
};
/// RF6 ([`B_FROB6`]): what the Frobenius bus removes from shape B, as `(BODY bytes, queries)`: the sponge core's
/// `E(63)` (1,008 B), fifteen of the sixteen plane scalars (240 B) and the ring map's 16 draws, less the bus itself
/// (`schedule::frob_bus_b`: six scalars and seven one-bit groups, 152 B and 7 queries) and §6.5's bind.
/// C330: tree 1 opens 21 positions, not 22: one leaf query and 22 node queries fewer, and one raw opening of
/// `256 + 22·32 = 960` bytes fewer (Lean `P17B.qS = 1902`, `P17B.piLen = 80424`).
pub const C330_DELTA: (usize, usize) = (960, 23);
/// C352: tree 2 at rate `2^-14` (height 22) opens 16 positions, not 17 at height 21: `17·(1 + 21) − 16·(1 + 22) = 6`
/// opening queries fewer, one continuation draw more (16 openings at 5 a draw take 4 draws, 17 at 6 took 3): `5` queries,
/// and `17·(256 + 21·32) − 16·(256 + 22·32) = 416` raw bytes fewer (Lean `P17B.qS = 1897`, `P17B.piLen = 80008`).
pub const C352_DELTA: (usize, usize) = (416, 5);
pub const FROB6_DELTA: (usize, usize) = if B_FROB6 { (1_008 + 240 - 152, 16 + 1 - 7) } else { (0, 0) };
/// RF7 ([`B_RIDE7`]): what riding removes from shape B, as `(BODY bytes, queries)`. §6.4a keeps `v_W` alone (1,904 B
/// and 64 queries become 16 B and none); §6.3's core grows from 3,840 B and 86 queries to 4,016 B and 96 (`τ'`, `μ`,
/// `A, B, C`, `γ`, `ρ_w`, `ρ₂`, `ρ₃`, two fifth column values, `w_fin`; four `(z, y)` rounds of layer 1 and none
/// else change size).
pub const RIDE7_DELTA: (usize, usize) = if B_RIDE7 { (1_904 - 16 - (4_016 - 3_840), 64 - (96 - 86)) } else { (0, 0) };
/// RF8 ([`B_ACC8`]): `(BODY bytes removed, queries ADDED)`. `p_B` (`E(43)`) becomes `y_B` (`E(1)`): 672 B less; §6.3's
/// core grows from 4,016 B and 96 queries to 4,416 B and 110 (19 scalars: layer 0's `b₀`, eight node values, four
/// layer ends of two, two third values of the cubic slot rounds; 12 one- and two-bit groups: `λ`, `ρ_Φ`, `ρ₁`, the
/// node point's group, `σ_A`, `ρ'_A`, `σ_B`, `ρ'_B`, `σ_C`, `ρ'_C`, `σ_D`, `ρ'_D`; the node point's two further draws).
pub const ACC8_DELTA: (usize, usize) = if B_ACC8 { (42 * 16 - (4_416 - 4_016), 110 - 96) } else { (0, 0) };
/// Q20 (Lean `Lvm6FormatP17B`, `WeightedFamily`; `schedule::sponge_core_acc8_b`): the four-checkpoint core's 20
/// position rounds that carried the zerocheck or the product tree send two field elements instead of three, as
/// `(BODY bytes, queries)`: 320 B, no query (`piLen` 81,384 → 81,064, logical front 12,088 → 11,768).
pub const Q20_DELTA: (usize, usize) = if B_ACC8 { (20 * 16, 0) } else { (0, 0) };
/// `t_y := t_x` (`schedule::typed_phases_b`): what §6.4a no longer carries, as `(BODY bytes, queries)`: one wiring
/// round `R(2,2)` (40 B, 1 query), the matrix values `E(4)` (64 B) and `κ`'s two groups (16 B, 2 queries).
pub const WIRE21_DELTA: (usize, usize) = (40 + 64 + 16, 3);

/// A build-time variable as a number (`default` if unset).
const fn env_usize(v: Option<&str>, default: usize) -> usize {
    match v {
        None => default,
        Some(s) => {
            let b = s.as_bytes();
            assert!(!b.is_empty(), "an empty number");
            let (mut i, mut n) = (0, 0);
            while i < b.len() {
                assert!(b[i].is_ascii_digit(), "a decimal number");
                n = 10 * n + (b[i] - b'0') as usize;
                i += 1;
            }
            n
        }
    }
}

/// CONV-CROWN-24 Shape B disables Hotwire (`subTB.bus = []`).
pub const B_HOTWIRE: bool = false;
pub const B_LABEL228: bool = true;
/// Step 16 (`Shape B`, `version == 3`) uses 224-bit bipartite-parity Merkle (`BipartiteMerkle.lean`):
/// `trimDigest224` clears bytes `24..27`, aligned 28-byte wire siblings, parity-tagged internal hashes,
/// and `[0x00]`-tagged leaves. Steps 1–15 (`P17_EVERY`) keep legacy `B_LABEL228` untouched.
pub const B_LABEL224: bool = true;
pub const B_DRAWS: bool = true;
pub const B_C2: bool = true;
pub const B_SLACK: bool = true;
pub const B_J0: bool = true;
/// EV544-C5-232221 stacked claims (`Lvm6VTwBProg.claimOfBH`): 2 OOD + sponge ring + cOutB + cTiedB + cLinkB + typed region = 7.
/// `xy9` (Lean `Lvm6KMultiHeadB`, `Lvm6KMultiLayerB`, `Lvm6PhBSp.cOutB`): the sponge core's start group draws
/// `r_seg ‖ r_x ‖ r_y` (`G(4), D(8)`), one scalar `c_tot` stands for the middle states' and the output's weighted sum
/// (one stack claim, `J₀ = 7`), and each layer ends on nine row-local `(z, y)` rounds and a five-column tail
/// (`E(4), G(3)`); `keccak_gkr::unpacked::UnpackedMode::SHAPE_B.xy9` must agree.
pub const B_XY9: bool = true;
/// RF6: 2 OOD + the Frobenius bundle (sponge input states and bit planes, one claim) + `c_tot` + link + typed region = 6.
/// RF8: and the product tree's leaf claim on the 172 committed accumulator cells = 7.
pub const PB_CLAIMS: usize = if B_ACC8 { 6 } else if B_FROB6 { 6 } else { 7 };
pub const PB_LIST0: usize = 944;
pub const PB_J0: usize = PB_CLAIMS;
pub const PB_J0_BATCH_GRIND: u32 = 13;
pub const B_OOD2: bool = true;
pub const B_OOD2_L0M: usize = 0;
pub const B_OOD2_L0: bool = true;
pub const fn pb_ood_samples(i: usize) -> usize {
    if (i == 0 && B_OOD2_L0) || (i > 0 && B_OOD2) { 2 } else { 1 }
}
pub const PB_OOD2_L0_GRIND: u32 = 0;
pub const B_FRAC: bool = true;
pub const B_FOLDG: bool = true;
pub const PB_SLACK_LADDER: bool = true;
/// B_FRAC: the thresholds of shape B's WHIR groups (`ood[i]` unused at a two-sample level: grind 0).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PbPow {
    pub fold: [u64; 3],
    pub ood: [u64; 3],
    pub query: [u64; 3],
    pub batch: u64,
}
/// Certified `wt-final-ev544-c5-232221` (`ht = [23, 22, 21]`, `R = [7, 10, 13]`, `q = [31, 22, 17]`,
/// full `2047/2048` interactive slack for 224-bit bipartite Merkle) fractional PoW thresholds.
pub const PB_POW: PbPow = PbPow {
    fold: [5706722233742883, 5701365485713713, 5694238778856570],
    ood: [0; 3],
    // C370 (scaraven's mean charging): the query row at `A_end`, multiplier 1 (Lean `Params17BS.queryT`)
    query: [1835111359556, 1567002504826, 96920246394096],
    // RF6: six claims and no ring map: the row is `(J₀ − 1)·ℓ₀ = 5·944` (Lean `Params17BS.batchT`; was `8·944`,
    // 2,440,244,925,211,873)
    // RF8: seven claims: `(J₀ − 1)·ℓ₀ = 6·944`, `⌊2046·2^64 / (2048·6·944)⌋`
    batch: if B_ACC8 { 3_217_084_055_851_169 } else if B_FROB6 { 3_860_500_867_021_403 } else { 2_412_813_041_888_377 },
};
const _: () = assert!(
    crate::codec::t_ceil_bits(PB_POW.fold[0]) == PB_LEVELS[0].grind_fold
        && crate::codec::t_ceil_bits(PB_POW.fold[1]) == PB_LEVELS[1].grind_fold
        && crate::codec::t_ceil_bits(PB_POW.fold[2]) == PB_LEVELS[2].grind_fold
        && crate::codec::t_ceil_bits(PB_POW.query[0]) == PB_LEVELS[0].grind_query
        && crate::codec::t_ceil_bits(PB_POW.query[1]) == PB_LEVELS[1].grind_query
        && crate::codec::t_ceil_bits(PB_POW.query[2]) == PB_LEVELS[2].grind_query
        && crate::codec::t_ceil_bits(PB_POW.batch) == PB.grind_batch
);
pub const PB_SLACK_LISTS: [usize; 3] = [944, 1_029, 869];
pub const PB_SLACK_CAP: usize = 53_172;
/// B_FRAC: the group kinds with a threshold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PbGroup {
    Fold(usize),
    Ood(usize),
    Query(usize),
    Batch,
}
/// B_FRAC: the threshold of a shape-B group, `None` without B_FRAC (or at a grind-0 OOD group): `2^(64−g)` applies.
pub const fn pb_t(k: PbGroup) -> Option<u64> {
    let i = match k {
        PbGroup::Fold(i) | PbGroup::Ood(i) | PbGroup::Query(i) => i,
        PbGroup::Batch => 0,
    };
    if !B_FRAC || i >= 3 {
        return None;
    }
    match k {
        PbGroup::Fold(i) => Some(PB_POW.fold[i]),
        PbGroup::Ood(i) => if pb_ood_samples(i) == 2 { None } else { Some(PB_POW.ood[i]) },
        PbGroup::Query(i) => Some(PB_POW.query[i]),
        PbGroup::Batch => Some(PB_POW.batch),
    }
}
pub const B_DIET: bool = false;
pub const B_WIRE_DIET: bool = true;
/// C12: the lookup's row variables (`2·2^11` read rows: each copy's 1,152 rows of 40 read tables, aligned), index
/// variables (`2·2^11` entries: each copy's 101 seed blocks of 16 stream cells), chunks and chunk width.
pub const HOT_M: usize = 12;
pub const HOT_W: usize = 12;
pub const HOT_D: usize = 4;
pub const HOT_CHUNK: usize = 3;
/// C12: the bits of a pointer word that hold chunks (`HOT_D` one-hot blocks of `2^HOT_CHUNK` bits); the others are 0.
pub const HOT_BITS: usize = HOT_D << HOT_CHUNK;
const _: () = assert!(HOT_D * HOT_CHUNK == HOT_W && HOT_BITS <= 64);
/// C12: the lookup's grinds: the link group `(τ ∈ E^m, γ, γ₂)` `c = m + 1`; the fresh one-hot coefficients
/// `α₀ … α₃` `c = 1`; a row round (`eq·Π₄` chunks) degree 5.
pub const G_HOT_LINK: u32 = grind_for(HOT_M as u128 + 1);
pub const G_HOT_ALPHA: u32 = grind_for(1);
pub const G_HOT_ROW: u32 = grind_for(HOT_D as u128 + 1);
const _: () = assert!(G_HOT_LINK == 4 && G_HOT_ALPHA == 1 && G_HOT_ROW == 3);

/// C12: `(body, queries)` of the mini-bus at walk depth `mu` (`schedule::mini_bus_at`).
pub const fn mini_bus_counts(mu: usize) -> (usize, usize) {
    let (mut body, mut q) = (8 + 32, 5);
    let first = if mu % 2 == 1 {
        body += 8 + 96 + 8;
        q += 2;
        1
    } else {
        0
    };
    let steps = (mu - first) / 2;
    let mut j = 0;
    while j < steps {
        let r = first + 2 * j;
        body += 8 + r * 72 + 3 * 64 + 8;
        q += 1 + r + 2;
        j += 1;
    }
    (body, q)
}

/// C12: `(body, queries)` the Hotwire lookup adds to shape B: in §6.4a the link group `G(4), D(13)`, the read sum
/// `E(1)`, the batching coefficient `D(1)` beside `γ`, the seeds' value `E(1)`; the row side `G(1), D(3)`, `HOT_M`
/// rounds `R(4, 3)`, seven slices per chunk `E(28)`.
pub const fn hot_counts() -> (usize, usize) {
    let typed = (8 + 16 + 16, 14 + 1);
    let rows = (8 + HOT_M * (16 * HOT_D + 8) + 16 * (HOT_BITS - HOT_D), HOT_D + HOT_M);
    (typed.0 + rows.0, typed.1 + rows.1)
}

/// C12: `(added body, added queries, removed body, removed queries)` of [`B_HOTWIRE`] (all zero without it).
pub const HOT_DELTA: (usize, usize, usize, usize) = if B_HOTWIRE {
    let h = hot_counts();
    let m = mini_bus_counts(13);
    (h.0, h.1, m.0, m.1)
} else {
    (0, 0, 0, 0)
};
const _: () = assert!(mini_bus_counts(13).0 == 3992 && mini_bus_counts(12).0 == 3448 && hot_counts().0 == 1360);
/// L7: shape B's `qS` and raw `|π|` moves from d1fe85b6's (2,258, 105,264) by H+ (to 2,228, 102,696).
pub const B_ONEFOLD: bool = match env_usize(option_env!("LVM6_B_ONEFOLD"), 1) {
    0 => false,
    1 => true,
    _ => panic!("LVM6_B_ONEFOLD: 0 or 1"),
};
const _: () = assert!(!(B_ONEFOLD && B_DIET), "the dev diet derives h₂'s scalars; it is not ported to one-fold");
pub const FOLD_DELTA: (isize, isize) = if B_ONEFOLD { (-712, -1) } else { (0, 0) };
/// `top3`: the verifier derives `h₁`'s three leading coefficients from `Q`'s constants (`Σ c`, `Σ c·bit_i`,
/// `Σ c·bit_i·bit_j`; Lean `Lvm6PhiTop3`), so fold 1 sends `E(41)`, not `E(44)` (`-48` bytes).
/// `25x24x24-TIGHT-b228` uses `no-fold` (`B_NOFOLD = true`, `B_ONEFOLD = true`, `B_TOP3 = true`, `B_ABC2 = true`;
/// `3 × phiFast6` in `V₁₆`, `-705 B` free).
pub const B_TOP3: bool = match env_usize(option_env!("LVM6_B_TOP3"), 1) {
    0 => false,
    1 => true,
    _ => panic!("LVM6_B_TOP3: 0 or 1"),
};
const _: () = assert!(!B_TOP3 || B_ONEFOLD, "top3 is priced on one-fold");
pub const TOP3_DELTA: isize = if B_TOP3 { -48 } else { 0 };
/// `no-fold`: shape B's accumulator drops its last line fold (`h₁`, `t₁`).
/// `25x24x24-TIGHT-b228` uses `no-fold` (`3 × phiFast6` in `V₁₆`, `~49.5 ms << 64 ms`).
pub const B_NOFOLD: bool = match env_usize(option_env!("LVM6_B_NOFOLD"), 1) {
    0 => false,
    1 => true,
    _ => panic!("LVM6_B_NOFOLD: 0 or 1"),
};
const _: () = assert!(!B_NOFOLD || (B_TOP3 && B_ONEFOLD), "no-fold is priced on top3");
pub const NOFOLD_DELTA: (isize, isize) = if B_NOFOLD { (-664, -1) } else { (0, 0) };
/// `abc2`: the verifier derives the zerocheck's `abc₂ = fin + abc₀·abc₁` (its check, in characteristic 2), so §6.4a
/// sends `E(2)`, not `E(3)` (`-16` bytes). Dev: `LVM6_B_ABC2=0`.
pub const B_ABC2: bool = match env_usize(option_env!("LVM6_B_ABC2"), 1) {
    0 => false,
    1 => true,
    _ => panic!("LVM6_B_ABC2: 0 or 1"),
};
const _: () = assert!(!B_ABC2 || !B_DIET, "the dev diet derives abc₂ itself");
pub const ABC2_DELTA: isize = if B_ABC2 { -16 } else { 0 };
/// `cout`: the verifier derives the sponge core's middle value `c_out = value·w₀⁻¹` (shape B's unpacked core,
/// `keccak_gkr::unpacked::DERIVE_C_OUT`, which must agree), so §6.3 sends one `E(1)` fewer (`-16` bytes).
pub const B_COUT: bool = true;
pub const COUT_DELTA: isize = if B_COUT { -16 } else { 0 };
/// `link-in`: the verifier derives the §6.3 link's `in = (fin + shift·Y)·eq⁻¹ + M + sel·X` (shape B only), so the link
/// sends `E(3)` (`Y, M, X`), not `E(4)` (`-16` bytes); the check itself stays.
pub const B_LINKIN: bool = true;
pub const LINKIN_DELTA: isize = if B_LINKIN { -16 } else { 0 };
/// `layer-t0`: the verifier derives each §6.3 core layer's `t₀ = value·at_local⁻¹ + (1 + t₁)·t₂` (shape B's three
/// unpacked layers, `keccak_gkr::unpacked::DERIVE_T0`, which must agree), so a layer sends `E(2)` (`-48` bytes).
pub const B_T0: bool = true;
pub const T0_DELTA: isize = if B_T0 { -48 } else { 0 };
/// EV544-C5 Shape B (`60L` = `480 B` raw L0 leaf) disables SpongeTranspose (`B_SWAP = false`).
/// `PB_L0_OMIT` / `PB_L0_WIRE` track `sub32_l0::{PB_L0_ZERO_MASK, PB_L0_SUB32_MASK}`.
pub const B_SWAP: bool = false;
pub const PB_L0_WORDS: usize = 43;
pub const PB_L0_OMIT: usize = crate::sub32_l0::PB_L0_OMIT_SUB32;
pub const PB_L0_WIRE: usize = crate::sub32_l0::PB_L0_WIRE_SUB32;
pub const PB_RECOVERY_CONSTS: usize = 0;
pub const B_SLICE0: bool = true;
/// RF6 (Lean `Lvm6FrobK`): shape B sends no bit slices. The sponge core's input claim (after its eight slot rounds)
/// and the typed phase's plane claim are two bundles of 64 conjugate stack functionals (`bit_z = Tr(τ_z ·)`), merged
/// by `μ` and halved six times (`schedule::frob_bus_b`): `E(63) + E(16)` and the 16 ring-map draws become
/// `E(1) + 6·E(1)` and 7 one-bit groups; six stack claims.
pub const B_FROB6: bool = true;
/// RF6: the halvings of a 64-conjugate bundle.
pub const FROB_ROUNDS: usize = 6;
/// RF7 (Lean `Lvm6.KBB.layer1R`, `layer2R`, `spongeEndR`; `schedule::sponge_core_ride_b`): the typed phase's two
/// sumchecks ride the sponge core's rounds. The zerocheck's point is `x* = x16 ‖ x5` (layer 1's sixteen instance
/// challenges and its first five `(z, y)` challenges) with `τ = p₁ ‖ τ'` (`p₁` layer 0's instance challenges, `τ'`
/// five fresh draws); the wiring's point is `r_y = y4 ‖ y9 ‖ y8` (layer 1's last four `(z, y)` challenges, layer 2's
/// nine, the eight slot challenges). §6.4a is `v_W` alone.
pub const B_RIDE7: bool = true;
/// RF7: the zerocheck rounds that ride layer 1's `(z, y)` rounds (the fresh coordinates `τ'`).
pub const RIDE_TAU: usize = 5;
/// RF7: the wiring rounds that ride layer 1's last `(z, y)` rounds.
pub const RIDE_W1: usize = 9 - RIDE_TAU;
/// RF8 (DESIGN-RF8; Lean `Lvm6.KBB.layer0A`, `layer1A`, `layer2A`, `spongeEndA`; `schedule::sponge_core_acc8_b`): the
/// two accumulator points leave the wire. Each copy's point is committed (86 stream words of that copy's stream lane,
/// `acc_cell`), the header's `accIn.pt` is zero, `y_B` is sent where `p_B` was, and one sumcheck of 43 rounds
/// (`Σ_x Φ'(x)·(eq(a', x) + λ·eq(b', x)) = y_A + λ·y_B`) rides layer 0's 25 equality-mode rounds, layer 1's 16 and its
/// first two cubic rounds; its end is a product tree over 128 leaves whose four layers ride the rounds after it; the
/// tree's leaf claim is a seventh stack claim.
pub const B_ACC8: bool = true;
pub const B_NOSLOT: bool = true;
const _: () = assert!(!B_ACC8 || B_RIDE7, "RF8 is on RF7's ride");
/// RF8: the stream word of `PUB` lane 0 of a copy's committed header words (`405·128`: a `PUB` lane `i` keeps its low
/// seven bits); lanes [`ACC_LANE0`]` … `[`ACC_LANE0`]` + `[`ACC_LANES`] hold the copy's accumulator point.
pub const ACC_STREAM0: usize = 51_840;
/// RF8: the first `PUB` lane of `accIn.pt` (header byte 120) and its number of lanes (43 elements of two limbs).
pub const ACC_LANE0: usize = 15;
pub const ACC_LANES: usize = 86;
/// RF8: the tree's leaves (`2k + c`, `k < 64`) and the depth its sent nodes sit at.
pub const ACC_TREE_LOG: usize = 7;
pub const ACC_NODE_LOG: usize = 3;
pub const B_NOMID: bool = true;
pub const B_NOLINK: bool = true;

/// Certified `wt-final-ev544-c5-232221` (`CompactBVerify.lean` + `ShortFrontBDef.lean`) compact framing:
/// `front = 14,936 B`, `shortFront = 13,340 B`, `payload = 57,544 B`, `pzBC = 70,884 B`,
/// `sizesBC = [70884, 68756, 68616, 68476, 68336, 68196]`.
pub const PB_COMPACT_FRONT: usize = 14488 - WIRE21_DELTA.0 - FROB6_DELTA.0 - RIDE7_DELTA.0 - ACC8_DELTA.0 + 800 - Q20_DELTA.0;
/// RF6: 1,442 data words, 1,274 nonce bits (48 in the prefix, 1,226 after the data words, 6 pad bits): 11,698 B
/// (12,846 before the bus). RF7: 1,284 data words, 1,005 nonce bits (48 in the prefix, 957 after the data words,
/// 3 pad bits): 10,400 B.
/// RF8: 1,152 data words (86 header zero words and `p_B`'s 86 words gone, `y_B`'s two and 38 more in the core), 1,054
/// nonce bits (48 in the prefix, 1,006 after the data words, 2 pad bits): 9,350 B.
/// Q20: 1,186 data words (40 fewer), the same 1,160 nonce bits: 9,635 B (C508's 9,955 B less 320).
pub const PB_WIRE_DIET_FRONT: usize = if B_ACC8 { 9_635 } else if B_RIDE7 { 10_400 } else if B_FROB6 { 11_698 } else { 12_846 };
pub const PB_COMPACT_SHORT_FRONT: usize = PB_WIRE_DIET_FRONT;
/// The exact maximum of the three opening batches: `50,958` with two zero lanes (`324 B` level-0 wire rows), less
/// `8 B` for each of level 0's 30 rows and each further zero lane (D2: four zero lanes, `308 B` rows, `50,478`).
/// logCap `2^120` (`31/30/29 B` labels): Lean `CompactBVerify.payloadBytes = 54,162`, a capacity (the first-tree
/// rows are 188 bytes since the inlined circuit; the bound was computed at the parent's 204-byte rows).
pub const PB_COMPACT_PAYLOAD: usize = 54_162;
const _: () = assert!(PB_LEVELS[0].queries == 30);
pub const PB_COMPACT_LEN: usize = PB_COMPACT_SHORT_FRONT + PB_COMPACT_PAYLOAD;
pub const B_VARLEN: bool = true;
pub const PB_COMPACT_CUTS: &[usize] = &[0, 1_512, 1_708, 1_932, 2_128, 2_380];
/// l49: the payload size of a payload whose content takes `used` bytes: the least admissible size holding it
/// (`None`: above the capacity).
pub fn compact_payload_len(used: usize) -> Option<usize> {
    (used <= PB_COMPACT_PAYLOAD).then_some(used)
}
/// l49: whether `len` is one of the CompactB proof sizes.
pub fn compact_len_ok(len: usize) -> bool {
    (PB_COMPACT_FRONT..=PB_COMPACT_LEN).contains(&len)
}

/// Run-length encoded `(count, byte_width)` table of d1fe85b6's mini-bus build (`LVM6_B_HOTWIRE=0`), kept as the
/// reference [`short_front_widths`] reproduces there (`kat.rs`); H+'s table is generated (`ShortFrontBDef.frontWidths`).
pub const PB_COMPACT_FRONT_WIDTHS: &[(usize, usize)] = &[
    (193, 8), (1, 4), (2, 8), (14, 1), (50, 8), (1, 2), (6, 8), (1, 1), (4, 8), (1, 1), (4, 8),
    (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8),
    (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8),
    (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (6, 8), (1, 1), (6, 8), (1, 1), (6, 8), (1, 1), (6, 8),
    (1, 1), (6, 8), (1, 1), (6, 8), (1, 1), (6, 8), (1, 1), (6, 8), (1, 1), (6, 8), (1, 1), (6, 8),
    (1, 1), (6, 8), (1, 1), (6, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8),
    (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8),
    (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8),
    (1, 1), (4, 8), (1, 1), (6, 8), (1, 1), (6, 8), (1, 1), (6, 8), (1, 1), (6, 8), (1, 1), (6, 8),
    (1, 1), (6, 8), (1, 1), (6, 8), (1, 1), (6, 8), (1, 1), (6, 8), (1, 1), (6, 8), (1, 1), (6, 8),
    (1, 1), (6, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8),
    (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8),
    (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8),
    (1, 1), (6, 8), (1, 1), (6, 8), (1, 1), (6, 8), (1, 1), (6, 8), (1, 1), (6, 8), (1, 1), (6, 8),
    (1, 1), (6, 8), (1, 1), (6, 8), (1, 1), (6, 8), (1, 1), (6, 8), (1, 1), (6, 8), (1, 1), (6, 8),
    (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8),
    (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (6, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8),
    (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (128, 8), (19, 1),
    (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1),
    (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1),
    (4, 8), (1, 1), (4, 8), (1, 1), (8, 8), (21, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8),
    (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8),
    (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8),
    (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8),
    (1, 1), (6, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8),
    (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8),
    (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8),
    (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1),
    (16, 8), (2, 1), (88, 8), (1, 2), (88, 8), (1, 2), (1, 4), (4, 8), (1, 1), (12, 8), (2, 1),
    (8, 8), (1, 1), (24, 8), (2, 1), (8, 8), (1, 1), (8, 8), (1, 1), (8, 8), (1, 1), (24, 8),
    (2, 1), (8, 8), (1, 1), (8, 8), (1, 1), (8, 8), (1, 1), (8, 8), (1, 1), (8, 8), (1, 1),
    (24, 8), (2, 1), (8, 8), (1, 1), (8, 8), (1, 1), (8, 8), (1, 1), (8, 8), (1, 1), (8, 8),
    (1, 1), (8, 8), (1, 1), (8, 8), (1, 1), (24, 8), (2, 1), (8, 8), (1, 1), (8, 8), (1, 1),
    (8, 8), (1, 1), (8, 8), (1, 1), (8, 8), (1, 1), (8, 8), (1, 1), (8, 8), (1, 1), (8, 8), (1, 1),
    (8, 8), (1, 1), (24, 8), (2, 1), (8, 8), (1, 1), (8, 8), (1, 1), (8, 8), (1, 1), (8, 8),
    (1, 1), (8, 8), (1, 1), (8, 8), (1, 1), (8, 8), (1, 1), (8, 8), (1, 1), (8, 8), (1, 1), (8, 8),
    (1, 1), (8, 8), (1, 1), (24, 8), (1, 1), (1, 4), (8, 8), (1, 2), (8, 8), (1, 2), (8, 8),
    (1, 2), (8, 8), (1, 2), (8, 8), (1, 3), (14, 8), (1, 4), (11, 8), (1, 2), (8, 8), (1, 2),
    (8, 8), (1, 2), (8, 8), (1, 2), (8, 8), (1, 4), (14, 8), (1, 4), (11, 8), (1, 2), (8, 8),
    (1, 2), (8, 8), (1, 2), (8, 8), (1, 2), (8, 8), (1, 2), (527, 8), (1, 1), (4, 8), (1, 1),
    (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 1), (4, 8), (1, 3),
];

/// Pack the logical Shape-B front (`hdr || body`, 19,432 B with H+; 22,000 with the mini-bus) into the `ShortFront`
/// prefix (17,641 B; 19,952).
/// Asserts that every truncated high byte of every compressed nonce word is zero.
pub fn pack_compact_front(front: &[u8]) -> Vec<u8> {
    assert_eq!(front.len(), PB_COMPACT_FRONT, "logical Shape-B front must be PB_COMPACT_FRONT bytes");
    if B_DIET {
        return crate::diet::pack(front);
    }
    if B_WIRE_DIET {
        return crate::diet::pack_wire(front);
    }
    let mut out = Vec::with_capacity(PB_COMPACT_SHORT_FRONT);
    let mut off = 0usize;
    // L7: the table of this build's schedule (equal to `PB_COMPACT_FRONT_WIDTHS` in the mini-bus build, `kat.rs`)
    for &(count, width) in &short_front_widths() {
        if width == 8 {
            let bytes = count * 8;
            out.extend_from_slice(&front[off..off + bytes]);
            off += bytes;
        } else {
            for _ in 0..count {
                let word = &front[off..off + 8];
                assert!(
                    word[width..].iter().all(|&b| b == 0),
                    "ShortFront nonce overflow at logical byte offset {off} (width {width}): {word:02x?}"
                );
                out.extend_from_slice(&word[..width]);
                off += 8;
            }
        }
    }
    assert_eq!(off, PB_COMPACT_FRONT, "frontWidths must cover all PB_COMPACT_FRONT logical bytes");
    assert_eq!(out.len(), PB_COMPACT_SHORT_FRONT, "packed short front must be PB_COMPACT_SHORT_FRONT bytes");
    out
}

/// L7 (dev verifiers): the inverse of [`pack_compact_front`]: a CompactB proof (`short front ‖ payload`) back to its
/// logical form (`hdr ‖ body ‖ payload`), every short nonce zero-extended to 8 bytes; `None` at the wrong length.
/// L9 DIET: the header constants come back with `vk` (`V`'s argument), the derived scalars as zeros (the verifier's
/// walk solves them: `crate::diet`), and `None` also on nonzero padding of the nonce stream.
pub fn unpack_compact(pi: &[u8], vk: &crate::Digest) -> Option<Vec<u8>> {
    if !compact_len_ok(pi.len()) {
        return None;
    }
    if B_DIET {
        let mut out = crate::diet::unpack(&pi[..PB_COMPACT_SHORT_FRONT], vk)?;
        out.extend_from_slice(&pi[PB_COMPACT_SHORT_FRONT..]);
        return Some(out);
    }
    if B_WIRE_DIET {
        let mut out = crate::diet::unpack_wire(&pi[..PB_COMPACT_SHORT_FRONT])?;
        out.extend_from_slice(&pi[PB_COMPACT_SHORT_FRONT..]);
        return Some(out);
    }
    let _ = vk;
    let mut out = Vec::with_capacity(PB_COMPACT_FRONT + PB_COMPACT_PAYLOAD);
    let mut off = 0usize;
    for &(count, width) in &short_front_widths() {
        for _ in 0..count {
            out.extend_from_slice(&pi[off..off + width]);
            out.extend(std::iter::repeat_n(0u8, 8 - width));
            off += width;
        }
    }
    assert_eq!((off, out.len()), (PB_COMPACT_SHORT_FRONT, PB_COMPACT_FRONT));
    out.extend_from_slice(&pi[off..]);
    Some(out)
}

/// L7: the ShortFront nonce width rule that reproduces [`PB_COMPACT_FRONT_WIDTHS`] from the schedule
/// (`schedule::front_words_b`, checked by `kat.rs`): §6.6's query grinds 8 bytes, the next level's OOD grinds 4; the
/// leader's §6.6 exceptions (L0's last fold grind 3, L1's 4, the final level's last tail grind 3); otherwise by the
/// grind `g`: 1 byte for `g ≤ 3`, 2 for `g ≤ 10`, 4 above. Only §6.6 departs from the plain rule, and neither the
/// Hotwire lookup nor the mini-bus touch §6.6.
pub fn short_front_width(n: &crate::schedule::FrontNonce) -> usize {
    let last_fold = |i: usize, lv: &str| n.part == lv && !n.query && !n.ood && n.idx + 1 == PB_LEVELS[i].fold;
    if n.g == 0 {
        // B_OOD2: a grind-0 group's nonce is the constant 0 (no other group has grind 0)
        0
    } else if n.query {
        8
    } else if n.ood {
        4
    } else if last_fold(0, "6.6L0") {
        3
    } else if last_fold(1, "6.6L1") {
        4
    } else if n.part == format!("6.6L{}", PB_LEVELS.len() - 1) && n.last {
        3
    } else if n.g <= 3 {
        1
    } else if n.g <= 10 {
        2
    } else if B_C2 && n.g <= 16 {
        // L9 C2: level 2's fold grind 12 (no other nonce outside the query and OOD grinds has `10 < g ≤ 16`)
        3
    } else {
        4
    }
}

/// L7: this build's ShortFront `(count, width)` table: [`short_front_width`] over shape B's schedule.
pub fn short_front_widths() -> Vec<(usize, usize)> {
    crate::schedule::short_front_widths_b(&PB, short_front_width)
}

/// P17F-3 (alternative, rate `1/8`, heights 21…17): caps `2^[7,6,6,5,5]`, queries `[71, 36, 24, 19, 17]`, fold grind
/// 10, OOD `[19, 20, 20, 19, 18]`, query `[23, 21, 22, 18, 16]`, batch 18; `|π| = 194,824`, `qS = 3,474`.
const P17F3_LEVELS: [Level; 5] = [
    level_f(21, 7, 368, 71, 6, 18, 3, 745_551, 10, 19, 23),
    level_f(20, 6, 256, 36, 4, 14, 6, 132_637, 10, 20, 21),
    level_f(19, 6, 256, 24, 4, 10, 9, 24_069, 10, 20, 22),
    level_f(18, 5, 256, 19, 4, 6, 12, 4_662, 10, 19, 18),
    level_f(17, 5, 256, 17, 4, 2, 15, 1_319, 10, 18, 16),
];
pub const P17F3: Shape = Shape { levels: &P17F3_LEVELS, grind_batch: 18, qs: 3474, pi_len: 194_824, ..P17 };

/// The final step's single-proof shape (dev only since H6: the shipped final step is shape B, [`final_is_b`]): [`P17H`]
/// in a `p17` build (H7: whose `SHAPE` is `P17S`; `P17H`'s levels are unchanged, its children `P17S` proofs), none at
/// any other build shape. The shipped binary reads no environment variable here. Dev only,
/// with the cargo feature `dev-final` (never in `build-asm.sh`): `LVM6_FINAL=off` (no final shape: step 16 at `P17`),
/// `=p17f` ([`P17F`]), `=p17f3` ([`P17F3`]) or `=p17g` ([`P17G`], the shape of submission 47cf7854).
pub fn final_shape() -> Option<Shape> {
    if SHAPE != P17S {
        return None;
    }
    #[cfg(feature = "dev-final")]
    match std::env::var("LVM6_FINAL").ok().as_deref() {
        Some("off") => return None,
        Some("p17f") => return Some(P17F),
        Some("p17f3") => return Some(P17F3),
        Some("p17g") => return Some(P17G),
        Some("p17h") => return Some(P17H),
        _ => {}
    }
    match FINAL_STEP {
        FinalStep::P17S => None,
        FinalStep::B | FinalStep::P17H => Some(P17H),
    }
}

/// `final-step`: the shipped final step's shape. [`FinalStep::B`] (H6/H7: the leaf proof plus shape B's pure-node
/// proof, |π| 131,784 B at rate 1/16 or 125,944 B at rate 1/32), [`FinalStep::P17H`] (one proof at [`P17H`], 168,024 B) or [`FinalStep::P17S`] (one proof at
/// the build's shape `P17S`, 247,528 B: every step the same shape, the fastest stream). The verifier and its Lean
/// certificate accept all three (the `every` track checks every step's `P17S` proof with the same verifier).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FinalStep {
    B,
    P17H,
    P17S,
}

/// `final-step`: this entry's choice (Compact Shape B: pure-node step 16 with `D = 3, S = 8` sponge GKR,
/// 3-level rate-jump WHIR B1, `ShortFront`, pruned 29-byte truncated Merkle multiproofs, L2 last-lane recovery,
/// `lv = [0, 0, 0]`; H+'s lookup in place of the mini-bus, `|π| = 82,921 B`).
pub const FINAL_STEP: FinalStep = FinalStep::B;

/// H6: whether the final step (the child's one-time index 28) makes shape B's pure-node proof ([`PB`],
/// `h6-work/SPEC-B.md`) instead of [`final_shape`]'s: yes in a `P17` build. Dev only, with `dev-final`:
/// `LVM6_FINAL=off|p17h|p17g|p17f|p17f3` keeps the single-proof final step.
pub fn final_is_b() -> bool {
    if cfg!(feature = "every") || SHAPE != P17_EVERY {
        return false;
    }
    #[cfg(feature = "dev-final")]
    if let Ok(v) = std::env::var("LVM6_FINAL") {
        return v == "b";
    }
    FINAL_STEP == FinalStep::B
}

/// R9: the shape this build proves and verifies: `P18` by default, `P17S` (H7; before H7 `P17`) with the cargo feature
/// `p17` (of `fs6`;
/// `lvm6-prover/p17`, `refv/p17` and `r3v/p17` forward it). Every crate reads the shape (and `r3core::layout` the
/// slot map) from here, so one build is one shape: the circuit `Q` it embeds is one shape's too.
/// `EV-KING-544-1OOD Fix 1A` `P17` shape (`wt-every-evking-544`, commit `d1341e7` / `72d3423`):
/// `M = 22`, `slotLog = 17`, `32` power-of-2 lanes (`256 B` L0 row, slot 31 zero-stripped -> `248 B` wire in `every`),
/// 228-bit trimmed Merkle, Zero-Midstate `16:1` packed RMFE tree (`D = 24, S = 1, κ = 18`, `Shape.tape`),
/// Zero-RMFE multi-segment sponge (`D = 3, S = 8, κ_s = 12`), no relayout, no mini-bus,
/// uniform `256 B` 3-level WHIR (`fold = [5, 4, 4]`, `tail = 9`, `finalLen = 516`, `R = [3, 5, 8]`,
/// `hts = [20, 18, 17]`, `lv = [5, 4, 3]`, `qs = [74, 45, 29]`, `gQuery = [19, 18, 16]`,
/// `Aend = [374305, 47749, 8935]`, `B = 3,043`).
const P17_EVERY_LEVELS: [Level; 3] = [
    // Mask27 (max-proof-size 11ed07a2, ArthurOstapenko): the L0 leaf is the 27 live half-slots, 216 bytes
    level_f(20, 5, EVERY_L0_LEAF, 74, 5, 17, 3, 374_305, 9, 17, 19),
    level_f(18, 4, 256, 45, 4, 13, 5, 47_749, 9, 16, 18),
    level_f(17, 3, 256, 29, 4, 9, 8, 8_935, 9, 16, 16),
];
pub const P17_EVERY: Shape = Shape {
    stack_log: 22,
    kappa_s: 12,
    lanes: 32,
    levels: &P17_EVERY_LEVELS,
    grind_batch: 13,
    final_coeffs: 516,
    tail_rounds: 9,
    grind_tail: 2,
    j0: 64,
    relayout: 0,
    trace_rows: if MASK27 { 3_021 } else { 3_043 },
    qs: 3_340,
    pi_len: if MASK27 { 175_096 } else { 178_056 },
    ..P17
};

/// Mask27 (max-proof-size 11ed07a2, ArthurOstapenko; `every` builds only): level 0's leaf, hashed and on the wire,
/// is the 27 live half-slots of a row (`r3core::open6::EV544_LIVE_SLOTS`, descending), `27 * 8 = 216` bytes; the 5
/// identically-zero half-slots `{9, 11, 13, 15, 31}` are neither hashed nor sent.
/// HK1 (final): on in `p17` builds as well, so steps 1-15 hash and send 216-byte level-0 leaves.
pub const MASK27: bool = cfg!(any(feature = "every", feature = "p17"));
pub const EVERY_L0_LEAF: usize = if MASK27 { 216 } else { 256 };

pub const EVERY_FRONT_RAW: usize = 71_496;
pub const EVERY_FRONT_PACKED: usize = 65_320;
/// Mask27's frame (11ed07a2): `151,200 = 65,320 + 85,880` bytes, and its opening budgets per level (L0, L0 + L1);
/// before Mask27 (`p17`): `153,824 = 65,320 + 88,504`.
pub const EVERY_PAYLOAD_CAP: usize = if MASK27 { 85_880 } else { 88_504 };
pub const EVERY_PACKED_LEN: usize = EVERY_FRONT_PACKED + EVERY_PAYLOAD_CAP;
pub const EVERY_FALLBACK_LEN: usize = if MASK27 { 281_976 } else { 284_936 };
pub const EVERY_L0_LIM: usize = if MASK27 { 43_560 } else { 45_806 };
pub const EVERY_L1_CUM: usize = if MASK27 { 69_880 } else { 72_236 };

#[cfg(not(feature = "p17"))]
pub const SHAPE: Shape = P18;
#[cfg(feature = "p17")]
pub const SHAPE: Shape = P17_EVERY;

pub const SHAPE_TAG: u8 = if cfg!(feature = "p17") { 0x11 } else { 0 };

/// `phiVars` (FORMAT6 v2.3: `κ ∈ E^2`, `r_x ∈ E^20`, `r_y ∈ E^21`, so 43; `|HDR| = 824`). PARAM's bound is 56.
/// The name is kept from v2.2, when the value was provisional.
pub const PHI_VARS_PROVISIONAL: usize = 2 + TY_X + TY_Y;

/// §6.4a's zerocheck variables (`r_x`) and wiring variables (`r_y`).
pub const TY_X: usize = 20;
pub const TY_Y: usize = 21;
/// §6.4a's relayout rounds (19 at `P18`, 18 at `P17`: one stack slot, `2^κ` words).
pub const TY_RELAYOUT: usize = SHAPE.relayout;
/// §6.4b's mini-bus steps (depth).
pub const MB_STEPS: usize = 6;

/// The WHIR prover configuration of a shape, in leanVM's `ProverConfig` terms: per-level `log_inv_rate`, the
/// initial fold, the later folds, the per-level query counts.
pub struct WhirFrozen {
    pub log_inv_rates: Vec<usize>,
    pub initial_k: usize,
    pub level_ks: Vec<usize>,
    pub queries: Vec<usize>,
}

impl Shape {
    pub fn whir(&self) -> WhirFrozen {
        let l = self.levels;
        WhirFrozen {
            log_inv_rates: l.iter().map(|x| x.log_inv_rate as usize).collect(),
            initial_k: l[0].fold,
            level_ks: l[1..].iter().map(|x| x.fold).collect(),
            queries: l.iter().map(|x| x.queries).collect(),
        }
    }

    /// The lengths no chain query of this shape may have: the node class (64) and every level's leaf (§3).
    pub fn forbidden_lengths(&self) -> Vec<usize> {
        let mut v = vec![64];
        for l in self.levels {
            if !v.contains(&l.leaf_bytes) {
                v.push(l.leaf_bytes);
            }
        }
        v
    }

    /// `|HDR| = 136 + 16v` (v2.2: `vk` is a header field).
    pub const fn hdr_len(&self) -> usize {
        136 + 16 * self.phi_vars
    }

    /// The first level whose tree has `2^ht` leaves, if any (in `P18` the heights 21…17 are distinct; in `P17S` levels 1
    /// and 3 both have height 17, and the same cap `2^5`).
    pub fn level_of_height(&self, ht: u32) -> Option<usize> {
        self.levels.iter().position(|l| l.ht == ht)
    }
}

/// PARAM's admission rule as a grind: the least `g ≥ 1` with `8c ≤ 7·2^g` for a group of error `c/|E|`
/// (`params6.json` `target.admit`; `⌈log₂(8c/7)⌉`, at least 1: every challenge follows a nonce, FORMAT6 §4).
/// Every group outside WHIR takes it (1 for `c = 1`; 2 for 2–3; 3 for 4–6; 5 for `ρ`'s 18; 6 for `s`'s 46). WHIR's
/// grinds are `Level`'s constants (fold 10, OOD 18, query per level, batch 17): admissible, chosen by PARAM's cost
/// search, not least.
pub const fn grind_for(c: u128) -> u32 {
    let mut g = 1;
    while g < 64 && 8 * c > 7 * (1u128 << g) {
        g += 1;
    }
    g
}

/// The frozen WHIR configuration for a stack of `2^log_n` words at L0 rate `2^-log_inv_rate`, if it is the
/// build's shape's ([`SHAPE`]).
pub fn frozen_whir(log_n: usize, log_inv_rate: usize) -> Option<WhirFrozen> {
    (log_n == SHAPE.stack_log as usize && log_inv_rate == SHAPE.levels[0].log_inv_rate as usize).then(|| SHAPE.whir())
}

/// R9: `params6.json` of the build's shape: `$LVM6_PARAMS6_JSON`, else the repository's file (`P18`) or P0's
/// (`P17`). A missing file fails the JSON tests (r8 skipped them silently: P17-freeze §5); `LVM6_PARAMS6_JSON=skip`
/// skips them, loudly.
#[cfg(test)]
fn params6_json() -> (String, Option<String>) {
    let default = if SHAPE.log_blocks == 17 {
        "/home/devops/scratch-lvm6/P17/PARAM17/params6.json".to_string()
    } else {
        let rel = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../docs/lvm6/wp/PARAM/params6.json");
        let abs = "/home/devops/Verified-zkEVM/lvm6/docs/lvm6/wp/PARAM/params6.json";
        if std::path::Path::new(rel).exists() { rel.to_string() } else { abs.to_string() }
    };
    let path = std::env::var("LVM6_PARAMS6_JSON").unwrap_or(default);
    if path == "skip" {
        eprintln!("params6.json: skipped (LVM6_PARAMS6_JSON=skip)");
        return (path, None);
    }
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("params6.json at {path}: {e} (set LVM6_PARAMS6_JSON, or =skip)"));
    (path, Some(text))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `grind_for` on every group of `params6.json`: equal to the group's grind outside WHIR, admissible everywhere.
    #[test]
    fn grind_rule_matches_groups() {
        assert_eq!([1u128, 2, 3, 4, 6, 8, 18, 17, 46, 45, 32768].map(grind_for), [1, 2, 2, 3, 3, 4, 5, 5, 6, 6, 16]);
        let (_, Some(text)) = params6_json() else { return };
        let j: String = text.chars().filter(|c| !c.is_whitespace()).collect();
        let mut n = 0;
        for chunk in j.split("{\"phase\":\"").skip(1) {
            let phase = &chunk[..chunk.find('"').unwrap()];
            let num = |k: &str| -> u128 {
                let at = chunk.find(k).unwrap() + k.len();
                chunk[at..].split(|c: char| !c.is_ascii_digit()).next().unwrap().parse().unwrap()
            };
            let (c, g) = (num("\"numerator_ceil\":"), num("\"grind\":") as u32);
            assert!(8 * c <= 7 * (1u128 << g), "{phase}: c {c} not admitted at g {g}");
            if phase != "whir" {
                assert_eq!(grind_for(c), g, "{phase}: c {c}");
            } else if !chunk.contains("fold") {
                assert!(grind_for(c) <= g);
            }
            n += 1;
        }
        assert_eq!(n, 51, "51 groups");
    }

    /// The literals against `params6.json` (skipped when the file is not beside the workspace).
    #[test]
    fn matches_json() {
        let (_, Some(text)) = params6_json() else { return };
        let j: String = text.chars().filter(|c| !c.is_whitespace()).collect();
        let list = |xs: &[u64]| xs.iter().map(u64::to_string).collect::<Vec<_>>().join(",");
        let sh = SHAPE;
        let l = sh.levels;
        let has = |s: String| assert!(j.contains(&s), "params6.json lacks {s}");
        has(format!("\"stack_log_M\":{}", sh.stack_log));
        has(format!("\"log_inv_rate_0\":{}", l[0].log_inv_rate));
        has(format!("\"initial_fold\":{}", l[0].fold));
        has(format!("\"subsequent_fold\":{}", l[1].fold));
        has(format!("\"final_coefficients\":{}", sh.final_coeffs));
        has(format!("\"leaf0_lanes\":{}", sh.lanes));
        has(format!("\"stacked_claims_bound_J0\":{}", sh.j0));
        has(format!("\"grind_batch\":{}", sh.grind_batch));
        has(format!("\"qV\":{}", sh.qv));
        has(format!("\"qS\":{}", sh.qs));
        has(format!("\"queries\":[{}]", list(&l.iter().map(|x| x.queries as u64).collect::<Vec<_>>())));
        has(format!("\"log_caps\":[{}]", list(&l.iter().map(|x| x.lv as u64).collect::<Vec<_>>())));
        has(format!("\"fold\":[{}]", list(&l.iter().map(|x| x.grind_fold as u64).collect::<Vec<_>>())));
        has(format!("\"ood\":[{}]", list(&l.iter().map(|x| x.grind_ood as u64).collect::<Vec<_>>())));
        has(format!("\"query\":[{}]", list(&l.iter().map(|x| x.grind_query as u64).collect::<Vec<_>>())));
        has(format!("\"tail_round\":{}", sh.grind_tail));
        for x in l {
            has(format!(
                "\"log_msg_cols\":{},\"log_inv_rate\":{},\"fold\":{},\"log_block\":{},\"agreement_end\":{}",
                x.log_msg_cols, x.log_inv_rate, x.fold, x.ht, x.agreement_end
            ));
            has(format!("\"queries\":{},\"log_cap\":{},\"grind_fold\":{},\"grind_ood\":{},\"grind_query\":{}",
                x.queries, x.lv, x.grind_fold, x.grind_ood, x.grind_query));
            assert_eq!(x.ht, x.log_msg_cols + x.log_inv_rate);
        }
        // the ladder: each level's columns are the previous level's after its fold (stack M = κ + 6)
        assert_eq!(l[0].log_msg_cols as usize + l[0].fold, sh.stack_log as usize);
        for i in 1..5 {
            assert_eq!(l[i].log_msg_cols as usize + l[i].fold, l[i - 1].log_msg_cols as usize);
        }
        // the final polynomial: 2^residual + 4 coefficients, residual = level 4's columns
        assert_eq!(sh.final_coeffs, (1 << l[4].log_msg_cols) + 4);
    }
}
