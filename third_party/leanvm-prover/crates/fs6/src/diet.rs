//! L9 DIET (`notes/l9-proto.md` §3): shape B's CompactB front on a diet. Wire only: the logical front (`HDR ‖ BODY`
//! without the openings), the Fiat–Shamir transcript and the trace are unchanged; [`pack`] drops and packs, [`unpack`]
//! re-inserts. Three parts, each a static property of the 8-byte words of the logical front ([`layout`]):
//!
//! - **H0**: `HDR`'s constant words are not sent: the magic (word 0, [`MAGIC_B`]), `b` (word 1, always 1: shape B is a
//!   node proof), `n` (word 2, `2^17`) and `vk` (words 11–14, `V`'s own argument). [`unpack`] writes them back.
//! - **D**: ten derived `E` scalars are not sent ([`derived_words`]). Each one is pinned by a check that is linear in
//!   it with a coefficient the verifier knows before the next draw, so the verifier solves the check for it and
//!   absorbs the solved value (`refv` `VChain::settle`). [`unpack`] writes zeros there; the verifier's walk overwrites
//!   them before they are absorbed.
//! - **Nonce packing**: every nonce word is sent as a little-endian bit field of [`nonce_bits`] bits; the fields of all
//!   nonces, in front order, form one bit stream after the data words, zero-padded to a byte (nonzero padding rejects).
//!
//! Wire front = the kept data words in front order ‖ the nonce stream. Its length is [`wire_len`].

use crate::Digest;
use crate::params::PB;
use crate::schedule::{FrontNonce, Item, MAGIC_B, fixed_parts_b, front_words_b};

/// One 8-byte word of the logical front.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Word {
    /// Sent as is (8 bytes).
    Data,
    /// H0: a header constant, not sent.
    Const,
    /// D: a word of a derived `E` scalar, not sent.
    Derived,
    /// A nonce word, sent as a field of this many bits in the nonce stream.
    Nonce(usize),
}

/// H0: the header words not sent: magic, `b`, `n`, `vk` (bytes 0..24 and 88..120 of `HDR`).
pub const HDR_CONST_WORDS: [usize; 7] = [0, 1, 2, 11, 12, 13, 14];

/// D: the input slice of §6.3's input opening that is derived (the check `Σ_z row_z·slice_z = value`).
pub const SLICE_DERIVED: usize = 0;

/// The derived scalars of shape B's schedule (8 under `B_ONEFOLD`, 10 with fold 2).
pub const DERIVED: usize = if crate::params::B_ONEFOLD { 8 } else { 10 };

/// A nonce's field width. A one-shot grind's nonce is the least passing one: it is `≥ 2^(g+5)` with probability
/// `(1 − 2^-g)^(2^(g+5)) < e^-32` (the same margin `l8` gives `G(3)`'s one byte). A query grind's nonce is the
/// prover's adaptive search's (at most `max_tries ≤ 2^20` passing nonces, `r3core::open6::compact_level_budget`): `g +
/// 22` bits hold `2^22` expected passes.
/// L11a B_OOD2: a two-sample OOD group has grind 0 and its nonce is the constant 0 (the prover never searches; `V` reads
/// the zero `unpack` writes): no bits (no other group has grind 0).
pub fn nonce_bits(n: &FrontNonce) -> usize {
    if n.g == 0 {
        return 0;
    }
    n.g as usize + if n.query { 22 } else { 5 }
}

/// D: the logical word index of every derived scalar (its first word), in front order:
/// - §6.3's core: each layer's `t₀` (`at_local·(t₀ + (1 + t₁)·t₂) = value`: the 12th `E(3)` of each layer, element
///   0); `c_out` (`w₀·c_out = value`: the core's second `E(1)`); input slice [`SLICE_DERIVED`] of the `E(64)`;
/// - §6.3's link: `in` (`fin = shift·Y + eq·(in + M + sel·X)`: the `E(4)`, element 1);
/// - §6.4a: `abc₂` (`fin = abc₀·abc₁ + abc₂`: the `E(3)`, element 2); `h₁(0) = accIn.y` and `h₂(0) = y_AB` (element 0
///   of the two `E(φ+1)`); `h₂`'s top coefficient (`f·Σ h₂ = own`: element `φ` of the second).
pub fn derived_words() -> Vec<usize> {
    let sh = &PB;
    let phi = sh.phi_vars + 1;
    let mut out = Vec::new();
    let mut w = sh.hdr_len() / 8;
    for (name, items) in fixed_parts_b(sh) {
        let (mut e1, mut e3, mut ephi) = (0, 0, 0);
        for it in &items {
            let n_words = match *it {
                Item::E(n) => 2 * n,
                Item::K(n) => n,
                Item::Cap(i) => sh.levels[i].cap_bytes() / 8,
                Item::G(_) => 1,
                Item::D(_) | Item::B | Item::Open(_) => 0,
            };
            let mut take = |k: usize| out.push(w + 2 * k);
            match (name.as_str(), *it) {
                ("6.3core", Item::E(3)) => {
                    if e3 % 12 == 11 {
                        take(0);
                    }
                    e3 += 1;
                }
                ("6.3core", Item::E(1)) => {
                    if e1 == 1 {
                        take(0);
                    }
                    e1 += 1;
                }
                ("6.3core", Item::E(64)) => take(SLICE_DERIVED),
                ("6.3link", Item::E(4)) => take(1),
                ("6.4ty", Item::E(3)) => take(2),
                ("6.4ty", Item::E(n)) if n == phi => {
                    take(0);
                    if ephi == 1 {
                        take(phi - 1);
                    }
                    ephi += 1;
                }
                _ => {}
            }
            w += n_words;
        }
        if name == "6.3core" {
            assert_eq!((e1, e3), (2, 3 * 12), "§6.3's core: two E(1), three layers of 11 R(3, 2) and t");
        }
    }
    assert_eq!(out.len(), DERIVED);
    out
}

/// Every word of the logical front, classified.
pub fn layout() -> Vec<Word> {
    let mut v: Vec<Word> = front_words_b(&PB).iter().map(|x| x.as_ref().map_or(Word::Data, |n| Word::Nonce(nonce_bits(n)))).collect();
    for k in HDR_CONST_WORDS {
        assert_eq!(v[k], Word::Data);
        v[k] = Word::Const;
    }
    for k in derived_words() {
        for j in [k, k + 1] {
            assert_eq!(v[j], Word::Data, "a derived scalar is a data word");
            v[j] = Word::Derived;
        }
    }
    v
}

/// The wire front's length: 8 bytes per kept data word, then the nonce stream rounded up to a byte.
pub fn wire_len() -> usize {
    let l = layout();
    let data = l.iter().filter(|w| **w == Word::Data).count();
    let bits: usize = l.iter().map(|w| if let Word::Nonce(b) = w { *b } else { 0 }).sum();
    8 * data + bits.div_ceil(8)
}

/// The header constants' words (`vk` given).
fn const_word(k: usize, vk: &Digest) -> [u8; 8] {
    match k {
        0 => MAGIC_B,
        1 => 1u64.to_le_bytes(),
        2 => (1u64 << PB.log_blocks).to_le_bytes(),
        11..=14 => vk[8 * (k - 11)..8 * (k - 10)].try_into().unwrap(),
        _ => unreachable!("not a header constant"),
    }
}

/// The logical front (`PB_COMPACT_FRONT` bytes) to the wire front ([`wire_len`] bytes). Asserts the header's magic,
/// `b` and `n` are the constants and every nonce fits its field.
pub fn pack(front: &[u8]) -> Vec<u8> {
    let l = layout();
    assert_eq!(front.len(), 8 * l.len());
    let mut out = Vec::with_capacity(wire_len());
    let (mut acc, mut nbits, mut stream) = (0u128, 0usize, Vec::new());
    for (k, w) in l.iter().enumerate() {
        let word = &front[8 * k..8 * k + 8];
        match *w {
            Word::Data => out.extend_from_slice(word),
            Word::Const => {
                if k < 3 {
                    assert_eq!(word, const_word(k, &[0; 32]), "HDR word {k} is shape B's constant");
                }
            }
            Word::Derived => {}
            Word::Nonce(b) => {
                let v = u64::from_le_bytes(word.try_into().unwrap());
                assert!(b >= 64 || v >> b == 0, "DIET nonce overflow at logical word {k}: {v:#x} in {b} bits");
                acc |= (v as u128) << nbits;
                nbits += b;
                while nbits >= 8 {
                    stream.push(acc as u8);
                    acc >>= 8;
                    nbits -= 8;
                }
            }
        }
    }
    if nbits > 0 {
        stream.push(acc as u8);
    }
    out.extend_from_slice(&stream);
    assert_eq!(out.len(), wire_len());
    out
}

/// The wire front back to the logical front: header constants written (with `vk`), derived scalars zero (the
/// verifier's walk solves them), nonces zero-extended. `None` if the length is wrong or the stream's padding bits
/// are not zero.
pub fn unpack(wire: &[u8], vk: &Digest) -> Option<Vec<u8>> {
    let l = layout();
    if wire.len() != wire_len() {
        return None;
    }
    let data = 8 * l.iter().filter(|w| **w == Word::Data).count();
    let (mut d, stream) = (&wire[..data], &wire[data..]);
    let mut out = Vec::with_capacity(8 * l.len());
    let mut bit = 0usize;
    for (k, w) in l.iter().enumerate() {
        match *w {
            Word::Data => {
                out.extend_from_slice(&d[..8]);
                d = &d[8..];
            }
            Word::Const => out.extend_from_slice(&const_word(k, vk)),
            Word::Derived => out.extend_from_slice(&[0; 8]),
            Word::Nonce(b) => {
                let mut v = 0u64;
                for j in 0..b {
                    let at = bit + j;
                    v |= u64::from(stream[at / 8] >> (at % 8) & 1) << j;
                }
                bit += b;
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    // the stream's padding: zero bits after the last field
    if (bit..8 * stream.len()).any(|at| stream[at / 8] >> (at % 8) & 1 == 1) {
        return None;
    }
    Some(out)
}

/// D: the derived scalars' offsets in `BODY` (the logical front after `HDR`), for the verifier's walk.
pub fn derived_body_offsets() -> Vec<usize> {
    derived_words().into_iter().map(|k| 8 * k - PB.hdr_len()).collect()
}

/// DIET-Wire v2: sound zero-arithmetic wire compression of shape B's logical front.
/// Physical byte 0 is `0x53` (`isS`), bytes 1..7 hold the final 48 nonce bits (the 8 tail `G(2)` nonces),
/// byte 7 is `0x03` (`isB`), bytes 8..8+8*2068 hold the 2,068 kept 8-byte aligned data words (omitting header
/// constants `magic`, `b=1`, `n=2^17`, 2 guaranteed-zero words `L0 hi[4]`, and 4 guaranteed-duplicate words
/// `zerocheck r0 c₂ = c₁`, `h1[0] = accIn.y`), and the remaining 1,784 nonce bits (223 B exact, 0 pad bits)
/// follow the data prefix. Total physical front: `16,775 B` (`-57 B` vs DIET-Wire v1 `16,832 B`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WireWord {
    /// Stored as an 8-byte aligned little-endian word in the data prefix (starting at byte 8).
    Data,
    /// Constant header word (`MAGIC_B`, `b=1`, `n=2^17`), reconstructed without being sent.
    Const(u64),
    /// Guaranteed zero (`L0 hi[4]`), not sent.
    Zero,
    /// Guaranteed copy of an earlier logical data word, not sent.
    Copy(usize),
    /// Nonce word, packed as a little-endian bit field of this width in the nonce bit stream.
    Nonce(usize),
}

/// F2-chain: a pure grind chain's lead field is `g + CHAIN_LEAD` bits, every later member's `g + CHAIN_FOLLOW`.
pub const CHAIN_LEAD: usize = 5;
pub const CHAIN_FOLLOW: usize = 1;

/// F2-chain: shape B's pure grind chains, in transcript order: maximal runs (at least two) of `G(g)` items, `1 ≤ g ≤
/// 4`, with no other item between them in schedule order (across parts). Each member is `(nonce index, g)`, the nonce
/// index counting every `G` of the schedule from 0 (`Transcript::nonces` at its ground draw). Between two members the
/// chain state is the previous answer and the buffer is empty, so a member's query is `answer ‖ LE64 ν`: the whole
/// chain is a hash-only search (`Transcript`'s planned grounds), and no member needs the least passing nonce (V
/// accepts any passing nonce). Shape B: the caller's `13 × G(1), G(4)`, the link's `18 × G(1)` with §6.4a's
/// `21 × G(1)` (`τ`); X-front has no `κ` groups (`t_y := t_x`).
pub fn grind_chains() -> Vec<Vec<(usize, u32)>> {
    let (mut out, mut cur, mut k) = (Vec::new(), Vec::new(), 0usize);
    let flush = |cur: &mut Vec<(usize, u32)>, out: &mut Vec<Vec<(usize, u32)>>| {
        if cur.len() >= 2 {
            out.push(std::mem::take(cur));
        }
        cur.clear();
    };
    for (_, items) in fixed_parts_b(&PB) {
        for it in &items {
            match *it {
                Item::G(g) if (1..=4).contains(&g) => cur.push((k, g)),
                _ => flush(&mut cur, &mut out),
            }
            if matches!(*it, Item::G(_)) {
                k += 1;
            }
        }
    }
    flush(&mut cur, &mut out);
    out
}

/// F2-chain: the field width of every nonce (by nonce index) that is a pure grind chain's member, else `None`.
pub fn chain_widths() -> Vec<Option<usize>> {
    let n = front_words_b(&PB).iter().filter(|x| x.is_some()).count();
    let mut w = vec![None; n];
    for c in grind_chains() {
        for (j, &(k, g)) in c.iter().enumerate() {
            w[k] = Some(g as usize + if j == 0 { CHAIN_LEAD } else { CHAIN_FOLLOW });
        }
    }
    w
}

/// Number of trailing nonce bits packed into physical header bytes `1..7` (the 8 tail `G(2)` nonces × 6 bits = 48 bits).
pub const WIRE_HDR_NONCE_BITS: usize = 48;

/// DIET-Wire v2 nonce bit-widths for `CONV-CROWN-24` (`ShortFrontBDef.frontSpec`):
/// - grind-0 OOD groups: 0 bits (omitted as zero word)
/// - WHIR query groups: `6.6L0 => 32`, `6.6L1 => 29`, `6.6L2 => 26`
/// - WHIR batch (`6.5`) and WHIR fold rounds (`6.6L0/L1/L2` folds): `g + 5` (`19, 14, 12, 10`)
/// - Non-WHIR groups and tail rounds: `g + 4` (`5, 6, 8`; `7` for the sponge layers' `G(3)` under `B_XY9`).
/// Total: 220 nonce words (3 zero, 217 packed into `1,420 = 1,372 + 48` bits).
pub fn wire_nonce_bits(n: &FrontNonce) -> usize {
    if n.g == 0 {
        return 0;
    }
    if n.query {
        // Certified `wt-final-ev544-c5 @ 00460f2` `ShortFrontBDef.lean`:
        // `(30, 30, 29)` -> `wireNonceBitsB = 1488`, `wireMainNonceBitsB = 1440`, `wirePadBitsB = 0`, `shortFrontBytes = 13340 B`.
        match n.part.as_str() {
            "6.6L0" => 30,
            "6.6L1" => 30,
            _ => 30,
        }
    } else if n.part == "6.5" {
        // Frozen `ShortFrontBDef.lean` batch nonce width (`19` bits, keeping `shortFrontBytes = 13,340 B` verbatim).
        19
    } else if (n.part == "6.6L0" && n.idx < PB.levels[0].fold)
        || (n.part == "6.6L1" && n.idx < PB.levels[1].fold)
        || (n.part == "6.6L2" && n.idx < PB.levels[2].fold)
    {
        n.g as usize + usize::from(n.part == "6.6L2" && n.idx+1 == PB.levels[2].fold) + 5
    } else {
        n.g as usize + 4
    }
}

/// Logical word classification for DIET-Wire v2 (`ShortFrontBDef.frontSpec` for `CONV-CROWN-24 v2` `bdfe8fd`):
/// 3 constant header words (`MAGIC_B`, `b=1`, `n=2^17`), 221 nonce words (3 grind-0 zero words + 218 packed nonces
/// totaling 1,496 bits = 1,448 main + 48 header), and 1,732 kept 8-byte aligned data words (`13,856 B`).
/// Total physical front: `14,045 B` (`0` zero pad bits).
pub fn wire_diet_layout() -> Vec<WireWord> {
    let sh = &PB;
    let widths = chain_widths();
    let mut nonce = 0usize;
    let mut v: Vec<WireWord> = front_words_b(sh)
        .iter()
        .map(|x| {
            x.as_ref().map_or(WireWord::Data, |n| {
                let b = widths[nonce].unwrap_or_else(|| wire_nonce_bits(n));
                nonce += 1;
                WireWord::Nonce(b)
            })
        })
        .collect();
    // Header constants: magic (word 0), b=1 (word 1), n=2^17 (word 2)
    assert_eq!((v[0], v[1], v[2]), (WireWord::Data, WireWord::Data, WireWord::Data));
    v[0] = WireWord::Const(u64::from_le_bytes(MAGIC_B));
    v[1] = WireWord::Const(1);
    v[2] = WireWord::Const(1u64 << sh.log_blocks);
    // RF8: `accIn.pt` is zero in every shape-B header (the points are committed stream cells): its 86 words (header
    // bytes 120 … 808, after `vk`, which stays on the wire) are not sent; `accIn.y` (`y_A`) is
    if crate::params::B_ACC8 {
        let (lo, n) = (crate::params::ACC_LANE0, crate::params::ACC_LANES);
        assert_eq!((8 * lo, 8 * (lo + n) + 16), (120, sh.hdr_len()));
        for w in &mut v[lo..lo + n] {
            assert_eq!(*w, WireWord::Data);
            *w = WireWord::Zero;
        }
    }
    // F2-cz: two message words every honest shape-B proof fixes, located by schedule item (not by index):
    // - copy: §6.4a's first round message (the typed zerocheck's round 0, the first `E(2)` of part `6.4ty`) sends
    //   `(c₁, c₂)` of an eq-mode `R(2, 2)`; in characteristic 2 with every gate satisfied `c₂ = c₁` identically, so
    //   `c₂`'s two words copy `c₁`'s (as `l10`'s DIET-Wire rule 3);
    // - zero: level 0's high part (`E(fold)` of part `6.6L0`, `fold = 6`) ends with the folded lane's top coefficient
    //   (degree `2^m + 5`), which only stack slot 63 (all six fold bits set) feeds; shape B occupies slots `< 43`, so
    //   it is `0` (as `l10`'s rule 4 for the slot-31 coefficient of the 5-fold, 26-lane shape).
    // A cheating prover gains nothing: the verifier reads the expanded front, i.e. it accepts a subset of the proofs
    // the uncompressed encoding accepted.
    let mut w = sh.hdr_len() / 8;
    let (mut did_zc0, mut did_l0hi) = (false, false);
    // C294 (logCap 2^120 release): the last instance round of checkpoint layers 2 and 3 is an `E(2)` at logical words
    // 527 and 674 whose two coefficients every honest proof leaves zero (the eight-index segment selector repeats the
    // four physical checkpoints, so `Ride::eq_round` gets `[value, 0, 0]` and emits the two higher coefficients
    // directly); they are not sent (Lean `ShortFrontBDef.frontSpec`, entries 178 and 234 are `(1, 4)`).
    // Q20 (20 quadratic position rounds, two words fewer each, 9 before the first word and 18 before the second)
    // moves them to logical words 527 and 674.
    const ZERO_E2_WORDS: [usize; 2] = [527, 674];
    let mut zero_e2 = 0usize;
    for (name, items) in fixed_parts_b(sh) {
        for it in &items {
            let n_words = match *it {
                Item::E(n) => 2 * n,
                Item::K(n) => n,
                Item::Cap(i) => sh.levels[i].cap_bytes() / 8,
                Item::G(_) => 1,
                Item::D(_) | Item::B | Item::Open(_) => 0,
            };
            match (name.as_str(), *it) {
                // RF7: the zerocheck's round 0 rides a sponge round (its message is the sum of two); no copy
                ("6.4ty", Item::E(2)) if !did_zc0 && !crate::params::B_RIDE7 => {
                    assert_eq!(&v[w..w + 4], &[WireWord::Data; 4]);
                    v[w + 2] = WireWord::Copy(w);
                    v[w + 3] = WireWord::Copy(w + 1);
                    did_zc0 = true;
                }
                ("6.6L0", Item::E(n)) if n == sh.levels[0].fold && !did_l0hi => {
                    assert!(sh.lanes < 1 << sh.levels[0].fold, "the top fold slot (all fold bits set) is empty");
                    let hi = w + 2 * (n - 1);
                    assert_eq!(&v[hi..hi + 2], &[WireWord::Data; 2]);
                    v[hi] = WireWord::Zero;
                    v[hi + 1] = WireWord::Zero;
                    did_l0hi = true;
                }
                (_, Item::E(2)) if crate::params::B_ACC8 && ZERO_E2_WORDS.contains(&w) => {
                    assert_eq!(&v[w..w + 4], &[WireWord::Data; 4]);
                    for x in &mut v[w..w + 4] {
                        *x = WireWord::Zero;
                    }
                    zero_e2 += 1;
                }
                _ => {}
            }
            w += n_words;
        }
    }
    assert!((did_zc0 || crate::params::B_RIDE7) && did_l0hi && w == v.len());
    assert_eq!(zero_e2, if crate::params::B_ACC8 { ZERO_E2_WORDS.len() } else { 0 });
    v
}

/// Exact `(arg, width)` slot table for all logical words in DIET-Wire v2 (matching Lean `ShortFrontBDef.frontSlots`):
/// - `width = 65`: constant 64-bit word `arg`
/// - `width = 0`: constant zero word
/// - `1..=64`: little-endian bit field of `width` bits at bit offset `arg` in the physical wire front.
pub fn wire_diet_slots() -> Vec<(u64, usize)> {
    let l = wire_diet_layout();
    let mut data_idx = vec![usize::MAX; l.len()];
    let mut n_data = 0usize;
    let mut total_bits = 0usize;
    for (k, w) in l.iter().enumerate() {
        match *w {
            WireWord::Data => {
                data_idx[k] = n_data;
                n_data += 1;
            }
            WireWord::Nonce(b) => total_bits += b,
            _ => {}
        }
    }
    let main_bits = total_bits - WIRE_HDR_NONCE_BITS;
    let stream_bit_base = 64 * (1 + n_data);
    let mut bit = 0usize;
    l.iter()
        .enumerate()
        .map(|(k, w)| match *w {
            WireWord::Data => (64 * (1 + data_idx[k]) as u64, 64),
            WireWord::Const(val) => (val, 65),
            WireWord::Zero => (0, 0),
            WireWord::Copy(src) => {
                assert_ne!(data_idx[src], usize::MAX, "Copy source must be a Data word");
                (64 * (1 + data_idx[src]) as u64, 64)
            }
            WireWord::Nonce(0) => (0, 0),
            WireWord::Nonce(b) => {
                let off = if bit < main_bits {
                    assert!(bit + b <= main_bits, "nonce must not straddle the main/header bit boundary");
                    stream_bit_base + bit
                } else {
                    8 + (bit - main_bits)
                };
                bit += b;
                (off as u64, b)
            }
        })
        .collect()
}

/// DIET-Wire v2 front length: 8-byte dispatch/tail-nonce prefix + 8 bytes per kept data word + main nonce stream.
pub fn wire_diet_len() -> usize {
    let l = wire_diet_layout();
    let data = l.iter().filter(|w| **w == WireWord::Data).count();
    let bits: usize = l.iter().map(|w| if let WireWord::Nonce(b) = w { *b } else { 0 }).sum();
    let main_bits = bits - WIRE_HDR_NONCE_BITS;
    8 + 8 * data + main_bits.div_ceil(8)
}

/// Pack logical front (`PB_COMPACT_FRONT` bytes) to DIET-Wire v2 front (`wire_diet_len()` bytes).
pub fn pack_wire(front: &[u8]) -> Vec<u8> {
    let l = wire_diet_layout();
    assert_eq!(front.len(), 8 * l.len());
    let total_bits: usize = l.iter().map(|w| if let WireWord::Nonce(b) = w { *b } else { 0 }).sum();
    let main_bits = total_bits - WIRE_HDR_NONCE_BITS;
    let mut out = Vec::with_capacity(wire_diet_len());
    // Reserve 8-byte prefix: byte 0 = 0x53 (isS), bytes 1..7 = final 48 nonce bits, byte 7 = 0x03 (isB)
    out.extend_from_slice(&[0x53, 0, 0, 0, 0, 0, 0, 0x03]);
    let (mut acc, mut nbits, mut stream) = (0u128, 0usize, Vec::new());
    let (mut hdr_acc, mut hdr_nbits) = (0u64, 0usize);
    let mut bit = 0usize;
    for (k, w) in l.iter().enumerate() {
        let word = &front[8 * k..8 * k + 8];
        match *w {
            WireWord::Data => out.extend_from_slice(word),
            WireWord::Const(val) => {
                assert_eq!(word, &val.to_le_bytes(), "DIET-Wire v2 const word {k} mismatch");
            }
            WireWord::Zero => assert_eq!(word, &[0u8; 8], "DIET-Wire v2 zero word {k} is nonzero"),
            WireWord::Copy(src) => {
                assert_eq!(word, &front[8 * src..8 * src + 8], "DIET-Wire v2 copy word {k} != word {src}");
            }
            WireWord::Nonce(b) => {
                let v = u64::from_le_bytes(word.try_into().unwrap());
                assert!(b >= 64 || v >> b == 0, "DIET-Wire v2 nonce overflow at logical word {k}: {v:#x} in {b} bits");
                if bit < main_bits {
                    assert!(bit + b <= main_bits, "nonce crosses main/header split");
                    acc |= (v as u128) << nbits;
                    nbits += b;
                    while nbits >= 8 {
                        stream.push(acc as u8);
                        acc >>= 8;
                        nbits -= 8;
                    }
                } else {
                    hdr_acc |= v << hdr_nbits;
                    hdr_nbits += b;
                }
                bit += b;
            }
        }
    }
    assert_eq!(hdr_nbits, WIRE_HDR_NONCE_BITS, "header nonce bits must be exact");
    out[1..7].copy_from_slice(&hdr_acc.to_le_bytes()[..6]);
    if nbits > 0 {
        stream.push(acc as u8);
    }
    out.extend_from_slice(&stream);
    assert_eq!(out.len(), wire_diet_len());
    out
}

/// Unpack DIET-Wire v2 front back to the logical front; `None` if length/tags are wrong or trailing pad bits nonzero.
pub fn unpack_wire(wire: &[u8]) -> Option<Vec<u8>> {
    let l = wire_diet_layout();
    if wire.len() != wire_diet_len() || wire[0] != 0x53 || wire[7] != 0x03 {
        return None;
    }
    let data = 8 * l.iter().filter(|w| **w == WireWord::Data).count();
    let total_bits: usize = l.iter().map(|w| if let WireWord::Nonce(b) = w { *b } else { 0 }).sum();
    let main_bits = total_bits - WIRE_HDR_NONCE_BITS;
    let (mut d, stream) = (&wire[8..8 + data], &wire[8 + data..]);
    let hdr_bytes = &wire[1..7];
    let mut out = Vec::with_capacity(8 * l.len());
    let mut bit = 0usize;
    for w in &l {
        match *w {
            WireWord::Data => {
                out.extend_from_slice(&d[..8]);
                d = &d[8..];
            }
            WireWord::Const(val) => out.extend_from_slice(&val.to_le_bytes()),
            WireWord::Zero => out.extend_from_slice(&[0u8; 8]),
            WireWord::Copy(src) => {
                let s = 8 * src;
                let word: [u8; 8] = out[s..s + 8].try_into().unwrap();
                out.extend_from_slice(&word);
            }
            WireWord::Nonce(b) => {
                let mut v = 0u64;
                if bit < main_bits {
                    for j in 0..b {
                        let at = bit + j;
                        v |= u64::from((stream[at / 8] >> (at % 8)) & 1) << j;
                    }
                } else {
                    let hbit = bit - main_bits;
                    for j in 0..b {
                        let at = hbit + j;
                        v |= u64::from((hdr_bytes[at / 8] >> (at % 8)) & 1) << j;
                    }
                }
                bit += b;
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    if (main_bits..8 * stream.len()).any(|at| (stream[at / 8] >> (at % 8)) & 1 == 1) {
        return None;
    }
    Some(out)
}
