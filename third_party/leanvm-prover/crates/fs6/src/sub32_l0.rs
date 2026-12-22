//! Mask-parameterized `Subfield32` L0 half-slot wire codec for the 43-word Shape-B leaf.
//!
//! Drop-in module for `crates/fs6/src/sub32_l0.rs` (zero external dependencies beyond `std`).
//!
//! Wire convention (matching `r3core::open6::commit0_impl` and `Lvm6.CompactB`):
//! - Raw authenticated L0 row has `L0_LANES = 43` little-endian `u64` words (`344` bytes).
//! - Word index `k in 0..43` (`raw[8*k .. 8*k+8]`) stores the L0 Reed-Solomon evaluation of
//!   stack half-slot `slot = 42 - k` (descending `42, 41, ..., 0`).
//! - Because L0 evaluates over the `GF(2^32)` additive subspace `Lvm6.Subfield32` (`ht_0 <= 32`):
//!   - If half-slot `slot` is identically zero (`(zero_mask >> slot) & 1 != 0`), every L0 codeword
//!     evaluation in word `k = 42 - slot` is `0u64` -> `0` bytes on the wire (`-8 B` per query).
//!   - Otherwise, if every witness word of half-slot `slot` lies in `GF(2^32)`
//!     (`(sub32_mask >> slot) & 1 != 0`), every L0 codeword evaluation lies in `GF(2^32)`
//!     (`(contract(w) >> 32) == 0`) -> `4` little-endian bytes `(contract(w) as u32)` on the wire
//!     (`-4 B` per query).
//!   - Otherwise -> `8` little-endian bytes raw (`w.to_le_bytes()`).
//!
//! `BASIS` and `INVERSE` are bit-identical to `verifier::subdomain::{BASIS, INVERSE}` and
//! `Lvm6.Subfield32.coordinates` (`Subfield32Domain.lean`).

use std::sync::OnceLock;

/// Number of stack half-slots in the authenticated Shape-B row, including zeros.
pub const L0_LANES: usize = 43;
pub use keccak256::TERMINAL_RAW_WORDS;
/// Raw authenticated L0 leaf size in bytes (`43 * 8 = 344 B`).
pub const L0_RAW_BYTES: usize = 8 * L0_LANES;
/// Bitmask of valid half-slot indices `0..43`.
pub const L0_VALID_MASK: u64 = (1u64 << L0_LANES) - 1;

/// The plane lane (the sixteen bit planes as one `GF(2^32)` word a row): half-slot 32, leaf word 10.
pub const PB_L0_W_SLOT: usize = 32;
/// The zero half-slots above the plane lane, `33 … 42`: leaf words `0 ..= 9`. With the `24 B` zero prefix of a
/// terminal leaf query (`keccak256::TERMINAL_PAD`) they complete the query's first Keccak block, which is then the same
/// for every leaf.
pub const PB_L0_ZERO_MASK: u64 = 0x3FF << 33;
/// The dead checkpoint half-slots that hold nothing (`13 … 21`; half-slots `22 … 24` take `com` pages).
pub const PB_L0_DEAD_MASK: u64 = 0x1ff << 13;
/// Every half-slot that is zero in the committed stack and is not sent (Lean `CompactBVerify.L0Sub32.expandL0Row`).
/// Everything that depends on the zero lanes is derived from this mask: the wire row, the terminal encoder's
/// columns ([`PB_L0_LIVE_WORDS`]), the keyed leaf hash and the placement's empty half-slots.
pub const WIRE_ZERO_MASK: u64 = PB_L0_ZERO_MASK | PB_L0_DEAD_MASK;
pub const PB_L0_SUB32_MASK: u64 = 1 << PB_L0_W_SLOT;
pub const PB_L0_LIVE_WORDS: usize = L0_LANES - WIRE_ZERO_MASK.count_ones() as usize;
/// A compact terminal row: the live words.
pub const PB_L0_LIVE_BYTES: usize = 8 * PB_L0_LIVE_WORDS;
const _: () = assert!(
    8 * PB_L0_ZERO_MASK.count_ones() as usize + keccak256::TERMINAL_PAD + 32 == keccak256::RATE
        && PB_L0_ZERO_MASK == L0_VALID_MASK & !((1 << (PB_L0_W_SLOT + 1)) - 1)
        && PB_L0_ZERO_MASK & PB_L0_DEAD_MASK == 0,
    "the half-slots above the plane lane are zero and fill the first block of a leaf query"
);

const _: () = {
    let mut i = 0;
    let mut seen = 0u64;
    while i < keccak256::TERMINAL_RAW_WORDS.len() {
        let raw = keccak256::TERMINAL_RAW_WORDS[i];
        if i > 0 { assert!(keccak256::TERMINAL_RAW_WORDS[i-1] < raw); }
        seen |= 1 << (L0_LANES - 1 - raw);
        i += 1;
    }
    assert!(seen == L0_VALID_MASK & !WIRE_ZERO_MASK);
};

/// Number of bytes omitted per unique L0 leaf row for `(zero_mask, sub32_mask)`.
/// If a bit is set in both masks, `zero_mask` takes precedence (`8` bytes omitted, not `12`).
pub const fn omitted_bytes(zero_mask: u64, sub32_mask: u64) -> usize {
    let z = zero_mask & L0_VALID_MASK;
    let s = (sub32_mask & L0_VALID_MASK) & !z;
    8 * (z.count_ones() as usize) + 4 * (s.count_ones() as usize)
}

/// Number of wire bytes emitted per unique L0 leaf row for `(zero_mask, sub32_mask)`.
pub const fn wire_bytes(zero_mask: u64, sub32_mask: u64) -> usize {
    L0_RAW_BYTES - omitted_bytes(zero_mask, sub32_mask)
}

/// Configured Shape-B L0 omitted bytes per unique leaf row.
pub const PB_L0_OMIT_SUB32: usize = omitted_bytes(WIRE_ZERO_MASK, PB_L0_SUB32_MASK);
/// Configured Shape-B L0 wire bytes per unique leaf row.
pub const PB_L0_WIRE_SUB32: usize = wire_bytes(WIRE_ZERO_MASK, PB_L0_SUB32_MASK);

/// First 32 basis vectors of `Lvm6.Subfield32` (`GF(2^32) ⊂ GF(2^64)`), matching `verifier::subdomain::BASIS[..32]`.
pub const BASIS32: [u64; 32] = [
    0x0000000000000001, 0xb8c446ceee050a0a, 0xe59371a0b19f7702, 0x5c79d7311f0ac950,
    0x58ac9a23d208ac45, 0x507db9592f84844d, 0xad24c1983a866600, 0x5e15840fbae936c3,
    0xfcc2ab3699fc7c7d, 0x199a05ca03006052, 0xaf54807df1cabd91, 0x5eb72afd85025c89,
    0xae2f2da36409dd9a, 0xfb20ee9b22f7def3, 0xe9584eecc4a45719, 0x1e04433d5888d53b,
    0x4136253abfe763cc, 0xa00c96c8f614b0f7, 0x1dd8ddac15ac67a8, 0x405b386955231e9e,
    0xfe07faf285508130, 0x0bf4d53553e22d10, 0xec0bb6c37bfb4031, 0xb398486973503bc7,
    0xbf0c6b463a3ced69, 0x1f51dad88c98fb65, 0x05b339124a4e88f3, 0x42ecedebb5f2ae41,
    0x4acae9d1a60e1a70, 0xa125d8e2afb19a15, 0x0d5c41f1e166752e, 0x0b297761883bf096,
];

/// Inverse GF(2)-linear map `GF(2^64) -> (GF(2^32) x GF(2^32))`, matching `verifier::subdomain::INVERSE`.
pub const INVERSE64: [u64; 64] = [
    0x0000000000000001, 0x0000000100000000, 0xbdd9e32600000002, 0x4a9daaefdc0ceaf5,
    0xdd3821a1953b55de, 0x70645ecb1dcf6ffb, 0x3b8244a0e0c8bd96, 0x68be7ef777048940,
    0x232a9db8d17cfdee, 0x33ae9a4646553b70, 0x6f34edc9675d348c, 0x8306304dde69db92,
    0x44bbaf9da1b34c23, 0xf0b175a789775f3a, 0x03b4a54246ddc7f7, 0x6b806a8707694a84,
    0xe3ffd00cd700d50e, 0xcf7b5b5160408ca1, 0x8666503839499a1b, 0xc0126955ab738cc9,
    0x2156cb08279bfe13, 0xa893a59142ad9610, 0x4f237c35f698679b, 0x40f3df079e46f86a,
    0xc03e769781e7be0e, 0x6c4d59b627c3c197, 0x507da087d89ab36c, 0x140ed69fa0fb410e,
    0x1d96362e281dad3e, 0xdfa2929b3b2c6c5c, 0xe72928cf18fa098f, 0xac0091c169ed7d27,
    0x6d6cfba7ffbe0f3b, 0x503afd9edad9f74e, 0xe52ff850a075fb3c, 0x44bb23f96de0dc19,
    0xa0a9b6ac897647f2, 0x5d580c72e6ec41e1, 0xf9c30596bab018e4, 0xbab2cda654392795,
    0x21a9c479d2dab7f5, 0xb0910193435388f2, 0x09d14fbbc69d2f9f, 0x215590ad13a29f76,
    0xfa3da77742ab215a, 0xfa439d8653c46257, 0xd49eaed7533817b5, 0x312c86410e827117,
    0xfb60be5462590c82, 0x86b427ff517e5011, 0xf8fdb176aad76347, 0x5cee600556444e55,
    0x792ae9f8b9dcc00a, 0x0d4ac540f255d3f0, 0x51d6e8a21a958a80, 0x656d250aa3add144,
    0x6fa1462ccada4a14, 0xb6636454df428c58, 0xbcc9553bcb79e411, 0xffc4b71cde2d86cf,
    0x903c7d6958364281, 0x7b3de32c87c7d66b, 0x92af9beef67bc658, 0x249bdf9582e01b65,
];

fn make_table4(b: &[u64; 32]) -> [[u64; 256]; 4] {
    let mut out = [[0u64; 256]; 4];
    for (i, row) in out.iter_mut().enumerate() {
        for j in 1usize..256 {
            row[j] = row[j & (j - 1)] ^ b[8 * i + j.trailing_zeros() as usize];
        }
    }
    out
}

fn make_table8(b: &[u64; 64]) -> [[u64; 256]; 8] {
    let mut out = [[0u64; 256]; 8];
    for (i, row) in out.iter_mut().enumerate() {
        for j in 1usize..256 {
            row[j] = row[j & (j - 1)] ^ b[8 * i + j.trailing_zeros() as usize];
        }
    }
    out
}

/// Expand a 32-bit `Subfield32` coordinate into `GF(2^64)` (`== Lvm6.Subfield32.encode (v as Nat)`).
#[inline]
pub fn expand32(v: u32) -> u64 {
    static T: OnceLock<[[u64; 256]; 4]> = OnceLock::new();
    let t = T.get_or_init(|| make_table4(&BASIS32));
    let bs = v.to_le_bytes();
    t[0][bs[0] as usize] ^ t[1][bs[1] as usize] ^ t[2][bs[2] as usize] ^ t[3][bs[3] as usize]
}

/// Contract a `GF(2^64)` element into `(lo: GF(2^32), hi: GF(2^32))` coordinates.
/// The element belongs to `GF(2^32)` if and only if `(contract64(w) >> 32) == 0`.
#[inline]
pub fn contract64(w: u64) -> u64 {
    static T: OnceLock<[[u64; 256]; 8]> = OnceLock::new();
    let t = T.get_or_init(|| make_table8(&INVERSE64));
    let bs = w.to_le_bytes();
    t[0][bs[0] as usize]
        ^ t[1][bs[1] as usize]
        ^ t[2][bs[2] as usize]
        ^ t[3][bs[3] as usize]
        ^ t[4][bs[4] as usize]
        ^ t[5][bs[5] as usize]
        ^ t[6][bs[6] as usize]
        ^ t[7][bs[7] as usize]
}

/// Contract a `GF(2^64)` word expected to lie in `GF(2^32)`; returns `None` if outside `GF(2^32)`.
#[inline]
pub fn try_contract32(w: u64) -> Option<u32> {
    let c = contract64(w);
    if (c >> 32) == 0 { Some(c as u32) } else { None }
}

/// Pack a 344-byte raw L0 row into `out` using explicit `(zero_mask, sub32_mask)`.
/// Panics if any masked slot violates its zero or `GF(2^32)` invariant.
pub fn pack_l0_row_with_masks(raw_464: &[u8], out: &mut Vec<u8>, zero_mask: u64, sub32_mask: u64) {
    assert_eq!(raw_464.len(), L0_RAW_BYTES, "L0 row must be {L0_RAW_BYTES} bytes");
    let z = zero_mask & L0_VALID_MASK;
    let s = (sub32_mask & L0_VALID_MASK) & !z;
    let start_len = out.len();
    for k in 0..L0_LANES {
        let slot = (L0_LANES - 1) - k;
        let bit = 1u64 << slot;
        let off = 8 * k;
        let w = u64::from_le_bytes(raw_464[off..off + 8].try_into().unwrap());
        if (z & bit) != 0 {
            assert_eq!(w, 0, "L0 slot {slot} (word {k}) expected zero by zero_mask, got {w:#018x}");
        } else if (s & bit) != 0 {
            let c = try_contract32(w).unwrap_or_else(|| {
                panic!(
                    "L0 slot {slot} (word {k}) expected GF(2^32) by sub32_mask, got {w:#018x} (contract={:#018x})",
                    contract64(w)
                )
            });
            out.extend_from_slice(&c.to_le_bytes());
        } else {
            out.extend_from_slice(&raw_464[off..off + 8]);
        }
    }
    let written = out.len() - start_len;
    debug_assert_eq!(written, wire_bytes(z, s));
}

/// Expand a compact L0 wire row back into the exact 344-byte raw authenticated L0 leaf row.
/// Mirror of the Lean `L0Sub32.expandL0Row` verifier decoder.
pub fn expand_l0_row_with_masks(wire: &[u8], zero_mask: u64, sub32_mask: u64) -> Vec<u8> {
    let z = zero_mask & L0_VALID_MASK;
    let s = (sub32_mask & L0_VALID_MASK) & !z;
    assert_eq!(wire.len(), wire_bytes(z, s), "unexpected L0 wire row length");
    let mut raw = Vec::with_capacity(L0_RAW_BYTES);
    let mut cur = 0usize;
    for k in 0..L0_LANES {
        let slot = (L0_LANES - 1) - k;
        let bit = 1u64 << slot;
        if (z & bit) != 0 {
            raw.extend_from_slice(&[0u8; 8]);
        } else if (s & bit) != 0 {
            let c = u32::from_le_bytes(wire[cur..cur + 4].try_into().unwrap());
            cur += 4;
            raw.extend_from_slice(&expand32(c).to_le_bytes());
        } else {
            raw.extend_from_slice(&wire[cur..cur + 8]);
            cur += 8;
        }
    }
    debug_assert_eq!(cur, wire.len());
    debug_assert_eq!(raw.len(), L0_RAW_BYTES);
    raw
}

/// Pack using the compiled Shape-B constants (`WIRE_ZERO_MASK`, `PB_L0_SUB32_MASK`).
#[inline]
pub fn pack_l0_row(raw_464: &[u8], out: &mut Vec<u8>) {
    pack_l0_row_with_masks(raw_464, out, WIRE_ZERO_MASK, PB_L0_SUB32_MASK);
}

/// Expand using the compiled Shape-B constants (`WIRE_ZERO_MASK`, `PB_L0_SUB32_MASK`).
#[inline]
pub fn expand_l0_row(wire: &[u8]) -> Vec<u8> {
    expand_l0_row_with_masks(wire, WIRE_ZERO_MASK, PB_L0_SUB32_MASK)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn next_u64(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    fn make_valid_row(seed: u64, zero_mask: u64, sub32_mask: u64) -> Vec<u8> {
        let mut st = seed | 1;
        let z = zero_mask & L0_VALID_MASK;
        let s = (sub32_mask & L0_VALID_MASK) & !z;
        let mut raw = Vec::with_capacity(L0_RAW_BYTES);
        for k in 0..L0_LANES {
            let slot = (L0_LANES - 1) - k;
            let bit = 1u64 << slot;
            let w = if (z & bit) != 0 {
                0u64
            } else if (s & bit) != 0 {
                expand32(next_u64(&mut st) as u32)
            } else {
                next_u64(&mut st)
            };
            raw.extend_from_slice(&w.to_le_bytes());
        }
        raw
    }

    #[test]
    fn basis_and_inverse_are_exact_inverses() {
        for i in 0..32 {
            let w = expand32(1u32 << i);
            assert_eq!(w, BASIS32[i]);
            assert_eq!(try_contract32(w), Some(1u32 << i));
        }
        let mut st = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..2048 {
            let v = next_u64(&mut st) as u32;
            let w = expand32(v);
            assert_eq!(try_contract32(w), Some(v));
        }
    }

    #[test]
    fn pack_expand_roundtrip_all_mask_patterns() {
        let cases: &[(u64, u64)] = &[
            (0, 0),
            (0, ((1u64 << 28) - 1) << 32),
            (0, 0x0003_fffe_0000_0000),
            (0x5, 0x0fff_ffff_0000_00ff),
            (L0_VALID_MASK, 0),
            (0, L0_VALID_MASK),
            (0x0aaa_aaaa_aaaa_aaaa, 0x0555_5555_5555_5555),
            (0, 0x00fc_00f0_0000_0000),
            (WIRE_ZERO_MASK, PB_L0_SUB32_MASK),
        ];
        assert_eq!((PB_L0_OMIT_SUB32, PB_L0_WIRE_SUB32), (156, 188));
        let raw = make_valid_row(7, WIRE_ZERO_MASK, PB_L0_SUB32_MASK);
        let mut wire = Vec::new();
        pack_l0_row(&raw, &mut wire);
        let plane = u64::from_le_bytes(raw[80..88].try_into().unwrap());
        assert_eq!(wire[..4], try_contract32(plane).unwrap().to_le_bytes());
        assert_eq!(wire[4..84], raw[88..168]);
        assert_eq!(wire[84..], raw[240..]);
        assert_eq!(raw[..80], [0; 80]);
        assert_eq!(raw[168..240], [0; 72]);
        assert_eq!(expand_l0_row(&wire), raw);
        assert_eq!(wire_bytes(0, 0x00fc_00f0_0000_0000), 328);
        for (idx, &(zm, sm)) in cases.iter().enumerate() {
            for trial in 0..8u64 {
                let raw = make_valid_row(0x1234_5678_9abc_def0 ^ ((idx as u64) << 16) ^ trial, zm, sm);
                let mut wire = Vec::new();
                pack_l0_row_with_masks(&raw, &mut wire, zm, sm);
                assert_eq!(wire.len(), wire_bytes(zm, sm));
                let restored = expand_l0_row_with_masks(&wire, zm, sm);
                assert_eq!(restored, raw);
            }
        }
    }

    #[test]
    #[should_panic(expected = "expected GF(2^32)")]
    fn rejects_non_subfield32_word_in_masked_slot() {
        // Slot 42 -> word k = 0; value 2 = BASIS[32] lies outside GF(2^32).
        let sm = 1u64 << (L0_LANES - 1);
        let mut raw = make_valid_row(42, 0, sm);
        raw[0..8].copy_from_slice(&2u64.to_le_bytes());
        let mut wire = Vec::new();
        pack_l0_row_with_masks(&raw, &mut wire, 0, sm);
    }

    #[test]
    #[should_panic(expected = "expected zero")]
    fn rejects_nonzero_word_in_zero_masked_slot() {
        let zm = 1u64 << 0; // Slot 0 -> word k = L0_LANES - 1
        let mut raw = make_valid_row(99, zm, 0);
        raw[8 * (L0_LANES - 1)..8 * L0_LANES].copy_from_slice(&1u64.to_le_bytes());
        let mut wire = Vec::new();
        pack_l0_row_with_masks(&raw, &mut wire, zm, 0);
    }
}
