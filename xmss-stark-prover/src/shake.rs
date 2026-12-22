//! `H_msg` for the SHAKE sets with `n = 32`, outside the proof: the verifier computes it from public data.

use primitives::hash::{STATE_LANES, keccak_f};
use xmss_signer::{HashFunction, Params};

/// The sponge rate in bytes: SHAKE128 168, SHAKE256 136.
pub(crate) fn rate(params: Params) -> usize {
    match params.hash() {
        HashFunction::Shake128 => 168,
        HashFunction::Shake256_256 => 136,
        other => panic!("not a one-permutation SHAKE set: {other:?}"),
    }
}

/// SHAKE with `rate` (168: SHAKE128, 136: SHAKE256) of `data`, its first 32 bytes.
fn shake_32(rate: usize, data: &[u8]) -> [u8; 32] {
    let mut s = [0u64; STATE_LANES];
    let absorb = |s: &mut [u64; STATE_LANES], block: &[u8]| {
        for (lane, chunk) in s.iter_mut().zip(block.chunks_exact(8)) {
            *lane ^= u64::from_le_bytes(chunk.try_into().unwrap());
        }
        keccak_f(s);
    };
    let mut chunks = data.chunks_exact(rate);
    for chunk in &mut chunks {
        absorb(&mut s, chunk);
    }
    let rest = chunks.remainder();
    let mut block = vec![0u8; rate];
    block[..rest.len()].copy_from_slice(rest);
    block[rest.len()] ^= 0x1f;
    block[rate - 1] ^= 0x80;
    absorb(&mut s, &block);
    let mut out = [0u8; 32];
    for (chunk, lane) in out.chunks_exact_mut(8).zip(s) {
        chunk.copy_from_slice(&lane.to_le_bytes());
    }
    out
}

/// `H_msg(R, root, idx, M) = SHAKE(toByte(2, 32) ‖ R ‖ root ‖ toByte(idx, 32) ‖ M, 256)`.
pub(crate) fn h_msg(
    params: Params,
    r: &[u8; 32],
    root: &[u8; 32],
    idx: u64,
    msg: &[u8],
) -> [u8; 32] {
    let mut data = Vec::with_capacity(128 + msg.len());
    let mut prefix = [0u8; 32];
    prefix[31] = 2;
    data.extend_from_slice(&prefix);
    data.extend_from_slice(r);
    data.extend_from_slice(root);
    let mut index = [0u8; 32];
    index[24..].copy_from_slice(&idx.to_be_bytes());
    data.extend_from_slice(&index);
    data.extend_from_slice(msg);
    shake_32(rate(params), &data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shake128_kat() {
        // FIPS 202: SHAKE128("") = 7f9c2ba4e88f827d616045507605853e...
        assert_eq!(
            shake_32(168, b"")[..16],
            [
                0x7f, 0x9c, 0x2b, 0xa4, 0xe8, 0x8f, 0x82, 0x7d, 0x61, 0x60, 0x45, 0x50, 0x76, 0x05,
                0x85, 0x3e
            ]
        );
        // A message spanning two blocks.
        let long = vec![0xa3u8; 200];
        assert_ne!(shake_32(168, &long), shake_32(168, &long[..199]));
        // FIPS 202: SHAKE256("") = 46b9dd2b0ba88d13233b3feb743eeb24...
        assert_eq!(
            shake_32(136, b"")[..8],
            [0x46, 0xb9, 0xdd, 0x2b, 0x0b, 0xa8, 0x8d, 0x13]
        );
    }
}
