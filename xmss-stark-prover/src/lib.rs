//! Proofs of XMSS / XMSS^MT signature verification, with leanVM's Keccak-f GKR prover and WHIR
//! (vendored in `third_party/leanvm-prover`).
//!
//! [`prove_batch`] turns the verification of one or more signatures into a batch of Keccak-f\[1600\]
//! permutations (one per `PRF`, `F` and `H` call with SHAKE128 and `n = 32`), proves the batch with a GKR
//! reduction over GF(2^128), checks the wiring between the permutations (every digest feeds the next hash, or
//! is a public root) with one sumcheck, and opens the committed stack with WHIR. [`verify_batch`] checks it
//! against the public [`Statement`]s. No recursion yet: the verifier reads every statement.
//!
//! The leaf index, the randomness `R` and every layer's root are public, so every chain's length and every
//! address is too; the WOTS+ signatures and authentication paths are private.
//!
//! [`VerifierShape`] counts the hash evaluations of a fixed-shape verifier circuit (all chains run to 15
//! steps), the model `docs/decisions/0001-xmss-parameter-set.md` uses.

#![warn(missing_docs)]

mod circuit;
mod proof;
mod shake;
mod wiring;

pub use proof::{
    Error, Proof, ProveTimings, Statement, prove, prove_batch, prove_filled, verify, verify_batch,
};

use xmss_signer::{HashFunction, Params};

/// Hash evaluations performed by one fixed-shape verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VerifierShape {
    /// `PRF` calls: two per chain step, three per tree or L-tree node.
    pub prf: u64,
    /// `F` calls: one per chain step.
    pub f: u64,
    /// `H` calls: one per L-tree and authentication-path node.
    pub h: u64,
    /// Keccak-f[1600] permutations, for the SHAKE sets (`None` for SHA-2).
    pub keccak_permutations: Option<u64>,
}

impl VerifierShape {
    /// The shape for `params` and a message of `msg_len` bytes.
    pub fn new(params: Params, msg_len: usize) -> Self {
        let len = params.wots_len() as u64;
        let layers = params.layers() as u64;
        let hp = params.tree_height() as u64;
        let chain_steps = len * 15;
        // An L-tree over `len` leaves has `len - 1` internal nodes.
        let tree_nodes = (len - 1) + hp;

        let prf = layers * (2 * chain_steps + 3 * tree_nodes);
        let f = layers * chain_steps;
        let h = layers * tree_nodes;

        let keccak_permutations = keccak_rate(params.hash()).map(|rate| {
            let n = params.n();
            // SHAKE pads with at least one byte.
            let blocks = |input: usize| (input + 1).div_ceil(rate) as u64;
            // Inputs are toByte(X, n) || KEY || M.
            let prf_perms = blocks(2 * n + 32);
            let f_perms = blocks(3 * n);
            let h_perms = blocks(4 * n);
            // H_msg: toByte(2, n) || R || root || toByte(idx, n) || M.
            let hmsg_perms = blocks(4 * n + msg_len);
            prf * prf_perms + f * f_perms + h * h_perms + hmsg_perms
        });
        VerifierShape {
            prf,
            f,
            h,
            keccak_permutations,
        }
    }
}

/// SHAKE rate in bytes, or `None` for SHA-2.
fn keccak_rate(hash: HashFunction) -> Option<usize> {
    match hash {
        HashFunction::Shake128 => Some(168),
        HashFunction::Shake256 | HashFunction::Shake256_256 => Some(136),
        HashFunction::Sha2_256 | HashFunction::Sha2_512 => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use xmss_signer::params::*;

    #[test]
    fn chosen_parameter_set() {
        // XMSSMT-SHAKE_40/2_256 with a 32-byte message (a digest).
        let s = VerifierShape::new(XMSSMT_SHAKE_40_2_256, 32);
        assert_eq!(s.f, 2 * 67 * 15);
        assert_eq!(s.h, 2 * (66 + 20));
        assert_eq!(s.prf, 2 * (2 * 67 * 15 + 3 * (66 + 20)));
        // Every n = 32 SHAKE128 call is one permutation; H_msg is one more.
        assert_eq!(s.keccak_permutations, Some(s.prf + s.f + s.h + 1));
        assert_eq!(s.keccak_permutations, Some(6719));
    }

    #[test]
    fn candidates_ordering() {
        let p = |params| VerifierShape::new(params, 32).keccak_permutations.unwrap();
        assert_eq!(p(XMSSMT_SHAKE_40_4_256), 13277);
        assert_eq!(p(XMSSMT_SHAKE_60_3_256), 10078);
        assert!(p(XMSSMT_SHAKE_40_2_256) < p(XMSSMT_SHAKE_60_3_256));
        // n = 64 needs two SHAKE256 blocks per call.
        assert!(p(XMSSMT_SHAKE_40_2_512) > 3 * p(XMSSMT_SHAKE_40_2_256));
        assert_eq!(
            VerifierShape::new(XMSSMT_SHA2_40_2_256, 32).keccak_permutations,
            None
        );
    }
}
