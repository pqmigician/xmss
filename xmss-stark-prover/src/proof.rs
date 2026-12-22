//! Proving and verifying a batch of XMSS / XMSS^MT signatures.

use std::cell::Cell;

use keccak_gkr::batch_bench::{batch_instance, commit_stack};
use keccak_gkr::{OutputClaim, Shape, Witness};
use pcs::stack_open::{StackClaim, open_batch_mixed_whir_stacked};
use pcs::whir::config_for_rate;
use primitives::field::F64;
use primitives::transcript::ProverState;
use verifier::{Digest, E, VerifierError};
use xmss_signer::{HashFunction, Params, VerifyingKey};

use crate::circuit::{
    Circuit, DEPTH, LOG_INV_RATE, MIN_ROWS, SLOT_BMA, SLOT_BMB, SLOTS, SigTrace, Use, add_signature,
};
use crate::shake::h_msg;
use crate::wiring::{self, Challenges};

const LABEL: &[u8] = b"xmss-stark-prover/v1";

/// Why proving or verifying failed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// Only the SHAKE sets with `n = 32` are supported (RFC 8391's `*-SHAKE_*_256`, SHAKE128, and
    /// SP 800-208's `*-SHAKE256_*_256`): there every hash is one Keccak-f permutation.
    UnsupportedParams(&'static str),
    /// A signature, public key or statement is malformed, or a signature does not verify.
    InvalidSignature,
    /// The proof does not verify.
    InvalidProof(String),
    /// No signature to prove.
    Empty,
    /// Not even the first signature fits in the requested number of permutations.
    BatchTooSmall,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::UnsupportedParams(name) => write!(f, "unsupported parameter set {name}"),
            Error::InvalidSignature => write!(f, "invalid signature"),
            Error::InvalidProof(why) => write!(f, "invalid proof: {why}"),
            Error::Empty => write!(f, "no signature to prove"),
            Error::BatchTooSmall => write!(f, "the first signature does not fit in the batch"),
        }
    }
}

impl std::error::Error for Error {}

/// What a proof is about: one signature's public data. The WOTS+ signatures and authentication paths
/// stay private; the leaf index, the randomness `R` and every layer's root are public.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Statement {
    /// The parameter set.
    pub params: Params,
    /// The public key's root.
    pub root: [u8; 32],
    /// The public key's `SEED`.
    pub pub_seed: [u8; 32],
    /// The signed message.
    pub message: Vec<u8>,
    /// The signature's leaf index.
    pub index: u64,
    /// The signature's randomness `R`.
    pub randomness: [u8; 32],
    /// The roots of the trees on layers `0 .. d - 1` along the signature's path (empty for XMSS).
    pub layer_roots: Vec<[u8; 32]>,
}

/// A proof that every statement of a batch has a valid signature.
#[derive(Clone, Debug)]
pub struct Proof {
    inner: verifier::Proof,
}

impl Proof {
    /// The proof's encoding.
    pub fn to_bytes(&self) -> Vec<u8> {
        self.inner.to_bytes()
    }

    /// Parses [`Proof::to_bytes`]' encoding.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        verifier::Proof::from_bytes(bytes).map(|inner| Proof { inner })
    }
}

/// Timings of one proof, in seconds.
#[derive(Clone, Copy, Debug, Default)]
pub struct ProveTimings {
    /// Native verification, recording every permutation's input.
    pub trace: f64,
    /// Running the permutations into the GKR witness and the committed stack.
    pub witness: f64,
    /// The WHIR commitment.
    pub commit: f64,
    /// The output claim and the Keccak reduction.
    pub gkr: f64,
    /// The wiring check.
    pub wiring: f64,
    /// The stacked WHIR opening.
    pub open: f64,
    /// Permutations proved (rows), and the batch size they were padded to.
    pub rows: usize,
    /// Instances, a power of two.
    pub instances: usize,
}

fn check_params(params: Params) -> Result<(), Error> {
    let one_permutation = matches!(
        params.hash(),
        HashFunction::Shake128 | HashFunction::Shake256_256
    );
    if !one_permutation || params.n() != 32 {
        return Err(Error::UnsupportedParams(params.name()));
    }
    Ok(())
}

fn n_log_for(rows: usize) -> usize {
    rows.max(MIN_ROWS).next_power_of_two().ilog2() as usize
}

/// The proof's public input: every statement, and the batch's shape.
fn public_input(statements: &[Statement], n_log: usize) -> Digest {
    let mut data = Vec::new();
    for word in [n_log, DEPTH, LOG_INV_RATE, statements.len()] {
        data.extend_from_slice(&(word as u64).to_le_bytes());
    }
    for s in statements {
        data.push(s.params.variant() as u8);
        data.extend_from_slice(&s.params.oid().to_be_bytes());
        // Custom sets all have OID 0: bind the heights too.
        data.push(s.params.hash() as u8);
        data.extend_from_slice(&s.params.height().to_le_bytes());
        data.extend_from_slice(&s.params.layers().to_le_bytes());
        data.extend_from_slice(&s.root);
        data.extend_from_slice(&s.pub_seed);
        data.extend_from_slice(&s.index.to_le_bytes());
        data.extend_from_slice(&s.randomness);
        data.extend_from_slice(&(s.layer_roots.len() as u64).to_le_bytes());
        for r in &s.layer_roots {
            data.extend_from_slice(r);
        }
        data.extend_from_slice(&(s.message.len() as u64).to_le_bytes());
        data.extend_from_slice(&s.message);
    }
    Digest(primitives::hash::hash(&data))
}

fn fiat_shamir_iv() -> Digest {
    Digest(primitives::hash::hash(LABEL))
}

/// Prove that `signature` is a valid signature of `message` under `key`.
pub fn prove(
    key: &VerifyingKey,
    message: &[u8],
    signature: &[u8],
) -> Result<(Statement, Proof), Error> {
    let (mut statements, proof, _) = prove_batch(&[(key, message, signature)])?;
    Ok((statements.remove(0), proof))
}

/// Prove a batch of signatures in one proof. Returns the statements, in order, and the timings.
///
/// The batch is padded to the next power of two of permutations (at least 2^10); [`prove_filled`] fills
/// that space instead.
pub fn prove_batch(
    items: &[(&VerifyingKey, &[u8], &[u8])],
) -> Result<(Vec<Statement>, Proof, ProveTimings), Error> {
    prove_traced(items, usize::MAX)
}

/// Prove as many of `items` as fit, in order, in one proof of at most `2^log_rows` Keccak-f permutations.
///
/// A signature costs about 3,800 permutations (two layers; the exact count depends on its message digest),
/// and a batch is padded to a power of two anyway, so filling it proves more signatures for the same time.
/// Returns the statements of the signatures proved: a prefix of `items`. Pass more items than fit, and
/// prove the rest in the next batch.
pub fn prove_filled(
    items: &[(&VerifyingKey, &[u8], &[u8])],
    log_rows: u32,
) -> Result<(Vec<Statement>, Proof, ProveTimings), Error> {
    prove_traced(items, 1usize.checked_shl(log_rows).unwrap_or(usize::MAX))
}

/// Traces `items` in order until the next signature would take the circuit past `max_rows`, and proves them.
fn prove_traced(
    items: &[(&VerifyingKey, &[u8], &[u8])],
    max_rows: usize,
) -> Result<(Vec<Statement>, Proof, ProveTimings), Error> {
    if items.is_empty() {
        return Err(Error::Empty);
    }
    let mut timings = ProveTimings::default();
    let t = std::time::Instant::now();
    let mut circuit = Circuit::new(true);
    let mut statements = Vec::with_capacity(items.len());
    for &(key, message, signature) in items {
        let params = key.params();
        check_params(params)?;
        let pk = key.to_bytes();
        let root: [u8; 32] = pk[4..36].try_into().unwrap();
        let pub_seed: [u8; 32] = pk[36..68].try_into().unwrap();
        if signature.len() != params.signature_bytes() {
            return Err(Error::InvalidSignature);
        }
        let ib = params.index_bytes();
        let index = signature[..ib]
            .iter()
            .fold(0u64, |a, &b| (a << 8) | b as u64);
        if index >= params.max_signatures() {
            return Err(Error::InvalidSignature);
        }
        let randomness: [u8; 32] = signature[ib..ib + 32].try_into().unwrap();
        let trace = SigTrace {
            params,
            pub_seed,
            index,
            digest: h_msg(params, &randomness, &root, index, message),
            roots: vec![root],
            sig: Some(&signature[ib + 32..]),
        };
        let before = circuit.rows.len();
        let roots = add_signature(&mut circuit, &trace).ok_or(Error::InvalidSignature)?;
        if circuit.rows.len() > max_rows {
            circuit.truncate(before);
            break;
        }
        statements.push(Statement {
            params,
            root,
            pub_seed,
            message: message.to_vec(),
            index,
            randomness,
            layer_roots: roots[..roots.len() - 1].to_vec(),
        });
    }
    if statements.is_empty() {
        return Err(Error::BatchTooSmall);
    }
    circuit.check_complete();
    timings.trace = t.elapsed().as_secs_f64();
    let n_log = n_log_for(circuit.rows.len());
    let proof = prove_circuit(
        &circuit,
        n_log,
        public_input(&statements, n_log),
        &mut timings,
    );
    Ok((statements, proof, timings))
}

fn prove_circuit(c: &Circuit, n_log: usize, public: Digest, timings: &mut ProveTimings) -> Proof {
    let lap = |since: &mut std::time::Instant| {
        let s = since.elapsed().as_secs_f64();
        *since = std::time::Instant::now();
        s
    };
    let mut t = std::time::Instant::now();
    let shape = Shape::new(1 << n_log, DEPTH);
    assert_eq!(shape.n_log(), n_log);
    assert_eq!(
        shape.slot_log(),
        SLOTS.ilog2() as usize,
        "two committed states and the bitmasks fit 64 slots"
    );
    let (n, mu) = (shape.n(), shape.stack_log());
    timings.rows = c.rows.len();
    timings.instances = n;

    let mut committed = vec![F64(0); 1 << mu];
    let witness = Witness::generate(shape, &c.inputs, &mut committed);
    for (y, u) in c.uses.iter().enumerate() {
        let (x, slot) = match *u {
            Use::BmA(x) => (x as usize, SLOT_BMA),
            Use::BmB(x) => (x as usize, SLOT_BMB),
            _ => continue,
        };
        for j in 0..4 {
            committed[(slot + j) * n + x] = F64(c.digests[y][j]);
        }
    }
    timings.witness = lap(&mut t);

    let mut ps = ProverState::new(fiat_shamir_iv().words(), public.words());
    let (prover_data, ood) = commit_stack(&mut ps, shape, &committed, LOG_INV_RATE);
    timings.commit = lap(&mut t);

    let instance = batch_instance(&mut ps, shape);
    let output = OutputClaim::of_inputs(shape, &c.inputs, instance.clone());
    ps.add_scalars(&output.lanes);
    let openings = witness.prove(&mut ps, &committed, &output);
    drop(witness);
    timings.gkr = lap(&mut t);

    let ch = Challenges {
        beta: ps.sample(),
        alpha: std::array::from_fn(|_| ps.sample()),
        t: ps.sample_vec(mu),
    };
    let weights = wiring::weights(c, n_log, mu - n_log, &ch, &instance);
    let (z, value) = wiring::sumcheck(&mut ps, &committed, weights);
    ps.add_scalar(value);
    timings.wiring = lap(&mut t);

    let config = config_for_rate(mu, LOG_INV_RATE).expect("a WHIR configuration for the stack");
    let (ring, outputs) = openings.into_pcs_claims(0);
    let wiring_claim = StackClaim::Point {
        offset: 0,
        low_point: z,
        value,
    };
    let points: Vec<StackClaim> = outputs.into_iter().chain([wiring_claim, ood]).collect();
    open_batch_mixed_whir_stacked(&mut ps, mu, committed, prover_data, &config, &points, &ring);
    timings.open = lap(&mut t);
    Proof {
        inner: ps.into_proof(),
    }
}

/// Verify a proof of one statement.
pub fn verify(statement: &Statement, proof: &Proof) -> Result<(), Error> {
    verify_batch(std::slice::from_ref(statement), proof)
}

/// Verify a proof of a batch of statements, in the order they were proved.
pub fn verify_batch(statements: &[Statement], proof: &Proof) -> Result<(), Error> {
    if statements.is_empty() {
        return Err(Error::Empty);
    }
    let mut c = Circuit::new(false);
    for s in statements {
        check_params(s.params)?;
        let d = s.params.layers() as usize;
        if s.index >= s.params.max_signatures() || s.layer_roots.len() + 1 != d {
            return Err(Error::InvalidSignature);
        }
        let mut roots = s.layer_roots.clone();
        roots.push(s.root);
        let trace = SigTrace {
            params: s.params,
            pub_seed: s.pub_seed,
            index: s.index,
            digest: h_msg(s.params, &s.randomness, &s.root, s.index, &s.message),
            roots,
            sig: None,
        };
        add_signature(&mut c, &trace).expect("the verifier's circuit needs no witness");
    }
    c.check_complete();
    let n_log = n_log_for(c.rows.len());
    let mu = n_log + SLOTS.ilog2() as usize;
    let wiring_failed = Cell::new(false);
    let result = verifier::verify_keccak_batch_with(
        fiat_shamir_iv(),
        public_input(statements, n_log),
        n_log,
        DEPTH,
        LOG_INV_RATE,
        &proof.inner,
        |tr, instance, output| {
            let ch = Challenges {
                beta: tr.sample(),
                alpha: std::array::from_fn(|_| tr.sample()),
                t: tr.samples(mu),
            };
            let claim = wiring::target(&c, n_log, &ch, instance, output);
            let (z, last) = verifier::sumcheck(tr, claim, 3, &vec![None; mu])?;
            let value = tr.next_scalar()?;
            if last != value * wiring::weight_at(&c, n_log, &ch, instance, &z) {
                wiring_failed.set(true);
                return Err(VerifierError::StackedClaims);
            }
            Ok(vec![(
                Box::new(move |x: &[E]| wiring::eq_eval_e(&z, x)),
                value,
            )])
        },
    );
    match result {
        Ok(()) => Ok(()),
        Err(_) if wiring_failed.get() => Err(Error::InvalidProof("wiring check".into())),
        Err(e) => Err(Error::InvalidProof(e.to_string())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use xmss_signer::params::XMSS_SHAKE_10_256;
    use xmss_signer::{CacheLevel, SigningKey};

    /// A valid signature's circuit, its statement, and the statement's other fields, for forging.
    fn honest() -> (Circuit, Statement) {
        let params = XMSS_SHAKE_10_256;
        let seed: Vec<u8> = (0..params.seed_bytes()).map(|i| i as u8).collect();
        let (mut sk, vk) =
            SigningKey::from_seed_at_index(params, &seed, CacheLevel::Auto, 17).unwrap();
        let sig = sk.sign(b"forge").unwrap().into_bytes();
        let pk = vk.to_bytes();
        let (root, pub_seed): ([u8; 32], [u8; 32]) = (
            pk[4..36].try_into().unwrap(),
            pk[36..68].try_into().unwrap(),
        );
        let randomness: [u8; 32] = sig[4..36].try_into().unwrap();
        let mut c = Circuit::new(true);
        let trace = SigTrace {
            params,
            pub_seed,
            index: 17,
            digest: h_msg(params, &randomness, &root, 17, b"forge"),
            roots: vec![root],
            sig: Some(&sig[36..]),
        };
        add_signature(&mut c, &trace).unwrap();
        let st = Statement {
            params,
            root,
            pub_seed,
            message: b"forge".to_vec(),
            index: 17,
            randomness,
            layer_roots: vec![],
        };
        (c, st)
    }

    fn prove_forged(c: &Circuit, st: &Statement) -> Proof {
        let n_log = n_log_for(c.rows.len());
        prove_circuit(
            c,
            n_log,
            public_input(std::slice::from_ref(st), n_log),
            &mut ProveTimings::default(),
        )
    }

    #[test]
    fn honest_circuit_verifies() {
        let (c, st) = honest();
        verify(&st, &prove_forged(&c, &st)).unwrap();
    }

    /// The prover claims another root: the output claim's digest lanes no longer match the public root.
    #[test]
    fn forged_root_fails_wiring() {
        let (mut c, mut st) = honest();
        st.root[0] ^= 1;
        let last = c
            .uses
            .iter()
            .rposition(|u| matches!(u, Use::Public(_)))
            .unwrap();
        c.uses[last] = Use::Public(crate::circuit::lanes4(&st.root));
        let err = verify(&st, &prove_forged(&c, &st)).unwrap_err();
        assert_eq!(err, Error::InvalidProof("wiring check".into()));
    }

    /// A row's committed `KEY` is not the digest wired into it (every permutation still correct).
    #[test]
    fn forged_key_fails_wiring() {
        let (mut c, st) = honest();
        let x = c
            .uses
            .iter()
            .find_map(|u| {
                if let Use::Key(x) = u {
                    Some(*x as usize)
                } else {
                    None
                }
            })
            .unwrap();
        c.inputs[x][4] ^= 1 << 9;
        let err = verify(&st, &prove_forged(&c, &st)).unwrap_err();
        assert_eq!(err, Error::InvalidProof("wiring check".into()));
    }

    /// A committed bitmask that is not the digest of its `PRF` row.
    #[test]
    fn forged_bitmask_fails_wiring() {
        let (mut c, st) = honest();
        let y = c
            .uses
            .iter()
            .position(|u| matches!(u, Use::BmB(_)))
            .unwrap();
        c.digests[y][2] ^= 1;
        let err = verify(&st, &prove_forged(&c, &st)).unwrap_err();
        assert_eq!(err, Error::InvalidProof("wiring check".into()));
    }

    /// A constant lane (the `toByte` prefix of an `H` row) changed.
    #[test]
    fn forged_constant_fails_wiring() {
        let (mut c, st) = honest();
        let x = c.rows.iter().position(|r| r.consts[3] == 1 << 56).unwrap();
        c.inputs[x][3] = 0;
        let err = verify(&st, &prove_forged(&c, &st)).unwrap_err();
        assert_eq!(err, Error::InvalidProof("wiring check".into()));
    }
}
