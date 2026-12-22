//! End to end: sign with `xmss-signer`, prove, verify; and the proof must not verify anything else.

use xmss_signer::params::*;
use xmss_signer::{CacheLevel, Params, SigningKey, VerifyingKey};
use xmss_stark_prover::{
    Error, Proof, Statement, prove, prove_batch, prove_filled, verify, verify_batch,
};

fn key(params: Params, start: u64) -> (SigningKey, VerifyingKey) {
    let seed: Vec<u8> = (0..params.seed_bytes())
        .map(|i| (i * 7 + 3) as u8)
        .collect();
    SigningKey::from_seed_at_index(params, &seed, CacheLevel::Auto, start).unwrap()
}

fn roundtrip(params: Params, start: u64) {
    let (mut sk, vk) = key(params, start);
    let msg = b"prove me".to_vec();
    let sig = sk.sign(&msg).unwrap();
    vk.verify(&msg, &sig).unwrap();
    let (statement, proof) = prove(&vk, &msg, sig.as_bytes()).unwrap();
    assert_eq!(statement.index, start);
    assert_eq!(statement.layer_roots.len() + 1, params.layers() as usize);
    verify(&statement, &proof).unwrap();
    // Through the encoding.
    let proof = Proof::from_bytes(&proof.to_bytes()).unwrap();
    verify(&statement, &proof).unwrap();
}

#[test]
fn xmss_shake_10() {
    roundtrip(XMSS_SHAKE_10_256, 0);
    roundtrip(XMSS_SHAKE_10_256, 1023);
}

#[test]
fn xmssmt_shake_20_2() {
    roundtrip(XMSSMT_SHAKE_20_2_256, 0);
    roundtrip(XMSSMT_SHAKE_20_2_256, (1 << 20) - 1);
}

#[test]
fn xmssmt_shake_20_4() {
    roundtrip(XMSSMT_SHAKE_20_4_256, 123_456);
}

#[test]
fn unsupported_and_invalid() {
    let (mut sk, vk) = key(XMSS_SHA2_10_256, 0);
    let sig = sk.sign(b"m").unwrap();
    assert!(matches!(
        prove(&vk, b"m", sig.as_bytes()),
        Err(Error::UnsupportedParams(_))
    ));

    let (mut sk, vk) = key(XMSS_SHAKE_10_256, 5);
    let sig = sk.sign(b"m").unwrap();
    assert_eq!(
        prove(&vk, b"other", sig.as_bytes()).unwrap_err(),
        Error::InvalidSignature
    );
    let mut bad = sig.as_bytes().to_vec();
    bad[200] ^= 1;
    assert_eq!(prove(&vk, b"m", &bad).unwrap_err(), Error::InvalidSignature);
}

/// Every public field of the statement is bound: changing any makes the proof fail.
#[test]
fn statement_is_bound() {
    let (mut sk, vk) = key(XMSSMT_SHAKE_20_2_256, 77);
    let sig = sk.sign(b"bound").unwrap();
    let (st, proof) = prove(&vk, b"bound", sig.as_bytes()).unwrap();
    verify(&st, &proof).unwrap();
    let mutations: [fn(&mut Statement); 6] = [
        |s| s.message.push(0),
        |s| s.root[0] ^= 1,
        |s| s.pub_seed[31] ^= 1,
        |s| s.index ^= 1,
        |s| s.randomness[3] ^= 1,
        |s| s.layer_roots[0][5] ^= 1,
    ];
    for m in mutations {
        let mut s = st.clone();
        m(&mut s);
        assert!(matches!(verify(&s, &proof), Err(Error::InvalidProof(_))));
    }
}

/// A statement whose public data is consistent but false: the wiring would need a wrong root. The verifier's
/// Fiat–Shamir seed binds the statement, so it suffices to check the proof fails on the other statement; this
/// test instead keeps the transcript and corrupts the proof's scalars one at a time.
#[test]
fn proof_is_bound() {
    let (mut sk, vk) = key(XMSS_SHAKE_10_256, 9);
    let sig = sk.sign(b"tamper").unwrap();
    let (st, proof) = prove(&vk, b"tamper", sig.as_bytes()).unwrap();
    let bytes = proof.to_bytes();
    for at in [40, bytes.len() / 3, bytes.len() / 2, bytes.len() - 9] {
        let mut b = bytes.clone();
        b[at] ^= 0x10;
        if let Some(p) = Proof::from_bytes(&b) {
            assert!(
                verify(&st, &p).is_err(),
                "a flipped byte at {at} still verifies"
            );
        }
    }
}

#[test]
fn batch() {
    let (mut sk1, vk1) = key(XMSSMT_SHAKE_20_2_256, 1000);
    let (mut sk2, vk2) = key(XMSS_SHAKE_10_256, 3);
    let m: Vec<Vec<u8>> = (0..4)
        .map(|i| format!("message {i}").into_bytes())
        .collect();
    let s: Vec<Vec<u8>> = vec![
        sk1.sign(&m[0]).unwrap().into_bytes(),
        sk1.sign(&m[1]).unwrap().into_bytes(),
        sk2.sign(&m[2]).unwrap().into_bytes(),
        sk1.sign(&m[3]).unwrap().into_bytes(),
    ];
    let items = [
        (&vk1, &m[0][..], &s[0][..]),
        (&vk1, &m[1][..], &s[1][..]),
        (&vk2, &m[2][..], &s[2][..]),
        (&vk1, &m[3][..], &s[3][..]),
    ];
    let (statements, proof, timings) = prove_batch(&items).unwrap();
    assert_eq!(statements.len(), 4);
    assert!(timings.rows > 4 * 1000);
    verify_batch(&statements, &proof).unwrap();
    // Order and membership are bound.
    let mut swapped = statements.clone();
    swapped.swap(0, 1);
    assert!(verify_batch(&swapped, &proof).is_err());
    assert!(verify_batch(&statements[..3], &proof).is_err());
}

/// A custom (non-RFC, OID 0) set: one day at 30k signatures/s.
#[test]
fn custom_shake_32_2() {
    let params = Params::from_name("XMSSMT-SHAKE_32/2_256").unwrap();
    roundtrip(params, 0);
    roundtrip(params, (1u64 << 32) - 1);
    // The heights are bound: the same proof is not a proof for another custom set with OID 0.
    let (mut sk, vk) = key(params, 5);
    let sig = sk.sign(b"m").unwrap();
    let (mut st, proof) = prove(&vk, b"m", sig.as_bytes()).unwrap();
    st.params = Params::from_name("XMSSMT-SHAKE_32/4_256").unwrap();
    st.layer_roots.extend([[0u8; 32]; 2]);
    assert!(verify(&st, &proof).is_err());
}

/// NIST SP 800-208's SHAKE256/256 sets: the same circuit with SHAKE256's rate (padding in lane 16).
#[test]
fn sp800_208_shake256() {
    roundtrip(XMSS_SHAKE256_10_256, 3);
    roundtrip(XMSSMT_SHAKE256_20_2_256, 0);
    roundtrip(XMSSMT_SHAKE256_20_2_256, (1 << 20) - 1);
    // A batch mixing SHAKE128 and SHAKE256 sets.
    let (mut a, va) = key(XMSSMT_SHAKE_20_2_256, 1);
    let (mut b, vb) = key(XMSSMT_SHAKE256_20_2_256, 2);
    let (sa, sb) = (
        a.sign(b"a").unwrap().into_bytes(),
        b.sign(b"b").unwrap().into_bytes(),
    );
    let (st, proof, _) = prove_batch(&[(&va, b"a", &sa), (&vb, b"b", &sb)]).unwrap();
    verify_batch(&st, &proof).unwrap();
    // A SHAKE128 statement relabelled as SHAKE256 fails.
    let mut wrong = st.clone();
    wrong[0].params = XMSSMT_SHAKE256_20_2_256;
    assert!(verify_batch(&wrong, &proof).is_err());
}

/// `prove_filled` takes the longest prefix that fits in the power of two, and proves it.
#[test]
fn filled_batch() {
    let (mut sk, vk) = key(XMSSMT_SHAKE256_20_2_256, 9);
    let msgs: Vec<Vec<u8>> = (0..4).map(|i| format!("fill {i}").into_bytes()).collect();
    let sigs: Vec<Vec<u8>> = msgs
        .iter()
        .map(|m| sk.sign(m).unwrap().into_bytes())
        .collect();
    let items: Vec<_> = msgs
        .iter()
        .zip(&sigs)
        .map(|(m, s)| (&vk, &m[..], &s[..]))
        .collect();
    // About 3,800 permutations a signature: two fit in 2^13, not three.
    let (st, proof, t) = prove_filled(&items, 13).unwrap();
    assert_eq!(st.len(), 2);
    assert!(t.rows <= 1 << 13 && t.instances == 1 << 13);
    verify_batch(&st, &proof).unwrap();
    assert_eq!(st[1].message, msgs[1]);
    // The same prefix through prove_batch gives the same statements.
    let (st2, _, t2) = prove_batch(&items[..2]).unwrap();
    assert_eq!((st2, t2.rows), (st, t.rows));
    // Not even one signature fits in 2^11.
    assert_eq!(prove_filled(&items, 11).unwrap_err(), Error::BatchTooSmall);
    // Everything fits in 2^15.
    assert_eq!(prove_filled(&items, 15).unwrap().0.len(), 4);
}
