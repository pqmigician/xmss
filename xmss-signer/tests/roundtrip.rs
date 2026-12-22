//! Sign/verify round trips over whole (small) keys, across every hash
//! function, single and multi-tree layouts and every cache level.
//!
//! Signing is deterministic per index, so a signature must be byte-for-byte
//! the same whatever cache level is used and wherever the key was started.
//! That pins down the cache bookkeeping (top parts, bottom subtrees, next
//! trees, link signatures) against the plain computation.

use xmss_signer::{CacheLevel, Error, HashFunction, Params, SigningKey, Variant, params};

const HASHES: [HashFunction; 4] = [
    HashFunction::Sha2_256,
    HashFunction::Sha2_512,
    HashFunction::Shake128,
    HashFunction::Shake256,
];

fn seed(p: Params) -> Vec<u8> {
    (0..p.seed_bytes()).map(|i| (i * 7 + 3) as u8).collect()
}

fn msg(i: u64) -> Vec<u8> {
    format!("message number {i}").into_bytes()
}

/// Signs with every index of the key and returns the signatures.
fn exhaust(p: Params, cache: CacheLevel) -> Vec<Vec<u8>> {
    let (mut sk, pk) = SigningKey::from_seed_with(p, &seed(p), cache).unwrap();
    let mut out = Vec::new();
    for i in 0..p.max_signatures() {
        assert_eq!(sk.next_index(), i);
        let sig = sk.sign(&msg(i)).unwrap();
        assert_eq!(sig.as_bytes().len(), p.signature_bytes());
        assert_eq!(sig.index(p), i);
        assert_eq!(pk.verify(&msg(i), &sig), Ok(()), "{p:?} {cache:?} idx {i}");
        out.push(sig.into_bytes());
    }
    assert_eq!(sk.sign(b"one too many"), Err(Error::KeyExhausted));
    assert_eq!(sk.remaining_signatures(), 0);
    out
}

fn check_layout(h: u32, d: u32) {
    for hash in HASHES {
        let p = Params::custom(hash, h, d).unwrap();
        let reference = exhaust(p, CacheLevel::Full);
        for c in 1..=p.tree_height() {
            assert_eq!(
                exhaust(p, CacheLevel::Level(c)),
                reference,
                "{hash:?} h={h} d={d} c={c}"
            );
        }
        // Starting at an arbitrary index gives the same signatures.
        for start in [1, p.max_signatures() / 2 + 1, p.max_signatures() - 1] {
            for cache in [CacheLevel::Full, CacheLevel::Level(1)] {
                let (mut sk, _) =
                    SigningKey::from_seed_at_index(p, &seed(p), cache, start).unwrap();
                for i in start..p.max_signatures() {
                    assert_eq!(
                        sk.sign(&msg(i)).unwrap().as_bytes(),
                        &reference[i as usize][..]
                    );
                }
            }
        }
    }
}

#[test]
fn xmss_small_tree() {
    check_layout(4, 1);
}

#[test]
fn xmssmt_two_layers() {
    check_layout(6, 2);
}

#[test]
fn xmssmt_three_layers() {
    check_layout(6, 3);
}

#[test]
fn xmssmt_many_layers() {
    check_layout(8, 4);
}

#[test]
fn rejects_bad_signatures() {
    for p in [
        Params::custom(HashFunction::Sha2_256, 4, 1).unwrap(),
        Params::custom(HashFunction::Shake256, 4, 2).unwrap(),
    ] {
        let (mut sk, pk) = SigningKey::from_seed(p, &seed(p)).unwrap();
        let sig = sk.sign(b"abc").unwrap().into_bytes();
        assert!(pk.verify(b"abc", &sig).is_ok());
        assert_eq!(pk.verify(b"abd", &sig), Err(Error::InvalidSignature));
        for pos in [
            0,
            p.index_bytes(),
            p.index_bytes() + p.n(),
            sig.len() / 2,
            sig.len() - 1,
        ] {
            let mut bad = sig.clone();
            bad[pos] ^= 1;
            assert_eq!(
                pk.verify(b"abc", &bad),
                Err(Error::InvalidSignature),
                "byte {pos}"
            );
        }
        assert_eq!(
            pk.verify(b"abc", &sig[..sig.len() - 1]),
            Err(Error::InvalidSignature)
        );
        let mut long = sig.clone();
        long.push(0);
        assert_eq!(pk.verify(b"abc", &long), Err(Error::InvalidSignature));
        // An index past the end of the key.
        let mut bad = sig.clone();
        bad[0] = 0xff;
        assert_eq!(pk.verify(b"abc", &bad), Err(Error::InvalidSignature));
    }
}

#[test]
fn rfc_parameter_sets_sign_and_verify() {
    // Every RFC set whose subtrees are cheap enough to build in a test.
    for p in params::ALL
        .iter()
        .copied()
        .filter(|p| p.tree_height() <= 10)
    {
        let (mut sk, pk) = SigningKey::from_seed(p, &seed(p)).unwrap();
        assert_eq!(pk.to_bytes().len(), p.public_key_bytes());
        let pk2 = xmss_signer::VerifyingKey::from_bytes(p.variant(), &pk.to_bytes()).unwrap();
        assert_eq!(pk2, pk);
        for i in 0..3 {
            let sig = sk.sign(&msg(i)).unwrap();
            assert_eq!(sig.as_bytes().len(), p.signature_bytes(), "{p}");
            assert!(pk2.verify(&msg(i), &sig).is_ok(), "{p}");
            assert!(pk2.verify(&msg(i + 1), &sig).is_err(), "{p}");
        }
    }
}

#[test]
fn rfc_sets_late_index() {
    // Late indices exercise the upper bytes of the tree address and index.
    for p in [
        params::XMSSMT_SHA2_60_12_256,
        params::XMSSMT_SHAKE_40_8_512,
        params::XMSS_SHA2_10_512,
    ] {
        let start = p.max_signatures() - 3;
        let (mut sk, pk) =
            SigningKey::from_seed_at_index(p, &seed(p), CacheLevel::Auto, start).unwrap();
        for i in start..p.max_signatures() {
            let sig = sk.sign(&msg(i)).unwrap();
            assert_eq!(sig.index(p), i);
            assert!(pk.verify(&msg(i), &sig).is_ok(), "{p} {i}");
        }
        assert_eq!(sk.sign(b"x"), Err(Error::KeyExhausted));
    }
}

#[test]
fn public_key_parsing() {
    let p = params::XMSSMT_SHA2_20_4_256;
    let (_, pk) = SigningKey::from_seed(p, &seed(p)).unwrap();
    let bytes = pk.to_bytes();
    assert_eq!(&bytes[..4], &[0, 0, 0, 2]);
    // The same OID names a different set for XMSS.
    let as_xmss = xmss_signer::VerifyingKey::from_bytes(Variant::Xmss, &bytes).unwrap();
    assert_eq!(as_xmss.params(), params::XMSS_SHA2_16_256);
    assert_eq!(
        xmss_signer::VerifyingKey::from_bytes(Variant::XmssMt, &bytes)
            .unwrap()
            .params(),
        params::XMSSMT_SHA2_20_4_256
    );
    assert!(
        xmss_signer::VerifyingKey::from_bytes(Variant::XmssMt, &bytes[..bytes.len() - 1]).is_err()
    );
    let mut unknown = bytes.clone();
    unknown[3] = 0x99;
    assert_eq!(
        xmss_signer::VerifyingKey::from_bytes(Variant::XmssMt, &unknown),
        Err(Error::UnknownOid(0x99))
    );
}

#[test]
fn seed_length_is_checked() {
    let p = params::XMSS_SHA2_10_256;
    assert_eq!(
        SigningKey::from_seed(p, &[0u8; 95]).unwrap_err(),
        Error::InvalidSeedLength {
            expected: 96,
            got: 95
        }
    );
}

#[test]
fn random_keys_differ() {
    let p = Params::custom(HashFunction::Sha2_256, 2, 1).unwrap();
    let (_, a) = SigningKey::generate(p).unwrap();
    let (_, b) = SigningKey::generate(p).unwrap();
    assert_ne!(a.to_bytes(), b.to_bytes());
}
