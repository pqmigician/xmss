//! Many threads signing with one shared key (`multithread` feature).
#![cfg(feature = "multithread")]

use std::collections::BTreeMap;
use std::sync::{Arc, Barrier};
use xmss_signer::{CacheLevel, Error, HashFunction, Params, SigningKey};

fn seed(p: Params) -> Vec<u8> {
    (0..p.seed_bytes()).map(|i| (i * 11 + 1) as u8).collect()
}

const MSG: &[u8] = b"shared message";

#[test]
fn signing_key_is_sync() {
    fn assert_sync<T: Sync + Send>() {}
    assert_sync::<SigningKey>();
}

/// Drains a key from `threads` threads and checks that every index was used
/// exactly once and that each signature equals the sequential one.
fn drain(p: Params, cache: CacheLevel, threads: usize) {
    let (sequential, pk) = {
        let (mut sk, pk) = SigningKey::from_seed_with(p, &seed(p), CacheLevel::Full).unwrap();
        let sigs: Vec<Vec<u8>> = (0..p.max_signatures())
            .map(|_| sk.sign(MSG).unwrap().into_bytes())
            .collect();
        (sigs, pk)
    };

    let (sk, _) = SigningKey::from_seed_with(p, &seed(p), cache).unwrap();
    let sk = Arc::new(sk);
    let barrier = Arc::new(Barrier::new(threads));
    let handles: Vec<_> = (0..threads)
        .map(|_| {
            let sk = sk.clone();
            let barrier = barrier.clone();
            std::thread::spawn(move || {
                barrier.wait();
                let mut got = Vec::new();
                loop {
                    match sk.sign_shared(MSG) {
                        Ok(sig) => got.push(sig),
                        Err(Error::KeyExhausted) => return got,
                        Err(e) => panic!("{e}"),
                    }
                }
            })
        })
        .collect();

    let mut by_index = BTreeMap::new();
    for h in handles {
        for sig in h.join().unwrap() {
            let idx = sig.index(p);
            assert!(
                by_index.insert(idx, sig).is_none(),
                "index {idx} issued twice"
            );
        }
    }
    assert_eq!(
        by_index.len() as u64,
        p.max_signatures(),
        "every index used"
    );
    for (idx, sig) in by_index {
        assert_eq!(
            sig.as_bytes(),
            &sequential[idx as usize][..],
            "{p:?} {cache:?} idx {idx}"
        );
        assert!(pk.verify(MSG, &sig).is_ok());
    }
    assert_eq!(sk.remaining_signatures(), 0);
}

#[test]
fn xmss_shared_full_tree() {
    drain(
        Params::custom(HashFunction::Sha2_256, 8, 1).unwrap(),
        CacheLevel::Full,
        8,
    );
}

#[test]
fn xmss_shared_partial_tree() {
    drain(
        Params::custom(HashFunction::Shake128, 8, 1).unwrap(),
        CacheLevel::Level(3),
        8,
    );
}

#[test]
fn xmssmt_shared_tree_switches() {
    // 16 bottom trees, so threads cross tree boundaries all the time.
    drain(
        Params::custom(HashFunction::Sha2_256, 8, 2).unwrap(),
        CacheLevel::Full,
        8,
    );
    drain(
        Params::custom(HashFunction::Sha2_512, 8, 2).unwrap(),
        CacheLevel::Level(2),
        6,
    );
    drain(
        Params::custom(HashFunction::Shake256, 9, 3).unwrap(),
        CacheLevel::Level(1),
        12,
    );
}

#[test]
fn rfc_set_parallel_keygen_matches_sequential() {
    // Parallel tree building must give the same root as sequential signing expects.
    let p = xmss_signer::params::XMSSMT_SHA2_20_2_256;
    let (sk, pk) = SigningKey::from_seed(p, &seed(p)).unwrap();
    let sigs: Vec<_> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..4)
            .map(|_| s.spawn(|| sk.sign_shared(MSG).unwrap()))
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for sig in sigs {
        assert!(pk.verify(MSG, &sig).is_ok());
    }
    assert_eq!(sk.next_index(), 4);
}
