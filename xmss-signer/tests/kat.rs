//! Known-answer tests against an independent implementation.
//!
//! `tests/data/kat.txt` was produced by pq-xmss (a separate Rust port of the
//! XMSS reference implementation) through `xmss-bench kat`. For each of the
//! 35 parameter sets (28 RFC 8391, 7 NIST SP 800-208) with subtrees of height <= 10 it holds the
//! public key and the SHA-256 of signatures at four indices, for the seed
//! bytes 0, 1, ..., 3n-1 and the message "XMSS KAT <idx>".

use sha2::Digest;
use xmss_signer::{CacheLevel, Params, SigningKey};

fn check(line: &str) {
    let f: Vec<&str> = line.split_whitespace().collect();
    let p = Params::from_name(f[0]).unwrap();
    let idx: u64 = f[1].parse().unwrap();
    let seed: Vec<u8> = (0..p.seed_bytes()).map(|i| i as u8).collect();
    // A partial cache for odd indices, the default for even ones.
    let cache = if idx % 2 == 1 {
        CacheLevel::Level(p.tree_height() / 2 + 1)
    } else {
        CacheLevel::Auto
    };
    let (mut sk, pk) = SigningKey::from_seed_at_index(p, &seed, cache, idx).unwrap();
    assert_eq!(hex::encode(pk.to_bytes()), f[2], "{p} public key");
    let msg = format!("XMSS KAT {idx}");
    let sig = sk.sign(msg.as_bytes()).unwrap();
    assert_eq!(
        hex::encode(sha2::Sha256::digest(sig.as_bytes())),
        f[3],
        "{p} signature at {idx}"
    );
    assert!(pk.verify(msg.as_bytes(), &sig).is_ok());
}

#[test]
fn matches_independent_implementation() {
    let lines: Vec<&str> = include_str!("data/kat.txt")
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
        .collect();
    let sets: std::collections::BTreeSet<&str> =
        lines.iter().map(|l| l.split(' ').next().unwrap()).collect();
    assert_eq!(
        sets.len(),
        35,
        "every RFC and SP 800-208 set with tree height <= 10"
    );
    assert_eq!(lines.len(), 35 * 4);

    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(line) = lines.get(i) else { break };
                    check(line);
                }
            });
        }
    });
}
