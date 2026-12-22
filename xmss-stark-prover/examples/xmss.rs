//! Prove batches of XMSS signatures and report the timings:
//! `cargo run --release -p xmss-stark-prover --example xmss -- [params] [batch,...]`.
//!
//! A batch is a signature count (`128`), or `p<k>` for as many signatures as fit in `2^k` permutations
//! (`p19`, through `prove_filled`).

use std::time::Instant;

use xmss_signer::{CacheLevel, Params, SigningKey};
use xmss_stark_prover::{prove_batch, prove_filled, verify_batch};

/// Fewer permutations than any signature of a two-layer `n = 32` set needs, to size the signature pool.
const MIN_PERMS_PER_SIG: usize = 2_000;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let params = Params::from_name(
        args.get(1)
            .map_or("XMSSMT-SHAKE256_40/2_256", |s| s.as_str()),
    )
    .expect("parameter set");
    // (signature count, or the log of the permutations to fill).
    let batches: Vec<(usize, Option<u32>)> = args
        .get(2)
        .map_or("1,2,4,8,16,32,64", |s| s.as_str())
        .split(',')
        .map(|x| match x.strip_prefix('p') {
            Some(k) => {
                let k: u32 = k.parse().unwrap();
                ((1 << k) / MIN_PERMS_PER_SIG + 1, Some(k))
            }
            None => (x.parse().unwrap(), None),
        })
        .collect();
    let max = batches.iter().map(|b| b.0).max().unwrap();
    parallel::init();

    let t = Instant::now();
    let seed: Vec<u8> = (0..params.seed_bytes())
        .map(|i| (i * 13 + 1) as u8)
        .collect();
    let (sk, vk) = SigningKey::from_seed_at_index(params, &seed, CacheLevel::Auto, 0).unwrap();
    eprintln!("{params}: keygen {:.1} s", t.elapsed().as_secs_f64());
    let msgs: Vec<Vec<u8>> = (0..max)
        .map(|i| format!("message {i}").into_bytes())
        .collect();
    let sigs: Vec<Vec<u8>> = msgs
        .iter()
        .map(|m| sk.sign_shared(m).unwrap().into_bytes())
        .collect();
    let t = Instant::now();
    for (m, s) in msgs.iter().zip(&sigs) {
        vk.verify(m, s).unwrap();
    }
    let native_us = t.elapsed().as_secs_f64() * 1e6 / max as f64;

    println!("{params}, native verify {native_us:.0} µs/signature");
    println!(
        "{:>5} {:>8} {:>9} | {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} | {:>8} {:>9} | {:>8} {:>8}",
        "sigs",
        "perms",
        "instances",
        "trace",
        "witness",
        "commit",
        "gkr",
        "wiring",
        "open",
        "prove",
        "per sig",
        "verify",
        "proof"
    );
    for &(count, fill) in &batches {
        let items: Vec<_> = (0..count)
            .map(|i| (&vk, &msgs[i][..], &sigs[i][..]))
            .collect();
        let mut b = 0;
        let mut best: Option<(f64, xmss_stark_prover::ProveTimings)> = None;
        let mut last = None;
        for _ in 0..3 {
            let t = Instant::now();
            let (st, proof, timings) = match fill {
                Some(k) => prove_filled(&items, k).unwrap(),
                None => prove_batch(&items).unwrap(),
            };
            b = st.len();
            let total = t.elapsed().as_secs_f64();
            if best.as_ref().is_none_or(|(b, _)| total < *b) {
                best = Some((total, timings));
            }
            last = Some((st, proof));
        }
        let (st, proof) = last.unwrap();
        let t = Instant::now();
        verify_batch(&st, &proof).unwrap();
        let verify_ms = t.elapsed().as_secs_f64() * 1e3;
        let (total, tm) = best.unwrap();
        let ms = |s: f64| s * 1e3;
        println!(
            "{b:>5} {:>8} {:>9} | {:>7.1} {:>7.1} {:>7.1} {:>7.1} {:>7.1} {:>7.1} | {:>6.1}ms {:>7.2}ms | {:>6.1}ms {:>6.0}KB",
            tm.rows,
            tm.instances,
            ms(tm.trace),
            ms(tm.witness),
            ms(tm.commit),
            ms(tm.gkr),
            ms(tm.wiring),
            ms(tm.open),
            ms(total),
            ms(total) / b as f64,
            verify_ms,
            proof.to_bytes().len() as f64 / 1024.0
        );
    }
}
