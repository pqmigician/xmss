//! Raw speed of the vendored Keccak-f batch prover (leanVM's `keccak_gkr` + WHIR) on this machine:
//! `cargo run --release -p xmss-stark-prover --example batch -- [log_n] [depth,...] [rate,...]`.

use std::time::Instant;

use keccak_gkr::batch_bench::{batch_instance, batch_transcript, commit_stack, open_commitment};
use keccak_gkr::{OutputClaim, Shape, Witness};
use pcs::whir::config_for_rate;
use primitives::field::F64;

const LABEL: &[u8] = b"keccak-gkr-batch";

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let log_n: usize = args.get(1).map_or(13, |s| s.parse().unwrap());
    let list = |i: usize, d: &str| -> Vec<usize> {
        args.get(i)
            .map_or(d, |s| s.as_str())
            .split(',')
            .map(|x| x.parse().unwrap())
            .collect()
    };
    let depths = list(2, "1,2,3,4,6,8,12,24");
    let rates = list(3, "1,2,3,4");
    let n = 1usize << log_n;
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    let inputs: Vec<[u64; 25]> = (0..n)
        .map(|_| {
            std::array::from_fn(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x
            })
        })
        .collect();
    parallel::init();
    println!("n = 2^{log_n}");
    println!("depth rate  witness   commit   output      gkr     open |    total  verify   proof");
    for &depth in &depths {
        for &rate in &rates {
            let shape = Shape::new(n, depth);
            let mu = shape.stack_log();
            if !(16..=30).contains(&mu) {
                continue;
            }
            let Ok(config) = config_for_rate(mu, rate) else {
                continue;
            };
            let mut best: Option<[f64; 6]> = None;
            let mut proof = None;
            for _ in 0..5 {
                let t0 = Instant::now();
                let mut committed = vec![F64(0); 1 << mu];
                let witness = Witness::generate(shape, &inputs, &mut committed);
                let t1 = Instant::now();
                let mut ps = batch_transcript(LABEL, shape, rate);
                let (prover_data, ood) = commit_stack(&mut ps, shape, &committed, rate);
                let t2 = Instant::now();
                let instance = batch_instance(&mut ps, shape);
                let output = OutputClaim::of_inputs(shape, &inputs, instance);
                ps.add_scalars(&output.lanes);
                let t3 = Instant::now();
                let openings = witness.prove(&mut ps, &committed, &output);
                let t4 = Instant::now();
                open_commitment(
                    &mut ps,
                    shape,
                    committed,
                    prover_data,
                    &config,
                    openings,
                    ood,
                );
                let t5 = Instant::now();
                let s = [t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4, t5 - t0]
                    .map(|d| d.as_secs_f64() * 1e3);
                if best.is_none_or(|b| s[5] < b[5]) {
                    best = Some(s);
                }
                proof = Some(ps.into_proof());
            }
            let proof = proof.unwrap();
            let iv = primitives::hash::hash(LABEL);
            let t = Instant::now();
            verifier::verify_keccak_batch(&iv, shape.n_log(), depth, rate, &proof)
                .expect("verifies");
            let v = t.elapsed().as_secs_f64() * 1e3;
            let b = best.unwrap();
            println!(
                "{depth:>5} {rate:>4} {:>8.2} {:>8.2} {:>8.2} {:>8.2} {:>8.2} | {:>8.2} {:>7.2} {:>6.0}K",
                b[0],
                b[1],
                b[2],
                b[3],
                b[4],
                b[5],
                v,
                proof.to_bytes().len() as f64 / 1024.0
            );
        }
    }
}
