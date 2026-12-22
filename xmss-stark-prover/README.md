# xmss-stark-prover

Proofs that XMSS / XMSS^MT signatures verify, built on leanVM's Keccak-f GKR prover and
WHIR (vendored in [`third_party/leanvm-prover`](../third_party/leanvm-prover)). Recursion is
not done yet.

```rust
use xmss_stark_prover::{prove, prove_batch, prove_filled, verify, verify_batch};

let (statement, proof) = prove(&verifying_key, message, signature)?;
verify(&statement, &proof)?;

// Many signatures (any keys and messages) in one proof:
let (statements, proof, timings) = prove_batch(&[(&vk, msg, sig), /* ... */])?;
verify_batch(&statements, &proof)?;

// As many as fit in 2^19 permutations (a prefix of `queue`; about 138 signatures):
let (statements, proof, _) = prove_filled(&queue, 19)?;
```

**What is proved.** For each [`Statement`] (parameter set, public key, message, leaf index,
`R`, and every layer's root), the prover knows WOTS+ signatures and authentication paths
that make the signature verify. Every keyed hash (`PRF`, `F`, `H`) is one Keccak-f
permutation of the batch. One sumcheck checks the wiring between them (see
[`src/circuit.rs`](src/circuit.rs) and [`src/wiring.rs`](src/wiring.rs)). `H_msg` is computed
by the verifier.

**Supported:** the SHAKE128 sets with `n = 32` (`XMSS-SHAKE_*_256`, `XMSSMT-SHAKE_*_256`),
including XMSSMT-SHAKE_40/2_256 and custom heights such as `XMSSMT-SHAKE_32/2_256`, and the
NIST SP 800-208 SHAKE256/256 sets (`XMSS(MT)-SHAKE256_*_256`), which differ only in the
SHAKE padding lane (rate 136 instead of 168).

## Performance

XMSSMT-SHAKE_40/2_256 on an M4 Pro (13 pool workers; trace and verification single-threaded).
XMSSMT-SHAKE_32/2_256 is the same within noise ([docs/performance.md](../docs/performance.md)):

| signatures | prove | per signature | verify | proof |
|---|---|---|---|---|
| 1 | 28.5 ms | 28.5 ms | 3.8 ms | 194 KB |
| 8 | 99 ms | 12.4 ms | 14.5 ms | 231 KB |
| 128 | 1.05 s | 8.2 ms | 190 ms | 285 KB |

About half of the time is the GKR reduction. The verifier is linear in the batch (it
rebuilds the wiring), so it is not yet faster than native verification (280 µs per
signature). How the backend and its settings were chosen:
[decision 0002](../docs/decisions/0002-stark-prover-backend.md).

```sh
cargo test --release -p xmss-stark-prover
cargo run --release -p xmss-stark-prover --example xmss -- XMSSMT-SHAKE_40/2_256 1,8,64,128
cargo run --release -p xmss-stark-prover --example batch -- 13      # raw Keccak-batch speed
```

`VerifierShape` counts the hash evaluations of a fixed-shape circuit, all chains at 15 steps
([decision 0001](../docs/decisions/0001-xmss-parameter-set.md)).
