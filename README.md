# xmss

A Cargo workspace for fast RFC 8391 XMSS / XMSS^MT signatures and STARK proofs of their
verification.

| directory | what it is |
|---|---|
| [`xmss-signer/`](xmss-signer) | the XMSS / XMSS^MT library: all 44 RFC 8391 parameter sets and the 11 NIST SP 800-208 SHAKE256/256 sets, precomputed trees, multi-buffer SHA-2/SHAKE, optional multi-threaded signing on one key |
| [`xmss-stark-prover/`](xmss-stark-prover) | proofs of signature verification (batched), on leanVM's Keccak-f GKR + WHIR |
| [`tools/`](tools) | benchmark and interop harness, C reference harnesses |
| [`third_party/`](third_party) | vendored leanVM prover crates (from recursion.fast); pinned XMSS reference implementation, fetched on demand |
| [`docs/`](docs) | [performance so far](docs/performance.md); [parameter-set report](docs/report-parameter-sets.md) (FIPS vs IETF vs custom); decision records: [0001](docs/decisions/0001-xmss-parameter-set.md) parameter set, [0002](docs/decisions/0002-stark-prover-backend.md) proof backend, [0003](docs/decisions/0003-custom-parameter-set-32-2.md) custom one-day set |

Parameter sets: **XMSSMT-SHAKE_40/2_256** (RFC, [decision 0001](docs/decisions/0001-xmss-parameter-set.md)) or the
custom one-day **XMSSMT-SHAKE_32/2_256** ([0003](docs/decisions/0003-custom-parameter-set-32-2.md), proposed). Both sign at
30k signatures/s on 14 cores and prove 128 signatures in 1.05 s. See [docs/performance.md](docs/performance.md).

```sh
cargo test --release                                 # xmss-signer + xmss-stark-prover
cargo test --release -p xmss-signer --features multithread
cargo run --release -p xmss-bench -- interop         # needs network for crates
```

`cargo build` in the root builds the library crates only; the benchmark harness
(`tools/bench`, package `xmss-bench`) pulls in comparison implementations and is built
with `-p xmss-bench`.
