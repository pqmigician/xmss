# Performance so far

Every number here was measured on one Apple M4 Pro (10 performance + 4 efficiency cores,
14 total), macOS, rustc 1.100.1, fat LTO, on 2026-12-22. Raw data is in
[`tools/bench/results/`](../tools/bench/results). The decision records explain the choices:
[0001](decisions/0001-xmss-parameter-set.md) (XMSSMT-SHAKE_40/2_256),
[0002](decisions/0002-stark-prover-backend.md) (proof backend),
[0003](decisions/0003-custom-parameter-set-32-2.md) (custom XMSSMT-SHAKE_32/2_256, not adopted),
[0004](decisions/0004-fips-parameter-set.md) (**chosen: XMSSMT-SHAKE256_40/2_256**, NIST SP 800-208).

## Summary

| | XMSSMT-SHAKE_40/2_256 (RFC, OID `0x13`) | XMSSMT-SHAKE_32/2_256 (custom, OID 0) |
|---|---:|---:|
| signatures per key | 1.1 × 10¹² | 4.3 × 10⁹ |
| key lifetime at 30k/s | 1.16 years | 39.8 hours |
| key generation (14 threads) | 47.1 s | 3.0 s |
| **signing, 14 threads, one shared key** | **30,390 /s** | **30,412 /s** |
| signing, 1 thread | 2,732 /s (366 µs) | 2,832 /s (353 µs) |
| peak memory while signing (14 threads) | 218 MiB | 42 MiB |
| native verification | 275 µs | 272 µs |
| signature | 5,605 B | 5,348 B |
| permutations per verification, fixed shape | 6,719 | 6,687 |
| **proving, 128 signatures in one proof** | **1.05 s (8.2 ms each)** | **1.05 s (8.2 ms each)** |
| proving, 1 signature | 28.5 ms | 28.6 ms |
| proof verification, 128 signatures | 190 ms | 190 ms |
| proof size, 128 signatures | 285 KB | 285 KB |

**NIST SP 800-208 set.** XMSSMT-SHAKE256_40/2_256 (OID `0x2B`, SHAKE256 truncated to 32
bytes) measures the same as the RFC 40/2 set: 30,320 sig/s on 14 threads, 2,823 sig/s on
one, 281 µs verification, 47.0 s keygen, 218 MiB peak memory, and 1.05 s (8.19 ms each)
to prove 128 signatures, verified in 198 ms, 285 KB. With n = 32 every hash call is one
Keccak-f permutation under SHAKE256's 136-byte rate too. The three-way comparison is in
[report-parameter-sets.md](report-parameter-sets.md).

**Throughput, one machine:** about 30,000 signatures per second signed, or about 120
signatures per second proved (batches of 128). Proving one second of signing at 30k/s
takes about 250 machine-seconds. Each needs nearly the whole machine, so signing and
proving at full speed need separate machines.

## Signing (`xmss-signer`)

**Threads.** With the `multithread` feature, all threads sign from one shared key through
`SigningKey::sign_shared`. The single-threaded numbers use one thread.

| parameter set | threads | signatures/s | mean | p99 / max |
|---|---:|---:|---:|---:|
| XMSSMT-SHAKE_40/2_256 | 1 | 2,732 | 366 µs | 401 µs / 494 µs |
| XMSSMT-SHAKE_40/2_256 | 14 | 30,390 | 460 µs | 942 µs / 4.7 ms |
| XMSSMT-SHAKE_32/2_256 | 1 | 2,832 | 353 µs | 390 µs / 2.4 ms |
| XMSSMT-SHAKE_32/2_256 | 14 | 30,412 | 459 µs | 930 µs / 5.9 ms |

A signature costs one WOTS+ signature (about 110 µs) plus one leaf of the next tree (about
240 µs), whatever the height. That is why both sets sign at the same speed, and why
scaling is close to linear (10.7–11.1× on 14 threads).

**Against other implementations** (single thread, full cache):

| parameter set | xmss-signer | pq-xmss 0.2 | oqs-native-xmss 0.16 | C reference (BDS) |
|---|---|---|---|---|
| XMSS-SHA2_10_256, sign / verify | 31.6 µs / 36.4 µs | 2.27 ms / 139 µs | 3.31 ms / 404 µs | 1.96 ms / 251 µs |
| XMSSMT-SHA2_20/2_256, sign / verify | 102.8 µs / 78.2 µs | 2.26 ms / 274 µs | 4.27 ms / 851 µs | 2.46 ms / 499 µs |
| XMSSMT-SHAKE_20/2_256, sign / verify | 350.9 µs / 253.8 µs | 4.75 ms / 570 µs | 4.80 ms / 959 µs | 3.10 ms / 683 µs |

Full tables: [`xmss-signer/README.md`](../xmss-signer/README.md),
[`tools/bench/results/results.md`](../tools/bench/results/results.md).

## Proving (`xmss-stark-prover`)

The backend is leanVM's Keccak-f GKR prover plus WHIR, over GF(2^64) and GF(2^128), with
no wrapping into another field. It is the fastest of 53 recursion.fast versions on this
machine. Each `PRF`, `F` and `H` call is one Keccak-f permutation, about 3,700 per
signature at real chain lengths.

**Threads:** the prover's thread pool runs 13 workers (one performance core left free).
Trace generation and the verifier are single-threaded.

| signatures | permutations (40/2) | prove 40/2 | prove 32/2 | per signature | verify | proof |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3,793 | 28.5 ms | 28.6 ms | 28.5 ms | 3.8 ms | 194 KB |
| 8 | 29,669 | 99.4 ms | 99.3 ms | 12.4 ms | 14.5 ms | 231 KB |
| 32 | 118,631 | 290 ms | 295 ms | 9.1 ms | 50 ms | 254 KB |
| 128 | 475,739 | 1.05 s | 1.05 s | 8.2 ms | 190 ms | 285 KB |

Where the time goes at 128 signatures (40/2):

| trace | witness | commit | GKR | wiring | WHIR opening |
|---:|---:|---:|---:|---:|---:|
| 84 ms | 64 ms | 84 ms | 573 ms | 132 ms | 111 ms |

**Filling the power of two** (`prove_filled`, XMSSMT-SHAKE256_40/2_256). A batch is
padded to a power of two of permutations, so 128 signatures leave 8% of 2^19 empty.
Filling it fits 138 signatures, but saves only 1.5% per signature: the prover's time
follows the real permutation count, not the padded size (GKR 571 ms for 128 signatures,
614 ms for 138).

| permutations | signatures | prove | per signature | proving rate |
|---:|---:|---:|---:|---:|
| 2^16 | 17 | 167 ms | 9.81 ms | 102 /s |
| 2^17 | 34 | 311 ms | 9.15 ms | 109 /s |
| 2^18 | 69 | 577 ms | 8.37 ms | 120 /s |
| 2^19 (128 signatures, not filled) | 128 | 1.05 s | 8.20 ms | 122 /s |
| 2^19 | 138 | 1.11 s | 8.08 ms | 124 /s |
| 2^20 | 277 | 2.19 s | 7.89 ms | 127 /s |

**Raw Keccak batch speed** (no XMSS wiring): 2^13 permutations in 33 ms, 2^18 in 0.41 s
(about 640,000 per second).

**Limits:**
- The verifier rebuilds the wiring, about 1.5 µs per permutation, so it is slower than
  native verification. It is not succinct yet.
- The leaf index and each layer's root are public.
- Only the SHAKE sets with `n = 32` are supported (RFC 8391 SHAKE128, SP 800-208 SHAKE256).

## Reproduce

```sh
cargo build --release -p xmss-bench -p xmss-stark-prover --examples --bins
target/release/xmss-bench bench fast-mt-full XMSSMT-SHAKE_32/2_256 --sigs 300000 --verifies 0 --threads 14
target/release/xmss-bench bench fast-full XMSSMT-SHAKE_32/2_256 --sigs 3000 --verifies 1000
target/release/examples/xmss XMSSMT-SHAKE_32/2_256 1,2,4,8,16,32,64,128
target/release/examples/batch 13                      # raw Keccak batch
```

Replace `32/2` with `40/2` for the RFC set.
