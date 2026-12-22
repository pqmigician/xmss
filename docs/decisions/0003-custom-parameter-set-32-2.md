# 0003: Custom parameter set XMSSMT-SHAKE_32/2_256

- **Status:** not adopted; [0004](0004-fips-parameter-set.md) chose the standard XMSSMT-SHAKE256_40/2_256
- **Date:** 2026-12-22
- **Library:** `xmss-signer`, `xmss-stark-prover` (this workspace)

## Decision

A custom XMSS^MT set as close to XMSSMT-SHAKE_40/2_256 as possible, with just enough
height for one day at 30,000 signatures per second:

| | XMSSMT-SHAKE_32/2_256 (this) | XMSSMT-SHAKE_40/2_256 (0001) |
|---|---|---|
| hash | SHAKE128, `n = 32`, `w = 16` | same |
| layers × subtree height | 2 × 16 | 2 × 20 |
| signatures per key | 2^32 = 4.3 × 10⁹ | 2^40 = 1.1 × 10¹² |
| lifetime at a constant 30k/s | **39.8 hours (1.66 days)** | 1.16 years |
| OID | **0 (none: not an RFC 8391 set)** | `0x13` |
| signature | 5,348 B | 5,605 B |

Everything else is RFC 8391: the same WOTS+, L-trees, addresses, hashes and signature
layout, with only the heights changed. The name is accepted wherever the code takes one:
`Params::from_name("XMSSMT-SHAKE_32/2_256")`, `xmss-bench`, the prover's examples.

## Why h = 32, d = 2

One day at 30k/s is 2.59 × 10⁹ signatures, 2^31.3. The total height must be at least 32.
Keeping two layers (as in 0001) means `h = 32`, two subtrees of height 16:

* fewer layers cost a full WOTS+ verification less each; one layer (`h = 32`, XMSS) would
  mean building 2^32 leaves at key generation, hours of work.
* more layers (32/4 at height 8) cut memory further, but add two WOTS+ verifications: about
  2× the verification and proof work, and 9.4 KB signatures.
* subtree height 16 is also where the default `CacheLevel::Auto` already picks the full
  cache, so no special configuration is needed.

## Benchmarks (the same as 0001)

Setup as in 0001: Apple M4 Pro (10 performance + 4 efficiency cores), rustc 1.100.1, fat
LTO, `tools/bench` (`xmss-bench`), one process per run. Raw data:
[`decision.jsonl`](../../tools/bench/results/decision.jsonl) (last three rows) and
[`prover-batches.txt`](../../tools/bench/results/prover-batches.txt).

### 1. Signing throughput meets 30k/s

One `SigningKey` shared by all threads, `CacheLevel::Full`, 300,000 signatures:

| threads | signatures/s | mean latency | p99 / max latency | peak heap |
|---:|---:|---:|---:|---:|
| 1 | 2,832 (40/2: 2,732) | 353 µs | 390 µs / 2.4 ms | 41 MiB |
| 14 | **30,412** (40/2: 30,390) | 459 µs | 930 µs / 5.9 ms | **42 MiB** (40/2: 218 MiB) |

```sh
target/release/xmss-bench bench fast-mt-full XMSSMT-SHAKE_32/2_256 --sigs 300000 --verifies 0 --threads 14
```

### 2. Single-threaded cost

`CacheLevel::Full`, 3,000 signatures and 1,000 verifications:

| parameter set | keygen (14 threads) | sign mean | sign p99 / max | verify mean | key state after keygen | peak heap |
|---|---:|---:|---:|---:|---:|---:|
| **XMSSMT-SHAKE_32/2_256** | **3.0 s** | 363.5 µs | 399.7 µs / 433.2 µs | 272.2 µs | **8.1 MiB** | **12.5 MiB** |
| XMSSMT-SHAKE_40/2_256 (0001) | 47.1 s | 365.8 µs | 395.6 µs / 460.0 µs | 275.5 µs | 128 MiB | 193 MiB |

```sh
target/release/xmss-bench bench fast-full XMSSMT-SHAKE_32/2_256 --sigs 3000 --verifies 1000
```

Signing speed is unchanged. Each signature is still one WOTS+ signature plus one leaf of
the next bottom tree, so the per-signature work doesn't depend on the height. What
changes is everything sized by the subtree: key generation is 16× faster and memory about
16× smaller (2^16 instead of 2^20 cached leaves).

### 3. Proving (`xmss-stark-prover`)

Fixed-shape model (`VerifierShape`, all chains at 15 steps): 6,687 Keccak permutations per
verification, against 6,719 for 40/2. The authentication paths are 16 nodes per layer
instead of 20.

Measured, real chain lengths, 13 pool workers (trace and verification single-threaded):

| signatures | permutations | prove | per signature | verify | proof |
|---|---|---|---|---|---|
| 1 | 3,581 | 28.6 ms | 28.6 ms | 3.8 ms | 193 KB |
| 8 | 29,818 | 99.3 ms | 12.4 ms | 14.7 ms | 232 KB |
| 64 | 237,689 | 542 ms | 8.5 ms | 97.4 ms | 274 KB |
| 128 | 473,398 | 1.05 s | 8.2 ms | 190 ms | 285 KB |

That is the same as 40/2 within noise (1.05 s for 128 signatures on both, run back to
back). The 32 fewer permutations per signature (8 authentication nodes × 4) are 1%, smaller
than the variation of chain lengths between messages.

```sh
cargo run --release -p xmss-stark-prover --example xmss -- XMSSMT-SHAKE_32/2_256 1,2,4,8,16,32,64,128
```

### 4. Correctness

* The custom set runs the same code as the RFC sets. Tests:
  * `xmss-signer`: `params::tests::custom_names`;
  * `xmss-stark-prover`: `custom_shake_32_2`, which signs, proves and verifies at the first
    and last index, and checks that the proof doesn't verify against another OID-0 set.
* There is no external implementation to compare byte for byte: no other library has this
  set. The RFC sets with the same code paths are cross-checked against three
  implementations (0001, section 4).
* The prover binds hash, `h` and `d` into its Fiat–Shamir input (OID 0 alone doesn't
  identify a custom set). That was fixed for this decision.

## Consequences and risks

* **Not interoperable, not standardized.** OID 0 means no other XMSS implementation will
  parse these keys, and nothing identifies the set on the wire. Both sides must agree on
  "XMSSMT-SHAKE_32/2_256" out of band. Neither RFC 8391 nor NIST SP 800-208 covers it.
* **Rotation is mandatory.** A key covers 1.66 days at the full rate, so plan a new key
  every day. Key generation takes 3 s and costs nothing to repeat. In practice, generate the
  next key before the current one passes about 60% use (`remaining_signatures()`).
* **Security is unchanged.** The hash, `n`, `w` and the tree construction are the same, and
  a lower height only reduces the number of one-time keys (fewer multi-target attack
  targets).
* **Wins over 0001:** 16× less memory per key (42 MiB at 14 threads), 16× faster key
  generation, 257 B smaller signatures, and slightly less proof work.
* **Loses:** the RFC OID and the year of headroom per key.
