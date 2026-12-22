# 0001 — XMSS parameter set: XMSSMT-SHAKE_40/2_256

- **Status:** superseded by [0004](0004-fips-parameter-set.md) (XMSSMT-SHAKE256_40/2_256, the NIST SP 800-208 counterpart)
- **Date:** 2026-12-22
- **Library:** `xmss-signer` (this workspace)

## Decision

Sign with **XMSSMT-SHAKE_40/2_256** (RFC 8391, OID `0x13`): XMSS^MT, SHAKE128 with
`n = 32`, total height `h = 40`, `d = 2` layers of subtrees of height 20.

Configure the signer with `CacheLevel::Full` and the `multithread` feature. Sign through
`SigningKey::sign_shared` from one thread per core.

## Requirements

1. **Cheap verification inside a recursive proof.** Our recursion system handles SHAKE
   (Keccak) more cheaply than SHA-2, so the hash function must be SHAKE. The other
   driver is the number of permutations a verifier evaluates.
2. **Sign every day at up to 30,000 signatures per second.** That is 2.6 × 10⁹
   signatures per day (about 2^31.3).
3. **RFC 8391 parameter sets only.**

## Why this parameter set

### Hash function: SHAKE with n = 32

The SHAKE sets come in two sizes:

* `_256` sets: SHAKE128, `n = 32`;
* `_512` sets: SHAKE256, `n = 64`.

With `n = 32`, every `PRF`, `F` and `H` input fits in one SHAKE128 block (168 bytes), so
each call is a single Keccak-f[1600] permutation. With `n = 64`, a WOTS+ key has 131
chains instead of 67, and most calls span two SHAKE256 blocks. Verification work goes up
by roughly 3.5–4×, for security beyond what the requirements ask.

### Height: 40

| height | signatures per key | lifetime at a constant 30k/s |
|---|---|---|
| 20 (largest single-tree XMSS) | 1.0 × 10⁶ | 35 seconds |
| **40** | **1.1 × 10¹²** | **about 1.16 years** (decades at a lower average rate) |
| 60 | 1.2 × 10¹⁸ | effectively unlimited |

Height 20 cannot carry even one day of signing. Height 40 is the smallest RFC height that
covers a day, and it lasts about a year even at the full rate around the clock. Height 60
would cost about 50% more verification and a larger signature, for capacity we do not
need.

### Layers: 2

Verification cost grows with the number of layers, because each layer has a full WOTS+
public-key recovery. Fewer layers means taller subtrees, which costs signer memory and
key-generation time, but signing speed does not change: with the full cache, every set
costs about 366 µs per signature (see the benchmarks below).

The permutation counts below come from `VerifierShape` in `xmss-stark-prover` (unit
tested). They are exact for a fixed-shape verifier that always runs every chain through
all 15 steps, with a 32-byte message; they are not yet measured in a real circuit:

* 67 chains × 15 steps × 3 permutations (two `PRF`, one `F`) = 3,015;
* L-tree: 66 nodes × 4 permutations (three `PRF`, one `H`) = 264;
* authentication path: `h'` nodes × 4 permutations;
* plus 1 permutation for `H_msg` with a 32-byte message.

| parameter set | layers × subtree height | Keccak permutations per verification | signature size | native verify (measured) |
|---|---|---:|---:|---:|
| **XMSSMT-SHAKE_40/2_256** | 2 × 20 | **6,719** | **5,605 B** | **276 µs** |
| XMSSMT-SHAKE_40/4_256 | 4 × 10 | 13,277 | 9,893 B | 546 µs |
| XMSSMT-SHAKE_60/3_256 | 3 × 20 | 10,078 | 8,392 B | 414 µs |
| XMSSMT-SHAKE_60/6_256 | 6 × 10 | 19,915 | 14,824 B | not measured |

XMSSMT-SHAKE_40/2_256 has both the cheapest verifier and the smallest signature of the
sets that meet the capacity requirement.

## Benchmarks supporting the choice

### Setup

* **Machine:** Apple M4 Pro (10 performance + 4 efficiency cores), macOS.
* **Build:** rustc 1.100.1, `opt-level = 3`, fat LTO.
* **Harness:** `tools/bench/` (`xmss-bench`), one process per run.
  * Signing is measured over consecutive signatures starting right after key generation.
  * Peak heap comes from a counting allocator; RSS from `getrusage`.
  * Raw results are in `tools/bench/results/decision.jsonl` and `tools/bench/results/results.jsonl`.

### 1. Signing throughput meets 30k/s

One `SigningKey` shared by all threads, `CacheLevel::Full`, 300,000 signatures:

| threads | signatures/s | mean latency | p99 / max latency | peak heap |
|---:|---:|---:|---:|---:|
| 1 | 2,732 | 366 µs | 401 µs / 494 µs | — |
| 14 | **30,390** | 460 µs | 942 µs / 4.7 ms | 218 MiB |

```sh
cargo build --release -p xmss-bench
target/release/xmss-bench bench fast-mt-full XMSSMT-SHAKE_40/2_256 --sigs 300000 --verifies 0 --threads 14
```

Earlier runs show close to linear scaling with thread count: 10.8× on 14 threads for
XMSSMT-SHA2_20/2_256.

### 2. Single-threaded cost of the candidates

`CacheLevel::Full`, 3,000 signatures and 1,000 verifications each:

| parameter set | keygen (14 threads) | sign mean | sign p99 / max | verify mean | key state after keygen | peak heap |
|---|---:|---:|---:|---:|---:|---:|
| **XMSSMT-SHAKE_40/2_256** | 47.1 s | 365.8 µs | 395.6 µs / 460.0 µs | 275.5 µs | 128 MiB | 193 MiB |
| XMSSMT-SHAKE_40/4_256 | 0.1 s | 367.7 µs | 423.0 µs / 911.9 µs | 545.5 µs | < 1 MiB | 1 MiB |
| XMSSMT-SHAKE_60/3_256 | 70.7 s | 366.1 µs | 399.4 µs / 667.7 µs | 413.9 µs | 192 MiB | 321 MiB |

```sh
target/release/xmss-bench bench fast-full XMSSMT-SHAKE_40/2_256 --sigs 3000 --verifies 1000
```

Signing speed is the same for all three. Each signature is one WOTS+ signature (about
110 µs) plus one leaf of the next bottom-layer tree (about 240 µs). So the choice between
them rests on verification cost and signature size, and 40/2 wins both. It pays for that
with memory (about 200 MiB) and a 47-second key generation, both acceptable for a
long-running signing service.

### 3. Cache level

The default `CacheLevel::Auto` uses the balanced cache for subtrees of height 20. That
costs a second leaf computation per signature, about 1.7× slower (measured on
XMSSMT-SHA2_40/2_256: 109 µs → 184 µs). At 14 threads it would land around 18k/s, below
the requirement. `CacheLevel::Full` is therefore required.

### 4. Correctness and comparison with other implementations

* **Byte-for-byte agreement.** The library matches three independent implementations
  across all 28 RFC 8391 sets with subtree height ≤ 10 (`xmss-signer/tests/kat.rs`,
  `xmss-bench interop`):
  * the C reference implementation (spot check with `tools/reference/kat.c`);
  * pq-xmss (Rust);
  * oqs-native-xmss (port of liboqs).

  XMSSMT-SHAKE_40/2_256 itself (subtree height 20) is outside that byte-for-byte set.
  It runs the same code paths, and the round-trip tests below cover it.
* **Concurrency.** Up to 12 threads drain whole keys; every index is issued exactly once,
  and every signature equals its sequential counterpart (`xmss-signer/tests/concurrent.rs`).
* **Speed against other implementations.** On every parameter set measured, xmss-signer
  signs 9–110× and verifies 2.2–11× faster than pq-xmss, oqs-native-xmss and the C
  reference in its BDS mode. On XMSSMT-SHAKE_20/2_256, the closest measured set to our
  choice, it signs 9× faster than the C reference's BDS mode and 14× faster than the Rust
  alternatives. See `xmss-signer/README.md` and `tools/bench/results/results.md`. No other implementation
  measured comes near 30k/s with SHAKE.

## Consequences and risks

* **No throughput headroom on the benchmark machine.**
  * A sustained 30k/s needs about 10.5 cores' worth of SHAKE work, whatever the
    implementation: each one-time key's leaf must be computed once before use. That is
    2^40 leaves over the key's life.
  * Production hardware should have at least 16 performance cores, or the throughput
    should be re-measured on the target machine with the command above.
* **Bursty load could do better.** If 30k/s is a peak rather than the sustained rate,
  building the next subtree ahead of time during quiet periods would cut peak per-signature
  cost to the WOTS+ part (about 110 µs), roughly 3× the peak throughput. That needs a
  `precompute` API, which does not exist yet.
* **Key state lives in memory only.** By design, the signing index is never persisted.
  * If the process exits, the key's remaining signatures are lost. Generate a new key
    rather than regenerate from a seed, unless the used indices are known exactly
    (`SigningKey::from_seed_at_index`).
  * Never run two signers from the same seed.
* **Key lifetime.** At a constant 30k/s, one key lasts about 1.16 years. Plan key
  rotation before `remaining_signatures()` runs out.
* **Resources.** About 220 MiB of memory per signing key, and 47 s of key generation on
  14 threads.

## Alternatives considered

| alternative | rejected because |
|---|---|
| SHA-2 sets (e.g. XMSSMT-SHA2_40/2_256) | about 3.4× faster to sign natively, but more expensive in our recursion system |
| SHAKE `_512` sets (n = 64) | about 4× the verification work |
| XMSS (single tree), h ≤ 20 | at most 10⁶ signatures, 35 seconds at 30k/s |
| XMSSMT-SHAKE_40/4_256 | same signing speed and far less memory, but verification ≈ 2× (13,277 permutations) and 9.9 KB signatures |
| XMSSMT-SHAKE_60/3_256 | capacity we do not need, at ~50% more verification work, 8.4 KB signatures and 1.6× memory |
| `CacheLevel::Auto` / `Balanced` | about 1.7× slower signing, misses 30k/s |

## Open items

* Confirm the permutation counts in the actual recursion circuit (`xmss-stark-prover`).
* Re-run the throughput benchmark on production hardware.
* Decide whether a `precompute` API for bursty load is needed.
