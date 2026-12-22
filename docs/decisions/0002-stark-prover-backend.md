# 0002: Proof backend for XMSS signatures

- **Status:** accepted (prover v1; recursion out of scope)
- **Date:** 2026-12-22
- **Crate:** `xmss-stark-prover`, on `third_party/leanvm-prover`
- **Builds on:** [0001](0001-xmss-parameter-set.md) (XMSSMT-SHAKE_40/2_256); unchanged for [0004](0004-fips-parameter-set.md)'s SHAKE256 set, which proves at the same speed

## Decision

Prove XMSS verification with **leanVM's Keccak-f GKR prover and WHIR**, in the version
recursion.fast submissions call `1e1eaa7c`, at **depth 12** and **rate 1/2**. The prover
optimizes for proving time only; proof size is not a goal.

## Context

With SHAKE128 and `n = 32`, every hash in an XMSS verification is a single Keccak-f\[1600\]
permutation. The recursion.fast competition built a Keccak-batch prover whose target is
proving time: a GKR reduction over GF(2^128) in the style of Hashcaster 2, with a WHIR
commitment over GF(2^64). That makes it the natural backend.

## The comparison

recursion.fast (local checkout at `58c98d9a`, plus its submission branches) holds:

- about 900 submission branches. About 250 carry Rust sources for the prover crates, in 186
  distinct versions; the rest ship only x86-64 assembly, which doesn't run on Apple silicon.
- the competition score is proving time × proof size over 16 recursive steps. Most later work
  shrinks the proof or tunes x86 assembly (AVX-512, GFNI), so its scores don't rank raw
  Keccak-batch speed on this machine.

So each of the 53 versions used by at least 3 branches or updated since 2026-12-17 was built
against one harness (leanVM's `batch_bench::run`) and timed on 2^13 and 2^16 random
permutations. Setup: M4 Pro, 14 cores, rate 1/2, median of 5 runs.

| version | 2^13, depth 12 | 2^16, depth 24 | 2^16, depth 12 |
|---|---|---|---|
| `1e1eaa7c` (chosen; 55 branches) | 32.8 ms | 129.2 ms | 135.8 ms |
| `c016f429`, `28a42dff`, `abc3aa53` | 32.4–32.8 ms | 128.5–131.9 ms | 134.7–142.6 ms |
| master's copy `495a42f1` | 37.0 ms | 144.3 ms | 155.8 ms |
| slowest (`fbcde54f`) | 47.2 ms | 155.9 ms | 148.4 ms |

A second run of the top four and master gave the same order. All 53 rows are in
[`tools/bench/results/prover-variants.txt`](../../tools/bench/results/prover-variants.txt).

Depth and rate were swept on master's copy at 2^13 (prove ms):

| depth \ rate | 1/2 | 1/4 | 1/8 | 1/16 |
|---|---|---|---|---|
| 1 | 92.2 | 117.9 | 160.0 | 269.2 |
| 6 | 41.8 | 45.6 | 46.5 | 63.6 |
| 12 | **38.5** | 42.2 | 41.0 | 49.6 |
| 24 | 44.5 | 44.8 | 50.7 | 51.8 |

At 2^16 to 2^18, depth 24 catches up with depth 12 (139.7 vs 140.5 ms at 2^16). Depth 12 is
kept for every batch: it leaves 14 spare slots per row in the 64-slot stack, and the wiring
check stores bitmasks there (depth 24 has 7 spare slots; 8 are needed).

## How the prover uses it

See the crate docs (`xmss-stark-prover/src/circuit.rs`, `wiring.rs`). In short:

- every `PRF`, `F` and `H` call of the verification is one row of the Keccak batch.
- the GKR proves the committed inputs map to outputs under Keccak-f, with the output lanes
  claimed at a random point.
- one extra sumcheck checks the wiring as a single linear claim on the committed stack:
  constant lanes hold their constants, every digest equals the words it feeds (`KEY`,
  `M ⊕ BM`, the bitmasks) or a public root, and the outputs' digest lanes at the random point
  match. That claim joins the stacked WHIR opening.
- the statement is public: the message, the public key, the leaf index, `R` and every layer's
  root. The WOTS+ signatures and authentication paths stay private.

## Results (XMSSMT-SHAKE_40/2_256, M4 Pro)

The prover uses the vendored thread pool, 13 workers on this 14-core machine; trace
generation and verification are single-threaded. Re-measured after the wiring step was
parallelized ([`prover-batches.txt`](../../tools/bench/results/prover-batches.txt)):

| signatures | permutations | prove | per signature | verify | proof |
|---|---|---|---|---|---|
| 1 | 3,793 | 28.5 ms | 28.5 ms | 3.8 ms | 194 KB |
| 8 | 29,669 | 99.4 ms | 12.4 ms | 14.5 ms | 231 KB |
| 64 | 237,397 | 539 ms | 8.4 ms | 96.5 ms | 275 KB |
| 128 | 475,739 | 1.05 s | 8.2 ms | 190 ms | 285 KB |

Native verification is 281 µs per signature.

Permutations count real chain lengths (about half of 15 steps on average), not the
fixed-shape worst case of 6,719 per signature from 0001.

## Consequences and open items

- **Verifier is not succinct.** It rebuilds the circuit's wiring from the statements and
  evaluates it, about 1.5 µs per row. That is slower than native verification. Recursion
  needs a structured wiring the verifier can evaluate in polylog time (as recursion.fast's
  Merkle "heap" layout does) or a VM.
- **Public chain lengths.** The index and every layer's root are public. Hiding them needs a
  fixed-shape circuit (all chains 15 steps, with selection), which [`VerifierShape`] counts.
- **SHAKE128, `n = 32` only.** SHAKE256 with `n = 64` needs two permutations per `H`, with the
  capacity wired between them; the SHA-2 sets are not Keccak.
- **Soundness review.** The GKR, WHIR and their parameters are leanVM's (128-bit target). The
  wiring check is ours: a random linear combination plus a degree-2 sumcheck over GF(2^128),
  with no extra grinding. Tests forge a root, a key, a bitmask and a constant lane, and each
  is rejected. It has not been reviewed externally.
- **Next steps.** Parallelize trace generation (single-threaded, 8% of the time). Remove the
  second permutation run in `OutputClaim::of_inputs`. Try depth 24 with a 7-slot bitmask
  layout for large batches.
