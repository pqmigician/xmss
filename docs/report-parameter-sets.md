# XMSS parameter sets: trade-offs and performance

2026-12-22. Shared copy: <https://claude.ai/artifact/MCqu9M4NP25TncoSikrS9B>. Raw data:
[`tools/bench/results/`](../tools/bench/results) (`decision.jsonl`, `prover-batches.txt`).

## Summary

The three candidate sets perform the same: about 30,300 signatures per second on one 14-core
machine, and 8.2 ms of proving per signature in batches of 128. They differ in compliance,
interoperability and key management. We recommend the FIPS set (NIST SP 800-208
XMSSMT-SHAKE256_40/2_256): it is as fast as the alternatives and is the only NIST-approved one.

Proving does not keep up with signing: one machine proves about 122 sig/s, so proving
30,000 sig/s takes about 250 machines whichever set we pick.

## The three parameter sets

All three are XMSS^MT with two layers, n = 32 bytes and Winternitz w = 16 (67 chains per
one-time signature). They differ only in the hash and the total tree height.

| | FIPS | IETF | Custom |
| --- | --- | --- | --- |
| Name | XMSSMT-SHAKE256_40/2_256 | XMSSMT-SHAKE_40/2_256 | XMSSMT-SHAKE_32/2_256 |
| Standard | NIST SP 800-208 | RFC 8391 | None (our own) |
| OID | 0x0000002B | 0x00000013 | 0 (unassigned) |
| Hash | SHAKE256, 256-bit output | SHAKE128, 256-bit output | SHAKE128, 256-bit output |
| Height (layers × layer height) | 40 (2 × 20) | 40 (2 × 20) | 32 (2 × 16) |
| Signatures per key | 2^40 ≈ 1.1 × 10^12 | 2^40 ≈ 1.1 × 10^12 | 2^32 ≈ 4.3 × 10^9 |
| Key lifetime at 30,000 sig/s | ≈ 424 days | ≈ 424 days | ≈ 40 hours |
| Signature size | 5,605 B | 5,605 B | 5,348 B |

The RFC 8391 SHAKE sets use SHAKE128; SP 800-208 approves only SHA-256 and SHAKE256 variants,
so the IETF set is not FIPS-approved. The custom set is the IETF set with a shorter tree: the
smallest height that covers one day at 30,000 sig/s (2.6 × 10^9 signatures).

## Trade-offs

The choice is about compliance and key management, not speed: signing, verification and
proving cost the same for all three.

| | FIPS | IETF | Custom |
| --- | --- | --- | --- |
| Compliance | NIST-approved (SP 800-208); usable in a FIPS 140-3 module | Not NIST-approved | Not approved; no standard covers it |
| Interoperability | Standard OID; matches pq-xmss and liboqs byte for byte | Standard OID; matches pq-xmss and liboqs byte for byte | OID 0; only our signer and prover understand it |
| Key rotation at 30,000 sig/s | About once a year | About once a year | Every day: a new public key must be published daily |
| Keygen and signer memory | Large (2^20-leaf layer trees) | Large (2^20-leaf layer trees) | About 15× faster keygen, 5× less memory |
| Signature size | 5,605 B | 5,605 B | 5,348 B (4.6% smaller) |
| Hash security margin | SHAKE256 (512-bit capacity) | SHAKE128 (256-bit capacity) | SHAKE128 (256-bit capacity) |

A shorter tree does not weaken any single signature; it only caps how many signatures one key
can make. All three are stateful: a reused leaf index breaks security, so the state handling
rules are the same.

Hash choice has no cost here. With n = 32, every hash call (PRF, F and H take 96 or 128 bytes)
fits in one Keccak-f permutation under both SHAKE128's 168-byte rate and SHAKE256's 136-byte rate.

## Signing performance

All three sign at about 30,300 signatures per second from one shared key on 14 threads, which
meets the 30,000 sig/s target. Only key generation and memory differ, and only for the custom set.

| | FIPS | IETF | Custom |
| --- | --- | --- | --- |
| Signing, 14 threads, one shared key | 30,320 /s | 30,390 /s | 30,412 /s |
| Signing, 1 thread | 2,823 /s | 2,732 /s | 2,832 /s |
| Latency, 14 threads (mean / p99) | 461 / 947 µs | 460 / 942 µs | 459 / 930 µs |
| Verification, 1 thread | 281 µs | 276 µs | 272 µs |
| Key generation, 14 threads | 47.0 s | 47.1 s | 3.0 s |
| Peak memory while signing, 14 threads | 218 MiB | 218 MiB | 42 MiB |

A signature costs one WOTS+ signature (about 110 µs) plus one leaf of the next tree,
precomputed in the background (about 240 µs). Neither depends on the tree height or on
SHAKE128 versus SHAKE256, so signing speed is flat across the three. Memory is the cached
layer trees: 2^20 leaves per layer for height 40 against 2^16 for height 32.

## Proving performance

All three prove in 1.05 s per batch of 128 signatures, about 122 signatures per second on one
machine. Batching is what matters: per-signature cost falls from 28 ms alone to 8.2 ms at 128.

Prove time per signature (ms) by signatures per batch:

| signatures per batch | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FIPS | 27.49 | 19.08 | 14.71 | 12.07 | 10.26 | 9.13 | 8.45 | 8.19 |
| IETF | 28.53 | 20.15 | 14.94 | 12.42 | 10.11 | 9.07 | 8.41 | 8.20 |
| Custom | 28.62 | 19.09 | 14.71 | 12.41 | 10.16 | 9.22 | 8.47 | 8.22 |

| Batch of 128 signatures | FIPS | IETF | Custom |
| --- | --- | --- | --- |
| Keccak permutations proved | 483,254 | 475,739 | 473,398 |
| Prove time | 1.05 s | 1.05 s | 1.05 s |
| Proving throughput, one machine | 122 sig/s | 122 sig/s | 122 sig/s |
| Proof verification | 198 ms | 190 ms | 190 ms |
| Proof size | 285 KB | 285 KB | 285 KB |

The prover pads each batch to a power of two of Keccak permutations (524,288 for 128
signatures), so small differences in count do not change the time. About 96% of the
permutations are WOTS+ chains and L-trees, which depend on neither height nor hash; the
authentication paths are about 4%. Counts vary by about 1% with the message digests, which
set the chain lengths.

## Recommendation

Use the FIPS set, XMSSMT-SHAKE256_40/2_256. It costs nothing over the IETF set in signing or
proving, and it adds NIST approval with a standard OID.

- **FIPS over IETF:** same speed, same sizes, same key lifetime; only the FIPS set can go
  into a FIPS 140-3 validated module.
- **FIPS over custom:** the custom set saves 44 s of keygen, 176 MiB of signer memory and
  257 B per signature, but it needs a new public key every day and no other implementation
  can verify it.
- **When custom makes sense:** keys must be short-lived anyway (daily rotation is already
  planned), compliance does not apply, and every verifier is ours.

## How it was measured

One Apple M4 Pro (14 cores), Rust release builds with fat LTO, one run per figure, December 2026.

- **Signer:** our xmss-signer, which implements every RFC 8391 and SP 800-208 (SHAKE256/256)
  set. Its keys and signatures match pq-xmss and liboqs byte for byte, and a 35-set
  known-answer file is checked by the test suite.
- **Signing figures:** 300,000 signatures from one key, after keygen; single-thread
  verification over 1,000 signatures.
- **Prover:** our xmss-stark-prover on a vendored copy of the leanVM experimental prover
  (GKR over GF(2^128) plus WHIR, rate 1/2). It proves the full signature check: WOTS+ chains,
  L-trees, both authentication paths and the root, with the message digest computed outside
  the circuit.

Caveats:

- The prover is experimental third-party code and has not been audited.
- Proofs are tuned for speed, not size (rate 1/2); size can be traded down later.
- The proof is over binary fields (GF(2^64), GF(2^128)) and is not yet wrapped for recursion.
- Signing at 30,000 sig/s uses the whole machine; proving runs on separate machines.

Reproduce (replace the set name):

```
target/release/xmss-bench bench fast-mt-full XMSSMT-SHAKE256_40/2_256 --sigs 300000 --verifies 0 --threads 14
target/release/xmss-bench bench fast-full XMSSMT-SHAKE256_40/2_256 --sigs 3000 --verifies 1000
target/release/examples/xmss XMSSMT-SHAKE256_40/2_256 1,2,4,8,16,32,64,128
```
