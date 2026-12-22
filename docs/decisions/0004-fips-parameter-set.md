# 0004: Parameter set XMSSMT-SHAKE256_40/2_256 (NIST SP 800-208)

- **Status:** accepted
- **Date:** 2026-12-22
- **Supersedes:** [0001](0001-xmss-parameter-set.md) (XMSSMT-SHAKE_40/2_256); closes
  [0003](0003-custom-parameter-set-32-2.md) (custom XMSSMT-SHAKE_32/2_256, not adopted)
- **Library:** `xmss-signer`, `xmss-stark-prover` (this workspace)

## Decision

Sign with **XMSSMT-SHAKE256_40/2_256** from NIST SP 800-208 (OID `0x0000002B`): XMSS^MT,
SHAKE256 truncated to `n = 32`, `w = 16`, total height 40 in 2 layers of subtrees of height 20.

Signer configuration is unchanged from 0001: `CacheLevel::Full`, the `multithread`
feature, and `SigningKey::sign_shared` from one thread per core. In code:
`xmss_signer::params::XMSSMT_SHAKE256_40_2_256`.

## Why

The full comparison is in [report-parameter-sets.md](../report-parameter-sets.md).

1. **It is the only NIST-approved candidate.** SP 800-208 approves SHA-256 and SHAKE256
   variants only, so RFC 8391's SHAKE128 sets (including 0001's) cannot go into a
   FIPS 140-3 validated module.
2. **It costs nothing in speed.** With `n = 32` every PRF, F and H call (96 or 128 bytes)
   fits in one Keccak-f permutation under SHAKE256's 136-byte rate, as it does under
   SHAKE128's 168. Signing, verification and proving run the same permutation count.
3. **It keeps 0001's key lifetime and interoperability.** 2^40 signatures last about
   424 days at 30,000 sig/s, and keys and signatures match pq-xmss and liboqs byte for byte.
4. **The custom set (0003) was not worth leaving the standards for.** It saves keygen time
   (3.0 s against 47 s), signer memory (42 MiB against 218 MiB) and 257 B per signature,
   but needs a new public key every day and has no OID and no other verifier.

The requirement in 0001 "RFC 8391 parameter sets only" becomes "a standardized set"; the
SHAKE requirement and the 30,000 sig/s daily load are unchanged.

## Measurements (Apple M4 Pro, 14 cores)

| | XMSSMT-SHAKE256_40/2_256 |
|---|---|
| signing, 14 threads, one shared key | 30,320 /s (mean 461 µs, p99 947 µs) |
| signing, 1 thread | 2,823 /s |
| verification | 281 µs |
| key generation, 14 threads | 47.0 s |
| peak memory while signing | 218 MiB |
| signature | 5,605 B |
| proving 128 signatures | 1.05 s (8.19 ms each), 285 KB proof, verified in 198 ms |

Raw data: `tools/bench/results/decision.jsonl` and `prover-batches.txt`.

## Consequences

- New keys use XMSSMT-SHAKE256_40/2_256. 0001's set stays supported by the library and
  the prover but is no longer the default.
- The prover supports the SP 800-208 SHAKE256/256 sets; its circuit differs only in the
  SHAKE padding lane.
- Validating a FIPS module is separate work: SP 800-208 also requires key generation and
  state management inside the module's hardware boundary.
