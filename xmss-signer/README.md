# xmss-signer

A fast Rust implementation of the XMSS and XMSS^MT hash-based signature schemes of
[RFC 8391](https://www.rfc-editor.org/rfc/rfc8391).

* **Complete RFC 8391 coverage.** All 44 parameter sets: 12 XMSS and 32 XMSS^MT, over
  SHA2-256, SHA2-512, SHAKE128 and SHAKE256. Also the 11 NIST SP 800-208 SHAKE256/256
  sets (`params::SP800_208`, OIDs `0x10`–`0x12` and `0x29`–`0x30`).
* **Signing from precomputed trees.** By default a signature costs one WOTS+ signature,
  about 31 µs for XMSS-SHA2_\*_256 on an Apple M4 Pro. Against the other Rust
  implementations measured (two Rust crates and the C reference implementation in its
  BDS mode), that is 62–110× faster for XMSS with SHA2-256 and 9–53× faster for XMSS^MT
  and the other hash functions. Verification is 2.2–11× faster.
* **Fast hashing.**
  * Fixed hash prefixes are precomputed once per key (SHA-2 midstates).
  * Independent hashes run four at a time through interleaved ARMv8 SHA-256/SHA-512
    code, and two at a time through ARMv8 SHA-3 Keccak.
* **Optional multi-threaded signing** (`multithread` feature). Many threads can sign with
  one key at once, and the key state stays correct: every index is handed out exactly
  once. Throughput scales to 8.9–10.8× on 14 cores.
* **Byte-for-byte compatible** with the XMSS reference implementation and liboqs. From
  the same seed it produces the same keys and signatures, checked against two
  independent implementations.
* **In-memory state only.** The signing state lives in the `SigningKey` value and is
  never written anywhere.

```rust
use xmss_signer::{SigningKey, params};

let (mut sk, pk) = SigningKey::generate(params::XMSSMT_SHA2_20_2_256)?;
let sig = sk.sign(b"hello")?;
pk.verify(b"hello", &sig)?;
# Ok::<(), xmss_signer::Error>(())
```

With the `multithread` feature, signing works through a shared reference:

```rust
let (sk, pk) = SigningKey::generate(params::XMSS_SHA2_16_256)?;
std::thread::scope(|s| {
    for _ in 0..8 {
        s.spawn(|| sk.sign_shared(b"message").unwrap());
    }
});
```

## Design

### Hashing (RFC 8391, Section 5.1)

Every keyed hash in XMSS is `HASH(toByte(X, n) || KEY || M)`. The prefix is exactly one
SHA-2 block (and fits inside the first SHAKE block). Three keys stay fixed for the life
of a key pair:

* `PRF(PUB_SEED, ADRS)`, used twice in every chain step and three times in every tree
  node;
* `PRF_keygen(SK_SEED, ·)`;
* `PRF(SK_PRF, ·)`.

For these, the hash state after the prefix is computed once and reused. Fixed-length
inputs go to the compression function directly, with hand-built padding blocks. A WOTS+
chain step therefore costs 4 SHA-256 compressions instead of 6.

A single SHA-2 compression is a chain of dependent instructions and leaves the CPU's
crypto units mostly idle. [`src/hash/lanes.rs`](src/hash/lanes.rs) interleaves four
independent compressions using the ARMv8 SHA-256/SHA-512 instructions: 15 ns per
SHA-256 block instead of 27 ns. Keccak with the ARMv8 SHA-3 instructions keeps lanes in
half-used NEON registers, so two permutations run for the price of one.

The WOTS+ code advances four chains at once. A lane that finishes its chain picks up
the next one, longest chains first, so lanes rarely sit idle. Secret-key derivation and
L-tree levels are batched the same way.

Other targets use one block at a time through the `sha2` crate, which still uses SHA-NI
where available.

### Precomputation: the tree cache

Every subtree of height `h' = h/d` keeps:

* all nodes at heights `≥ c` (the *top* part), and
* the height-`c` *bottom* subtree that holds the current leaf, plus the next one, built
  one leaf per signature so it is ready in time.

| [`CacheLevel`](src/lib.rs) | memory per tree        | extra work per signature |
|----------------------------|------------------------|--------------------------|
| `Full` (`c = 0`)           | `2^(h'+1) · n` bytes   | none                     |
| `Balanced` (`c = h'/2`)    | `O(2^(h'/2) · n)`      | one leaf (≈ 2 WOTS+ signatures) |
| `Level(c)`                 | `(2^(h'-c+1) + 4·2^c) · n` | one leaf             |
| `Auto` (default)           | `Full` if `h' ≤ 16`, else `Balanced` | |

For comparison, BDS traversal (the reference implementation's fast mode and liboqs)
needs `(h-k)/2` leaves per signature: 5 for `h = 10`, `k = 0`.

For XMSS^MT, each layer builds its *next* tree while the current one is in use, one leaf
per signature that moves to a new leaf on that layer. The WOTS+ signatures linking a tree
to its parent are computed once per tree. Nothing is rebuilt from scratch at a tree
boundary, so latency stays flat. A bottom-layer XMSS^MT signature costs one WOTS+
signature plus one leaf of the next tree: each one-time key is built once before it is
used, and for single-tree XMSS that happens during key generation.

Key generation builds every tree the first signature needs. With `multithread`, leaves
are computed on all cores.

### State handling

The only security-critical state is the next unused index. It lives behind a mutex
together with the tree cache ([`src/engine.rs`](src/engine.rs)). One short critical
section does three things:

1. reserves an index;
2. takes `Arc` references to every cached tree that signature needs;
3. drops trees no later index can need.

The expensive work then runs without the lock: the WOTS+ signature, plus computing one
leaf of a future tree.

* **No index is ever used twice.** This holds under any interleaving, because the index
  is reserved before any signing work starts.
* **A tree is never freed under a signer that still needs it.** Each signer holds its own
  `Arc`.
* **Future trees are built in parallel.** Their leaves are claimed through an atomic
  counter, so several threads build one tree at the same time
  ([`src/tree.rs`](src/tree.rs)). A thread that needs a tree still in progress helps
  finish it instead of blocking.

Signing is deterministic per index. Signatures are therefore identical whether a key is
used sequentially, concurrently, or with any cache level, and the tests check exactly
that.

Without the `multithread` feature, `SigningKey` is `Send` but not `Sync`, and `sign`
takes `&mut self`.

### Key derivation

RFC 8391 leaves the derivation of WOTS+ secret keys to the implementation. This crate
follows the XMSS reference implementation and liboqs:

* `sk_i = PRF_keygen(SK_SEED, PUB_SEED || ADRS)` (the SP 800-208 style, which is not
  vulnerable to multi-target attacks);
* the seed is laid out as `SK_SEED || SK_PRF || PUB_SEED`.

`SigningKey::from_seed` therefore yields the same public key and signatures as those
implementations. `SigningKey::from_seed_at_index` rebuilds a key at a later index, for
recovery when the used indices are known. Never sign twice at one index.

## Correctness

`cargo test --release` (add `--features multithread` for the concurrency tests) runs:

* **Hash layer.** Every precomputed and multi-lane path against a plain one-shot
  SHA-2/SHAKE evaluation, plus FIPS 202 known answers.
* **Round trips.** Every index of small keys (XMSS `h=4`; XMSS^MT `6/2`, `6/3`, `8/4`)
  for all four hash functions, signed and verified.
  * Signatures must be byte-identical for every cache level and every start index.
  * A key must refuse to sign once exhausted.
  * Tampered signatures, messages and indices must be rejected.
* **Known answers** ([`tests/kat.rs`](tests/kat.rs)). Public keys and signatures for all
  28 RFC sets with `h' ≤ 10`, at four indices each, including `2^h - 2`. Computed by
  [pq-xmss](https://crates.io/crates/pq-xmss), an independent port of the reference
  implementation.
* **Concurrency** ([`tests/concurrent.rs`](tests/concurrent.rs)). 6–12 threads drain
  whole keys across many tree boundaries.
  * Every index must be issued exactly once.
  * Every signature must equal the sequential one.

`cargo run --release -p xmss-bench -- interop` also checks two things live:

* public keys and signatures at chosen indices against pq-xmss;
* sequential signatures, across subtree boundaries, against
  [oqs-native-xmss](https://crates.io/crates/oqs-native-xmss), a port of liboqs that is
  byte-identical to the C library.

Each implementation also verifies the others' signatures.

## Benchmarks

Apple M4 Pro (10 performance + 4 efficiency cores), macOS, rustc 1.100.1,
`opt-level=3`, fat LTO. Each row is a separate process, so the memory figures belong to
one implementation.

* **sign:** mean over 3000 consecutive signatures for xmss-signer (all 1023 for
  `h = 10`), and over 300 for the others, starting right after key generation.
* **verify:** mean over 1000 verifications.
* **peak heap:** high-water mark of a counting allocator over the whole run.
* **peak RSS:** from `getrusage`. It includes about 2 MiB of process baseline.
* **keygen:** xmss-signer uses all cores here, because the harness enables `multithread`.
  Single-threaded it takes 75 ms (XMSS-SHA2_10_256), 4.7 s (XMSS-SHA2_16_256) and
  139 ms (XMSSMT-SHA2_20/2_256), still 3.5–10× faster than the others.

Compared implementations:

* [pq-xmss 0.2](https://crates.io/crates/pq-xmss): pure Rust. It rebuilds
  authentication paths with treehash and caches the upper layers.
* [oqs-native-xmss 0.16](https://crates.io/crates/oqs-native-xmss): a Rust port of
  liboqs, which in turn follows `xmss_core_fast.c` from the reference implementation
  (BDS traversal with `k = 0`).
* [XMSS reference C implementation](https://github.com/XMSS/xmss-reference), built by
  `tools/reference/build.sh` with `-O3 -march=native`, SHA-2 from macOS CommonCrypto
  (hardware-accelerated):
  * `xmss_core.c` rebuilds every subtree for each signature (20 signatures measured;
    skipped for h = 16);
  * `xmss_core_fast.c` uses BDS traversal with `k = 0`.

Ratios in parentheses are relative to xmss-signer with the full cache.

#### XMSS-SHA2_10_256

| implementation | keygen | sign (mean) | sign p99 / max | verify (mean) | peak heap (MiB) | peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| **xmss-signer (full cache)** | 7.6 ms | **31.6 µs** | 42.9 µs / 50.6 µs | **36.4 µs** | 0.4 | 2.8 |
| xmss-signer (balanced cache) | 7.3 ms | 97.0 µs (3×) | 125.0 µs / 140.2 µs | 36.4 µs (1.0×) | 0.3 | 2.8 |
| pq-xmss 0.2 | 259.2 ms | 2,267.9 µs (72×) | 32.2 ms / 129.2 ms | 139.0 µs (3.8×) | 0.2 | 2.0 |
| oqs-native-xmss 0.16 (liboqs port, BDS) | 769.8 ms | 3,306.4 µs (105×) | 5,588.0 µs / 5,705.5 µs | 403.8 µs (11.1×) | 0.2 | 2.0 |
| XMSS reference C (xmss_core.c) | 477.7 ms | 479.7 ms (15,180×) | 487.2 ms / 487.2 ms | 255.3 µs (7.0×) | n/a | 1.5 |
| XMSS reference C (xmss_core_fast.c, BDS) | 497.9 ms | 1,960.3 µs (62×) | 3,034.0 µs / 3,127.0 µs | 250.9 µs (6.9×) | n/a | 1.6 |

#### XMSS-SHA2_16_256

| implementation | keygen | sign (mean) | sign p99 / max | verify (mean) | peak heap (MiB) | peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| **xmss-signer (full cache)** | 423.1 ms | **34.5 µs** | 43.8 µs / 59.8 µs | **39.7 µs** | 4.4 | 6.9 |
| xmss-signer (balanced cache) | 423.4 ms | 107.0 µs (3×) | 122.2 µs / 154.5 µs | 39.8 µs (1.0×) | 0.4 | 3.0 |
| pq-xmss 0.2 | 16.92 s | 2,291.2 µs (66×) | 32.3 ms / 130.9 ms | 143.5 µs (3.6×) | 0.2 | 2.1 |
| oqs-native-xmss 0.16 (liboqs port, BDS) | 52.90 s | 3,789.1 µs (110×) | 7,724.3 µs / 7,977.9 µs | 436.5 µs (11.0×) | 0.2 | 2.0 |
| XMSS reference C (xmss_core_fast.c, BDS) | 30.72 s | 2,170.0 µs (63×) | 4,504.0 µs / 4,572.0 µs | 254.5 µs (6.4×) | n/a | 1.6 |

#### XMSS-SHA2_20_256 (xmss-signer only; the others need minutes of single-threaded keygen)

| implementation | keygen | sign (mean) | sign p99 / max | verify (mean) | peak heap (MiB) | peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| xmss-signer (full cache) | 6.80 s | 33.4 µs | 41.6 µs / 64.2 µs | 39.6 µs | 64.4 | 67.0 |
| xmss-signer (balanced cache) | 6.80 s | 106.3 µs | 123.0 µs / 146.5 µs | 40.4 µs | 0.6 | 3.2 |

#### XMSSMT-SHA2_20/2_256

| implementation | keygen | sign (mean) | sign p99 / max | verify (mean) | peak heap (MiB) | peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| **xmss-signer (full cache)** | 14.2 ms | **102.8 µs** | 129.7 µs / 192.2 µs | **78.2 µs** | 0.7 | 3.3 |
| xmss-signer (balanced cache) | 16.7 ms | 173.4 µs (2×) | 204.9 µs / 296.5 µs | 76.3 µs (1.0×) | 0.5 | 3.2 |
| pq-xmss 0.2 | 521.4 ms | 2,260.6 µs (22×) | 32.2 ms / 129.3 ms | 273.9 µs (3.5×) | 0.3 | 2.2 |
| oqs-native-xmss 0.16 (liboqs port, BDS) | 1.64 s | 4,269.1 µs (42×) | 6,143.1 µs / 6,156.6 µs | 850.5 µs (10.9×) | 0.3 | 2.2 |
| XMSS reference C (xmss_core.c) | 477.0 ms | 954.0 ms (9,280×) | 965.3 ms / 965.3 ms | 484.2 µs (6.2×) | n/a | 1.5 |
| XMSS reference C (xmss_core_fast.c, BDS) | 978.0 ms | 2,456.5 µs (24×) | 3,736.0 µs / 3,929.0 µs | 498.9 µs (6.4×) | n/a | 1.8 |

#### XMSSMT-SHA2_60/6_256

| implementation | keygen | sign (mean) | sign p99 / max | verify (mean) | peak heap (MiB) | peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| **xmss-signer (full cache)** | 40.8 ms | **103.9 µs** | 124.5 µs / 397.9 µs | **227.1 µs** | 1.5 | 4.5 |
| xmss-signer (balanced cache) | 42.0 ms | 174.1 µs (2×) | 202.0 µs / 823.5 µs | 225.2 µs (1.0×) | 1.0 | 3.9 |
| pq-xmss 0.2 | 1.56 s | 2,268.9 µs (22×) | 32.2 ms / 129.1 ms | 826.6 µs (3.6×) | 0.8 | 2.9 |
| oqs-native-xmss 0.16 (liboqs port, BDS) | 4.94 s | 5,475.4 µs (53×) | 6,133.8 µs / 6,254.1 µs | 2,570.5 µs (11.3×) | 0.8 | 2.9 |
| XMSS reference C (xmss_core.c) | 486.7 ms | 2,873.9 ms (27,661×) | 2,895.9 ms / 2,895.9 ms | 1,476.7 µs (6.5×) | n/a | 1.8 |
| XMSS reference C (xmss_core_fast.c, BDS) | 2.89 s | 3,133.1 µs (30×) | 3,558.0 µs / 3,608.0 µs | 1,489.6 µs (6.6×) | n/a | 2.5 |

The remaining tables (SHA2-512, SHAKE128, SHAKE256, XMSSMT 40/4, 60/12, SHAKE 20/2,
40/2) are in [`tools/bench/results/results.md`](../tools/bench/results/results.md). In every one,
xmss-signer signs 9–110× and verifies 2.2–11× faster than the others.

#### Multi-threaded signing, one shared key

| parameter set | threads | signatures/s | speed-up | mean latency |
|---|---:|---:|---:|---:|
| XMSS-SHA2_16_256 | 1 | 30,147 | 1.0× | 33.0 µs |
| XMSS-SHA2_16_256 | 4 | 108,786 | 3.6× | 36.2 µs |
| XMSS-SHA2_16_256 | 8 | 200,668 | 6.7× | 38.3 µs |
| XMSS-SHA2_16_256 | 14 | 267,820 | 8.9× | 49.7 µs |
| XMSSMT-SHA2_20/2_256 | 1 | 9,486 | 1.0× | 105.3 µs |
| XMSSMT-SHA2_20/2_256 | 4 | 35,236 | 3.7× | 113.0 µs |
| XMSSMT-SHA2_20/2_256 | 8 | 67,572 | 7.1× | 117.2 µs |
| XMSSMT-SHA2_20/2_256 | 14 | 102,023 | 10.8× | 135.6 µs |

(10 of the 14 cores are performance cores.)

### Reading the numbers

* **Memory.** With the full cache, memory is `2^(h'+1)·n` bytes per tree: 64 KiB for
  `h' = 10`, 4 MiB for 16 and 64 MiB for 20.
  * For XMSS^MT, peak memory also includes the next tree on each layer while it is built:
    192 MiB for XMSSMT-SHA2_40/2_256.
  * The balanced cache keeps the key state under 0.4 MiB after key generation for every
    set measured, h = 20 included, while still signing 11–34× faster than the BDS signer.
  * Peak heap in the tables also counts the up to 64 signatures the harness keeps for
    verification: up to 1.8 MB for XMSSMT-SHA2_60/12_256.
  * BDS-style signers keep a few KiB, so on memory they win.
* **Latency.** The p99 and max columns show the cost of the alternatives. pq-xmss
  periodically rebuilds subtrees (tail latencies up to 130 ms). The C reference's plain
  core rebuilds whole subtrees on every signature (0.2–2.9 s). BDS spreads its work
  evenly but pays it on every signature. xmss-signer stays flat.
* **XMSS^MT signing (~103 µs) costs about 3× single-tree XMSS (~32 µs).** The extra
  ~70 µs is computing one leaf of the next bottom tree per signature. For XMSS that work
  happens at key generation instead.

### Running the benchmarks

```sh
# from the workspace root
cargo build --release -p xmss-bench
python3 tools/bench/run_benchmarks.py      # writes tools/bench/results/results.jsonl
python3 tools/bench/report.py > tools/bench/results/results.md
cargo run --release -p xmss-bench -- interop   # byte-for-byte checks vs pq-xmss and oqs
```

Run `tools/reference/build.sh` (from the workspace root) first to include the XMSS reference C implementation
([XMSS/xmss-reference](https://github.com/XMSS/xmss-reference)) in its slow (`ref`) and
BDS (`ref-fast`) variants. `run_benchmarks.py` picks them up automatically once
`target/refbench` and `target/refbench_fast` exist. Its KAT generator, `target/refkat`,
reproduces the entries of `tests/data/kat.txt`.

## Layout

| path | contents |
|---|---|
| `src/params.rs` | the 44 RFC 8391 and 11 SP 800-208 parameter sets |
| `src/hash/` | SHA-2/SHAKE tweakable hashes, midstates, multi-lane compression |
| `src/address.rs` | hash addresses (RFC 8391, Section 2.5) |
| `src/core.rs` | WOTS+, L-trees, tree hashing, authentication paths |
| `src/tree.rs` | incrementally and concurrently built cached subtrees |
| `src/engine.rs` | signer state, tree cache bookkeeping, signing and verification |
| `src/lib.rs` | public API |
| `tests/` | round trips, known answers (`tests/data/kat.txt`), concurrency |

Benchmarks live in [`tools/bench/`](../tools/bench), the C reference harnesses in
[`tools/reference/`](../tools/reference), and decision records in
[`docs/decisions/`](../docs/decisions), for example
[0004: choice of XMSSMT-SHAKE256_40/2_256](../docs/decisions/0004-fips-parameter-set.md) (superseding [0001](../docs/decisions/0001-xmss-parameter-set.md)).
