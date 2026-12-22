# leanvm-prover (vendored)

leanVM's experimental Keccak-f prover crates, as carried by the
[recursion.fast](https://github.com/Layr-Labs/recursion.fast) competition, used by
[`xmss-stark-prover`](../../xmss-stark-prover). These crates are workspace members and are
compiled into the prover. Unlike `xmss-reference/`, they are committed here, not fetched.

| | |
|---|---|
| origin | leanVM `fdb317982` (`crates/experimental_prover/*`, `verifier`, `keccak256`, `fiat_shamir_prover`), MIT OR Apache-2.0 ([`LICENSE-MIT`](LICENSE-MIT), [`LICENSE-APACHE`](LICENSE-APACHE)) |
| taken from | recursion.fast, branch `submissions/016b0ade-3a60-4d7a-a2ef-01ab05eb5041`, commit `f7f8db2568befc4cd9e1766529b8cec8409f9d73`, `submissions/final/prover/crates/` |
| version | `keccak_gkr` tree `1e1eaa7c`, `pcs` tree `86062b56`, `primitives` tree `20c51b0b` |
| credits | Hashcaster 2 (the GKR for Keccak), flock-core (the PCS), as their file headers say |
| their changes from leanVM | [`PATCHES.md`](PATCHES.md) (recursion.fast's own log) |

Crates: `keccak_gkr` (GKR reduction of batched Keccak-f over GF(2^128)), `pcs` (WHIR, ring
switch, stacked openings), `primitives` (binary fields, with a NEON backend on aarch64),
`parallel` (thread pool), `verifier` (portable verifier), `keccak256`, `fiat_shamir_prover`,
`fs6` and `tracing` (std-only shims that the others need).

## Why this version

recursion.fast has about 900 submission branches. About 250 of them carry Rust sources for
these crates, in 186 distinct versions; the rest are x86-64 assembly only. Each of the 53
most-used and most recent versions was built against the same harness and timed on proving
2^13 and 2^16 random permutations (Apple M4 Pro). `1e1eaa7c` was in the fastest group:
32.8 ms at 2^13 and 129 ms at 2^16, against 37.0 ms and 145 ms for the master branch's
copy. It is also the most common version (55 branches). Raw numbers:
[`tools/bench/results/prover-variants.txt`](../../tools/bench/results/prover-variants.txt).
Decision record: [0002](../../docs/decisions/0002-stark-prover-backend.md).

## Our patches

[`xmss-patches.py`](xmss-patches.py) applies them and is idempotent. Re-vendoring means
copying `crates/{parallel,primitives,pcs,keccak_gkr,verifier,keccak256,fiat_shamir_prover,tracing,fs6}`
from the commit above, then running the script.

1. `parallel`: the macOS-only `libc` dependency (recursion.fast builds on Linux only).
2. `keccak_gkr`: `batch_bench`'s helpers (transcript, commit, instance, opening) are always
   built and public. The harness part stays behind `bench`.
3. `rand` and `test-util` restored as dev-only, so the vendored tests run. `pcs`' tests,
   which don't compile in this version (upstream never builds them), are removed.
4. `verifier`: `verify_keccak_batch_with`, the batch verifier with a caller-chosen
   Fiat–Shamir seed and public input, and extra claims on the committed stack. It is
   additive; nothing existing changes.
5. `tracing` inherits the workspace lints.

Tests: `cargo test --release -p experimental_keccak_gkr -p experimental_primitives -p verifier`
passes. `experimental_pcs` is exercised through the prover's tests.
