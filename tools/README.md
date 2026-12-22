# tools

Development tools for the workspace. Run every command from the workspace root.

| directory | contents |
|---|---|
| [`bench/`](bench) | `xmss-bench`: benchmarks and byte-for-byte interop checks of `xmss-signer` against pq-xmss, oqs-native-xmss and the C reference; `run_benchmarks.py`, `report.py`, results in `bench/results/` |
| [`reference/`](reference) | harnesses for the XMSS reference C implementation: `build.sh`, the KAT generator `kat.c`, the benchmark `refbench.c`, and a CommonCrypto `<openssl/sha.h>` shim for macOS |

```sh
cargo build --release -p xmss-bench
cargo run --release -p xmss-bench -- interop          # interop checks
tools/reference/build.sh                              # optional: C reference (fetches third_party/)
python3 tools/bench/run_benchmarks.py                 # full benchmark matrix
python3 tools/bench/report.py > tools/bench/results/results.md
```
