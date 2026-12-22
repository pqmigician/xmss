# third_party

External source code used in this workspace.

| directory | source | commit | used by | how |
|---|---|---|---|---|
| [`leanvm-prover/`](leanvm-prover) | leanVM's experimental prover, as carried by [recursion.fast](https://github.com/Layr-Labs/recursion.fast) (MIT OR Apache-2.0) | `f7f8db2` | `xmss-stark-prover` | committed, workspace members, patched by `xmss-patches.py` |
| `xmss-reference/` | [XMSS/xmss-reference](https://github.com/XMSS/xmss-reference) (CC0) | `171ccbd` | `tools/reference/` (KAT generator, C benchmarks) | gitignored, fetched by [`fetch.sh`](fetch.sh) |

```sh
third_party/fetch.sh    # xmss-reference only
```

Rust implementations used for comparison (`pq-xmss`, `oqs-native-xmss`) come from
crates.io through `tools/bench/Cargo.toml` and are pinned by `Cargo.lock`.
