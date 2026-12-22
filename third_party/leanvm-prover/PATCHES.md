# Vendored leanVM code (leanVM fdb317982, MIT OR Apache-2.0; LICENSE-MIT, LICENSE-APACHE copied from its root)

| crate here | leanVM path | `src/` |
|---|---|---|
| `crates/parallel` (`experimental_parallel`) | `crates/experimental_prover/parallel` | byte-identical |
| `crates/primitives` (`experimental_primitives`) | `crates/experimental_prover/primitives` | byte-identical |
| `crates/pcs` (`experimental_pcs`) | `crates/experimental_prover/pcs` | byte-identical |
| `crates/keccak_gkr` (`experimental_keccak_gkr`) | `crates/experimental_prover/keccak_gkr` | byte-identical |
| `crates/verifier` | `crates/verifier` | byte-identical |
| `crates/keccak256` | `crates/keccak256` | byte-identical |
| `crates/fiat_shamir_prover` | `crates/fiat_shamir_prover` | byte-identical |

Check: `diff -r ~/leanEthereum/leanVM/crates/experimental_prover/pcs/src crates/pcs/src` (and so on) prints nothing.
File headers (the flock-core / Hashcaster credits and copyright lines) are kept as written.

Edits outside `src/` only:

| file | edit | why |
|---|---|---|
| `crates/*/Cargo.toml` | `[dev-dependencies]`, `[[bench]]` dropped; `license` added; features `test-util` (primitives) and `bench` (keccak_gkr) kept as empty names, never enabled; the macOS-only `libc` of `parallel` dropped | offline, std-only: no crates.io dependency (rand, sha3, bench_harness, isa, allocator/jemalloc, tracing-subscriber stay out) |
| `crates/tracing` (new) | a no-op `info_span!` with `.in_scope`/`.entered`/`.enter`, fields evaluated by reference | leanVM's only `tracing` use (35 sites); the real crate would pull `tracing-core` and its global dispatcher into the `.s` |
| workspace `Cargo.toml` | `[profile.release]` fat LTO, one codegen unit, `panic = "abort"` | one LLVM module per tier for `--emit asm` |

Not vendored: `lean_vm_core` (Route B has no VM) and `stable_prover/*`.

## Edits to vendored `src/` (from R0, 2026-11-22)

The table above held until R0; these crates' `src/` now differ from leanVM by the edits below only, each marked
`lvm6` in a comment at the site. Every edit is a seam: with `fs6::v6()` off (the default) leanVM's flows are
byte-identical to leanVM's (checked: `smoke 14` gives P1's proof hash `20706a33…e5c7` and verifies natively).
`diff -r` against leanVM shows exactly these hunks.

| file | edit | why |
|---|---|---|
| `fiat_shamir_prover/src/transcript.rs` | `ProverState` holds `Backend::{Sponge, Chain}`; new `ProverState::v6(fs6::Transcript)` (sets `fs6::set_v6(true)`), `into_v6`, `chain`, `add_commitment`; every method dispatches: chain mode absorbs scalars/caps into `BODY`, `grind(g)` = `G(g)` (least nonce; `g = 0` nothing), `sample` = the pending ground draw, else `G(1)` if anything is pending or no group is open, else `D(1)`; `grind_sample` = least nonce that passes and is usable; `hint_merkle` writes leaf ‖ siblings to `BODY` and records V's leaf/node queries; `add_root` panics in chain mode | FORMAT6 §3–§5 (M1 D1/D2) behind leanVM's API, so pcs/keccak_gkr call sites are unchanged |
| `fiat_shamir_prover/src/lib.rs` | `grinding_bits` is a fn: v6 mode → `fs6::params::grind_for` (least `g ≥ 1` with `8c ≤ 7·2^g`, PARAM's rule), else `verifier::grinding_bits` (leanVM's `⌈log₂c⌉−3`); no longer `const` | FORMAT6 §6 grinds (`s` G(6), rounds G(2), `β` G(2), `r_seg/r_lane` G(3)) from the same call sites (R2's request) |
| `fiat_shamir_prover/Cargo.toml`, `pcs/Cargo.toml` | `fs6` path dependency | the seams |
| `pcs/src/merkle.rs` | `MerkleBuilder::new_committed`; v6 mode (`o6`): no cut, leaves = the trailing committed words of a row (no zero image) hashed through the oracle on the absorbing worker's connection, `finish` builds whole levels up to `fs6::log_cap_for_height` (P18: caps 2^7,6,5,5,5); `CutTree::commitment()` (root or cap), `open` returns committed-word leaves and siblings below the cap; `root()` panics in v6 mode | FORMAT6 §5 (368 B / 256 B leaves, caps, no root), oracle Merkle batched by levels |
| `pcs/src/whir.rs` | `config_for_rate`: v6 mode → `fs6::params::frozen_whir` (params6.json) or an error, never the f64 search; `Commitment.cap`; `commit` passes `n_lanes` as the committed words; the level commitment is sent with `add_commitment(tree.commitment())`; `LigeroWitness::root` `allow(dead_code)` | D1 frozen parameters (P1 §5); caps |
| `pcs/src/whir_config.rs` | `TAIL_GRINDING_BITS` uses `verifier::grinding_bits` | `fiat_shamir::grinding_bits` is no longer `const` |
| `keccak_gkr/src/batch_bench.rs` | `add_commitment(&commitment.cap)` | caps |
| `keccak_gkr/src/lib.rs` | one line: `pub mod tree;` (R2) | the tree batch |
| `keccak_gkr/src/tree.rs` (new, R2) | FORMAT6 §6.2: heap witness (`Tree`: rows, raw slots 0–7, middle at 8–32), the start (`δ`, `ρ`, `D^b`, `u`, `o₄…o₂₄`, then `Witness::prove`'s first claim with the middle at slot `8+l`), the middle opening on slots `8+l`, the input opening (constants off with the post-layer `r'_seg`, 4 low + top + 6 slot rounds, `pw^P/pw^L/pw^M`, 64 slices); calls leanVM's `prover::prove_layer` and `crate::first` unchanged; `open.rs`'s private round helpers copied verbatim; dev `Tamper`, `Tree::forge` | BLUEPRINT §2.3 v3; `prover.rs`, `open.rs`, `witness.rs`, `protocol.rs` untouched |

New crate `crates/fs6` (lvm6's own, not leanVM's): FORMAT6's codec, oracle (moved from the binary), transcript,
Merkle, frozen params, schedule and KATs. Binary: `oracle.rs` re-exports `fs6::oracle`; `stream.rs` is R4's driver;
`smoke6` mode; `kat` runs FORMAT6 KATs.

## Changelog

- 2026-11-22 (P1): vendored, src byte-identical; scaffold.
- 2026-11-22 (R0/R4): `crates/fs6`; the seams above; frozen WHIR table; driver with the two `SIGN`s (FORMAT6 §8),
  `W` default/fallback, `skel` mode; `grinding_bits` v6 rule (R2's request). Notes: `docs/lvm6/stages/RT-transcript.md`.
- 2026-11-22 (RT, FORMAT6 v2.2): `fs6` follows v2.2 (bind `B`, `vk` in `HDR`, seed `a₀ ‖ c ‖ HDR`, high part before
  cap, OOD grind index `i+1`, generic level count); driver and KATs updated; no change to vendored leanVM files.
- 2026-11-22 (R2): `keccak_gkr/src/tree.rs` (FORMAT6 §6.2 prover, the two ends around the unchanged layers); binary mode
  `tree6` (`prover/src/tree6.rs`); `refv` §6.2 check (`tools/refv/src/tree.rs`, bin `refv-tree`). Notes:
  `docs/lvm6/stages/R2-tree.md`.
- 2026-11-22 (R3): new crates, lvm6's own (no vendored `src/` edited): `crates/r3core` (stack layout, prover-side
  stack claims, FORMAT6 §6.1/§6.5/§6.6 prover, the WHIR part transcribed from R1's KAT generator), `crates/r3sponge`
  (§6.3), `crates/r3typed` (§6.4a), `crates/r3mb` (§6.4b; vendors leanVM's `lean_vm_core/src/{gkr.rs, leaf.rs}`
  with the patches listed in its own section when they land), `tools/r3v` (bin `refv-full`, dev). Workspace members
  added; binary mode `full6` (`prover/src/full6.rs`, `r3core` dependency). Notes: `docs/lvm6/stages/R3-node.md`.
- 2026-11-23 (R5, `docs/lvm6/stages/R5-perf.md`): proofs byte-identical (leaf `6b3fd130…` = R1's `kat-full`, node
  `4b61596d…`; 1/4/8 threads; tiers v2/v4p/v4). Vendored `src/` hunks, each marked `lvm6 (R5…)`, additive only:
  `pcs/src/lib.rs` `pub mod open6;`, `pcs/src/stack_open.rs` `pub(crate) use basis::six;`,
  `pcs/src/stack_open/basis.rs` `pub(crate) mod six;`. New lvm6 files inside `pcs`: `src/open6.rs` (public wrappers of
  leanVM's `whir_lanes::LaneRounds`, `whir::Dense`, `whir_induce::induce_basis_auto`, unchanged) and
  `src/stack_open/basis/six.rs` (`initial_basis6`: leanVM's `initial_basis` for FORMAT6 §6.5's list: point terms as
  leanVM's, ring terms at their own offsets with their own map's coordinate weights, "lane terms" `low ⊗ gamma` on one
  lane for the dense weights; `Low::from_table`). lvm6 crates: `r3core/src/open6.rs` (`open` drives those pieces through
  the v6 transcript; R3/R1's naive dense opening kept as `open_naive`, `LVM6_OPEN=naive`; `LVM6_OPEN=cmp` dev check of
  level 0's first table, naive vs terms, per claim kind), `fs6/src/oracle.rs` (`Local` batches through
  `keccak256::hash_many_from_state`, 8-way on AVX-512; scalar fallback `LVM6_KECCAK=scalar` or `LANES = 1`; test
  `r5_tests`), `r3typed/src/circuit.rs` (`phi_q_many`: `Φ_Q` at the 44 line points in one pass, eight points per `F128x8`; test
  `tests/r5_phi.rs`) and `prove.rs` (§6.4a calls it; dev `LVM6_R5_LAPS`), and, dev only and NOT applied here (the driver is R3's):
  `LVM6_STOP_AFTER=node.<phase>` in R5's copy of `prover/src/prove6.rs` (a development copy, branch `r5`).
- 2026-11-23 (R6, `docs/lvm6/stages/R6-perf.md`): proofs byte-identical (leaf `6b3fd130…`, node `4b61596d…`; 1/4/8
  threads; tiers v2/v4p/v4). No vendored leanVM `src/` file changed (`diff -r` against leanVM shows only the R0–R5
  hunks above). lvm6 files: `keccak_gkr/src/tree.rs` (§6.2): `Tree::new` permutes each level eight states at a time
  with leanVM's `keccak_f_many` (`keccak256` lanes) and keeps every row's whole output state (`Tree::outputs`);
  `Tree::output_claim` replaces `OutputClaim::of_inputs` in `prove_tree` (no second pass of 2^19 permutations; each
  lane's words through leanVM's MLE kernel, `packed_eq` of the low 10 variables and `dot_base`, scaled by `eq` of the
  high ones: the same field elements); `Tree::witness` writes the raw slots a column at a time (no forgery lookup when
  there is none); `instance_slices` tests a chunk for zero 64 words at a time. New test `keccak_gkr/tests/r6_tree.rs`
  (outputs, digests, raw slots and `output_claim` = `of_inputs` at 2^12 blocks). `r3typed/src/prove.rs` (§6.4a): the
  folds and the zerocheck / product-sumcheck round sums eight pairs at a time in leanVM's `F128x8` (`even_odd`,
  `mul_unreduced`, one reduction per sum) on the AVX-512 + VPCLMULQDQ tier (`PACKED`), the scalar loops elsewhere.
  Dev knobs (`LVM6_R6_LAPS`, `LVM6_STOP_AFTER=tree.<sub>`/`sponge`/`typed`, `LVM6_R6_SKIP_TREE`,
  `LVM6_R6_SKIP_LAYERS`) are in R6's copy only (a development copy, branch `r6`), NOT applied here.
- 2026-11-23 (R7, `docs/lvm6/stages/R7-int.md`): the deployed circuit `Q` (NODE3's exporter blob). No vendored leanVM
  `src/` file changed. Stub-`Q` proofs byte-identical (leaf `6b3fd130…`, node `4b61596d…`; `refv kat-full` on the stub
  leaf reproduces R1's `kat-full` byte for byte). lvm6 files: `r3typed/src/circuit.rs` (blob sections in any order:
  `MINIBUS`, `POWBITS`, new `BITS` (`y nb d_0 … d_{nb−1}`: word `d_i` = bit `i` of word `y`) and `BOUT` (`y k a d`:
  `LvmBits.BOut.word` shl/shr/bit/fld), checked: every derived word a `com` word defined once; the blob's `MINIBUS`
  kept for r3mb, `minibus()`), `r3typed/src/witness.rs` (`solve_plan`: `OUT` rows, BITS rows and BOUT lines in one
  Kahn order, ties rows-then-BITS-then-BOUT; BITS filled at `b = 0` too; dev `diagnose`: every violated slot, the
  accumulator tie rows), new `r3mb/src/export.rs` (the blob's `MINIBUS` tables: seed arrays over `STREAM` cells,
  read tables over `T` words, `fin`/`cnt` at the export's stack words; `tables_in_use`/`witness_in_use`, stub
  otherwise), `r3mb/src/{tables.rs,prove.rs,typed_mb.rs}` (committed columns anywhere on the stack; r3mb writes only
  `MB_LO..MB_HI` and checks the others are already on the stack; claims 50–52 dense on the aligned block holding every
  column, `claim_block`, the same polynomial as Lean's `mbClaimsG` parts; `tables_unchecked` for the verifier),
  `prover/src/prove6.rs` (`r3mb::export::witness_in_use`; dev `LVM6_TY_DIAG`), `prover/src/full6.rs` (dev
  `LVM6_LEAF_FROM=DIR`: step 1 from a saved leaf), `tools/refv/src/{full.rs,main.rs}` (`tables_in_use`; `kat-full`
  records the mode from `HDR.b` and the blob's Keccak). Tests: `r3typed/tests/r7_bits.rs`, refv `tests/mb.rs`
  `export_round_trip` (columns in slots 33/36/38, block `2^22`).
- 2026-11-23 (R7, second merge, `docs/lvm6/stages/R7-int.md` §2b): node proofs on q6-node4. `r3typed/src/witness.rs`:
  the sponge link (`SpongeLink`, `sponge_link`, `witness_linked`; `Q` reads `X`/`Y` of the rows from `split` through
  `ks`: `X` from `XSRC` or the copy rows, the rows run as Kahn steps, the caller writes `X` and regenerates the sponge
  rows, every `ks` word asserted), `CSUM` steps (Q_sig's WOTS checksum bits), `Readd` steps (every mini-bus read value
  word = its seeded cell's value at the solved address, MBT's/season 1's semantics; the `OUT` entry moves to the row's
  W word), every derived word defined once (asserted); `r3typed/src/circuit.rs`: `CSUM`, `XSRC` sections;
  `prover/src/prove6.rs`: `witness_linked`, `X` write and sponge regeneration, dev `LVM6_X_CHECK`;
  `r3mb/src/export.rs`: dev `LVM6_MB_DIAG`. Stub proofs byte-identical (`6b3fd130…`, `4b61596d…`); q6-node4 leaf
  `cfc24373…`, node `d14a552f…`, 1/4/8 threads, `refv-full` ACCEPT.
- 2026-11-23 (R8, `docs/lvm6/stages/R8-rel.md`): the circuit `Q` is embedded; no vendored leanVM `src/` file changed.
  New `r3typed/src/qbin.rs`: `Loaded` (the normalized, checked circuit with its POWBITS/BITS/BOUT/CSUM/XSRC/MINIBUS
  sections) in one layout, two encodings: compact (`LVM6QC2`, LEB128 varints, entries as `Δx·4+o`, zigzag `Δy`, a
  coefficient-table index) and raw (`LVM6QR2`, fixed 8-byte words); header = magic, the text blob's Keccak-256, `src`
  (raw: the Keccak-256 of the compact file), a 64-bit payload checksum, the length; `decode` bounds every count.
  Feature `embedded-q` (r3typed, forwarded by the prover): `extern` symbols `lvm6_qblob`/`lvm6_qblob_len`, defined
  by `qblob.s` (`tools/qblob-asm.py`: `.rodata` `.quad` lines; no `.incbin`), one file linked beside the tiers.
  `r3typed/src/circuit.rs`: `load()` = embedded (the setup's raw `$RF_SETUP/lvm6-q.bin` if its `src` and checksum
  match, else the embedded compact form decoded and checked; `$LVM6_Q_BLOB` ignored) → `$LVM6_Q_BLOB` text (dev,
  `load_text`) → the stub. `r3typed/src/witness.rs`: `prewarm` computes the witness plan of the circuit in use once
  (`solve_plan_aux` with its aux rows, its sponge link, the static mini-bus read pairs `readd_pairs`); `solve_z` uses
  it only when `cached_plan` finds the same inputs, else computes as before. `prover`: `qpack BLOB OUT` (dev: the
  compact form, round-trips both forms), `setup` writes `lvm6-q.bin` after the tier self-test (a write failure is
  logged, not fatal), `stream` calls `prove6::preload` (load `Q` + plan) before `ready`, `full6` before step 1
  (`LVM6_NO_PRELOAD=1` dev skip), `info` prints the embedded `Q`'s identity. `build-asm.sh --q QBIN` (feature
  `embedded-q`, `qblob.s` into `build/`, cargo's discarded link gets `qblob.o`) and `GCC=` (the link's driver). Test
  `r3typed/tests/r8_qbin.rs`. Proofs byte-identical: q6-node4 leaf `cfc24373…`, node `d14a552f…`.
- 2026-11-24 (R9 = PORT17 package R1, `docs/lvm6/stages/R1.md`): the shape is a build choice; no vendored leanVM
  `src/` file changed except `pcs/src/merkle.rs` (one call: `log_cap_for_height` takes the shape). `fs6`: feature
  `p17` (forwarded by `lvm6-prover/p17`, `refv/p17`, `r3v/p17`), `params::P17` (FORMAT6 v2.6, P17-freeze §1.1) and
  `params::SHAPE` (`P18` by default); `Shape` gains `relayout`, `trace_rows`, `qs`, `pi_len`; `typed_phases` reads
  `sh.relayout`; `frozen_whir` and `log_cap_for_height` take the build's/the given shape. `r3core::layout`: one
  `Place` slot map per shape (`P17`: STREAM 33 with `sB = 2^17`, SP 34–35 at block offset 17, com 36–39, Y 40,
  mini-bus 41, X 42) and `const` asserts tying every block to its slot; `SP_MU` is 19 at both shapes, `y_off` uses
  `2^(κ−13)` lane blocks a slot. `r3sponge::TRACE_ROWS` = the shape's `B`, checked against the child's trace stream
  in `prove6` (node mode with the sponge part). `r3typed`: the stub's σ/S_flat/com from the layout, `TY_SENT`/
  `TY_DRAWS` (176/84, 174/83), `Circuit::check` requires the σ region at `sB`, the qbin magics' last byte is a shape
  tag (0 = `P18`, unchanged; 17 = `P17`). `prover`: `kat` checks the shape's tally (v2.6: 205,912 B / 3,806 / 561)
  and the v2.6 positions examples; `selftest` exits 3 on a KAT failure and `setup` then fails instead of capping
  every tier at v2. refv: `shape::p17`, `shape::active`, `FULL_QS` = the shape's `qS`, the typed tamper item
  `106 + 2·relayout`. `P18` proofs byte-identical: q6-node4 leaf `cfc24373…`, node `d14a552f…`.
- 2026-11-24 (R9 = PORT17 package R2, `docs/lvm6/stages/R2.md`): the release build at `P17` on the real `Q`; no
  vendored leanVM `src/` file changed. `build-asm.sh --shape p18|p17` (default `p18`, whose cargo line is
  unchanged): `p17` builds every tier with the feature `p17` (`embedded-q,p17` under `--q`), and the qbin's shape tag
  (its magic's last byte, 0 or 17) must match the shape. refv `tests/mb.rs` reads the build's `SHAPE` (no `P18`
  alias); `export_round_trip`'s claim block is (4, 22) at `P18` and (2, 22) at `P17`; 9 pass and 1 is ignored at both shapes.
  `P17` proofs on q6-p17 (blob sha256 `857d6adc…3eee`, Keccak `fe3b8c27…74ad`): leaf `ce5ad442…d8dd`, node
  `44b51fd6…3f08` (Keccak-256 of `full6.signed`), 1/4/8 threads and the shipped binary at v4p and v2 identical,
  `refv-full` ACCEPT, 65 tampers each rejected.
- 2026-11-25 (`mem-reuse`, prover speed only; proofs byte-identical, no vendored leanVM `src/` file changed): the
  binary sets glibc malloc to keep freed memory (`prover/src/mem.rs`: no `mmap`ed chunks, no trim, one arena) and
  grows and pre-faults a 3 GiB heap before `ready` (`MADV_HUGEPAGE`, every page written on the pool); the driver no
  longer hashes the data a second time on the SNARK branch (`stream.rs`: `prove6` returns `c`). Own crates:
  `r3typed::witness` precomputes, per row of the kept plan, its entry range and its solve constants (`RowFast`: the
  inverse `solve_k` took per row is a constant of `Q`) and checks the relation on the pool (`first_violation_par`);
  `r3typed::prove` runs §6.4a's four passes over `Q`'s entries on the pool (`mat_abc_par`, `wiring_u_par` over
  entries ordered by `y` at preload, `mats_par`); `r3core::open6` buckets dense lane terms by a hash computed on the
  pool and compared exactly (`LaneIndex`), and zeroes level codewords on the pool (`zeroed_f64_par`);
  `fs6::oracle::batch` counts its report's bytes per chunk, not with two shared atomics per query;
  `keccak_gkr/src/tree.rs` (lvm6's file) zeroes the stack on the pool. Field sums are exact (`F128` addition is
  XOR), so no split or order changes a bit. `P17` proofs on the shipped `Q`: leaf `ad6b5e8b…` and node `1af2435b…`
  (sha256 of `full6.signed`; Keccak-256 `ce5ad442…`, `44b51fd6…`), unchanged, at v4 and v4p; v2 leaf unchanged.
- 2026-11-26 (`h4`, prover speed only; proofs byte-identical, steps 1–16, no Lean file changed). Vendored leanVM
  `src/` hunks, each marked `lvm6 (H4)`, additive only: `keccak256/src/lanes.rs` `hash_many_keyed` (Keccak-256 of
  `k ‖ q` for `LANES` inputs read in place at a stride, `k` 32 bytes, `|q|` whole words; the AVX-512 `absorb_keyed`
  is the existing `absorb` with per-input row offsets and a lane offset), `keccak256/src/lib.rs` (its export),
  `parallel/src/lib.rs` `in_task()`. lvm6 files: `fs6/src/oracle.rs` (`Oracle::ask_rows_here`, default = the copying
  form, `Local` hashes in place; `batch_rows`; `spread` runs on the compute pool unless called from a pool task, dev
  `LVM6_SPREAD_SPAWN` for the old scoped threads; test `r5_tests` covers the in-place rows), `fs6/src/merkle.rs`
  (`Tree6::build_rows`; node levels read `prev[2j] ‖ prev[2j+1]` in place), `r3core/src/open6.rs` (leaves hashed from
  the codeword rows; `codeword_buffer`: only the message block is written, the in-place encode writes the rest
  before reading it, dev `LVM6_H4_POISON=1` fills the rest with a pattern to show it), `r3typed/src/circuit.rs`
  (`PhiByY`, `phi_q_many_by_y`: Q's entries grouped by `y`, `c = 1` first, `eq(o)·eq(x_low)` one table; R5's form kept
  as `phi_q_many_runs`, dev `LVM6_PHI=runs`), `r3typed/src/prove.rs` (`zeros_par`; no single-thread zero fill of the
  vectors every element of which is written), `prover/src/prove6.rs` (`preload` builds `PhiByY` before `ready`).
  Proofs [measured, Mac arm64 native, fixed oracle keys]: full6 leaf `ce5ad442…`, node `44b51fd6…`, P17G node
  `38daf29c…` (Keccak-256), also with `LVM6_H4_POISON=1`; 16-step streams sha256-identical to the P17G prover's.
- 2026-11-26 (H6, shape B: the pure-node final proof; `h6-work/SPEC-B.md` v1). No vendored `src/` edit except
  `r3mb/src/lv/leaf.rs` (lvm6 H6: the fingerprint grind `fs6::schedule::mb_grind_ab(mu)`, 16 at depth 12 as before, 17
  at depth 13). lvm6 files: `fs6` (`params::PB`, `final_is_b`; `schedule::{MAGIC_B, fixed_parts_b, typed_phases_b,
  mini_bus_at, parts_of}`; test `shape_b_counts`), `r3core/src/layout.rs` (`SpLay`, `SP17`, `layout::b` with `reloc`),
  `r3core/src/open6.rs` (`M` and lanes from the shape), `r3sponge` (generic over `SpLay`: `generate_on`,
  `prove_sponge_on`, `cont_rows_b`), `r3typed/src/prove.rs` (`prove_typed_b`, `regions_b`, `region_weight_at_b`),
  `r3mb` (`check_static_at`, `MbWitness::new_at`, `export::{relocate_b, combine_b, tables_b}`), `prover/src/prove_b.rs`
  (new), `stream.rs` (SIGNs 29/30/31), `full6.rs` (dev flag `pureb`), refv (`sponge::verify_on`,
  `typed::verify_typed_b`, the `pre` hook for `p_B`, `shape::pb`, `lanes0_of`, kat-full tampers for shape B). P17
  proofs unchanged [measured-Mac]: full6 leaf `ce5ad442…`, steps 1–15 of a 16-step stream sha256-identical to h5's.
  Shape B [exact]: |π| 131,784, `qS` 2,726. Tiers regenerated from `c82cd9a` [measured-x86]: v2 `6486fda6…79b9`, v4
  `1eeb4273…c45b`, v4p `010718f2…d6c0`, dispatch.s and qblob.s unchanged, link `837e3a5f…6dff`; on the v2 link the
  shape-B node `0f819a9b…ef76` and the P17 node `44b51fd6…3f08` equal the Mac's.
- 2026-11-27 (H7, the speed shape `P17S` = C4″ for steps 1–15 and step 16's leaf child; `h7-work/SPEC-S.md` v2). No
  vendored leanVM `src/` file changed. `fs6`: `params::P17S` (levels `(20,7,368,117,6,18,2,528_103,10,16,14)`,
  `(18,6,256,56,4,14,4,66_791,10,16,18)`, `(18,6,256,28,4,10,8,17_812,10,16,20)`, `(15,6,256,28,4,6,9,1_640,10,16,12)`,
  `(12,6,256,29,4,2,10,235,10,13,10)`, batch grind 17; `|π|` 247,528, `qS` 4,270, `B` 4,020) is `SHAPE` under the feature
  `p17` (the feature keeps its name; `P17` stays as a constant for its KATs); `PB` is built `..P17S` (its children's
  `B`); `final_shape`/`final_is_b` key on `P17S`; `schedule::trace_len` (`hashedLen6` from the item lists; reproduces
  P18's 544,152 and P17's 518,928); test `kat::p17s_counts`. Header magic stays version 1. `prover kat`: the P17S
  schedule line. `r3typed::qbin`: shape tag `0x53` (`'S'`) for P17S, so a P17 qbin or setup cache is refused by name;
  `build-asm.sh --shape p17` wants tag 83; `tools/qblob-asm.py` accepts it. refv: `shape::p17()` = P17S (name "P17S").
  Q = Q_S (export-c4pp blob Keccak `e917082a…937c`, qbin sha256 `e0da8583…8529`). Shape B unchanged: `|π|` 131,784.
  [measured-Mac] 16-step stream (fixed test keys): steps 1–15 |π| 247,528 / qS 4,270, step 16 |π| 131,784 / qS 2,726,
  refv 16/16 ACCEPT, 2 keyed replays byte-identical; refv kat-full tampers 65/65 (P17S node), 65/65 (leaf), 63/63 (B).
  Tiers regenerated [measured-x86, rf-yukon, gcc 13.3.0, `build-asm.sh --variants "v2 v4p v4" --shape p17 --q`]: v2
  `ea4e7a94…a56a4f`, v4 `4f8891a5…e55952`, v4p `4202e265…9da4e2`, dispatch.s `a562a40a…4bd8` (unchanged), qblob.s
  `a66b1e04…f98a96c`, link `b8b96e82…25331e`; on that link (v4p and v2) the full6 leaf, node and shape-B node equal the Mac's.
- 2026-11-27 (H7, build only): `build-asm.sh` aligns every function to 64 bytes (`-align-all-functions=6`, was 4):
  the hot GKR code's placement mod 32/64 moved with unrelated size changes upstream and cost the tree phase
  +0.035 s a proof on Skylake-SP (no code change in it: `h7-work/LOG-P.md`). Proofs byte-identical. Tiers regenerated
  [measured-x86, rf-yukon]: v2 `f962650d…13cca1`, v4 `18eb49f0…a6703f`, v4p `dca79ea1…56dfb7`, dispatch.s and qblob.s
  unchanged, link `1fced6a5…f9a50d`; full6 leaf/node/shape-B keccaks on it equal the Mac's.

## Prover speed-up `phi-factor` (2026-12-04; proofs byte-identical)

Agent: Claude Opus 5.5 (Claude Code). Entry code only (`r3typed`, not vendored leanVM): no Lean file, claim, verifier,
`Q` or schedule changed; every proof is the same bytes (full6 leaf `63c1b602…`, node `f32c15bc…`, shape-B node
`6315885b…`, Keccak-256 of `full6.signed`, at v4; the leaf also at v4p).

1. **`Φ_Q` at §6.4a's 44 line points** (`r3typed::circuit::phi_q_many_by_y`), every step exact in `E`:
   - products accumulate unreduced (`Prod8`, XOR of the carry-less partials) and are reduced once per sum;
   - within a `y` group the `c = 1` entries of one `x_high` are summed first (XOR of `eq(o)·eq(x_low)` rows), then
     multiplied by `eq(x_high)` once (1.83 M entries, 0.76 M groups); the `c ≠ 1` entries likewise, and inside a
     group the entries of one `c` are summed before the one product by `c` (`PhiByY`'s sort key, built before
     `ready`, now `(y, c ≠ 1, x_high, c, x, o)`);
   - the runs of one `y_high` sum `eq(y_low)·inner` and multiply by `eq(y_high)` once.
   39 ms → 23 ms a node step on the EPYC 9R14 (8 cores).
2. **The wiring weight `u` and `M̃_o(r_x, r_y)`** (`r3typed::prove::{wiring_u_par, mats_par}`): per word `y`, the
   inner sums `Σ c·eqx(x)` per `o` (no product when `c = 1`), then one product by `g_o` (resp. `eqy(y)`).

## Prover speed-up `overlap` (2026-12-04; proofs byte-identical)

Agent: Claude Opus 5.5 (Claude Code). Entry code only (`prover/src/prove6.rs`, `prover/src/prove_b.rs`,
`crates/r3sponge/src/witness.rs`; no vendored leanVM code): no Lean file, claim, verifier, `Q` or schedule changed;
every proof is the same bytes (full6 leaf `63c1b602…`, second leaf `8a2ed3ca…`, node `f32c15bc…`, shape-B node
`6315885b…`, Keccak-256 of `full6.signed`, at v4; the leaf also at v4p and v2).

1. **sponge-once** (`r3sponge::SpongeChain`): `SpongeWitness::generate` is split into `SpongeChain::run` (the serial
   row chain, writes `Y`) and `finish` (leanVM's `Witness::generate` into `SP`); `generate_on` = `run` + `finish`.
   A node step used to generate the whole sponge witness twice (before the typed witness, and again after `X` is
   written). Now: `run` before the typed witness, `rerun` after `X` is written (recomputes each row's input from the
   stack and the previous output and permutes only rows whose input changed: an unchanged input has the same output,
   so this is the same chain), then one `finish`. Shape B's `copy_blocks` keeps only the copies' `Y` (`moved_words`),
   so it never calls `finish`; its 2^14-row batch starts from the two copies' chains (`SpongeChain::joined`) and runs
   `rerun` on the shape-B stack (every row checked against the stack's messages; none differs) before `finish`.
2. **overlap** (`prove6`): the non-tree witness blocks (`STREAM`, the sponge chain, the typed witness, `X`, `SP`, the
   mini-bus columns) are computed on a second thread while the main thread builds the data tree and leanVM's tree
   witness. They read and write only stack slots 33–42 (`UPPER`), and the tree witness leaves slots 33–63 zero
   (`Tree::witness` fills them), so the second thread writes into a zeroed scratch stack (allocated by `preload`
   before `ready`, reused across steps) and the two stacks swap slots 33–42 afterwards: the stack is word for word
   the sequential one, and the scratch is zero again. The typed witness waits for `HDR` (data root) over a channel;
   the stream and the sponge chain do not need it and overlap `Tree::new` as well. `LVM6_SCRATCH_CHECK=1` (dev)
   asserts the scratch is all zero after the swap (checked on leaf, node and final steps).
3. **Shape B** (`prove_b`): the two copies (`copy_blocks` of child A and of child B) are independent and run on two
   threads; the moves into shape B's stack run on the pool (`reloc` is injective over both copies:
   `LVM6_RELOC_CHECK=1`, dev, asserts it); the `Y` sanity check reads lane-major (contiguous) instead of row-major
   (stride 2^14 words).

The `parallel` pool takes one dispatcher at a time (its dispatch mutex), so the second thread's pool calls
(`first_violation_par`, `finish`) interleave with the tree's; the pool's per-worker state is used only inside a dispatch.
Measured on the EPYC 9R14 (full6, node step): witness phase ≈ 96 → 83 ms; shape-B node 0.741 → 0.684 s.

## Prover speed-up `thp-heap` (2026-12-04; proofs byte-identical)

Agent: Claude Opus 5.5 (Claude Code). `prover/src/{stream.rs,full6.rs,mem.rs}` only. The runner kills a step's
sandbox at `done` and stops the clock when every process in it is dead (`harness/rfh/sandbox.py` `kill_tree`), so
the kernel's teardown of the prover's address space is on the clock (the `kill_s` of `stream.jsonl`, ≈ 35–45 ms a
step before). Measured on the EPYC 9R14 (kernel 7.0, THP `madvise`), SIGKILL to death of a process holding anonymous
memory: about 6 ms a GiB of transparent huge pages, about 55 ms a GiB of 4 KiB pages. The prover's 3.6 GB were
3.14 GB huge pages (the `mem-reuse` prefault, advised `MADV_HUGEPAGE`) and 0.46 GB of 4 KiB pages: what `preload`
allocates before the prefault (`Q`, its witness plan, `PhiByY`, the `overlap` scratch stack). Now the prefault runs
first and is 1 GiB larger (`PRELOAD_BYTES`), so `preload`'s tables are carved from the advised heap: every anonymous
page is a huge page (`AnonHugePages` = `Anonymous` in `smaps_rollup`), and SIGKILL to death of a full6 process went
47 → 15 ms. Nothing the proof reads depends on addresses; the prefault stays in the untimed start-up.

## Prover speed-ups `grind-lanes` and `no-zero` (2026-12-04; proofs byte-identical)

Agent: Claude Opus 5.5 (Claude Code). Proofs byte-identical (full6 leaf `63c1b602…`, second leaf `8a2ed3ca…`, node
`f32c15bc…`, shape-B node `6315885b…` at v4; the leaf also at v4p and v2).

1. **grind-lanes** (`keccak256::hash_nonces_from_state`, `fs6::oracle::Local::ask_nonces_here`): a grind's
   candidates `k ‖ prefix ‖ LE64(ν)` share everything but the nonce, so after the shared whole blocks (as before) the
   final block is built in the vector lanes: the template (rest, padding) is splatted once, and only the one or two
   lanes the nonce covers differ per input (`ν << 8·(r mod 8)` and the carry into the next lane). No staging buffer
   of `rest ‖ nonce` per candidate and no gather/transposes on the way in. Used when the final block is the only one
   (`rest + 8 < RATE`, every grind of the schedule); otherwise the staged path as before. Test
   `fs6::oracle::r5_tests::nonces_match_scalar` (prefix lengths 0–300 across block edges, nonces near `2^64`)
   against the one-query form. Shape B's ten large grinds (11.4 M candidates): ≈ 95 → 85 ms.
2. **no-zero** (`keccak_gkr::tree`): `Tree::new` allocated its `inputs` and `outputs` rows with `vec![[0; 25]; 2n]`
   (a 2 × 52 MB memset on one thread, the prover's heap being reused) and `Tree::witness` zeroed the 64 MB stack on
   the pool; every one of those words is written before it is read (the leaves, then each level, then row 0;
   `Witness::generate` only stores into slots 0–49 and zeroes the rest, then slots 8–32, 33–63 and 0–7 are
   written), so they are now `uninit_vec`s (checked: a stack pre-filled with a nonzero pattern gives the same
   proofs). The middle states' move to slots 8–32 and the zeroing of slots 33–63 run on the pool (the move in two
   rounds, lanes 0–16 then 17–24, so a slot is read before it is overwritten, as the ascending `copy_within`s did),
   and the digests are collected on the pool. `Tree::new` 12.5 → 8 ms, `Tree::witness` 64 → 57 ms.

## Prover speed-ups `prefault-fit` and `early-release` (2026-12-04; proofs byte-identical)

Agent: Claude Opus 5.5 (Claude Code). Memory only; every proof byte unchanged (full6 leaf `63c1b602…`, second leaf
`8a2ed3ca…`, shape-B node `6315885b…` at v4; the leaf also at v4p and v2). A step's process is killed at `done` and
the clock stops when it is dead, so the kernel's teardown of its pages is timed (≈ 3.4 ms a GiB of huge pages here).

1. **prefault-fit** (`prover/src/mem.rs`): the start-up prefault was 3 GiB + 1 GiB, every page touched, so every
   step tore down ≈ 4.1 GB at its exit. A tracking allocator (dev) shows the heap peaking at ≈ 2.0 GiB beyond
   `preload`'s 0.45 GiB in leaf, node and shape-B steps alike (the data tree's GKR witness, 1.22 GiB, and level 0's
   codeword, 0.38 GiB, are live together); with smaller prefaults the faults counter shows where it stops fitting
   (≈ 2.45 GiB in all). Now `STEP_BYTES` = 2.25 GiB, `PRELOAD_BYTES` = 0.5 GiB: peak RSS 4.11 → 2.83 GB, no extra
   faults; `kill_s` 16 → 11.5 ms.
2. **early-release** (`keccak_gkr::big`, `witness::Extent`, `prover/src/mem.rs`): the GKR witness's round states
   (1.22 GiB) are dead once §6.2 is proved. `keccak_gkr` now hands that buffer, when the witness is dropped, to a
   release hook if the prover installed one; the prover's hook sends it to a helper thread that returns its whole
   huge pages to the kernel (`MADV_DONTNEED`) while the pool proves §6.3 on, and the range is never freed into the
   heap (so nothing reuses it and faults it back in). Step 16 removes the hook before its leaf proof (`keep_heap`):
   shape B's own buffers (≈ 2.1 GiB at their peak) reuse that heap. `kill_s` 11.5 → 7 ms on steps 1–15.

## Prover speed-up `fused-commit` (2026-12-04; proofs byte-identical)

Agent: Claude Opus 5.5 (Claude Code). `pcs::ntt::AdditiveNttF64::encode_interleaved_in_place_with` (new: the in-place
encode with leanVM's existing row sink, `transform(.., Source::InPlace, Some(on_rows), false)`) and
`r3core::open6::encode_commit`: every WHIR commitment of the opening (level 0's `commit0`, levels ≥ 1's `commit_e`)
hashed its leaves in a second sweep over the finished codeword (`Committed::build`: 384 MiB at P17S's level 0, 512 MiB
at shape B's level 1). Now each block of rows the encode finishes is hashed by the pool task that finished it, while it
is in cache, with the same queries through the same oracle (`ask_rows_here`, which leanVM's own `MerkleBuilder` also
calls from pool tasks), and the levels above are built as before (`Tree6::from_leaf_digests`). Same digests, same
tree. Level 0's commitment ≈ 72 → 68 ms in a node step; shape B's ≈ 5 ms less.

## Prover speed-up `fused-sumcheck` (2026-12-04; proofs byte-identical)

Agent: Claude Opus 5.5 (Claude Code). `r3typed::prove` (§6.4a, the entry's own code): (1) the wiring's product
sumcheck reads `z` as base-field words (`product_sumcheck_base`; it was first copied into a 2^22-element `F128`
vector, 2^23 in shape B), and from its first fold on, one pass folds `u` and `s` and sums the next round's `c₀, c₂`
over the folded values (`fold2_sum`; was a sum pass, then two fold passes); (2) `mat_abc_par` (now
`mat_abc_copies`) zeroes each task's own range before adding into it instead of a separate zeroing pass, and writes
shape B's two copies into one vector each (no concatenation copies); (3) the region values `reg_val` sum each region on
the pool. All arithmetic is in `E = GF(2^128)`: sums are XORs and products exact, so regrouping gives the same field
elements. (A fused fold + sum for the zerocheck rounds measured no faster — they are compute-bound — and was not
kept.) §6.4a ≈ 49 → 46 ms in a node step; shape B's ≈ 111 → 92 ms.

## `early-release` extended (2026-12-04; proofs byte-identical)

The release hook moved to `primitives::release` (`keccak_gkr::big` re-exports it), and `r3core::open6::open` also
hands it level 0's codeword (0.38 GiB at P17S) once level 0 is opened. `kill_s` (SIGKILL to dead, a node-step full6
process) 7 → 4.7 ms.

## Prover speed-up `relation-late` (2026-12-04; proofs byte-identical)

Agent: Claude Opus 5.5 (Claude Code). `r3typed::witness::witness_full` checked the relation `A·B + C = 0` at every
slot (`first_violation_par`: a pass over `Q`'s 2.88 M entries) on the witness thread, 12 ms of its critical path
(`overlap`), contended with the tree witness on the pool. §6.4a computes exactly those products moments later
(`mat_abc_par`: `M_A z`, `M_B z`, `M_D z + M_W z`), so `witness_linked` (the prover's path, P17 and shape B's copies) now
leaves the check to §6.4a (`TypedWitness::checked`), which asserts `a[x]·b[x] + c[x] = 0` on those vectors
(`assert_relation`, ≈ 1 ms on the pool) before anything of the proof is sent; the other entry points still check in
the witness. A step whose witness fails it panics before its proof exists, as before. Tested by flipping one product
(dev build): the prover stops with "the relation fails at slot …". Witness phase ≈ 71.7 → 68.7 ms (now bounded by the
tree witness).

## Prover speed-ups `batch-zero` and `region-par` (2026-12-04; proofs byte-identical)

Agent: Claude Opus 5.5 (Claude Code). (1) `r3core::open6::terms6_where` (§6.5's batch): every dense claim allocated
and zeroed its own `2^μ` weight table (a serial `vec![0; 2^μ]` per claim, the batch's largest cost). Now one table of
the largest kept dense claim's size is zeroed on the pool once (`zeroed_f128_par`); each claim fills it, and
`dense_lane_terms` returns the `2^low_vars` blocks it touched, which `clear_blocks` zeroes again on the pool for the
next claim. Untouched blocks stayed zero, so every claim reads the same table as before. (2) `r3typed::prove`'s
`region_claim` / `region_claim_b` fills (`w[i] += hi·lo[i]` over a region's `eq` table) run on the pool
(`add_scaled_par`) instead of one thread. Exact field arithmetic: the same elements. §6.5's batch ≈ 25 → 15 ms in a
node step, ≈ 52 → 30 ms in shape B.

## Prover speed-ups `exact-rows`, `tile-fill` and `defer-deep` (2026-12-04; proofs byte-identical)

Agent: Claude Opus 5.5 (Claude Code). (1) `exact-rows`: `r3core::open6::commit0` padded a level-0 codeword row to a
multiple of 8 words with zero lanes (P17S 46 → 48, shape B 18 → 24), which leanVM's interleaved NTT encoded as zeros
and no leaf reads; a row is now the leaf's `lanes` words (`rw = lanes`, no padding). The NTT's columns are
independent, so every leaf's bytes are the same. (2) `tile-fill`: commit0's message block is filled in tiles of 64
rows, lane by lane (one contiguous run of the stack per lane), instead of row by row with a word from each of the 46
slots (7.5 → 5.4 ms). (3) `defer-deep`: `commit_e` (levels ≥ 1) encodes `p_low`'s words in place of a copy and no
longer writes the deep layers back: `pcs::open6::Deferred` wraps leanVM's own `encode_interleaved_with(.., defer_deep =
true, ..)` (`whir::ligero_commit_ext` does the same under `primitives::REBUILD_OVER_STORE`), each finished deep
sub-block is hashed from the pass's scratch, and `open_level` reads the opened rows back with leanVM's `rows` (the deep
layers again on the queried sub-blocks only). Level 0 deferred as well measured no faster and stays whole. P17S
level-0 commitment ≈ 74 → 67 ms, level-1 commitment 13 → 10 ms; shape B's level-2 commitment 51 → 40 ms.

## Prover speed-ups `placed-witness` and `leaf-acc` (2026-12-04; proofs byte-identical)

Agent: Claude Opus 5.5 (Claude Code). (1) `placed-witness`: `keccak_gkr::tree::Tree::witness` let leanVM's
`Witness::generate` write its layout (input states in slots 0–24, middle states in 25–49, the rest zeroed by one
thread's `fill`: 56 MB), then moved the middle states to slots 8–32 (≈ 100 MB of `memmove` on the pool), and the raw
words overwrote slots 0–7. `Witness::generate_placed` (a `Column` with a slot map: committed slot `s ≥ 25` → slot
`8 + s − 25`, slots below 25 not stored) writes the middle states where they end up and never stores the input states
or the zero fill; slots 33–63 are zeroed and slots 0–7 written as before. The same stack, word for word. Witness phase
≈ 68 → 64 ms. (Streaming stores for the zeroing of slots 33–63 measured no faster.) (2) `leaf-acc`: step 1's
`accIn = (0^43, Φ_Q(0^43))` evaluated `Φ_Q` over `Q`'s 2.88 M entries on the clock (≈ 7 ms); it is a constant of
`Q`, now memoized by `r3typed::Acc::leaf` and computed in `preload` (before `ready`).

## Prover speed-up `no-zero-digests` (2026-12-04; proofs byte-identical)

Agent: Claude Opus 5.5 (Claude Code). A memcpy/memset census (an `LD_PRELOAD` shim recording the callers of large
`memset`/`memcpy`/`memmove` calls, dev only) showed one thread zeroing Merkle digest buffers that are fully written
before they are read: `r3core::open6::encode_commit`'s leaf digests (`vec![[0; 32]; 2^ht]`: 32 MiB at P17S level 0,
128 MiB in shape B) and `fs6::merkle::Tree6::from_leaf_digests`'s upper levels (half as much again). The row sink
writes every leaf digest (the encode hands each row over exactly once) and `oracle::batch_rows` every node of a level,
so they are now uninitialised buffers. P17S level-0 commitment ≈ 69 → 66 ms; shape B's ≈ 164 → 154 ms.

## Prover speed-up `coset-deep` (2026-12-04; proofs byte-identical)

Agent: Claude Opus 5.5 (Claude Code). The commitments of levels ≥ 1 (`defer-deep`) have small messages (`2^14` rows of
32 words = 4 MiB at P17S level 1 and shape B's level 1) and high rates (`1/16`, `1/128`), and leanVM's planner put the
first layers in a gathered pass that writes the whole codeword (512 MiB in shape B) only for the deep pass to read it
back, because the 14 layers of a coset exceed its L3 budget by one layer. `Plan::deep_only` puts every layer in the deep
pass (`deep_start = start`): each task builds one coset from the message in its thread's scratch, hands its rows to
the hasher and drops them, and no codeword buffer exists (`AdditiveNttF64::encode_interleaved_deep_only`, kept as
`Codeword::BeforeDeep(message)`, the form leanVM's deep-only encodes already use; `rows` rebuilds the queried cosets
from the message). Shape B's level-1 commitment ≈ 110 → 88 ms (step 16 ≈ 20 ms less); node steps unchanged.

## `release-more` (2026-12-04; proofs byte-identical)

Agent: Claude Opus 5.5 (Claude Code). Two more dead buffers go to the `early-release` hook instead of being freed into
the heap (where they stayed resident and were torn down at the timed exit): the committed stack `q` (256 MiB), which
`pcs::whir_lanes::LaneRounds` drops after level 0's second fold round, and, in the stream (one step per process:
`prove6::ONE_STEP`), the `overlap` scratch stack (256 MiB) once its slots are swapped in. Without a hook (step 16,
`keep_heap`) both are freed as before. `kill_s` 5.9 → 4.8 ms a step.

## Prover speed-up `phi-split` (2026-12-04; proofs byte-identical)

Agent: Claude Opus 5.5 (Claude Code). `r3typed::circuit::Circuit::phi_q_many_by_y` (A23's 44 evaluations of `Φ_Q`, one
in a node step, two in shape B) held the 44 points as six `F128x8` vectors side by side, so each of `Q`'s 2.88 M
entries gathered a 768-byte row of the `eq(o)·eq(x_low)` table (3 MiB, from L3). The tables are now
point-vector-major and a pool task takes one chunk of `y` runs for one vector of eight points: its table is 512 KiB
(L2-resident). The same products and sums per point (exact field arithmetic), so the same values. A23 ≈ 22.3 → 18.5 ms
a node step; shape B's §6.4a ≈ 92 → 82 ms.

## Prover speed-up `sparse-support` (2026-12-04; proofs byte-identical)

Agent: Claude Opus 5.5 (Claude Code). §6.5's batch turns each dense weight into lane terms by scanning every
`2^low`-word block of the claim's block for a nonzero word: a read of all `2^μ` words (64 MiB for the mini-bus claims
of a node step, 128 MiB in shape B), although the mini-bus weights touch 3–50 blocks. `Weight::Dense` now carries an
optional `support` (`PClaim::dense_on`: the `(start, len)` ranges outside which the fill writes nothing): the mini-bus
claims (`r3mb`: one range per committed column term) and the typed region claims (`r3typed`: one per region) give
theirs, and only the blocks meeting the support are scanned, in increasing order, as before. Blocks outside it are
zero, so they were skipped before too: the same lane terms in the same order. §6.5's dense terms ≈ 11.5 → 4 ms a node
step, ≈ 28 → 10 ms in shape B.

## Prover speed-ups `no-input-round`, `scan-in-task`, `zero-where-read` (2026-12-04; proofs byte-identical)

Agent: Claude Opus 5.5 (Claude Code).

- `no-input-round` (`keccak_gkr::witness`): the data tree's GKR witness stored every block's input state as round 0
  of its extent (1/25 of the 1.2 GB witness) and transposed its 25 lanes for the committed column, but the placed
  witness (`Column::placed`, `skip = 25`) drops those slots and only `prove_layer` reads the extent, at rounds
  `1..=24`. `block_from(.., input = false, ..)` skips both for the placed witness; leanVM's own layout (`skip = 0`,
  whose input opening reads round 0) is unchanged.
- `scan-in-task` (`fs6::transcript::least_nonce`): a grind's window (up to 2^16 nonces) was hashed on the pool, then
  scanned for the first passing answer by one thread (≈ 7.5 % of the grind's time). Each chunk's task now finds its
  own first answer passing the PoW (`oracle::batch_nonces_then`); the least of them is where the one-thread scan for
  the least usable answer starts, so the nonce is the same.
- `zero-where-read` (`r3core::open6::terms6_where`): the dense-weight table (up to 128 MiB) is no longer zeroed as a
  whole and cleared after each claim; each claim zeroes the blocks it can fill (its support's blocks, or the whole
  block without a support) just before its fill, and only those blocks are read.

## Prover speed-up `digest-while-signing` (2026-12-04; proofs byte-identical)

Agent: Claude Opus 5.5 (Claude Code).

- `digest-while-signing` (`prover::stream::sign_checked`): the trace digest that the service's signature is checked
  against (≈ 1.1 ms of one thread's Keccak at P17S) is computed on a scoped thread while the `SIGN` round trip
  (≈ 4 ms, the service hashes and signs) is in flight, instead of after it. The check is the same.

## Prover speed-up `zero-early` (2026-12-04; proofs byte-identical)

Agent: Claude Opus 5.5 (Claude Code).

- `zero-early` (`prover::prove_b`, `prover::stream`): shape B's two copies each zeroed a 256 MiB P17 scratch stack
  before writing their blocks (≈ 6 ms of the copies' 23 ms). In step 16 the leaf proof of `L_16` now keeps its
  `overlap` scratch stack (`ONE_STEP` off; the stack is zero after its swap) for copy A, and copy B's stack is zeroed on
  the pool while the leaf proof is being signed (`SIGN 30`, when the pool is otherwise idle). Both stacks are all zero
  as before, so the copies write the same words. Shape B's `witness.copies` ≈ 23 → 16.5 ms.

## Prover speed-ups `release-b`, `check-early` (2026-12-04; proofs byte-identical)

Agent: Claude Opus 5.5 (Claude Code).

- `release-b` (`prover::mem::resume_release`, `prover::stream`): step 16 turns the early-release hook off for its leaf
  proof (`keep_heap`: shape B reuses that heap). It now turns it on again after the leaf proof, so shape B's own dead
  buffers (its level-0 codeword, the WHIR lanes' stack) go back to the kernel on the helper thread rather than in the
  timed exit teardown. Step 16's `kill_s` ≈ 11.6 → 9.3 ms; the minor-fault count is unchanged (≈ 200), so nothing
  that shape B allocates afterwards has to fault in new pages.
- `check-early` (`prover::stream::run`): `prev.bin`'s check (parse, trace digest ≈ 1 ms of Keccak, signature) runs on
  a second thread while `σ_leaf` is signed and the oracle is set up, and is joined before the proof needs the child.
  Its failures are still fatal, before anything is written.

## Prover speed-up `trim-in-sign` (2026-12-04; proofs byte-identical)

Agent: Claude Opus 5.5 (Claude Code).

- `trim-in-sign` (`prover::mem::trim_heap`, `prover::service::Service::sign_then`, `prover::stream`): at a step's end
  the heap still holds ≈ 0.65 GiB of free, prefaulted memory (≈ 0.45 GiB of it the unused top), which the timed exit
  tore down (≈ 3.4 ms a GiB). Once the step's last `SIGN` request is written (so that the request's own allocations
  are done), a detached thread runs `malloc_trim(0)` while the service hashes and signs (≈ 4 ms, when the pool is idle
  and the main thread waits on the socket). `kill_s` ≈ 4.9 → 2.9 ms a node step and ≈ 9.3 → 3.0 ms in step 16. (An
  earlier try that trimmed before the request was built slowed the `SIGN` itself: its allocations waited on the
  arena's lock.)

- `sign-early` (`prover::stream::run`): node mode's first `SIGN` (σ_leaf, zero items) runs on a second thread while
  the oracle is set up and the leaf is read, and is joined before the proof; the step's own `SIGN` comes long after,
  so the service sees the `SIGN`s in the same order.
- `check-early` (second part): only the parse and the statement check of `prev.bin` are joined before the proof;
  its signature check (the ≈ 1.1 ms trace digest) runs on a thread beside the proof and is joined before `proof.bin`
  is written, so a bad signature is still fatal before any output. The start-up phase (`stmt`) is ≈ 1.5 → 0.7 ms.

## Prover speed-up `packed-ents` (2026-12-04; proofs byte-identical)

Agent: Claude Opus 5.5 (Claude Code).

- `packed-ents` (`r3typed::circuit::PackedEnts`, `r3typed::prove::mat_abc_copies`): §6.4a's `A·z, B·z, C·z` pass
  reads every entry of `Q` (2.88 M) once per copy, and was bound by that read: an `Ent` is 32 bytes (`F128`
  coefficient). `Circuit::packed` (made by `phi_prepare`, before `ready`) keeps them in the same order, 8 bytes each:
  `x`, `o`, `y` and an index into a table of `Q`'s 7,889 distinct coefficients, whose entries 0 and 1 are `1` and `Y`
  (64 % and 17 % of the entries). For those two the product is formed without a multiplication: `mul_base` multiplies
  each limb by the base element, so `1·k = (k, 0)` and `Y·k = (0, k)`. The same terms are added in the same order.
  §6.4a ≈ 40.6 → 39.4 ms a P17S step, ≈ 83 → 81 ms in shape B. (The same packing of the `y`-ordered entries that
  the wiring reads gave nothing measurable and was not kept.)

## Prover speed-ups `sign-early` (lazy σ_leaf), `kat-beside` (2026-12-04; proofs byte-identical)

Agent: Claude Opus 5.5 (Claude Code).

- `sign-early`, second part (`prover::prove6::SigmaLeaf`): `Child::sigma_leaf` is a cell that holds `σ_leaf` or the
  thread still signing it; `STREAM`'s writer (on the witness thread, several milliseconds into the proof) is the first
  to read it and joins it there. The proof no longer waits at start-up for the zero-item `SIGN`'s round trip.
- `kat-beside` (`prover::stream::run`): the local PRF's known-answer check against the service (four `QUERY` round
  trips) runs on a thread beside the proof and is joined, with `prev.bin`'s signature check, before `proof.bin` is
  written; a mismatch is as fatal as before. With `check-early`, the start-up phase (`stmt`, from `go` to the proof)
  is ≈ 1.5 ms → under 0.5 ms.

## Prover speed-up `line-top` (2026-12-04; proofs byte-identical)

Agent: Claude Opus 5.5 (Claude Code).

- `line-top` (`r3typed::prove::line_poly`, `r3typed::circuit::PhiTop`): §6.4a's accumulator fold sends
  `h = Φ_Q∘ℓ`, `ℓ(t) = a + t·(a + b)`, a polynomial of degree 43, by its 44 coefficients. They were interpolated from
  `h(0) … h(43)`, all evaluated by `phi_q_many` (one pass over `Q`'s entries, the points eight to a vector: six
  vectors). Four of those values are known without the pass:
  - `h(0) = Φ_Q(a)` is the accumulator's own `y` (`HDR.accIn`, or the fold before it);
  - `h(1) = Φ_Q(b)`: at a P17S step `b = (κ, r_x, r_y)`, so `h(1) = Σ_o eq(κ, o)·M̃_o(r_x, r_y)`, the four sums
    `mats_par` already made for the wiring (shape B: `Φ_Q(p_b)` is child B's `accOut.y`, and the second fold's
    `b` is `(κ, r_x[..20], r_y[..21])`, whose sums are `mats_par`'s before the copy factor);
  - the two leading coefficients: an entry's term on the line is `c·Π_i (1 + bit_i + a_i + t·d_i)`, `d = a + b`, so
    `h_43 = Π d·Σ c` and `h_42 = Σ_i Π_{j≠i} d_j·(Σ c·(1 + a_i) + Σ c·bit_i)`. `Σ c` and the 43 sums `Σ c·bit_i`
    are constants of `Q` (`Circuit::phi_top`, made by `phi_prepare` before `ready`); `Π_{j≠i} d_j` comes from prefix
    and suffix products (no inverse).

  So `phi_q_many` evaluates `t = 2 … 41` only (40 points, five vectors), and `g = h + h_43·t^43 + h_42·t^42` (degree
  41) is interpolated from `t = 0 … 41`. Every value is the same field element, so `h` is the same polynomial and the
  proof is byte-identical. §6.4a's A23 ≈ 18.0 → 15.0 ms a P17S step (paired runs, medians of eight), shape B's two
  folds ≈ 6 ms. Dev: `LVM6_PHI=line44` evaluates all 44 points as before.

## Prover speed-ups `zero-first`, `zero-c0`, `zero-fused`, `wire-first` (2026-12-04; proofs byte-identical)

Agent: Claude Opus 5.5 (Claude Code).

§6.4a's zerocheck (rows 1–3) and wiring sumcheck (rows 4–7) are memory-bound passes over 16–48 MB vectors; these
changes remove passes, not arithmetic.

- `zero-first` (`r3typed::prove::mat_abc_copies`): `τ` is drawn before `A·z, B·z, C·z` are formed, so each pool task,
  once its range of the three vectors is written (192 KiB, in cache), checks the relation `a·b + c = 0` there (was
  `assert_relation`, a pass of its own; the least failing slot still panics) and sums the zerocheck's first round over
  its pairs at `eq(τ_{>0}, ·)` (was a pass of its own over 48 MB). The same terms summed (XOR), so the same `c₁`,
  `c₂`.
- `zero-c0`: a zerocheck round summed `c₀ = g(0)` as well as `c₁`, `c₂`; `c₀` is not sent, only used for the next
  claim, and `claim = (1 + τ_i)·g(0) + τ_i·g(1) = c₀ + τ_i·(c₁ + c₂)` is the round's identity (exact in `E`), so
  `c₀ = claim + τ_i·(c₁ + c₂)` is the same element.
- `zero-fused`: after a round's challenge, one pass folds `A`, `B`, `C` and sums the next round's `c₁`, `c₂` on the
  folded values (as `fused-sumcheck` does for the product sumchecks).
- `wire-first` (`r3typed::prove::wiring_u_par`): each task that writes a chunk of the wiring weight `u` also sums the
  wiring sumcheck's first round (`Σ u₀z₀`, `Σ (u₀+u₁)(z₀+z₁)`) over the chunk's pairs while it is in cache (was a pass
  of its own). P17S only; shape B's `u` is formed afterwards from two halves.

Paired runs (medians of eight): the zerocheck ≈ 8.6 → 7.0 ms and the wiring ≈ 13.1 → 12.4 ms a P17S step; shape B's
§6.4a ≈ 76.8 → 71.0 ms.

## Prover speed-up `same-block` (2026-12-04; proofs byte-identical)

Agent: Claude Opus 5.5 (Claude Code).

- `same-block` (`r3core::open6::dense_lane_terms`): §6.5 turns each dense claim into lane terms, a block of
  `2^low` words at a time: the block normalized by its first nonzero word, then looked up (by `(lane, hash)`, then
  compared word by word) among the terms so far, on one thread. A region claim's blocks (`48 typed committed region`:
  1,024 blocks of 1,024 words at P17S, 2,048 in shape B) are all the same normalized block, so that loop compared
  ≈ 16 KiB per block serially. Now the pool first compares each block with the first of the claim's blocks with the
  same key, and a block equal to it takes the term that block found: the bucket's first term equal to it, which later
  appends cannot change. The same terms in the same order with the same sums. §6.5 ≈ 10.4 → 9.0 ms a P17S step and
  ≈ 14.0 → 11.9 ms in shape B (paired runs, means of eight).

## Prover speed-up `small-window` (2026-12-04; proofs byte-identical)

Agent: Claude Opus 5.5 (Claude Code).

- `small-window` (`fs6::transcript::window`): a grind `G(g)` hashes its candidate nonces a window at a time and takes
  the least passing one (the least passing and usable one), the next window only if a window has none, so the nonce
  is the same for any window size. The window was 64 nonces for every `g ≤ 8`. A P17S step makes about a thousand
  grinds of one to three bits (each sumcheck round's, and the GKR layers' bit rounds), whose first passing nonce is
  expected within `2^g`; each hashed 64 (≈ 3.9 µs on the calling thread, measured per round in a dev build). The
  window is now 8 (one 8-way permutation batch) for `g ≤ 4` and 16 for `g ≤ 6`: the expected nonces hashed,
  `w / (1 − (1 − 2^−g)^w)`, are least at `w = 8` up to `g = 4`. A round's grind ≈ 3.9 → 1.0 µs, so ≈ 2.8 ms a step.

## Prover speed-ups `zero-map`, `subtrees` (2026-12-04; proofs byte-identical)

Agent: Claude Opus 5.5 (Claude Code).

- `zero-map` (`keccak_gkr::tree::{mle_eval_zero_map, instance_slices}`): row 10's instance slices skip the stack's zero
  4,096-word chunks, and found them by scanning each chunk (a full read of every zero chunk: about 40 % of the 128
  half-columns at P17S are zero, ≈ 50 MB). The words' pass of the middle opening (rows 6–10, `mle_eval` of each of the
  64 slots before the layers) reads the same stack in full, so it now records each chunk's zero flag as it goes, and
  the slices read the flags. The words are `mle_eval`'s: the same rows (one `dot_base` against the packed low `eq`
  table, a zero row's being zero) and the same ladder over the rest of the point. Row 10 ≈ 5.6 → 4.3 ms a tree.
- `subtrees` (`keccak_gkr::tree::Tree::new`): the §6.2 Merkle tree of the `n = 2^17` block digests (its `2n` rows are the
  Keccak instances the GKR witness proves) was built a level at a time: per level one pool dispatch writing the rows'
  inputs from the level below and a second permuting them, then a pass for the digests. That was 35 dispatches, and the
  levels below 8,192 rows ran on one thread. Now one task per subtree of 2^10 leaves builds its rows leaves first, each
  row's input, permutation (`keccak_f_many`) and digest together while its children are in cache; the 127 rows above
  the subtrees' roots and row 0 follow on the calling thread. The same inputs from the same children, so the same rows.
  `Tree::new` ≈ 7.0 → 4.7 ms a P17S step.
- `subtrees` also in `fs6::merkle::Tree6::from_leaf_digests` (every WHIR level's Merkle tree): with the in-process
  oracle, one pool task per subtree (`2^min(lv, 6)` of them, each reaching its cap nodes) hashes its nodes level by level
  (`ask_rows_here` on the 64-byte child pairs, in place), instead of one `batch_rows` dispatch per level in chunks of
  4,096 nodes, under which every level below 8,192 nodes ran on one thread (at height 18 that is the top 12 levels'
  worth of dispatches; ≈ 2.7–3.3 ms for a height-18 tree whose hashing is ≈ 1.3 ms of eight cores). The service oracle
  (the secure run's) and a call from inside a pool task keep whole levels per batch. The same 64-byte queries, so the
  same nodes. Paired runs: §6.6 ≈ 74.6 → 71.0 ms a P17S leaf, shape B's ≈ 245 → 241 ms, commit ≈ −1.5 ms.

## Prover speed-up `warm-scratch` (2026-12-04; proofs byte-identical)

Agent: Claude Opus 5.5 (Claude Code).

- `warm-scratch` (`keccak_gkr::products_gfni::{ProductSums::scratch, STAGED_POOL}`): each GKR layer's product pass gave
  every pool thread a new ≈ 300 KB staged buffer, zeroed (fresh pages: ≈ 70 µs a thread, ≈ 0.5 core-ms a pass, a
  quarter of a sponge layer's pass). A finished pass's buffers now go to a small pool the next pass's threads take
  from. `stage` writes every register `accumulate` reads (asserted), so the buffer's old words are never read.
  §6.2 ≈ −1.5 ms a P17S proof (paired runs).

## Prover speed-up `link-kept`

`r3typed::witness::sponge_link(circ, contRows)` (R7's sponge link: which `X` cells `Q` reads through `ks`, and their
copy rows) depends on the circuit in use and §6.3's `contRows` only, both constants. `prewarm` (untimed start-up)
already computed it for the witness plan and kept it in `PLAN`; each step's witness (`prove6::witness_upper`, and
shape B's `prove_b::copy_blocks`) computed it again, 2–5 ms on the upper witness thread. `sponge_link_kept` now
borrows the kept link when the circuit is the one in use and `contRows` is the same (else it computes it, as before),
and `cached_plan` compares the link by address before comparing it by value. The link is the same value, so the
witness is the same. Proofs byte-identical (leaf 63c1b602, leaf2 8a2ed3ca, shape B 6315885b, node f32c15bc).

## Prover speed-up `copies-sumcheck`

Shape B's §6.4a wiring sumcheck runs over `Q2 = Q ⊕ Q`'s `2^22` words: `u = [wa·u₀ ‖ wb·u₀]` (`wa = 1 + t_x`,
`wb = t_x`) against `s = [z_a ‖ z_b]`. Both were written out (a 64 MB and a 32 MB copy) before the rounds.
`r3typed::prove::product_sumcheck_copies` writes neither. The rounds bind `y`'s low variables first and the copy
bit last, so until the last round each half folds on its own: `u`'s halves stay `wa·u₀'` and `wb·u₀'`, and `u₀` is
folded once (`fold3_sum`: `u₀`, `z_a`, `z_b` in one pass, with both pairs of sums). A round's message is
`c_k = wa·Σ_a + wb·Σ_b`, which is exact in `E` and so the same element as the sum over the materialized halves. The
last round takes `[wa·ū, wb·ū]` against `[A, B]`. Without the packed kernels (the `v2` tier), the copies are written
as before. Shape B typed ≈ 71 → 63 ms. Proofs byte-identical (shape B 6315885b).

## Prover speed-up `wide-stage`

The GKR product kernel (`keccak_gkr::products_gfni`) has two phases per block. Phase 1 (`stage`) evaluates the lanes'
embeddings at the six points, takes each active lane byte's products, and byte- and bit-transposes them into column
bytes. Phase 2 (`accumulate`) applies the weights' matrices. Phase 2 already ran on 512-bit registers. Phase 1 ran
on 256-bit registers and, timed with `rdtsc`, took as long as phase 2: ≈ 61 K cycles a block, about twice its
GFNI and shuffle pipes' bound.

With AVX-512 the stage now holds two points to a register, point `2h` in the low half and `2h + 1` in the high half:
- `evaluate512` broadcasts the split words and applies `EVAL[·][2h]` and `EVAL[·][2h + 1]` per half (the affine
  matrix operand is per quadword).
- `stage_lane_byte512` computes the products with `ONES` per half.
- The byte unpacks of `interleave_planes` act per 128-bit lane, so each half is exactly the 256-bit form's register.
- The bit transpose is per quadword. One 512-bit store writes registers `16h + j` and `16h + 8 + j`, which
  `staged_index` now places adjacent.
- `accumulate` loads the same pairs and writes `acc[r0]` and `acc[r0 + 8]`.

Every staged register and accumulator holds the same bytes as before, so the sums are the same. The AVX2 tiers keep
the 256-bit stage. §6.2 tree ≈ 265 → 249 ms a P17S step (paired). Proofs byte-identical (63c1b602, 8a2ed3ca,
6315885b, f32c15bc).

## Prover speed-up `derive-odd`

The GKR witness (`keccak_gkr::witness`) stored all 24 rounds of every block: the state each round applies `chi` to,
1.2 GiB a P17S step. The witness phase is bound by those stores. One core alone streams ≈ 27 GB/s here, and eight
cores add little.

The tree's witness (`Witness::generate_placed`) no longer stores rounds 3, 5, …, 23 of the written blocks (the
padding block keeps every round). Round 1 is still stored, since the round before it is the input, which the tree's
witness does not keep. A layer that reads a derived round goes through `Witness::layer_in`. That function makes block
`g`'s layer `r` in a per-task scratch buffer (`LayerScratch`, 100 KB, allocated on first use) from the stored layer
`r − 1`: `chi` and `iota` of round `r − 1`, then round `r`'s `theta ∘ rho ∘ pi`, the steps `block_from` took to make
it. The words are the same, so every pass reads the same block. `Witness::layer` asserts it is not asked for a derived
layer. The product, skip and table passes each derive their block, so an odd layer derives each block three times.

With AVX-512F, `next_layer` holds one position (eight words) to a register and sweeps the previous layer twice, a
row of lanes at a time:
1. `chi` and `iota` (one ternary-logic op per position), summed into `theta`'s column parities.
2. `chi` and `iota` again, plus `theta`'s `d`, stored straight to the output position `rho` and `pi` send it to.

The parities are laid out by slice (`[z][x]`), so they do not share an L1 set with the five lanes of a row, which lie
4 KiB apart. Without AVX-512, the generic `positions::linear` runs on a state buffer.

Paired, 8 interleaved runs of the P17S node step:

| phase (mean) | before | after |
|---|---|---|
| witness | 61.4 ms | 43.8 ms |
| §6.2 tree | 245.0 ms | 254.8 ms |
| step total | 501 ms | 494 ms |

The witness phase now ends with the upper witness thread (≈ 43 ms), not the GKR witness (≈ 36 ms). Proofs
byte-identical (63c1b602, 8a2ed3ca, 6315885b, f32c15bc).

## Prover speed-up `fast-rounds`

`block_from` (every GKR witness: the tree's, the sponge's, the reduction's) made each round's layer with the generic
`positions::linear` on the state after `chi`, and applied `chi` to every round. With AVX-512 it now makes round `r ≥ 2`'s
layer from round `r − 1`'s with `derive-odd`'s `next_layer` (`chi`, `iota`, `theta`, `rho`, `pi` in two AVX-512
sweeps, the same words). It applies `chi` into `state` only where a committed state is handed to the column (round
12). Round 1 still comes from the input by `linear`. Witness phase ≈ 43.8 → 42.5 ms a P17S step (paired, 6 runs).
Proofs byte-identical (63c1b602, 8a2ed3ca, 6315885b, f32c15bc).

## Prover speed-up `grind-once` (2026-12-04; proofs byte-identical)

`fs6::transcript::least_nonce` (every `G(g)` of the v6 transcript: FORMAT6's grinds, the least nonce `ν` whose answer
`O(prefix ‖ LE64 ν)` has its PoW lane's top `g` bits zero) searched in windows: `window(g)` nonces (up to 2^16) were
hashed by one `oracle::batch_nonces_then` dispatch into a buffer of answers, then the window was scanned, then the next
window was dispatched. With the in-process oracle this reached ≈ 101 M answers/s on eight cores, against ≈ 19.8 M/s
for one core alone (≈ 158 M/s for eight): every window dispatched, wrote 2 MB of answers and waited for its slowest
chunk.

`Oracle::least_pow_nonce` (new, default `None`) is one parallel search, implemented by `Local` for `g ≥ 8` when the
nonce's final block fits one permutation (every grind of the schedule: `k ‖ st ‖ buf ‖ ν` with a bound buffer):
- `k ‖ prefix`'s whole blocks are absorbed once (as `ask_nonces_here` does);
- one `parallel::for_each` over the pool's threads; each thread takes the next chunk of nonces from an atomic counter
  (chunks in increasing order, `2^(g−6)` nonces clamped to 64…8,192), searches it with
  `keccak256::first_pow_nonce` (eight nonces a permutation, built in the lanes as `hash_nonces_from_state` builds
  them, testing lane 2 against the mask `!0 << (64 − g)`), and records the least passing nonce under a lock;
- no thread takes a chunk whose first nonce is at or above the least passing nonce found so far.

Every chunk below the final least nonce was taken (the counter passes every chunk in order, and a thread stops only at
a chunk starting above a nonce already found) and searched whole, so the result is the least passing nonce, the one
the windows found. `least_nonce` then applies `usable` (leanVM's `s ∉ K` check) and, on the 2^-64 event that the
nonce is not usable, resumes the search after it, as the window scan did. The service oracle of the secure run and
grinds below 8 bits (one window of 8–64 nonces on the calling thread) keep the window path; both give the same nonce.

`gbench` (dev, 8 threads, in-process oracle): g = 20 ≈ 101 → 133 M/s; g = 10 0.177 → 0.040 s for 3,000 grinds;
g = 8 0.066 → 0.039 s for 5,000. Paired full6 runs (4 interleaved, ms): leaf 556 → 551, second leaf 650 → 638,
shape B 616 → 586, P17S node 562 → 554. Proofs byte-identical (63c1b602, 8a2ed3ca, 6315885b on v4, v4p and v2;
f32c15bc).

## Prover speed-ups `no-zero-y`, `in-place-bytes`, `env-once` (2026-12-05; proofs byte-identical)

An `LD_PRELOAD` recorder of `memset`/`memmove`/`memcpy` calls of 256 bytes or more (frame-pointer build, resolved
with `addr2line`) showed the GKR tree's AVX-512 kernels calling the C library hundreds of thousands of times a
P17S step for temporaries the compiler zeroed or copied in memory:
- `no-zero-y` (`keccak_gkr::table_maps`, the AVX-512 `RowMaps::rows`): `transpose_position_bytes` built two zeroed
  4 KiB arrays of `__m512i` (one `memset` each) and the caller copied the transposed result out (`memcpy`), about
  317 K times a step. Now each group of 16 registers is loaded, byte-transposed in registers and stored once into an
  uninitialised array, and the lane transpose writes straight into the caller's `MaybeUninit` array; the function
  has no library call left. The bytes are the same. Tree ≈ −6 ms, total ≈ −8 ms a P17S step (paired runs).
- `in-place-bytes` (`keccak_gkr::skip_gfni`, `SkipBlock::run`): `js.map(|j| transpose_bytes(..))` built the five
  `[u64; 32]` byte groups in a temporary and moved them (a `memcpy` per block half). Now they are written in place
  into a `MaybeUninit` array. Tree ≈ −3 ms a step.
- `env-once` (`fs6::oracle::Local::ask_rows_here`, every Merkle level's row hashing): the `LVM6_KECCAK` switch was
  an environment lookup (the process's environment lock and a `String`) on every call; it is read once into a
  `OnceLock`, as `multiway()` already did. No measurable change; kept for its lack of locking.

Paired full6 runs (P17S node, `LVM6_LEAF_FROM`, ms): 493 → 482. Proofs byte-identical (63c1b602, 8a2ed3ca, 6315885b
on v4, v4p and v2; f32c15bc); `prover kat` ok.

## Prover speed-up `warm-ntt` (2026-12-05; proofs byte-identical)

Every additive NTT pass (`pcs::ntt`) works in a per-thread scratch (`ntt::scratch::with_scratch`, a thread-local
`Vec` of 64-byte lines that only grows). A step's first encode on each pool thread therefore grew that `Vec` from
empty to its largest size, 2^19 words (4 MiB: the deep pass's task, the same at P17S and in shape B), on the
clock: an allocation plus a zero fill of 4 MiB per thread, and the first touches of fresh heap lines, inside the
commit phase where every thread is busy.
- `parallel::on_every_thread(f)` (new): `64 × threads` short tasks, each running `f` and then pausing ≈ 50 µs, so every
  worker that wakes claims some and `f` runs on (normally) all of them. Nothing depends on which threads ran it:
  a thread that missed it grows its scratch on first use, as before.
- `pcs::ntt::warm_scratch(len)` (new): `with_scratch(len, |_| ())`.
- `prove6::preload` (start-up, before `ready`, untimed): `on_every_thread(|| warm_scratch(1 << 19))`.
The words every pass computes are unchanged: a pass writes its scratch before reading it, and the buffer's size
only selects how many lines exist. The heap grows by ≈ 32 MiB inside the prefaulted region.

Measured (dev VM, 8 threads): a paired stream run of P17S steps (4 rounds × 4 steps, interleaved binaries)
490.3 → 487.3 ms a step (σ ≈ 6.5 ms per step); local season-shape benchmark `P_total` 8.359 → 8.338 s (ACCEPT).
Proofs byte-identical (full6 `63c1b602…`, `8a2ed3ca…`, `6315885b…` on v4; leaf `63c1b602…` on v4p and v2; node
`f32c15bc…`); `prover kat` ok.

## Prover speed-ups `drop-q`, `par-layer`, `row-stream`, `par-solve` (2026-12-05; proofs byte-identical)

Four prover-only changes on top of `warm-ntt`. No proof byte changes (hashes below).

- **`drop-q`** (`prover/src/mem.rs`, `r3typed::circuit::release_tables`, `r3typed::prove::release_by_y`,
  `r3typed::witness::release_plan`; called from `prove6` after §6.4a/§6.4b and from `prove_b` after its claims).
  `Q`'s tables (its entries, their packed and by-`y` forms, the witness plan and its row stream: ≈ 0.26 GiB, built by
  `preload` before `ready`) are dead in a stream process once the step's last §6.4a has run, but were torn down by
  the timed exit. `release_q` records their ranges, and `trim_heap` (already running while the last `SIGN` is in
  flight, the pool idle) returns their whole huge pages to the kernel on four short-lived threads (`MADV_DONTNEED`).
  Only a stream process sets the flag (`set_release_q` after `early_release`; step 16 sets it again with
  `resume_release` after its leaf proof, whose shape-B proof reads `Q` again); `full6`, which proves several steps in
  one process, never does. The function-local statics `TOP`/`PK`/`BY` of `circuit.rs` moved to module level so the
  release can reach them. Measured: the timed exit 1.88 → 1.04 ms a step (blocking `wait`, 24 paired steps).
- **`par-layer`** (`keccak_gkr::prover`): `prove_layer`'s per-position polynomials (`to_poly` of the weights and of
  the constants `κ·(w_j + w_{j+2})`) and `t0` are computed on the pool (`parallel::map_collect`), and the local rounds
  after the bit-level ones fold their tables on the pool when there are at least `4 × 64` pairs (a `map_reduce` over
  chunks of 64 pairs; field addition is exact, so the sums are the same). `Round::new` takes the precomputed constants.
  The sponge GKR (§6.3: twelve small layers whose serial part left the pool ≈ 60 % idle) goes 16.7 → 16.2 ms.
- **`row-stream`** (`r3typed::witness`): the typed witness solve (`solve_z`, ≈ 385 K `OUT` rows over 2.87 M entries)
  spent its time on per-entry branches (the matrix tag, the row's own `OUT` words) and a reduced product per entry.
  `prewarm` (untimed) now also builds `RowStream`: each fast row's entries as one word (`y`, the matrix, a coefficient
  index into a table of 32-byte `[c0, 0, c1, 0]`), with the row's own `OUT` entries left out. The loop is
  branch-free: a 256-bit `vpclmulqdq` per entry, accumulated unreduced into three registers under a mask from the
  matrix tag, reduced once per row (reduction is linear, so the sums are the same field elements). The v4p and v2
  tiers use a portable form of the same sums. `solve_z` ≈ 16 → ≈ 10 ms of one thread (perf samples).
- **`par-solve`** (`r3typed::witness`, `prove_b`): `prewarm` also computes the kept plan's dependency levels
  (`level_schedule`: a step's level is one above the highest level of the steps defining the words it reads; a
  continued sponge row also above its predecessor), and keeps them only if every word has exactly one definer. With
  `set_par_solve(true)` (shape B's two copies, around `copy_blocks`) a strict solve runs level by level: the level's
  other steps in turn, then its fast rows, on the pool when there are at least 512 of them (64 rows a task, each
  writing only its own `OUT` words, reading only words of lower levels). 1,040 levels, 65 of them pooled, hold 99 %
  of the entries. A P17S step keeps the plan's order (its typed witness runs beside the tree's witness, which needs
  the pool). Shape B's copy solves: ≈ 8–11 → 5–7 ms.

Why the bytes cannot change: `drop-q` frees memory only after its last reader; `par-layer`, `row-stream` and
`par-solve` compute the same field elements (sums over `GF(2^128)` in another order or with deferred reduction, rows
in another dependency-respecting order with one definer per word).

Checked: full6 `node,pureb` (fixed dev key) leaf `63c1b602…`, second leaf `8a2ed3ca…`, shape-B node `6315885b…`;
P17S node `f32c15bc…`; leaf on v4p and v2 `63c1b602…`; `prover kat` ok; the local season benchmark verdict ACCEPT.

## Prover speed-ups `zero-beside`, `zeroed-z`, `sponge-wave`, `y-blocks`, `par-kernel` (2026-12-05; proofs byte-identical)

Five prover-only changes on top of `drop-q`/`par-layer`/`row-stream`/`par-solve`. No proof byte changes (hashes below).

- **`zero-beside`** (`prover/src/prove_b.rs`): step 16's shape-B witness zeroed its 2^`STACK_LOG`-word stack on the pool
  (`zeroed_f64_par`) after the two child copies. The zeroed stack (and two zeroed typed `z` vectors, `zeroed-z`) are now
  made on a scoped thread while the two copies run (one on another scoped thread, one on the caller), so the zeroing
  overlaps work that is memory-latency bound rather than taking the pool afterwards. `witness.b` 9 → 7 ms.
- **`zeroed-z`** (`r3typed::witness`): a small pool of zero-filled `z` vectors (`zeroed_z`, `give_zeroed_z`; length
  `2^Y_VARS`). `prove6::preload` (untimed start-up) puts one there, and `prove_b` two more beside the copies; `solve_z`
  takes one if its length matches, else allocates as before. `solve_z` only writes the words it defines into a zeroed
  vector, so the result is the same.
- **`sponge-wave`** (`r3sponge::witness::SpongeChain::run`): the sponge rows were permuted one at a time, in order,
  because a row may continue the row before it. The rows are now split into chains (a row that does not continue starts
  one); chains are independent, so step `t` of every chain at least `t + 1` rows long is permuted together through
  `primitives::hash::keccak_f_many` (eight states per AVX-512 permutation; byte-identical to `keccak_f`), the longest
  chain alone where it is the only one left. The same inputs and outputs per row.
- **`y-blocks`** (`r3sponge::witness`): `Y` is lane-major (`y_idx = y_base + row + (lane << sp_log)`), but the outputs
  were written row by row, a strided store per lane. Now 64 rows at a time, lane after lane: contiguous runs, the same
  words. The sponge phase §6.3 ≈ 3.6 → ≈ 2.5 ms of its witness part.
- **`par-kernel`** (`keccak_gkr::products_gfni`, `keccak_gkr::power`): three serial per-layer set-ups of the GKR prover
  on the pool: `ProductSums::new`'s 16 byte matrices per active lane byte (a bit gather, ≈ 77 µs a layer serial),
  `coefficients` (one pack per task) and `PowerField::split_row` (the split constants per position; serial when called
  from inside a pool task). `map_collect` keeps the order, so the same matrices and elements. Measured serial gaps in
  the data-tree GKR −2.8 ms a step; the phase itself ≈ −0.6 ms.

Tried and rejected (not in the tree): a 9-wide hybrid Keccak lane (8 AVX-512 states plus one in general registers) for
`first_pow_nonce` and `hash_many_keyed`: +7 % permutations in a microbenchmark, but the prover's commit phase got
slower (64 → 78 ms), so it was reverted.

Checked: full6 `node,pureb` (fixed dev key) leaf `63c1b602…`, second leaf `8a2ed3ca…`, shape-B node `6315885b…`;
P17S node `f32c15bc…`; leaf on v4p and v2 `63c1b602…`; `prover kat` ok; the local season benchmark verdict ACCEPT.

## Shape B at rate 1/32 (2026-12-05; the final proof 131,784 → 125,944 B)

Only the final step's proof (shape B) changes; steps 1–15 and step 16's leaf child are byte-identical.

- **`fs6::params::PB_LEVELS[0]`**: WHIR level 0 of shape B was `level_f(22, 6, 144, 54, 5, 18, 4, 1_060_195, 10, 18, 22)`
  (height 22 = rate 1/16 for the 2^18-row committed polynomial, 54 queries at grind 22) and is now
  `level_f(23, 6, 144, 43, 5, 18, 5, 1_507_529, 10, 18, 22)`: height 23 (rate 1/32), 43 queries at the same query grind 22,
  the same OOD grind 18 (it still admits with the larger list bound), the Johnson-bound list size `L₀` 136 → 141 and
  the admitted end `A_end` 1,060,195 → 1,507,529. Levels 1–3 are unchanged (`P17G_LEVELS[1..4]`). `PB`: `qs` 2,726 →
  2,580, `pi_len` 131,784 → 125,944. `kat::shape_b_counts` checks the new pair.
- No prover code changed: the shape-B encoder, Merkle tree and query paths are generic in the level parameters. The
  committed codeword doubles (2^22 → 2^23 rows of the encoded matrix), so the shape-B commit (encode + Merkle hashing)
  costs about +0.13–0.17 s on the final step; the 11 fewer queries save a little in the opening.

Checked: full6 `node,pureb` (fixed dev key) leaf `63c1b602…`, second leaf `8a2ed3ca…` (unchanged), shape-B node
`6315885b…` → `436bd450…4442` (|π| 125,944, qS 2,580); P17S node with `LVM6_LEAF_FROM` `f32c15bc…` (unchanged); leaf on
v4p and v2 `63c1b602…`; `prover kat` ok. Tiers regenerated with `build-asm.sh --shape p17 --q <qbin>` (Ubuntu 24.04
gcc 13.3): v2 `32091242…991e`, v4 `c559beb4…abaa`, v4p `5ca0a756…5060`, dispatch.s and qblob.s unchanged, link
`cfd6a3bc…9ba2`.

## `flat-slabs` (2026-12-05, after the rate-1/32 entry; proofs byte-identical)

`pcs::ntt::kernels::fused_rows`: the radix-4/radix-8 sweeps called their register kernel once per row group (row `r`
of each of the block's `N` slabs, `num_ntts` words each). Every row of a block takes the same twiddles, and the
butterflies pair word `w` of one slab with word `w` of another, so the kernel now runs once over the slabs themselves
(`stride_rows · num_ntts` words each). At shape B's level 0 (18 lanes) a row was two full AVX-512 vectors and a masked
one holding 2 words; flat, only a block's last vector can be partial. Shape-B commit 0.335 → 0.325 s (full6, paired);
P17S (46 lanes) unchanged within noise. The same operations on the same words: full6 leaf `63c1b602…`, second leaf
`8a2ed3ca…`, shape-B node `436bd450…` unchanged.

## `col-skip` (2026-12-05, after `flat-slabs`; proofs byte-identical)

`keccak_gkr::skip_gfni::SkipBlock::run_group`, AVX-512 path (the v4 tier; the module needs GFNI, so v4p and v2 do not
compile it): the 65 extension outputs of the six factor groups (`extend8`) and their slot updates
`acc[slot(half, i)] ^= f0·f1 + f2·f3 + f4·f5` are one `asm!` block, `crates/keccak_gkr/src/skip_ext.rs`, generated by
`prover/tools/skip-ext-asm.py` (do not edit the `.rs`; re-run the script). LLVM compiled `extend8` with
`F = 6` as a loop over the high index `K` that re-read every value from `values` for each of the nine `K` (324 loads a
row); a Rust column-ordered version spilled 344 zmm values. The asm keeps the 24 vectors of one *column* (a low index
`l`, or a sum over a set of them) in zmm0–23 (`c[f][k]` in zmm(4f + k)) and makes all that column's outputs from them
(at most two XORs per factor, three GF2P8MULB, one three-way XOR, one XOR from and one store to the slot), with
temporaries in zmm24–31. Columns go `0, 01, 1, 13, 3, 23, 2, 02, 0123`, each the previous plus one base column (the
last plus two), 24 memory-operand XORs each. The outputs and slots are `extend8`'s: `4 (K − 4) + l` for a single
column (`K ≥ 4`), `20 + 4K + j` for the pair columns `j` (`{0,1}, {2,3}, {0,2}, {1,3}`), `56 + K` for the full sum;
slot `64 half + i` (i < 64) or `128 + half`. Slot updates are XORs, so their order does not change the sums. The
module is declared on `mod skip_gfni`'s line of `lib.rs`, so no line number of the other tiers' panic locations moves
and `prover-v2.s` / `prover-v4p.s` are byte-identical to before.

Measured (one core, a block of random words and weights): 52.4 → 49.5 µs per `SkipBlock::run`, the same sums.
Checked: full6 `node,pureb` leaf `63c1b602…`, second leaf `8a2ed3ca…`, shape-B node `436bd450…` on tiers v4, v4p
and v2 (`LVM_CPU`); `prover kat` ok.

## `wide-rows` (2026-12-05, after `col-skip`; proofs byte-identical)

`pcs::ntt::gathered::GatheredPass` (common code, so all three tiers are regenerated). A gathered pass covers layers
`layer..layer + g` of a block; its group for residue `r` is the `2^g` rows `r, r + step, r + 2·step, …` of the block
(`step = 2^(log_d − layer − g)`). Rows `r .. r + w` are adjacent in the buffer, no two of them pair in these layers
(pairs are `step` rows apart), and a row's twiddles depend only on its layer and block. So `w` adjacent residues are one
group whose rows are `w · num_ntts` words: the same butterflies on the same words, only `w` times as many columns
per kernel call. With `num_ntts` not a multiple of 8 (P17S 46, shape B 18) a single row is never whole cache lines,
so before this change the write-back of every group was plain stores of partial lines (read for ownership of the
whole codeword: shape B's level 0 is `2^23 · 18 · 8` B = 1.2 GB). Now, when the window streams (`Window::stream`):

- `w = 8 / gcd(num_ntts, 8)` (4 for both shapes), if `w ≤ step` and the group (`2^g · w · num_ntts` words) fits
  `L2_WORDS`;
- the groups start at residue `phase`, the first `c < w` with `(line_offset + (first_row + c) · num_ntts) % 8 = 0`
  (the buffer is a heap block, 16-byte aligned only; `Window::line_offset` is its first word's place in its line),
  so every group row is whole aligned lines and is written with `Stream::copy_lines` (8-word pieces);
- the residues `0..phase` and `step − w + phase .. step` are the pass's last unit of work: each is transformed as a
  1-residue group (`width = num_ntts`) and stored plainly. Their lines are shared only with each other, never with a
  streamed group's lines, and one task does all of them.

Units of work are `step / w` (one per wide group, plus the leftover unit when `phase > 0`). The lane-major staged
source and replicas (`Source::Lanes`, `Source::Replicas`) are unchanged (`wide = 1`).

Measured with the final static binaries (`build-asm.sh --shape p17`, link `3c79b4ee…`), 5 interleaved full6
`node,pureb` pairs: shape-B commit 0.318–0.326 → 0.291–0.294 s, shape-B node step 0.627–0.637 → 0.601–0.604 s; the
P17S leaf commits are unchanged (0.063 s). Checked: full6 `node,pureb` leaf `63c1b602…`, second leaf `8a2ed3ca…`,
shape-B node `436bd450…` on tiers v4, v4p and v2 (`LVM_CPU`); full6 `node` P17S node `109b8d02…`; `prover kat` ok.

## `final-step` (2026-12-05, after `rows-prefetch`): the final step's shape as one constant

`fs6::params::FINAL_STEP: FinalStep` (`B`, `P17H` or `P17S`) replaces the hard-wired choice in `final_is_b()` (was:
always shape B in a `P17S` build) and `final_shape()` (was: `P17H`). Shipped: `P17S` (step 16 is a plain `P17S` node
proof). The `dev-final` environment override `LVM6_FINAL` is kept (`b`, `p17h`, `off`, …) and now also accepts `b` and
`p17h` explicitly. All three tiers change (the shape-B and P17H paths are no longer reachable in the shipped binary).

## `rows-prefetch` (2026-12-05, after `wide-rows`; proofs byte-identical)

`keccak_gkr::table_maps::RowMaps::rows`, AVX-512 + GFNI arm: only `prover-v4.s`'s code changes; `prover-v4p.s` differs in one panic-location line number
(the file grew 14 lines), `prover-v2.s` not at all. The kernel builds a block's table rows: for each of the `BITS / 64 = 25` registers of 64 positions it transposes
the positions' `64 · BLOCK_WORDS` words (4 KiB) into 64 byte vectors, then runs the byte maps on them. The block was
written by the witness pass long before and is in L3 or DRAM, so the transpose's loads were the kernel's main stall
(the SIGPROF sampler put most of the kernel's samples on the first loads of `transpose_position_bytes`). After each
transpose the kernel now issues one `_mm_prefetch::<_MM_HINT_T0>` per cache line of the next register's 4 KiB
(`prefetch_lines`), which the out-of-order core overlaps with the current register's maps. A distance of two
registers was tried and is slower (L1 pressure: the maps' own working set plus 8 KiB in flight).

Measured with the final static binaries (`build-asm.sh --shape p17`, link `f5cdf89a…62bc19`) against the `wide-rows`
link `3c79b4ee…`, 10 interleaved full6 `node` pairs (medians): leaf 0.4710 → 0.4685 s, P17S node 0.5545 → 0.5495 s,
node §6.2 tree 0.2535 → 0.2510 s. Checked: full6 `node,pureb` leaf `63c1b602…`, second leaf `8a2ed3ca…`, shape-B node
`436bd450…` on tiers v4 and v4p (`LVM_CPU`); full6 `node` P17S node `109b8d02…`; `prover kat` ok on v4 and v4p.

## `l7-hplus` (2026-12-11, on submission `d1fe85b6-41d7-459e-87b3-300f8c42a5c0`'s tree): H+, a one-hot lookup in place of shape B's mini-bus

The tree is d1fe85b6's (ArthurOstapenko; built on `c5a8311b-200a-4d60-8b9a-358a3e041196` and
`6fb4cd8e-22d4-4087-b7c0-cc9155c1cc8e`) as published. Its sections above are as it shipped them. Onto it, H+, ours
(Hotwire, Dao–Thaler–Wambsgans; the characteristic-2 mirror test of Wambsgans), is ported from our earlier,
unsubmitted work on 6fb4cd8e's tree. Proofs change at step 16 only (shape B); P17S proofs are byte-identical to
d1fe85b6's. The prover also carries submission `515e4937`'s (GumbiiDigital) speed-up, listed after H+'s edits. The
H+ edits:

- `fs6/src/params.rs`:
  - `B_HOTWIRE` defaults to 1. The build-time variable `LVM6_B_HOTWIRE=0` rebuilds d1fe85b6's mini-bus, for
    development only.
  - The lookup's shape: `HOT_M = HOT_W = 12`, and `HOT_D = 4` chunks of `HOT_CHUNK = 3` bits. Its grinds are
    `G_HOT_LINK/ALPHA/ROW` (`grind_for` of 13, 1 and 5).
  - `mini_bus_counts`, `hot_counts` and `HOT_DELTA`: 1,424 B of body for the mini-bus's 3,992.
  - `PB_DQ`, `PB_DB` and `PB_DS` (−2,311). `PB`'s `qs`/`pi_len` and the CompactB fronts follow (2,228; 102,696;
    19,432; 17,641), so `PB_COMPACT_LEN` is 82,921.
  - The ShortFront width table is generated (`short_front_widths`, with `short_front_width`'s rule). The rule
    reproduces d1fe85b6's shipped `PB_COMPACT_FRONT_WIDTHS` exactly in the mini-bus build: query grinds 8 B,
    next-level OOD grinds 4 B, L0's last fold grind 3 B, L1's 4 B, and the final level's last tail grind 3 B;
    otherwise 1, 2 or 4 B by the grind. `pack_compact_front` iterates the generated table, and `unpack_compact`
    expands it.
  - The three pack assert messages name the constants instead of d1fe85b6's sizes.
- `fs6/src/schedule.rs`:
  - `front_words_b` (each front word's message or nonce) and `short_front_widths_b`.
  - §6.4a (`typed_phases_b`) gains the link group `G(4), D(13), E(1)`, `ρ` in `γ`'s group (`D(1)`) and `M(r_j)`'s
    `E(1)`.
  - §6.4mb is the lookup's rows (`hot_rows_b`: `G(1), D(3)`, 12 rounds `R(4, 3)`, `E(32)`), in the mini-bus's place.
- `fs6/src/kat.rs`: `shape_b_counts` checks both variants' qS, |π|, nonces and fronts against the schedule. In the
  mini-bus build it also checks the generated table against d1fe85b6's table.
- `r3mb/src/hot.rs` (new): the lookup (`HotLayout` from the mini-bus's tables, `HotWitness`, the pointer column's
  writes, `prove_rows`). `r3mb/src/lib.rs`: `pub mod hot`.
- `r3typed/src/prove.rs`: the index side, batched into the wiring sumcheck (`IndexTerm`, `HotIndex`, `HotOut`, the
  `hot` argument of `prove_typed_b`). It was merged by hand onto d1fe85b6's relayout-free `prove_typed_b`.
- `r3core/src/layout.rs`: `b::PTR_BASE = counts_base(0)` (`225·2^14`), with its alignment assert.
- `prover/src/prove_b.rs`: builds the `HotWitness`, writes the pointers, makes the read and seed claims, and calls
  `prove_rows` instead of the mini-bus. Under H+ the counts are not copied. `prover/src/kat.rs`: the shape-B line
  names `hotwire`.
- `tools/refv`: d1fe85b6's CompactB format (the short front expanded, 29-byte truncated siblings, level 0's 8
  stripped zero bytes, the final level's recovered last lane, claims 42 and 45 at their block offsets) and the
  lookup's verifier side (`hot.rs`, `typed.rs`, `full.rs`). d1fe85b6's own refv does not read CompactB. `kat-full`
  drops shape B's relayout target and gains the lookup's.

515e4937's prover speed-up (GumbiiDigital; d1fe85b6's entry with a faster prover). Its source diff against
d1fe85b6's code, `e0219863..9a496dc0` (the head of its submission branch), is applied unchanged, without its
regenerated `.s`. It shares no file with H+ and changes no proof byte:
- `keccak_gkr/src/power.rs`: `rf_chi_quad`, a `global_asm!` of the new `keccak_gkr/src/chi_quad_x86.s` (the 25 × 64
  chi quad with an explicit C ABI), compiled only with `avx512f + vpclmulqdq`, i.e. into tier v4; other tiers keep
  the generic `quad_sums` path through `PowerField::chi_quad`.
- `keccak_gkr/src/prover.rs`: calls `chi_quad`, and runs the middle scan in reverse order.
- `keccak_gkr/src/tree.rs`, `keccak_gkr/src/witness.rs`: a direct variable-column `tree_prefix`.
- `prover/src/prove6.rs`: the NTT twiddle tables are built before `ready`.
- `prover/src/stream.rs`: `trim_inputs`/`drop_ro_ptes` run on a thread.

Checked:
- `cargo test -p fs6 --features p17`: 27 pass, 2 ignored, before and after 515e4937's speed-up.
- `prover kat` gives 11/11 ok (shape B: hotwire 1, `qS` 2,228, nonces 264, CompactB |π| 82,921, fsLenOK), on the dev
  build and on the static v4p binary.
- The generated ShortFront table equals `ShortFrontBDef.frontWidths` (417 runs).
- full6 `node,pureb` seeds 1 and 2 are byte-identical across the default build before and after 515e4937's
  speed-up, the static binary (tiers v4p and v2) and an explicit `LVM6_B_HOTWIRE=1` build. Seed 1: leaf `4aae2f31…`, leaf2 `3862a51e…`, node `031cd991…`. Seed 2:
  leaf `3862a51e…`, leaf2 `d9eeb753…`, node `b71dd261…`. `refv-full` accepts them all.
- `refv kat-full` rejects all 50 tampers, with the same verdicts before and after 515e4937's speed-up.
- The tiers were rebuilt with the runner's toolchain. `dispatch.s` and `qblob.s` are unchanged, and the link is
  `c794a472…7e767d9d`. Tier v4, the only one with 515e4937's chi quad, cannot run on this host (`SIGILL`).

## `l8` (2026-12-11, on `l7-hplus`): 228-bit shape-B labels (from 62d0a5bc) and cheaper conditional WHIR draws (from 081de799)

Two published peer byte reductions, re-derived and ported onto `l7-hplus` (d1fe85b6's tree + H+ + 515e4937's prover).
Proofs change at step 16 only (shape B); P17S proofs are byte-identical to `l7-hplus`'s. Both are build-time flags
that default to 1; setting either to 0 rebuilds the corresponding `l7-hplus` bytes (development only).

- **(a) `LVM6_B_LABEL228`**, the idea of submission `62d0a5bc` (weijiekoh), commit `d5d4d77a`:
  - `fs6/src/merkle.rs`: `trim_digest` also clears the low nibble of byte 27, i.e. the low 28 bits of word 3
    instead of 24; `node_query_trimmed` uses it. `pack228` writes each pruned sibling as a 228-bit label (bytes
    0..24, the high nibble of byte 27, bytes 28..32; little-endian bit fields); `compact_batch_bytes` is
    `ceil(228·sibs/8)`, so every opening batch starts on a byte.
  - `fs6/src/oracle.rs`: the pair hashing uses `trim_digest`.
  - `keccak256/src/{lib,lanes}.rs`: `TRIM_LABEL228` and the in-register trim mask `!0x0FFF_FFFF` with its tail images.
  - `fs6/src/params.rs`: `B_LABEL228`, asserted equal to `keccak256::TRIM_LABEL228`.
  - `fs6/src/merkle.rs` `open_compact` packs with `pack228`. `r3core/src/open6.rs` `compact_level_budget` moves
    the cascade's reserves by the later levels' mean 228-bit saving: (39,097, 16,581) → (38,758, 16,436).
  - `tools/refv`: `VChain::read_label228` (a bit cursor; batches re-aligned to a byte); `refv kat-codec` flips
    targeted payload bits (a label byte, the byte-27 nibble, the label-1 boundary, the padding) and checks each
    re-signed proof is rejected.
- **(b) `LVM6_B_DRAWS`**, the idea of submission `081de799`:
  - `fs6/src/params.rs`: `PB_LEVELS` levels 1 and 2 get lower agreement ends (288,744 → 277,432; 45,856 → 43,251),
    query grinds 22 → 20 and 18 → 16, and OOD grinds 18 → 20 and 18 → 19. Every row passes the Lean entry's
    `Params17B.whirOK` (kernel-checked, `Lvm6Params17B`).
  - `r3core/src/open6.rs`: `compact_level_budget` uses priced optimal-stopping opening thresholds for the new
    ladder (`T0`, `L1_T`; one table per label size). They come from `tools/l8-sim/tables.py`.
- `tools/l8-sim/`: the sizing scripts behind the caps and thresholds, as development aids (see its README).
- Payload cap 64,232 B (from 65,280), so `PB_COMPACT_LEN` is 81,873 (from 82,921). `qS` (2,228), the nonce count
  (264), the raw `|π|` (102,696) and the fronts (logical 19,432, short 17,641) are unchanged.

## `l9-proto` (2026-12-11, on `l8`; development prototype): C2's ladder and the CompactB front diet, both off by default

Two build-time flags, default 0, so the default build is `l8`'s bytes (seed-1 node `35a7db9f…`). Notes:
`notes/l9-proto.md` (research tree). No Lean change yet: a build with either flag is rejected by this entry's Lean.

- **(C2) `LVM6_B_C2`** (needs `l8`'s three flags):
  - `fs6/src/params.rs`: `PB_LEVELS` L0 `A_end` 2,129,678, query grind 21, OOD 20; L1 277,378; L2 16 queries,
    `A_end` 38,645, fold grind 12, OOD 21, query grind 20; `grind_batch` 19; `PB_C2_DQ/DB` (qS 2,205, raw |π| 101,480);
    `PB_COMPACT_PAYLOAD` 63,624 (the least cap whose expected step-16 grind stays within `l8`'s); `short_front_width`
    gives 3 bytes to `10 < g ≤ 16` (L2's fold nonces): short front 17,646; |π16| 81,270.
  - `r3core/src/open6.rs`: `T0_C2`, `L1_T_C2` (prices `2^[21,20,20]`, `tools/l8-sim/c2cap.py`).
  - `tools/l8-sim`: `c2.py`, `c2b.py` (rows, margins, controls), `c2cap.py` (cap, tables), `pol2.py`, `wit2.py`, `sim2.rs`.
- **(DIET) `LVM6_B_DIET`**: the CompactB wire front on a diet; the logical proof, the transcript and the trace are
  unchanged.
  - `fs6/src/diet.rs` (new): the word layout (`Const`: `HDR` words 0, 1, 2, 11–14 = magic, `b`, `n`, `vk`; `Derived`: ten
    `E` scalars; `Nonce(w)`: `w = g + 22` bits for a §6.6 query grind, `g + 5` otherwise; `Data`), `pack`, `unpack`
    (zero padding of the nonce stream required). Wire front = the data words ‖ the nonce stream: 17,368 B (C2: 17,370).
  - `fs6/src/params.rs`: `pack_compact_front` / `unpack_compact(π, vk)` dispatch to it; `PB_DIET_FRONT`.
  - `tools/refv`: `VChain::set_derived` / `settle` (a derived scalar is solved from its check and written into the
    absorb buffer before the next query); settle points in `sponge.rs` (layer `t₀` ×3, `c_out`, input slice 0, link `in`)
    and `typed.rs` (`abc₂`, `h₁(0)`, `h₂(0)`, `h₂[43]`); `full::expand`, `full::logical_of`, `vs::verify_pi_derived`;
    `shape::for_pi` identifies the diet wire by its length; `kat-codec` flips the wire (and, with DIET, each derived
    scalar, the nonce stream and H0's constants).
- Not taken: C4's N (batching the `G(1)` groups) changes the transcript.

## `l9` (2026-12-11, on `l8`): C2 by default

The `l9-proto` section above describes the code. This entry turns on C2 (`LVM6_B_C2` now defaults to 1) and leaves
the front diet off (`LVM6_B_DIET` stays 0). Shape B's seed-1 node is `dd594489…`, with |π16| 81,270 B. The P17S
proofs are byte-identical to `l8`'s. Setting `LVM6_B_C2=0` rebuilds `l8`'s bytes.

## `w44` (2026-12-12, on `l35`): shape B on 44 lanes

Result pieces 0 and 7 of each copy lose their lanes; their referenced 1024-word blocks and both signature
prefixes move into unreferenced blocks of pieces 2, 3, 12 and 14. Shape B commits 44 lanes (352-B L0 rows,
still three Keccak permutations per keyed leaf), and |π16| is 78,382 B. The P17S proofs are byte-identical to
`l35`'s. `LVM6_B_W44=0` rebuilds `l35`'s bytes.

- `r3core/src/layout.rs` (`b`): `piece_lane`, `REL_SRC`, `REL_DST`, `rel_dst`, `com_pos` through the tables,
  `SIG_LANE = 34·2^17 + 30·2^10`, `SIG_WINDOW = 2^11`, `stream_pos`; const checks (distinct targets, no trace
  lane, below lane 44).
- `fs6/src/params.rs`: `B_W44`, `PB_L0_WORDS` (lanes, L0 leaf bytes, `PB_C2_DB`, `PB_COMPACT_PAYLOAD` 63,672).
- `r3core/src/open6.rs`: `T0_SWAP = T0_C2 − 36·(376 − 352)` (the L0 batch threshold keeps l31's statistics).
- `prover/src/prove_b.rs`: whole pieces first, then the 98 moved blocks; `fill_w44` (signature placement and the
  assignment's view of the stack); `check_views_b` under `LVM6_B_CHECK=1`.
- `r3typed/src/prove.rs`: `split_b`, and `regions_b` cuts those pieces into `2^10`-word pieces (Lean `splitB`).
- `keccak256/src/lanes.rs`: the keyed 352-byte specialization `<352, 44, 2, 14, 51>`.
- `pcs/src/ntt/openings.rs`, `plan.rs`: `project_tile::<176>` (two groups of 11 vectors) and the seven-layer gathered
  plan for 44 columns.
- `tools/run-local.py`: passes `LVM6_B_CHECK` through.

## `q35` (2026-12-12, on `w44`): 35 level-0 openings at query grind 24

Shape B's level 0 opens 35 rows at query-position grind 24 instead of 36 at grind 21 (the least grind at which 35
clear `Params17B.queryMsgOK`). One L0 opening and one position draw leave the schedule (`qS` 2,148, raw |π| 97,720),
the L0 query nonce is 37 bits on the wire (the packed front stays 14,710 B), and the opening payload is re-priced
at 62,880 B, so |π16| is 77,590 B. The P17S proofs are byte-identical to `w44`'s. `LVM6_B_Q35=0` rebuilds `w44`'s
bytes.

- `fs6/src/params.rs`: `B_Q35`; shape B's level 0 `level_f(23, 0, 352, 35, 6, 17, 6, 1_064_880, 10, 20, 24)`;
  `PB_Q35_DQ = −25`, `PB_Q35_DB = −1,088`; `PB_COMPACT_PAYLOAD` 62,880.
- `r3core/src/open6.rs`: `T0_Q35 = 29,591` and the 65-run `L1_T_Q35`, from `tools/l8-sim` (`sim2.rs` samples of
  (23, 35), (22, 24), (21, 17); `pol2.py`/`tables.py` DP at prices `2^[24, 22, 20]`; held-out sample: 27.57 Mi
  expected query hashes, no failures).

## `w43` (2026-12-12, on `q35`): shape B on 43 lanes

Result piece 1 of each child has no lane: its 649 referenced 64-word blocks move into unreferenced, aligned 64-word
blocks of pieces 2–6 and 12 (outside w44's 1024-word hosts and the signature blocks), and piece 12 takes lane 33.
Shape B commits 43 lanes (344-B L0 rows), so the raw proof is 97,440 B and |π16| 77,310 B. The P17S proofs are
byte-identical to `q35`'s. `LVM6_B_W43=0` rebuilds `q35`'s bytes.

- `fs6/src/params.rs`: `B_W43`, `PB_L0_WORDS` 43; `PB_COMPACT_PAYLOAD` 62,600 (q35's cap − 35 × 8).
- `r3core/src/open6.rs`: `T0_Q35` 29,311 (the same policy; the level-1 table depends only on the remainder).
- `r3core/src/layout.rs`: `piece_lane` (piece 1 none, piece 12 lane 33), `REL1`/`rel1_dst` (const-checked: 649
  distinct hosts outside w44's host blocks and the signature blocks), `com_pos`.
- `prover/src/prove_b.rs`: the 64-word block copies after w44's; `fill_w44` mirrors them into each child's
  assignment and asserts that hosts and unplaced piece-1 blocks were zero.
- `r3typed/src/prove.rs`: `regions_b`/`split_b` cut `com` piece 1 into 2^6-word pieces (Lean `VTwBReg.fineB`).
- `pcs/src/ntt/openings.rs`: `project_tile::<172>` (v4: 11 + 10 vectors and four scalar columns); `plan.rs`: the
  10-layer deep pass for 43 transforms. `r3typed/tests/w44_audit.rs`: the bound is `PB_L0_WORDS` lanes.

## `rf6` (2026-12-16, on `94544ea6`): shape B's logarithmic Frobenius switch

Final proof only; steps 1–15, the circuit, the commitments, the opening search and the Merkle code are untouched.
Shape B sends no bit slices and draws no ring map. The sponge core's input claim (after its eight slot rounds) and the
typed phase's plane claim are two bundles of 64 conjugate stack functionals (`bit_z = Tr(τ_z ·)`), merged by one
challenge and halved six times, one scalar and one challenge a round (Lean `Lvm6FrobK`). `E(63) + E(16)` and the 16
ring-map draws become `E(1) + 6 × E(1)` and seven one-bit groups: raw `|π|` 82,568 (83,664), `qS` 1,948 (1,958), six
stack claims, compact front 11,698 B (12,846), largest compact proof 61,936 B (63,084).

- `fs6/src/schedule.rs`: `sponge_core_b` without `E(63)`; `typed_phases_b` ends `E(1)` (`v_W`); `frob_bus_b`
  (`[G(1)] ++ 6 × [E(1), G(1)]`) as part `6.4mb`; `ring_switch_b = [G(gRing)]` (no bind, no draws);
  `part_position_b`.
- `fs6/src/params.rs`: `B_FROB6`, `FROB_ROUNDS`, `FROB6_DELTA`, `PB_CLAIMS` 6 (`J₀`), batch threshold
  3,904,391,880,338,997 (row `5·944`), `PB_WIRE_DIET_FRONT` 11,698. `fs6/src/kat.rs`: the literals. The wire table
  (`diet.rs`) is generated as before; the last slot round's `G(2)` now leads the link's grind chain (7-bit field).
- `r3core/src/frob.rs` (new): `tau64` (trace-dual basis, unit-tested by definition), `upsilon`, `conj_words`,
  `fold_coefficients`, `fold_value`, `BitClaim`, `bus` (the transcript part) and its tests.
- `r3core/src/claim.rs`: `Weight::RingCoef` (a ring-type weight with 64 given coefficients), `PClaim::joined`
  (a further part of the previous claim: same power of `λ₀`), `lhs`, `batch_scales`, `claim_count`; `phi_tables`
  moved here. `r3core/src/open6.rs`: the batch over `batch_scales`, `RingCoef` terms (pushed for a D2 claim like a
  slice claim), §6.5 without bind or ring map.
- `keccak_gkr/src/{open,unpacked,lib}.rs`: `UnpackedMode::frob6` (no slices sent), `Openings::input_end` (the bit
  weights at the slot point and the value the rounds end on). `r3sponge/src/prove.rs`: `SpongeOut::input_bits`, no
  slice claim at shape B.
- `r3typed/src/prove.rs`: `TYB_PLANES`, the plane scalar `v_W`, `TypedOutB::v_w`, `TypedCheckB::w_sent`.
- `prover/src/relocated_b.rs`: `plane_bits` (the plane claim as a bit claim on half-slot 42), `region_claim`.
  `prover/src/prove_b.rs`: the bus after §6.4a, claims `[OOD, OOD', bundle (two parts), c_tot, link, region]`; under
  `LVM6_B_CHECK`: the 64 conjugates by definition on the stack, the bundle identity, the bus re-read from the proof's
  bytes and trace answers, word and `R_i` controls (`LVM6_B_TAMPER=frobR<i>` sends a wrong `R_i`).
- `tools/refv`: `frob.rs` (the bus from the definition, an independent dual basis and fold), `typed.rs`
  `verify_typed_b21`, `full.rs` `rest_b` (parts `sponge,typed,mb`), `main.rs` `front-items`; `front-spec` prints a
  copy's source as a kept-data-word index (what Lean's `frontSpec` tag 2 means).

## `rf7` (2026-12-16, on `d78d0f78`): shape B's typed sumchecks ride the sponge core's rounds

Final proof only; steps 1–15, the circuit, the commitments, the Frobenius bus, the opening and the Merkle code are
untouched. A sumcheck round message is linear in its claim, so two sumchecks that bind their variables to the same
challenges can send the sum of their round polynomials and keep one combined claim. The typed phase's 42 rounds
(21 of the zerocheck, 21 of the wiring) each find a round of the sponge core of at least their degree (Lean
`Lvm6.KBB.layer1R`, `layer2R`, `spongeEndR`, `PhB.typedEndB`):

| rider rounds | host rounds | combined message |
| --- | --- | --- |
| zerocheck 1–16, at `τ_i = p₁_i` (layer 0's instance challenges) | layer 1's sixteen instance rounds (equality mode at `p₁`) | two values (the normalised quadratics add) |
| zerocheck 17–21, at five fresh `τ'_j` | layer 1's `(z, y)` rounds 1–5 (plain cubic) | three values (the rider's round times `1 + τ'_j + T`) |
| wiring 1–4 | layer 1's `(z, y)` rounds 6–9 | three values |
| wiring 5–13 | layer 2's nine `(z, y)` rounds | three values |
| wiring 14–21 | the eight slot rounds (plain quadratic) | two values |

A rider joins with a fresh one-bit group (`μ`, `ρ_w`, `ρ₂`, `ρ₃`); through layer 2's instance rounds the wiring's
claim rides as a constant; a layer tail a rider crosses sends all five column values (`E(5)`: the host's end value
is `chiSum5`, the rest of the combined end value is the rider's carry). `A, B, C` are sent after the zerocheck's last
round, `w_fin` after the slot rounds, `v_W` (all of §6.4a now) after the link. Raw `|π|` 80,856 (82,568), `qS` 1,894
(1,948), 156 ground groups (210), compact front 10,400 B (11,698), largest compact proof 60,638 B (61,936). The
field work is the two round loops' as before, plus a few products a round.

- `fs6/src/schedule.rs`: `sponge_core_ride_b` (the core's items with riders), `typed_phases_b = [E(1)]`.
  `fs6/src/params.rs`: `B_RIDE7`, `RIDE_TAU`, `RIDE_W1`, `RIDE7_DELTA`, `PB_WIRE_DIET_FRONT` 10,400.
  `fs6/src/diet.rs`: the copy rule of the zerocheck's round 0 is off (that message is a sum now); the grind chains
  recompute themselves (`β₀, τ', μ`; `γ, ρ_w`; `β₁, ρ₂`; `β₂, ρ₃`; the link's 18). `fs6/src/kat.rs`: the literals,
  `shape_b_parts` (dev).
- `fiat_shamir_prover/src/lib.rs`: the trait `Rider` (a zerocheck in equality mode, then a plain quadratic
  sumcheck, giving round coefficients on demand and taking the host's challenges).
- `keccak_gkr/src/unpacked.rs`: `Ride` (the host: `start` draws `τ'`, `μ`; `eq_round`, `cubic_round`, `quad_round`
  add the rider's round to the host's and keep the combined claim the verifier holds, asserting each round's sum;
  `zc_end` sends `A, B, C` and draws `γ`, `ρ_w`; `tail` sends five values; `resume` draws `ρ₂`, `ρ₃`; `finish` sends
  `w_fin`), `RideOut`, `bind` and `local_rounds_xy9` with an optional ride, `prove_unpacked_with` returning the
  ride's end; `walk_core_ride` (dev: the core as its verifier walks it, from its scalars and draws alone).
  `keccak_gkr/src/open.rs`: `prove_rounds_ride`. `keccak_gkr/src/lib.rs`: `Witness::prove_unpacked_ride`.
- `r3sponge/src/prove.rs`: `prove_sponge_ride`, `SpongeOut::ride`.
- `r3typed/src/prove.rs`: `Tx` with an optional link in the transcript's place (a round's two sends and its ground
  draw become one rendezvous), `TypedRider` (the host's end, a `Rider`), `ride_typed_b` (the typed prover, kernels
  unchanged, on a scoped thread: it waits for `τ`, gives each round, `A, B, C` and the wiring's end value, takes the
  challenges and `γ`), `typed_b_run`, `check_typed_end_b` (dev: Lean's `typedEndB`), `TYB_SENT` 1, `TYB_DRAWS` 0.
  The messages are functions of the inputs and the challenges, so the transcript does not depend on the two
  threads' schedule (same bytes at 1 and 8 threads).
- `prover/src/prove_b.rs`: the typed rider is spawned before §6.3 and joined after the link, then `v_W`; under
  `LVM6_B_CHECK`: `part_values`, the core's walk and the typed end from the proof's bytes against the prover's
  values and the stack claims, scalar controls, the lines `B-RIDE out`, `B-RIDE carry`. Dev tampers
  `LVM6_B_TAMPER=A|b0|wfin` (the named scalar plus one, the transcript consistent).
