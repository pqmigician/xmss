//! lvm6 (not leanVM; `PATCHES.md`, WP R2): the tree batch of `docs/lvm6/design/FORMAT6.md` §6.2 (BLUEPRINT §2.3 v3).
//!
//! The batch is the heap of `2N` rows of the data tree over `N = 2^k` blocks: row 1 is the root, row 0 a spare
//! whose left child is itself, row `κ = b + 2j` is child `b` of parent row `j`, leaf `i` is row `N + i`. `D(row)` is
//! output lanes 0–3 of the row's permutation. Committed per row, one stack slot (`2^(k+1)` words) each:
//! - slots 0–7, raw words: parent rows `j < N`: `D(2j)` then `D(2j+1)` (row 0: `0^4` then `h = D(1)`); leaf rows:
//!   block `x_i`, then zeros (FORMAT6 §2.1);
//! - slots 8–32: the state after 12 rounds;
//! - slots 33–63: zero here (other blocks of the real stack ride them; every opening below reads them).
//!
//! The permutation's input is never committed: it is `B_t(slots 0–7) + c_t` (the bytes `0x44 ‖ l ‖ r` or
//! `0x48 ‖ x` with Keccak-256 padding), and only the two ends of the reduction see that map. The 12 layers are
//! leanVM's `prover::prove_layer`, unchanged, on a [`Witness`] generated from those inputs.
//!
//! Ends, against leanVM's `Witness::prove` and `open.rs`:
//! - start (§6.2 rows 1–7): `δ = D(0)` as four `K` words, `ρ`, `D⁰`, `D¹`, `u`, the 21 other output lanes, then
//!   leanVM's first claim at `instance = (u, ρ)` with the committed middle at slot `8 + l` (leanVM: `25 + l`);
//! - middle opening (row 9): leanVM's `open_outputs` with the word weights on slots `8 + l`;
//! - input opening (row 10): the constants off the claim, 4 low row bits, the top row bit, 6 slot bits, then the
//!   64 slices, with the pull-back weights `pw^P`, `pw^L` on slots 0–7 and `pw^M` on slots 8–32.

use primitives::bit_fold::{BLOCK as ROWS, BitFold};
use primitives::field::{F64, F128, F128x8, Prod8};
use primitives::hash::STATE_LANES;
use primitives::field::{F128Unreduced, dot_base, dot_base4, dot_base8};
use primitives::multilinear::{eq_table, interp, packed_eq, poly_eval};
use primitives::transcript::ProverState;
use verifier::keccak::LANE_BITS;

use crate::open::{Opening, WordOpening};
use crate::protocol::Claim;
use crate::protocol::dot;
use crate::{OutputClaim, Shape, Witness};

/// First raw-input slot of the tree batch (`0` in Strike 2B `M = 22` and legacy P17/P18).
pub const IN_BASE: usize = 0;
/// Number of raw input slots per row (`8`).
const RAW_SLOTS: usize = 8;
/// Middle lane `l` is slot `MID + l` (unused in Strike 2B zero-midstate `every`; `8` otherwise).
pub const MID: usize = IN_BASE + RAW_SLOTS;
/// Tree-row-width (`2^18`-word) slot count of the stack (`16` = `32` half-slots for Strike 2B `M = 22`; `64` otherwise).
#[cfg(any(feature = "every", feature = "p17"))]
pub const SLOTS: usize = 16;
#[cfg(not(any(feature = "every", feature = "p17")))]
pub const SLOTS: usize = 64;

/// Inline 4x-unrolled 64-byte ZMM copy for equal-length `[u64; STATE_LANES]` slices (`400 B` pairs).
/// Under `LVM6_PACK21_MASKED_MEM=1` (default), uses branchless AVX-512F masked tail.
#[inline(always)]
fn copy_states_inline(dst: &mut [[u64; STATE_LANES]], src: &[[u64; STATE_LANES]]) {
    assert_eq!(dst.len(), src.len());
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    {
        if primitives::simd::use_pack21_masked_mem() {
            primitives::simd::copy_u64_masked(primitives::cast_slice_mut(dst), primitives::cast_slice(src));
            return;
        }
        use core::arch::x86_64::{__m512i, _mm512_loadu_si512, _mm512_storeu_si512};
        // SAFETY: `dst` and `src` are disjoint valid slices of equal length of `[u64; STATE_LANES]`,
        // and `avx512f` is enabled at compile time.
        unsafe {
            let mut d = dst.as_mut_ptr().cast::<u64>();
            let mut s = src.as_ptr().cast::<u64>();
            let mut n = dst.len() * STATE_LANES;
            while n >= 32 {
                let sp = s.cast::<__m512i>();
                let dp = d.cast::<__m512i>();
                let v0 = _mm512_loadu_si512(sp);
                let v1 = _mm512_loadu_si512(sp.add(1));
                let v2 = _mm512_loadu_si512(sp.add(2));
                let v3 = _mm512_loadu_si512(sp.add(3));
                _mm512_storeu_si512(dp, v0);
                _mm512_storeu_si512(dp.add(1), v1);
                _mm512_storeu_si512(dp.add(2), v2);
                _mm512_storeu_si512(dp.add(3), v3);
                core::arch::asm!("", options(nostack, preserves_flags));
                d = d.add(32);
                s = s.add(32);
                n -= 32;
            }
            while n >= 8 {
                let v = _mm512_loadu_si512(s.cast::<__m512i>());
                _mm512_storeu_si512(d.cast::<__m512i>(), v);
                core::arch::asm!("", options(nostack, preserves_flags));
                d = d.add(8);
                s = s.add(8);
                n -= 8;
            }
            while n > 0 {
                d.write(s.read());
                d = d.add(1);
                s = s.add(1);
                n -= 1;
            }
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
    {
        dst.copy_from_slice(src);
    }
}

/// Inline AVX-512F masked-tail zeroing for `F64` stack chunks under `LVM6_PACK21_MASKED_MEM=1`.
#[inline(always)]
fn zero_f64_inline(dst: &mut [F64]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    if primitives::simd::use_pack21_masked_mem() {
        primitives::simd::zero_f64_masked(dst);
        return;
    }
    dst.fill(F64(0));
}
/// Keccak GKR segment depth of the tree batch (`24` zero-midstate for Strike 2B `every`; `12` otherwise).
#[cfg(any(feature = "every", feature = "p17"))]
pub const TREE_DEPTH: usize = 24;
#[cfg(not(any(feature = "every", feature = "p17")))]
pub const TREE_DEPTH: usize = 12;
pub const TAG_ITEM: u8 = 0x48;
pub const TAG_NODE: u8 = 0x44;
/// FORMAT6 §6.2: `c^P` and `c^L` as (lane, bit).
pub const CP_BITS: [(usize, usize); 4] = [(0, 2), (0, 6), (8, 8), (16, 63)];
pub const CL_BITS: [(usize, usize); 4] = [(0, 3), (0, 6), (4, 8), (16, 63)];
/// FORMAT6 §6.2 grinds outside the reduction core (P18's `P.groups`, fixed for every shape).
pub const GRIND_RHO: u32 = 5;
pub const GRIND_U: u32 = 1;

/// The lanes of `w << 8` (`Sh_ℓ`), for an `8`-word string: lane `ℓ` of the byte string shifted by one byte.
fn shifted(words: &[u64; 8], lanes: &mut [u64; STATE_LANES]) {
    for l in 0..=8 {
        let lo = if l >= 1 { words[l - 1] >> 56 } else { 0 };
        let hi = if l < 8 { words[l] << 8 } else { 0 };
        lanes[l] ^= lo ^ hi;
    }
}

fn set_bits(lanes: &mut [u64; STATE_LANES], bits: &[(usize, usize)]) {
    for &(l, b) in bits {
        lanes[l] ^= 1 << b;
    }
}

/// The input of a parent row: `0x44 ‖ l ‖ r`, padded (BLUEPRINT §2.3, T1's `nodeLanes`).
pub fn node_lanes(l: &[u64; 4], r: &[u64; 4]) -> [u64; STATE_LANES] {
    let mut lanes = [0; STATE_LANES];
    shifted(&[l[0], l[1], l[2], l[3], r[0], r[1], r[2], r[3]], &mut lanes);
    set_bits(&mut lanes, &CP_BITS);
    lanes
}

/// The input of a leaf row: `0x48 ‖ x`, padded (T1's `itemLanes`).
pub fn item_lanes(x: &[u64; 4]) -> [u64; STATE_LANES] {
    let mut lanes = [0; STATE_LANES];
    shifted(&[x[0], x[1], x[2], x[3], 0, 0, 0, 0], &mut lanes);
    set_bits(&mut lanes, &CL_BITS);
    lanes
}

fn digest_of(input: &[u64; STATE_LANES]) -> [u64; 4] {
    let s = permuted(input);
    [s[0], s[1], s[2], s[3]]
}

/// Lanes 0–3 of a state (`D` of a row's output).
fn lanes4(s: &[u64; STATE_LANES]) -> [u64; 4] {
    [s[0], s[1], s[2], s[3]]
}

/// lvm6 `subtrees`: the leaves of a subtree [`Tree::new`] builds in one task, its rows permuted eight states at a
/// time (leanVM's `keccak_f_many`).
const SUBTREE_LOG: usize = 10;

/// The permutation's output state (R6: kept per row, so §6.2's output claim needs no second permutation).
fn permuted(input: &[u64; STATE_LANES]) -> [u64; STATE_LANES] {
    let mut s = *input;
    primitives::hash::keccak_f(&mut s);
    s
}

/// Write `outs` (`w <= 1024`, power of two, aligned at `r0` inside 1024-row block `b`) into blocked lane-major
/// `outputs`, using 64-row L1-tiled streaming stores for `w >= 64` to avoid RFO reads and L3 pollution.
///
/// # Safety
/// Every target element `((b * STATE_LANES + l) << 10) + r0..r0+w` must be writable and owned exclusively by the caller.
#[inline]
unsafe fn write_outputs_block(
    op: &parallel::SendPtr<F64>,
    b: usize,
    r0: usize,
    outs: &[[u64; STATE_LANES]],
    stream: &primitives::stream::Stream,
) {
    let w = outs.len();
    if w >= 64 {
        let mut tile = [F64(0); 64];
        for t0 in (0..w).step_by(64) {
            let chunk = &outs[t0..t0 + 64];
            for l in 0..STATE_LANES {
                for (d, o) in tile.iter_mut().zip(chunk) {
                    *d = F64(o[l]);
                }
                // SAFETY: forwarded to the caller's obligation; `tile` is disjoint from `outputs`.
                unsafe {
                    let dst = op.add(((b * STATE_LANES + l) << 10) + r0 + t0);
                    stream.copy_uninit(dst, &tile);
                }
            }
        }
    } else {
        for l in 0..STATE_LANES {
            let base = ((b * STATE_LANES + l) << 10) + r0;
            // SAFETY: forwarded to the caller's obligation.
            let dst = unsafe { op.slice(base, w) };
            for (dst_w, o) in dst.iter_mut().zip(outs.iter()) {
                *dst_w = F64(o[l]);
            }
        }
    }
}

/// The heap of the data tree over `blocks` (a power of two, at least `2^12`).
pub struct Tree {
    pub log_blocks: usize,
    pub blocks: Vec<[u64; 4]>,
    /// The permutation input of every row.
    pub inputs: Vec<[u64; STATE_LANES]>,
    /// `D(row)`.
    pub digests: Vec<[u64; 4]>,
    /// The permutation's whole output state of every row in blocked lane-major layout:
    /// `[block_of_1024][lane 0..25][row_in_block 0..1024]` (`25 * 2 * n` `F64` words).
    pub outputs: Vec<F64>,
    /// Dev forgeries (R2's tests): `(row, m, xor)` on a parent row's raw slot, the tree above it rehashed.
    pub forged: Vec<(usize, usize, u64)>,
}

impl Tree {
    /// Hash the tree level by level (each level on the pool; every digest a function of its index). R6: a level's
    /// inputs are written, then permuted eight at a time by leanVM's `keccak_f_many` (`keccak256`'s lanes), and every
    /// row's whole output state is kept for §6.2's output claim.
    pub fn new(blocks: Vec<[u64; 4]>) -> Self {
        let n = blocks.len();
        assert!(n.is_power_of_two() && n >= 1 << 12, "the tree batch takes 2^k blocks, k ≥ 12");
        let log_blocks = n.ilog2() as usize;
        // `no-zero`: not zeroed first (a 2 × 52 MB memset on one thread): every row is written below.
        // SAFETY: `[u64; 25]`, `[u64; 4]`, and `F64` are plain; every element is written before it is read (below).
        let mut inputs: Vec<[u64; STATE_LANES]> = unsafe { primitives::uninit_vec(2 * n) };
        let mut outputs: Vec<F64> = unsafe { primitives::uninit_vec(STATE_LANES * 2 * n) };
        let mut digests: Vec<[u64; 4]> = unsafe { primitives::uninit_vec(2 * n) };
        // lvm6 `subtrees`: one task per subtree of `2^SUBTREE_LOG` leaves builds its rows level by level, leaves
        // first, each row's input, permutation and digest together, writing `outputs` directly into blocked
        // lane-major layout `[block_of_1024][lane][row]` so `output_claim_with_low` runs zero-transpose `dot_base`.
        let top = log_blocks - SUBTREE_LOG.min(log_blocks);
        let (ip, op, dp) = (parallel::SendPtr(inputs.as_mut_ptr()), parallel::SendPtr(outputs.as_mut_ptr()), parallel::SendPtr(digests.as_mut_ptr()));
        parallel::map_reduce_with_state(
            1 << top,
            // SAFETY: `[u64; STATE_LANES]` is plain and `outs` is overwritten by `copy_states_inline` before read.
            || unsafe { primitives::uninit_vec::<[u64; STATE_LANES]>(1 << SUBTREE_LOG) },
            || (),
            |buf, _, k| {
                let stream = primitives::stream::Stream::new();
                for t in (top..=log_blocks).rev() {
                    let w = 1usize << (t - top);
                    let lo = (1usize << t) + k * w;
                    // SAFETY: rows `lo .. lo + w` of level `t` are subtree `k`'s alone, and the children it reads (rows
                    // `2j`, `2j + 1`, of level `t + 1`) are its own, written by this task at the level before.
                    let (ins, ds) = unsafe { (ip.slice(lo, w), dp.slice(lo, w)) };
                    for (j, x) in (lo..).zip(ins.iter_mut()) {
                        *x = if t == log_blocks {
                            item_lanes(&blocks[j - n])
                        } else {
                            // SAFETY: as above.
                            let (l, r) = unsafe { (&*dp.add(2 * j), &*dp.add(2 * j + 1)) };
                            node_lanes(l, r)
                        };
                    }
                    let outs = &mut buf[..w];
                    copy_states_inline(outs, ins);
                    primitives::hash::keccak_f_many(outs);
                    for (d, o) in ds.iter_mut().zip(outs.iter()) {
                        *d = lanes4(o);
                    }
                    // Write blocked lane-major outputs: `w <= 1024` and `lo` is aligned to `w`, so `lo..lo+w`
                    // lies strictly inside one 1024-row block `b = lo >> 10` at local offset `r0 = lo & 1023`.
                    let b = lo >> 10;
                    let r0 = lo & 1023;
                    // SAFETY: disjoint `(b, l, r0..r0+w)` across tasks `k` and levels `t`.
                    unsafe { write_outputs_block(&op, b, r0, outs, &stream) };
                }
            },
            |_, _| (),
        );
        for j in (1..1usize << top).rev() {
            inputs[j] = node_lanes(&digests[2 * j], &digests[2 * j + 1]);
            let out = permuted(&inputs[j]);
            digests[j] = lanes4(&out);
            let (b, r0) = (j >> 10, j & 1023);
            for l in 0..STATE_LANES {
                outputs[((b * STATE_LANES + l) << 10) + r0] = F64(out[l]);
            }
        }
        inputs[0] = node_lanes(&[0; 4], &digests[1]);
        let out0 = permuted(&inputs[0]);
        digests[0] = lanes4(&out0);
        for l in 0..STATE_LANES {
            outputs[l << 10] = F64(out0[l]);
        }
        Self { log_blocks, blocks, inputs, digests, outputs, forged: Vec::new() }
    }

    /// Fast tree construction that computes ONLY `digests` (8 MiB) + blocked lane-major `outputs` (lanes `4..25`
    /// for `output_claim_with_low(..., Some(low4))`) without allocating/writing the 52 MiB `inputs` buffer.
    /// Pair with [`Self::witness_deferred`].
    pub fn new_fast_outputs(blocks: Vec<[u64; 4]>) -> Self {
        let n = blocks.len();
        assert!(n.is_power_of_two() && n >= 1 << 12, "the tree batch takes 2^k blocks, k >= 12");
        let log_blocks = n.ilog2() as usize;
        // SAFETY: `F64` and `[u64; 4]` are plain; every entry read by `output_claim_with_low(..., Some(low4))`
        // (lanes `4..25`) and every digest is written below.
        let mut outputs: Vec<F64> = unsafe { primitives::uninit_vec(STATE_LANES * 2 * n) };
        let mut digests: Vec<[u64; 4]> = unsafe { primitives::uninit_vec(2 * n) };
        let top = log_blocks - SUBTREE_LOG.min(log_blocks);
        let (op, dp) = (parallel::SendPtr(outputs.as_mut_ptr()), parallel::SendPtr(digests.as_mut_ptr()));
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
        parallel::for_each(1 << top, |k| {
            let stream = primitives::stream::Stream::new();
            let mut st = [[0u64; 8]; STATE_LANES];
            // L1-resident 64-row streaming tile for lanes `4..25` (21 * 64 * 8 = 10.5 KiB).
            let mut tile = [[[F64(0); 8]; 8]; STATE_LANES - 4];
            for t in (top..=log_blocks).rev() {
                let w = 1usize << (t - top);
                let lo = (1usize << t) + k * w;
                let b = lo >> 10;
                let r0 = lo & 1023;
                if w >= 64 {
                    for off in (0..w).step_by(64) {
                        for grp in 0..8 {
                            let row = lo + off + grp * 8;
                            // SAFETY: rows `row..row+8` belong to subtree `k`; children `2*row..2*row+16` were
                            // written by this task at level `t + 1`.
                            let dst_d: &mut [[u64; 4]; 8] = unsafe { dp.slice(row, 8).try_into().unwrap() };
                            if t == log_blocks {
                                let src_b: &[[u64; 4]; 8] = blocks[row - n..row - n + 8].try_into().unwrap();
                                primitives::hash::permute8_tree_items(src_b, dst_d, &mut st);
                            } else {
                                let ch: &[[u64; 4]; 16] =
                                    unsafe { std::slice::from_raw_parts(dp.add(2 * row).cast_const(), 16).try_into().unwrap() };
                                primitives::hash::permute8_tree_nodes(ch, dst_d, &mut st);
                            }
                            for l in 4..STATE_LANES {
                                // SAFETY: `F64` is `#[repr(transparent)]` over `u64`.
                                tile[l - 4][grp] = unsafe { core::mem::transmute::<[u64; 8], [F64; 8]>(st[l]) };
                            }
                        }
                        for l in 4..STATE_LANES {
                            // SAFETY: disjoint `(b, l, r0 + off..+64)` across tasks `k` and levels `t`.
                            unsafe {
                                let dst = op.add(((b * STATE_LANES + l) << 10) + r0 + off);
                                stream.copy_uninit(dst, tile[l - 4].as_flattened());
                            }
                        }
                    }
                } else if w >= 8 {
                    for off in (0..w).step_by(8) {
                        let row = lo + off;
                        // SAFETY: disjoint rows owned by subtree `k`.
                        let dst_d: &mut [[u64; 4]; 8] = unsafe { dp.slice(row, 8).try_into().unwrap() };
                        if t == log_blocks {
                            let src_b: &[[u64; 4]; 8] = blocks[row - n..row - n + 8].try_into().unwrap();
                            primitives::hash::permute8_tree_items(src_b, dst_d, &mut st);
                        } else {
                            let ch: &[[u64; 4]; 16] =
                                unsafe { std::slice::from_raw_parts(dp.add(2 * row).cast_const(), 16).try_into().unwrap() };
                            primitives::hash::permute8_tree_nodes(ch, dst_d, &mut st);
                        }
                        for l in 4..STATE_LANES {
                            // SAFETY: disjoint `(b, l, r0 + off..+8)` across tasks `k` and levels `t`; avx512f enabled.
                            unsafe {
                                use core::arch::x86_64::{_mm512_loadu_si512, _mm512_storeu_si512};
                                let dst = op.add(((b * STATE_LANES + l) << 10) + r0 + off);
                                let v = _mm512_loadu_si512(st[l].as_ptr().cast());
                                _mm512_storeu_si512(dst.cast(), v);
                            }
                        }
                    }
                } else {
                    for off in 0..w {
                        let row = lo + off;
                        let inp = if t == log_blocks {
                            item_lanes(&blocks[row - n])
                        } else {
                            // SAFETY: children `2*row, 2*row+1` were computed by this task at level `t + 1`.
                            let (l, r) = unsafe { (&*dp.add(2 * row), &*dp.add(2 * row + 1)) };
                            node_lanes(l, r)
                        };
                        let out = permuted(&inp);
                        unsafe { *dp.add(row) = lanes4(&out) };
                        for l in 4..STATE_LANES {
                            unsafe { *op.add(((b * STATE_LANES + l) << 10) + r0 + off) = F64(out[l]) };
                        }
                    }
                }
            }
        });
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
        parallel::map_reduce_with_state(
            1 << top,
            // SAFETY: `[u64; STATE_LANES]` is plain and every entry of `outs` is written below before read.
            || unsafe { primitives::uninit_vec::<[u64; STATE_LANES]>(1 << SUBTREE_LOG) },
            || (),
            |buf, _, k| {
                let stream = primitives::stream::Stream::new();
                for t in (top..=log_blocks).rev() {
                    let w = 1usize << (t - top);
                    let lo = (1usize << t) + k * w;
                    let outs = &mut buf[..w];
                    for (j, x) in (lo..).zip(outs.iter_mut()) {
                        *x = if t == log_blocks {
                            item_lanes(&blocks[j - n])
                        } else {
                            // SAFETY: children `2j, 2j+1` were computed by this task at level `t + 1`.
                            let (l, r) = unsafe { (&*dp.add(2 * j), &*dp.add(2 * j + 1)) };
                            node_lanes(l, r)
                        };
                    }
                    primitives::hash::keccak_f_many(outs);
                    let ds = unsafe { dp.slice(lo, w) };
                    for (d, o) in ds.iter_mut().zip(outs.iter()) {
                        *d = lanes4(o);
                    }
                    let b = lo >> 10;
                    let r0 = lo & 1023;
                    // SAFETY: disjoint `(b, l, r0..r0+w)` across tasks `k` and levels `t`.
                    unsafe { write_outputs_block(&op, b, r0, outs, &stream) };
                }
            },
            |_, _| (),
        );
        for j in (1..1usize << top).rev() {
            let inp = node_lanes(&digests[2 * j], &digests[2 * j + 1]);
            let out = permuted(&inp);
            digests[j] = lanes4(&out);
            let (b, r0) = (j >> 10, j & 1023);
            for l in 0..STATE_LANES {
                outputs[((b * STATE_LANES + l) << 10) + r0] = F64(out[l]);
            }
        }
        let inp0 = node_lanes(&[0; 4], &digests[1]);
        let out0 = permuted(&inp0);
        digests[0] = lanes4(&out0);
        for l in 0..STATE_LANES {
            outputs[l << 10] = F64(out0[l]);
        }
        Self { log_blocks, blocks, inputs: Vec::new(), digests, outputs, forged: Vec::new() }
    }

    /// Fast tree construction that computes ONLY `digests` (8 MiB, L3-resident) so `tr.root()` and `hdr_tx.send`
    /// fire ~10 ms earlier without allocating or writing the 104 MiB `inputs` + `outputs` buffers up front.
    /// R13 also uses this with [`Self::witness_deferred`] since no high lane evaluations are needed.
    /// Legacy callers pair with [`Self::witness_with_outputs`], which synthesizes block inputs in L1 cache and populates
    /// `self.outputs` + `stack` + `Rounds24` in one pass while `witness_upper` runs concurrently.
    pub fn new_digests_only(blocks: Vec<[u64; 4]>) -> Self {
        let n = blocks.len();
        assert!(n.is_power_of_two() && n >= 1 << 12, "the tree batch takes 2^k blocks, k >= 12");
        let log_blocks = n.ilog2() as usize;
        // SAFETY: `[u64; 4]` is plain; every entry `0..2*n` is written below before read.
        let mut digests: Vec<[u64; 4]> = unsafe { primitives::uninit_vec(2 * n) };
        let top = log_blocks - SUBTREE_LOG.min(log_blocks);
        let dp = parallel::SendPtr(digests.as_mut_ptr());
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
        parallel::for_each(1 << top, |k| {
            let mut st = [[0u64; 8]; STATE_LANES];
            for t in (top..=log_blocks).rev() {
                let w = 1usize << (t - top);
                let lo = (1usize << t) + k * w;
                if w >= 8 {
                    for off in (0..w).step_by(8) {
                        let row = lo + off;
                        // SAFETY: disjoint rows owned by subtree `k`.
                        let dst_d: &mut [[u64; 4]; 8] = unsafe { dp.slice(row, 8).try_into().unwrap() };
                        if t == log_blocks {
                            let src_b: &[[u64; 4]; 8] = blocks[row - n..row - n + 8].try_into().unwrap();
                            primitives::hash::digest8_tree_items(src_b, dst_d, &mut st);
                        } else {
                            let ch: &[[u64; 4]; 16] =
                                unsafe { std::slice::from_raw_parts(dp.add(2 * row).cast_const(), 16).try_into().unwrap() };
                            primitives::hash::digest8_tree_nodes(ch, dst_d, &mut st);
                        }
                    }
                } else {
                    for off in 0..w {
                        let row = lo + off;
                        let inp = if t == log_blocks {
                            item_lanes(&blocks[row - n])
                        } else {
                            // SAFETY: children `2*row, 2*row+1` were computed by this task at level `t + 1`.
                            let (l, r) = unsafe { (&*dp.add(2 * row), &*dp.add(2 * row + 1)) };
                            node_lanes(l, r)
                        };
                        let out = permuted(&inp);
                        unsafe { *dp.add(row) = lanes4(&out) };
                    }
                }
            }
        });
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
        parallel::map_reduce_with_state(
            1 << top,
            // SAFETY: `[u64; STATE_LANES]` is plain and every entry of `outs` is written below before read.
            || unsafe { primitives::uninit_vec::<[u64; STATE_LANES]>(1 << SUBTREE_LOG) },
            || (),
            |buf, _, k| {
                for t in (top..=log_blocks).rev() {
                    let w = 1usize << (t - top);
                    let lo = (1usize << t) + k * w;
                    let outs = &mut buf[..w];
                    for (j, x) in (lo..).zip(outs.iter_mut()) {
                        *x = if t == log_blocks {
                            item_lanes(&blocks[j - n])
                        } else {
                            // SAFETY: children `2j, 2j+1` were computed by this task at level `t + 1`.
                            let (l, r) = unsafe { (&*dp.add(2 * j), &*dp.add(2 * j + 1)) };
                            node_lanes(l, r)
                        };
                    }
                    primitives::hash::keccak_f_many(outs);
                    // SAFETY: rows `lo..lo+w` belong exclusively to task `k`.
                    let ds = unsafe { dp.slice(lo, w) };
                    for (d, o) in ds.iter_mut().zip(outs.iter()) {
                        *d = lanes4(o);
                    }
                }
            },
            |_, _| (),
        );
        for j in (1..1usize << top).rev() {
            let inp = node_lanes(&digests[2 * j], &digests[2 * j + 1]);
            digests[j] = lanes4(&permuted(&inp));
        }
        let inp0 = node_lanes(&[0; 4], &digests[1]);
        digests[0] = lanes4(&permuted(&inp0));
        Self { log_blocks, blocks, inputs: Vec::new(), digests, outputs: Vec::new(), forged: Vec::new() }
    }

    /// Reconstruct row `row`'s 25 output lanes from the blocked lane-major `outputs` buffer.
    pub fn output_row(&self, row: usize) -> [u64; STATE_LANES] {
        let (b, r0) = (row >> 10, row & 1023);
        std::array::from_fn(|l| self.outputs[((b * STATE_LANES + l) << 10) + r0].0)
    }

    /// Dev (TOY2's A1): parent row `row ≥ 1` commits a wrong word in slot `m < 8` and is hashed from it, and so is
    /// every row above it; `h` becomes the forged root. Only the wiring (W) at that slot is broken.
    pub fn forge(&mut self, row: usize, m: usize, xor: u64) {
        assert!(row >= 1 && row < 1 << self.log_blocks && m < 8);
        self.forged.push((row, m, xor));
        let mut k = row;
        while k >= 1 {
            let w: [u64; 8] = std::array::from_fn(|j| self.raw(k, j));
            self.inputs[k] = node_lanes(&[w[0], w[1], w[2], w[3]], &[w[4], w[5], w[6], w[7]]);
            let out = permuted(&self.inputs[k]);
            let (b, r0) = (k >> 10, k & 1023);
            for l in 0..STATE_LANES {
                self.outputs[((b * STATE_LANES + l) << 10) + r0] = F64(out[l]);
            }
            self.digests[k] = digest_of(&self.inputs[k]);
            k /= 2;
        }
        self.inputs[0] = node_lanes(&[0; 4], &self.digests[1]);
        let out0 = permuted(&self.inputs[0]);
        for l in 0..STATE_LANES {
            self.outputs[l << 10] = F64(out0[l]);
        }
        self.digests[0] = digest_of(&self.inputs[0]);
    }

    pub fn rows(&self) -> usize {
        2 << self.log_blocks
    }

    /// `OutputClaim::of_inputs(self.shape(), &self.inputs, instance)` without permuting again (R6): every row is
    /// an instance, so there is no padding one, and the sums are the same field elements. Per block of `2^10` rows,
    /// each lane's words go through leanVM's MLE kernel (`packed_eq` of the low 10 variables, `dot_base`), scaled
    /// by `eq` of the high ones. When `lanes0_3` is `Some`, lanes 0–3 are filled from it instead of recomputed.
    pub fn output_claim_with_low(&self, instance: Vec<F128>, lanes0_3: Option<[F128; 4]>) -> OutputClaim {
        const LOW: usize = 10;
        assert_eq!(instance.len(), self.shape().n_log());
        assert!(instance.len() >= LOW);
        let low = packed_eq(&instance[..LOW]);
        let high = eq_table(&instance[LOW..]);
        let start_lane = if lanes0_3.is_some() { 4 } else { 0 };
        let mut lanes = parallel::map_reduce(
            self.rows() >> LOW,
            || [F128::ZERO; STATE_LANES],
            |b| {
                let hb = high[b];
                let mut acc = [F128::ZERO; STATE_LANES];
                let base = (b * STATE_LANES) << LOW;
                let mut l = start_lane;
                let hbv = F128x8::splat(hb);
                while l + 8 <= STATE_LANES {
                    let ds = dot_base8(
                        &low,
                        std::array::from_fn(|j| &self.outputs[base + ((l + j) << LOW)..][..1 << LOW]),
                    );
                    let vals = (hbv * F128x8::from_array(&ds.map(F128Unreduced::reduce))).to_array();
                    acc[l..l + 8].copy_from_slice(&vals);
                    l += 8;
                }
                while l + 4 <= STATE_LANES {
                    let ds = dot_base4(
                        &low,
                        [
                            &self.outputs[base + (l << LOW)..][..1 << LOW],
                            &self.outputs[base + ((l + 1) << LOW)..][..1 << LOW],
                            &self.outputs[base + ((l + 2) << LOW)..][..1 << LOW],
                            &self.outputs[base + ((l + 3) << LOW)..][..1 << LOW],
                        ],
                    );
                    for j in 0..4 {
                        acc[l + j] = hb * ds[j].reduce();
                    }
                    l += 4;
                }
                while l < STATE_LANES {
                    let col = &self.outputs[base + (l << LOW)..][..1 << LOW];
                    acc[l] = hb * dot_base(&low, col).reduce();
                    l += 1;
                }
                acc
            },
            |mut a, b| {
                for (a, b) in a.iter_mut().zip(b) {
                    *a += b;
                }
                a
            },
        );
        if let Some(d) = lanes0_3 {
            lanes[..4].copy_from_slice(&d);
        }
        OutputClaim { instance, lanes }
    }

    pub fn output_claim(&self, instance: Vec<F128>) -> OutputClaim {
        self.output_claim_with_low(instance, None)
    }

    /// The batch's [`Shape`]: `2N` permutations, depth 24 (Strike 2B zero-midstate `every`) or 12.
    pub fn shape(&self) -> Shape {
        Shape::new(self.rows(), TREE_DEPTH)
    }

    /// `h = D(1)`, as 32 bytes (`dataRoot` of the blocks).
    pub fn root(&self) -> [u8; 32] {
        let mut h = [0u8; 32];
        for (m, w) in self.digests[1].iter().enumerate() {
            h[8 * m..8 * m + 8].copy_from_slice(&w.to_le_bytes());
        }
        h
    }

    /// Raw word `m < 8` of a row's slots 0–7 (FORMAT6 §2.1's honest values).
    pub fn raw(&self, row: usize, m: usize) -> u64 {
        let n = 1usize << self.log_blocks;
        let forged = self.forged.iter().filter(|f| (f.0, f.1) == (row, m)).fold(0, |a, f| a ^ f.2);
        forged ^ match (row < n, m < 4) {
            (true, true) if row == 0 => 0,
            (true, true) => self.digests[2 * row][m],
            (true, false) => self.digests[2 * row + 1][m - 4],
            (false, true) => self.blocks[row - n][m],
            (false, false) => 0,
        }
    }

    /// The witness and the committed stack (`2^(k+1+6)` words, slot `s` of row `r` at `s·2N + r`).
    pub fn witness(&self) -> (Witness, Vec<F64>) {
        let shape = self.shape();
        let n = shape.n();
        assert_eq!(n, self.rows());
        // `no-zero`: not zeroed first. Every word is written below before anything reads it: the witness writes
        // slots 8–32 (it only stores into them), slots 33–63 are zeroed, and the raw words fill slots 0–7. (Checked: a stack filled with a nonzero pattern
        // here gives the same proofs.)
        // SAFETY: `F64` is plain; every element is written before it is read (above).
        let mut stack: Vec<F64> = unsafe { primitives::uninit_vec(SLOTS * n) };
        #[cfg(any(feature = "every", feature = "p17"))]
        let witness = {
            assert_eq!(shape.slots(), STATE_LANES);
            let w = Witness::generate_placed(shape, &self.inputs, &mut stack, STATE_LANES, 0);
            parallel::chunks_mut(&mut stack[RAW_SLOTS * n..], 1 << 15, |_, c| zero_f64_inline(c));
            w
        };
        #[cfg(not(any(feature = "every", feature = "p17")))]
        let witness = {
            assert_eq!(shape.slots(), 2 * STATE_LANES);
            let w = Witness::generate_placed(shape, &self.inputs, &mut stack, STATE_LANES, MID);
            if IN_BASE > 0 {
                parallel::chunks_mut(&mut stack[..IN_BASE * n], 1 << 15, |_, c| zero_f64_inline(c));
            }
            parallel::chunks_mut(&mut stack[(MID + STATE_LANES) * n..], 1 << 15, |_, c| zero_f64_inline(c));
            w
        };
        let raw = &mut stack[IN_BASE * n..(IN_BASE + RAW_SLOTS) * n];
        parallel::chunks_mut(raw, n, |m, col| {
            if !self.forged.is_empty() {
                for (row, w) in col.iter_mut().enumerate() {
                    *w = F64(self.raw(row, m));
                }
                return;
            }
            // R6: `raw` without the forgery lookup, a column at a time (the same words).
            let (parents, leaves) = col.split_at_mut(n / 2);
            for (row, w) in parents.iter_mut().enumerate() {
                *w = F64(if m < 4 { if row == 0 { 0 } else { self.digests[2 * row][m] } } else { self.digests[2 * row + 1][m - 4] });
            }
            for (block, w) in self.blocks.iter().zip(leaves) {
                *w = F64(if m < 4 { block[m] } else { 0 });
            }
        });
        (witness, stack)
    }

    /// Generate the GKR witness, `stack`, and blocked lane-major `self.outputs` in one pass from `self.blocks`
    /// and `self.digests`, synthesizing each 512-row block's Keccak inputs in L1 cache (eliminating the 52 MiB
    /// `self.inputs` buffer) and zeroing only `slots 33..zero_slots_end` (`46` for P17S, skipping 36 MiB of
    /// never-read slots `46..64`).
    pub fn witness_with_outputs(&mut self, zero_slots_end: usize) -> (Witness, Vec<F64>) {
        let shape = self.shape();
        let n = shape.n();
        let half = n / 2;
        assert_eq!(n, self.rows());
        assert!(self.forged.is_empty(), "witness_with_outputs assumes unforged tree");
        #[cfg(not(any(feature = "every", feature = "p17")))]
        let zero_end = zero_slots_end.clamp(MID + STATE_LANES, SLOTS);
        #[cfg(any(feature = "every", feature = "p17"))]
        let zero_end = zero_slots_end.clamp(RAW_SLOTS, SLOTS);
        let written = n / crate::witness::BLOCK;
        let derived = crate::witness::derive_odd_enabled();
        let mut extent = if derived {
            crate::witness::Extent::new_packed_pub(0, written)
        } else {
            crate::witness::Extent::new_rounds24(0, written)
        };
        let slots: Vec<crate::witness::Slot> = (0..written).map(|g| extent.slot(g)).collect();
        // SAFETY: `F64` is plain; every live slot `0..zero_end` and every entry of `outputs` is written below.
        let mut stack: Vec<F64> = unsafe { primitives::uninit_vec(SLOTS * n) };
        let mut outputs: Vec<F64> = unsafe { primitives::uninit_vec(STATE_LANES * n) };
        #[cfg(not(any(feature = "every", feature = "p17")))]
        let sp = parallel::SendPtr(stack.as_mut_ptr().cast::<u64>());
        let op = parallel::SendPtr(outputs.as_mut_ptr().cast::<u64>());
        let blocks = &self.blocks;
        let digests = &self.digests;

        parallel::map_reduce_with_state(
            written,
            || vec![[0u64; STATE_LANES]; crate::witness::BLOCK],
            || (),
            |ins_buf, _, g| {
                let row_base = g << 9;
                if row_base >= half {
                    let leaf_base = row_base - half;
                    for i in 0..512 {
                        ins_buf[i] = item_lanes(&blocks[leaf_base + i]);
                    }
                } else {
                    for i in 0..512 {
                        let row = row_base + i;
                        ins_buf[i] = if row == 0 {
                            node_lanes(&[0; 4], &digests[1])
                        } else {
                            node_lanes(&digests[2 * row], &digests[2 * row + 1])
                        };
                    }
                }
                let stream = primitives::stream::Stream::new();
                // SAFETY: block `g` owns `slots[g]`, its slice of `stack`, and `outputs` rows `row_base..+512`.
                unsafe {
                    crate::witness::block_from_with_output(
                        TREE_DEPTH,
                        ins_buf,
                        Some(slots[g]),
                        !derived,
                        |slot_idx, w, words64| {
                            #[cfg(not(any(feature = "every", feature = "p17")))]
                            if slot_idx >= STATE_LANES {
                                let lane = slot_idx - STATE_LANES;
                                stream.copy_uninit(
                                    sp.add((MID + lane) * n + row_base + (w << 6)),
                                    words64,
                                );
                            }
                            #[cfg(any(feature = "every", feature = "p17"))]
                            let _ = (slot_idx, w, words64);
                        },
                        |lane, w, words64| {
                            let r_abs = row_base + (w << 6);
                            let b = r_abs >> 10;
                            let r0 = r_abs & 1023;
                            let out_dst = op.add(((b * STATE_LANES + lane) << 10) + r0);
                            stream.copy_uninit(out_dst, words64);
                        },
                    );
                }
            },
            |_, _| (),
        );

        #[cfg(any(feature = "every", feature = "p17"))]
        {
            if zero_end > RAW_SLOTS {
                parallel::chunks_mut(&mut stack[RAW_SLOTS * n..zero_end * n], 1 << 15, |_, c| zero_f64_inline(c));
            }
        }
        #[cfg(not(any(feature = "every", feature = "p17")))]
        {
            if zero_end > MID + STATE_LANES {
                parallel::chunks_mut(&mut stack[(MID + STATE_LANES) * n..zero_end * n], 1 << 15, |_, c| zero_f64_inline(c));
            }
        }
        let raw = &mut stack[IN_BASE * n..(IN_BASE + RAW_SLOTS) * n];
        parallel::chunks_mut(raw, n, |m, col| {
            let (parents, leaves) = col.split_at_mut(half);
            for (row, w) in parents.iter_mut().enumerate() {
                *w = F64(if m < 4 { if row == 0 { 0 } else { digests[2 * row][m] } } else { digests[2 * row + 1][m - 4] });
            }
            for (block, w) in blocks.iter().zip(leaves) {
                *w = F64(if m < 4 { block[m] } else { 0 });
            }
        });

        self.outputs = outputs;
        // SAFETY: all `written` blocks of `extent` were populated just above.
        let witness = unsafe { Witness::from_tree_extent(shape, extent, written, derived) };
        (witness, stack)
    }

    /// Deferred tree witness writing tree slots directly into `stack_lo`:
    /// - Strike 2B (`every`): writes the 8 raw columns (`8 * n = 2^21` words = 16 half-slots) into `stack_lo`
    ///   and returns a [`crate::witness::TreeFill`] handle that computes ALL 24 Keccak rounds concurrently with
    ///   `commit0` directly from `stack_lo` (zero midstate buffer, zero pre-commit Keccak wait).
    /// - Legacy (`not(every)`): writes raw + midstate (`33 * n` words) with rounds `1..=12` up front and
    ///   rounds `13..=24` deferred in `TreeFill`.
    ///
    /// # Safety
    /// On AVX-512 (`!derived`), the returned [`crate::witness::TreeFill`] retains a read-only raw pointer into
    /// `stack_lo`. The caller must keep `stack_lo`'s backing allocation pinned at the same address without
    /// mutating it, and complete `TreeFill::claim_all()` (joining any background thread running it) before
    /// dropping the backing buffer or calling `prove_tree_live`.
    pub unsafe fn witness_deferred_into(&self, stack_lo: &mut [F64]) -> (Witness, crate::witness::TreeFill) {
        let shape = self.shape();
        let n = shape.n();
        let half = n / 2;
        assert_eq!(n, self.rows());
        assert!(self.forged.is_empty(), "witness_deferred assumes unforged tree");
        #[cfg(any(feature = "every", feature = "p17"))]
        assert!(stack_lo.len() >= RAW_SLOTS * n, "stack_lo must hold 8 raw tree columns (16 half-slots)");
        #[cfg(not(any(feature = "every", feature = "p17")))]
        assert!(stack_lo.len() >= (RAW_SLOTS + STATE_LANES) * n, "stack_lo must hold 33 tree slots");
        let written = n / crate::witness::BLOCK;
        let derived = crate::witness::derive_odd_enabled();
        let mut extent = if derived {
            crate::witness::Extent::new_packed_pub(0, written)
        } else {
            crate::witness::Extent::new_rounds24(0, written)
        };
        let slots: Vec<crate::witness::Slot> = (0..written).map(|g| extent.slot(g)).collect();
        let sp = parallel::SendPtr(stack_lo.as_mut_ptr().cast::<u64>());
        let blocks = &self.blocks;
        let digests = &self.digests;

        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
        if !derived {
            parallel::for_each(written, |g| {
                let lo = g * crate::witness::BLOCK;
                let leaf = lo >= half;
                let mut raw = [[0u64; crate::witness::BLOCK]; RAW_SLOTS];
                for (c, col) in raw.iter_mut().enumerate() {
                    if leaf {
                        if c < 4 {
                            for (v, x) in col.iter_mut().zip(&blocks[lo - half..]) {
                                *v = x[c];
                            }
                        }
                    } else {
                        let right = c / 4;
                        for (j, dst) in col.iter_mut().enumerate() {
                            let row = lo + j;
                            if row != 0 || right != 0 {
                                *dst = digests[2 * row + right][c % 4];
                            }
                        }
                    }
                }
                let stream = primitives::stream::Stream::new();
                // SAFETY: disjoint tile per task, full writes to all raw (and, when !every, midpoint) columns.
                unsafe {
                    for (c, col) in raw.iter().enumerate() {
                        stream.copy_uninit(sp.add(c * n + lo), col);
                    }
                    #[cfg(not(any(feature = "every", feature = "p17")))]
                    crate::witness::tree_prefix(
                        raw[..if leaf { 4 } else { 8 }].as_flattened(),
                        slots[g],
                        |lane, w, col| {
                            stream.copy_uninit(sp.add((RAW_SLOTS + lane) * n + lo + w * 64), col);
                        },
                    );
                }
            });
        }
        if derived || !cfg!(all(target_arch = "x86_64", target_feature = "avx512f")) {
            parallel::map_reduce_with_state(
                written,
                || vec![[0u64; STATE_LANES]; crate::witness::BLOCK],
                || (),
                |ins_buf, _, g| {
                    let row_base = g << 9;
                    if row_base >= half {
                        let leaf_base = row_base - half;
                        for i in 0..512 {
                            ins_buf[i] = item_lanes(&blocks[leaf_base + i]);
                        }
                    } else {
                        for i in 0..512 {
                            let row = row_base + i;
                            ins_buf[i] = if row == 0 {
                                node_lanes(&[0; 4], &digests[1])
                            } else {
                                node_lanes(&digests[2 * row], &digests[2 * row + 1])
                            };
                        }
                    }
                    #[cfg(not(any(feature = "every", feature = "p17")))]
                    let stream = primitives::stream::Stream::new();
                    // SAFETY: non-AVX-512 or `derived` fallback runs all 24 rounds up front.
                    unsafe {
                        crate::witness::block_from_with_output(
                            TREE_DEPTH,
                            ins_buf,
                            Some(slots[g]),
                            !derived,
                            |slot_idx, w, words64| {
                                #[cfg(not(any(feature = "every", feature = "p17")))]
                                if slot_idx >= STATE_LANES {
                                    let lane = slot_idx - STATE_LANES;
                                    stream.copy_uninit(
                                        sp.add((RAW_SLOTS + lane) * n + row_base + (w << 6)),
                                        words64,
                                    );
                                }
                                #[cfg(any(feature = "every", feature = "p17"))]
                                let _ = (slot_idx, w, words64);
                            },
                            |_, _, _| {},
                        );
                    }
                },
                |_, _| (),
            );

            let raw = &mut stack_lo[..RAW_SLOTS * n];
            parallel::chunks_mut(raw, n, |m, col| {
                let (parents, leaves) = col.split_at_mut(half);
                for (row, w) in parents.iter_mut().enumerate() {
                    *w = F64(if m < 4 { if row == 0 { 0 } else { digests[2 * row][m] } } else { digests[2 * row + 1][m - 4] });
                }
                for (block, w) in blocks.iter().zip(leaves) {
                    *w = F64(if m < 4 { block[m] } else { 0 });
                }
            });
        }

        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
        let fill = if !derived {
            // SAFETY: caller upholds pinning and completion invariants documented on `witness_deferred_into`.
            #[cfg(any(feature = "every", feature = "p17"))]
            {
                crate::witness::TreeFill::new_from_raw(slots, stack_lo.as_ptr().cast::<u64>(), n)
            }
            #[cfg(not(any(feature = "every", feature = "p17")))]
            {
                crate::witness::TreeFill::new(slots, unsafe { stack_lo.as_ptr().add(RAW_SLOTS * n).cast::<u64>() }, n)
            }
        } else {
            crate::witness::TreeFill::empty()
        };
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
        let fill = crate::witness::TreeFill::empty();

        // SAFETY: `TreeFill::claim_all()` populates any deferred rounds before `prove_tree`.
        let witness = unsafe { Witness::from_tree_extent(shape, extent, written, derived) };
        (witness, fill)
    }

    /// Deferred tree witness allocating a fresh stack and returning a [`crate::witness::TreeFill`] handle.
    pub fn witness_deferred(&self, zero_slots_end: usize) -> (Witness, Vec<F64>, crate::witness::TreeFill) {
        let n = self.shape().n();
        let mut stack: Vec<F64> = unsafe { primitives::uninit_vec(SLOTS * n) };
        #[cfg(any(feature = "every", feature = "p17"))]
        {
            let zero_end = zero_slots_end.clamp(RAW_SLOTS, SLOTS);
            let (witness, fill) = unsafe { self.witness_deferred_into(&mut stack[..RAW_SLOTS * n]) };
            if zero_end > RAW_SLOTS {
                parallel::chunks_mut(&mut stack[RAW_SLOTS * n..zero_end * n], 1 << 15, |_, c| zero_f64_inline(c));
            }
            (witness, stack, fill)
        }
        #[cfg(not(any(feature = "every", feature = "p17")))]
        {
            let zero_end = zero_slots_end.clamp(MID + STATE_LANES, SLOTS);
            let (witness, fill) = unsafe { self.witness_deferred_into(&mut stack[IN_BASE * n..(MID + STATE_LANES) * n]) };
            if zero_end > MID + STATE_LANES {
                parallel::chunks_mut(&mut stack[(MID + STATE_LANES) * n..zero_end * n], 1 << 15, |_, c| zero_f64_inline(c));
            }
            (witness, stack, fill)
        }
    }
}

/// What §6.2 leaves for the stacked opening (FORMAT6 §6.5 claims 1–14; 1–13 for zero-midstate Strike 2B).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TreeOpenings {
    pub delta: [u64; 4],
    pub rho: Vec<F128>,
    /// `D⁰_m`, `D¹_m`.
    pub d: [[F128; 4]; 2],
    /// The middle opening: `Some(q̃((u, ρ), ϱ) = c_out)` for `D = 12, S = 2`, `None` for Strike 2B zero-midstate `D = 24, S = 1`.
    pub outputs: Option<WordOpening>,
    /// The input opening: the 64 slices at the stack point (`22` coords for Strike 2B, `24`/`25` otherwise).
    pub inputs: Opening,
    /// Unweighted MLEs of each live stack lane at the middle opening's row point (empty under Strike 2B).
    pub middle_lanes: Vec<F128>,
    /// Unweighted MLEs of each live WHIR lane's 64 bits at the input opening's row point (`32` half-slots under Strike 2B).
    pub input_lanes: Vec<[F128; 64]>,
    /// First-round X projections, one per even WHIR lane (`16` pairs under Strike 2B).
    pub shifted: Vec<[F64; 128]>,
}

impl TreeOpenings {
    /// The stack points (row variables then slot variables) and values of the 8 wiring and 4 root claims, in §6.5's
    /// order: `q̃((ρ,0), slot m) = D⁰_m + eq(ρ,0)·δ_m`, `q̃((ρ,0), slot 4+m) = D¹_m`, `q(row 0, slot 4+m) = h_m`.
    /// Under Strike 2B `every` (`M = 22`), slots `0..7` carry `3` bits followed by `0` (lower half `[0, 2^21)`).
    pub fn wiring_claims(&self, h: &[u64; 4]) -> Vec<(Vec<F128>, F128)> {
        let eq0: F128 = self.rho.iter().map(|&r| F128::ONE + r).product();
        #[cfg(any(feature = "every", feature = "p17"))]
        let slot = |s: usize| {
            (0..3)
                .map(|b| F128::new((s >> b & 1) as u64, 0))
                .chain(std::iter::once(F128::ZERO))
                .collect::<Vec<_>>()
        };
        #[cfg(not(any(feature = "every", feature = "p17")))]
        let slot = |s: usize| (0..6).map(|b| F128::new((s >> b & 1) as u64, 0)).collect::<Vec<_>>();
        let row = [&self.rho[..], &[F128::ZERO]].concat();
        let zero_row = vec![F128::ZERO; row.len()];
        let mut v = Vec::new();
        for m in 0..4 {
            v.push(([&row[..], &slot(IN_BASE + m)].concat(), self.d[0][m] + eq0 * F128::new(self.delta[m], 0)));
        }
        for m in 0..4 {
            v.push(([&row[..], &slot(IN_BASE + 4 + m)].concat(), self.d[1][m]));
        }
        for (m, &w) in h.iter().enumerate() {
            v.push(([&zero_row[..], &slot(IN_BASE + 4 + m)].concat(), F128::new(w, 0)));
        }
        v
    }
}

/// A dev tamper (R2's tests): one prover message of §6.2 off by one bit, the prover going on with it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tamper {
    None,
    /// `δ₀`.
    Delta,
    /// `D⁰₀`.
    D0,
    /// `o₇`.
    O7,
    /// `c_st`.
    Cst,
    /// `c_out`.
    Cout,
    /// `s₅`.
    Slice5,
}

fn flip(x: F128, on: bool) -> F128 {
    if on { x + F128::ONE } else { x }
}

/// §6.2, on a v6 transcript right after §6.1 (`y₀` pending): rows 1–10.
pub fn prove_tree(ps: &mut ProverState, tree: &Tree, witness: &Witness, stack: &[F64]) -> TreeOpenings {
    let default_live = if cfg!(any(feature = "every", feature = "p17")) { 2 * SLOTS } else { SLOTS };
    prove_tree_live(ps, tree, witness, stack, default_live)
}

/// [`prove_tree`] when only the first `live_slots` WHIR lanes of `stack` can be non-zero
/// (`32` half-slots of `2^17` words under Strike 2B `every`; `<= 64` slots of `2^18` words otherwise).
pub fn prove_tree_live(
    ps: &mut ProverState,
    tree: &Tree,
    witness: &Witness,
    stack: &[F64],
    live_slots: usize,
) -> TreeOpenings {
    prove_tree_with_live::<false>(ps, tree, witness, stack, Tamper::None, live_slots)
}

/// The ordinary prover has already written parent rows to the first eight raw stack columns.
pub fn prove_tree_raw(ps: &mut ProverState, tree: &Tree, witness: &Witness, stack: &[F64], live_slots: usize) -> TreeOpenings {
    assert!(tree.forged.is_empty());
    prove_tree_with_live::<true>(ps, tree, witness, stack, Tamper::None, live_slots)
}

/// [`prove_tree`] with a [`Tamper`].
pub fn prove_tree_with(ps: &mut ProverState, tree: &Tree, witness: &Witness, stack: &[F64], tamper: Tamper) -> TreeOpenings {
    let default_live = if cfg!(any(feature = "every", feature = "p17")) { 2 * SLOTS } else { SLOTS };
    prove_tree_with_live::<false>(ps, tree, witness, stack, tamper, default_live)
}

fn prove_tree_with_live<const RAW: bool>(
    ps: &mut ProverState,
    tree: &Tree,
    witness: &Witness,
    stack: &[F64],
    tamper: Tamper,
    live_slots: usize,
) -> TreeOpenings {
    let shape = witness.shape;
    let n = shape.n();
    let half = n / 2;
    assert_eq!((shape.depth(), n, stack.len()), (TREE_DEPTH, tree.rows(), SLOTS * n));
    // 1. δ = D(0) (row 0's slots 0–3 are zero), four K words.
    let mut delta = tree.digests[0];
    delta[0] ^= u64::from(tamper == Tamper::Delta);
    ps.chain().expect("§6.2 runs on the v6 transcript").absorb_k(&delta);
    // 2. ρ ∈ E^(k): G(5), D(k−1).
    ps.grind(GRIND_RHO);
    let rho = ps.sample_vec(shape.n_log() - 1);
    // 3. D^b_m = Σ_j eq(ρ, j)·D_m(b + 2j) via packed_eq + dot_base (8-way AVX-512 VPCLMULQDQ).
    const D_LOW: usize = 10;
    let low_d = packed_eq(&rho[..D_LOW]);
    let high_d = eq_table(&rho[D_LOW..]);
    let mut sums = parallel::map_reduce_with_state(
        half >> D_LOW,
        || if RAW { Vec::new() } else { vec![F64(0); 8 << D_LOW] },
        || [F128::ZERO; 8],
        |cols, acc, blk| {
            let width = 1 << D_LOW;
            let columns = if RAW {
                std::array::from_fn(|m| &stack[m * n + blk * width..][..width])
            } else {
                let base = blk << (D_LOW + 1);
                for r in 0..(1 << D_LOW) {
                    let d0 = tree.digests[base + 2 * r];
                    let d1 = tree.digests[base + 2 * r + 1];
                    for m in 0..4 {
                        cols[(m << D_LOW) + r] = F64(d0[m]);
                        cols[((4 + m) << D_LOW) + r] = F64(d1[m]);
                    }
                }
                std::array::from_fn(|m| &cols[m * width..][..width])
            };
            let hb = high_d[blk];
            let d8 = dot_base8(&low_d, columns);
            let vals = (F128x8::splat(hb) * F128x8::from_array(&d8.map(F128Unreduced::reduce))).to_array();
            for j in 0..8 {
                acc[j] += vals[j];
            }
        },
        |mut a, b| {
            for (a, b) in a.iter_mut().zip(b) {
                *a += b;
            }
            a
        },
    );
    if RAW {
        // The raw left child of row zero is four zero words. The evaluated table uses D(0).
        let at_zero = rho.iter().fold(F128::ONE, |value, &x| value * (F128::ONE + x));
        for (sum, word) in sums[..4].iter_mut().zip(tree.digests[0]) {
            *sum += at_zero.mul_base(F64(word));
        }
    }
    let mut d: [[F128; 4]; 2] = std::array::from_fn(|b| std::array::from_fn(|m| sums[4 * b + m]));
    let honest_d = d;
    d[0][0] = flip(d[0][0], tamper == Tamper::D0);
    ps.add_scalars(&d[0]);
    ps.add_scalars(&d[1]);
    // 4. u: G(1).
    ps.grind(GRIND_U);
    let u = ps.sample();
    let instance = [&[u][..], &rho].concat();
    // 5. o₄ … o₂₄ (o₀ … o₃ are V's own, from D⁰, D¹).
    // leanVM's `OutputClaim::of_inputs` (every row written: no padding instance), on the outputs `Tree::new` kept.
    let low4: [F128; 4] = std::array::from_fn(|m| (F128::ONE + u) * honest_d[0][m] + u * honest_d[1][m]);
    // R13. The five-draw lane test uses only the digest coordinates.
    // Fill the unused 21 transcript words canonically. All rounds are retained.
    #[cfg(all(feature = "p17", not(feature = "every")))]
    let mut output = OutputClaim {
        instance,
        lanes: std::array::from_fn(|i| low4.get(i).copied().unwrap_or(F128::ZERO)),
    };
    #[cfg(not(all(feature = "p17", not(feature = "every"))))]
    let mut output = tree.output_claim_with_low(instance.clone(), Some(low4));
    output.lanes[7] = flip(output.lanes[7], tamper == Tamper::O7);
    ps.add_scalars(&output.lanes[4..]);
    // 6–10. leanVM's reduction with the tree's ends.
    let (outputs, inputs, middle_lanes, input_lanes, shifted) = reduce(ps, witness, stack, &output, tamper, live_slots, tree.forged.is_empty());
    TreeOpenings { delta, rho, d, outputs, inputs, middle_lanes, input_lanes, shifted }
}

/// Rows 6–10: Keccak reduction with the tree's input opening.
/// - Strike 2B-RMFE (`every`): zero-midstate `16:1` packed RMFE (`D = 24, S = 1`, `Shape.tape`, `G(3) D(4)` -> `r_lane`,
///   NO `c_st`/`outR`/`c_out`, `24` packed RMFE layers × (`E(47), G(6)` + `14` eq + `11` pos rounds), `8` plain input
///   rounds on half-slots `0..15`, `E(64)`, 32-half-slot WHIR reuse).
/// - Legacy (`not(every)`): `D = 12, S = 2` packed RMFE with committed middle state at slots `MID..MID+25`.
#[cfg(any(feature = "every", feature = "p17"))]
fn reduce(
    ps: &mut ProverState,
    witness: &Witness,
    stack: &[F64],
    output: &OutputClaim,
    tamper: Tamper,
    live_slots: usize,
    unforged: bool,
) -> (Option<WordOpening>, Opening, Vec<F128>, Vec<[F128; 64]>, Vec<[F64; 128]>) {
    let shape = witness.shape;
    let n = shape.n();
    let half = n / 2;
    assert_eq!(shape.segments(), 1, "Strike 2B-RMFE tree is single-segment D = 24, S = 1");
    assert!(live_slots <= 2 * SLOTS);
    // Start group: G(3), D(4) -> 5-coord r_lane (`Lvm6KProg.kHead6`).
    let g_seg = fiat_shamir::grinding_bits(LANE_BITS as u128);
    debug_assert_eq!(g_seg, 3);
    ps.grind(g_seg);
    let r_lane = ps.sample_vec(LANE_BITS);
    #[cfg(all(feature = "p17", not(feature = "every")))]
    let r_lane = {
        let mut r = r_lane;
        r[2..].fill(F128::ZERO);
        r
    };
    // `firstClaimT`: mu = eq(inst[..4]), point = inst[4..], weights = firstWeights(r_lane),
    // value = dot(eq(r_lane)[..25], output.lanes).
    let mut claim = crate::first(shape, output, Vec::new(), &r_lane);
    let mut scratch = crate::prover::Scratch::new(shape);
    for step in 0..shape.depth() {
        // Vacuous rounds: layer 0's position rounds from 8 on (lane bits 2-4) are vacuous: the first claim sits at
        // `(r0, r1, 0, 0, 0)`, so its weights vanish on every position of lanes >= 4.
        #[cfg(all(feature = "p17", not(feature = "every")))]
        let vacuous_from = if step == 0 { crate::prover::NARROW_VACUOUS_FROM } else { verifier::keccak::LOCAL_BITS };
        #[cfg(not(all(feature = "p17", not(feature = "every"))))]
        let vacuous_from = verifier::keccak::LOCAL_BITS;
        claim = crate::prover::prove_layer_vac(ps, witness, &mut scratch, step, &claim, vacuous_from);
    }
    drop(scratch);

    // Build zero-chunk map over `live_slots` half-slots of `half = 2^17` words (no stack MLE pass needed!).
    let chunks_per_half = half >> ZCHUNK_LOG;
    let zero_half: Vec<bool> = parallel::map_collect(live_slots, |h| {
        if h < 16 {
            // Even half-slots `0,2,..,14` (parents `o = 0..7`) and odd `1,3,5,7` (leaves `o = 0..3`) are dense;
            // odd half-slots `9,11,13,15` (leaves `o = 4..7`) are identically zero on unforged trees.
            if unforged && (h & 1 == 1) && h >= 9 {
                vec![true; chunks_per_half]
            } else if unforged {
                vec![false; chunks_per_half]
            } else {
                stack[h * half..(h + 1) * half]
                    .chunks_exact(1 << ZCHUNK_LOG)
                    .map(is_all_zero_f64)
                    .collect()
            }
        } else {
            stack[h * half..(h + 1) * half]
                .chunks_exact(1 << ZCHUNK_LOG)
                .map(is_all_zero_f64)
                .collect()
        }
    })
    .concat();

    // Row 10: Zero-midstate `16:1` RMFE tree input opening (`8` plain rounds = 4 low row bits + top bit + 3 slot bits,
    // `E(64)`, `Lvm6KProg.treeEnd6`).
    let (inputs, input_lanes, shifted) =
        open_inputs_tape_nomid(ps, shape, stack, &zero_half, live_slots, &claim, tamper);
    (None, inputs, Vec::new(), input_lanes, shifted)
}

#[cfg(not(any(feature = "every", feature = "p17")))]
fn reduce(
    ps: &mut ProverState,
    witness: &Witness,
    stack: &[F64],
    output: &OutputClaim,
    tamper: Tamper,
    live_slots: usize,
    unforged: bool,
) -> (Option<WordOpening>, Opening, Vec<F128>, Vec<[F128; 64]>, Vec<[F64; 128]>) {
    let shape = witness.shape;
    let n = shape.n();
    assert!(live_slots <= SLOTS);
    ps.grind(fiat_shamir::grinding_bits((shape.seg_log() + LANE_BITS) as u128));
    let (segment, r_lane) = (ps.sample_vec(shape.seg_log()), ps.sample_vec(LANE_BITS));
    let instance = &output.instance;
    // lvm6 `zero-map`: evaluate only `0..live_slots` (slots `live_slots..64` are identically zero);
    // skip the redundant zero-chunk pre-scan on dense tree slots `IN_BASE..MID+25` (and leaf half of right child when unforged).
    let low_slot = packed_eq(&instance[..10]);
    let high_slot = eq_table(&instance[10..]);
    let chunks_per_slot = n >> ZCHUNK_LOG;
    let (live_words, live_zero): (Vec<F128>, Vec<Vec<bool>>) = parallel::map_collect(live_slots, |slot| {
        let col = &stack[slot * n..][..n];
        if (IN_BASE..MID + STATE_LANES).contains(&slot) {
            if unforged && (IN_BASE + 4..IN_BASE + 8).contains(&slot) {
                let w = mle_eval_half_zero(col, &low_slot, &high_slot);
                let mut z = vec![false; chunks_per_slot];
                z[chunks_per_slot / 2..].fill(true);
                (w, z)
            } else {
                (mle_eval_dense(col, &low_slot, &high_slot), vec![false; chunks_per_slot])
            }
        } else {
            mle_eval_zero_map(col, &low_slot, &high_slot)
        }
    })
    .into_iter()
    .unzip();
    let mut words = vec![F128::ZERO; SLOTS];
    words[..live_slots].copy_from_slice(&live_words);
    let zero: Vec<bool> = live_zero.concat();

    let mut first = crate::first(shape, output, segment, &r_lane);
    let word_weights = mid_word_weights(shape, &first);
    let committed_value = flip(dot(&words, &word_weights), tamper == Tamper::Cst);
    ps.add_scalar(committed_value);
    first.value += committed_value;

    let mut claim = first.clone();
    let mut scratch = crate::prover::Scratch::new(shape);
    for step in 0..shape.depth() {
        claim = crate::prover::prove_layer(ps, witness, &mut scratch, step, &claim);
    }
    drop(scratch);
    // 9. The middle opening (leanVM's `open_outputs`, slots MID + l).
    let mut value = committed_value;
    let (word, _, slot) = prove_rounds(ps, words, word_weights, 1, F128::ONE, &mut value);
    let c_out = flip(word[0], tamper == Tamper::Cout);
    ps.add_scalar(c_out);
    let outputs = WordOpening { point: [&instance[..], &slot].concat(), value: c_out };
    // 10. The input opening.
    let (inputs, input_lanes, shifted) = open_inputs(ps, shape, stack, &zero, live_slots, &claim, tamper == Tamper::Slice5);
    (Some(outputs), inputs, live_words, input_lanes, shifted)
}

/// The first claim's weight on each slot's word: `eq(r_seg, 0)·eq(r_lane, l)` on slot `8 + l` (leanVM's
/// `word_weights` with the middle at slot 8).
#[cfg(not(any(feature = "every", feature = "p17")))]
fn mid_word_weights(shape: Shape, claim: &Claim) -> Vec<F128> {
    let seg0 = eq_table(&claim.point[shape.pack_vars()..])[0];
    let mut w = vec![F128::ZERO; SLOTS];
    for l in 0..STATE_LANES {
        w[MID + l] = seg0 * claim.weights[64 * l];
    }
    w
}

/// `pw(o, z)`: the weight of bit `z` of raw word `o` under `w << 8` (`weights_{64o+z+8}`, `z < 56`;
/// `weights_{64(o+1)+z−56}`, `z ≥ 56`).
fn pull_back(weights: &[F128], o: usize, z: usize) -> F128 {
    if z < 56 { weights[64 * o + z + 8] } else { weights[64 * (o + 1) + z - 56] }
}

/// The weight the claim (constants taken off) puts on bit `z` of slot `s` of a row with top bit `t`, without the
/// `eq(r_top, t)` factor: `(1+r'_seg)·pw^t(s, z) + r'_seg·pw^M(s, z)`. Entry `64·s + z`.
#[cfg(not(any(feature = "every", feature = "p17")))]
fn top_weights_slice(weights: &[F128], r_seg: F128, t: usize) -> Vec<F128> {
    let mut w = vec![F128::ZERO; 64 * SLOTS];
    let raw = if t == 0 { 8 } else { 4 };
    for s in 0..raw {
        for z in 0..64 {
            w[64 * (IN_BASE + s) + z] = (F128::ONE + r_seg) * pull_back(weights, s, z);
        }
    }
    for l in 0..STATE_LANES {
        for z in 0..64 {
            w[64 * (MID + l) + z] = r_seg * weights[64 * l + z];
        }
    }
    w
}

#[cfg(not(any(feature = "every", feature = "p17")))]
fn top_weights(claim: &Claim, r_seg: F128, t: usize) -> Vec<F128> {
    top_weights_slice(&claim.weights, r_seg, t)
}

/// `C^t = Σ weights_j` over the set bits of `c_t`.
fn constants_slice(weights: &[F128], bits: &[(usize, usize)]) -> F128 {
    bits.iter().map(|&(l, b)| weights[64 * l + b]).sum()
}

#[cfg(not(any(feature = "every", feature = "p17")))]
fn constants(claim: &Claim, bits: &[(usize, usize)]) -> F128 {
    constants_slice(&claim.weights, bits)
}

/// Strike 2B-RMFE zero-midstate Row 10 (`Lvm6KProg.treeEnd6`, `Shape.tape`): subtract `treeV'` constants,
/// run 8 plain rounds (4 low row bits + `top` row bit + 3 slot bits for slots `0..7` = half-slots `0..15`),
/// send 64 slices, and compute WHIR reuse (`input_lanes` over all `live_slots` = `32` half-slots of `2^17` words,
/// and `shifted` over the `16` even half-slots).
#[cfg(any(feature = "every", feature = "p17"))]
fn open_inputs_tape_nomid(
    ps: &mut ProverState,
    shape: Shape,
    stack: &[F64],
    zero_half: &[bool],
    live_slots: usize,
    claim: &Claim,
    tamper: Tamper,
) -> (Opening, Vec<[F128; 64]>, Vec<[F64; 128]>) {
    let n = shape.n();
    let half = n / 2;
    let pv = shape.pack_vars();
    assert_eq!(claim.point.len(), pv);
    let (r_mid, r_top) = (&claim.point[..pv - 1], claim.point[pv - 1]);
    let mubar: F128 = claim.mu.iter().copied().sum();
    let mut value = claim.value
        + mubar
            * ((F128::ONE + r_top) * constants_slice(&claim.weights, &CP_BITS)
                + r_top * constants_slice(&claim.weights, &CL_BITS));
    // slices[h][i][z] = Σ_pm eq(r_mid, pm)·bit z of stack[h·half + i + 16·pm] for half-slot h < live_slots.
    let slices = instance_slices_halves(stack, zero_half, half, live_slots, r_mid);
    let eq_top = [F128::ONE + r_top, r_top];
    let mut weights = vec![F128::ZERO; 16 * 64];
    for o in 0..RAW_SLOTS {
        for z in 0..64 {
            let pb = pull_back(&claim.weights, o, z);
            weights[64 * (2 * o) + z] = eq_top[0] * pb;
            if o < 4 {
                weights[64 * (2 * o + 1) + z] = eq_top[1] * pb;
            }
        }
    }
    // Rounds 0..4: bind the 4 low row bits (`i ∈ 0..16`, weighted by `claim.mu`).
    let per_instance: Vec<F128> = (0..16)
        .map(|i| {
            let mut acc = F128::ZERO;
            for h in 0..16.min(live_slots) {
                if h & 1 == 1 && h >= 9 {
                    continue;
                }
                acc += dot(&weights[64 * h..64 * (h + 1)], &slices[h][i]);
            }
            acc
        })
        .collect();
    if tamper == Tamper::None {
        debug_assert_eq!(dot(&per_instance, &claim.mu), value, "treeV' matches per_instance dot mu");
    }
    let (_, mu, low) = prove_rounds(ps, per_instance, claim.mu.to_vec(), 1, F128::ONE, &mut value);
    debug_assert_eq!(low.len(), 4);
    let eq_low = eq_table(&low);
    let input_lanes: Vec<[F128; 64]> = (0..live_slots)
        .map(|h| std::array::from_fn(|z| (0..16).map(|i| eq_low[i] * slices[h][i][z]).sum()))
        .collect();
    let mut table = vec![F128::ZERO; 16 * 64];
    for h in 0..16.min(live_slots) {
        table[64 * h..64 * (h + 1)].copy_from_slice(&input_lanes[h]);
    }
    if tamper == Tamper::None {
        debug_assert_eq!(mu[0] * dot(&table, &weights), value, "mid-round zero-midstate tree input opening claim matches");
    }
    // Rounds 4..8: round 4 binds `t` (`ϱ_top`), rounds 5..7 bind `o` (`ϱ_slot` 3 bits).
    let (mut s_z, w_fin, rest) = prove_rounds(ps, table, weights, 64, mu[0], &mut value);
    debug_assert_eq!(rest.len(), 4);
    if tamper == Tamper::None {
        debug_assert_eq!(mu[0] * dot(&s_z, &w_fin), value, "final zero-midstate tree input opening check matches");
    }
    s_z[5] = flip(s_z[5], tamper == Tamper::Slice5);
    ps.add_scalars(&s_z);
    let shifted = parallel::map_collect(live_slots.div_ceil(2), |pair| {
        pcs::open6::shifted_projection(&slices[2 * pair], &eq_low)
    });
    let point = [&low[..], r_mid, &rest[..], &[F128::ZERO]].concat();
    (Opening { point, slices: s_z }, input_lanes, shifted)
}

/// For each live half-slot `h < live_slots` (`half = 2^17` words) and instance residue `i < 16`:
/// bit-slice MLEs at `r_mid`, plus row `16` = `(X lane)[16·pm]` for even half-slots `h % 2 == 0`.
#[cfg(any(feature = "every", feature = "p17"))]
fn instance_slices_halves(
    stack: &[F64],
    zero_half: &[bool],
    half: usize,
    live_slots: usize,
    r_mid: &[F128],
) -> Vec<[[F128; 64]; 17]> {
    assert_eq!(zero_half.len() << ZCHUNK_LOG, live_slots * half, "a flag per chunk of the live half-slots");
    assert!(r_mid.len() >= 8 && 16 << r_mid.len() == half);
    let (lo, hi) = r_mid.split_at(8);
    let fold = BitFold::new(&eq_table(lo));
    let high = eq_table(hi);
    parallel::map_collect(live_slots, |h| {
        let lane = &stack[h * half..(h + 1) * half];
        let z_base = (h * half) >> ZCHUNK_LOG;
        let mut acc = [[Prod8::ZERO; 8]; 17];
        for (c, &scale) in high.iter().enumerate() {
            if scale.is_zero() {
                continue;
            }
            let sv = F128x8::splat(scale);
            // One extra residue per even WHIR lane (`X * lane` at multiples of 16).
            if h % 2 == 0 {
                let base = c << 12;
                let cols: [[u8; ROWS]; 32] = std::array::from_fn(|g| {
                    let words = std::array::from_fn(|k| pcs::open6::shifted_word(lane, base + 16 * (8 * g + k)).0);
                    let mut bytes = [0; ROWS];
                    primitives::bits::bit_transpose_64bytes(as_le_bytes(&words), &mut bytes);
                    bytes
                });
                let mut sums = [F128::ZERO; ROWS];
                fold.fold_columns(&cols, &mut sums);
                for (a, s8) in acc[16].iter_mut().zip(sums.as_chunks::<8>().0) {
                    *a ^= sv.mul_unreduced(F128x8::from_array(s8));
                }
            }
            if zero_half[z_base + c] {
                continue;
            }
            let chunk = &lane[c << 12..][..1 << 12];
            fold_chunk_16_residues(chunk, sv, &fold, &mut acc[..16]);
        }
        acc.map(|a| {
            let mut out = [F128::ZERO; 64];
            for (dst, p) in out.as_chunks_mut::<8>().0.iter_mut().zip(a) {
                *dst = p.reduce_lanes().to_array();
            }
            out
        })
    })
}

/// Row 10: the claim after 12 layers, on segment 0's inputs `B_t(slots) + c_t` and segment 1's committed middle,
/// to the 64 slices of the stack at one point.
#[cfg(not(any(feature = "every", feature = "p17")))]
fn open_inputs(
    ps: &mut ProverState,
    shape: Shape,
    stack: &[F64],
    zero: &[bool],
    live_slots: usize,
    claim: &Claim,
    tamper5: bool,
) -> (Opening, Vec<[F128; 64]>, Vec<[F64; 128]>) {
    let n = shape.n();
    let pv = shape.pack_vars();
    let pack = &claim.point[..pv];
    let r_seg = claim.point[pv];
    let (r_mid, r_top) = (&pack[..pv - 1], pack[pv - 1]);
    let mubar: F128 = claim.mu.iter().copied().sum();
    let mut value = claim.value
        + (F128::ONE + r_seg)
            * mubar
            * ((F128::ONE + r_top) * constants(claim, &CP_BITS) + r_top * constants(claim, &CL_BITS));
    let wt = [top_weights(claim, r_seg, 0), top_weights(claim, r_seg, 1)];
    let eq_top = [F128::ONE + r_top, r_top];
    // slices[t·live_slots + s][i][z] = Σ_pm eq(r_mid, pm)·bit z of q[i + 16·pm + t·n/2, s].
    let slices = instance_slices(stack, zero, n, live_slots, r_mid);
    let per_instance: Vec<F128> = (0..16)
        .map(|i| {
            let mut acc = F128::ZERO;
            for t in 0..2 {
                let mut inner = F128::ZERO;
                for s in IN_BASE..(MID + STATE_LANES).min(live_slots) {
                    inner += dot(&wt[t][64 * s..][..64], &slices[live_slots * t + s][i]);
                }
                acc += eq_top[t] * inner;
            }
            acc
        })
        .collect();
    let (_, mu, low) = prove_rounds(ps, per_instance, claim.mu.to_vec(), 1, F128::ONE, &mut value);
    let eq_low = eq_table(&low);
    let mut table = vec![F128::ZERO; 2 * 64 * SLOTS];
    let mut weights = vec![F128::ZERO; 2 * 64 * SLOTS];
    for s in 0..live_slots {
        for t in 0..2 {
            let at = 64 * (t + 2 * s);
            for z in 0..64 {
                table[at + z] = (0..16).map(|i| eq_low[i] * slices[live_slots * t + s][i][z]).sum();
                weights[at + z] = eq_top[t] * wt[t][64 * s + z];
            }
        }
    }
    // The first remaining challenge binds the high row bit. Keep the
    // two halves until it is known, then reuse their interpolation in WHIR.
    let halves = table[..128 * live_slots].to_vec();
    let (mut s_z, _, rest) = prove_rounds(ps, table, weights, 64, mu[0], &mut value);
    let input_lanes = halves.chunks_exact(128).map(|pair| {
        std::array::from_fn(|z| pair[z] + rest[0] * (pair[z] + pair[64 + z]))
    }).collect();
    s_z[5] = flip(s_z[5], tamper5);
    ps.add_scalars(&s_z);
    let shifted = parallel::map_collect(live_slots.div_ceil(2), |pair| {
        let a = &slices[2 * pair];
        let b = &slices[live_slots + 2 * pair];
        let row = std::array::from_fn(|i| std::array::from_fn(|z| interp(a[i][z], b[i][z], rest[0])));
        pcs::open6::shifted_projection(&row, &eq_low)
    });
    (Opening { point: [&low[..], r_mid, &rest[..]].concat(), slices: s_z }, input_lanes, shifted)
}

/// Idea 093 Part C2: Hoisted toggle (`LVM6_PACK18_TREE_HALF=1|0`, default `0`: +17.7 ms on Stage-2 EPYC 9R14 ABBA).
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512vbmi",
    target_feature = "gfni"
))]
#[inline]
fn pack18_tree_half_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LVM6_PACK18_TREE_HALF").is_some_and(|v| v != "0"))
}

/// Bit-transpose and fold all 16 stride-16 instance residues of one `4,096`-word (`32 KiB`) chunk.
/// On AVX-512 VBMI+GFNI (`LVM6_PACK18_TREE_HALF=1`), reads every cache line once via contiguous 64B loads,
/// transposes 8 residues in parallel with `transpose8` + `bit_transpose_64bytes_m512`, and folds from a
/// `16 KiB` L1d-resident buffer (8x fewer loads, zero scalar gather / stack bounce).
#[inline(always)]
fn fold_chunk_16_residues(chunk: &[F64], sv: F128x8, fold: &BitFold, acc: &mut [[Prod8; 8]]) {
    assert_eq!(chunk.len(), 1 << 12);
    debug_assert_eq!(acc.len(), 16);
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512vbmi",
        target_feature = "gfni"
    ))]
    if pack18_tree_half_enabled() {
        use core::arch::x86_64::{_mm512_loadu_si512, _mm512_storeu_si512};
        let ptr = chunk.as_ptr().cast::<u64>();
        for half in 0..2 {
            let mut cols8 = [[core::mem::MaybeUninit::<[u8; ROWS]>::uninit(); 32]; 8];
            for g in 0..32 {
                // SAFETY: `chunk.len() == 4096`; max offset `(31 << 7) + (7 << 4) + (1 << 3) + 8 == 4096`.
                let r = std::array::from_fn(|k| unsafe {
                    _mm512_loadu_si512(ptr.add((g << 7) + (k << 4) + (half << 3)).cast())
                });
                let t = primitives::simd::transpose8(r);
                for p in 0..8 {
                    let bt = primitives::bits::bit_transpose_64bytes_m512(t[p]);
                    // SAFETY: `cols8[p][g]` is a 64-byte writable slot.
                    unsafe { _mm512_storeu_si512(cols8[p][g].as_mut_ptr().cast(), bt) };
                }
            }
            for p in 0..8 {
                let mut sums = [F128::ZERO; ROWS];
                // SAFETY: all 32 entries of `cols8[p]` were initialized in the loop above.
                fold.fold_columns(unsafe { &*cols8[p].as_ptr().cast::<[[u8; ROWS]; 32]>() }, &mut sums);
                for (a, s8) in acc[8 * half + p].iter_mut().zip(sums.as_chunks::<8>().0) {
                    *a ^= sv.mul_unreduced(F128x8::from_array(s8));
                }
            }
        }
        return;
    }
    for (i, acc_i) in acc[..16].iter_mut().enumerate() {
        let mut cols = [core::mem::MaybeUninit::<[u8; ROWS]>::uninit(); 32];
        for (g, col) in cols.iter_mut().enumerate() {
            let base = i + (g << 7);
            let words: [u64; 8] = [
                chunk[base].0,
                chunk[base + 16].0,
                chunk[base + 32].0,
                chunk[base + 48].0,
                chunk[base + 64].0,
                chunk[base + 80].0,
                chunk[base + 96].0,
                chunk[base + 112].0,
            ];
            primitives::bits::bit_transpose_64bytes_into(as_le_bytes(&words), col);
        }
        let mut sums = [F128::ZERO; ROWS];
        // SAFETY: the loop above initialized all 32 entries of `cols`.
        fold.fold_columns(unsafe { &*cols.as_ptr().cast::<[[u8; ROWS]; 32]>() }, &mut sums);
        for (a, s8) in acc_i.iter_mut().zip(sums.as_chunks::<8>().0) {
            *a ^= sv.mul_unreduced(F128x8::from_array(s8));
        }
    }
}

/// Byte `b` of word `x` at `8x + b` (zero-copy on little-endian).
#[inline(always)]
fn as_le_bytes(words: &[u64; 8]) -> &[u8; 64] {
    #[cfg(target_endian = "little")]
    // SAFETY: `[u64; 8]` is 64 contiguous little-endian bytes with alignment >= 1.
    unsafe { &*words.as_ptr().cast::<[u8; 64]>() }
}

/// lvm6 `zero-map`: the chunk the words' pass flags zero, [`instance_slices`]'s chunk.
const ZCHUNK_LOG: usize = 12;

#[cfg(not(any(feature = "every", feature = "p17")))]
fn mle_eval_dense(table: &[F64], low: &[primitives::field::Weights8], high: &[F128]) -> F128 {
    const LOW_VARS: usize = 10;
    const ROW: usize = 1 << LOW_VARS;
    assert!(table.len() == (high.len() << LOW_VARS) && high.len().is_multiple_of(4));
    let mut acc8 = Prod8::ZERO;
    let mut r0 = 0usize;
    while r0 + 8 <= high.len() {
        let ds = dot_base8(low, std::array::from_fn(|j| &table[(r0 + j) * ROW..(r0 + j + 1) * ROW]));
        let h8 = F128x8::from_array(high[r0..r0 + 8].try_into().unwrap());
        let d8 = F128x8::from_array(&ds.map(F128Unreduced::reduce));
        acc8 ^= h8.mul_unreduced(d8);
        r0 += 8;
    }
    let mut acc = acc8.reduce();
    while r0 + 4 <= high.len() {
        let ds = dot_base4(
            low,
            [
                &table[r0 * ROW..(r0 + 1) * ROW],
                &table[(r0 + 1) * ROW..(r0 + 2) * ROW],
                &table[(r0 + 2) * ROW..(r0 + 3) * ROW],
                &table[(r0 + 3) * ROW..(r0 + 4) * ROW],
            ],
        );
        acc += high[r0] * ds[0].reduce()
            + high[r0 + 1] * ds[1].reduce()
            + high[r0 + 2] * ds[2].reduce()
            + high[r0 + 3] * ds[3].reduce();
        r0 += 4;
    }
    acc
}

/// Evaluate MLE when the second half (`table[n/2..]`) is identically zero (slots 4..8 on unforged trees).
#[cfg(not(any(feature = "every", feature = "p17")))]
fn mle_eval_half_zero(table: &[F64], low: &[primitives::field::Weights8], high: &[F128]) -> F128 {
    let half_rows = high.len() / 2;
    mle_eval_dense(&table[..table.len() / 2], low, &high[..half_rows])
}

#[inline(always)]
fn is_all_zero_f64(chunk: &[F64]) -> bool {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    {
        use core::arch::x86_64::*;
        // SAFETY: AVX-512F (which implies AVX2/AVX) is enabled at compile time; `F64` is `repr(transparent)` over `u64`.
        unsafe {
            let ptr = chunk.as_ptr().cast::<u64>();
            let mut i = 0;
            while i + 64 <= chunk.len() {
                let a0 = _mm512_or_si512(_mm512_loadu_si512(ptr.add(i).cast()), _mm512_loadu_si512(ptr.add(i + 8).cast()));
                let a1 = _mm512_or_si512(
                    _mm512_loadu_si512(ptr.add(i + 16).cast()),
                    _mm512_loadu_si512(ptr.add(i + 24).cast()),
                );
                let a2 = _mm512_or_si512(
                    _mm512_loadu_si512(ptr.add(i + 32).cast()),
                    _mm512_loadu_si512(ptr.add(i + 40).cast()),
                );
                let a3 = _mm512_or_si512(
                    _mm512_loadu_si512(ptr.add(i + 48).cast()),
                    _mm512_loadu_si512(ptr.add(i + 56).cast()),
                );
                let acc = _mm512_or_si512(_mm512_or_si512(a0, a1), _mm512_or_si512(a2, a3));
                let half = _mm256_or_si256(_mm512_castsi512_si256(acc), _mm512_extracti64x4_epi64::<1>(acc));
                if _mm256_testz_si256(half, half) == 0 {
                    return false;
                }
                i += 64;
            }
            chunk[i..].iter().all(|w| w.0 == 0)
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
    {
        chunk.chunks_exact(64).all(|b| b.iter().fold(0, |a, w| a | w.0) == 0)
    }
}

/// `primitives::multilinear::mle_eval` of a slot (using `dot_base4` on each 4096-word chunk against precomputed
/// `high`), and per `2^ZCHUNK_LOG`-word chunk whether it is zero.
#[cfg(not(any(feature = "every", feature = "p17")))]
fn mle_eval_zero_map(table: &[F64], low: &[primitives::field::Weights8], high: &[F128]) -> (F128, Vec<bool>) {
    const LOW_VARS: usize = 10;
    const ROW: usize = 1 << LOW_VARS;
    assert!(table.len() == (high.len() << LOW_VARS) && table.len().is_multiple_of(1 << ZCHUNK_LOG));
    let mut acc = F128::ZERO;
    let zero: Vec<bool> = table
        .chunks_exact(1 << ZCHUNK_LOG)
        .enumerate()
        .map(|(c, chunk)| {
            let z = is_all_zero_f64(chunk);
            if !z {
                let r0 = c << 2;
                let ds = dot_base4(
                    low,
                    [
                        &chunk[0..ROW],
                        &chunk[ROW..2 * ROW],
                        &chunk[2 * ROW..3 * ROW],
                        &chunk[3 * ROW..4 * ROW],
                    ],
                );
                acc += high[r0] * ds[0].reduce()
                    + high[r0 + 1] * ds[1].reduce()
                    + high[r0 + 2] * ds[2].reduce()
                    + high[r0 + 3] * ds[3].reduce();
            }
            z
        })
        .collect();
    (acc, zero)
}

/// For each top bit `t`, live slot `s < live_slots` and instance `i` of a pack: the 64 slices of the stack's
/// column `s` over the rows `i + 16·pm + t·n/2` at `r_mid` (`2^|r_mid|` rows each). Entry `[live_slots*t + s][i][z]`.
#[cfg(not(any(feature = "every", feature = "p17")))]
fn instance_slices(stack: &[F64], zero: &[bool], n: usize, live_slots: usize, r_mid: &[F128]) -> Vec<[[F128; 64]; 17]> {
    assert_eq!(zero.len() << ZCHUNK_LOG, live_slots * n, "a flag per chunk of the live slots");
    assert!(r_mid.len() >= 8 && 16 << r_mid.len() == n / 2);
    let (lo, hi) = r_mid.split_at(8);
    let fold = BitFold::new(&eq_table(lo));
    let high = eq_table(hi);
    let half = n / 2;
    parallel::map_collect(2 * live_slots, |task| {
        let (t, s) = (task / live_slots, task % live_slots);
        let col = &stack[s * n + t * half..][..half];
        let z_base = (s * n + t * half) >> ZCHUNK_LOG;
        let mut acc = [[Prod8::ZERO; 8]; 17];
        let lane = &stack[s * n..][..n];
        for (c, &scale) in high.iter().enumerate() {
            if scale.is_zero() {
                continue;
            }
            let sv = F128x8::splat(scale);
            // One extra residue per even lane. A cross-group carry may
            // enter a zero chunk, so this must precede the zero check.
            if s % 2 == 0 {
                let base = t * half + (c << 12);
                let cols: [[u8; ROWS]; 32] = std::array::from_fn(|g| {
                    let words = std::array::from_fn(|k| pcs::open6::shifted_word(lane, base + 16 * (8 * g + k)).0);
                    let mut bytes = [0; ROWS];
                    primitives::bits::bit_transpose_64bytes(as_le_bytes(&words), &mut bytes);
                    bytes
                });
                let mut sums = [F128::ZERO; ROWS];
                fold.fold_columns(&cols, &mut sums);
                for (a, s8) in acc[16].iter_mut().zip(sums.as_chunks::<8>().0) {
                    *a ^= sv.mul_unreduced(F128x8::from_array(s8));
                }
            }
            if zero[z_base + c] {
                continue;
            }
            let chunk = &col[c << 12..][..1 << 12];
            fold_chunk_16_residues(chunk, sv, &fold, &mut acc[..16]);
        }
        acc.map(|a| {
            let mut out = [F128::ZERO; 64];
            for (dst, p) in out.as_chunks_mut::<8>().0.iter_mut().zip(a) {
                *dst = p.reduce_lanes().to_array();
            }
            out
        })
    })
}

// ------------------------------------------------------------------ leanVM's `open.rs` round helpers (private there)

/// The sum over rows of the two tables' dot product: its round values at `0` and infinity.
fn round_values(a: &[F128], b: &[F128], width: usize) -> (F128, F128) {
    let mut zero = F128::ZERO;
    let mut infinity = F128::ZERO;
    for (a, b) in a.chunks_exact(2 * width).zip(b.chunks_exact(2 * width)) {
        for j in 0..width {
            zero += a[j] * b[j];
            infinity += (a[j] + a[width + j]) * (b[j] + b[width + j]);
        }
    }
    (zero, infinity)
}

fn fold(table: &[F128], width: usize, challenge: F128) -> Vec<F128> {
    table
        .chunks_exact(2 * width)
        .flat_map(|pair| (0..width).map(move |j| interp(pair[j], pair[width + j], challenge)))
        .collect()
}

/// Bind the leading variable of `scale * sum of a * b` in every round, down to one row of `a` (plain rounds
/// `R(2, g)`: `c₀, c₂` sent).
fn prove_rounds(
    ps: &mut ProverState,
    mut a: Vec<F128>,
    mut b: Vec<F128>,
    width: usize,
    scale: F128,
    value: &mut F128,
) -> (Vec<F128>, Vec<F128>, Vec<F128>) {
    let mut point = Vec::new();
    while a.len() > width {
        let (zero, infinity) = round_values(&a, &b, width);
        let (zero, infinity) = (scale * zero, scale * infinity);
        let coeffs = [zero, *value + infinity, infinity];
        ps.add_round_poly(&coeffs, false);
        let challenge = ps.sample();
        *value = poly_eval(&coeffs, challenge);
        point.push(challenge);
        a = fold(&a, width, challenge);
        b = fold(&b, width, challenge);
    }
    (a, b, point)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The lane maps are the bytes `0x44 ‖ l ‖ r` / `0x48 ‖ x` with Keccak-256 padding (FORMAT6 §6.2's bit sets).
    #[test]
    fn lanes_are_the_padded_bytes() {
        let mut x = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for _ in 0..100 {
            let (l, r): ([u64; 4], [u64; 4]) = (std::array::from_fn(|_| next()), std::array::from_fn(|_| next()));
            let block = |msg: &[u8]| {
                let mut b = [0u8; 200];
                b[..msg.len()].copy_from_slice(msg);
                b[msg.len()] ^= 1;
                b[135] ^= 0x80;
                std::array::from_fn::<u64, 25, _>(|i| u64::from_le_bytes(b[8 * i..8 * i + 8].try_into().unwrap()))
            };
            let bytes = |w: &[u64]| w.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
            let node = [&[TAG_NODE][..], &bytes(&l), &bytes(&r)].concat();
            let item = [&[TAG_ITEM][..], &bytes(&l)].concat();
            assert_eq!(node_lanes(&l, &r), block(&node));
            assert_eq!(item_lanes(&l), block(&item));
            // And the digest is Keccak-256 of those bytes.
            let d = digest_of(&node_lanes(&l, &r));
            assert_eq!(bytes(&d), primitives::hash::hash(&node).to_vec());
        }
    }
}
