//! FORMAT6 §5: Merkle commitments over the oracle, with caps and no root.
//!
//! - leaf digest `O(leaf bytes)` (368 B at level 0, 256 B at levels 1–4);
//! - node at height `t ≥ 1`, index `j`: `O(node_{t−1,2j} ‖ node_{t−1,2j+1})` (64 B);
//! - the cap: the `2^lv` nodes at height `ht − lv`, in index order (sent in `BODY` and absorbed, never hashed);
//! - the opening of `p` in `BODY`: leaf bytes, then `ht − lv` siblings, lowest first; V asks the leaf query, then for
//!   `t = 0 … ht−lv−1` `d ‖ s` if bit `t` of `p` is 0, else `s ‖ d`, and compares with cap entry `p >> (ht − lv)`;
//! - no deduplication: every opening asks all `1 + ht − lv` queries, in the order the positions were drawn;
//! - positions: a draw `N = c₀ + 2^64·c₁` gives `(N >> (j·ht)) mod 2^ht`, `j < ⌊128/ht⌋`; the level's `t` positions
//!   are the first `t` of its draws.
//!
//! Built by whole levels through [`oracle::batch`] (batches of 4,096 queries over the connections); every answer
//! is a function of its query, so the tree is the same for any batching or thread count.

use crate::codec::E;
use crate::oracle::{self, Oracle};
use crate::{Digest, Trace};

/// Merkle hashing & sibling truncation mode:
/// - [`MerkleMode::Full`]: untrimmed 256-bit Merkle tree (raw proofs),
/// - [`MerkleMode::Trim228`]: tag-0 truncated Merkle, `256 - keccak256::TRIM_BITS` = 252-bit labels (`P17` Steps 1..15; the name is historical),
/// - [`MerkleMode::Bip224`]: 224-bit bipartite-parity Merkle (`Shape B` Step 16, `BipartiteMerkle.lean`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MerkleMode {
    Full,
    Trim228,
    Bip224,
    Graded(usize),
}

impl MerkleMode {
    #[inline(always)]
    pub const fn from_truncated(truncated: bool) -> Self {
        if truncated { Self::Trim228 } else { Self::Full }
    }

    #[inline(always)]
    pub const fn is_truncated(self) -> bool {
        !matches!(self, Self::Full)
    }

    #[inline(always)]
    pub const fn label_bits(self) -> usize {
        match self {
            Self::Full => 256,
            Self::Trim228 => LABEL_BITS,
            Self::Bip224 | Self::Graded(_) => 224,
        }
    }
}

/// C460 (`WIRE-C460.md` §1): label widths in BITS, indexed by tree and depth from the root (the root, depth 0, is
/// untrimmed: 256). A width-`t` node keeps bytes `0..24` and the high `t − 192` bits of its LE word 3
/// ([`trim_graded`]); C420's byte table was tree 0 `31×7 30×7 29×9`, tree 1 `31×8 30×7 29×7`, tree 2 `31×11 30×5 29×6`.
pub const WIDTHS: [&[u16]; 3] = [
    &[256, 248, 248, 248, 248, 248, 248, 244, 240, 240, 240, 236, 236, 236, 236, 232, 232, 232, 232, 228, 228, 228, 228, 224],
    &[256, 248, 248, 248, 248, 248, 248, 248, 244, 240, 240, 240, 236, 236, 236, 236, 232, 232, 232, 232, 228, 228, 228],
    &[256, 248, 248, 248, 248, 248, 248, 248, 248, 244, 244, 240, 240, 240, 236, 236, 236, 236, 232, 232, 232, 232, 228],
];
const _: () = {
    // heights 23 / 22 / 22 (`mchgTreeHt`); below the root every width is a whole number of nibbles with `8 ≤ s ≤ 32`
    assert!(WIDTHS[0].len() == 24 && WIDTHS[1].len() == 23 && WIDTHS[2].len() == 23);
    let mut tree = 0;
    while tree < 3 {
        assert!(WIDTHS[tree][0] == 256);
        let mut d = 1;
        while d < WIDTHS[tree].len() {
            let t = WIDTHS[tree][d];
            assert!(t % 4 == 0 && 224 <= t && t <= 248);
            d += 1;
        }
        tree += 1;
    }
};

/// C460 §3: the width code `c(t) = (256 − t) / 4` (`248 → 2`, …, `224 → 8`; `256 → 0`).
#[inline(always)]
const fn width_code(t: u16) -> u8 {
    assert!(t % 4 == 0 && 224 <= t && t <= 256);
    ((256 - t) / 4) as u8
}

/// The five-byte header `tag ‖ LE32(nodeId)` of the query of node `index` at `depth` (`nodeId = tree·2^29 + 2^depth +
/// index`). C460 §3: a leaf (`depth = H`) has tag `0xE0 + c(t_H)`; an internal node (`depth < H`) has tag
/// `0xF0 + c(t_depth)`, the node's OWN width (Lean `hdr5InternalTag tree d`), while its query's two children are
/// trimmed to the width of their depth `depth + 1`.
fn header(tree: usize, depth: usize, index: usize, leaf: bool) -> (u8, u32) {
    let (tag, t) = if leaf {
        assert_eq!(depth, WIDTHS[tree].len() - 1, "a leaf query is at depth H");
        (0xe0, WIDTHS[tree][depth])
    } else {
        (0xf0, WIDTHS[tree][depth])
    };
    assert!(index < (1 << depth));
    (tag + width_code(t), ((tree << 29) + (1 << depth) + index) as u32)
}

/// C460 §2: trim a node to width `t` bits: bytes `0..24` kept, LE word 3 (bytes `24..32`) masked to its high
/// `t − 192` bits (`w3 & (u64::MAX << (256 − t))`). `d` is the node's 32 bytes.
#[inline(always)]
pub fn trim_graded(d: &mut [u8], t: u16) {
    let w3 = u64::from_le_bytes(d[24..32].try_into().unwrap()) & keccak256::graded_mask(usize::from(t));
    d[24..32].copy_from_slice(&w3.to_le_bytes());
}

/// C460 §4: a batch's graded labels as one LSB-first bit stream (`CompactBCodec.Reader`): stream bit `k` is bit
/// `k mod 8` of byte `⌊k/8⌋`. Fewer than 8 bits wait in `acc` between labels; [`LabelBits::finish`] writes the last
/// byte with zero padding bits, so the next batch's rows (and the payload's end) start on a byte boundary.
#[derive(Default)]
struct LabelBits {
    acc: u64,
    n: u32,
}

impl LabelBits {
    /// Append the low `bits ≤ 64` bits of `v` (its other bits zero).
    #[inline(always)]
    fn put(&mut self, out: &mut Vec<u8>, v: u64, bits: u32) {
        debug_assert!(self.n < 8 && bits <= 64 && (bits == 64 || v >> bits == 0));
        let x = u128::from(self.acc) | (u128::from(v) << self.n);
        let total = self.n + bits;
        let whole = (total / 8) as usize;
        out.extend_from_slice(&x.to_le_bytes()[..whole]);
        self.n = total % 8;
        self.acc = (x >> (8 * whole)) as u64;
    }

    /// A width-`t` label: the 192 bits of bytes `0..24` (byte 0 first, each LSB-first), then bits `s..64` of LE word
    /// 3 in increasing order, `s = 256 − t`. With `s ≡ 0 (mod 8)` on a byte boundary: bytes `0..24`, `24 + s/8..32`.
    #[inline(always)]
    fn label(&mut self, out: &mut Vec<u8>, d: &Digest, t: u16) {
        let s = 256 - u32::from(t);
        assert!(s % 4 == 0 && (8..=32).contains(&s), "a graded label is 224..=248 bits");
        for k in 0..3 {
            self.put(out, u64::from_le_bytes(d[8 * k..8 * k + 8].try_into().unwrap()), 64);
        }
        self.put(out, u64::from_le_bytes(d[24..32].try_into().unwrap()) >> s, 64 - s);
    }

    /// Zero bits up to the next byte boundary.
    #[inline(always)]
    fn finish(self, out: &mut Vec<u8>) {
        if self.n > 0 {
            out.push(self.acc as u8);
        }
    }
}

/// Zero prefix of tree `tree`'s leaf queries (`BipartiteMerkle.mchgLeafPad`: `24 B` for tree 0, `104 B` for trees
/// 1/2): `key ‖ 0^104` is one whole Keccak block shared by every leaf, so a `256 B` row costs 2 permutations, not 3.
/// Tree 0's first ten leaf words are zero (`sub32_l0::PB_L0_ZERO_MASK`), so its `24 B` prefix gives the same first
/// block and a `344 B` row costs 2 permutations too.
pub const fn leaf_pad(tree: usize) -> usize {
    if tree == 0 { keccak256::TERMINAL_PAD } else { keccak256::POSITION_PAD }
}

fn graded_leaf(o: &dyn Oracle, out: &mut [Digest], data: &[u8], stride: usize, off: usize,
               len: usize, tree: usize, first: usize) {
    let (tag, id) = header(tree, WIDTHS[tree].len()-1, first, true);
    o.position_rows(out, data, stride, off, len, tag, id, None, leaf_pad(tree));
}

/// A tree from its leaves up to its cap: `levels[t]` holds the `2^(ht−skip−t)` nodes of height `skip + t`,
/// `t ≤ ht − lv − skip`. When `skip == 0` (the default), every level `0..=ht−lv` is stored. When `skip > 0`,
/// bottom levels `0..skip` were climbed in L1 scratch during [`InlineMerkle`] and are rebuilt on demand for
/// the opened subtrees only (eliminating `1 - 2^-skip` of DRAM footprint and write bandwidth).
pub struct Tree6 {
    pub ht: u32,
    pub lv: u32,
    pub mode: MerkleMode,
    skip: usize,
    levels: Vec<Vec<Digest>>,
}

/// On-demand bottom-`skip` levels rebuilt for the unique subtrees `p >> skip` touched by an opening.
pub struct SubtreeCache {
    skip: usize,
    /// `subtrees[&sub][lvl][local]` is node `(sub << (skip - lvl)) | local` at height `lvl < skip`.
    subtrees: std::collections::HashMap<usize, Vec<Vec<Digest>>>,
}

impl SubtreeCache {
    /// Build a cache for `subs` directly from each subtree's raw leaf row bytes, fusing leaf hashing and
    /// `1..skip` tree climbing per subtree in L1 cache and parallelizing across `subs` on the local oracle.
    pub fn build_from_rows<'a>(
        o: &dyn Oracle,
        skip: usize,
        truncated: bool,
        subs: &[usize],
        stride: usize,
        off: usize,
        len: usize,
        subtree_bytes: &(dyn Fn(usize) -> &'a [u8] + Sync),
    ) -> Self {
        Self::build_from_rows_mode(o, skip, MerkleMode::from_truncated(truncated), subs, stride, off, len, subtree_bytes)
    }

    /// Build a cache for `subs` under explicit [`MerkleMode`] (`Full`, `Trim228`, or `Bip224`).
    #[allow(clippy::too_many_arguments)]
    pub fn build_from_rows_mode<'a>(
        o: &dyn Oracle,
        skip: usize,
        mode: MerkleMode,
        subs: &[usize],
        stride: usize,
        off: usize,
        len: usize,
        subtree_bytes: &(dyn Fn(usize) -> &'a [u8] + Sync),
    ) -> Self {
        let leaf_n = 1usize << skip;
        let climb_one = |idx: usize| -> Vec<Vec<Digest>> {
            let mut lvls = Vec::with_capacity(skip);
            let mut lvl0 = vec![[0u8; 32]; leaf_n];
            if let MerkleMode::Graded(tree) = mode {
                graded_leaf(o, &mut lvl0, subtree_bytes(idx), stride, off, len, tree, subs[idx] << skip);
            } else if mode == MerkleMode::Bip224 {
                o.ask_rows_tagged0_here(&mut lvl0, subtree_bytes(idx), stride, off, len);
            } else {
                o.ask_rows_here(&mut lvl0, subtree_bytes(idx), stride, off, len);
            }
            lvls.push(lvl0);
            for l in 1..skip {
                let prev = &lvls[l - 1];
                let mut cur = vec![[0u8; 32]; prev.len() / 2];
                ask_nodes_here(o, &mut cur, prev, mode, l - 1, subs[idx] << (skip-l));
                lvls.push(cur);
            }
            lvls
        };
        let built: Vec<Vec<Vec<Digest>>> = if o.name() == "local"
            && subs.len() >= 16
            && !parallel::in_task()
            && parallel::num_threads() > 1
        {
            parallel::map_collect(subs.len(), climb_one)
        } else {
            (0..subs.len()).map(climb_one).collect()
        };
        let mut subtrees = std::collections::HashMap::with_capacity(subs.len());
        for (&sub, lvls) in subs.iter().zip(built) {
            subtrees.insert(sub, lvls);
        }
        Self { skip, subtrees }
    }

    #[inline(always)]
    fn get(&self, lvl: usize, node_idx: usize) -> &Digest {
        let shift = self.skip - lvl;
        let sub = node_idx >> shift;
        let local = node_idx & ((1usize << shift) - 1);
        &self.subtrees[&sub][lvl][local]
    }
}

/// Clear the low `keccak256::TRIM_BITS` bits of byte 24 (the low bits of LE word 3) of a digest
/// (`Multiproof.TruncatedMerkle.trimDigest`).
#[inline(always)]
pub fn trim_digest(d: &mut Digest) {
    d[24] &= keccak256::TRIM_MASK_B24;
}

/// The bits of a tag-0 label: `256 - TRIM_BITS` (252).
pub const LABEL_BITS: usize = 256 - keccak256::TRIM_BITS as usize;

/// L8 (a): append `bits` low bits of `value` at bit offset `shift` of the payload's last byte (little-endian bit
/// fields; a batch's unused high bits stay zero).
#[inline(always)]
fn push_bits(out: &mut Vec<u8>, shift: &mut u8, value: u8, bits: u8) {
    if *shift == 0 {
        out.push(value);
    } else {
        *out.last_mut().expect("a partial byte") |= value << *shift;
        if *shift + bits > 8 {
            out.push(value >> (8 - *shift));
        }
    }
    *shift = (*shift + bits) % 8;
}

/// Pack a tag-0 label (`0..24`, the high `8 - TRIM_BITS` bits of byte 24, `25..32`) at bit offset `shift`.
#[inline(always)]
pub fn pack228(d: &Digest, out: &mut Vec<u8>, shift: &mut u8) {
    const K: u32 = keccak256::TRIM_BITS;
    for &b in &d[..24] {
        push_bits(out, shift, b, 8);
    }
    if K < 8 {
        push_bits(out, shift, d[24] >> K, (8 - K) as u8);
    }
    for &b in &d[25..] {
        push_bits(out, shift, b, 8);
    }
}

/// Nibble-paired 252-bit label packing matching `MultiproofCodec.Reader.digest` (`every` feature; `TRIM_BITS = 4`):
/// - Even sibling (`pending_shared == None`): emits `d[0..24]`, shared byte `d[24] & 0xF0`, and `d[25..32]` (32 B).
/// - Odd sibling (`pending_shared == Some(idx)`): packs `d[24] >> 4` into `out[idx]` low nibble, then `d[0..24]` and `d[25..32]` (31 B).
#[inline(always)]
pub fn pack228_every(d: &Digest, out: &mut Vec<u8>, pending_shared: &mut Option<usize>) {
    const _: () = assert!(keccak256::TRIM_BITS == 4, "nibble pairing needs 4-bit trims");
    match *pending_shared {
        None => {
            out.extend_from_slice(&d[..24]);
            let shared_idx = out.len();
            out.push(d[24] & 0xF0);
            out.extend_from_slice(&d[25..32]);
            *pending_shared = Some(shared_idx);
        }
        Some(shared_idx) => {
            out[shared_idx] |= d[24] >> 4;
            out.extend_from_slice(&d[..24]);
            out.extend_from_slice(&d[25..32]);
            *pending_shared = None;
        }
    }
}

/// Clear bytes 24..27 of a digest (`Lvm.Bip.trimDigest224`, clearing the low 32 bits of LE word 3).
#[inline(always)]
pub fn trim_digest224(d: &mut Digest) {
    d[24] = 0;
    d[25] = 0;
    d[26] = 0;
    d[27] = 0;
}

/// Pack a 224-bit aligned sibling label (`d[0..24] || d[28..32]`, 28 bytes) for `CompactBCodec.Reader.digest`.
#[inline(always)]
pub fn pack28(d: &Digest, out: &mut Vec<u8>) {
    out.extend_from_slice(&d[..24]);
    out.extend_from_slice(&d[28..32]);
}

/// Reconstruct a trimmed 32-byte digest from its 28-byte aligned wire label (`[w[0..24], 0, 0, 0, 0, w[24..28]]`).
#[inline(always)]
pub fn unpack28(w: &[u8]) -> Digest {
    debug_assert_eq!(w.len(), 28);
    let mut d = [0u8; 32];
    d[..24].copy_from_slice(&w[..24]);
    d[28..32].copy_from_slice(&w[24..28]);
    d
}

/// Pack the 29 kept bytes of a digest (`0..24` ++ `27..32`) for `CompactBCodec.Reader.digest`.
#[inline(always)]
pub fn pack29(d: &Digest, out: &mut Vec<u8>) {
    out.extend_from_slice(&d[..24]);
    out.extend_from_slice(&d[27..32]);
}

/// Hash pairs `prev[2*i] ‖ prev[2*i+1]` into `out[i]` on the calling thread, preserving full untrimmed digests in `prev`.
/// `level` is the 0-based level index of the children (`level = 0` directly above leaves, `0..ht-lv-1`).
#[inline]
fn ask_nodes_here(o: &dyn Oracle, out: &mut [Digest], prev: &[Digest], mode: MerkleMode, level: usize, first: usize) {
    debug_assert_eq!(prev.len(), 2 * out.len());
    match mode {
        MerkleMode::Full => o.ask_rows_here(out, prev.as_flattened(), 64, 0, 64),
        MerkleMode::Trim228 => o.ask_pairs_trimmed_here(out, prev),
        MerkleMode::Bip224 => o.ask_pairs_bip224_here(out, prev, level),
        MerkleMode::Graded(tree) => {
            // the parent's depth; its children (`prev`) are trimmed to the width at `depth + 1`, in bits (C460)
            let depth = WIDTHS[tree].len() - 2 - level;
            let (tag, id) = header(tree, depth, first, false);
            let bits = usize::from(WIDTHS[tree][depth + 1]);
            o.position_rows(out, prev.as_flattened(), 64, 0, 64, tag, id, Some(bits), 0);
        }
    }
}

/// Hash pairs `prev[2*i] ‖ prev[2*i+1]` into `out[i]` via [`oracle::batch_rows`] / [`oracle::batch_pairs_trimmed`] /
/// [`oracle::batch_pairs_bip224`], preserving full untrimmed digests in `prev` with zero full-level copy.
fn batch_nodes(o: &dyn Oracle, out: &mut [Digest], prev: &[Digest], mode: MerkleMode, level: usize) {
    debug_assert_eq!(prev.len(), 2 * out.len());
    match mode {
        MerkleMode::Full => oracle::batch_rows(o, out, prev.as_flattened(), 64, 0, 64),
        MerkleMode::Trim228 => oracle::batch_pairs_trimmed(o, out, prev),
        MerkleMode::Bip224 => oracle::batch_pairs_bip224(o, out, prev, level),
        MerkleMode::Graded(tree) => {
            let depth = WIDTHS[tree].len() - 2 - level;
            let (tag, id) = header(tree, depth, 0, false);
            oracle::batch_position_pairs(o, out, prev, tag, id, usize::from(WIDTHS[tree][depth + 1]));
        }
    }
}

impl Tree6 {
    /// Hash the `2^ht` leaves `leaf(p, buf)` writes, then the levels up to the cap.
    pub fn build(o: &dyn Oracle, ht: u32, lv: u32, leaf: &(dyn Fn(usize, &mut Vec<u8>) + Sync)) -> Self {
        let mut level0 = vec![[0u8; 32]; 1usize << ht];
        oracle::batch(o, &mut level0, leaf);
        Self::from_leaf_digests(o, ht, lv, level0)
    }

    /// H4: [`Tree6::build`] with leaf `p`'s bytes `data[p·stride + off ..][..len]` (`len` a multiple of 8), hashed in
    /// place ([`oracle::batch_rows`]): the same tree.
    pub fn build_rows(o: &dyn Oracle, ht: u32, lv: u32, data: &[u8], stride: usize, off: usize, len: usize) -> Self {
        let mut level0 = vec![[0u8; 32]; 1usize << ht];
        oracle::batch_rows(o, &mut level0, data, stride, off, len);
        Self::from_leaf_digests(o, ht, lv, level0)
    }

    /// Build an unpruned bipartite 224-bit Merkle tree (`MerkleMode::Bip224`, tagged leaves `row ++ [0x00]`,
    /// alternating 65/66-byte internal nodes, untrimmed 32-byte cap/root).
    pub fn build_rows_bip224(
        o: &dyn Oracle,
        ht: u32,
        lv: u32,
        data: &[u8],
        stride: usize,
        off: usize,
        len: usize,
    ) -> Self {
        let h = (ht - lv) as usize;
        let mut levels = Vec::with_capacity(h + 1);
        let mut level0 = vec![[0u8; 32]; 1usize << ht];
        oracle::batch_rows_tagged0(o, &mut level0, data, stride, off, len);
        levels.push(level0);
        for t in 1..=h {
            let mut next = vec![[0u8; 32]; 1usize << (ht as usize - t)];
            batch_nodes(o, &mut next, &levels[t - 1], MerkleMode::Bip224, t - 1);
            levels.push(next);
        }
        Self { ht, lv, mode: MerkleMode::Bip224, skip: 0, levels }
    }

    /// The levels above given leaf digests.
    pub fn from_leaf_digests(o: &dyn Oracle, ht: u32, lv: u32, level0: Vec<Digest>) -> Self {
        assert!(lv <= ht && level0.len() == 1usize << ht, "2^ht leaves, a cap of at most 2^ht nodes");
        if o.name() == "local" && lv < ht && !parallel::in_task() && parallel::num_threads() > 1 {
            return Self::by_subtrees(o, ht, lv, level0);
        }
        let mut levels = vec![level0];
        for _ in 0..ht - lv {
            let prev = levels.last().unwrap();
            // `no-zero-digests`: not zeroed (one thread's `memset`, 16 MiB at height 20): `batch_rows` writes every
            // node of the level (each `ask_rows_here` answers its whole chunk) before anything reads it.
            let mut next: Vec<Digest> = Vec::with_capacity(prev.len() / 2);
            // SAFETY: the capacity holds the level; `[u8; 32]` has no invalid bit patterns, and every element is
            // written (above) before it is read.
            unsafe { next.set_len(prev.len() / 2) };
            // H4: node `j`'s query `prev[2j] ‖ prev[2j+1]` is 64 contiguous bytes of the level: read in place.
            oracle::batch_rows(o, &mut next, prev.as_flattened(), 64, 0, 64);
            levels.push(next);
        }
        Self { ht, lv, mode: MerkleMode::Full, skip: 0, levels }
    }

    /// lvm6 `subtrees`: [`Tree6::from_leaf_digests`] with the in-process oracle, one pool task per subtree of
    /// `2^(ht − s)` leaves hashing its nodes level by level up to the cap, `2^s` subtrees, `s = min(lv, 6)` (was a
    /// dispatch per level in chunks of 4,096 nodes, so every level below 8,192 nodes on one thread). Every node is
    /// the answer to the same 64-byte query, so the same tree. The service oracle keeps whole levels per batch.
    fn by_subtrees(o: &dyn Oracle, ht: u32, lv: u32, level0: Vec<Digest>) -> Self {
        let t0 = std::time::Instant::now();
        let (ht_, h) = (ht as usize, (ht - lv) as usize);
        let s = 6.min(ht_);
        let h_sub = (ht_ - s).min(h);
        let mut levels = vec![level0];
        for t in 1..=h {
            let mut next: Vec<Digest> = Vec::with_capacity(1 << (ht_ - t));
            // SAFETY: `[u8; 32]` has no invalid bit patterns, and the tasks below write every node before any read.
            unsafe { next.set_len(1 << (ht_ - t)) };
            levels.push(next);
        }
        let ptrs: Vec<parallel::SendPtr<Digest>> = levels.iter_mut().map(|v| parallel::SendPtr(v.as_mut_ptr())).collect();
        parallel::for_each(1 << s, |k| {
            for t in 1..=h_sub {
                let w = 1usize << (ht_ - t - s);
                // SAFETY: nodes `k·w .. (k+1)·w` of height `t` are subtree `k`'s alone, and their children, nodes
                // `2k·w .. 2(k+1)·w` of height `t − 1`, are its leaves or nodes this task wrote at the height before.
                let (prev, out) = unsafe {
                    (std::slice::from_raw_parts(ptrs[t - 1].add(2 * k * w).cast_const(), 2 * w), ptrs[t].slice(k * w, w))
                };
                o.ask_rows_here(out, prev.as_flattened(), 64, 0, 64);
            }
        });
        for t in (h_sub + 1)..=h {
            let (prev_slice, out_slice) = levels.split_at_mut(t);
            let prev = &prev_slice[t - 1];
            let out = &mut out_slice[0];
            o.ask_rows_here(out, prev.as_flattened(), 64, 0, 64);
        }
        let n = (1u64 << ht) - (1u64 << lv);
        oracle::note_counts(n, 64 * n, oracle::perms(64) * n, t0);
        Self { ht, lv, mode: MerkleMode::Full, skip: 0, levels }
    }

    /// Finish a full-32B tree whose bottom `0..=done` levels were already populated inline during the NTT sink.
    pub fn from_preallocated_levels(o: &dyn Oracle, ht: u32, lv: u32, levels: Vec<Vec<Digest>>, done: usize) -> Self {
        Self::from_pruned_levels_mode(o, ht, lv, levels, 0, done, MerkleMode::Full)
    }

    /// Finish a tree (full 32B or truncated 29B/228b) whose bottom `0..=done` levels were already populated inline.
    pub fn from_preallocated_levels_with_mode(
        o: &dyn Oracle,
        ht: u32,
        lv: u32,
        levels: Vec<Vec<Digest>>,
        done: usize,
        truncated: bool,
    ) -> Self {
        Self::from_pruned_levels_mode(o, ht, lv, levels, 0, done, MerkleMode::from_truncated(truncated))
    }

    /// Finish a tree (full 32B or legacy 228b) whose stored levels start at height `skip`.
    pub fn from_pruned_levels(
        o: &dyn Oracle,
        ht: u32,
        lv: u32,
        levels: Vec<Vec<Digest>>,
        skip: usize,
        done: usize,
        truncated: bool,
    ) -> Self {
        Self::from_pruned_levels_mode(o, ht, lv, levels, skip, done, MerkleMode::from_truncated(truncated))
    }

    /// Finish a tree under explicit [`MerkleMode`] whose stored levels start at height `skip` (`levels[0]` = height
    /// `skip`) and whose heights `skip..=done` were already populated inline.
    pub fn from_pruned_levels_mode(
        o: &dyn Oracle,
        ht: u32,
        lv: u32,
        mut levels: Vec<Vec<Digest>>,
        skip: usize,
        done: usize,
        mode: MerkleMode,
    ) -> Self {
        let (ht_, h) = (ht as usize, (ht - lv) as usize);
        assert!(lv <= ht && skip <= done && done <= h && levels.len() == h - skip + 1);
        if done == h {
            return Self { ht, lv, mode, skip, levels };
        }
        if o.name() != "local" {
            for t in (done + 1)..=h {
                let idx = t - skip;
                let (prev_slice, out_slice) = levels.split_at_mut(idx);
                batch_nodes(o, &mut out_slice[0], &prev_slice[idx - 1], mode, t - 1);
            }
            return Self { ht, lv, mode, skip, levels };
        }
        let t0 = std::time::Instant::now();
        let rem_ht = ht_ - done;
        let use_par = !parallel::in_task() && parallel::num_threads() > 1 && rem_ht > 6;
        if use_par {
            let s = 6.min(rem_ht);
            let h_sub = (ht_ - s).min(h);
            if h_sub > done {
                let ptrs: Vec<parallel::SendPtr<Digest>> = levels.iter_mut().map(|v| parallel::SendPtr(v.as_mut_ptr())).collect();
                parallel::for_each(1 << s, |k| {
                    for t in (done + 1)..=h_sub {
                        let w = 1usize << (ht_ - t - s);
                        let idx = t - skip;
                        // SAFETY: disjoint subtrees, each level depends only on `t - 1` of this subtree.
                        let (prev, out) = unsafe {
                            (
                                std::slice::from_raw_parts(ptrs[idx - 1].add(2 * k * w).cast_const(), 2 * w),
                                ptrs[idx].slice(k * w, w),
                            )
                        };
                        ask_nodes_here(o, out, prev, mode, t - 1, k * w);
                    }
                });
            }
            for t in (h_sub.max(done) + 1)..=h {
                let idx = t - skip;
                let (prev_slice, out_slice) = levels.split_at_mut(idx);
                ask_nodes_here(o, &mut out_slice[0], &prev_slice[idx - 1], mode, t - 1, 0);
            }
        } else {
            for t in (done + 1)..=h {
                let idx = t - skip;
                let (prev_slice, out_slice) = levels.split_at_mut(idx);
                ask_nodes_here(o, &mut out_slice[0], &prev_slice[idx - 1], mode, t - 1, 0);
            }
        }
        let n = (1u64 << (ht_ - done)) - (1u64 << lv);
        oracle::note_counts(n, 64 * n, oracle::perms(64) * n, t0);
        Self { ht, lv, mode, skip, levels }
    }

    pub fn skip(&self) -> usize {
        self.skip
    }

    #[inline(always)]
    fn node_at<'a>(&'a self, lvl: usize, idx: usize, cache: Option<&'a SubtreeCache>) -> &'a Digest {
        if lvl < self.skip {
            cache.expect("pruned Tree6 opening requires SubtreeCache").get(lvl, idx)
        } else {
            &self.levels[lvl - self.skip][idx]
        }
    }

    pub fn into_levels(self) -> Vec<Vec<Digest>> {
        self.levels
    }

    pub fn cap(&self) -> &[Digest] {
        self.levels.last().unwrap()
    }

    pub fn leaf_digest(&self, p: usize) -> Digest {
        assert_eq!(self.skip, 0, "leaf_digest requires unpruned Tree6");
        self.levels[0][p]
    }

    /// The `ht − lv` siblings of `p`, lowest first.
    pub fn siblings(&self, p: usize) -> Vec<Digest> {
        self.siblings_cached(p, None)
    }

    /// The `ht − lv` siblings of `p`, lowest first, using `cache` for heights `< self.skip`.
    pub fn siblings_cached(&self, p: usize, cache: Option<&SubtreeCache>) -> Vec<Digest> {
        (0..(self.ht - self.lv) as usize).map(|t| *self.node_at(t, (p >> t) ^ 1, cache)).collect()
    }

    /// V's queries for the opening of `p` and their answers, from the stored nodes (no oracle call).
    pub fn opening_trace(&self, p: usize, leaf: &[u8], tr: &mut Trace) {
        self.opening_trace_cached(p, leaf, tr, None);
    }

    /// V's queries for the opening of `p` and their answers, using `cache` for heights `< self.skip`.
    pub fn opening_trace_cached(&self, p: usize, leaf: &[u8], tr: &mut Trace, cache: Option<&SubtreeCache>) {
        tr.push((leaf.to_vec(), *self.node_at(0, p, cache)));
        for t in 0..(self.ht - self.lv) as usize {
            let d = self.node_at(t, p >> t, cache);
            let s = self.node_at(t, (p >> t) ^ 1, cache);
            let parent = *self.node_at(t + 1, p >> (t + 1), cache);
            tr.push((node_query(d, s, (p >> t) & 1 == 1).to_vec(), parent));
        }
    }

    /// Compact pruned multiproof (`CompactBCodec.openCompressed`): emits deduplicated leaf rows (with `zeros`
    /// recoverable bytes and `tail_omit` trailing recoverable bytes omitted on the wire) then level-by-level
    /// pruned truncated sibling labels into `payload` (graded trees, C460: nibble-width labels as one LSB-first bit
    /// stream after the byte-aligned rows, zero-padded to a byte at the batch's end), and pushes the verifier's exact
    /// level-major leaf and parent queries into `tr`.
    pub fn open_compact(
        &self,
        positions: &[usize],
        zeros: usize,
        tail_omit: usize,
        leaf: &dyn Fn(usize, &mut Vec<u8>),
        payload: &mut Vec<u8>,
        tr: &mut Trace,
    ) {
        self.open_compact_cached(positions, zeros, tail_omit, leaf, payload, tr, None);
    }

    /// Same as [`Self::open_compact`], reading heights `< self.skip` from `cache`.
    #[allow(clippy::too_many_arguments)]
    pub fn open_compact_cached(
        &self,
        positions: &[usize],
        zeros: usize,
        tail_omit: usize,
        leaf: &dyn Fn(usize, &mut Vec<u8>),
        payload: &mut Vec<u8>,
        tr: &mut Trace,
        cache: Option<&SubtreeCache>,
    ) {
        use std::collections::{HashMap, HashSet};
        assert!(self.mode.is_truncated(), "compact multiproofs require truncated Merkle trees");
        let mut row_map: HashMap<usize, Vec<u8>> = HashMap::with_capacity(positions.len());
        for &p in positions {
            row_map.entry(p).or_insert_with(|| {
                let mut b = Vec::new();
                leaf(p, &mut b);
                // Preserve the full authenticated row in the trace.
                if zeros == crate::params::PB_L0_OMIT && crate::params::B_SWAP && b.len() == 368 {
                    // C34, C36: lanes 42..=45 are zero and ten lanes are fixed codewords (`fixed::lanes`)
                    assert_eq!(tail_omit, 0);
                    assert_eq!(&b[..32], &[0; 32]);
                    let fixed = crate::fixed::lanes(p);
                    let mut sent = 0;
                    for lane in (0..42).rev() {
                        let start = 8 * (45 - lane);
                        match crate::fixed::FIXED.iter().find(|entry| entry.0 == lane) {
                            Some(&(_, which)) => assert_eq!(b[start..start + 8], fixed[which].to_le_bytes(), "fixed lane {lane} at {p}"),
                            None => {
                                payload.extend_from_slice(&b[start..start + 8]);
                                sent += 8;
                            }
                        }
                    }
                    assert_eq!(sent, crate::params::PB_L0_WIRE);
                } else if !crate::params::B_SWAP
                    && crate::params::PB_L0_OMIT > 0
                    && zeros == 0
                    && tail_omit == crate::params::PB_L0_OMIT
                    && b.len() == crate::sub32_l0::L0_RAW_BYTES
                {
                    crate::sub32_l0::pack_l0_row(&b, payload);
                } else if zeros == 24 && b.len() == 400 {
                    assert_eq!((b.len(), tail_omit), (400, 0));
                    let gap = crate::params::PB_ZERO_OFFSET;
                    assert_eq!(&b[gap..gap + 8], &[0; 8]);
                    payload.extend_from_slice(&b[8..144]);
                    payload.extend_from_slice(&b[152..gap]);
                    payload.extend_from_slice(&b[gap + 8..]);
                } else {
                    assert!(b[..zeros].iter().all(|&x| x == 0));
                    payload.extend_from_slice(&b[zeros..b.len() - tail_omit]);
                }
                b
            });
        }
        // `mapO hashLeaf rows`: one leaf query per drawn position, repeats included.
        if let MerkleMode::Graded(tree) = self.mode {
            for &p in positions {
                let mut q = vec![0u8; leaf_pad(tree)];
                q.extend_from_slice(&row_map[&p]);
                let (tag, id) = header(tree, self.ht as usize, p, true);
                q.push(tag);
                q.extend_from_slice(&id.to_le_bytes());
                tr.push((q, *self.node_at(0, p, cache)));
            }
        } else if self.mode == MerkleMode::Bip224 {
            for &p in positions {
                let mut lq = row_map[&p].clone();
                lq.push(0);
                tr.push((lq, *self.node_at(0, p, cache)));
            }
        } else {
            for &p in positions {
                tr.push((row_map[&p].clone(), *self.node_at(0, p, cache)));
            }
        }
        // `climb path 0 heads next`: level-major siblings + trimmed/bipartite parent queries.
        let path = (self.ht - self.lv) as usize;
        let mut shift = 0u8;
        let mut pending_shared: Option<usize> = None;
        // C460 §4: the graded labels of this batch, one LSB-first bit stream after its byte-aligned rows
        let mut labels = LabelBits::default();
        for lvl in 0..path {
            let mut known: HashSet<usize> = HashSet::with_capacity(positions.len() * 2);
            for &p in positions {
                known.insert(p >> lvl);
            }
            for &p in positions {
                let sib_key = (p >> lvl) ^ 1;
                if known.insert(sib_key) {
                    let sib = self.node_at(lvl, sib_key, cache);
                    if let MerkleMode::Graded(tree) = self.mode {
                        // the sibling's depth is `ht − lvl`
                        labels.label(payload, sib, WIDTHS[tree][self.ht as usize - lvl]);
                    } else if self.mode == MerkleMode::Bip224 {
                        pack28(sib, payload);
                    } else if cfg!(feature = "every") {
                        pack228_every(sib, payload, &mut pending_shared);
                    } else {
                        pack228(sib, payload, &mut shift);
                    }
                }
            }
            for &p in positions {
                let d = self.node_at(lvl, p >> lvl, cache);
                let s = self.node_at(lvl, (p >> lvl) ^ 1, cache);
                let q = if let MerkleMode::Graded(tree) = self.mode {
                    let child_depth = self.ht as usize - lvl;
                    let t = WIDTHS[tree][child_depth];
                    let mut pair = node_query(d, s, (p >> lvl) & 1 == 1).to_vec();
                    trim_graded(&mut pair[..32], t);
                    trim_graded(&mut pair[32..64], t);
                    let (tag, id) = header(tree, child_depth-1, p >> (lvl+1), false);
                    pair.push(tag);
                    pair.extend_from_slice(&id.to_le_bytes());
                    pair
                } else if self.mode == MerkleMode::Bip224 {
                    node_query_bip224(lvl, d, s, (p >> lvl) & 1 == 1)
                } else {
                    node_query_trimmed(d, s, (p >> lvl) & 1 == 1).to_vec()
                };
                tr.push((q, *self.node_at(lvl + 1, p >> (lvl + 1), cache)));
            }
        }
        // C460 §4: zero bits to the byte boundary after the batch's last label (no-op unless graded)
        labels.finish(payload);
    }

    /// Physical-order (`SmallCapsFallback`) truncated Merkle opening: records level-major leaf queries and
    /// trimmed parent queries to `tr` without packing a compressed multiproof payload (used on `P17` Steps 1..15).
    pub fn open_physical_cached(
        &self,
        positions: &[usize],
        leaf: &dyn Fn(usize, &mut Vec<u8>),
        tr: &mut Trace,
        cache: Option<&SubtreeCache>,
    ) {
        use std::collections::HashMap;
        assert!(self.mode == MerkleMode::Trim228, "physical-order P17 openings require Trim228 Merkle trees");
        let mut row_map: HashMap<usize, Vec<u8>> = HashMap::with_capacity(positions.len());
        for &p in positions {
            row_map.entry(p).or_insert_with(|| {
                let mut b = Vec::new();
                leaf(p, &mut b);
                b
            });
        }
        for &p in positions {
            tr.push((row_map[&p].clone(), *self.node_at(0, p, cache)));
        }
        let path = (self.ht - self.lv) as usize;
        for lvl in 0..path {
            for &p in positions {
                let d = self.node_at(lvl, p >> lvl, cache);
                let s = self.node_at(lvl, (p >> lvl) ^ 1, cache);
                let q = node_query_trimmed(d, s, (p >> lvl) & 1 == 1);
                tr.push((q.to_vec(), *self.node_at(lvl + 1, p >> (lvl + 1), cache)));
            }
        }
    }
}

std::thread_local! {
    static INLINE_SCRATCH: std::cell::RefCell<(Vec<Digest>, Vec<Digest>)> =
        const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
}

/// Incremental bottom-levels Merkle builder used inside an NTT `RowSink`: hashes each finished block of `k`
/// leaves and immediately climbs internal levels while digests are hot in L1 cache, keeping `w >= 8` per
/// inline hash call for full 8-way SIMD throughput. When `skip > 0`, levels `0..skip` stay strictly inside a
/// thread-local L1 buffer and only heights `skip..=h` are allocated and written to DRAM.
pub struct InlineMerkle {
    ht: u32,
    lv: u32,
    mode: MerkleMode,
    skip: usize,
    levels: Vec<Vec<Digest>>,
    ptrs: Vec<parallel::SendPtr<Digest>>,
    min_done: std::sync::atomic::AtomicUsize,
    async_rows: std::sync::atomic::AtomicBool,
}

impl InlineMerkle {
    pub fn new(ht: u32, lv: u32) -> Self {
        Self::new_with_mode(ht, lv, MerkleMode::Full, 0)
    }

    pub fn new_truncated(ht: u32, lv: u32) -> Self {
        Self::new_with_mode(ht, lv, MerkleMode::Trim228, 0)
    }

    pub fn new_bipartite(ht: u32, lv: u32) -> Self {
        Self::new_with_mode(ht, lv, MerkleMode::Bip224, 0)
    }

    /// Pruned-bottom builder (legacy `Full` / `Trim228`): skips storing levels `0..skip` in DRAM.
    pub fn new_pruned(ht: u32, lv: u32, truncated: bool, skip: usize) -> Self {
        Self::new_pruned_mode(ht, lv, MerkleMode::from_truncated(truncated), skip)
    }

    /// Pruned-bottom builder under explicit [`MerkleMode`] (`Full`, `Trim228`, or `Bip224`): skips storing
    /// levels `0..skip` in DRAM (computed in TLS L1 scratch inside `sink_rows` and rebuilt on demand for
    /// opened subtrees). Caller must ensure every `sink_rows` call has `k >= 1 << skip` and `(first | k)`
    /// aligned to `1 << skip`.
    pub fn new_pruned_mode(ht: u32, lv: u32, mode: MerkleMode, skip: usize) -> Self {
        let h = (ht - lv) as usize;
        Self::new_with_mode(ht, lv, mode, skip.min(h))
    }

    fn new_with_mode(ht: u32, lv: u32, mode: MerkleMode, skip: usize) -> Self {
        let (ht_, h) = (ht as usize, (ht - lv) as usize);
        let mut levels = Vec::with_capacity(h - skip + 1);
        for t in skip..=h {
            let len = 1usize << (ht_ - t);
            let mut v: Vec<Digest> = Vec::with_capacity(len);
            // SAFETY: `[u8; 32]` has no invalid bit patterns; every element is written before read.
            unsafe { v.set_len(len) };
            levels.push(v);
        }
        let ptrs = levels.iter_mut().map(|v| parallel::SendPtr(v.as_mut_ptr())).collect();
        let max_inline = h.min(10).max(skip);
        Self {
            ht,
            lv,
            mode,
            skip,
            levels,
            ptrs,
            min_done: std::sync::atomic::AtomicUsize::new(max_inline),
            async_rows: std::sync::atomic::AtomicBool::new(false),
        }
    }

    fn window_roots(
        &self,
        o: &dyn Oracle,
        first: usize,
        k: usize,
        layout: keccak256::WindowRows,
        bytes: &[u8],
    ) -> bool {
        if matches!(self.mode, MerkleMode::Bip224 | MerkleMode::Graded(_)) {
            return false;
        }
        let skip = self.skip;
        if !matches!(skip, 5 | 6)
            || k == 0
            || (first | k) & ((1 << skip) - 1) != 0
            || (k >> skip) % keccak256::LANES != 0
        {
            return false;
        }
        let end = 1usize << self.ht;
        assert!(first <= end && k <= end - first);
        // SAFETY: each sink receives a disjoint aligned range; workers join before finish().
        let roots = unsafe { self.ptrs[0].slice(first >> skip, k >> skip) };
        o.windows(layout, bytes, skip, self.mode.is_truncated(), roots)
    }

    pub fn sink_rows(&self, o: &dyn Oracle, first: usize, bytes: &[u8], stride: usize, off: usize, len: usize, k: usize) {
        self.sink_rows_impl(o, first, bytes, stride, off, len, k, false);
    }

    /// The compact transform stores word 0 and the words after the zero ones (`sub32_l0::PB_L0_LIVE_WORDS`
    /// words) of each leaf.
    pub fn sink_terminal_live(&self, o: &dyn Oracle, first: usize, compact: &[u8]) {
        const ROW: usize = crate::sub32_l0::PB_L0_LIVE_BYTES;
        assert_eq!(self.mode, MerkleMode::Graded(0));
        assert_eq!(compact.len() % ROW, 0);
        self.sink_rows_impl(o, first, compact, ROW, 0, ROW, compact.len() / ROW, true);
    }

    fn sink_rows_impl(&self, o: &dyn Oracle, first: usize, bytes: &[u8], stride: usize,
                      off: usize, len: usize, k: usize, terminal_live: bool) {
        let hash_graded = |out: &mut [Digest], tree: usize| {
            if terminal_live {
                let (tag, id) = header(tree, WIDTHS[tree].len() - 1, first, true);
                o.terminal_live_rows(out, bytes, tag, id);
            } else {
                graded_leaf(o, out, bytes, stride, off, len, tree, first);
            }
        };
        let layout = match (stride, off, len) {
            (384, 16, 368) => Some(keccak256::WindowRows::Aligned46),
            (256, 0, 256) => Some(keccak256::WindowRows::Full32),
            _ => None,
        };
        let skip = self.skip;
        let mut reached = skip;
        if skip == 0 {
            // SAFETY: the NTT hands every row index `first..first+k` to the sink exactly once, and
            // `self.levels[0]` remains alive and unmoved until `o.flush_rows()` completes in `finish()` or `Drop`.
            let submitted = if matches!(self.mode, MerkleMode::Graded(_)) { false } else if self.mode == MerkleMode::Bip224 {
                unsafe { o.submit_rows_tagged0(self.ptrs[0].add(first), k, bytes, stride, off, len) }
            } else {
                unsafe { o.submit_rows(self.ptrs[0].add(first), k, bytes, stride, off, len) }
            };
            if submitted {
                self.async_rows.store(true, std::sync::atomic::Ordering::Release);
            } else {
                let out0 = unsafe { self.ptrs[0].slice(first, k) };
                if let MerkleMode::Graded(tree) = self.mode {
                    hash_graded(out0, tree);
                } else if self.mode == MerkleMode::Bip224 {
                    o.ask_rows_tagged0_here(out0, bytes, stride, off, len);
                } else {
                    o.ask_rows_here(out0, bytes, stride, off, len);
                }
            }
        } else {
            let step = 1usize << skip;
            assert!(
                k >= step && ((first | k) & (step - 1)) == 0,
                "pruned InlineMerkle(skip={skip}) requires k={k} >= {step} and aligned first={first}"
            );
            let used_window = layout.is_some_and(|kind| self.window_roots(o, first, k, kind, bytes));
            if !used_window {
                INLINE_SCRATCH.with(|cell| {
                    let (ref mut buf_a, ref mut buf_b) = *cell.borrow_mut();
                    if buf_a.len() < k {
                        buf_a.resize(k, [0u8; 32]);
                    }
                    if skip > 1 && buf_b.len() < (k >> 1) {
                        buf_b.resize(k >> 1, [0u8; 32]);
                    }
                    if let MerkleMode::Graded(tree) = self.mode {
                        hash_graded(&mut buf_a[..k], tree);
                    } else if self.mode == MerkleMode::Bip224 {
                        o.ask_rows_tagged0_here(&mut buf_a[..k], bytes, stride, off, len);
                    } else {
                        o.ask_rows_here(&mut buf_a[..k], bytes, stride, off, len);
                    }
                    let mut cur_w = k;
                    let mut a_is_cur = true;
                    for lvl in 1..skip {
                        let next_w = cur_w >> 1;
                        if a_is_cur {
                            ask_nodes_here(o, &mut buf_b[..next_w], &buf_a[..cur_w], self.mode, lvl - 1, first >> lvl);
                        } else {
                            ask_nodes_here(o, &mut buf_a[..next_w], &buf_b[..cur_w], self.mode, lvl - 1, first >> lvl);
                        }
                        cur_w = next_w;
                        a_is_cur = !a_is_cur;
                    }
                    let out_skip = unsafe { self.ptrs[0].slice(first >> skip, k >> skip) };
                    let prev_slice = if a_is_cur { &buf_a[..cur_w] } else { &buf_b[..cur_w] };
                    ask_nodes_here(o, out_skip, prev_slice, self.mode, skip - 1, first >> skip);
                });
            }
        }
        if o.name() == "local" {
            let max_inline = ((self.ht - self.lv) as usize).min(10).max(skip);
            for lvl in (skip + 1)..=max_inline {
                let step = 1usize << lvl;
                if k < (step << 3) || ((first | k) & (step - 1)) != 0 {
                    break;
                }
                let w = k >> lvl;
                let dst = first >> lvl;
                let idx = lvl - skip;
                // SAFETY: `first..first+k` is disjoint across sink calls and aligned to `2^lvl`, so
                // `levels[idx-1][2*dst..2*(dst+w)]` was just written by this call and `levels[idx][dst..dst+w]` is ours alone.
                let (prev, out) = unsafe {
                    (
                        std::slice::from_raw_parts(self.ptrs[idx - 1].add(2 * dst).cast_const(), 2 * w),
                        self.ptrs[idx].slice(dst, w),
                    )
                };
                ask_nodes_here(o, out, prev, self.mode, lvl - 1, first >> lvl);
                reached = lvl;
            }
        }
        self.min_done.fetch_min(reached, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn finish(mut self, o: &dyn Oracle) -> Tree6 {
        if *self.async_rows.get_mut() {
            o.flush_rows();
            *self.async_rows.get_mut() = false;
        }
        let done = *self.min_done.get_mut();
        let levels = std::mem::take(&mut self.levels);
        Tree6::from_pruned_levels_mode(o, self.ht, self.lv, levels, self.skip, done, self.mode)
    }
}

impl Drop for InlineMerkle {
    fn drop(&mut self) {
        if *self.async_rows.get_mut() && oracle::installed() {
            oracle::get().flush_rows();
        }
    }
}

/// Exact bytes written by the graded multiproof for a draw, including repeated positions. C460 §5: the distinct rows,
/// then `⌈(label bits) / 8⌉` (the batch's labels are one bit stream padded to a byte).
pub fn graded_batch_bytes(tree: usize, positions: &[usize], leaf_bytes: usize) -> usize {
    let mut nodes = positions.to_vec();
    nodes.sort_unstable();
    nodes.dedup();
    let rows = nodes.len() * leaf_bytes;
    let mut bits = 0usize;
    for &width in WIDTHS[tree][1..].iter().rev() {
        let n = nodes.len();
        for p in &mut nodes { *p >>= 1; }
        nodes.dedup();
        bits += (2 * nodes.len() - n) * usize::from(width);
    }
    rows + bits.div_ceil(8)
}

/// Exact byte length emitted by [`Tree6::open_compact`] for `positions` using legacy `LABEL_BITS` (228/232 bits).
pub fn compact_batch_bytes(positions: &[usize], path: usize, leaf_bytes: usize) -> usize {
    compact_batch_bytes_bits(positions, path, leaf_bytes, LABEL_BITS)
}

/// Exact byte length emitted by [`Tree6::open_compact`] for `positions` with `label_bits` per sibling
/// (`224` -> exact `28 * sibs` aligned bytes on Shape B `Bip224`; `228` -> `ceil(228 * sibs / 8)` on `P17` `Trim228`).
pub fn compact_batch_bytes_bits(positions: &[usize], path: usize, leaf_bytes: usize, label_bits: usize) -> usize {
    const STACK_CAP: usize = 256;
    if positions.len() <= STACK_CAP {
        let mut cur = [0usize; STACK_CAP];
        let mut n = positions.len();
        cur[..n].copy_from_slice(positions);
        cur[..n].sort_unstable();
        if n > 1 {
            let mut w = 1usize;
            for r in 1..n {
                if cur[r] != cur[w - 1] {
                    cur[w] = cur[r];
                    w += 1;
                }
            }
            n = w;
        }
        let unique_leaves = n;
        let mut sibs = 0usize;
        for _ in 0..path {
            let mut w = 0usize;
            let mut last = usize::MAX;
            for r in 0..n {
                let p = cur[r] >> 1;
                if p != last {
                    cur[w] = p;
                    w += 1;
                    last = p;
                }
            }
            sibs += 2 * w - n;
            n = w;
        }
        return unique_leaves * leaf_bytes + (label_bits * sibs).div_ceil(8);
    }
    let mut cur: Vec<usize> = positions.to_vec();
    cur.sort_unstable();
    cur.dedup();
    let unique_leaves = cur.len();
    let mut sibs = 0usize;
    let mut parents = Vec::with_capacity(cur.len());
    for _ in 0..path {
        parents.clear();
        let mut last = usize::MAX;
        for &x in &cur {
            let p = x >> 1;
            if p != last {
                parents.push(p);
                last = p;
            }
        }
        sibs += 2 * parents.len() - cur.len();
        std::mem::swap(&mut cur, &mut parents);
    }
    unique_leaves * leaf_bytes + (label_bits * sibs).div_ceil(8)
}

/// The node query at a path step: `d ‖ s` if the bit is 0, `s ‖ d` if it is 1.
pub fn node_query(d: &Digest, s: &Digest, bit: bool) -> [u8; 64] {
    let mut q = [0u8; 64];
    let (l, r) = if bit { (s, d) } else { (d, s) };
    q[..32].copy_from_slice(l);
    q[32..].copy_from_slice(r);
    q
}

/// Truncated node query at a path step (`Lvm.FST.pathQuery`): `trim(d) ‖ trim(s)` if bit is 0, `trim(s) ‖ trim(d)` if 1.
pub fn node_query_trimmed(d: &Digest, s: &Digest, bit: bool) -> [u8; 64] {
    let mut q = node_query(d, s, bit);
    let (l, r) = q.split_at_mut(32);
    trim_digest(l.try_into().expect("left child"));
    trim_digest(r.try_into().expect("right child"));
    q
}

/// Bipartite 224-bit node query at height `level` (`CompactBCodec.branchInputBip` / `Lvm.Bip.pathQueryBip`):
/// `trim224(left) ‖ trim224(right) ‖ [0x01]` (`65 B`) on even `level`, or `‖ [0x02, 0x02]` (`66 B`) on odd `level`.
pub fn node_query_bip224(level: usize, d: &Digest, s: &Digest, bit: bool) -> Vec<u8> {
    let mut pair = node_query(d, s, bit);
    let (l, r) = pair.split_at_mut(32);
    trim_digest224(l.try_into().expect("left child"));
    trim_digest224(r.try_into().expect("right child"));
    let mut q = Vec::with_capacity(if level % 2 == 0 { 65 } else { 66 });
    q.extend_from_slice(&pair);
    if level % 2 == 0 {
        q.push(1);
    } else {
        q.push(2);
        q.push(2);
    }
    q
}

/// V's side of an opening, asking the oracle (for callers that hold only the leaf and the siblings, e.g. leanVM's
/// `MerklePath`s): the queries in V's order with their answers, and the cap entry index `p >> (ht − lv)`. The last
/// answer is what V compares with that cap entry.
pub fn opening_trace_asked(o: &dyn Oracle, p: usize, leaf: &[u8], siblings: &[Digest], tr: &mut Trace) -> usize {
    let mut d = oracle::ask(o, leaf);
    tr.push((leaf.to_vec(), d));
    for (t, s) in siblings.iter().enumerate() {
        let q = node_query(&d, s, (p >> t) & 1 == 1);
        d = oracle::ask(o, &q);
        tr.push((q.to_vec(), d));
    }
    p >> siblings.len()
}

/// Write the `out.len()` positions of a level into `out` without heap allocation.
pub fn positions_into(draws: &[E], ht: u32, out: &mut [usize]) {
    let per = 128 / ht as usize;
    let t = out.len();
    assert!(draws.len() * per >= t, "enough draws for the positions");
    let mask = (1u128 << ht) - 1;
    let mut k = 0usize;
    for &[c0, c1] in draws {
        let mut n = c0 as u128 | (c1 as u128) << 64;
        for _ in 0..per {
            if k == t {
                return;
            }
            out[k] = (n & mask) as usize;
            n >>= ht;
            k += 1;
        }
    }
}

/// The positions of a level: the first `t` of `(N >> (j·ht)) mod 2^ht`, `j < ⌊128/ht⌋`, over the draws in order.
pub fn positions(draws: &[E], ht: u32, t: usize) -> Vec<usize> {
    let mut out = vec![0usize; t];
    positions_into(draws, ht, &mut out);
    out
}

#[cfg(test)]
mod pack228_every_tests {
    use super::*;

    fn decode_multiproof_codec(input: &[u8], count: usize) -> (Vec<Digest>, usize) {
        let mut next = 0usize;
        let mut nib: Option<u8> = None;
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            match nib {
                None => {
                    let shared = input[next + 24];
                    let b24 = shared & 0xF0;
                    let rem = (shared & 0x0F) << 4;
                    let mut d = [0u8; 32];
                    d[..24].copy_from_slice(&input[next..next + 24]);
                    d[24] = b24;
                    d[25..32].copy_from_slice(&input[next + 25..next + 32]);
                    out.push(d);
                    next += 32;
                    nib = Some(rem);
                }
                Some(b24) => {
                    let mut d = [0u8; 32];
                    d[..24].copy_from_slice(&input[next..next + 24]);
                    d[24] = b24;
                    d[25..32].copy_from_slice(&input[next + 24..next + 31]);
                    out.push(d);
                    next += 31;
                    nib = None;
                }
            }
        }
        (out, next)
    }

    #[test]
    fn pack228_every_matches_multiproof_codec() {
        for count in [0usize, 1, 2, 3, 4, 7, 16, 17] {
            let mut sibs = Vec::with_capacity(count);
            for i in 0..count {
                let d: Digest = std::array::from_fn(|j| ((i * 37 + j * 13 + 5) & 0xFF) as u8);
                sibs.push(d);
            }
            let mut buf = Vec::new();
            let mut pending = None;
            for d in &sibs {
                pack228_every(d, &mut buf, &mut pending);
            }
            assert_eq!(buf.len(), (252 * count).div_ceil(8));
            let (decoded, consumed) = decode_multiproof_codec(&buf, count);
            assert_eq!(consumed, buf.len());
            for (orig, got) in sibs.iter().zip(&decoded) {
                let mut want = *orig;
                want[24] &= 0xF0;
                assert_eq!(*got, want);
            }
        }
    }
}

/// C460 (`WIRE-C460.md`): the graded trees' trims, headers and label stream against the contract's own wording.
#[cfg(test)]
mod graded_c460_tests {
    use super::*;
    use crate::oracle::Local;
    use std::collections::HashMap;

    /// §2's byte view of a width-`t` trim: byte `24 + k` is zero if `8(k + 1) ≤ s`, keeps its bits `≥ s − 8k` if
    /// `0 < s − 8k < 8`, else is kept (`s = 256 − t`).
    fn trim_bytes(d: &[u8], t: usize) -> Digest {
        let s = 256 - t;
        let mut out: Digest = d.try_into().unwrap();
        for k in 0..8 {
            let keep = if s <= 8 * k { 0xFF } else if s >= 8 * k + 8 { 0x00 } else { 0xFFu8 << (s - 8 * k) };
            out[24 + k] &= keep;
        }
        out
    }

    /// §4's reader (`CompactBCodec.Reader`), one bit at a time: stream bit `k` is bit `k mod 8` of byte `⌊k/8⌋`.
    struct Bits<'a> {
        buf: &'a [u8],
        next: usize,
    }

    impl<'a> Bits<'a> {
        fn bit(&mut self) -> u8 {
            let b = (self.buf[self.next / 8] >> (self.next % 8)) & 1;
            self.next += 1;
            b
        }
        /// Zero bits up to the next byte boundary.
        fn align(&mut self) {
            while self.next % 8 != 0 {
                assert_eq!(self.bit(), 0, "a nonzero padding bit at {}", self.next - 1);
            }
        }
        /// `n` whole bytes from the next byte boundary (a batch's rows).
        fn bytes(&mut self, n: usize) -> &'a [u8] {
            self.align();
            let (buf, at) = (self.buf, self.next / 8);
            self.next += 8 * n;
            &buf[at..at + n]
        }
        /// A width-`t` label: the 192 bits of bytes `0..24`, then bits `s..64` of LE word 3.
        fn label(&mut self, t: usize) -> Digest {
            let mut d = [0u8; 32];
            for i in 0..192 {
                d[i / 8] |= self.bit() << (i % 8);
            }
            for j in 256 - t..64 {
                d[24 + j / 8] |= self.bit() << (j % 8);
            }
            d
        }
    }

    #[test]
    fn widths_and_headers_are_the_contract() {
        let rl = |parts: &[(usize, u16)]| -> Vec<u16> {
            std::iter::once(256).chain(parts.iter().flat_map(|&(n, t)| std::iter::repeat_n(t, n))).collect()
        };
        assert_eq!(WIDTHS[0], rl(&[(6, 248), (1, 244), (3, 240), (4, 236), (4, 232), (4, 228), (1, 224)]));
        assert_eq!(WIDTHS[1], rl(&[(7, 248), (1, 244), (3, 240), (4, 236), (4, 232), (3, 228)]));
        assert_eq!(WIDTHS[2], rl(&[(8, 248), (2, 244), (3, 240), (4, 236), (4, 232), (1, 228)]));
        // leaf tags `0xE0 + c(t_H)`: 224 -> 8, 228 -> 7
        assert_eq!(header(0, 23, 5, true), (0xE8, (1 << 23) + 5));
        assert_eq!(header(1, 22, 5, true), (0xE7, (1 << 29) + (1 << 22) + 5));
        assert_eq!(header(2, 22, 5, true), (0xE7, (2 << 29) + (1 << 22) + 5));
        // internal tags `0xF0 + c(t_d)`: the node's own width (root 256 -> 0xF0)
        assert_eq!(header(0, 0, 0, false), (0xF0, 1));
        assert_eq!(header(0, 6, 3, false), (0xF2, 64 + 3));
        assert_eq!(header(0, 7, 3, false), (0xF3, 128 + 3));
        assert_eq!(header(0, 22, 9, false), (0xF7, (1 << 22) + 9));
        assert_eq!(header(1, 7, 1, false), (0xF2, (1 << 29) + 128 + 1));
        assert_eq!(header(2, 21, 0, false), (0xF6, (2 << 29) + (1 << 21)));
    }

    #[test]
    fn graded_pairs_hash_the_byte_view() {
        let key: [u8; 32] = std::array::from_fn(|i| (i as u8).wrapping_mul(29) ^ 0x5C);
        let local = Local::keyed(&key);
        let data: Vec<u8> = (0..64 * 33).map(|i| ((i * 151) ^ (i >> 5) ^ 0xA7) as u8).collect();
        let mut widths: Vec<usize> = (192..=256).step_by(4).collect();
        widths.extend([193, 201, 227, 255]);
        for t in widths {
            let s = 256 - t;
            if s % 4 == 0 && (8..=32).contains(&s) {
                // the nibble rule: whole zero bytes, then at most one `b & 0xF0` byte
                for k in 0..8 {
                    let m = if 8 * (k + 1) <= s { 0x00 } else if s == 8 * k + 4 { 0xF0 } else { 0xFF };
                    assert_eq!((keccak256::graded_mask(t) >> (8 * k)) as u8, m, "t {t} byte {k}");
                }
            }
            // groups of eight take the AVX-512 path on an AVX-512 build, the rest the scalar one
            for n in [1usize, 7, 8, 9, 16, 17, 33] {
                let first = (1u32 << 29) + (1 << 21) + 3 * n as u32;
                let mut got = vec![[0u8; 32]; n];
                local.position_rows(&mut got, &data, 64, 0, 64, 0xF5, first, Some(t), 0);
                for (i, g) in got.iter().enumerate() {
                    let row = &data[64 * i..64 * i + 64];
                    let mut q = [trim_bytes(&row[..32], t), trim_bytes(&row[32..], t)].concat();
                    let mut via = row.to_vec();
                    trim_graded(&mut via[..32], t as u16);
                    trim_graded(&mut via[32..], t as u16);
                    assert_eq!(via, q, "trim_graded at t {t}");
                    q.push(0xF5);
                    q.extend_from_slice(&(first + i as u32).to_le_bytes());
                    assert_eq!(*g, local.ask(&q), "t {t} n {n} row {i}");
                }
            }
        }
    }

    #[test]
    fn label_bits_match_the_contract_reader() {
        let mut seed = 0x0C46_0000_u64;
        let mut rnd = move || {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (seed >> 33) as u8
        };
        let batches: [(usize, &[u16]); 4] =
            [(5, &[248, 244, 244, 240]), (0, &[228]), (3, &[224, 248, 236, 232, 236, 228, 244]), (7, &[240, 232])];
        let (mut payload, mut want) = (Vec::new(), Vec::new());
        for (rows, widths) in batches {
            let r: Vec<u8> = (0..rows).map(|_| rnd()).collect();
            payload.extend_from_slice(&r);
            let (start, mut lb, mut bits, mut ds) = (payload.len(), LabelBits::default(), 0, Vec::new());
            for &t in widths {
                let d: Digest = std::array::from_fn(|_| rnd());
                lb.label(&mut payload, &d, t);
                bits += usize::from(t);
                ds.push((d, usize::from(t)));
            }
            lb.finish(&mut payload);
            assert_eq!(payload.len() - start, bits.div_ceil(8), "§5: ⌈label bits / 8⌉");
            want.push((r, ds));
        }
        let mut rd = Bits { buf: &payload, next: 0 };
        for (r, ds) in &want {
            assert_eq!(rd.bytes(r.len()), &r[..]);
            for &(d, t) in ds {
                assert_eq!(rd.label(t), trim_bytes(&d, t));
            }
            rd.align();
        }
        assert_eq!(rd.next, 8 * payload.len());
        // §4: on a byte boundary, a whole-byte width is C420's layout (bytes `0..24`, then `24 + s/8..32`)
        for t in [248u16, 240, 232, 224] {
            let d: Digest = std::array::from_fn(|i| (i as u8).wrapping_mul(53) ^ 0x3C);
            let (mut out, mut lb) = (Vec::new(), LabelBits::default());
            lb.label(&mut out, &d, t);
            lb.finish(&mut out);
            assert_eq!(out, [&d[..24], &d[24 + usize::from(256 - t) / 8..]].concat());
        }
    }

    /// [`Tree6::open_compact`] on graded trees of the real heights (random nodes on the opened paths; the other
    /// nodes stay zero pages), decoded by [`Bits`] and replayed against the trace, query by query.
    #[test]
    fn graded_open_compact_matches_the_contract() {
        for (tree, q, row) in [(0usize, 30usize, 344usize), (1, 21, 256), (2, 16, 256)] {
            let ht = WIDTHS[tree].len() - 1;
            let mut levels: Vec<Vec<Digest>> = (0..=ht).map(|t| vec![[0u8; 32]; 1 << (ht - t)]).collect();
            let mut seed = 0x5EED_0000_u64 + tree as u64;
            let mut next = move || {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                seed
            };
            let mut pos: Vec<usize> = (0..q).map(|_| next() as usize & ((1 << ht) - 1)).collect();
            pos[q - 1] = pos[0]; // a repeated position
            pos[q - 2] = pos[1] ^ 1; // two leaves of one parent
            for &p in &pos {
                for (t, lvl) in levels.iter_mut().enumerate() {
                    for k in [p >> t, (p >> t) ^ 1] {
                        if k < lvl.len() && lvl[k] == [0; 32] {
                            lvl[k] = std::array::from_fn(|_| (next() >> 40) as u8);
                        }
                    }
                }
            }
            let tr6 = Tree6 { ht: ht as u32, lv: 0, mode: MerkleMode::Graded(tree), skip: 0, levels };
            let leaf_row = |p: usize| -> Vec<u8> { (0..row).map(|j| (p.wrapping_mul(131) ^ j.wrapping_mul(7)) as u8).collect() };
            let mut payload = vec![0xA5u8; 3]; // a previous batch's bytes
            let mut trace = Vec::new();
            tr6.open_compact(&pos, 0, 0, &|p, b: &mut Vec<u8>| b.extend_from_slice(&leaf_row(p)), &mut payload, &mut trace);
            assert_eq!(payload.len() - 3, graded_batch_bytes(tree, &pos, row));
            let (w, code) = (|d: usize| usize::from(WIDTHS[tree][d]), |t: usize| ((256 - t) / 4) as u8);
            let mut rd = Bits { buf: &payload[3..], next: 0 };
            let mut rows = HashMap::new();
            for &p in &pos {
                rows.entry(p).or_insert_with(|| rd.bytes(row).to_vec());
            }
            let mut it = trace.iter();
            let mut cur = HashMap::new();
            for &p in &pos {
                assert_eq!(rows[&p], leaf_row(p));
                let mut want = vec![0u8; if tree == 0 { 24 } else { 104 }];
                want.extend_from_slice(&rows[&p]);
                want.push(0xE0 + code(w(ht)));
                want.extend_from_slice(&(((tree << 29) + (1 << ht) + p) as u32).to_le_bytes());
                let (qr, a) = it.next().unwrap();
                assert_eq!(qr, &want, "tree {tree} leaf {p}");
                cur.insert(p, *a);
            }
            for lvl in 0..ht {
                let depth = ht - lvl; // the children's depth
                let mut known: HashMap<usize, Digest> = pos.iter().map(|&p| (p >> lvl, cur[&p])).collect();
                let mut sib = Vec::with_capacity(q);
                for &p in &pos {
                    let k = (p >> lvl) ^ 1;
                    if !known.contains_key(&k) {
                        let d = rd.label(w(depth));
                        known.insert(k, d);
                    }
                    sib.push(known[&k]);
                }
                let mut up = HashMap::new();
                for (&p, s) in pos.iter().zip(&sib) {
                    let k = p >> lvl;
                    let (l, r) = if k & 1 == 1 { (*s, cur[&p]) } else { (cur[&p], *s) };
                    let mut want = [trim_bytes(&l, w(depth)), trim_bytes(&r, w(depth))].concat();
                    // the tag carries the parent's own width (depth - 1); the children are trimmed at w(depth)
                    want.push(0xF0 + code(w(depth - 1)));
                    want.extend_from_slice(&(((tree << 29) + (1 << (depth - 1)) + (k >> 1)) as u32).to_le_bytes());
                    let (qr, a) = it.next().unwrap();
                    assert_eq!(qr, &want, "tree {tree} level {lvl} position {p}");
                    up.insert(p, *a);
                }
                cur = up;
            }
            rd.align();
            assert_eq!(rd.next, 8 * (payload.len() - 3), "the batch ends at its last label's byte");
            assert!(it.next().is_none());
            assert!(pos.iter().all(|p| cur[p] == tr6.cap()[0]));
        }
    }
}
