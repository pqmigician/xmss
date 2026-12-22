//! The witness: every round's state before `chi`, sliced by bit position.
//!
//! A word holds one position of 64 instances, and a block is 512 instances: eight such words
//! per position, laid out position after position. Only every `depth`-th state is committed,
//! as lanes.

use std::marker::PhantomData;

use parallel::SendPtr;
use primitives::field::{F64, F128};
use primitives::hash::positions::linear;
use primitives::hash::{RC, ROUNDS, STATE_LANES};
use primitives::stream::Stream;
use verifier::keccak::{BITS, along};

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
core::arch::global_asm!(include_str!("fused_round_avx512.s"), options(att_syntax, raw));

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
unsafe extern "C" {
    fn rf_fused_round(state_in: *const u64, state_out: *mut u64, linear_out: *mut u64);
}

/// Instances a block holds, and the words one position of a block takes.
pub const BLOCK: usize = 512;
pub(crate) const BLOCK_WORDS: usize = 8;
/// Words one block of one state takes.
pub(crate) const BLOCK_LEN: usize = BITS * BLOCK_WORDS;

/// The eight words of position `j` of a sliced block.
#[inline(always)]
pub(crate) fn words(block: &[u64], j: usize) -> &[u64; BLOCK_WORDS] {
    block[j * BLOCK_WORDS..][..BLOCK_WORDS].try_into().expect("eight words")
}

/// T3: Hoisted `LVM6_DERIVE_ODD` toggle (shared across `witness.rs` and `tree.rs`).
/// On AVX-512, defaults to `false` (store all 24 rounds via `rf_fused_round` NT stores, eliminating
/// `derive-odd` recomputations). On non-AVX-512, always `true`.
#[inline]
pub(crate) fn derive_odd_enabled() -> bool {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("LVM6_DERIVE_ODD").is_some_and(|v| v == "1"))
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
    {
        true
    }
}

/// Built only by [`Shape::new`], whose bounds the witness's raw writes rely on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    /// `log2` of the number of instances, at least 9.
    pub(crate) n_log: usize,
    /// Rounds between two committed states. Divides 24.
    pub(crate) depth: usize,
}

impl Shape {
    pub const fn new(n_instances: usize, depth: usize) -> Self {
        assert!(ROUNDS.is_multiple_of(depth), "depth must divide the round count");
        let n = if n_instances < BLOCK { BLOCK } else { n_instances };
        let n_log = n.next_power_of_two().ilog2() as usize;
        let shape = Self { n_log, depth };
        // The bound the raw writes rely on. Every size this crate derives is at most the
        // `2^stack_log` words of the committed block (`slots <= 2^slot_log`), so bounding that
        // one bounds them all; without it `slots * n` and `1 << stack_log` wrap, and a buffer
        // too small for the writes passes the checks that guard them.
        assert!(
            shape.stack_log() < usize::BITS as usize,
            "too many instances for one batch"
        );
        shape
    }

    pub const fn n_log(&self) -> usize {
        self.n_log
    }
    pub const fn depth(&self) -> usize {
        self.depth
    }
    pub const fn n(&self) -> usize {
        1 << self.n_log
    }
    pub const fn n_blocks(&self) -> usize {
        self.n() / BLOCK
    }
    pub const fn segments(&self) -> usize {
        ROUNDS / self.depth
    }
    pub const fn seg_log(&self) -> usize {
        self.segments().next_power_of_two().ilog2() as usize
    }
    /// Variables of a pack index: the instance index without its low four bits.
    pub(crate) const fn pack_vars(&self) -> usize {
        self.n_log - 4
    }
    /// Variables the layer sumcheck binds: a pack, then a segment.
    pub(crate) const fn y_vars(&self) -> usize {
        self.pack_vars() + self.seg_log()
    }
    /// Committed lanes per instance: the state each segment starts from.
    pub const fn slots(&self) -> usize {
        STATE_LANES * self.segments()
    }
    pub const fn slot_log(&self) -> usize {
        self.slots().next_power_of_two().ilog2() as usize
    }
    /// `log2` of the committed stack, in words.
    pub const fn stack_log(&self) -> usize {
        self.n_log + self.slot_log()
    }
    /// The round whose output segment `segment` claims after `step` layers.
    pub fn round(&self, segment: usize, step: usize) -> usize {
        self.depth * (segment + 1) - step
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ExtentLayout {
    Full25,
    Packed13,
    Rounds24,
}

impl ExtentLayout {
    #[inline(always)]
    fn n_rounds(self) -> usize {
        match self {
            Self::Full25 => ROUNDS + 1,
            Self::Packed13 => ROUNDS / 2 + 1,
            Self::Rounds24 => ROUNDS,
        }
    }

    #[inline(always)]
    fn slot_index(self, round: usize) -> Option<usize> {
        match self {
            Self::Full25 => Some(round),
            Self::Packed13 => packed_round_slot(round),
            Self::Rounds24 => round.checked_sub(1),
        }
    }
}

/// A run of blocks, round after round: block `first + i` of round `r` (the input state being
/// round 0) is at word `(idx * blocks + i) * BLOCK_LEN`.
pub struct Extent {
    first: usize,
    blocks: usize,
    layout: ExtentLayout,
    words: crate::big::Words,
}

/// Where one block of an [`Extent`] goes.
#[derive(Clone, Copy)]
pub struct Slot {
    base: SendPtr<u64>,
    stride: usize,
    layout: ExtentLayout,
}

#[inline(always)]
fn packed_round_slot(round: usize) -> Option<usize> {
    if round == 1 {
        Some(0)
    } else if round >= 2 && round % 2 == 0 {
        Some(round / 2)
    } else {
        None
    }
}

impl Extent {
    /// An extent for blocks `first .. first + blocks`, none of them written yet. A block is
    /// read only through a [`Witness`], whose builder vouches for the ones [`block`] wrote.
    pub fn new(first: usize, blocks: usize) -> Self {
        Self::alloc(first, blocks, ExtentLayout::Full25)
    }

    /// Packed extent storing only the 13 non-derived rounds (`1, 2, 4, ..., 24`).
    fn new_packed(first: usize, blocks: usize) -> Self {
        Self::alloc(first, blocks, ExtentLayout::Packed13)
    }

    /// Compact 24-round extent storing rounds `1..=24` (omits unused round 0 for tree witnesses).
    pub(crate) fn new_rounds24(first: usize, blocks: usize) -> Self {
        Self::alloc(first, blocks, ExtentLayout::Rounds24)
    }

    /// Packed extent storing only the 13 non-derived rounds (`1, 2, 4, ..., 24`).
    pub(crate) fn new_packed_pub(first: usize, blocks: usize) -> Self {
        Self::new_packed(first, blocks)
    }

    fn alloc(first: usize, blocks: usize, layout: ExtentLayout) -> Self {
        // A wrapped length would leave `slot`'s offsets past the buffer.
        assert!(first.checked_add(blocks).is_some(), "an extent's blocks are indexable");
        let len = blocks
            .checked_mul(layout.n_rounds() * BLOCK_LEN)
            .expect("an extent's words fit in memory");
        // SAFETY: nothing reads a block that `Witness::from_extents` was not told is written.
        let words = unsafe { crate::big::Words::uninit(len) };
        Self { first, blocks, layout, words }
    }

    pub fn end(&self) -> usize {
        self.first + self.blocks
    }

    /// The slot of block `g`, which must be one of this extent's. Slots of distinct blocks
    /// are disjoint.
    pub fn slot(&mut self, g: usize) -> Slot {
        assert!((self.first..self.end()).contains(&g));
        Slot {
            // SAFETY: the block's first round lies in the buffer.
            base: SendPtr(unsafe { self.words.as_mut_ptr().add((g - self.first) * BLOCK_LEN) }),
            stride: self.blocks * BLOCK_LEN,
            layout: self.layout,
        }
    }

    fn round(&self, round: usize, g: usize) -> &[u64] {
        let idx = self.layout.slot_index(round).expect("stored round in extent");
        &self.words[(idx * self.blocks + g - self.first) * BLOCK_LEN..][..BLOCK_LEN]
    }
}

pub struct Witness {
    pub shape: Shape,
    /// The first `written` blocks of the batch, in order. The others are all `padding`.
    extents: Vec<Extent>,
    // A full sponge may have interior all-zero input blocks. These share
    // one physical block in the extent, but keep their logical row numbers.
    zero_blocks: u64,
    written: usize,
    padding: Option<Extent>,
    /// `derive-odd`: the written blocks' layers `3, 5, …, 23` are not stored; [`Self::layer_in`] makes each from
    /// the layer before it.
    derived: bool,
}

/// `derive-odd`: the rounds whose layers the tree's witness does not store, the odd ones from 3 on. Round 1 is
/// stored, its round before being the input, which the tree's witness does not keep.
fn derived_round(round: usize) -> bool {
    round >= 3 && round % 2 == 1
}

/// Hoisted ABBA toggle (`LVM6_PACK20_POOL=1|0`, default `0`) for Pack v20 (`079B P14-3`): bounded pooling + `uninit_vec` for [`LayerScratch`].
#[inline]
fn pack20_pool_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LVM6_PACK20_POOL")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    })
}

/// Reusable `102.4 KiB` `Vec<Word>` slab pool for [`LayerScratch`] (`state` and `out`), eliminating
/// `~620 MiB` of `alloc_zeroed`/`dealloc` churn across 384 layers (`next_layer` overwrites every entry).
static LAYER_SCRATCH_POOL: std::sync::Mutex<Vec<Vec<Word>>> = std::sync::Mutex::new(Vec::new());
const LAYER_SCRATCH_POOL_KEEP: usize = 64;

/// A task's buffers for [`Witness::layer_in`], allocated on first use: the layer made, and without AVX-512 the
/// state between.
#[derive(Default)]
pub struct LayerScratch {
    state: Vec<Word>,
    out: Vec<Word>,
}

impl Drop for LayerScratch {
    fn drop(&mut self) {
        if !pack20_pool_enabled() {
            return;
        }
        let out = std::mem::take(&mut self.out);
        let state = std::mem::take(&mut self.state);
        if out.len() == BITS || state.len() == BITS {
            let mut pool = LAYER_SCRATCH_POOL.lock().unwrap();
            if out.len() == BITS && pool.len() < LAYER_SCRATCH_POOL_KEEP {
                pool.push(out);
            }
            if state.len() == BITS && pool.len() < LAYER_SCRATCH_POOL_KEEP {
                pool.push(state);
            }
        }
    }
}

impl LayerScratch {
    #[inline]
    fn take_slab() -> Vec<Word> {
        if pack20_pool_enabled() {
            if let Some(v) = LAYER_SCRATCH_POOL.lock().unwrap().pop() {
                return v;
            }
            // SAFETY: `[u64; BLOCK_WORDS]` is plain and `next_layer` overwrites all `BITS` entries before reading.
            return unsafe { primitives::uninit_vec(BITS) };
        }
        vec![[0; BLOCK_WORDS]; BITS]
    }

    fn buffers(&mut self, state: bool) -> (&mut [Word], &mut [Word]) {
        if self.out.is_empty() {
            self.out = Self::take_slab();
        }
        if state && self.state.is_empty() {
            self.state = Self::take_slab();
        }
        (&mut self.state, &mut self.out)
    }
}

/// Layer `round` of a block from its layer `round - 1`, `prev`: [`block_from`]'s `chi` and `iota` of round
/// `round - 1`, then round `round`'s `linear`.
#[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
fn next_layer(prev: &[u64], round: usize, state: &mut [Word], out: &mut [Word]) {
    let prev: &[Word] = prev.as_chunks::<BLOCK_WORDS>().0;
    for lane in 0..STATE_LANES {
        let (a, b, c) = (64 * lane, along(64 * lane, 1), along(64 * lane, 2));
        let flat = |at: usize| -> &[u64] { prev[at..at + 64].as_flattened() };
        let (ua, ub, uc) = (flat(a), flat(b), flat(c));
        for (k, s) in state[a..a + 64].as_flattened_mut().iter_mut().enumerate() {
            *s = ua[k] ^ (!ub[k] & uc[k]);
        }
    }
    for z in (0..64).filter(|z| RC[round - 2] >> z & 1 == 1) {
        state[z] = state[z].map(|w| !w);
    }
    linear(state, out, xor);
}

/// [`next_layer`] with AVX-512F, a position's eight words to a register: `[z][y][x]` sweep 1 computes
/// `chi` + `iota` into contiguous `state[25 * z + 5 * y + x]` while accumulating each slice's 5 column
/// parities in 5 ZMM registers (`c[z]` written once, no 20 KiB zero-init or RMW), then `[z][y][x]` sweep 2
/// computes `theta`'s `d[0..5]` in 5 ZMM registers per `z` (eliminating the 20 KiB `d` array) and stores
/// rotated by `rho` into their `pi` lanes.
#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
fn next_layer(prev: &[u64], round: usize, state: &mut [Word], out: &mut [Word]) {
    use core::arch::x86_64::*;

    use primitives::hash::{PI, RHO};
    assert!(prev.len() >= BITS * BLOCK_WORDS && state.len() >= BITS && out.len() >= BITS);
    let rc = RC[round - 2];
    // SAFETY: AVX-512F is enabled at compile time (cfg); every position read or written is below `BITS`, inside
    // `prev`, `state` and `out` (asserted), and an unaligned load or store reads or writes its eight words.
    unsafe {
        let p = prev.as_ptr();
        let sp = state.as_mut_ptr().cast::<u64>();
        let op = out.as_mut_ptr().cast::<u64>();
        let mut c = [core::mem::MaybeUninit::<[__m512i; 5]>::uninit(); 64];
        for (z, cz) in c.iter_mut().enumerate() {
            // Unroll `y = 0` to seed `col` directly and fold `iota` without branching inside `y = 1..5`.
            let v0: [__m512i; 5] =
                std::array::from_fn(|x| _mm512_loadu_si512(p.add(BLOCK_WORDS * (64 * x + z)).cast()));
            let mut col: [__m512i; 5] =
                std::array::from_fn(|x| _mm512_ternarylogic_epi64::<0xD2>(v0[x], v0[(x + 1) % 5], v0[(x + 2) % 5]));
            if rc >> z & 1 == 1 {
                col[0] = _mm512_ternarylogic_epi64::<0x55>(col[0], col[0], col[0]);
            }
            let sz_base = 25 * z;
            for x in 0..5 {
                _mm512_storeu_si512(sp.add(BLOCK_WORDS * (sz_base + x)).cast(), col[x]);
            }
            for y in 1..5 {
                let row = 5 * y;
                let v: [__m512i; 5] =
                    std::array::from_fn(|x| _mm512_loadu_si512(p.add(BLOCK_WORDS * (64 * (x + row) + z)).cast()));
                for x in 0..5 {
                    let sx = _mm512_ternarylogic_epi64::<0xD2>(v[x], v[(x + 1) % 5], v[(x + 2) % 5]);
                    col[x] = _mm512_xor_si512(col[x], sx);
                    _mm512_storeu_si512(sp.add(BLOCK_WORDS * (sz_base + row + x)).cast(), sx);
                }
            }
            cz.write(col);
        }
        // SAFETY: the loop above initialized every `c[z]` for `z in 0..64`.
        let c: &[[__m512i; 5]; 64] = &*c.as_ptr().cast();
        for z in 0..64 {
            let zp = (z + 63) & 63;
            let d: [__m512i; 5] = std::array::from_fn(|x| _mm512_xor_si512(c[z][(x + 4) % 5], c[zp][(x + 1) % 5]));
            let sz_base = 25 * z;
            for y in 0..5 {
                let row = 5 * y;
                for x in 0..5 {
                    let s = _mm512_loadu_si512(sp.add(BLOCK_WORDS * (sz_base + row + x)).cast());
                    let lane = x + row;
                    let at = 64 * PI[lane] + ((z + RHO[lane] as usize) & 63);
                    _mm512_storeu_si512(op.add(BLOCK_WORDS * at).cast(), _mm512_xor_si512(s, d[x]));
                }
            }
        }
    }
}

/// Transpose a 64 by 64 bit matrix: bit `c` of row `r` becomes bit `r` of row `c`.
#[inline]
pub(crate) fn transpose64(a: &mut [u64; 64]) {
    cfg_select! {
        all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512vbmi",
            target_feature = "gfni"
        ) => {
            // SAFETY: the features are enabled at compile time.
            unsafe { x86::transpose64(a) }
        }
        all(target_arch = "x86_64", target_feature = "avx2") => {
            // SAFETY: the feature is enabled at compile time.
            unsafe { avx2::transpose64(a) }
        }
        target_arch = "aarch64" => {
            // SAFETY: aarch64 always has NEON.
            unsafe { neon::transpose64(a) }
        }
        _ => transpose64_portable(a),
    }
}

pub fn transpose64_portable(a: &mut [u64; 64]) {
    let mut j = 32;
    let mut mask = 0x0000_0000_ffff_ffffu64;
    while j != 0 {
        for k in (0..64).filter(|k| k & j == 0) {
            let t = ((a[k] >> j) ^ a[k + j]) & mask;
            a[k + j] ^= t;
            a[k] ^= t << j;
        }
        j >>= 1;
        mask ^= mask << j;
    }
}

type Word = [u64; BLOCK_WORDS];

fn xor(a: Word, b: Word) -> Word {
    std::array::from_fn(|i| a[i] ^ b[i])
}

/// AVX-512 `pi(rho(theta(a)))` over 1600 bit-sliced positions of 8-word (64-byte) blocks.
/// Equivalent to `primitives::hash::positions::linear(a, out, xor)`.
#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
#[inline]
unsafe fn linear_w8_avx512(a: &[Word], out: &mut [Word]) {
    use core::arch::x86_64::*;
    const RHO: [usize; 25] = [0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14];
    const PI: [usize; 25] = [0, 10, 20, 5, 15, 16, 1, 11, 21, 6, 7, 17, 2, 12, 22, 23, 8, 18, 3, 13, 14, 24, 9, 19, 4];
    debug_assert!(a.len() >= BITS && out.len() >= BITS);
    unsafe {
        let ap = a.as_ptr().cast::<__m512i>();
        let op = out.as_mut_ptr().cast::<__m512i>();
        let mut c = [core::mem::MaybeUninit::<__m512i>::uninit(); 5 * 64];
        for x in 0..5 {
            for z in 0..64 {
                let p = ap.add(64 * x + z);
                let t = _mm512_ternarylogic_epi64::<0x96>(
                    _mm512_loadu_si512(p),
                    _mm512_loadu_si512(p.add(320)),
                    _mm512_loadu_si512(p.add(640)),
                );
                c[64 * x + z].write(_mm512_ternarylogic_epi64::<0x96>(
                    t,
                    _mm512_loadu_si512(p.add(960)),
                    _mm512_loadu_si512(p.add(1280)),
                ));
            }
        }
        let c = &*c.as_ptr().cast::<[__m512i; 5 * 64]>();
        let mut d = [core::mem::MaybeUninit::<__m512i>::uninit(); 5 * 64];
        for x in 0..5 {
            let cm = 64 * ((x + 4) % 5);
            let cp = 64 * ((x + 1) % 5);
            d[64 * x].write(_mm512_xor_si512(c[cm], c[cp + 63]));
            for z in 1..64 {
                d[64 * x + z].write(_mm512_xor_si512(c[cm + z], c[cp + z - 1]));
            }
        }
        let d = &*d.as_ptr().cast::<[__m512i; 5 * 64]>();
        for l in 0..25 {
            let al = ap.add(64 * l);
            let dl = 64 * (l % 5);
            let o = op.add(64 * PI[l]);
            let r = RHO[l];
            for z in 0..64 {
                _mm512_storeu_si512(
                    o.add((z + r) & 63),
                    _mm512_xor_si512(_mm512_loadu_si512(al.add(z)), d[dl + z]),
                );
            }
        }
    }
}

/// Run one block of instances, padded with all-zero inputs, and write its input state and the
/// state each round applies `chi` to, all sliced, into `slot` if there is one.
///
/// `commit(slot, w, lanes)` receives lane `slot % 25` of the state after `depth * (slot / 25)`
/// rounds, for instances `64 * w ..` of the block: every state a segment starts from, the output
/// not being committed. With no slot, the run ends at the last committed state.
///
/// # Safety
/// `slot`, if any, is a slot of a live [`Extent`] that no other call is writing.
pub unsafe fn block(
    depth: usize,
    inputs: &[[u64; STATE_LANES]],
    slot: Option<Slot>,
    commit: impl FnMut(usize, usize, &[u64; 64]),
) {
    // SAFETY: forwarded to the caller.
    unsafe { block_from(depth, inputs, slot, true, true, commit) }
}

/// lvm6 `no-input-round`: [`block`] that, with `input` false, neither stores the input state (round 0 of the
/// slot) nor hands its lanes (slots `0..25`) to `commit`. For a witness read only by the layer sumchecks
/// (rounds `1..=24`) whose committed column skips those slots (`Column::placed` with `skip = 25`): every word
/// anything reads is the same.
///
/// `derive-odd`: with `odd` false, neither are the odd rounds from 3 on ([`derived_round`]): the layers read them
/// through [`Witness::layer_in`], which makes them from the round before.
///
/// # Safety
/// As [`block`]; with `input` false, nothing reads round 0 of `slot`, and with `odd` false, nothing reads a
/// [`derived_round`] of it.
#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
fn with_state_pair<R>(f: impl FnOnce(&mut Vec<Word>, &mut Vec<Word>) -> R) -> R {
    use std::cell::RefCell;
    thread_local! {
        static PAIR: RefCell<(Vec<Word>, Vec<Word>)> = const { RefCell::new((Vec::new(), Vec::new())) };
    }
    PAIR.with(|cell| {
        let mut guard = cell.borrow_mut();
        let (state, u) = &mut *guard;
        if state.len() < BITS {
            state.resize(BITS, [0u64; BLOCK_WORDS]);
        }
        if u.len() < BITS {
            u.resize(BITS, [0u64; BLOCK_WORDS]);
        }
        f(state, u)
    })
}

/// Inline 4x-unrolled 64-byte ZMM zeroing for `u64` slices with an empty asm barrier defeating LLVM
/// LoopIdiomRecognize (`vzeroupper; callq memset`), with portable fallback on `v2`/`v4p`.
#[inline(always)]
fn zero_u64_inline(dst: &mut [u64]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    {
        use core::arch::x86_64::{__m512i, _mm512_setzero_si512, _mm512_storeu_si512};
        // SAFETY: `dst` is valid for `dst.len()` writable `u64`s and `avx512f` is enabled.
        unsafe {
            let z = _mm512_setzero_si512();
            let mut p = dst.as_mut_ptr();
            let mut n = dst.len();
            while n >= 32 {
                let zp = p.cast::<__m512i>();
                _mm512_storeu_si512(zp, z);
                _mm512_storeu_si512(zp.add(1), z);
                _mm512_storeu_si512(zp.add(2), z);
                _mm512_storeu_si512(zp.add(3), z);
                core::arch::asm!("", options(nostack, preserves_flags));
                p = p.add(32);
                n -= 32;
            }
            while n >= 8 {
                _mm512_storeu_si512(p.cast::<__m512i>(), z);
                core::arch::asm!("", options(nostack, preserves_flags));
                p = p.add(8);
                n -= 8;
            }
            while n > 0 {
                p.write(0);
                p = p.add(1);
                n -= 1;
            }
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
    {
        dst.fill(0);
    }
}

/// Inline 8×64-byte ZMM copy for 64-word (`512 B`) slices with an empty asm barrier defeating
/// `vzeroupper; callq memcpy`, with portable fallback on `v2`/`v4p`.
#[inline(always)]
fn copy_64_u64_inline(dst: &mut [u64], src: &[u64]) {
    debug_assert_eq!(dst.len(), 64);
    debug_assert_eq!(src.len(), 64);
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    {
        use core::arch::x86_64::{__m512i, _mm512_loadu_si512, _mm512_storeu_si512};
        // SAFETY: `dst` and `src` are disjoint valid slices of 64 `u64`s (`512 B`) and `avx512f` is enabled.
        unsafe {
            let sp = src.as_ptr().cast::<__m512i>();
            let dp = dst.as_mut_ptr().cast::<__m512i>();
            let v0 = _mm512_loadu_si512(sp);
            let v1 = _mm512_loadu_si512(sp.add(1));
            let v2 = _mm512_loadu_si512(sp.add(2));
            let v3 = _mm512_loadu_si512(sp.add(3));
            _mm512_storeu_si512(dp, v0);
            _mm512_storeu_si512(dp.add(1), v1);
            _mm512_storeu_si512(dp.add(2), v2);
            _mm512_storeu_si512(dp.add(3), v3);
            let v4 = _mm512_loadu_si512(sp.add(4));
            let v5 = _mm512_loadu_si512(sp.add(5));
            let v6 = _mm512_loadu_si512(sp.add(6));
            let v7 = _mm512_loadu_si512(sp.add(7));
            _mm512_storeu_si512(dp.add(4), v4);
            _mm512_storeu_si512(dp.add(5), v5);
            _mm512_storeu_si512(dp.add(6), v6);
            _mm512_storeu_si512(dp.add(7), v7);
            core::arch::asm!("", options(nostack, preserves_flags));
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
    {
        dst.copy_from_slice(src);
    }
}

/// Hoisted ABBA toggle (`LVM6_PACK20_SPARSE_R1=1|0`, default `0`) for Pack v20 (`079B P14-4`): sparse Round-1 Keccak skipping 15-19 zero lanes
/// and eliminating `~600 MiB` of dead `zero_u64_inline(state[end..])` writes.
#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
#[inline]
fn pack20_sparse_r1_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LVM6_PACK20_SPARSE_R1")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    })
}

/// Fused sparse Round-1 Keccak (`theta + rho + pi` -> NT-store `dst`, `chi + iota(RC[0])` -> `u`) for
/// zero-padded raw inputs with `K` (`4` leaf or `8` node) full input columns (`state[0..8 + 64 * K]` populated;
/// `state[8 + 64 * K..]` is NEVER read or zeroed). Pad bits live at `(lane = K, z = 8)` and `(lane = 16, z = 63)`.
#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
#[inline(never)]
unsafe fn sparse_round1_k_avx512<const K: usize>(state: &[Word], u: &mut [Word], dst: *mut u64) {
    use core::arch::x86_64::*;

    const RHO: [usize; 25] = [
        0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14,
    ];
    const PI: [usize; 25] = [
        0, 10, 20, 5, 15, 16, 1, 11, 21, 6, 7, 17, 2, 12, 22, 23, 8, 18, 3, 13, 14, 24, 9, 19, 4,
    ];
    const INV_PI: [usize; 25] = [
        0, 6, 12, 18, 24, 3, 9, 10, 16, 22, 1, 7, 13, 19, 20, 4, 5, 11, 17, 23, 2, 8, 14, 15, 21,
    ];
    const {
        assert!(K == 4 || K == 8);
        assert!(RC[0] == 1);
        let mut i = 0;
        while i < 25 {
            assert!(PI[INV_PI[i]] == i);
            i += 1;
        }
    };
    debug_assert!(state.len() >= 8 + 64 * K && u.len() >= BITS && (dst as usize).is_multiple_of(64));

    // SAFETY: AVX-512F is enabled at compile time (cfg); `dst` is 64B-aligned with `BITS` 64B entries,
    // `state[0..8 + 64 * K]` is readable, and `u[0..BITS]` is writable.
    unsafe {
        let sp = state.as_ptr().cast::<__m512i>();
        let up = u.as_mut_ptr().cast::<__m512i>();
        let dp = dst.cast::<__m512i>();
        let zero = _mm512_setzero_si512();
        let ones = _mm512_set1_epi64(-1);

        // 1. Sparse column parities `c[5][64]` touching ONLY active lanes `0..=K` and pad bit `(16, 63)`.
        let mut c = [core::mem::MaybeUninit::<__m512i>::uninit(); 5 * 64];
        if K == 4 {
            for x in 0..4 {
                for z in 0..64 {
                    c[64 * x + z].write(_mm512_loadu_si512(sp.add(64 * x + z)));
                }
            }
            // Lane 16 (x = 1, y = 3), z = 63 has pad bit `!0`.
            let c1_63 = c[64 + 63].assume_init();
            c[64 + 63].write(_mm512_xor_si512(c1_63, ones));
            // Lane 4 (x = 4, y = 0): z = 0..8 active, z = 8 pad `!0`, z = 9..64 zero.
            for z in 0..8 {
                c[64 * 4 + z].write(_mm512_loadu_si512(sp.add(256 + z)));
            }
            c[64 * 4 + 8].write(ones);
            for z in 9..64 {
                c[64 * 4 + z].write(zero);
            }
        } else {
            // K == 8: active lanes 0..8 full, lane 8 (x=3, y=1) z=0..8 + pad z=8, lane 16 (x=1, y=3) pad z=63.
            for x in 0..3 {
                for z in 0..64 {
                    let a = _mm512_loadu_si512(sp.add(64 * x + z));
                    let b = _mm512_loadu_si512(sp.add(64 * (x + 5) + z));
                    c[64 * x + z].write(_mm512_xor_si512(a, b));
                }
            }
            let c1_63 = c[64 + 63].assume_init();
            c[64 + 63].write(_mm512_xor_si512(c1_63, ones));
            for z in 0..8 {
                let a = _mm512_loadu_si512(sp.add(64 * 3 + z));
                let b = _mm512_loadu_si512(sp.add(64 * 8 + z));
                c[64 * 3 + z].write(_mm512_xor_si512(a, b));
            }
            c[64 * 3 + 8].write(_mm512_xor_si512(_mm512_loadu_si512(sp.add(64 * 3 + 8)), ones));
            for z in 9..64 {
                c[64 * 3 + z].write(_mm512_loadu_si512(sp.add(64 * 3 + z)));
            }
            for z in 0..64 {
                c[64 * 4 + z].write(_mm512_loadu_si512(sp.add(64 * 4 + z)));
            }
        }
        let c = &*c.as_ptr().cast::<[__m512i; 5 * 64]>();

        // 2. Theta sheet `d[5][64]`.
        let mut d = [core::mem::MaybeUninit::<__m512i>::uninit(); 5 * 64];
        for x in 0..5 {
            let cm = 64 * ((x + 4) % 5);
            let cp = 64 * ((x + 1) % 5);
            d[64 * x].write(_mm512_xor_si512(c[cm], c[cp + 63]));
            for z in 1..64 {
                d[64 * x + z].write(_mm512_xor_si512(c[cm + z], c[cp + z - 1]));
            }
        }
        let d = &*d.as_ptr().cast::<[__m512i; 5 * 64]>();

        // 3. Fused `theta + rho + pi` -> NT-store `dst`, + `chi + iota(RC[0])` -> `u`, row by row.
        for y_out in 0..5 {
            let row_base = 5 * y_out;
            let in_lanes = [
                INV_PI[row_base],
                INV_PI[row_base + 1],
                INV_PI[row_base + 2],
                INV_PI[row_base + 3],
                INV_PI[row_base + 4],
            ];
            for z in 0..64 {
                let mut lin = [zero; 5];
                for x_out in 0..5 {
                    let in_l = in_lanes[x_out];
                    let z_in = (z + 64 - RHO[in_l]) & 63;
                    let d_val = d[64 * (in_l % 5) + z_in];
                    let val = if in_l < K {
                        _mm512_xor_si512(_mm512_loadu_si512(sp.add(64 * in_l + z_in)), d_val)
                    } else if in_l == K {
                        if z_in < 8 {
                            _mm512_xor_si512(_mm512_loadu_si512(sp.add(64 * K + z_in)), d_val)
                        } else if z_in == 8 {
                            _mm512_xor_si512(d_val, ones)
                        } else {
                            d_val
                        }
                    } else if in_l == 16 && z_in == 63 {
                        _mm512_xor_si512(d_val, ones)
                    } else {
                        d_val
                    };
                    lin[x_out] = val;
                    _mm512_stream_si512(dp.add(64 * (row_base + x_out) + z), val);
                }
                for x_out in 0..5 {
                    let mut ch = _mm512_ternarylogic_epi64::<0xD2>(
                        lin[x_out],
                        lin[(x_out + 1) % 5],
                        lin[(x_out + 2) % 5],
                    );
                    if y_out == 0 && x_out == 0 && z == 0 {
                        ch = _mm512_xor_si512(ch, ones);
                    }
                    _mm512_storeu_si512(up.add(64 * (row_base + x_out) + z), ch);
                }
            }
        }
    }
}

/// First 12 rounds from four or eight raw bit columns, bypassing padded AoS construction.
#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
pub(crate) unsafe fn tree_prefix(
    raw: &[u64],
    slot: Slot,
    mut emit: impl FnMut(usize, usize, &[u64; 64]),
) {
    debug_assert_eq!(slot.layout, ExtentLayout::Rounds24);
    let k = raw.len() / BLOCK;
    assert!(matches!(k, 4 | 8) && raw.len() == k * BLOCK);
    with_state_pair(|state, u| {
        let tag = if k == 4 { super::tree::TAG_ITEM } else { super::tree::TAG_NODE };
        for z in 0..8 {
            state[z] = [0u64.wrapping_sub(u64::from((tag >> z) & 1)); BLOCK_WORDS];
        }
        let mut rows = [0u64; 64];
        for (c, col) in raw.chunks_exact(BLOCK).enumerate() {
            for (w, src) in col.chunks_exact(64).enumerate() {
                copy_64_u64_inline(&mut rows, src);
                transpose64(&mut rows);
                for z in 0..64 {
                    state[8 + 64 * c + z][w] = rows[z];
                }
            }
        }
        let start_round = if pack20_sparse_r1_enabled() {
            let dst = slot.base.0;
            debug_assert!((dst as usize).is_multiple_of(64));
            if k == 4 {
                unsafe { sparse_round1_k_avx512::<4>(state, u, dst) };
            } else {
                unsafe { sparse_round1_k_avx512::<8>(state, u, dst) };
            }
            std::mem::swap(state, u);
            2
        } else {
            let end = 8 + 64 * k;
            zero_u64_inline(state[end..].as_flattened_mut());
            state[end] = [!0; BLOCK_WORDS];
            state[16 * 64 + 63] = [!0; BLOCK_WORDS];
            1
        };
        for round in start_round..=12 {
            let dst = unsafe { slot.base.add((round - 1) * slot.stride) };
            debug_assert!((dst as usize).is_multiple_of(64));
            unsafe {
                rf_fused_round(state.as_ptr().cast(), u.as_mut_ptr().cast(), dst);
            }
            let mut m = RC[round - 1];
            while m != 0 {
                let z = m.trailing_zeros() as usize;
                m &= m - 1;
                u[z] = u[z].map(|w| !w);
            }
            std::mem::swap(state, u);
            if round != 12 {
                continue;
            }
            for lane in 0..STATE_LANES {
                for w in 0..BLOCK_WORDS {
                    for z in 0..64 {
                        rows[z] = state[64 * lane + z][w];
                    }
                    transpose64(&mut rows);
                    emit(lane, w, &rows);
                }
            }
        }
    });
}

/// Rounds `1..=12` of a tree block (`Rounds24` on AVX-512), writing rounds `1..=12` into `slot` and
/// post-round-12 middle lanes via `commit_mid(lane, w, words64)`. Call [`TreeFill`] afterwards to fill
/// rounds `13..=24` from the middle lanes stored in `stack[MID * n..]`.
#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
pub(crate) unsafe fn block_rounds_1_to_12(
    inputs: &[[u64; STATE_LANES]],
    slot: Slot,
    mut commit_mid: impl FnMut(usize, usize, &[u64; 64]),
) {
    debug_assert_eq!(slot.layout, ExtentLayout::Rounds24);
    with_state_pair(|state, u| {
        let mut rows = [0u64; 64];
        for lane in 0..STATE_LANES {
            for w in 0..BLOCK_WORDS {
                for (i, row) in rows.iter_mut().enumerate() {
                    *row = inputs.get(64 * w + i).map_or(0, |x| x[lane]);
                }
                transpose64(&mut rows);
                for z in 0..64 {
                    state[64 * lane + z][w] = rows[z];
                }
            }
        }
        for round in 1..=12 {
            let dst = unsafe { slot.base.add((round - 1) * slot.stride) };
            debug_assert!((dst as usize).is_multiple_of(64));
            unsafe {
                rf_fused_round(state.as_ptr().cast(), u.as_mut_ptr().cast(), dst);
            }
            let mut m = RC[round - 1];
            while m != 0 {
                let z = m.trailing_zeros() as usize;
                m &= m - 1;
                u[z] = u[z].map(|w| !w);
            }
            std::mem::swap(state, u);
        }
        for lane in 0..STATE_LANES {
            for w in 0..BLOCK_WORDS {
                for z in 0..64 {
                    rows[z] = state[64 * lane + z][w];
                }
                transpose64(&mut rows);
                commit_mid(lane, w, &rows);
            }
        }
    });
}

/// Rounds `13..=24` of a tree block (`Rounds24` on AVX-512), reading post-round-12 lanes directly from
/// `mid_stack` (`stack[MID * n..]`) without an intermediate staging buffer.
#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
unsafe fn block_rounds_13_to_24(mid_stack: *const u64, n: usize, row_base: usize, slot: Slot) {
    debug_assert_eq!(slot.layout, ExtentLayout::Rounds24);
    with_state_pair(|state, u| {
        let mut rows = [0u64; 64];
        for lane in 0..STATE_LANES {
            for w in 0..BLOCK_WORDS {
                unsafe {
                    std::ptr::copy_nonoverlapping(mid_stack.add(lane * n + row_base + 64 * w), rows.as_mut_ptr(), 64);
                }
                transpose64(&mut rows);
                for z in 0..64 {
                    state[64 * lane + z][w] = rows[z];
                }
            }
        }
        for round in 13..=ROUNDS {
            let dst = unsafe { slot.base.add((round - 1) * slot.stride) };
            debug_assert!((dst as usize).is_multiple_of(64));
            unsafe {
                rf_fused_round(state.as_ptr().cast(), u.as_mut_ptr().cast(), dst);
            }
            if round < ROUNDS {
                let mut m = RC[round - 1];
                while m != 0 {
                    let z = m.trailing_zeros() as usize;
                    m &= m - 1;
                    u[z] = u[z].map(|w| !w);
                }
                std::mem::swap(state, u);
            }
        }
    });
}

/// Rounds `1..=24` of a zero-midstate tree block (`Rounds24` on AVX-512), reading raw input columns
/// directly from `raw_stack` (`stack[0 .. 8 * n]`, 4 columns for leaves `row_base >= n/2` and 8 columns
/// for parents `row_base < n/2`). Eliminates all committed midstate writes/reads and lets ALL 24 rounds
/// overlap with `commit0` inside [`TreeFill`].
#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
unsafe fn block_rounds_1_to_24_from_raw(raw_stack: *const u64, n: usize, row_base: usize, slot: Slot) {
    debug_assert_eq!(slot.layout, ExtentLayout::Rounds24);
    let leaf = row_base >= n / 2;
    let k = if leaf { 4 } else { 8 };
    let tag = if leaf { super::tree::TAG_ITEM } else { super::tree::TAG_NODE };
    with_state_pair(|state, u| {
        for z in 0..8 {
            state[z] = [0u64.wrapping_sub(u64::from((tag >> z) & 1)); BLOCK_WORDS];
        }
        let mut rows = [0u64; 64];
        for c in 0..k {
            for w in 0..BLOCK_WORDS {
                unsafe {
                    std::ptr::copy_nonoverlapping(raw_stack.add(c * n + row_base + 64 * w), rows.as_mut_ptr(), 64);
                }
                transpose64(&mut rows);
                for z in 0..64 {
                    state[8 + 64 * c + z][w] = rows[z];
                }
            }
        }
        let start_round = if pack20_sparse_r1_enabled() {
            let dst = slot.base.0;
            debug_assert!((dst as usize).is_multiple_of(64));
            if k == 4 {
                unsafe { sparse_round1_k_avx512::<4>(state, u, dst) };
            } else {
                unsafe { sparse_round1_k_avx512::<8>(state, u, dst) };
            }
            std::mem::swap(state, u);
            2
        } else {
            let end = 8 + 64 * k;
            zero_u64_inline(state[end..].as_flattened_mut());
            state[end] = [!0; BLOCK_WORDS];
            state[16 * 64 + 63] = [!0; BLOCK_WORDS];
            1
        };
        for round in start_round..=ROUNDS {
            let dst = unsafe { slot.base.add((round - 1) * slot.stride) };
            debug_assert!((dst as usize).is_multiple_of(64));
            unsafe {
                rf_fused_round(state.as_ptr().cast(), u.as_mut_ptr().cast(), dst);
            }
            if round < ROUNDS {
                let mut m = RC[round - 1];
                while m != 0 {
                    let z = m.trailing_zeros() as usize;
                    m &= m - 1;
                    u[z] = u[z].map(|w| !w);
                }
                std::mem::swap(state, u);
            }
        }
    });
}

/// Deferred tree witness generator that runs concurrently with `commit0` and finishes any remaining
/// blocks cooperatively on the thread pool via [`Self::claim_all`]:
/// - `from_raw = false`: computes rounds `13..=24` from committed midstate `stack[MID * n..]` (`D = 12, S = 2`).
/// - `from_raw = true`: computes ALL rounds `1..=24` from raw tree inputs `stack[0 .. 8 * n]` (Strike 2B `D = 24, S = 1`).
pub struct TreeFill {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    slots: Vec<Slot>,
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    mid_stack: SendPtr<u64>,
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    n: usize,
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    from_raw: bool,
    written: usize,
    next: std::sync::atomic::AtomicUsize,
}

impl TreeFill {
    pub fn empty() -> Self {
        Self {
            #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
            slots: Vec::new(),
            #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
            mid_stack: SendPtr(std::ptr::null_mut()),
            #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
            n: 0,
            #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
            from_raw: false,
            written: 0,
            next: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    #[allow(dead_code)]
    pub(crate) fn new(slots: Vec<Slot>, mid_stack: *const u64, n: usize) -> Self {
        let written = slots.len();
        Self {
            slots,
            mid_stack: SendPtr(mid_stack.cast_mut()),
            n,
            from_raw: false,
            written,
            next: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    #[allow(dead_code)]
    pub(crate) fn new_from_raw(slots: Vec<Slot>, raw_stack: *const u64, n: usize) -> Self {
        let written = slots.len();
        Self {
            slots,
            mid_stack: SendPtr(raw_stack.cast_mut()),
            n,
            from_raw: true,
            written,
            next: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    pub fn is_done(&self) -> bool {
        self.next.load(std::sync::atomic::Ordering::Relaxed) >= self.written
    }

    /// Claim and execute blocks until all `written` blocks have their deferred rounds populated.
    pub fn run_until_done(&self) {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
        {
            let mut ran = false;
            loop {
                let g = self.next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if g >= self.written {
                    break;
                }
                ran = true;
                // SAFETY: `g` is claimed exclusively; `mid_stack` (`raw_stack` or `mid_stack`) and `slots[g]` outlive `TreeFill`.
                unsafe {
                    if self.from_raw {
                        block_rounds_1_to_24_from_raw(self.mid_stack.0.cast_const(), self.n, g << 9, self.slots[g]);
                    } else {
                        block_rounds_13_to_24(self.mid_stack.0.cast_const(), self.n, g << 9, self.slots[g]);
                    }
                }
            }
            if ran {
                unsafe { core::arch::x86_64::_mm_sfence() };
            }
        }
    }

    /// Finish any remaining blocks in parallel on the thread pool (caller must also join any background thread).
    pub fn claim_all(&self) {
        if !self.is_done() {
            parallel::for_each(parallel::num_threads(), |_| self.run_until_done());
        }
    }
}

unsafe fn block_from(
    depth: usize,
    inputs: &[[u64; STATE_LANES]],
    slot: Option<Slot>,
    input: bool,
    odd: bool,
    commit: impl FnMut(usize, usize, &[u64; 64]),
) {
    unsafe { block_from_core(depth, inputs, slot, input, odd, false, commit, |_, _, _| {}) }
}

/// Tree-witness block generation (`input = false`) that also emits post-round-24 output lanes
/// `(lane, w, words64)` directly from the final round state without a second Keccak pass.
pub(crate) unsafe fn block_from_with_output(
    depth: usize,
    inputs: &[[u64; STATE_LANES]],
    slot: Option<Slot>,
    odd: bool,
    commit: impl FnMut(usize, usize, &[u64; 64]),
    on_output: impl FnMut(usize, usize, &[u64; 64]),
) {
    unsafe { block_from_core(depth, inputs, slot, false, odd, true, commit, on_output) }
}

unsafe fn block_from_core(
    depth: usize,
    inputs: &[[u64; STATE_LANES]],
    slot: Option<Slot>,
    input: bool,
    odd: bool,
    emit_output: bool,
    mut commit: impl FnMut(usize, usize, &[u64; 64]),
    mut on_output: impl FnMut(usize, usize, &[u64; 64]),
) {
    use std::cell::RefCell;
    thread_local! {
        static SCRATCH: RefCell<(Vec<Word>, Vec<Word>, Vec<Word>)> = const { RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
    }
    assert!(inputs.len() <= BLOCK);
    SCRATCH.with(|cell| {
        let mut guard = cell.borrow_mut();
        let (state, u, v) = &mut *guard;
        if state.len() < BITS {
            state.resize(BITS, [0u64; BLOCK_WORDS]);
        }
        if u.len() < BITS {
            u.resize(BITS, [0u64; BLOCK_WORDS]);
        }
        let fast = cfg!(all(target_arch = "x86_64", target_feature = "avx512f"));
        if fast && v.len() < BITS {
            v.resize(BITS, [0u64; BLOCK_WORDS]);
        }
        let mut rows = [0u64; 64];
        for lane in 0..STATE_LANES {
            for w in 0..BLOCK_WORDS {
                for (i, row) in rows.iter_mut().enumerate() {
                    *row = inputs.get(64 * w + i).map_or(0, |x| x[lane]);
                }
                transpose64(&mut rows);
                for z in 0..64 {
                    state[64 * lane + z][w] = rows[z];
                }
            }
        }
        let mut lanes = |m: usize, state: &[Word]| {
            let mut rows = [0u64; 64];
            for lane in 0..STATE_LANES {
                for w in 0..BLOCK_WORDS {
                    for z in 0..64 {
                        rows[z] = state[64 * lane + z][w];
                    }
                    transpose64(&mut rows);
                    commit(STATE_LANES * m + lane, w, &rows);
                }
            }
        };
        // A round's state is next read by the layer that proves it, long after this pass.
        let stream = Stream::new();
        let store = |round: usize, words: &[Word]| {
            if let Some(slot) = slot {
                let idx = match slot.layout {
                    ExtentLayout::Packed13 => packed_round_slot(round),
                    ExtentLayout::Rounds24 => round.checked_sub(1),
                    ExtentLayout::Full25 => if odd || !derived_round(round) { Some(round) } else { None },
                };
                if let Some(idx) = idx {
                    // SAFETY: the slot holds a block of every stored round.
                    unsafe { stream.copy_uninit(slot.base.add(idx * slot.stride), words.as_flattened()) };
                }
            }
        };
        let last = if slot.is_some() { ROUNDS } else { ROUNDS - depth };
        if input {
            store(0, state);
            lanes(0, state);
        }
        // Fast AVX-512 path using zero-copy `rf_fused_round` (`vmovntdq` directly into 64B-aligned `slot`) when all
        // rounds `1..=last` are stored.
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
        if let Some(sl) = slot
            && odd
            && matches!(sl.layout, ExtentLayout::Rounds24 | ExtentLayout::Full25)
        {
            for round in 1..=last {
                let idx = sl.layout.slot_index(round).expect("round >= 1");
                let dst = unsafe { sl.base.add(idx * sl.stride) };
                debug_assert!((dst as usize).is_multiple_of(64));
                unsafe {
                    rf_fused_round(state.as_ptr().cast(), u.as_mut_ptr().cast(), dst);
                }
                let rc = RC[round - 1];
                if round < last || emit_output {
                    for z in 0..64 {
                        if (rc >> z) & 1 == 1 {
                            u[z] = u[z].map(|w| !w);
                        }
                    }
                    std::mem::swap(state, u);
                    if round.is_multiple_of(depth) && round < ROUNDS {
                        lanes(round / depth, state);
                    }
                }
            }
            if emit_output {
                let mut rows = [0u64; 64];
                for lane in 0..STATE_LANES {
                    for w in 0..BLOCK_WORDS {
                        for z in 0..64 {
                            rows[z] = state[64 * lane + z][w];
                        }
                        transpose64(&mut rows);
                        on_output(lane, w, &rows);
                    }
                }
            }
            unsafe { core::arch::x86_64::_mm_sfence() };
            return;
        }
        for round in 1..=last {
            let prev_committed = round > 1 && (round - 1).is_multiple_of(depth) && (round - 1) < ROUNDS;
            if !fast {
                linear(state, u, xor);
            } else if round == 1 || prev_committed {
                #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
                // SAFETY: AVX-512F is enabled at compile time; `state` and `u` each have length `BITS`.
                unsafe { linear_w8_avx512(state, u) };
                #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
                linear(state, u, xor);
            } else {
                next_layer(u.as_flattened(), round, state, v);
                std::mem::swap(u, v);
            }
            store(round, u);
            let commit = round.is_multiple_of(depth) && round < ROUNDS;
            if fast && !commit && !(emit_output && round == last) {
                continue;
            }
            for lane in 0..STATE_LANES {
                let (a, b, c) = (64 * lane, along(64 * lane, 1), along(64 * lane, 2));
                let flat = |at: usize| -> &[u64] { u[at..at + 64].as_flattened() };
                let (ua, ub, uc) = (flat(a), flat(b), flat(c));
                for (k, s) in state[a..a + 64].as_flattened_mut().iter_mut().enumerate() {
                    *s = ua[k] ^ (!ub[k] & uc[k]);
                }
            }
            for z in (0..64).filter(|z| RC[round - 1] >> z & 1 == 1) {
                state[z] = state[z].map(|w| !w);
            }
            if commit {
                lanes(round / depth, state);
            }
        }
        if emit_output {
            let mut rows = [0u64; 64];
            for lane in 0..STATE_LANES {
                for w in 0..BLOCK_WORDS {
                    for z in 0..64 {
                        rows[z] = state[64 * lane + z][w];
                    }
                    transpose64(&mut rows);
                    on_output(lane, w, &rows);
                }
            }
        }
    });
}

/// [`block`]'s committed lanes, written into `slot` if there is one: slot `s` at `s * BLOCK ..`,
/// a word per instance.
///
/// # Safety
/// As [`block`].
unsafe fn block_lanes_into(depth: usize, inputs: &[[u64; STATE_LANES]], slot: Option<Slot>) -> Vec<u64> {
    // SAFETY: `block` writes every instance of every slot.
    let mut lanes = unsafe { primitives::uninit_vec(STATE_LANES * (ROUNDS / depth) * BLOCK) };
    // SAFETY: forwarded to the caller.
    unsafe {
        block(depth, inputs, slot, |slot, w, words| {
            copy_64_u64_inline(&mut lanes[slot * BLOCK + 64 * w..][..64], words);
        })
    };
    lanes
}

/// One block's committed lanes alone: slot `s` at `s * BLOCK ..`, a word per instance.
///
/// Its rounds are not kept: the reduction rebuilds them from the committed column.
pub fn block_lanes(depth: usize, inputs: &[[u64; STATE_LANES]]) -> Vec<u64> {
    // SAFETY: no slot is written.
    unsafe { block_lanes_into(depth, inputs, None) }
}

/// The padding block of a batch whose first `written` blocks hold its inputs, if blocks follow
/// them: its one-block extent and its lanes.
fn padding(shape: Shape, written: usize) -> Option<(Extent, Vec<u64>)> {
    (written < shape.n_blocks()).then(|| {
        let mut extent = Extent::new(written, 1);
        // SAFETY: the extent's one slot, written here alone.
        let lanes = unsafe { block_lanes_into(shape.depth, &[], Some(extent.slot(written))) };
        (extent, lanes)
    })
}

/// The committed column, written a block at a time: slot `s` of instance `i` at word `s * n + i`.
#[derive(Clone, Copy)]
struct Column<'a> {
    words: SendPtr<u64>,
    n: usize,
    slots: usize,
    /// lvm6 `placed-witness`: slots below `skip` are not written, and slot `s ≥ skip` goes to slot `to + s − skip`
    /// (`0` and `0` for leanVM's layout).
    skip: usize,
    to: usize,
    _committed: PhantomData<&'a mut [F64]>,
}

impl<'a> Column<'a> {
    /// The writer for `committed`, which holds at least the states' `slots * n` words and at
    /// most the whole block: anything it has past the last slot is zeroed, so a caller whose
    /// spare slots carry other columns passes the states' prefix alone.
    fn new(shape: Shape, committed: &'a mut [F64]) -> Self {
        let (n, slots) = (shape.n(), shape.slots());
        assert!(committed.len() >= slots * n && committed.len() <= 1 << shape.stack_log());
        zero_u64_inline(primitives::cast_slice_mut::<F64, u64>(&mut committed[slots * n..]));
        Self {
            words: SendPtr(committed.as_mut_ptr().cast()),
            n,
            slots,
            skip: 0,
            to: 0,
            _committed: PhantomData,
        }
    }

    /// lvm6 `placed-witness`: the writer of slots `skip..` into slots `to..` of `stack`, nothing else written (the
    /// caller fills the stack's other slots).
    fn placed(shape: Shape, stack: &'a mut [F64], skip: usize, to: usize) -> Self {
        let (n, slots) = (shape.n(), shape.slots());
        assert!(skip <= slots && (to + slots - skip) * n <= stack.len());
        Self {
            words: SendPtr(stack.as_mut_ptr().cast()),
            n,
            slots,
            skip,
            to,
            _committed: PhantomData,
        }
    }

    /// Instances `at ..` of block `g` in slot `slot`.
    ///
    /// # Safety
    /// The words lie in the column, and no other call writes them.
    unsafe fn write(self, stream: &Stream, slot: usize, g: usize, at: usize, words: &[u64]) {
        if slot < self.skip {
            return;
        }
        let slot = self.to + slot - self.skip;
        // SAFETY: forwarded to the caller, the column outliving `self`.
        unsafe { stream.copy_uninit(self.words.add(slot * self.n + g * BLOCK + at), words) }
    }

    /// Block `g` of every slot, its lanes as [`block_lanes`] keeps them.
    ///
    /// # Safety
    /// Block `g` is one of the column's, and no other call writes it.
    unsafe fn write_block(self, g: usize, lanes: &[u64]) {
        let stream = Stream::new();
        for slot in 0..self.slots {
            // SAFETY: forwarded to the caller.
            unsafe { self.write(&stream, slot, g, 0, &lanes[slot * BLOCK..][..BLOCK]) };
        }
    }
}

impl Witness {
    /// Run every instance, padding the batch with all-zero inputs, and write the committed
    /// lanes into `committed`: lane `l` of the state after `depth * m` rounds, for `m` below the
    /// segment count, is slot `25 * m + l`, one word per instance. Whatever `committed` has past
    /// the last slot is zeroed, so a caller whose spare slots carry other columns (§cpu) passes
    /// the states' prefix alone. The blocks after the last input are run once, as the padding block.
    pub fn generate(shape: Shape, inputs: &[[u64; STATE_LANES]], committed: &mut [F64]) -> Self {
        let nb = shape.n_blocks();
        if nb <= 64 && nb > 1 && inputs.len() == shape.n() {
            let mut mask = 0u64;
            for (g, rows) in inputs.chunks_exact(BLOCK).enumerate() {
                if rows.as_flattened().iter().all(|&x| x == 0) {
                    mask |= 1 << g;
                }
            }
            if mask.count_ones() >= 2 {
                return Self::generate_shared(shape, inputs, committed, mask);
            }
        }
        Self::generate_into(shape, inputs, Column::new(shape, committed), false)
    }

    /// Run one representative of the identical blocks. Every actual state,
    /// including the middle lanes, is still in the committed column.
    fn generate_shared(shape: Shape, inputs: &[[u64; STATE_LANES]], committed: &mut [F64], mask: u64) -> Self {
        let first = mask.trailing_zeros() as usize;
        let live: Vec<usize> = (0..shape.n_blocks()).filter(|&g| g == first || mask >> g & 1 == 0).collect();
        let mut extent = Extent::new(0, live.len());
        let slots: Vec<_> = (0..live.len()).map(|i| extent.slot(i)).collect();
        let column = Column::new(shape, committed);
        parallel::for_each(live.len(), |i| {
            let g = live[i];
            let stream = Stream::new();
            // SAFETY: task i owns physical slot i and logical block g.
            unsafe {
                block(shape.depth, &inputs[g * BLOCK..][..BLOCK], Some(slots[i]), |s, w, words| {
                    column.write(&stream, s, g, 64 * w, words)
                });
            }
        });
        // The parallel pass has finished all writes to the representative.
        parallel::chunks_mut(&mut committed[..shape.slots() * shape.n()], shape.n(), |_, slot| {
            let src = first * BLOCK;
            let mut rest = mask & (mask - 1);
            while rest != 0 {
                slot.copy_within(src..src + BLOCK, rest.trailing_zeros() as usize * BLOCK);
                rest &= rest - 1;
            }
        });
        Self {
            shape,
            extents: vec![extent],
            written: shape.n_blocks(),
            padding: None,
            derived: false,
            zero_blocks: mask,
        }
    }

    pub(crate) fn zero_blocks(&self) -> u64 {
        self.zero_blocks
    }

    /// Combine the equality weights of identical inputs within each
    /// segment. A positive shift selects that many low bits of subgroups
    /// per block. A negative one requires a whole aligned run of blocks.
    pub(crate) fn merge_zero_weights(&self, eq: &mut [F128], shift: i32) {
        let mask = self.zero_blocks;
        if mask == 0 { return; }
        assert!((-1..=3).contains(&shift));
        let span = 1usize << (-shift).max(0);
        let parts = 1usize << shift.max(0);
        let width = self.shape.n_blocks() / span * parts;
        debug_assert_eq!(eq.len() % width, 0);
        let full = (1u64 << span) - 1;
        for weights in eq.chunks_exact_mut(width) {
            let mut first: Option<&mut F128> = None;
            for (i, w) in weights.iter_mut().enumerate() {
                let g = i / parts * span;
                if (mask >> g) & full == full {
                    if let Some(rep) = &mut first {
                        **rep += *w;
                        *w = F128::ZERO;
                    } else {
                        first = Some(w);
                    }
                }
            }
        }
    }

    /// lvm6 `placed-witness`: [`Self::generate`] that writes committed slots `skip..` to slots `to..` of `stack`
    /// and nothing else (the same words as `generate` followed by moving them there).
    pub fn generate_placed(shape: Shape, inputs: &[[u64; STATE_LANES]], stack: &mut [F64], skip: usize, to: usize) -> Self {
        let column = Column::placed(shape, stack, skip, to);
        // On AVX-512, store all 24 rounds via `rf_fused_round` (`vmovntdq`, zero cache pollution, eliminates all
        // `derive-odd` recomputations during §6.2 tree). Keep `derive-odd` on non-AVX-512 or when `LVM6_DERIVE_ODD=1`.
        let derived = derive_odd_enabled();
        Self::generate_into(shape, inputs, column, derived)
    }

    fn generate_into(shape: Shape, inputs: &[[u64; STATE_LANES]], column: Column, derived: bool) -> Self {
        assert!(inputs.len() <= shape.n());
        let written = inputs.len().div_ceil(BLOCK);
        let padding = padding(shape, written);
        // `no-input-round`: the placed witness (lvm6's tree) skips the input slots and is read only by the layers
        let input = column.skip < STATE_LANES;
        let mut extent = if derived && !input {
            Extent::new_packed(0, written)
        } else if !input {
            Extent::new_rounds24(0, written)
        } else {
            Extent::new(0, written)
        };
        let slots: Vec<Slot> = (0..written).map(|g| extent.slot(g)).collect();
        parallel::for_each(shape.n_blocks(), |g| {
            // SAFETY: block `g` owns its slot and its instances' words of every committed lane.
            unsafe {
                if g < written {
                    let stream = Stream::new();
                    let inputs = &inputs[g * BLOCK..((g + 1) * BLOCK).min(inputs.len())];
                    block_from(shape.depth, inputs, Some(slots[g]), input, !derived, |slot, w, lanes| {
                        column.write(&stream, slot, g, 64 * w, lanes)
                    });
                } else {
                    column.write_block(g, &padding.as_ref().expect("a padding block").1);
                }
            }
        });
        // SAFETY: the blocks below `written` were run into `extent` just above.
        let mut witness = unsafe { Self::from_extents(shape, vec![extent], written, padding.map(|(extent, _)| extent)) };
        witness.derived = derived;
        witness
    }

    /// Construct a `Witness` from a pre-populated single tree `Extent` (all `written == shape.n_blocks()` written).
    pub(crate) unsafe fn from_tree_extent(shape: Shape, extent: Extent, written: usize, derived: bool) -> Self {
        let mut witness = unsafe { Self::from_extents(shape, vec![extent], written, None) };
        witness.derived = derived;
        witness
    }

    /// Write the committed lanes of every block into `committed`, laid out as `generate` does.
    ///
    /// - Block `g`'s lanes are `lanes[g]`.
    /// - The blocks past them are the padding block.
    pub fn write_committed(shape: Shape, lanes: &[Vec<u64>], committed: &mut [F64]) {
        let column = Column::new(shape, committed);
        let padding = (lanes.len() < shape.n_blocks()).then(|| block_lanes(shape.depth, &[]));
        parallel::for_each(shape.n_blocks(), |g| {
            let lanes = lanes
                .get(g)
                .unwrap_or_else(|| padding.as_ref().expect("a padding block"));
            // SAFETY: block `g` owns its instances' words of every committed lane.
            unsafe { column.write_block(g, lanes) };
        });
    }

    /// The witness of the first `instances` instances, rebuilt from their committed inputs.
    ///
    /// - `committed` is laid out as `generate` writes it.
    /// - The blocks past the last input are the padding block.
    pub fn from_committed(shape: Shape, instances: usize, committed: &[F64]) -> Self {
        let n = shape.n();
        assert!(instances <= n && committed.len() >= STATE_LANES * n);
        let written = instances.div_ceil(BLOCK);
        let mut extent = Extent::new(0, written);
        let slots: Vec<Slot> = (0..written).map(|g| extent.slot(g)).collect();
        parallel::for_each(written, |g| {
            // Slot `l` holds lane `l` of every input, a word per instance. A step past the last
            // input reads the all-zero input the block pads with. Read a slot at a time: the slots are
            // `n` words apart, so an instance at a time their 25 streams share cache sets.
            let mut inputs = vec![[0u64; STATE_LANES]; BLOCK];
            for (lane, column) in committed[..STATE_LANES * n].chunks_exact(n).enumerate() {
                for (input, word) in inputs.iter_mut().zip(&column[g * BLOCK..][..BLOCK]) {
                    input[lane] = word.0;
                }
            }
            // SAFETY: block `g` owns its slot.
            unsafe { block(shape.depth, &inputs, Some(slots[g]), |_, _, _| {}) };
        });
        let padding = padding(shape, written).map(|(extent, _)| extent);
        // SAFETY: the blocks below `written` were run into `extent` just above, and the padding
        // block into its own.
        unsafe { Self::from_extents(shape, vec![extent], written, padding) }
    }

    /// The witness of extents whose first `written` blocks [`block`] wrote: consecutive from
    /// block 0, the batch's remaining blocks all being `padding`, a one-block extent of no
    /// instance.
    ///
    /// # Safety
    /// [`block`] has written blocks `0 .. written` of `extents`, and `padding`'s one block.
    pub(crate) unsafe fn from_extents(
        shape: Shape,
        extents: Vec<Extent>,
        written: usize,
        padding: Option<Extent>,
    ) -> Self {
        let mut end = 0;
        for extent in &extents {
            assert_eq!(extent.first, end, "extents are consecutive");
            end = extent.end();
        }
        assert!(written <= end && written <= shape.n_blocks());
        assert!(written == shape.n_blocks() || padding.as_ref().is_some_and(|p| p.blocks == 1));
        Self {
            shape,
            extents,
            written,
            padding,
            derived: false,
            zero_blocks: 0,
        }
    }

    /// Blocks `written()..` of the batch are all the padding block, every instance of which is
    /// the all-zero input.
    pub fn written(&self) -> usize {
        self.written
    }

    /// Block `g` of the state round `round` applies `chi` to, rounds counted from 1, or of the
    /// input state for `round` 0, sliced.
    pub fn layer(&self, round: usize, g: usize) -> &[u64] {
        assert!(!self.is_derived(round, g), "a derived layer is read through `layer_in`");
        self.stored(round, g)
    }

    /// Whether layer `round` of block `g` is made when read rather than stored (`derive-odd`).
    fn is_derived(&self, round: usize, g: usize) -> bool {
        self.derived && g < self.written && derived_round(round)
    }

    /// [`Self::layer`], a derived one made in `scratch` from the stored layer before it: `chi` and `iota` of round
    /// `round - 1`, then round `round`'s linear steps, as [`block`] made it. The same words.
    pub fn layer_in<'a>(&'a self, round: usize, g: usize, scratch: &'a mut LayerScratch) -> &'a [u64] {
        if !self.is_derived(round, g) {
            return self.stored(round, g);
        }
        let (state, out) = scratch.buffers(true);
        next_layer(self.stored(round - 1, g), round, state, out);
        out.as_flattened()
    }

    #[inline(always)]
    fn stored(&self, round: usize, g: usize) -> &[u64] {
        if g >= self.written {
            let padding = self.padding.as_ref().expect("a block of the batch");
            return padding.round(round, padding.first);
        }
        let mask = self.zero_blocks;
        let g = if mask == 0 {
            g
        } else if mask >> g & 1 != 0 {
            mask.trailing_zeros() as usize
        } else {
            // All marked predecessors except the first were omitted.
            g - ((mask & (mask - 1)) & ((1u64 << g) - 1)).count_ones() as usize
        };
        let extent = self.extents.iter().find(|e| g < e.end()).expect("a written block");
        extent.round(round, g)
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512vbmi",
    target_feature = "gfni"
))]
mod x86 {
    use core::arch::x86_64::*;

    use primitives::bits::bit_transpose_64bytes_m512;

    /// The register of group `g` after the word transpose: groups 0, 1, 4, 5, 2, 3, 6, 7.
    const ORDER: [usize; 8] = [0, 1, 4, 5, 2, 3, 6, 7];

    /// Byte `8 * c + g` of eight output rows: byte `c` of group `g`'s word.
    const SCATTER: [u8; 64] = {
        let mut idx = [0u8; 64];
        let mut i = 0;
        while i < 64 {
            idx[i] = (8 * ORDER[i % 8] + i / 8) as u8;
            i += 1;
        }
        idx
    };

    /// An 8 by 8 grid of 8 by 8 blocks: a block's bytes gathered into a word, its bits
    /// transposed there by an affine map, then the grid transposed, words across registers and
    /// bytes within them.
    #[inline(always)]
    pub unsafe fn transpose64(a: &mut [u64; 64]) {
        unsafe {
            // Word `b` of register `g`: the transposed block of rows `8 * g ..` and byte `b`.
            let w: [__m512i; 8] =
                std::array::from_fn(|g| bit_transpose_64bytes_m512(_mm512_loadu_si512(a.as_ptr().add(8 * g).cast())));
            // Word `b` of every register into register `b`: halves, quarters, then words.
            let mut r = w;
            for g in 0..4 {
                r[g] = _mm512_shuffle_i64x2::<0b01_00_01_00>(w[g], w[g + 4]);
                r[g + 4] = _mm512_shuffle_i64x2::<0b11_10_11_10>(w[g], w[g + 4]);
            }
            let mut q = r;
            for g in [0, 1, 4, 5] {
                q[g] = _mm512_shuffle_i64x2::<0b10_00_10_00>(r[g], r[g + 2]);
                q[g + 2] = _mm512_shuffle_i64x2::<0b11_01_11_01>(r[g], r[g + 2]);
            }
            let scatter = _mm512_loadu_si512(SCATTER.as_ptr().cast());
            for b in (0..8).step_by(2) {
                let (lo, hi) = (
                    _mm512_unpacklo_epi64(q[b], q[b + 1]),
                    _mm512_unpackhi_epi64(q[b], q[b + 1]),
                );
                _mm512_storeu_si512(a.as_mut_ptr().add(8 * b).cast(), _mm512_permutexvar_epi8(scatter, lo));
                _mm512_storeu_si512(
                    a.as_mut_ptr().add(8 * b + 8).cast(),
                    _mm512_permutexvar_epi8(scatter, hi),
                );
            }
        }
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    not(all(target_feature = "avx512f", target_feature = "avx512vbmi", target_feature = "gfni"))
))]
mod avx2 {
    use core::arch::x86_64::*;

    /// A 4 by 4 transpose of words.
    #[inline(always)]
    unsafe fn transpose4([a, b, c, d]: [__m256i; 4]) -> [__m256i; 4] {
        unsafe {
            let (ab0, ab1) = (_mm256_unpacklo_epi64(a, b), _mm256_unpackhi_epi64(a, b));
            let (cd0, cd1) = (_mm256_unpacklo_epi64(c, d), _mm256_unpackhi_epi64(c, d));
            [
                _mm256_permute2x128_si256::<0x20>(ab0, cd0),
                _mm256_permute2x128_si256::<0x20>(ab1, cd1),
                _mm256_permute2x128_si256::<0x31>(ab0, cd0),
                _mm256_permute2x128_si256::<0x31>(ab1, cd1),
            ]
        }
    }

    /// The portable form's swaps, which commute, with rows `i + 16 l` in lane `l` of register
    /// `i`: those of `j` below 16 are across registers, a masked swap by shifts, and those of 16
    /// and 32 within one, a permutation of its 16- and 32-bit fields.
    #[inline(always)]
    pub unsafe fn transpose64(a: &mut [u64; 64]) {
        unsafe {
            let mut r = [_mm256_setzero_si256(); 16];
            for m in 0..4 {
                let rows = std::array::from_fn(|l| _mm256_loadu_si256(a.as_ptr().add(4 * m + 16 * l).cast()));
                let t = transpose4(rows);
                r[4 * m] = t[0];
                r[4 * m + 1] = t[1];
                r[4 * m + 2] = t[2];
                r[4 * m + 3] = t[3];
            }
            macro_rules! swap {
                ($j:expr, $mask:expr) => {
                    let mask = _mm256_set1_epi64x($mask);
                    for i in (0..16).filter(|i| i & $j == 0) {
                        let t = _mm256_and_si256(
                            _mm256_xor_si256(_mm256_srli_epi64::<$j>(r[i]), r[i + $j]),
                            mask,
                        );
                        r[i + $j] = _mm256_xor_si256(r[i + $j], t);
                        r[i] = _mm256_xor_si256(r[i], _mm256_slli_epi64::<$j>(t));
                    }
                };
            }
            swap!(8, 0x00ff_00ff_00ff_00ff);
            swap!(4, 0x0f0f_0f0f_0f0f_0f0f);
            swap!(2, 0x3333_3333_3333_3333);
            swap!(1, 0x5555_5555_5555_5555);
            // Rows `k` and `k + 32` trade the high half of the one for the low half of the other,
            // and rows `k` and `k + 16` the same of each 32-bit field.
            let halves = _mm256_setr_epi32(0, 4, 2, 6, 1, 5, 3, 7);
            let fields =
                _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 1, 8, 9, 4, 5, 12, 13, 2, 3, 10, 11, 6, 7, 14, 15));
            for x in &mut r {
                *x = _mm256_shuffle_epi8(_mm256_permutevar8x32_epi32(*x, halves), fields);
            }
            for m in 0..4 {
                let rows = transpose4(r[4 * m..][..4].try_into().unwrap());
                for (l, row) in rows.into_iter().enumerate() {
                    _mm256_storeu_si256(a.as_mut_ptr().add(4 * m + 16 * l).cast(), row);
                }
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use core::arch::aarch64::*;

    /// The portable form's swaps, two rows to a register: rows `k` and `k + j` exchange the
    /// `j`-bit halves of each `2j`-bit field. For `j` of 8 and more that is a lane transpose of
    /// the two registers at width `j`; below, a masked swap by shifts.
    #[inline(always)]
    pub unsafe fn transpose64(a: &mut [u64; 64]) {
        unsafe {
            let mut v: [uint64x2_t; 32] = std::array::from_fn(|i| vld1q_u64(a.as_ptr().add(2 * i)));
            // Registers `i` and `i + d` hold rows `2i, 2i + 1` and `2i + 2d, 2i + 2d + 1`.
            macro_rules! lanes {
                ($d:expr, $trn1:ident, $trn2:ident, $as:ident, $back:ident) => {
                    for i in (0..32).filter(|i| i & $d == 0) {
                        let (x, y) = ($as(v[i]), $as(v[i + $d]));
                        (v[i], v[i + $d]) = ($back($trn1(x, y)), $back($trn2(x, y)));
                    }
                };
            }
            lanes!(16, vtrn1q_u32, vtrn2q_u32, vreinterpretq_u32_u64, vreinterpretq_u64_u32);
            lanes!(8, vtrn1q_u16, vtrn2q_u16, vreinterpretq_u16_u64, vreinterpretq_u64_u16);
            lanes!(4, vtrn1q_u8, vtrn2q_u8, vreinterpretq_u8_u64, vreinterpretq_u64_u8);
            macro_rules! swap {
                ($d:expr, $j:expr, $mask:expr) => {
                    let mask = vdupq_n_u64($mask);
                    for i in (0..32).filter(|i| i & $d == 0) {
                        let t = vandq_u64(veorq_u64(vshrq_n_u64::<$j>(v[i]), v[i + $d]), mask);
                        v[i + $d] = veorq_u64(v[i + $d], t);
                        v[i] = veorq_u64(v[i], vshlq_n_u64::<$j>(t));
                    }
                };
            }
            swap!(2, 4, 0x0f0f_0f0f_0f0f_0f0f);
            swap!(1, 2, 0x3333_3333_3333_3333);
            // Rows `2i` and `2i + 1` share a register: swap its halves to pair them across.
            let mask = vdupq_n_u64(0x5555_5555_5555_5555);
            for x in &mut v {
                let partner = vextq_u64::<1>(*x, *x);
                let t = vandq_u64(veorq_u64(vshrq_n_u64::<1>(*x), partner), mask);
                // Lane 0 is row `k`, taking `t << 1`; lane 1 is row `k + 1`, taking `t`.
                let t = vcombine_u64(vget_low_u64(vshlq_n_u64::<1>(t)), vget_low_u64(t));
                *x = veorq_u64(*x, t);
            }
            for (i, x) in v.iter().enumerate() {
                vst1q_u64(a.as_mut_ptr().add(2 * i), *x);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use primitives::hash::positions::iota_bit;
    use primitives::test_rng::Rng;

    #[test]
    fn transpose_matches_the_portable_one() {
        let mut rng = Rng::new(8);
        let a: [u64; 64] = std::array::from_fn(|_| rng.next_u64());
        let (mut fast, mut slow) = (a, a);
        transpose64(&mut fast);
        transpose64_portable(&mut slow);
        assert_eq!(fast, slow);
        for r in 0..64 {
            for c in 0..64 {
                assert_eq!(slow[c] >> r & 1, a[r] >> c & 1);
            }
        }
    }

    #[test]
    fn committed_states_follow_the_permutation() {
        let mut rng = Rng::new(9);
        let inputs: Vec<[u64; STATE_LANES]> = (0..1100).map(|_| std::array::from_fn(|_| rng.next_u64())).collect();
        let shape = Shape::new(inputs.len(), 8);
        let mut committed = vec![F64(1); 1 << shape.stack_log()];
        Witness::generate(shape, &inputs, &mut committed);
        let n = shape.n();
        for x in (0..n).step_by(37) {
            let state = inputs.get(x).copied().unwrap_or([0; STATE_LANES]);
            for lane in 0..STATE_LANES {
                assert_eq!(committed[lane * n + x].0, state[lane]);
            }
            // The state after 16 rounds, bit by bit.
            let mut bits: Vec<bool> = (0..BITS).map(|j| state[j / 64] >> (j % 64) & 1 == 1).collect();
            for round in 1..=16 {
                let mut u = vec![false; BITS];
                linear(&bits, &mut u, |a, b| a ^ b);
                for j in 0..BITS {
                    bits[j] = u[j] ^ (!u[along(j, 1)] & u[along(j, 2)]) ^ (j < 64 && iota_bit(round, j));
                }
            }
            for lane in 0..STATE_LANES {
                let word = (0..64).fold(0u64, |w, z| w | (bits[64 * lane + z] as u64) << z);
                assert_eq!(committed[(2 * STATE_LANES + lane) * n + x].0, word, "instance {x}");
            }
        }
        assert!(committed[shape.slots() * n..].iter().all(|w| w.0 == 0));
    }

    /// A shape whose committed block would not fit a `usize` is refused, rather than wrapping
    /// into sizes that let an undersized buffer pass the checks the raw writes rely on.
    #[test]
    #[should_panic(expected = "too many instances")]
    fn an_unrepresentable_batch_is_refused() {
        Shape::new(1usize << 63, 12);
    }
}
