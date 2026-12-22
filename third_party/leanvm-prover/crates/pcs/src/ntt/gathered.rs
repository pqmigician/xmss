//! The gathered pass: a few layers in one sweep of the buffer, one row group at a time.

use primitives::field::F64;
use primitives::stream::Stream;

use super::openings::{copy_f64_inline, use_pack9_ntt};
use super::plan::Plan;
use super::scratch::{Line, with_scratch};
use super::source::Source;
use super::stage::{BATCH, Stage};
use super::twiddles::AdditiveNttF64;
use super::window::Window;

/// One gathered pass: layers `layer..layer + g` in one sweep of the buffer, one row group at a time.
///
/// - It owns the geometry of the pass: the group, block and task sizes, and how a finished group drains.
/// - It owns its [`Source`] and, for a lane-major message, its [`Stage`].
/// - [`GatheredPass::new`] computes the geometry, and [`GatheredPass::run`] sweeps the buffer once.
///
/// # Row groups
///
/// - A group takes rows `r + i * step`, for `i < 2^g`, of one layer-`layer` block.
/// - Here `step = 2^(log_d - layer - g)` and the residue `r < step`.
/// - Those are exactly the rows the next `g` layers pair with each other.
///
/// ```text
///     g = 2, a 16-row block, step = 4, residue r = 1:
///
///     rows:     0  1  2  3 |  4  5  6  7 |  8  9 10 11 | 12 13 14 15
///                  ^              ^              ^              ^
///     scratch:  [ row 1, row 5, row 9, row 13 ]   ->  a 4-row transform of its own
/// ```
///
/// # Why the twiddles still match
///
/// - At layer `layer`, a row's block index is `row >> (log_d - layer)`.
/// - The residue is below `step`, so that shift drops it.
/// - The scratch transform therefore takes the same twiddles as the full one.
///
/// # Tasks
///
/// - A task takes a range of residues, each over every block the buffer holds.
/// - With a message, it gathers the message's rows once, and every block transforms a copy of them.
/// - The message may be the buffer's block 0, so block 0 goes last.
/// - Tasks own disjoint residues, so no task reads rows another task writes.
///
/// # With a lane-major message
///
/// - Word `w` of message row `j` is word `j` of lane block `num_ntts - 1 - w`, and zero below the padding.
/// - A lane block's cache line holds [`BATCH`] consecutive rows, so a task takes that many residues.
/// - It goes one octet of lanes at a time, and the octet of the residues is 64 lanes of one transform.
/// - It transposes those lanes into a stage of `2^g` rows of 64 words, one line per residue.
/// - Each block transforms a copy of the stage and scatters it line by line.
pub(super) struct GatheredPass<'a> {
    src: Source<'a>,
    /// The transpose of a lane-major message, if the source is one.
    staging: Option<Stage<'a>>,
    layer: usize,
    g: usize,
    num_ntts: usize,
    /// The first block the buffer holds, and the blocks it holds from there.
    first_block: usize,
    blocks: std::ops::Range<usize>,
    /// Rows of a layer-`layer` block, and the rows between the rows of a group.
    block_rows: usize,
    step: usize,
    /// Words of a group's row, and of the group.
    width: usize,
    group_len: usize,
    /// Residues one task step takes, and the words of its stage.
    batch: usize,
    stage_len: usize,
    /// How a finished group drains: in pieces of `piece` words, `piece_stride` apart.
    piece: usize,
    piece_stride: usize,
    stream: bool,
    /// `wide-rows`: adjacent residues one group takes (1, or a power of two whose rows fill whole cache lines).
    wide: usize,
    phase: usize,
    /// Stage all octets of a `BATCH` into contiguous row-major tiles for contiguous 64B NT streaming writes.
    staged_rows: bool,
    /// Idea 059 Part A2: specialize Octet 0 `[0; 6] ++ [lane57, lane56]` for `num_ntts == 64 && n_lanes == 58`.
    leading_two: bool,
    /// Hoisted Pack-v9 toggle (`LVM6_PACK9_NTT=1`, default `0`) for inline AVX-512F gather/drain copies.
    inline_copy: bool,
}

/// Hoisted env toggle for Idea 059 Part A2 (`leading_two` on `num_ntts == 64 && n_lanes == 58`).
/// Default `0` (neutral on Step 16); opt-in with `LVM6_LEADING_TWO=1`.
#[inline]
fn use_leading_two() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| std::env::var("LVM6_LEADING_TWO").ok().as_deref() == Some("1"))
}

impl<'a> GatheredPass<'a> {
    /// The geometry of the pass over layers `layer..layer + g` of `plan`, reading `src` and writing `win`.
    pub(super) fn new(plan: &Plan, win: &Window, layer: usize, g: usize, src: Source<'a>) -> Self {
        Self::new_inner(plan, win, layer, g, src, super::plan::l2_words(), use_leading_two())
    }

    fn new_inner(
        plan: &Plan,
        win: &Window,
        layer: usize,
        g: usize,
        src: Source<'a>,
        l2_words: usize,
        allow_leading_two: bool,
    ) -> Self {
        let (log_d, num_ntts) = (plan.log_d, win.num_ntts());
        // A group is 2^g rows, `step` rows apart, of a block of `block_rows` rows.
        let log_step = log_d - layer - g;
        let (rows, step, block_rows) = (1usize << g, 1usize << log_step, 1usize << (log_d - layer));
        // The blocks the buffer holds.
        let first_block = win.first_row() / block_rows;
        let blocks = first_block..first_block + (win.len() / num_ntts) / block_rows;
        // A lane-major group is either all octets packed row-contiguously (when `rows * BATCH * num_ntts <= L2_WORDS`)
        // for full contiguous cache-line streaming, or 64 lanes (one octet) at a time when wider.
        let staged = matches!(src, Source::Lanes(_) | Source::SelectedLanes(_));
        let staged_rows = match src {
            Source::Lanes(_) => num_ntts.is_multiple_of(8) && rows * BATCH * num_ntts <= l2_words,
            Source::SelectedLanes(_) => rows * BATCH * num_ntts <= l2_words,
            _ => false,
        };
        let leading_two = !staged_rows
            && allow_leading_two
            && matches!(src, Source::Lanes(lanes) if num_ntts == 64 && lanes.n_lanes == 58);
        let batch = if staged { BATCH } else { 1 };
        let width = if staged_rows {
            BATCH * num_ntts
        } else if staged {
            BATCH * 8
        } else {
            num_ntts
        };
        // A message that is not lane-major gathers into a stage of one group; replicas gather per block.
        let gathers = matches!(src, Source::Rows(_) | Source::InPlace);
        // `wide-rows`: rows `r .. r + wide` of a group index are adjacent in the buffer and pair with no row of each
        // other in these layers (they pair `step` rows apart), and a row's twiddles depend only on its block. So
        // `wide` adjacent residues are one group of `wide · num_ntts`-word rows: the same butterflies on the same
        // words. With `wide · num_ntts` a multiple of 8 and `r` a multiple of `wide`, every write-back is whole
        // aligned cache lines, which stream (no read for ownership of the 2^20 · 368-byte P17S codeword).
        // The first group starts at residue `phase`, the residue whose rows start on a cache line (the buffer need
        // not); the `wide` residues left over at the ends, `0 .. phase` and `step − wide + phase .. step`, are
        // transformed one by one by the last task step.
        let (wide, phase) = if gathers && (!num_ntts.is_multiple_of(8) || num_ntts == 32) && win.stream() {
            // Two 36-word rows suffice for alignment. Four cover an
            // even number of vectors and still fit in 288 KiB per tile.
            let w = if matches!(num_ntts, 32 | 36) && rows == 256 { 4 } else {
                8 / (num_ntts & num_ntts.wrapping_neg()).min(8)
            };
            let off = win.line_offset();
            let phase = (0..w).find(|&c| (off + (win.first_row() + c) * num_ntts).is_multiple_of(8));
            let wide_cap = l2_words.max(1 << 16);
            match phase {
                Some(c) if w <= step && rows * w * num_ntts <= wide_cap => (w, c),
                _ => (1, 0),
            }
        } else {
            (1, 0)
        };
        let width = width * wide;
        let group_len = rows * width;
        let stage_len = if staged || gathers { group_len } else { 0 };
        let staging = match src {
            Source::Lanes(lanes) => Some(Stage::new(lanes, log_step, block_rows, num_ntts)),
            _ => None,
        };
        // Whole aligned cache lines in every row stream out a line at a time; other rows are stored whole.
        // For `SelectedLanes` with `staged_rows`, `BATCH * num_ntts = 8 * num_ntts` is always a multiple of 8
        // and `block_rows`, `r = 8*t`, and `step >= 8` are all multiples of 8, so every `dst + i*step*num_ntts`
        // lands on a 64-byte boundary whenever `win.line_offset() == 0`.
        let stream = win.streams_lines()
            || (wide > 1 && win.stream())
            || (staged_rows
                && matches!(src, Source::SelectedLanes(_))
                && win.stream()
                && win.line_offset() == 0
                && step.is_multiple_of(8)
                && block_rows.is_multiple_of(8)
                && win.first_row().is_multiple_of(8));
        let piece = if staged_rows {
            if stream { 8 } else { width }
        } else if staged || stream {
            8
        } else {
            width
        };
        let piece_stride = if staged && !staged_rows { num_ntts } else { piece };
        Self {
            src,
            staging,
            layer,
            g,
            num_ntts,
            first_block,
            blocks,
            block_rows,
            step,
            width,
            group_len,
            batch,
            stage_len,
            piece,
            piece_stride,
            stream,
            wide,
            phase,
            staged_rows,
            leading_two,
            inline_copy: use_pack9_ntt(),
        }
    }

    /// Sweep the buffer once, one task per range of residues.
    pub(super) fn run(&self, ntt: &AdditiveNttF64, win: &mut Window) {
        let base = win.base();
        let win = &*win;
        if let Source::Rows(msg) = self.src
            // shape B's terminal rows: 43 columns less its zero lanes (`fs6::sub32_l0::PB_L0_LIVE_WORDS`), over a
            // window of 16, 32 or 64 cosets starting at a multiple of its size (dev `LVM6_SHARED=0`: generic body)
            && self.layer == 7 && matches!(self.num_ntts, 24 | 26 | 32 | 37..=41) && self.g == 7
            && matches!(self.blocks.len(), 16 | 32 | 64) && self.first_block.is_multiple_of(self.blocks.len())
            && self.phase == 0 && shared_on()
        {
            self.shared_cosets(ntt, win, base, msg);
            return;
        }
        parallel::for_each_chunk(self.step / (self.batch * self.wide), |lo, hi| {
            with_scratch(self.stage_len + self.group_len, |all| {
                let (stage, scratch) = all.split_at_mut(self.stage_len);
                // One fence at the end of the task covers all its streaming stores.
                let stream = self.stream.then(Stream::new);
                let stream = stream.as_ref();
                for t in lo..hi {
                    if let Source::SelectedLanes(sl) = self.src {
                        let r = t * self.batch;
                        super::stage::fill_selected_rows(stage, sl, r, self.step.trailing_zeros() as usize);
                        for block in self.blocks.clone().rev() {
                            let dst = win.row(self.block_rows, block, r);
                            self.group(ntt, scratch, stream, win, base, block, r, Some(&*stage), dst, self.width);
                        }
                        continue;
                    }
                    match &self.staging {
                        Some(staging) if self.staged_rows => {
                            let r = t * self.batch;
                            staging.fill_rows(stage, r);
                            for block in self.blocks.clone().rev() {
                                let dst = win.row(self.block_rows, block, r);
                                self.group(ntt, scratch, stream, win, base, block, r, Some(&*stage), dst, self.width);
                            }
                        }
                        Some(staging) => {
                            let r = t * self.batch;
                            let mut first = 0;
                            if let Source::Lanes(lanes) = self.src {
                                if self.num_ntts == 48 && lanes.n_lanes == 43 {
                                    self.leading_three(ntt, stage, scratch, stream, win, base, r, lanes.words);
                                    first = 1;
                                } else if self.leading_two {
                                    self.leading_two(ntt, stage, scratch, stream, win, base, r, lanes.words);
                                    first = 1;
                                }
                            }
                            for octet in first..self.num_ntts / 8 {
                                staging.fill(stage, r, octet);
                                for block in self.blocks.clone().rev() {
                                    let dst = win.row(self.block_rows, block, r) + 8 * octet;
                                    self.group(ntt, scratch, stream, win, base, block, r, Some(&*stage), dst, self.width);
                                }
                            }
                        }
                        _ if self.phase > 0 && t + 1 == self.step / self.wide => {
                            // The leftover residues, one row width each, stored plainly.
                            let w = self.num_ntts;
                            for r in (0..self.phase).chain(self.step - self.wide + self.phase..self.step) {
                                self.one(ntt, &mut stage[..self.group_len / self.wide], &mut scratch[..self.group_len / self.wide], None, win, base, r, w);
                            }
                        }
                        _ => {
                            let r = t * self.wide + self.phase;
                            self.one(ntt, stage, scratch, stream, win, base, r, self.width);
                        }
                    }
                }
            });
        });
    }

    /// Across a window of `n = 2^k` cosets (16, 32 or 64; its first block a multiple of `n`), the first butterfly
    /// inputs are identical. Traversing the window in Gray order changes the top by one of `k` precomputed basis
    /// multiples of the bottom (the twiddles are additive in the block index: characteristic 2). Later layers still
    /// use absolute block indices.
    fn shared_cosets(&self, ntt: &AdditiveNttF64, win: &Window,
                     base: parallel::SendPtr<F64>, msg: &[F64]) {
        let half = self.group_len / 2;
        let width = self.width;
        let origin = ntt.twiddle(self.layer, self.first_block);
        let n = self.blocks.len();
        let k = n.trailing_zeros() as usize;
        let basis: Vec<F64> = (0..k).map(|j| ntt.twiddle(self.layer, 1 << j)).collect();
        parallel::for_each_chunk(self.step / self.wide, |lo, hi| {
            with_scratch((4 + k).max(8) * half, |buf| {
                let (stage, rest) = buf.split_at_mut(self.group_len);
                let (scratch, changes) = rest.split_at_mut(self.group_len);
                let stream = self.stream.then(Stream::new);
                for t in lo..hi {
                    let r = t * self.wide;
                    self.gather(stage, msg[r * self.num_ntts..].as_ptr(), width);
                    let (u, v) = stage.split_at_mut(half);
                    for (dst, &twiddle) in changes.chunks_exact_mut(half).zip(&basis) {
                        for (out, &x) in dst.iter_mut().zip(v.iter()) {
                            *out = x * twiddle;
                        }
                    }
                    if self.first_block != 0 {
                        for (out, &x) in u.iter_mut().zip(v.iter()) {
                            *out += x * origin;
                        }
                    }
                    for i in 0usize..n {
                        let block = self.first_block + (i ^ (i >> 1));
                        let (top, bot) = scratch.split_at_mut(half);
                        if i != 0 {
                            let j = i.trailing_zeros() as usize;
                            for (out, &delta) in u.iter_mut().zip(&changes[j * half..]) {
                                *out += delta;
                            }
                        }
                        top.copy_from_slice(u);
                        for ((out, &x), &y) in bot.iter_mut().zip(u.iter()).zip(v.iter()) {
                            *out = x + y;
                        }
                        ntt.run_layers(scratch, None, self.layer + self.g, width,
                                       self.layer + 1, self.layer, block, None);
                        self.drain(scratch, stream.as_ref(), base,
                                   win.row(self.block_rows, block, r), width);
                    }
                }
            });
        });
    }

    /// The first P17S octet is [0, 0, 0, 0, 0, lane42, lane41, lane40].
    /// Each column transforms independently and zero stays zero. Run just
    /// three vectors of eight residues, transposing at the drain so that
    /// both the deferred store and the deep pass see ordinary padded rows.
    #[allow(clippy::too_many_arguments)]
    fn leading_three(
        &self,
        ntt: &AdditiveNttF64,
        stage: &mut [F64],
        scratch: &mut [F64],
        stream: Option<&Stream>,
        win: &Window,
        base: parallel::SendPtr<F64>,
        r: usize,
        msg: &[F64],
    ) {
        const WIDTH: usize = 3 * BATCH;
        const { assert!(BATCH == 8) };
        let (stage, spare) = stage.split_at_mut(WIDTH << self.g);
        // g >= 1, so the unused five columns leave at least 80 words.
        let tile = &mut spare[..64];
        let scratch = &mut scratch[..stage.len()];
        for (i, row) in stage.chunks_exact_mut(WIDTH).enumerate() {
            for (j, col) in row.chunks_exact_mut(BATCH).enumerate() {
                let start = (42 - j) * self.block_rows + r + i * self.step;
                let src = &msg[start..][..BATCH];
                if self.inline_copy {
                    copy_f64_inline(col, src);
                } else {
                    col.copy_from_slice(src);
                }
            }
        }
        for block in self.blocks.clone().rev() {
            let dst = win.row(self.block_rows, block, r);
            ntt.run_layers(scratch, Some(stage), self.layer + self.g, WIDTH, self.layer, self.layer, block, None);
            for (i, row) in scratch.chunks_exact(WIDTH).enumerate() {
                #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
                {
                    use primitives::simd::{from_words, load, store, transpose8};
                    let z = from_words([0; 8]);
                    let cols = transpose8([z, z, z, z, z, load(row, 0), load(row, 1), load(row, 2)]);
                    for (s, v) in cols.into_iter().enumerate() {
                        store(tile, s, v);
                    }
                }
                #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
                for (s, line) in tile.chunks_exact_mut(8).enumerate() {
                    line[..5].fill(F64::ZERO);
                    line[5..].copy_from_slice(&[row[s], row[8 + s], row[16 + s]]);
                }
                for (s, line) in tile.chunks_exact(8).enumerate() {
                    // SAFETY: r..r+8 are this task's residues below step.
                    // This writes only their first octet, inside the block.
                    // Streaming requires an aligned window. Each row and
                    // the spare tile start on whole cache lines in that case.
                    unsafe {
                        let at = base.add(dst + (i * self.step + s) * self.num_ntts);
                        match stream {
                            Some(t) => t.copy_lines(at.cast::<Line>(), &primitives::cast_slice::<F64, Line>(line)[0]),
                            None => at.copy_from_nonoverlapping(line.as_ptr(), 8),
                        }
                    }
                }
            }
        }
    }

    /// The first 58-lane (`num_ntts = 64`) Shape-B octet is [0, 0, 0, 0, 0, 0, lane57, lane56].
    /// Each column transforms independently and zero stays zero. Run just
    /// two vectors of eight residues (`WIDTH = 16`, exact `LANE_VECTORS = 2`),
    /// transposing at the drain so that both the deferred store and the deep pass
    /// see ordinary padded rows.
    #[allow(clippy::too_many_arguments)]
    fn leading_two(
        &self,
        ntt: &AdditiveNttF64,
        stage: &mut [F64],
        scratch: &mut [F64],
        stream: Option<&Stream>,
        win: &Window,
        base: parallel::SendPtr<F64>,
        r: usize,
        msg: &[F64],
    ) {
        const WIDTH: usize = 2 * BATCH;
        const { assert!(BATCH == 8) };
        let (stage, spare) = stage.split_at_mut(WIDTH << self.g);
        // g >= 1, so the unused six columns leave at least 96 words (64B aligned).
        let tile = &mut spare[..64];
        let scratch = &mut scratch[..stage.len()];
        for (i, row) in stage.chunks_exact_mut(WIDTH).enumerate() {
            for (j, col) in row.chunks_exact_mut(BATCH).enumerate() {
                let start = (57 - j) * self.block_rows + r + i * self.step;
                let src = &msg[start..][..BATCH];
                if self.inline_copy {
                    copy_f64_inline(col, src);
                } else {
                    col.copy_from_slice(src);
                }
            }
        }
        for block in self.blocks.clone().rev() {
            let dst = win.row(self.block_rows, block, r);
            ntt.run_layers(scratch, Some(stage), self.layer + self.g, WIDTH, self.layer, self.layer, block, None);
            for (i, row) in scratch.chunks_exact(WIDTH).enumerate() {
                #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
                {
                    use primitives::simd::{from_words, load, store, transpose8};
                    let z = from_words([0; 8]);
                    let cols = transpose8([z, z, z, z, z, z, load(row, 0), load(row, 1)]);
                    for (s, v) in cols.into_iter().enumerate() {
                        store(tile, s, v);
                    }
                }
                #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
                for (s, line) in tile.chunks_exact_mut(8).enumerate() {
                    line[..6].fill(F64::ZERO);
                    line[6..].copy_from_slice(&[row[s], row[8 + s]]);
                }
                for (s, line) in tile.chunks_exact(8).enumerate() {
                    // SAFETY: r..r+8 are this task's residues below step.
                    // This writes only their first octet, inside the block.
                    // Streaming requires an aligned window. Each row and
                    // the spare tile start on whole cache lines in that case.
                    unsafe {
                        let at = base.add(dst + (i * self.step + s) * self.num_ntts);
                        match stream {
                            Some(t) => t.copy_lines(at.cast::<Line>(), &primitives::cast_slice::<F64, Line>(line)[0]),
                            None => at.copy_from_nonoverlapping(line.as_ptr(), 8),
                        }
                    }
                }
            }
        }
    }

    /// Gather (if the rows come from a message) and transform the group of `width`-word rows from residue `r` on,
    /// in every block.
    #[inline(always)]
    fn one(
        &self,
        ntt: &AdditiveNttF64,
        stage: &mut [F64],
        scratch: &mut [F64],
        stream: Option<&Stream>,
        win: &Window,
        base: parallel::SendPtr<F64>,
        r: usize,
        width: usize,
    ) {
        let msg = self.message_rows(base, win, r);
        if let Some(msg) = msg {
            self.gather(stage, msg, width);
        }
        for block in self.blocks.clone().rev() {
            let dst = win.row(self.block_rows, block, r);
            let from = msg.map(|_| &*stage);
            self.group(ntt, scratch, stream, win, base, block, r, from, dst, width);
        }
    }

    /// The first word of residue `r`'s rows in the message, or `None` if the blocks hold their own rows.
    fn message_rows(&self, base: parallel::SendPtr<F64>, win: &Window, r: usize) -> Option<*const F64> {
        let first = win.row(self.block_rows, self.first_block, r);
        match self.src {
            Source::Rows(msg) => Some(msg.as_ptr().wrapping_add(first)),
            Source::InPlace => Some(base.0.cast_const().wrapping_add(first)),
            Source::Replicas | Source::Lanes(_) | Source::SelectedLanes(_) => None,
        }
    }

    /// Copy the group's rows, `step` rows apart from `src` on, into `dst`.
    #[inline(always)]
    fn gather(&self, dst: &mut [F64], src: *const F64, width: usize) {
        let (num_ntts, step) = (self.num_ntts, self.step);
        for (i, dst) in dst.chunks_exact_mut(width).enumerate() {
            // SAFETY:
            // - The message and the buffer both cover every row addressed here.
            // - Tasks own disjoint residues, so no other task writes these rows.
            // - Block 0 is written last, after every read of the message in it.
            let s = unsafe { std::slice::from_raw_parts(src.add(i * step * num_ntts), width) };
            if self.inline_copy {
                copy_f64_inline(dst, s);
            } else {
                dst.copy_from_slice(s);
            }
        }
    }

    /// Transform residue `r`'s group as layer-`layer` block `block`, and send it back to word `dst` on.
    ///
    /// The rows are `from` the stage, or gathered from the block's own rows of the buffer.
    #[inline(always)]
    fn group(
        &self,
        ntt: &AdditiveNttF64,
        scratch: &mut [F64],
        stream: Option<&Stream>,
        win: &Window,
        base: parallel::SendPtr<F64>,
        block: usize,
        r: usize,
        from: Option<&[F64]>,
        dst: usize,
        width: usize,
    ) {
        let (layer, g) = (self.layer, self.g);
        if from.is_none() {
            // Replicas: each block transforms its own rows of the buffer.
            self.gather(
                scratch,
                base.0.cast_const().wrapping_add(win.row(self.block_rows, block, r)),
                width,
            );
        }
        ntt.run_layers(scratch, from, layer + g, width, layer, layer, block, None);
        self.drain(scratch, stream, base, dst, width);
    }

    #[inline(always)]
    fn drain(&self, scratch: &[F64], stream: Option<&Stream>, base: parallel::SendPtr<F64>,
             dst: usize, width: usize) {
        let (num_ntts, step) = (self.num_ntts, self.step);
        // The leftover residues of a `wide` pass are narrower than the pass's rows and stored whole.
        let (piece, piece_stride) = if width == self.width { (self.piece, self.piece_stride) } else { (width, width) };
        // Write the group back: scratch row `i` lands `i * step` rows after word `dst`, in pieces of `piece` words
        // `piece_stride` apart. A streaming write moves whole aligned cache lines: `piece` is then 8.
        for (i, row) in scratch.chunks_exact(width).enumerate() {
            for (k, piece) in row.chunks_exact(piece).enumerate() {
                // SAFETY:
                // - The group lies inside the buffer, so every piece is in bounds, and line-aligned when streamed.
                // - Only this group's task writes these rows of the buffer.
                unsafe {
                    let at = base.add(dst + i * step * num_ntts + k * piece_stride);
                    match stream {
                        Some(s) => s.copy_lines(at.cast::<Line>(), &primitives::cast_slice::<F64, Line>(piece)[0]),
                        None if self.inline_copy => {
                            copy_f64_inline(std::slice::from_raw_parts_mut(at, piece.len()), piece);
                        }
                        None => at.copy_from_nonoverlapping(piece.as_ptr(), piece.len()),
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod leading_two_tests {
    use primitives::field::F64;
    use primitives::test_rng::Rng;

    use super::super::plan::Plan;
    use super::super::source::{Lanes, Source};
    use super::super::twiddles::AdditiveNttF64;
    use super::super::window::Window;
    use super::GatheredPass;

    #[test]
    fn leading_two_matches_octet_stage_across_depths_and_windows() {
        let mut rng = Rng::new(0x58_64_0059);
        const N_LANES: usize = 58;
        const NUM_NTTS: usize = 64;

        for (log_rows, log_inv_rate, g) in [
            (7usize, 2usize, 1usize),
            (8, 2, 2),
            (8, 2, 3),
            (11, 2, 7),
        ] {
            let log_d = log_rows + log_inv_rate;
            let ntt = AdditiveNttF64::standard(log_d);
            let msg_rows = 1usize << log_rows;
            let msg: Vec<F64> = (0..N_LANES * msg_rows).map(|_| F64(rng.next_u64())).collect();
            let plan = Plan {
                log_d,
                num_ntts: NUM_NTTS,
                start: log_inv_rate,
                deep_start: log_inv_rate + g,
                max_g: g,
            };

            // Test full multi-coset window AND single-coset shifted window (both aligned/streaming and plain).
            for (held_cosets, first_coset, force_stream) in [
                (1usize << log_inv_rate, 0usize, false),
                (1usize, 2usize, false),
                (1usize, 3usize, true),
            ] {
                let win_len = held_cosets * msg_rows * NUM_NTTS;
                let mut raw_ref = vec![F64::ZERO; win_len + 8];
                let mut raw_fast = vec![F64::ZERO; win_len + 8];
                let pad_ref = raw_ref.as_ptr().align_offset(64);
                let pad_fast = raw_fast.as_ptr().align_offset(64);
                let mut win_ref = Window::new(&mut raw_ref[pad_ref..pad_ref + win_len], NUM_NTTS, first_coset * msg_rows);
                let mut win_fast = Window::new(&mut raw_fast[pad_fast..pad_fast + win_len], NUM_NTTS, first_coset * msg_rows);

                let src = Source::Lanes(Lanes { words: &msg, n_lanes: N_LANES });
                // l2_words = 512 forces octet-by-octet mode (`staged_rows = false`) for every `g >= 1`.
                let mut pass_ref = GatheredPass::new_inner(&plan, &win_ref, log_inv_rate, g, src, 512, false);
                let mut pass_fast = GatheredPass::new_inner(&plan, &win_fast, log_inv_rate, g, src, 512, true);
                assert!(!pass_ref.staged_rows && !pass_ref.leading_two);
                assert!(!pass_fast.staged_rows && pass_fast.leading_two);
                if force_stream {
                    pass_ref.stream = true;
                    pass_fast.stream = true;
                }

                pass_ref.run(&ntt, &mut win_ref);
                pass_fast.run(&ntt, &mut win_fast);
                assert_eq!(
                    win_fast.words_mut(),
                    win_ref.words_mut(),
                    "leading_two mismatch at log_rows={log_rows}, rate={log_inv_rate}, g={g}, held={held_cosets}, first={first_coset}, stream={force_stream}"
                );
            }
        }
    }
}

/// Dev `LVM6_SHARED=0`: the terminal rows take the generic gathered body (same output).
fn shared_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LVM6_SHARED").map_or(true, |v| v != "0"))
}
