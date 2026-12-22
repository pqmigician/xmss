//! A range of layers run over one sub-block of the domain.

use primitives::field::F64;

use super::kernels::{
    butterfly_interleaved_block, butterfly_interleaved_fused_2layer, butterfly_interleaved_fused_2layer_masked,
    butterfly_interleaved_fused_3layer, butterfly_interleaved_fused_3layer_masked,
};
use super::twiddles::AdditiveNttF64;

impl AdditiveNttF64 {
    /// Run layers `first_layer..log_d` over one sub-block of the domain.
    ///
    /// - The domain has `2^log_d` rows and splits into `2^outer_log` equal sub-blocks.
    /// - The buffer is one of them; its index fixes the global block index, and so the twiddle, of each block.
    /// - Layers fuse into radix-8 sweeps, with radix-4 sweeps where a lone radix-2 would be left over.
    ///
    /// With `live` (sorted), blocks that hold none of those buffer rows are left alone.
    ///
    /// - Only those rows come out right: a block feeds only the rows inside it, in every later layer.
    /// - A fused sweep skips whole blocks of its first layer, so a sparse `live` prunes coarsely.
    ///
    /// With a `src` as long as `buf`, the layers run over a copy of it, which the first sweep makes.
    /// That sweep loads from `src` and stores to `buf`, and the blocks it skips are not copied.
    /// Later sweeps work inside the blocks of the first, so they never read a word that was not copied.
    pub(super) fn run_layers(
        &self,
        buf: &mut [F64],
        src: Option<&[F64]>,
        log_d: usize,
        num_ntts: usize,
        first_layer: usize,
        outer_log: usize,
        sub_idx: usize,
        live: Option<&[usize]>,
    ) {
        if live.is_none() && super::plan::pack19_dfntt_enabled() {
            self.run_layers_df(buf, src, log_d, num_ntts, first_layer, outer_log, sub_idx);
            return;
        }
        self.run_layers_bf(buf, src, log_d, num_ntts, first_layer, outer_log, sub_idx, live);
    }

    #[allow(clippy::too_many_arguments)]
    fn run_layers_bf(
        &self,
        buf: &mut [F64],
        mut src: Option<&[F64]>,
        log_d: usize,
        num_ntts: usize,
        first_layer: usize,
        outer_log: usize,
        sub_idx: usize,
        live: Option<&[usize]>,
    ) {
        if let Some(src) = src.filter(|_| first_layer >= log_d) {
            buf.copy_from_slice(src);
        }
        let mut layer = first_layer;
        while layer < log_d {
            // This layer's blocks inside the buffer: how many, and their size in rows and words.
            let num_blocks_in_buf = 1usize << (layer - outer_log);
            let block_size = 1usize << (log_d - layer);
            let block_elems = block_size * num_ntts;
            // A block's index in the whole domain, which picks its twiddle.
            let global = |block_in_buf: usize| sub_idx * num_blocks_in_buf + block_in_buf;

            let radix = radix_layers(log_d - layer);
            if radix == 3 {
                // One radix-8 sweep (pruned to live output octants when `live` is sparse).
                let eighth = block_size >> 3;
                for_each_block_masked(num_blocks_in_buf, log_d - layer, 3, live, |block_in_buf, mask| {
                    let t = self.radix8(layer, global(block_in_buf));
                    let start = block_in_buf * block_elems;
                    butterfly_interleaved_fused_3layer_masked(
                        &mut buf[start..start + block_elems],
                        src.map(|s| &s[start..start + block_elems]),
                        &t,
                        eighth,
                        num_ntts,
                        mask,
                    );
                });
                layer += 3;
            } else if radix == 2 {
                // One radix-4 sweep (pruned to live output quarters when `live` is sparse).
                let quarter = block_size >> 2;
                for_each_block_masked(num_blocks_in_buf, log_d - layer, 2, live, |block_in_buf, mask| {
                    let global_block = global(block_in_buf);
                    let t = [
                        self.twiddle(layer, global_block),
                        self.twiddle(layer + 1, 2 * global_block),
                        self.twiddle(layer + 1, 2 * global_block + 1),
                    ];
                    let start = block_in_buf * block_elems;
                    butterfly_interleaved_fused_2layer_masked(
                        &mut buf[start..start + block_elems],
                        src.map(|s| &s[start..start + block_elems]),
                        &t,
                        quarter,
                        num_ntts,
                        mask,
                    );
                });
                layer += 2;
            } else {
                // One layer: a plain butterfly sweep.
                let block_size_half = block_size >> 1;
                for_each_block(num_blocks_in_buf, log_d - layer, live, |block_in_buf| {
                    let twiddle = self.twiddle(layer, global(block_in_buf));
                    let start = block_in_buf * block_elems;
                    // A lone layer is rare: its block is copied before it runs, not fused with it.
                    if let Some(src) = src {
                        buf[start..start + block_elems].copy_from_slice(&src[start..start + block_elems]);
                    }
                    butterfly_interleaved_block(
                        &mut buf[start..start + block_elems],
                        twiddle,
                        block_size_half,
                        num_ntts,
                    );
                });
                layer += 1;
            }
            src = None;
        }
    }

    /// Depth-first cache-oblivious dense [`Self::run_layers`] (`090B`): narrows sub-blocks recursively into
    /// L2/L1d-resident children while using Radix-4-first (`radix_layers_for(_, true)`) on large strides.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_layers_df(
        &self,
        buf: &mut [F64],
        src: Option<&[F64]>,
        log_d: usize,
        num_ntts: usize,
        layer: usize,
        outer_log: usize,
        sub_idx: usize,
    ) {
        if layer >= log_d {
            if let Some(s) = src {
                buf.copy_from_slice(s);
            }
            return;
        }
        if layer > outer_log {
            let n_blocks = 1usize << (layer - outer_log);
            let blk = buf.len() / n_blocks;
            for b in 0..n_blocks {
                let off = b * blk;
                self.run_layers_df(
                    &mut buf[off..off + blk],
                    src.map(|s| &s[off..off + blk]),
                    log_d,
                    num_ntts,
                    layer,
                    layer,
                    (sub_idx << (layer - outer_log)) + b,
                );
            }
            return;
        }
        let rem = log_d - layer;
        let rad = radix_layers_for(rem, true);
        let block_rows = 1usize << rem;
        match rad {
            3 => {
                let t = self.radix8(layer, sub_idx);
                butterfly_interleaved_fused_3layer(buf, src, &t, block_rows >> 3, num_ntts);
            }
            2 => {
                let t = [
                    self.twiddle(layer, sub_idx),
                    self.twiddle(layer + 1, 2 * sub_idx),
                    self.twiddle(layer + 1, 2 * sub_idx + 1),
                ];
                butterfly_interleaved_fused_2layer(buf, src, &t, block_rows >> 2, num_ntts);
            }
            _ => {
                if let Some(s) = src {
                    buf.copy_from_slice(s);
                }
                butterfly_interleaved_block(buf, self.twiddle(layer, sub_idx), block_rows >> 1, num_ntts);
            }
        }
        let next_layer = layer + rad;
        if next_layer < log_d {
            let n_children = 1usize << rad;
            let child_elems = buf.len() / n_children;
            for c in 0..n_children {
                let off = c * child_elems;
                self.run_layers_df(
                    &mut buf[off..off + child_elems],
                    None,
                    log_d,
                    num_ntts,
                    next_layer,
                    next_layer,
                    (sub_idx << rad) + c,
                );
            }
        }
    }

    /// Cache-blocked variant of [`Self::run_layers`] that hands each finished L2-resident sub-block directly to `sink`
    /// while its rows are hot in cache. Byte-identical output to `run_layers` followed by `sink(sub_idx << (log_d - outer_log), buf)`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_layers_with_sink(
        &self,
        buf: &mut [F64],
        src: Option<&[F64]>,
        log_d: usize,
        num_ntts: usize,
        first_layer: usize,
        outer_log: usize,
        sub_idx: usize,
        max_words: usize,
        sink: &super::encode::RowSink<'_>,
    ) {
        if first_layer >= log_d {
            if let Some(src) = src {
                buf.copy_from_slice(src);
            }
            sink(sub_idx << (log_d - outer_log), buf);
            return;
        }
        if buf.len() <= max_words {
            self.run_layers(buf, src, log_d, num_ntts, first_layer, outer_log, sub_idx, None);
            sink(sub_idx << (log_d - outer_log), buf);
            return;
        }
        if first_layer > outer_log {
            let n_blocks = 1usize << (first_layer - outer_log);
            let block_elems = buf.len() / n_blocks;
            for b in 0..n_blocks {
                let start = b * block_elems;
                self.run_layers_with_sink(
                    &mut buf[start..start + block_elems],
                    src.map(|s| &s[start..start + block_elems]),
                    log_d,
                    num_ntts,
                    first_layer,
                    first_layer,
                    (sub_idx << (first_layer - outer_log)) + b,
                    max_words,
                    sink,
                );
            }
            return;
        }
        // Run one fused sweep at `first_layer`, then recurse depth-first into each resulting child sub-block.
        let num_blocks_in_buf = 1usize << (first_layer - outer_log);
        let block_size = 1usize << (log_d - first_layer);
        let block_elems = block_size * num_ntts;
        let global = |block_in_buf: usize| sub_idx * num_blocks_in_buf + block_in_buf;
        let radix = radix_layers_for(log_d - first_layer, super::plan::pack19_dfntt_enabled());
        if radix == 3 {
            let eighth = block_size >> 3;
            for block_in_buf in 0..num_blocks_in_buf {
                let t = self.radix8(first_layer, global(block_in_buf));
                let start = block_in_buf * block_elems;
                butterfly_interleaved_fused_3layer(
                    &mut buf[start..start + block_elems],
                    src.map(|s| &s[start..start + block_elems]),
                    &t,
                    eighth,
                    num_ntts,
                );
            }
        } else if radix == 2 {
            let quarter = block_size >> 2;
            for block_in_buf in 0..num_blocks_in_buf {
                let global_block = global(block_in_buf);
                let t = [
                    self.twiddle(first_layer, global_block),
                    self.twiddle(first_layer + 1, 2 * global_block),
                    self.twiddle(first_layer + 1, 2 * global_block + 1),
                ];
                let start = block_in_buf * block_elems;
                butterfly_interleaved_fused_2layer(
                    &mut buf[start..start + block_elems],
                    src.map(|s| &s[start..start + block_elems]),
                    &t,
                    quarter,
                    num_ntts,
                );
            }
        } else {
            let block_size_half = block_size >> 1;
            for block_in_buf in 0..num_blocks_in_buf {
                let twiddle = self.twiddle(first_layer, global(block_in_buf));
                let start = block_in_buf * block_elems;
                if let Some(src) = src {
                    buf[start..start + block_elems].copy_from_slice(&src[start..start + block_elems]);
                }
                butterfly_interleaved_block(
                    &mut buf[start..start + block_elems],
                    twiddle,
                    block_size_half,
                    num_ntts,
                );
            }
        }
        let next_layer = first_layer + radix;
        let child_outer = next_layer;
        let n_children = 1usize << (child_outer - outer_log);
        let child_elems = buf.len() / n_children;
        for c in 0..n_children {
            let start = c * child_elems;
            self.run_layers_with_sink(
                &mut buf[start..start + child_elems],
                None,
                log_d,
                num_ntts,
                next_layer,
                child_outer,
                (sub_idx << (child_outer - outer_log)) + c,
                max_words,
                sink,
            );
        }
    }
}

/// Call `f` with each block of `1 << log_rows` rows that holds a row of `live` (sorted), along with a bitmask
/// of which of its `1 << sub_bits` output child slabs contain a row of `live`.
fn for_each_block_masked(
    num_blocks: usize,
    log_rows: usize,
    sub_bits: usize,
    live: Option<&[usize]>,
    mut f: impl FnMut(usize, u8),
) {
    let full = ((1u16 << (1 << sub_bits)) - 1) as u8;
    match live {
        None => {
            for b in 0..num_blocks {
                f(b, full);
            }
        }
        Some(rows) => {
            let child_log = log_rows - sub_bits;
            let child_mask = (1usize << sub_bits) - 1;
            for run in rows.chunk_by(|a, b| a >> log_rows == b >> log_rows) {
                let mut mask = 0u8;
                for &r in run {
                    mask |= 1u8 << ((r >> child_log) & child_mask);
                }
                f(run[0] >> log_rows, mask);
            }
        }
    }
}

/// Call `f` with each block of `1 << log_rows` rows that holds a row of `live` (sorted).
/// With no `live`, call it with every block of `num_blocks`.
fn for_each_block(num_blocks: usize, log_rows: usize, live: Option<&[usize]>, mut f: impl FnMut(usize)) {
    match live {
        None => (0..num_blocks).for_each(f),
        Some(rows) => rows
            .chunk_by(|a, b| a >> log_rows == b >> log_rows)
            .for_each(|run| f(run[0] >> log_rows)),
    }
}

/// How many layers the next sweep fuses, with `left` layers still to run.
///
/// - Dense (`090B`, `dense == true`): Radix-4-first whenever `left >= 4 && left % 3 != 0`, keeping large-stride
///   sweeps at 4/8 L1d ways and ending with Radix-8 for higher `NOSPILL` coverage.
/// - Sparse (`dense == false` or `LVM6_PACK19_DFNTT=0`): Radix-8 while three or more remain, only using Radix-4
///   when a lone Radix-2 would otherwise be left over (`left >= 4 && left % 3 == 1`).
#[inline]
pub(super) fn radix_layers_for(left: usize, dense: bool) -> usize {
    if dense {
        if left >= 4 && left % 3 != 0 { 2 } else { left.min(3) }
    } else if left >= 4 && left % 3 == 1 {
        2
    } else {
        left.min(3)
    }
}

pub(super) fn radix_layers(left: usize) -> usize {
    radix_layers_for(left, false)
}

#[cfg(test)]
mod pack19_dfntt_tests {
    use super::*;
    use primitives::test_rng::Rng;

    #[test]
    fn pack19_run_layers_df_matches_bf_across_shapes_and_offsets() {
        let mut rng = Rng::new(0x19_0090_DF);
        for log_d in 2..=12 {
            let ntt = AdditiveNttF64::standard(log_d);
            for &num_ntts in &[1usize, 8, 16, 32] {
                if (1usize << log_d) * num_ntts > (1 << 16) {
                    continue;
                }
                for outer_log in [0usize, 1.min(log_d), 2.min(log_d)] {
                    for first_layer in [outer_log, (outer_log + 1).min(log_d), (outer_log + 2).min(log_d)] {
                        let sub_rows = 1usize << (log_d - outer_log);
                        let elems = sub_rows * num_ntts;
                        let input: Vec<F64> = (0..elems).map(|_| F64(rng.next_u64())).collect();
                        let sub_idx = (rng.next_u64() as usize) & ((1usize << outer_log) - 1);

                        // In-place (`src = None`).
                        let mut bf = input.clone();
                        let mut df = input.clone();
                        ntt.run_layers_bf(&mut bf, None, log_d, num_ntts, first_layer, outer_log, sub_idx, None);
                        ntt.run_layers_df(&mut df, None, log_d, num_ntts, first_layer, outer_log, sub_idx);
                        assert_eq!(
                            df, bf,
                            "in-place mismatch log_d={log_d} num_ntts={num_ntts} outer={outer_log} first={first_layer} sub={sub_idx}"
                        );

                        // Out-of-place (`src = Some`).
                        let mut bf2 = vec![F64(0xDEAD); elems];
                        let mut df2 = vec![F64(0xBEEF); elems];
                        ntt.run_layers_bf(
                            &mut bf2,
                            Some(&input),
                            log_d,
                            num_ntts,
                            first_layer,
                            outer_log,
                            sub_idx,
                            None,
                        );
                        ntt.run_layers_df(
                            &mut df2,
                            Some(&input),
                            log_d,
                            num_ntts,
                            first_layer,
                            outer_log,
                            sub_idx,
                        );
                        assert_eq!(
                            df2, bf2,
                            "out-of-place mismatch log_d={log_d} num_ntts={num_ntts} outer={outer_log} first={first_layer} sub={sub_idx}"
                        );
                    }
                }
            }
        }
    }
}
