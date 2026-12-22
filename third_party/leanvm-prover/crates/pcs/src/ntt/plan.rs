//! The plan of an encode: where its layers split between the gathered passes and the deep pass.

use primitives::log2_strict_usize;

use super::stage::LOG_BATCH;

/// How an encode of `2^log_d` rows splits its layers `start..log_d`.
///
/// - The far layers `start..deep_start` run as gathered passes of at most `max_g` layers each.
/// - The near layers `deep_start..log_d` run as one deep pass over L2-sized sub-blocks.
/// - It holds numbers only and is `Copy`, so an encode can keep it to read rows back.
/// - [`AdditiveNttF64::rows`](super::AdditiveNttF64::rows) rebuilds a row from it, so it must come from the same pool size as the encode.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Plan {
    pub(super) log_d: usize,
    pub(super) num_ntts: usize,
    /// The first layer of the encode, where the cosets split.
    pub(super) start: usize,
    pub(super) deep_start: usize,
    /// Most layers one gathered pass runs: what the L2 budget holds.
    pub(super) max_g: usize,
}

impl Plan {
    /// The plan of an encode from layer `start`.
    pub(super) fn new(log_d: usize, num_ntts: usize, start: usize) -> Self {
        let deep_start = deep_start(log_d, num_ntts, start);
        Self {
            log_d,
            num_ntts,
            start,
            deep_start,
            max_g: fit(l2_words(), num_ntts),
        }
    }

    /// lvm6 `coset-deep`: the plan whose deep pass is every layer (`deep_start = start`), whatever the cache budget:
    /// each deep sub-block is one coset, built from the message in a thread's scratch.
    pub(super) fn deep_only(log_d: usize, num_ntts: usize, start: usize) -> Self {
        Self {
            log_d,
            num_ntts,
            start,
            deep_start: start,
            max_g: fit(l2_words(), num_ntts),
        }
    }

    /// Whether the first gathered pass can read a lane-major message itself: it has a layer to run, whole cache
    /// lines in a row, and enough residues to batch.
    pub(super) fn reads_lanes(&self) -> bool {
        let g = (self.deep_start - self.start).min(self.max_g);
        self.start < self.deep_start && self.num_ntts.is_multiple_of(8) && self.log_d - self.start - g >= LOG_BATCH
    }

    /// Whether the first gathered pass can directly stage a selected-lane subset into `BATCH * num_ntts` rows.
    pub(super) fn reads_selected_lanes(&self) -> bool {
        let g = (self.deep_start - self.start).min(self.max_g);
        self.start < self.deep_start
            && self.log_d - self.start - g >= LOG_BATCH
            && (1usize << g) * super::stage::BATCH * self.num_ntts <= l2_words()
    }

    /// Whether an opening can rebuild a row from a lane-major message alone: one gathered pass reads it and
    /// covers every layer before the deep pass.
    pub(super) fn rebuilds_from_lanes(&self) -> bool {
        self.reads_lanes() && self.single_gathered_pass()
    }

    /// The gathered passes as `(layer, g)`: each runs layers `layer..layer + g`.
    pub(super) fn gathered(&self) -> impl Iterator<Item = (usize, usize)> + use<> {
        let (deep_start, max_g) = (self.deep_start, self.max_g);
        let mut layer = self.start;
        std::iter::from_fn(move || {
            (layer < deep_start).then(|| {
                let g = (deep_start - layer).min(max_g);
                layer += g;
                (layer - g, g)
            })
        })
    }

    /// Whether one gathered pass covers every layer before the deep pass.
    pub(super) fn single_gathered_pass(&self) -> bool {
        self.start < self.deep_start && self.deep_start - self.start <= self.max_g
    }

    /// Whether a deep pass has layers to run.
    pub(super) fn has_deep(&self) -> bool {
        self.deep_start < self.log_d
    }

    /// Whether the deep pass hands rows over itself: it starts past layer 0 and has layers to run.
    ///
    /// A deep pass from layer 0 is one sub-block on one thread, so its rows go over in parallel afterwards.
    pub(super) fn fuses_rows(&self) -> bool {
        0 < self.deep_start && self.deep_start < self.log_d
    }

    /// The log of the rows of one deep sub-block: a block of layer `deep_start`.
    pub(super) fn log_sub(&self) -> usize {
        self.log_d - self.deep_start
    }

    /// Words of one deep sub-block.
    pub(super) fn sub_len(&self) -> usize {
        self.num_ntts << self.log_sub()
    }

    /// The log of the rows of one deep task: a run of sub-blocks of at least an L2 budget of rows, so a high
    /// rate's tiny sub-blocks still reach the hasher in whole batches.
    pub(super) fn log_task(&self) -> usize {
        self.log_sub().max(self.max_g.min(self.log_d - par_log(self.log_d)))
    }

    /// The log of the rows of a block handed over in parallel after the last pass: four blocks per worker.
    pub(super) fn log_handover_rows(&self) -> usize {
        let log_tasks = (4 * parallel::num_threads()).next_power_of_two().ilog2() as usize;
        self.log_d - log_tasks.min(self.log_d)
    }

    /// Words of the buffer the encode left.
    pub fn words(&self) -> usize {
        self.num_ntts << self.log_d
    }
}

/// How many rows, as a log, a cache budget of `words` holds.
///
/// At 51 lanes: 2^17 / 51 -> 2^11 rows in L2, 2^18 / 51 -> 2^12 rows in L3.
///
/// At least 2^1 rows, even when the budget holds fewer: a pass of no layers would never advance.
pub(super) fn fit(words: usize, num_ntts: usize) -> usize {
    (words / num_ntts).max(2).ilog2() as usize
}

/// From 2^12 rows on, a deep pass cuts at least 2^LOG_SUBS_PER_WORKER sub-blocks per worker: this log of them.
fn par_log(log_d: usize) -> usize {
    /// Below this domain the transform is too small to split across the pool.
    const PARALLEL_FLOOR_LOG_D: usize = 12;
    /// Fewest rows a deep sub-block takes when splitting for parallelism.
    const MIN_SUB_LOG: usize = 8;
    if log_d >= PARALLEL_FLOOR_LOG_D {
        (log2_strict_usize(parallel::num_threads().next_power_of_two()) + LOG_SUBS_PER_WORKER).min(log_d - MIN_SUB_LOG)
    } else {
        0
    }
}

/// Hoisted ABBA toggle for Pack v19 DFNTT (`090B`, default `false`: +35.5 ms on commit+open on EPYC 9R14 ABBA).
#[inline]
pub(super) fn pack19_dfntt_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LVM6_PACK19_DFNTT")
            .ok()
            .is_some_and(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
    })
}

/// Where the deep pass of a `2^log_d`-row transform from layer `start` starts.
///
/// - If every layer fits one L3 sub-block, the deep pass is the whole transform: one sweep.
/// - Otherwise the deep pass keeps one L2 sub-block of layers.
fn deep_start(log_d: usize, num_ntts: usize, start: usize) -> usize {
    // Use seven gathered layers for the 44/46-word Linux L0 and the legacy 50-word layout.
    // This makes four adjacent residues (128 * 184 or 128 * 200 words) fit the
    // gathered tile budget, so writes can use complete cache lines.
    // The 1024-row deep block is 368 or 400 KiB, still below a Zen 4 L2.
    let tot = log_d.saturating_sub(start);
    let deep = if (log_d, start) == (23, 6)
        && (num_ntts == 50 || ((num_ntts == 46 || num_ntts == 44) && cfg!(target_arch = "x86_64")))
    {
        10
    } else if pack19_dfntt_enabled()
        && tot == 17
        && num_ntts <= 32
        && l2_words() >= 1 << 15
        && cfg!(target_arch = "x86_64")
    {
        // Idea 090B: 6+11 split for 17-layer 32-lane L0 (EV-KING-544 (20,3,32), H19-APEX (19,2,32)).
        // Gathered pass: 6 layers (2 radix-8 sweeps, staged_rows=true in 128 KiB).
        // Deep pass: 11 layers (512 KiB <= 1 MiB Zen-4 L2, [2,3,3,3] DF -> 4 sweeps; 6 total vs 7).
        11
    } else if pack19_dfntt_enabled()
        && tot == 16
        && matches!(num_ntts, 48 | 64)
        && l2_words() >= 1 << 15
        && cfg!(target_arch = "x86_64")
    {
        // Idea 090B: 6+10 split for 16-layer 8-aligned Shape-B L0 (CONV-SIZE-25b 48/64w, SPEED-3L-C 64w).
        // Unlocks staged_rows=true (256/192 KiB stage), cuts gathered sweeps 3 -> 2, deep = 512/384 KiB.
        // Leaves 58w/60w coset L0 (skip=6) at deep=9 so k=512 keeps full 8-way WIN4 windows4 active.
        10
    } else if (log_d, start, num_ntts) == (23, 6, 32) && l2_words() >= 1 << 15 {
        // B32 retains the 8+9 split and three full deep radix-8 passes.
        9
    } else if tot <= fit(L3_WORDS, num_ntts) {
        fit(L3_WORDS, num_ntts)
    } else {
        fit(l2_words(), num_ntts)
    };
    log_d.saturating_sub(deep).max(par_log(log_d)).max(start)
}

/// Words one L2-resident unit of work may span: a gathered row group or a deep sub-block.
///
/// # Why this value
///
/// - 2^17 words is 1 MiB, a whole Zen 5 L2.
/// - At 51 lanes it plans one gathered pass plus the deep pass, where 2^16 words planned two plus one.
///
/// # On Apple silicon
///
/// - A deep layer costs about the same whether its sub-block fits a cache or not: the transform is compute bound.
/// - A gathered layer costs more than a deep one, its rows scattered over more streams than the prefetcher follows.
/// - So the budget is sized to push layers into the deep pass, not to fit a cache.
/// - It exceeds [`L3_WORDS`], which then changes no plan.
#[cfg(not(all(target_arch = "aarch64", target_os = "macos")))]
pub(super) const L2_WORDS: usize = 1 << 15;
#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
pub(super) const L2_WORDS: usize = 1 << 21;

/// Effective L2 budget in words (`L2_WORDS` by default; `LVM6_L2_WORDS_LOG` overrides for A/B sweeps).
#[inline]
pub(super) fn l2_words() -> usize {
    static VAL: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *VAL.get_or_init(|| {
        std::env::var("LVM6_L2_WORDS_LOG")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .map_or(L2_WORDS, |lg| 1usize << lg.clamp(14, 24))
    })
}

/// Deep sub-blocks cut per worker, as a log.
///
/// - Apple silicon mixes performance and efficiency cores.
/// - With one sub-block each, the performance cores would wait on the efficiency cores' sub-blocks.
/// - Elsewhere every core is alike, and one each suffices.
#[cfg(not(all(target_arch = "aarch64", target_os = "macos")))]
const LOG_SUBS_PER_WORKER: usize = 0;
#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
const LOG_SUBS_PER_WORKER: usize = 2;

/// Words a deep sub-block may span when it alone covers every layer.
///
/// # Why this value
///
/// - 2^18 words is 2 MiB, one thread's share of L3.
/// - Such a sub-block spills from L2 into L3.
/// - That costs extra L3 traffic, but saves a whole sweep of DRAM.
const L3_WORDS: usize = 1 << 18;
