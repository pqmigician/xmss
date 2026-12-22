//! Incrementally built, cached Merkle subtrees.
//!
//! A [`Job`] computes the subtree with `2^height` leaves starting at leaf
//! `start` of tree `(layer, tree)`, and keeps every node at height
//! `>= min_level`. Work is split into single leaves: any thread may claim the
//! next unclaimed leaf ([`Job::contribute`]), compute it without holding a
//! lock, and hand it to a short critical section that folds finished leaves,
//! in order, into a treehash stack. That lets signers spread the cost of the
//! next tree over many signatures, and lets several threads share it.

use crate::core::Core;
use crate::hash::HashSuite;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

/// The finished nodes of a subtree at heights `min_level..=height`.
pub(crate) struct Subtree<const N: usize> {
    min_level: u32,
    /// `levels[k]` holds the nodes at height `min_level + k`, left to right,
    /// numbered from the start of the subtree.
    levels: Vec<Vec<[u8; N]>>,
}

impl<const N: usize> Subtree<N> {
    pub(crate) fn root(&self) -> &[u8; N] {
        &self.levels.last().expect("non-empty subtree")[0]
    }

    /// Node `index` (relative to the subtree) at `height >= min_level`.
    #[inline(always)]
    pub(crate) fn node(&self, height: u32, index: u64) -> &[u8; N] {
        &self.levels[(height - self.min_level) as usize][index as usize]
    }

    pub(crate) fn heap_bytes(&self) -> usize {
        self.levels.iter().map(|l| l.capacity() * N).sum()
    }
}

struct Fold<const N: usize> {
    /// Next leaf (relative) to fold in.
    next: u64,
    /// Leaves finished out of order, waiting for their predecessors.
    pending: BTreeMap<u64, [u8; N]>,
    /// Treehash stack of `(node, height)`.
    stack: Vec<([u8; N], u32)>,
    levels: Vec<Vec<[u8; N]>>,
}

pub(crate) struct Job<const N: usize> {
    layer: u32,
    tree: u64,
    start: u32,
    height: u32,
    min_level: u32,
    claimed: AtomicU64,
    fold: Mutex<Fold<N>>,
    finished: Condvar,
    result: OnceLock<Arc<Subtree<N>>>,
}

impl<const N: usize> Job<N> {
    pub(crate) fn new(layer: u32, tree: u64, start: u32, height: u32, min_level: u32) -> Self {
        debug_assert!(min_level <= height);
        Job {
            layer,
            tree,
            start,
            height,
            min_level,
            claimed: AtomicU64::new(0),
            fold: Mutex::new(Fold {
                next: 0,
                pending: BTreeMap::new(),
                stack: Vec::with_capacity(height as usize + 1),
                levels: (min_level..=height)
                    .map(|l| Vec::with_capacity(1 << (height - l)))
                    .collect(),
            }),
            finished: Condvar::new(),
            result: OnceLock::new(),
        }
    }

    fn total(&self) -> u64 {
        1u64 << self.height
    }

    /// The finished subtree, if it is complete.
    pub(crate) fn get(&self) -> Option<&Arc<Subtree<N>>> {
        self.result.get()
    }

    /// Claims and computes one leaf. Returns `false` if no leaf was left to claim.
    pub(crate) fn contribute<H: HashSuite<N>>(&self, core: &Core<N, H>, skgen: &H::Keyed) -> bool {
        if self.result.get().is_some() {
            return false;
        }
        let j = self.claimed.fetch_add(1, Ordering::Relaxed);
        if j >= self.total() {
            return false;
        }
        let leaf = core.leaf(skgen, self.layer, self.tree, self.start + j as u32);

        let mut f = self.fold.lock().unwrap_or_else(|e| e.into_inner());
        if j != f.next {
            f.pending.insert(j, leaf);
            return true;
        }
        self.fold_leaf(core, &mut f, leaf);
        while let Some(leaf) = {
            let next = f.next;
            f.pending.remove(&next)
        } {
            self.fold_leaf(core, &mut f, leaf);
        }
        if f.next == self.total() {
            let levels = std::mem::take(&mut f.levels);
            let _ = self.result.set(Arc::new(Subtree {
                min_level: self.min_level,
                levels,
            }));
            f.stack = Vec::new();
            self.finished.notify_all();
        }
        true
    }

    fn fold_leaf<H: HashSuite<N>>(&self, core: &Core<N, H>, f: &mut Fold<N>, leaf: [u8; N]) {
        let pos = self.start + f.next as u32;
        let mut node = leaf;
        let mut height = 0;
        if self.min_level == 0 {
            f.levels[0].push(node);
        }
        while let Some(&(left, h)) = f.stack.last()
            && h == height
        {
            f.stack.pop();
            node = core.node_hash(
                self.layer,
                self.tree,
                height,
                pos >> (height + 1),
                &left,
                &node,
            );
            height += 1;
            if height >= self.min_level {
                f.levels[(height - self.min_level) as usize].push(node);
            }
        }
        f.stack.push((node, height));
        f.next += 1;
    }

    /// Returns the finished subtree, computing any unclaimed leaves on this
    /// thread and then waiting for leaves other threads are still computing.
    pub(crate) fn wait<H: HashSuite<N>>(
        &self,
        core: &Core<N, H>,
        skgen: &H::Keyed,
    ) -> Arc<Subtree<N>> {
        if let Some(r) = self.result.get() {
            return r.clone();
        }
        while self.contribute(core, skgen) {}
        let mut f = self.fold.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(r) = self.result.get() {
                return r.clone();
            }
            f = self.finished.wait(f).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Like [`wait`](Self::wait), but with the `multithread` feature spreads
    /// the remaining leaves over the rayon thread pool.
    pub(crate) fn complete<H: HashSuite<N>>(
        &self,
        core: &Core<N, H>,
        skgen: &H::Keyed,
    ) -> Arc<Subtree<N>> {
        #[cfg(feature = "multithread")]
        {
            use rayon::prelude::*;
            let threads = rayon::current_num_threads();
            if threads > 1 && self.result.get().is_none() {
                (0..threads)
                    .into_par_iter()
                    .for_each(|_| while self.contribute(core, skgen) {});
            }
        }
        self.wait(core, skgen)
    }
}
