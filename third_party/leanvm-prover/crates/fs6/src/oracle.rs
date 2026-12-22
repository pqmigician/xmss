//! The random oracle every Fiat–Shamir step and every Merkle hash queries: `O(q) = Keccak-256(k ‖ q)`
//! (`service/PROTOCOL.md` §2.0), answered by the service (`QUERY`, the service run) or computed in-process from
//! `/work/oracle.key` ([`Local`], the timed passes). Both give the same bytes, so nothing the prover writes depends
//! on which one is installed.
//!
//! Moved here from the binary's `oracle.rs` (P1) so that leanVM's crates (`fiat_shamir_prover`, `pcs`) can reach
//! the installed oracle. The service client stays in the binary and implements [`Oracle`].
//!
//! Batching (not normative, changes no byte; `stages/R0-service.md`): [`batch`] spreads a set of queries over
//! [`conns`] threads, each asking chunks of [`CHUNK`] queries on its own connection; one connection per CPU (8 on
//! the 4C/8T machine) whatever the compute pool's size.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use crate::Digest;

/// Writes query `i` into the (cleared) buffer.
pub type Builder<'a> = dyn Fn(usize, &mut Vec<u8>) + Sync + 'a;

/// Queries a batch asks per chunk (one `QUERY` request of at most 4,096 items).
pub const CHUNK: usize = 4096;

pub trait Oracle: Sync + Send {
    /// One answer (latency-bound: a chain step).
    fn ask(&self, q: &[u8]) -> Digest;
    /// `out[i] = O(q_i)` for the queries `build` writes, on the calling thread (one connection).
    fn ask_many_here(&self, out: &mut [Digest], build: &Builder) {
        let mut buf = Vec::new();
        for (i, o) in out.iter_mut().enumerate() {
            buf.clear();
            build(i, &mut buf);
            *o = self.ask(&buf);
        }
    }
    /// `out[i] = O(prefix ‖ LE64(first + i))`: a nonce window. [`Local`] hashes the prefix once.
    fn ask_nonces_here(&self, prefix: &[u8], first: u64, out: &mut [Digest]) {
        self.ask_many_here(out, &|i, b: &mut Vec<u8>| {
            b.extend_from_slice(prefix);
            b.extend_from_slice(&(first + i as u64).to_le_bytes());
        });
    }
    /// Append the five-byte position header to each row (after a `pad`-byte zero prefix, `BipartiteMerkle.mchgLeafPad`).
    /// Internal nodes also trim both child digests to the children's width `pair_bits` (C460: in bits, the low
    /// `256 − bits` bits of each child's LE word 3 cleared, [`keccak256::graded_mask`]).
    fn position_rows(&self, out: &mut [Digest], data: &[u8], stride: usize, off: usize,
                     len: usize, tag: u8, first: u32, pair_bits: Option<usize>, pad: usize) {
        self.ask_many_here(out, &|i, b| {
            b.extend_from_slice(&[0u8; keccak256::POSITION_PAD][..pad]);
            b.extend_from_slice(&data[i*stride+off..][..len]);
            if let Some(bits) = pair_bits {
                for start in [24, 56] {
                    let w3 = u64::from_le_bytes(b[start..start + 8].try_into().unwrap()) & keccak256::graded_mask(bits);
                    b[start..start + 8].copy_from_slice(&w3.to_le_bytes());
                }
            }
            b.push(tag);
            b.extend_from_slice(&(first+i as u32).to_le_bytes());
        });
    }
    /// Rebuild the 43-word terminal leaf in each service request (compact rows of `sub32_l0::PB_L0_LIVE_BYTES`:
    /// word 0, then the words after the zero ones).
    fn terminal_live_rows(&self, out: &mut [Digest], compact: &[u8], tag: u8, first: u32) {
        use crate::sub32_l0::PB_L0_LIVE_BYTES as ROW;
        assert_eq!(compact.len() / ROW, out.len());
        self.ask_many_here(out, &|i, bytes| {
            let row = &compact[i * ROW..][..ROW];
            bytes.extend_from_slice(&[0; keccak256::TERMINAL_PAD]);
            bytes.extend_from_slice(&keccak256::terminal_raw_row(row));
            bytes.push(tag);
            bytes.extend_from_slice(&(first + i as u32).to_le_bytes());
        });
    }

    /// H4: `out[i] = O(data[i·stride + off ..][..len])`, the queries read in place (`len` a multiple of 8). The
    /// default copies each query out and asks [`Oracle::ask_many_here`]; [`Local`] hashes them where they lie.
    fn ask_rows_here(&self, out: &mut [Digest], data: &[u8], stride: usize, off: usize, len: usize) {
        self.ask_many_here(out, &|i, b: &mut Vec<u8>| b.extend_from_slice(&data[i * stride + off..][..len]));
    }
    /// Hash `out.len()` consecutive 32-byte digest pairs `prev[2j] ‖ prev[2j+1]` with bytes 24..27 of each
    /// child zeroed (`trimDigest`). [`Local`] masks in-register with zero staging copy.
    fn ask_pairs_trimmed_here(&self, out: &mut [Digest], prev: &[Digest]) {
        self.ask_many_here(out, &|i, b: &mut Vec<u8>| {
            let mut l = prev[2 * i];
            let mut r = prev[2 * i + 1];
            crate::merkle::trim_digest(&mut l);
            crate::merkle::trim_digest(&mut r);
            b.extend_from_slice(&l);
            b.extend_from_slice(&r);
        });
    }
    /// Bipartite 224-bit leaf hashing: `out[i] = O(data[i·stride + off ..][..len] ‖ 0x00)`.
    fn ask_rows_tagged0_here(&self, out: &mut [Digest], data: &[u8], stride: usize, off: usize, len: usize) {
        self.ask_many_here(out, &|i, b: &mut Vec<u8>| {
            b.extend_from_slice(&data[i * stride + off..][..len]);
            b.push(0);
        });
    }
    /// Bipartite 224-bit internal pair hashing at child `level` (`0..ht-lv-1`):
    /// `O(trim224(prev[2j]) ‖ trim224(prev[2j+1]) ‖ ([0x01] if level % 2 == 0 else [0x02, 0x02]))`.
    fn ask_pairs_bip224_here(&self, out: &mut [Digest], prev: &[Digest], level: usize) {
        self.ask_many_here(out, &|i, b: &mut Vec<u8>| {
            let mut l = prev[2 * i];
            let mut r = prev[2 * i + 1];
            crate::merkle::trim_digest224(&mut l);
            crate::merkle::trim_digest224(&mut r);
            b.extend_from_slice(&l);
            b.extend_from_slice(&r);
            if level % 2 == 0 {
                b.push(1);
            } else {
                b.push(2);
                b.push(2);
            }
        });
    }
    /// Optional contiguous 4-packet Merkle window hashing (default declined; [`Local`] implements).
    fn windows(
        &self,
        _layout: keccak256::WindowRows,
        _data: &[u8],
        _depth: usize,
        _trim: bool,
        _out: &mut [Digest],
    ) -> bool {
        false
    }
    fn name(&self) -> &'static str;
    /// Optional wide-service I/O concurrency width (`wide-service-full`, Idea 052 Part B).
    /// Returns `None` on [`Local`] so the timed in-process path is completely untouched.
    fn wide_conns(&self) -> Option<usize> {
        None
    }
    /// Dispatch `0..n_chunks` across the oracle's persistent I/O pool (sync scoped).
    /// Returns `false` when unavailable (default / [`Local`] / nested worker call).
    fn run_wide(&self, _n_chunks: usize, _f: &(dyn Fn(usize) + Sync)) -> bool {
        false
    }
    /// Enqueue async leaf-row hashing for `k` rows into `out_ptr[0..k]`.
    /// Returns `false` when declined (default / [`Local`]), in which case caller falls back to [`Oracle::ask_rows_here`].
    ///
    /// # Safety
    /// Caller guarantees `out_ptr` points to `k` writable [`Digest`] slots that are disjoint from all other
    /// concurrent writes and remain alive and unmoved until [`Oracle::flush_rows`] returns.
    unsafe fn submit_rows(
        &self,
        _out_ptr: *mut Digest,
        _k: usize,
        _data: &[u8],
        _stride: usize,
        _off: usize,
        _len: usize,
    ) -> bool {
        false
    }
    /// Enqueue async bipartite tagged leaf-row hashing (`row[..len] ‖ 0x00`) for `k` rows into `out_ptr[0..k]`.
    /// Returns `false` when declined (default / [`Local`]).
    ///
    /// # Safety
    /// Same contract as [`Oracle::submit_rows`].
    unsafe fn submit_rows_tagged0(
        &self,
        _out_ptr: *mut Digest,
        _k: usize,
        _data: &[u8],
        _stride: usize,
        _off: usize,
        _len: usize,
    ) -> bool {
        false
    }
    /// Wait for all in-flight [`Oracle::submit_rows`] jobs to finish writing their destination buffers.
    fn flush_rows(&self) {}
    /// lvm6 (`grind-once`): the least `ν ≥ from` whose answer to `prefix ‖ LE64(ν)` passes the `g`-bit PoW
    /// (`codec::pow_ok`), its answer and the candidates hashed, in one parallel search; `None` where the oracle has
    /// no such search (the caller then scans windows of [`Oracle::ask_nonces_here`], which gives the same nonce).
    fn least_pow_nonce(&self, _prefix: &[u8], _from: u64, _g: u32) -> Option<(u64, Digest, u64)> {
        None
    }
    /// L11a B_FRAC: [`Oracle::least_pow_nonce`] at a threshold `T` (`lane < T`, `codec::pow_ok_t`).
    fn least_pow_nonce_t(&self, _prefix: &[u8], _from: u64, _t: u64) -> Option<(u64, Digest, u64)> {
        None
    }
    /// Single-dispatch predicate-filtered PoW search matching sequential scanning of the first `max_tries`
    /// PoW-passing nonces `>= from`: returns `(nonce, a0, cached_extra_and_pos, score, asked)` for the least
    /// passing nonce with `score <= target` among those first `max_tries`, or else the minimum-score (tie-broken
    /// by least nonce) among those first `max_tries`.
    #[allow(clippy::too_many_arguments)]
    fn find_pow_matching(
        &self,
        _prefix: &[u8],
        _from: u64,
        _g: u32,
        _max_tries: usize,
        _target: usize,
        _n_extra: usize,
        _n_pos: usize,
        _eval: &(dyn Fn(&dyn Oracle, Digest, &mut [Digest], &mut [usize]) -> usize + Sync),
    ) -> Option<(u64, Digest, Option<(Vec<Digest>, Vec<usize>)>, usize, u64)> {
        None
    }
    /// L11a B_FRAC: [`Oracle::find_pow_matching`] at a threshold `T`.
    #[allow(clippy::too_many_arguments)]
    fn find_pow_matching_t(
        &self,
        _prefix: &[u8],
        _from: u64,
        _t: u64,
        _max_tries: usize,
        _target: usize,
        _n_extra: usize,
        _n_pos: usize,
        _eval: &(dyn Fn(&dyn Oracle, Digest, &mut [Digest], &mut [usize]) -> usize + Sync),
    ) -> Option<(u64, Digest, Option<(Vec<Digest>, Vec<usize>)>, usize, u64)> {
        None
    }
    /// Scan an exact `[first, first + len)` nonce window for all PoW-passing nonces `pow_ok_t(O(prefix ‖ LE64(v)), t)`
    /// in strictly increasing `v` order (`Local` implements via parallel `PowTemplate`, giving 100% bit-identical
    /// window hits to `batch_nonces_then` on `Service`).
    fn scan_pow_window_t(&self, _prefix: &[u8], _first: u64, _len: u64, _t: u64) -> Option<Vec<(u64, Digest)>> {
        None
    }
}

/// `PRF_k(q) = Keccak-256(k ‖ q)` in-process: the hasher after the 32 key bytes, cloned per query.
///
/// R5 (PATCHES.md): a batch ([`Oracle::ask_many_here`], [`Oracle::ask_nonces_here`]) goes through leanVM's
/// multi-way Keccak (`keccak256::hash_many_from_state`, [`keccak256::LANES`] states per permutation: 8 on AVX-512),
/// runs of equal-length queries at a time; byte-identical to the one-query form, which stays the fallback
/// (`LVM6_KECCAK=scalar`, or a build whose `LANES` is 1).
#[derive(Clone)]
pub struct Local {
    h: keccak256::Hasher,
    key: [u8; 32],
}

impl Local {
    pub fn keyed(key: &[u8; 32]) -> Self {
        let mut h = keccak256::Hasher::new();
        h.update(key);
        Self { h, key: *key }
    }

    /// lvm6 `grind-two`: [`Oracle::least_pow_nonce`] where `k ‖ prefix ‖ LE64(ν)` does not fit one final block (the
    /// WHIR fold grinds: 32 + 96 + 8 = 136 bytes, two permutations). These searches scanned windows of 256 nonces on
    /// one thread. Here the pool takes chunks of nonces in increasing order and hashes each chunk with
    /// [`Oracle::ask_nonces_here`], the windows' own batch hash, so the answers are the same digests. The driver is
    /// `grind-once`'s, and the result is the least passing nonce, as with the windows.
    fn least_pow_nonce_blocks(&self, prefix: &[u8], from: u64, t_pow: u64) -> (u64, Digest, u64) {
        // L37s B_FRAC: the test is `lane < T` (`T = 2^(64−g)` is `pow_ok` at `g`); the chunk size follows `g = ⌊64 − log₂ T⌋`
        let g = crate::codec::t_floor_bits(t_pow);
        let t = stats_enabled().then(Instant::now);
        let chunk: u64 = (1u64 << g.saturating_sub(5)).clamp(64, 4096);
        let next = AtomicU64::new(0);
        let best = AtomicU64::new(u64::MAX);
        let hit: std::sync::Mutex<Option<(u64, Digest)>> = std::sync::Mutex::new(None);
        let asked = AtomicU64::new(0);
        parallel::for_each(parallel::num_threads(), |_| {
            let mut answers = vec![[0u8; 32]; chunk as usize];
            loop {
                let c = next.fetch_add(1, Ordering::Relaxed);
                let lo = from.saturating_add(c.saturating_mul(chunk));
                if lo >= best.load(Ordering::Acquire) || lo == u64::MAX {
                    return;
                }
                let n = (u64::MAX - lo).min(chunk) as usize;
                let sub = &mut answers[..n];
                self.ask_nonces_here(prefix, lo, sub);
                asked.fetch_add(n as u64, Ordering::Relaxed);
                if let Some(i) = sub.iter().position(|a| crate::codec::pow_ok_t(a, t_pow)) {
                    let v = lo + i as u64;
                    let mut h = hit.lock().unwrap();
                    if v < best.load(Ordering::Acquire) {
                        best.store(v, Ordering::Release);
                        *h = Some((v, sub[i]));
                    }
                    return;
                }
            }
        });
        let (v, d) = hit.into_inner().unwrap().expect("a passing nonce below 2^64");
        let asked = asked.into_inner();
        if let Some(t) = t {
            let q = prefix.len() + 8;
            note(asked, (q as u64) * asked, perms(q) * asked, t);
        }
        (v, d, asked)
    }
}

/// Whether batches use the multi-way permutation (`LVM6_KECCAK=scalar` turns it off).
pub fn multiway() -> bool {
    static M: OnceLock<bool> = OnceLock::new();
    *M.get_or_init(|| keccak256::LANES > 1 && std::env::var("LVM6_KECCAK").map_or(true, |v| v != "scalar"))
}

/// The sponge state after absorbing the whole `RATE`-byte blocks of `bytes` (a prefix every input shares), and the
/// number of bytes absorbed.
fn absorb_blocks(bytes: &[u8]) -> ([u64; keccak256::STATE_LANES], usize) {
    let mut st = [0u64; keccak256::STATE_LANES];
    let full = bytes.len() / keccak256::RATE * keccak256::RATE;
    for block in bytes[..full].chunks_exact(keccak256::RATE) {
        for (s, w) in st.iter_mut().zip(block.chunks_exact(8)) {
            *s ^= u64::from_le_bytes(w.try_into().unwrap());
        }
        keccak256::keccak_f(&mut st);
    }
    (st, full)
}

impl Oracle for Local {
    fn ask(&self, q: &[u8]) -> Digest {
        let mut h = self.h.clone();
        h.update(q);
        h.finalize()
    }
    /// `grind-once`: one dispatch for the whole search (the windows of `transcript::least_nonce` each dispatched,
    /// wrote and scanned a window of answers). Each pool thread takes the next chunk of nonces in increasing order and
    /// records the least passing nonce it finds; no chunk is taken once its first nonce is above the least found. So
    /// every chunk below the final least was taken and searched whole, and the result is the least passing nonce: the
    /// windows' answer.
    fn least_pow_nonce(&self, prefix: &[u8], from: u64, g: u32) -> Option<(u64, Digest, u64)> {
        self.least_pow_nonce_t(prefix, from, 1u64 << (64 - g))
    }
    /// L11a B_FRAC: the search at a threshold `T`; the kernel filters with the mask of `codec::t_floor_bits(T)` (for
    /// `T = 2^(64−g)`, exactly `g`'s, and every hit passes), each hit is then tested `lane < T`.
    fn least_pow_nonce_t(&self, prefix: &[u8], from: u64, t_pow: u64) -> Option<(u64, Digest, u64)> {
        let g = crate::codec::t_floor_bits(t_pow);
        // below 8 bits the calling thread's windows of 8 to 64 nonces are faster than a dispatch
        const GRIND_ONCE_MIN: u32 = 8;
        if !multiway() || g < GRIND_ONCE_MIN || parallel::num_threads() <= 1 || parallel::in_task() {
            return None;
        }
        let common = [&self.key[..], prefix].concat();
        let (st, done) = absorb_blocks(&common);
        let rest = &common[done..];
        if rest.len() + 8 >= keccak256::RATE {
            return Some(self.least_pow_nonce_blocks(prefix, from, t_pow));
        }
        let tpl = keccak256::PowTemplate::new(&st, rest);
        let t = stats_enabled().then(Instant::now);
        let mask = !0u64 << (64 - g);
        let chunk: u64 = (1u64 << g.saturating_sub(5)).clamp(64, 4096);
        let next = AtomicU64::new(0);
        let best = AtomicU64::new(u64::MAX);
        let hit: std::sync::Mutex<Option<(u64, Digest)>> = std::sync::Mutex::new(None);
        let asked = AtomicU64::new(0);
        parallel::for_each(parallel::num_threads(), |_| loop {
            let c = next.fetch_add(1, Ordering::Relaxed);
            let lo = from.saturating_add(c.saturating_mul(chunk));
            if lo >= best.load(Ordering::Acquire) || lo == u64::MAX {
                return;
            }
            let hi = lo.saturating_add(chunk);
            let mut found = None;
            let tested = tpl.for_each_until(lo..hi, mask, &best, |v, d| {
                if !crate::codec::pow_ok_t(&d, t_pow) {
                    return false;
                }
                found = Some((v, d));
                true
            });
            asked.fetch_add(tested, Ordering::Relaxed);
            if let Some((v, d)) = found {
                let mut h = hit.lock().unwrap();
                if v < best.load(Ordering::Acquire) {
                    best.store(v, Ordering::Release);
                    *h = Some((v, d));
                }
                return;
            }
        });
        let (v, d) = hit.into_inner().unwrap().expect("a passing nonce below 2^64");
        let asked = asked.into_inner();
        if let Some(t) = t {
            let q = prefix.len() + 8;
            note(asked, (q as u64) * asked, perms(q) * asked, t);
        }
        Some((v, d, asked))
    }
    fn find_pow_matching(
        &self,
        prefix: &[u8],
        from: u64,
        g: u32,
        max_tries: usize,
        target: usize,
        n_extra: usize,
        n_pos: usize,
        eval: &(dyn Fn(&dyn Oracle, Digest, &mut [Digest], &mut [usize]) -> usize + Sync),
    ) -> Option<(u64, Digest, Option<(Vec<Digest>, Vec<usize>)>, usize, u64)> {
        self.find_pow_matching_t(prefix, from, 1u64 << (64 - g), max_tries, target, n_extra, n_pos, eval)
    }
    /// L11a B_FRAC: the search at a threshold `T` (mask of `codec::t_floor_bits(T)`, then `lane < T`).
    fn find_pow_matching_t(
        &self,
        prefix: &[u8],
        from: u64,
        t_pow: u64,
        max_tries: usize,
        target: usize,
        n_extra: usize,
        n_pos: usize,
        eval: &(dyn Fn(&dyn Oracle, Digest, &mut [Digest], &mut [usize]) -> usize + Sync),
    ) -> Option<(u64, Digest, Option<(Vec<Digest>, Vec<usize>)>, usize, u64)> {
        let g = crate::codec::t_floor_bits(t_pow);
        const GRIND_ONCE_MIN: u32 = 8;
        if !multiway() || g < GRIND_ONCE_MIN || max_tries <= 1 || parallel::num_threads() <= 1 || parallel::in_task() {
            return None;
        }
        let common = [&self.key[..], prefix].concat();
        let (st, done) = absorb_blocks(&common);
        let rest = &common[done..];
        if rest.len() + 8 >= keccak256::RATE {
            return None;
        }
        let tpl = keccak256::PowTemplate::new(&st, rest);
        let t = stats_enabled().then(Instant::now);
        let mask = !0u64 << (64 - g);
        let chunk: u64 = (1u64 << g.saturating_sub(5)).clamp(64, 4096);
        let next = AtomicU64::new(0);
        let stop = AtomicU64::new(u64::MAX);
        struct State {
            hits: Vec<(u64, Digest, usize)>,
            best_ok: Option<(u64, Vec<Digest>, Vec<usize>)>,
            best_any: Option<(u64, usize, Vec<Digest>, Vec<usize>)>,
        }
        let state = std::sync::Mutex::new(State {
            hits: Vec::new(),
            best_ok: None,
            best_any: None,
        });
        let asked = AtomicU64::new(0);
        parallel::for_each(parallel::num_threads(), |_| {
            let mut extra_buf = vec![[0u8; 32]; n_extra];
            let mut pos_buf = vec![0usize; n_pos];
            loop {
                let c = next.fetch_add(1, Ordering::Relaxed);
                let lo = from.saturating_add(c.saturating_mul(chunk));
                if lo >= stop.load(Ordering::Acquire) || lo == u64::MAX {
                    return;
                }
                let hi = lo.saturating_add(chunk);
                let tested = tpl.for_each_until(lo..hi, mask, &stop, |v, d| {
                    if v >= stop.load(Ordering::Acquire) {
                        return true;
                    }
                    if !crate::codec::pow_ok_t(&d, t_pow) {
                        return false;
                    }
                    let sz = eval(self, d, &mut extra_buf, &mut pos_buf);
                    let mut guard = state.lock().unwrap();
                    guard.hits.push((v, d, sz));
                    if sz <= target {
                        if guard.best_ok.as_ref().is_none_or(|b| v < b.0) {
                            guard.best_ok = Some((v, extra_buf.clone(), pos_buf.clone()));
                        }
                        stop.fetch_min(v, Ordering::AcqRel);
                        return true;
                    }
                    if guard.best_ok.is_none()
                        && guard.best_any.as_ref().is_none_or(|b| (sz, v) < (b.1, b.0))
                    {
                        guard.best_any = Some((v, sz, extra_buf.clone(), pos_buf.clone()));
                    }
                    if guard.hits.len() >= max_tries {
                        guard.hits.sort_unstable_by_key(|h| h.0);
                        let kth = guard.hits[max_tries - 1].0;
                        stop.fetch_min(kth, Ordering::AcqRel);
                        if v >= kth {
                            return true;
                        }
                    }
                    false
                });
                asked.fetch_add(tested, Ordering::Relaxed);
            }
        });
        let mut st_out = state.into_inner().unwrap();
        st_out.hits.sort_unstable_by_key(|h| h.0);
        let limit = st_out.hits.len().min(max_tries);
        let chosen = st_out.hits[..limit]
            .iter()
            .find(|h| h.2 <= target)
            .or_else(|| st_out.hits[..limit].iter().min_by_key(|h| (h.2, h.0)))
            .copied()
            .expect("at least one passing nonce below 2^64");
        let cached = if let Some((v, extra, pos)) = st_out.best_ok
            && v == chosen.0
        {
            Some((extra, pos))
        } else if let Some((v, _, extra, pos)) = st_out.best_any
            && v == chosen.0
        {
            Some((extra, pos))
        } else {
            None
        };
        let asked = asked.into_inner();
        if let Some(t) = t {
            let q = prefix.len() + 8;
            note(asked, (q as u64) * asked, perms(q) * asked, t);
        }
        Some((chosen.0, chosen.1, cached, chosen.2, asked))
    }
    fn scan_pow_window_t(&self, prefix: &[u8], first: u64, len: u64, t_pow: u64) -> Option<Vec<(u64, Digest)>> {
        if len == 0 {
            return Some(Vec::new());
        }
        let g = crate::codec::t_floor_bits(t_pow);
        const GRIND_ONCE_MIN: u32 = 8;
        if !multiway() || g < GRIND_ONCE_MIN || parallel::in_task() {
            return None;
        }
        let common = [&self.key[..], prefix].concat();
        let (st, done) = absorb_blocks(&common);
        let rest = &common[done..];
        if rest.len() + 8 >= keccak256::RATE {
            return None;
        }
        let tpl = keccak256::PowTemplate::new(&st, rest);
        let t = stats_enabled().then(Instant::now);
        let mask = !0u64 << (64 - g);
        let end = first.saturating_add(len);
        let n_threads = parallel::num_threads().max(1);
        let mut hits: Vec<(u64, Digest)> = if n_threads <= 1 || len <= 2048 {
            let stop = AtomicU64::new(u64::MAX);
            let mut local = Vec::new();
            tpl.for_each_until(first..end, mask, &stop, |v, d| {
                if crate::codec::pow_ok_t(&d, t_pow) {
                    local.push((v, d));
                }
                false
            });
            local
        } else {
            let chunk: u64 = (len / (n_threads as u64 * 4)).clamp(512, 4096);
            let n_chunks = len.div_ceil(chunk) as usize;
            let parts: Vec<Vec<(u64, Digest)>> = parallel::map_collect(n_chunks, |c| {
                let lo = first.saturating_add((c as u64).saturating_mul(chunk));
                let hi = lo.saturating_add(chunk).min(end);
                let stop = AtomicU64::new(u64::MAX);
                let mut local = Vec::new();
                tpl.for_each_until(lo..hi, mask, &stop, |v, d| {
                    if crate::codec::pow_ok_t(&d, t_pow) {
                        local.push((v, d));
                    }
                    false
                });
                local
            });
            let mut all = Vec::new();
            for p in parts {
                all.extend(p);
            }
            all
        };
        hits.sort_unstable_by_key(|&(v, _)| v);
        if let Some(t) = t {
            let q = prefix.len() + 8;
            note(len, (q as u64) * len, perms(q) * len, t);
        }
        Some(hits)
    }
    fn ask_many_here(&self, out: &mut [Digest], build: &Builder) {
        if !multiway() {
            let mut buf = Vec::new();
            for (i, o) in out.iter_mut().enumerate() {
                buf.clear();
                build(i, &mut buf);
                *o = self.ask(&buf);
            }
            return;
        }
        // Runs of equal-length queries, each `k ‖ q`, hashed `LANES` at a time.
        let zero = [0u64; keccak256::STATE_LANES];
        let (mut data, mut q) = (Vec::new(), Vec::new());
        let (mut run, mut len) = (0usize, usize::MAX);
        let flush = |data: &mut Vec<u8>, out: &mut [Digest], len: usize| {
            if !out.is_empty() {
                keccak256::hash_many_from_state(data, 32 + len, &zero, out.as_flattened_mut());
            }
            data.clear();
        };
        for i in 0..out.len() {
            q.clear();
            build(i, &mut q);
            if q.len() != len {
                flush(&mut data, &mut out[run..i], len);
                (run, len) = (i, q.len());
            }
            data.extend_from_slice(&self.key);
            data.extend_from_slice(&q);
        }
        let n = out.len();
        flush(&mut data, &mut out[run..n], len);
    }
    fn ask_nonces_here(&self, prefix: &[u8], first: u64, out: &mut [Digest]) {
        if out.is_empty() {
            return;
        }
        if !multiway() {
            let mut h = self.h.clone();
            h.update(prefix);
            for (i, o) in out.iter_mut().enumerate() {
                let mut g = h.clone();
                g.update(&(first + i as u64).to_le_bytes());
                *o = g.finalize();
            }
            return;
        }
        // `k ‖ prefix`'s whole blocks once, then the rest and the nonce per input.
        let common = [&self.key[..], prefix].concat();
        let (st, done) = absorb_blocks(&common);
        let rest = &common[done..];
        let len = rest.len() + 8;
        // `grind-lanes`: one final block (every grind here): built in the lanes, no staging copy; the same digests
        if len < keccak256::RATE {
            keccak256::hash_nonces_from_state(&st, rest, first, out);
            return;
        }
        let mut data = Vec::with_capacity(out.len() * len);
        for i in 0..out.len() as u64 {
            data.extend_from_slice(rest);
            data.extend_from_slice(&(first + i).to_le_bytes());
        }
        keccak256::hash_many_from_state(&data, len, &st, out.as_flattened_mut());
    }
    fn ask_rows_here(&self, out: &mut [Digest], data: &[u8], stride: usize, off: usize, len: usize) {
        // H4: `k ‖ q` straight from the rows (`keccak256::hash_many_keyed`): no staging copy of the queries.
        // `env-once`: the `LVM6_KECCAK` switch is read once (it was an environment lookup, under the process's
        // environment lock, on every call)
        static KEYED: OnceLock<bool> = OnceLock::new();
        if *KEYED.get_or_init(|| std::env::var("LVM6_KECCAK").map_or(true, |v| v != "scalar")) && len % 8 == 0 {
            keccak256::hash_many_keyed(&self.key, data, stride, off, len, out);
        } else {
            self.ask_many_here(out, &|i, b: &mut Vec<u8>| b.extend_from_slice(&data[i * stride + off..][..len]));
        }
    }
    fn ask_pairs_trimmed_here(&self, out: &mut [Digest], prev: &[Digest]) {
        static KEYED: OnceLock<bool> = OnceLock::new();
        if *KEYED.get_or_init(|| std::env::var("LVM6_KECCAK").map_or(true, |v| v != "scalar")) {
            keccak256::hash_pairs_keyed_trimmed(&self.key, prev, out);
        } else {
            self.ask_many_here(out, &|i, b: &mut Vec<u8>| {
                let mut l = prev[2 * i];
                let mut r = prev[2 * i + 1];
                crate::merkle::trim_digest(&mut l);
                crate::merkle::trim_digest(&mut r);
                b.extend_from_slice(&l);
                b.extend_from_slice(&r);
            });
        }
    }
    fn ask_rows_tagged0_here(&self, out: &mut [Digest], data: &[u8], stride: usize, off: usize, len: usize) {
        static KEYED: OnceLock<bool> = OnceLock::new();
        if *KEYED.get_or_init(|| std::env::var("LVM6_KECCAK").map_or(true, |v| v != "scalar")) && len % 8 == 0 {
            keccak256::hash_many_keyed_tagged0(&self.key, data, stride, off, len, out);
        } else {
            self.ask_many_here(out, &|i, b: &mut Vec<u8>| {
                b.extend_from_slice(&data[i * stride + off..][..len]);
                b.push(0);
            });
        }
    }
    fn position_rows(&self, out: &mut [Digest], data: &[u8], stride: usize, off: usize,
                     len: usize, tag: u8, first: u32, pair_bits: Option<usize>, pad: usize) {
        keccak256::hash_position_rows(&self.key, data, stride, off, len, tag, first, pair_bits, pad, out);
    }

    fn terminal_live_rows(&self, out: &mut [Digest], compact: &[u8], tag: u8, first: u32) {
        keccak256::hash_terminal_live_rows(&self.key, compact, tag, first, out);
    }

    fn ask_pairs_bip224_here(&self, out: &mut [Digest], prev: &[Digest], level: usize) {
        static KEYED: OnceLock<bool> = OnceLock::new();
        if *KEYED.get_or_init(|| std::env::var("LVM6_KECCAK").map_or(true, |v| v != "scalar")) {
            keccak256::hash_pairs_keyed_bip224(&self.key, prev, level, out);
        } else {
            self.ask_many_here(out, &|i, b: &mut Vec<u8>| {
                let mut l = prev[2 * i];
                let mut r = prev[2 * i + 1];
                crate::merkle::trim_digest224(&mut l);
                crate::merkle::trim_digest224(&mut r);
                b.extend_from_slice(&l);
                b.extend_from_slice(&r);
                if level % 2 == 0 {
                    b.push(1);
                } else {
                    b.push(2);
                    b.push(2);
                }
            });
        }
    }
    fn windows(
        &self,
        layout: keccak256::WindowRows,
        data: &[u8],
        depth: usize,
        trim: bool,
        out: &mut [Digest],
    ) -> bool {
        static ENABLED: OnceLock<bool> = OnceLock::new();
        let ok = *ENABLED.get_or_init(|| {
            std::env::var("LVM6_KECCAK").map_or(true, |v| v != "scalar")
                && std::env::var("LVM6_MERKLE_4PKT").as_deref() == Ok("1")
        });
        ok && keccak256::hash_windows(&self.key, layout, data, depth, trim, out)
    }
    fn name(&self) -> &'static str {
        "local"
    }
}

// ------------------------------------------------------------------ the installed oracle

static ORACLE: OnceLock<Box<dyn Oracle>> = OnceLock::new();

/// Install the process's oracle (once, after `go`).
pub fn install(o: Box<dyn Oracle>) {
    if ORACLE.set(o).is_err() {
        panic!("the oracle is installed once");
    }
}

pub fn installed() -> bool {
    ORACLE.get().is_some()
}

pub fn get() -> &'static dyn Oracle {
    ORACLE.get().expect("no oracle installed").as_ref()
}

// ------------------------------------------------------------------ connections and counters

/// Threads (= service connections) a batch uses: `LVM6_CONNS`, else `max(8, pool size)`, at most 30 (the service
/// allows 32 connections; one more is the `SIGN` client's).
pub fn conns() -> usize {
    static C: OnceLock<usize> = OnceLock::new();
    *C.get_or_init(|| {
        std::env::var("LVM6_CONNS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or_else(|| parallel::num_threads().max(8))
            .clamp(1, 30)
    })
}

static QUERIES: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);
static PERMS: AtomicU64 = AtomicU64::new(0);
static WAIT_NS: AtomicU64 = AtomicU64::new(0);

/// `⌊(32 + |q|)/136⌋ + 1`: the service's permutations for one keyed query.
pub fn perms(len: usize) -> u64 {
    ((32 + len) / 136 + 1) as u64
}

/// Whether per-query oracle timing and atomic counter bookkeeping is enabled (`LVM6_ORACLE_STATS=1`, default OFF).
#[inline(always)]
fn stats_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LVM6_ORACLE_STATS").is_some_and(|v| v == "1"))
}

/// lvm6 `subtrees`: [`note`] for a batch asked outside this module.
pub(crate) fn note_counts(n: u64, bytes: u64, p: u64, t: Instant) {
    if stats_enabled() {
        note(n, bytes, p, t);
    }
}

fn note(n: u64, bytes: u64, p: u64, t: Instant) {
    if !stats_enabled() {
        return;
    }
    QUERIES.fetch_add(n, Ordering::Relaxed);
    BYTES.fetch_add(bytes, Ordering::Relaxed);
    PERMS.fetch_add(p, Ordering::Relaxed);
    WAIT_NS.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

/// Counted single query.
#[inline(always)]
pub fn ask(o: &dyn Oracle, q: &[u8]) -> Digest {
    if !stats_enabled() {
        return o.ask(q);
    }
    let t = Instant::now();
    let a = o.ask(q);
    note(1, q.len() as u64, perms(q.len()), t);
    a
}

/// Adaptive chunk size for wide service batches; keeps [`CHUNK`] unchanged on [`Local`].
#[inline]
fn wide_chunk(o: &dyn Oracle, n: usize, min_chunk: usize) -> usize {
    if let Some(w) = o.wide_conns() {
        if n <= min_chunk {
            n.max(1)
        } else {
            CHUNK.min(n.div_ceil(w)).max(min_chunk)
        }
    } else {
        CHUNK
    }
}

/// Run `f(chunk_index, chunk)` over the chunks of `out`. On wide service oracles (`o.wide_conns().is_some()`),
/// dispatches across the persistent I/O pool (`run_wide`, up to 28 connections); on [`Local`], preserves the
/// exact compute-pool path untouched. Each chunk's answers are functions of its queries: the split changes no byte.
fn spread_for(o: &dyn Oracle, out: &mut [Digest], chunk: usize, f: &(dyn Fn(usize, &mut [Digest]) + Sync)) {
    if out.is_empty() {
        return;
    }
    let n_chunks = out.len().div_ceil(chunk);
    if let Some(w) = o.wide_conns() {
        if w.min(n_chunks) <= 1 {
            for (c, sub) in out.chunks_mut(chunk).enumerate() {
                f(c, sub);
            }
            return;
        }
        let base = parallel::SendPtr(out.as_mut_ptr());
        let len = out.len();
        if o.run_wide(n_chunks, &|c| {
            let off = c * chunk;
            // SAFETY: chunk `c` is handed to at most one worker, and `run_wide` joins before `out` drops.
            let sub = unsafe { base.slice(off, chunk.min(len - off)) };
            f(c, sub);
        }) {
            return;
        }
        for (c, sub) in out.chunks_mut(chunk).enumerate() {
            f(c, sub);
        }
        return;
    }
    let threads = conns().min(n_chunks);
    if threads <= 1 {
        for (c, sub) in out.chunks_mut(chunk).enumerate() {
            f(c, sub);
        }
        return;
    }
    let base = parallel::SendPtr(out.as_mut_ptr());
    let len = out.len();
    // H4: on the compute pool (warm workers, no thread spawns per batch) unless called from a pool task. The chunks
    // are the same and each chunk's answers are functions of its queries, so no byte changes.
    if !parallel::in_task() && parallel::num_threads() > 1 && std::env::var_os("LVM6_SPREAD_SPAWN").is_none() {
        parallel::for_each(n_chunks, |c| {
            let off = c * chunk;
            // SAFETY: chunk `c` is one task's alone, and `out` outlives the dispatch.
            let sub = unsafe { base.slice(off, chunk.min(len - off)) };
            f(c, sub);
        });
        return;
    }
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                let base = &base;
                loop {
                    let c = next.fetch_add(1, Ordering::Relaxed);
                    if c >= n_chunks {
                        break;
                    }
                    let off = c * chunk;
                    // SAFETY: chunk `c` is taken by exactly one thread (the counter), and `out` outlives the scope.
                    let sub = unsafe { base.slice(off, chunk.min(len - off)) };
                    f(c, sub);
                }
            });
        }
    });
}

/// `out[i] = O(q_i)` for the queries `build` writes, over the oracle's connections.
pub fn batch(o: &dyn Oracle, out: &mut [Digest], build: &Builder) {
    let chunk = wide_chunk(o, out.len(), 256);
    if !stats_enabled() {
        spread_for(o, out, chunk, &|c, sub| {
            let off = c * chunk;
            o.ask_many_here(sub, &|i, b: &mut Vec<u8>| build(off + i, b));
        });
        return;
    }
    let t = Instant::now();
    let (lens, ps) = (AtomicU64::new(0), AtomicU64::new(0));
    spread_for(o, out, chunk, &|c, sub| {
        let off = c * chunk;
        let (l_sum, p_sum) = (AtomicU64::new(0), AtomicU64::new(0));
        o.ask_many_here(sub, &|i, b: &mut Vec<u8>| {
            let s = b.len();
            build(off + i, b);
            let l = b.len() - s;
            l_sum.store(l_sum.load(Ordering::Relaxed) + l as u64, Ordering::Relaxed);
            p_sum.store(p_sum.load(Ordering::Relaxed) + perms(l), Ordering::Relaxed);
        });
        lens.fetch_add(l_sum.into_inner(), Ordering::Relaxed);
        ps.fetch_add(p_sum.into_inner(), Ordering::Relaxed);
    });
    note(out.len() as u64, lens.into_inner(), ps.into_inner(), t);
}

/// H4: `out[i] = O(data[i·stride + off ..][..len])` over the oracle's connections, the queries
/// read in place ([`Oracle::ask_rows_here`]). The same answers as [`batch`] with a builder copying those bytes.
pub fn batch_rows(o: &dyn Oracle, out: &mut [Digest], data: &[u8], stride: usize, off: usize, len: usize) {
    let t = stats_enabled().then(Instant::now);
    let chunk = wide_chunk(o, out.len(), 256);
    spread_for(o, out, chunk, &|c, sub| o.ask_rows_here(sub, &data[c * chunk * stride..], stride, off, len));
    if let Some(t) = t {
        note(out.len() as u64, (len * out.len()) as u64, perms(len) * out.len() as u64, t);
    }
}

/// Hash `out.len()` consecutive 32-byte digest pairs `prev[2i] ‖ prev[2i+1]` with `trim_digest` applied in-place
/// per chunk (zero full-level copy, parallel across all wide service connections).
pub fn batch_pairs_trimmed(o: &dyn Oracle, out: &mut [Digest], prev: &[Digest]) {
    debug_assert_eq!(prev.len(), 2 * out.len());
    let t = stats_enabled().then(Instant::now);
    let chunk = wide_chunk(o, out.len(), 256);
    spread_for(o, out, chunk, &|c, sub| {
        let base = 2 * c * chunk;
        o.ask_pairs_trimmed_here(sub, &prev[base..base + 2 * sub.len()]);
    });
    if let Some(t) = t {
        let n = out.len() as u64;
        note(n, 64 * n, perms(64) * n, t);
    }
}

/// Bipartite 224-bit leaf batch: `out[i] = O(data[i·stride + off ..][..len] ‖ 0x00)` across connections.
pub fn batch_rows_tagged0(o: &dyn Oracle, out: &mut [Digest], data: &[u8], stride: usize, off: usize, len: usize) {
    let t = stats_enabled().then(Instant::now);
    let chunk = wide_chunk(o, out.len(), 256);
    spread_for(o, out, chunk, &|c, sub| {
        o.ask_rows_tagged0_here(sub, &data[c * chunk * stride..], stride, off, len)
    });
    if let Some(t) = t {
        let qlen = len + 1;
        note(out.len() as u64, (qlen * out.len()) as u64, perms(qlen) * out.len() as u64, t);
    }
}

/// Graded internal nodes across connections: `out[j] = O(trim(prev[2j]) ‖ trim(prev[2j+1]) ‖ tag ‖ LE32(id + j))`,
/// each child trimmed to `bits` (C460: the children's width in bits, [`Oracle::position_rows`]).
pub fn batch_position_pairs(o: &dyn Oracle, out: &mut [Digest], prev: &[Digest], tag: u8, id: u32, bits: usize) {
    let chunk = wide_chunk(o, out.len(), 256);
    spread_for(o, out, chunk, &|c, sub| {
        let start = c * chunk;
        o.position_rows(sub, prev[2*start..].as_flattened(), 64, 0, 64, tag, id + start as u32, Some(bits), 0);
    });
}
/// Bipartite 224-bit internal pair batch at child `level` (`0..ht-lv-1`) across connections.
pub fn batch_pairs_bip224(o: &dyn Oracle, out: &mut [Digest], prev: &[Digest], level: usize) {
    debug_assert_eq!(prev.len(), 2 * out.len());
    let t = stats_enabled().then(Instant::now);
    let chunk = wide_chunk(o, out.len(), 256);
    spread_for(o, out, chunk, &|c, sub| {
        let base = 2 * c * chunk;
        o.ask_pairs_bip224_here(sub, &prev[base..base + 2 * sub.len()], level);
    });
    if let Some(t) = t {
        let n = out.len() as u64;
        let qlen = if level % 2 == 0 { 65 } else { 66 };
        note(n, (qlen as u64) * n, perms(qlen) * n, t);
    }
}

/// `out[i] = O(prefix ‖ LE64(first + i))` over the oracle's connections.
pub fn batch_nonces(o: &dyn Oracle, prefix: &[u8], first: u64, out: &mut [Digest]) {
    batch_nonces_then(o, prefix, first, out, &|_, _| {});
}

/// `scan-in-task`: [`batch_nonces`] that hands each chunk's answers, with the index of the chunk's first, to `then`
/// on the task that asked them (while they are in its cache).
pub fn batch_nonces_then(o: &dyn Oracle, prefix: &[u8], first: u64, out: &mut [Digest], then: &(dyn Fn(usize, &[Digest]) + Sync)) {
    let t = stats_enabled().then(Instant::now);
    let w = o.wide_conns().unwrap_or_else(conns);
    let chunk = if out.len() <= 256 { out.len().max(1) } else { CHUNK.min(out.len().div_ceil(w)).max(64) };
    spread_for(o, out, chunk, &|c, sub| {
        o.ask_nonces_here(prefix, first + (c * chunk) as u64, sub);
        then(c * chunk, sub);
    });
    if let Some(t) = t {
        let q = prefix.len() + 8;
        note(out.len() as u64, (q * out.len()) as u64, perms(q) * out.len() as u64, t);
    }
}

pub fn report() -> String {
    format!(
        "oracle {}: queries {} bytes {} perms {} wait {:.3} s",
        ORACLE.get().map_or("none", |o| o.name()),
        QUERIES.load(Ordering::Relaxed),
        BYTES.load(Ordering::Relaxed),
        PERMS.load(Ordering::Relaxed),
        WAIT_NS.load(Ordering::Relaxed) as f64 * 1e-9
    )
}

#[cfg(test)]
mod r5_tests {
    use super::*;

    /// R5: the multi-way batch forms equal the one-query form (mixed lengths, multi-block keys ‖ prefixes).
    #[test]
    fn nonces_match_scalar() {
        let o = Local::keyed(&[0x3C; 32]);
        for pl in (0..300).step_by(7).chain([96, 97, 103, 104, 105, 111, 112, 239, 240, 247, 248]) {
            let prefix: Vec<u8> = (0..pl).map(|j| (j * 13 + pl) as u8).collect();
            for (first, n) in [(0u64, 1usize), (9, 8), (u64::MAX - 20, 21), (1 << 33, 70)] {
                let mut got = vec![[0u8; 32]; n];
                o.ask_nonces_here(&prefix, first, &mut got);
                for (i, d) in got.iter().enumerate() {
                    let mut q = prefix.clone();
                    q.extend_from_slice(&first.wrapping_add(i as u64).to_le_bytes());
                    assert_eq!(*d, o.ask(&q), "prefix {pl} first {first} i {i}");
                }
            }
        }
    }

    #[test]
    fn multiway_matches_scalar() {
        let o = Local::keyed(&[0x5A; 32]);
        let lens: Vec<usize> = (0..300).map(|i| [0, 1, 7, 64, 64, 64, 95, 96, 103, 104, 135, 136, 239, 256, 368][i % 15] + (i / 150)).collect();
        let q = |i: usize, b: &mut Vec<u8>| b.extend((0..lens[i]).map(|j| (i * 31 + j * 7) as u8));
        let mut out = vec![[0u8; 32]; lens.len()];
        o.ask_many_here(&mut out, &q);
        for (i, d) in out.iter().enumerate() {
            let mut b = Vec::new();
            q(i, &mut b);
            assert_eq!(*d, o.ask(&b), "query {i}");
        }
        // H4: the in-place keyed rows equal the one-query form (strides, offsets, lengths across block edges)
        for (stride, off, len, n) in [(384usize, 16usize, 368usize, 37usize), (64, 0, 64, 41), (256, 0, 256, 9), (48, 8, 32, 17), (8, 0, 8, 3), (1000, 3, 0, 5), (976, 0, 976, 11), (120, 8, 104, 9), (280, 0, 240, 6)] {
            let data: Vec<u8> = (0..(n - 1) * stride + off + len).map(|j| (j * 29 + 5) as u8).collect();
            let mut got = vec![[0u8; 32]; n];
            o.ask_rows_here(&mut got, &data, stride, off, len);
            for (i, d) in got.iter().enumerate() {
                assert_eq!(*d, o.ask(&data[i * stride + off..][..len]), "rows {stride} {off} {len} input {i}");
            }
        }
        for plen in [0usize, 40, 95, 96, 103, 104, 200, 300] {
            let prefix: Vec<u8> = (0..plen).map(|j| (j * 13) as u8).collect();
            let mut out = vec![[0u8; 32]; 37];
            o.ask_nonces_here(&prefix, 1000, &mut out);
            for (i, d) in out.iter().enumerate() {
                assert_eq!(*d, o.ask(&[&prefix[..], &(1000 + i as u64).to_le_bytes()].concat()), "prefix {plen} nonce {i}");
            }
        }
    }

    /// `grind-two`: the pool's two-block search returns the least passing nonce of a one-query scan, and its answer;
    /// L37s: also at fractional B_FRAC thresholds (`lane < T` between two integer grinds).
    #[test]
    fn two_block_pow_is_the_least() {
        let o = Local::keyed(&[0x7E; 32]);
        let cases = [(96usize, 10u32, 0u64), (96, 8, 5), (96, 12, 0), (100, 9, 0), (103, 10, 77), (200, 9, 0)];
        let tf = |g: u32| 1u64 << (64 - g);
        let fracs = [(96usize, tf(11) + tf(12), 0u64), (136, 4_700_320_636_137_407, 3), (103, tf(9) - 1, 11)];
        for (plen, t, from) in cases.iter().map(|&(p, g, f)| (p, tf(g), f)).chain(fracs) {
            let prefix: Vec<u8> = (0..plen).map(|j| (j * 11 + crate::codec::t_ceil_bits(t) as usize) as u8).collect();
            let (v, d, _) = o.least_pow_nonce_blocks(&prefix, from, t);
            let mut least = from;
            loop {
                let a = o.ask(&[&prefix[..], &least.to_le_bytes()].concat());
                if crate::codec::pow_ok_t(&a, t) {
                    assert_eq!((v, d), (least, a), "prefix {plen} T {t:#x}");
                    break;
                }
                least += 1;
            }
        }
    }
}
