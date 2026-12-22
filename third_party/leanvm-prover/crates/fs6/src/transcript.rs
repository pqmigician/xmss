//! FORMAT6 §3–§4: the transcript is a hash chain over the oracle.
//!
//! - start: `a₀ = O(q₀)`, `q₀ = "lvm6/1" ‖ 0` (7 bytes); `st = O(a₀ ‖ c ‖ HDR)` (the seed; v2.2: `vk` is in `HDR`);
//!   `buf = []`;
//! - absorb: a prover message (scalars, words, nonces, caps) is written to `BODY` and appended to `buf`; Merkle
//!   openings are written to `BODY` only;
//! - draw: ask `st ‖ buf`; the answer becomes `st`, `buf = []`; the value is `χ(a)`;
//! - ground group `G(g)`: the least nonce `ν` (8 bytes LE, absorbed last) whose draw has PoW lane `< 2^(64−g)`;
//!   then further draws `D(k)` with an empty buffer (32-byte queries). No draw outside a group;
//! - bind `B` (v2.2): a draw whose value is discarded (only `st` moves), so the next ground query is short.
//!
//! The recorder keeps every query V asks, in V's order, with its answer: `q₀`, the seed, every chain query (a
//! grind's candidates are not V's queries; only the passing one is), and for an opening its leaf and node queries.
//! That list is what `SIGN` gets.
//!
//! Enforced here (panics: a prover bug, never input-dependent): the length rule (no chain query of 64, 256 or 368
//! bytes), every query `≤ 2^20` bytes, `1 ≤ g ≤ 23`, further draws only inside a group and with an empty buffer.

use crate::codec::{self, E};
use crate::merkle::{self, Tree6};
use crate::oracle::{self, Oracle};
use crate::{Digest, Trace};

/// `q₀ = "lvm6/1" ‖ 0`.
pub const Q0: [u8; 7] = *b"lvm6/1\0";

/// `P18`'s lengths no chain query may have (the leaf and node classes: 368, 256, 64). Another shape's list is
/// `Shape::forbidden_lengths` (FORMAT6 §3: `fsLenOK` per `Shape`), installed with [`Transcript::forbid`].
pub const FORBIDDEN_CHAIN_LENGTHS: [usize; 3] = [64, 256, 368];

/// `queryCap`.
pub const QUERY_CAP: usize = 1 << 20;

pub struct Transcript<'o> {
    o: &'o dyn Oracle,
    st: Digest,
    buf: Vec<u8>,
    body: Vec<u8>,
    trace: Trace,
    in_group: bool,
    forbidden: Vec<usize>,
    pub nonces: usize,
    pub draws: usize,
    pub binds: usize,
    /// Candidates the nonce searches asked (grinding work).
    pub candidates: u64,
    /// F2-chain: shape B's pure grind chains ([`crate::diet::grind_chains`]), searched as a whole at their first member.
    chains: Option<Box<ChainPlan>>,
}

/// F2-chain: per nonce index, its chain and position; the planned `(nonce, answer)` path of the current chain.
struct ChainPlan {
    at: Vec<Option<(usize, usize)>>,
    chains: Vec<Vec<(u32, usize)>>,
    path: Vec<(u64, Digest)>,
}

/// F2-chain: the lexicographically least path through a pure grind chain whose every nonce fits its field: member `j`
/// asks `prefix_j ‖ LE64 ν` with `ν < 2^w_j` and must pass `g_j` bits, `prefix_0 = st ‖ buf` and `prefix_{j+1}` the
/// member's answer. A depth-first search; each member's whole field is asked in one batch. `None` if no path exists
/// (probability below `2^-60` at shape B's widths: the lead field alone fails with `(1 − 2^-g)^(2^(g + 5))`).
fn chain_path(o: &dyn Oracle, prefix: &[u8], members: &[(u32, usize)], asked: &mut u64) -> Option<Vec<(u64, Digest)>> {
    let (g, w) = members[0];
    let mut answers = vec![[0u8; 32]; 1 << w];
    oracle::batch_nonces(o, prefix, 0, &mut answers);
    *asked += 1 << w;
    for (nu, a) in answers.iter().enumerate() {
        if !codec::pow_ok(a, g) {
            continue;
        }
        if members.len() == 1 {
            return Some(vec![(nu as u64, *a)]);
        }
        if let Some(mut rest) = chain_path(o, a, &members[1..], asked) {
            rest.insert(0, (nu as u64, *a));
            return Some(rest);
        }
    }
    None
}

impl ChainPlan {
    fn shape_b() -> Self {
        let widths = crate::diet::chain_widths();
        let mut at = vec![None; widths.len()];
        let chains: Vec<Vec<(u32, usize)>> = crate::diet::grind_chains()
            .into_iter()
            .enumerate()
            .map(|(c, ms)| {
                ms.iter()
                    .enumerate()
                    .map(|(j, &(k, g))| {
                        at[k] = Some((c, j));
                        (g, widths[k].expect("a chain member has a chain width"))
                    })
                    .collect()
            })
            .collect();
        Self { at, chains, path: Vec::new() }
    }
}

impl<'o> Transcript<'o> {
    /// `q₀`, then the seed `a₀ ‖ HDR` (v2.5; `c` is bound natively, `c = stmtOf(HDR)`, before any query).
    pub fn start(o: &'o dyn Oracle, hdr: &[u8]) -> Self {
        let a0 = oracle::ask(o, &Q0);
        let seed = [&a0[..], hdr].concat();
        let st = oracle::ask(o, &seed);
        Self {
            o,
            st,
            buf: Vec::new(),
            body: Vec::new(),
            trace: vec![(Q0.to_vec(), a0), (seed, st)],
            in_group: false,
            forbidden: FORBIDDEN_CHAIN_LENGTHS.to_vec(),
            nonces: 0,
            draws: 0,
            binds: 0,
            candidates: 0,
            // F2-chain: shape B's final step (its header's magic) plans its pure grind chains
            chains: (hdr.len() >= 8 && hdr[..8] == crate::schedule::MAGIC_B).then(|| Box::new(ChainPlan::shape_b())),
        }
    }

    /// The length rule of another shape (default: `P18`'s list).
    pub fn forbid(mut self, lengths: Vec<usize>) -> Self {
        self.forbidden = lengths;
        self
    }

    pub fn oracle(&self) -> &'o dyn Oracle {
        self.o
    }

    /// The chain state `st` (the last chain answer).
    pub fn state(&self) -> Digest {
        self.st
    }

    pub fn body_len(&self) -> usize {
        self.body.len()
    }

    pub fn trace_len(&self) -> usize {
        self.trace.len()
    }

    /// Whether a ground draw has opened a group (further draws are allowed with an empty buffer).
    pub fn in_group(&self) -> bool {
        self.in_group
    }

    /// Bytes absorbed since the last draw.
    pub fn pending(&self) -> usize {
        self.buf.len()
    }

    // ---------------------------------------------------------------- absorb

    /// A prover message: written to `BODY` and absorbed.
    pub fn absorb(&mut self, m: &[u8]) {
        self.body.extend_from_slice(m);
        self.buf.extend_from_slice(m);
    }

    /// `E(k)`: scalars, 16 bytes each.
    pub fn absorb_e(&mut self, es: &[E]) {
        for &e in es {
            let mut b = Vec::with_capacity(16);
            codec::put_e(&mut b, e);
            self.absorb(&b);
        }
    }

    /// `K(k)`: words, 8 bytes each.
    pub fn absorb_k(&mut self, ws: &[u64]) {
        for &w in ws {
            self.absorb(&w.to_le_bytes());
        }
    }

    /// `CAP(i)`: `2^lv` digests, absorbed.
    pub fn absorb_cap(&mut self, cap: &[Digest]) {
        for d in cap {
            self.absorb(d);
        }
    }

    /// Bytes of `BODY` that are not absorbed (Merkle openings).
    pub fn write_unabsorbed(&mut self, b: &[u8]) {
        self.body.extend_from_slice(b);
    }

    // ---------------------------------------------------------------- draws

    fn chain_step(&mut self, q: Vec<u8>, a: Digest) -> E {
        assert!(!self.forbidden.contains(&q.len()), "length rule: a chain query of {} bytes", q.len());
        assert!(q.len() <= QUERY_CAP, "a query above queryCap");
        self.trace.push((q, a));
        self.st = a;
        self.buf.clear();
        self.draws += 1;
        codec::chi(&a)
    }

    /// `G(g)`: the least nonce whose draw passes, absorbed last; the draw's `χ`.
    pub fn ground(&mut self, g: u32) -> E {
        if let Some(plan) = self.chains.as_mut()
            && let Some(&Some((c, j))) = plan.at.get(self.nonces)
        {
            // F2-chain: a pure grind chain's member takes the planned nonce (searched at the chain's first member)
            assert_eq!(plan.chains[c][j].0, g, "F2-chain: the schedule's grind at nonce {}", self.nonces);
            let mut prefix = Vec::with_capacity(32 + self.buf.len() + 8);
            prefix.extend_from_slice(&self.st);
            prefix.extend_from_slice(&self.buf);
            if j == 0 {
                let mut asked = 0;
                plan.path = chain_path(self.o, &prefix, &plan.chains[c], &mut asked).expect("F2-chain: a grind chain path");
                self.candidates += asked;
            } else {
                assert!(self.buf.is_empty() && plan.path.len() == plan.chains[c].len(), "F2-chain: a member follows its chain");
            }
            let (nonce, a) = plan.path[j];
            debug_assert_eq!(a, oracle::ask(self.o, &[&prefix[..], &nonce.to_le_bytes()].concat()));
            self.absorb(&nonce.to_le_bytes());
            prefix.extend_from_slice(&nonce.to_le_bytes());
            self.nonces += 1;
            self.in_group = true;
            return self.chain_step(prefix, a);
        }
        self.ground_with(g, |_| true)
    }

    /// `G(g)` where the prover also needs the challenge to be `usable` (e.g. leanVM's layer point `s ∉ K`): the
    /// least nonce whose draw passes the PoW and is usable. V checks only the PoW (it accepts any passing nonce).
    pub fn ground_with(&mut self, g: u32, usable: impl Fn(E) -> bool) -> E {
        assert!(
            self.chains.as_ref().is_none_or(|p| p.at.get(self.nonces).is_none_or(|x| x.is_none())),
            "F2-chain: a chain member grinds through `ground`"
        );
        assert!((1..=32).contains(&g) || (crate::params::B_OOD2 && g == 0), "a group's grind is 1..=32 bits");
        let mut prefix = Vec::with_capacity(32 + self.buf.len() + 8);
        prefix.extend_from_slice(&self.st);
        prefix.extend_from_slice(&self.buf);
        // L11a B_OOD2: grind 0, the nonce is the constant 0 (one query)
        let (nonce, a, asked) = match tamper::ground(self.o, &prefix, g) {
            Some(t) => t,
            None if g == 0 => {
                let mut q = prefix.clone();
                q.extend_from_slice(&0u64.to_le_bytes());
                (0, oracle::ask(self.o, &q), 1)
            }
            None => least_nonce(self.o, &prefix, g, &usable),
        };
        self.candidates += asked;
        self.absorb(&nonce.to_le_bytes());
        prefix.extend_from_slice(&nonce.to_le_bytes());
        self.nonces += 1;
        self.in_group = true;
        self.chain_step(prefix, a)
    }

    /// L11a B_FRAC: `G` at a fractional threshold `T`: the least nonce whose draw has PoW lane `< T`, absorbed last.
    pub fn ground_t(&mut self, t: u64) -> E {
        assert!(crate::params::B_FRAC && t >= 1 << 32, "a fractional threshold is a B_FRAC group's, at most 32 bits");
        let mut prefix = Vec::with_capacity(32 + self.buf.len() + 8);
        prefix.extend_from_slice(&self.st);
        prefix.extend_from_slice(&self.buf);
        let (nonce, a, asked) = least_nonce_t(self.o, &prefix, t);
        self.candidates += asked;
        self.absorb(&nonce.to_le_bytes());
        prefix.extend_from_slice(&nonce.to_le_bytes());
        self.nonces += 1;
        self.in_group = true;
        self.chain_step(prefix, a)
    }

    /// `B`: ask `st ‖ buf`, keep only the new state (value and PoW lane ignored). Opens no group: a `G` follows.
    pub fn bind(&mut self) {
        let mut q = Vec::with_capacity(32 + self.buf.len());
        q.extend_from_slice(&self.st);
        q.extend_from_slice(&self.buf);
        let a = oracle::ask(self.o, &q);
        self.chain_step(q, a);
        self.draws -= 1;
        self.binds += 1;
        self.in_group = false;
    }

    /// One further draw of the current group (empty buffer: the query is `st`, 32 bytes).
    pub fn draw(&mut self) -> E {
        assert!(self.in_group, "no draw outside a group: a further draw follows a ground draw");
        assert!(self.buf.is_empty(), "a further draw has an empty buffer (messages are bound by the next G)");
        let q = self.st.to_vec();
        let a = oracle::ask(self.o, &q);
        self.chain_step(q, a)
    }

    /// `D(k)`.
    pub fn draws(&mut self, k: usize) -> Vec<E> {
        (0..k).map(|_| self.draw()).collect()
    }

    // ---------------------------------------------------------------- openings

    /// `OPEN(i)` of `tree` at `positions` (in drawn order, repeats included): each opening's leaf bytes and
    /// siblings go to `BODY` (not absorbed), and V's `1 + ht − lv` queries with their answers to the trace.
    pub fn open(&mut self, tree: &Tree6, positions: &[usize], leaf: &dyn Fn(usize, &mut Vec<u8>)) {
        self.open_cached(tree, positions, leaf, None);
    }

    /// Same as [`Self::open`], supplying `cache` for a pruned [`Tree6`].
    pub fn open_cached(
        &mut self,
        tree: &Tree6,
        positions: &[usize],
        leaf: &dyn Fn(usize, &mut Vec<u8>),
        cache: Option<&merkle::SubtreeCache>,
    ) {
        let mut b = Vec::new();
        for &p in positions {
            b.clear();
            leaf(p, &mut b);
            if tamper::open(tree.ht) {
                // dev tamper: a wrong leaf byte, its opening's queries asked of the oracle (an honest trace of a
                // wrong opening: V's path ends off the cap)
                b[0] ^= 1;
                let sib = tree.siblings_cached(p, cache);
                merkle::opening_trace_asked(self.o, p, &b, &sib, &mut self.trace);
                self.body.extend_from_slice(&b);
                for s in sib {
                    self.body.extend_from_slice(&s);
                }
                continue;
            }
            tree.opening_trace_cached(p, &b, &mut self.trace, cache);
            self.body.extend_from_slice(&b);
            for s in tree.siblings_cached(p, cache) {
                self.body.extend_from_slice(&s);
            }
        }
    }

    /// An opening given as leaf bytes and siblings (leanVM's `MerklePath`): written to `BODY`, V's queries asked and
    /// recorded.
    pub fn open_asked(&mut self, p: usize, leaf: &[u8], siblings: &[Digest]) {
        merkle::opening_trace_asked(self.o, p, leaf, siblings, &mut self.trace);
        self.body.extend_from_slice(leaf);
        for s in siblings {
            self.body.extend_from_slice(s);
        }
    }

    /// Compact `OPEN(i)` of `tree` at `positions` (`CompactBCodec.openCompressed`): writes deduplicated leaf rows
    /// (stripping `zeros` known zero bytes and `tail_omit` trailing recoverable bytes) and pruned sibling digests
    /// to `payload` (NOT `self.body`), and appends the level-major queries to `self.trace`.
    pub fn open_compact(
        &mut self,
        tree: &Tree6,
        positions: &[usize],
        zeros: usize,
        tail_omit: usize,
        leaf: &dyn Fn(usize, &mut Vec<u8>),
        payload: &mut Vec<u8>,
    ) {
        self.open_compact_cached(tree, positions, zeros, tail_omit, leaf, payload, None);
    }

    /// Same as [`Self::open_compact`], supplying `cache` for a pruned [`Tree6`].
    #[allow(clippy::too_many_arguments)]
    pub fn open_compact_cached(
        &mut self,
        tree: &Tree6,
        positions: &[usize],
        zeros: usize,
        tail_omit: usize,
        leaf: &dyn Fn(usize, &mut Vec<u8>),
        payload: &mut Vec<u8>,
        cache: Option<&merkle::SubtreeCache>,
    ) {
        tree.open_compact_cached(positions, zeros, tail_omit, leaf, payload, &mut self.trace, cache);
    }

    /// Physical-order (`SmallCapsFallback`) truncated Merkle opening: records exact `physicalOrder` queries
    /// to `self.trace` without writing to `self.body` or packing a compact payload.
    pub fn open_physical_cached(
        &mut self,
        tree: &Tree6,
        positions: &[usize],
        leaf: &dyn Fn(usize, &mut Vec<u8>),
        cache: Option<&merkle::SubtreeCache>,
    ) {
        tree.open_physical_cached(positions, leaf, &mut self.trace, cache);
    }

    /// Deterministic adaptive PoW position draw for compact multiproofs: scans PoW-passing nonces in increasing
    /// order up to `max_tries`, stopping at the first nonce whose pruned batch size is `<= target_bytes` (or keeping
    /// the smallest batch among `max_tries`), then commits that nonce and its `position_draws() - 1` draws.
    pub fn draw_positions_adaptive(
        &mut self,
        l: &crate::params::Level,
        zeros: usize,
        tail_omit: usize,
        target_bytes: usize,
        max_tries: usize,
    ) -> (Vec<usize>, usize) {
        self.draw_positions_adaptive_t(l, None, zeros, tail_omit, target_bytes, max_tries)
    }

    /// [`Transcript::draw_positions_adaptive`]; L11a B_FRAC: with `Some(T)`, the PoW test is `lane < T` (the level's
    /// `grind_query` is then `⌈64 − log₂ T⌉`, for the window size only).
    pub fn draw_positions_adaptive_t(
        &mut self,
        l: &crate::params::Level,
        t_pow: Option<u64>,
        zeros: usize,
        tail_omit: usize,
        target_bytes: usize,
        max_tries: usize,
    ) -> (Vec<usize>, usize) {
        self.draw_positions_adaptive_t_bits(
            l,
            t_pow,
            zeros,
            tail_omit,
            merkle::LABEL_BITS,
            target_bytes,
            max_tries,
        )
    }

    /// [`Transcript::draw_positions_adaptive_t`] with explicit sibling bit-width `label_bits`
    /// (`224` for Shape B `Bip224`, `228` for `P17` `Trim228`).
    #[allow(clippy::too_many_arguments)]
    pub fn draw_positions_adaptive_t_bits(
        &mut self,
        l: &crate::params::Level,
        t_pow: Option<u64>,
        zeros: usize,
        tail_omit: usize,
        label_bits: usize,
        target_bytes: usize,
        max_tries: usize,
    ) -> (Vec<usize>, usize) {
        let wire_leaf = l.leaf_bytes - zeros - tail_omit;
        self.draw_positions_scored(l, t_pow, target_bytes, max_tries, &|pos| {
            merkle::compact_batch_bytes_bits(pos, l.path(), wire_leaf, label_bits)
        })
    }

    /// R13 uses the per-tree limits and passing draw counts in search.rs.
    /// The shortest passing draw is retained if no draw meets the target.
    pub fn draw_graded_positions(&mut self, l: &crate::params::Level, t: u64,
                                 tree: usize, leaf_bytes: usize, used: usize) -> (Vec<usize>, usize) {
        const _: () = assert!(crate::search::ROW0 == crate::params::PB_L0_WIRE, "the search tables are fitted per level-0 wire row");
        let (target, tries) = (crate::search::stop(tree, used), crate::search::TRIES[tree]);
        self.draw_positions_scored(l, Some(t), target, tries, &|pos| {
            merkle::graded_batch_bytes(tree, pos, leaf_bytes)
        })
    }

    fn draw_positions_scored(&mut self, l: &crate::params::Level, t_pow: Option<u64>,
                             target_bytes: usize, max_tries: usize,
                             score: &(dyn Fn(&[usize]) -> usize + Sync)) -> (Vec<usize>, usize) {
        assert!((1..=32).contains(&l.grind_query), "a group's grind is 1..=32 bits");
        let t_pow = t_pow.unwrap_or(1u64 << (64 - l.grind_query));
        assert!(max_tries >= 1);
        let mut prefix = Vec::with_capacity(32 + self.buf.len() + 8);
        prefix.extend_from_slice(&self.st);
        prefix.extend_from_slice(&self.buf);
        let n_draws = l.position_draws();
        let n_extra = n_draws.saturating_sub(1);
        let from = 0u64;
        const MAX_DRAWS: usize = 32;
        let eval_buf = |o: &dyn Oracle, a0: Digest, extra_out: &mut [Digest], pos_out: &mut [usize]| -> usize {
            let mut cur_st = a0;
            if n_draws <= MAX_DRAWS {
                let mut draws = [[0u64; 2]; MAX_DRAWS];
                draws[0] = codec::chi(&a0);
                for d in 1..n_draws {
                    cur_st = oracle::ask(o, &cur_st);
                    extra_out[d - 1] = cur_st;
                    draws[d] = codec::chi(&cur_st);
                }
                merkle::positions_into(&draws[..n_draws], l.ht, pos_out);
            } else {
                let mut draws = Vec::with_capacity(n_draws);
                draws.push(codec::chi(&a0));
                for d in 1..n_draws {
                    cur_st = oracle::ask(o, &cur_st);
                    extra_out[d - 1] = cur_st;
                    draws.push(codec::chi(&cur_st));
                }
                merkle::positions_into(&draws, l.ht, pos_out);
            }
            score(pos_out)
        };
        let (nonce, a0, extra, pos, sz) = if let Some((nonce, a0, cached, sz, asked)) = self.o.find_pow_matching_t(
            &prefix,
            from,
            t_pow,
            max_tries,
            target_bytes,
            n_extra,
            l.queries,
            &eval_buf,
        ) {
            self.candidates += asked;
            let (extra, pos) = cached.unwrap_or_else(|| {
                let mut extra = vec![[0u8; 32]; n_extra];
                let mut pos = vec![0usize; l.queries];
                let _ = eval_buf(self.o, a0, &mut extra, &mut pos);
                (extra, pos)
            });
            (nonce, a0, extra, pos, sz)
        } else {
            let eval_hit = |o: &dyn Oracle, nonce: u64, a0: Digest| -> (u64, Digest, Vec<Digest>, Vec<usize>, usize) {
                let mut extra = vec![[0u8; 32]; n_extra];
                let mut pos = vec![0usize; l.queries];
                let sz = eval_buf(o, a0, &mut extra, &mut pos);
                (nonce, a0, extra, pos, sz)
            };
            let mut best: Option<(u64, Digest, Vec<Digest>, Vec<usize>, usize)> = None;
            if max_tries == 1 {
                let (nonce, a0, asked) = next_pow_nonce_t(self.o, &prefix, from, t_pow);
                self.candidates += asked;
                best = Some(eval_hit(self.o, nonce, a0));
            } else {
                // Reuse each fetched nonce window across all passing nonces in strictly increasing order before
                // asking the next window, preserving bit-identical nonce selection with `find_pow_matching`.
                let g = l.grind_query;
                let w = window(g);
                let mut answers = vec![[0u8; 32]; w as usize];
                let mut first = from;
                let mut tries = 0usize;
                'search: loop {
                    let hits = std::sync::Mutex::new(Vec::<usize>::new());
                    oracle::batch_nonces_then(self.o, &prefix, first, &mut answers, &|off, sub| {
                        let mut local = Vec::new();
                        for (i, a) in sub.iter().enumerate() {
                            if codec::pow_ok_t(a, t_pow) {
                                local.push(off + i);
                            }
                        }
                        if !local.is_empty() {
                            hits.lock().unwrap().extend(local);
                        }
                    });
                    self.candidates += w;
                    let mut hits = hits.into_inner().unwrap();
                    hits.sort_unstable();
                    for idx in hits {
                        let cand = eval_hit(self.o, first + idx as u64, answers[idx]);
                        let sz = cand.4;
                        if best.as_ref().is_none_or(|b| sz < b.4) {
                            best = Some(cand);
                        }
                        tries += 1;
                        if sz <= target_bytes || tries >= max_tries {
                            break 'search;
                        }
                    }
                    first += w;
                }
            }
            best.unwrap()
        };
        self.absorb(&nonce.to_le_bytes());
        prefix.extend_from_slice(&nonce.to_le_bytes());
        self.nonces += 1;
        self.in_group = true;
        self.chain_step(prefix, a0);
        for a in extra {
            let q = self.st.to_vec();
            self.chain_step(q, a);
        }
        (pos, sz)
    }

    /// Optimal-stopping-with-recall (Idea 084 Recall-HJB) query draw: scans `window(l.grind_query)`-sized
    /// nonce windows (`65,536` for Shape B L0/L1/L2) retaining the smallest pruned batch seen so far (`best`,
    /// tie-broken by least nonce). After at least one mandatory PoW witness is recorded, checks at EVERY window
    /// end (even with 0 new hits) whether `h_rem == 0 || best.sz <= stop_threshold(h_rem)`, and stops immediately
    /// inside a window if `sz <= stop_immediate`. Identical window hits on `Local` (`scan_pow_window_t`) and
    /// `Service` (`batch_nonces_then`), giving 100% bit-identical nonces across both backends.
    ///
    /// Returns `(positions, batch_bytes, raw_candidates_spent)`.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_positions_recall_t(
        &mut self,
        l: &crate::params::Level,
        t_pow: Option<u64>,
        zeros: usize,
        tail_omit: usize,
        label_bits: usize,
        window_size: u64,
        h_rem_start: u64,
        stop_immediate: usize,
        stop_threshold: &(dyn Fn(u64) -> usize + Sync),
    ) -> (Vec<usize>, usize, u64) {
        let t_pow = t_pow.unwrap_or_else(|| 1u64 << (64 - l.grind_query));
        let wire_leaf = l.leaf_bytes - zeros - tail_omit;
        self.draw_positions_recall_scored(
            l, t_pow, window_size, h_rem_start, stop_immediate, stop_threshold,
            &|pos| merkle::compact_batch_bytes_bits(pos, l.path(), wire_leaf, label_bits),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_positions_recall_scored(
        &mut self,
        l: &crate::params::Level,
        t_pow: u64,
        window_size: u64,
        h_rem_start: u64,
        stop_immediate: usize,
        stop_threshold: &(dyn Fn(u64) -> usize + Sync),
        score: &(dyn Fn(&[usize]) -> usize + Sync),
    ) -> (Vec<usize>, usize, u64) {
        assert!((1..=32).contains(&l.grind_query));
        assert!(window_size >= 1);
        let mut prefix = Vec::with_capacity(32 + self.buf.len() + 8);
        prefix.extend_from_slice(&self.st);
        prefix.extend_from_slice(&self.buf);
        let n_draws = l.position_draws();
        let n_extra = n_draws.saturating_sub(1);
        const MAX_DRAWS: usize = 32;
        let eval_hit = |o: &dyn Oracle, nonce: u64, a0: Digest| -> (u64, Digest, Vec<Digest>, Vec<usize>, usize) {
            let mut extra = vec![[0u8; 32]; n_extra];
            let mut pos = vec![0usize; l.queries];
            let mut cur_st = a0;
            if n_draws <= MAX_DRAWS {
                let mut draws = [[0u64; 2]; MAX_DRAWS];
                draws[0] = codec::chi(&a0);
                for d in 1..n_draws {
                    cur_st = oracle::ask(o, &cur_st);
                    extra[d - 1] = cur_st;
                    draws[d] = codec::chi(&cur_st);
                }
                merkle::positions_into(&draws[..n_draws], l.ht, &mut pos);
            } else {
                let mut draws = Vec::with_capacity(n_draws);
                draws.push(codec::chi(&a0));
                for d in 1..n_draws {
                    cur_st = oracle::ask(o, &cur_st);
                    extra[d - 1] = cur_st;
                    draws.push(codec::chi(&cur_st));
                }
                merkle::positions_into(&draws, l.ht, &mut pos);
            }
            let sz = score(&pos);
            (nonce, a0, extra, pos, sz)
        };
        let w = window_size;
        let mut answers: Vec<Digest> = Vec::new();
        let mut first = 0u64;
        let mut spent = 0u64;
        let mut best: Option<(u64, Digest, Vec<Digest>, Vec<usize>, usize)> = None;
        'search: loop {
            let hits: Vec<(u64, Digest)> = match self.o.scan_pow_window_t(&prefix, first, w, t_pow) {
                Some(h) => h,
                None => {
                    if answers.len() != w as usize {
                        answers.resize(w as usize, [0u8; 32]);
                    }
                    let found = std::sync::Mutex::new(Vec::<usize>::new());
                    oracle::batch_nonces_then(self.o, &prefix, first, &mut answers, &|off, sub| {
                        let mut local = Vec::new();
                        for (i, a) in sub.iter().enumerate() {
                            if codec::pow_ok_t(a, t_pow) {
                                local.push(off + i);
                            }
                        }
                        if !local.is_empty() {
                            found.lock().unwrap().extend(local);
                        }
                    });
                    let mut idxs = found.into_inner().unwrap();
                    idxs.sort_unstable();
                    idxs.into_iter().map(|idx| (first + idx as u64, answers[idx])).collect()
                }
            };
            self.candidates += w;
            spent = spent.saturating_add(w);
            let h_rem = h_rem_start.saturating_sub(spent);
            for (nonce, a0) in hits {
                let cand = eval_hit(self.o, nonce, a0);
                let sz = cand.4;
                if best.as_ref().is_none_or(|b| sz < b.4) {
                    best = Some(cand);
                }
                if stop_immediate > 0 && sz <= stop_immediate {
                    break 'search;
                }
            }
            if let Some(ref b) = best
                && (h_rem == 0 || b.4 <= stop_threshold(h_rem))
            {
                break 'search;
            }
            first = first.saturating_add(w);
        }
        let (nonce, a0, extra, pos, sz) = best.expect("at least one passing nonce below 2^64");
        self.absorb(&nonce.to_le_bytes());
        prefix.extend_from_slice(&nonce.to_le_bytes());
        self.nonces += 1;
        self.in_group = true;
        self.chain_step(prefix, a0);
        for a in extra {
            let q = self.st.to_vec();
            self.chain_step(q, a);
        }
        (pos, sz, spent)
    }

    /// `BODY` and the trace (V's queries in order, `q₀` and the seed first).
    /// The last chain query (tests).
    pub fn trace_last_query(&self) -> Vec<u8> {
        self.trace.last().expect("a query").0.clone()
    }

    pub fn finish(self) -> (Vec<u8>, Trace) {
        (self.body, self.trace)
    }
}

/// L11a B_FRAC: the least `ν ≥ from` with `pow_ok_t(O(prefix ‖ LE64 ν), T)`.
fn next_pow_nonce_t(o: &dyn Oracle, prefix: &[u8], from: u64, t: u64) -> (u64, Digest, u64) {
    if let Some((v, a, n)) = o.least_pow_nonce_t(prefix, from, t) {
        return (v, a, n);
    }
    let w = window(codec::t_ceil_bits(t));
    let mut answers = vec![[0u8; 32]; w as usize];
    let mut first = from;
    let mut asked = 0u64;
    loop {
        let least = std::sync::atomic::AtomicUsize::new(usize::MAX);
        oracle::batch_nonces_then(o, prefix, first, &mut answers, &|off, sub| {
            if let Some(i) = sub.iter().position(|a| codec::pow_ok_t(a, t)) {
                least.fetch_min(off + i, std::sync::atomic::Ordering::Relaxed);
            }
        });
        asked += w;
        let idx = least.into_inner();
        if idx < answers.len() {
            return (first + idx as u64, answers[idx], asked);
        }
        first += w;
    }
}

/// L11a B_FRAC: the least `ν ≥ 0` with `pow_ok_t(O(prefix ‖ LE64 ν), T)`: the nonce, its answer, candidates asked.
pub fn least_nonce_t(o: &dyn Oracle, prefix: &[u8], t: u64) -> (u64, Digest, u64) {
    next_pow_nonce_t(o, prefix, 0, t)
}

/// Candidates a window of the search asks: 64 up to `g = 8` (one round trip on the calling thread), then a
/// quarter of the expected `2^g`, at most 2^16 (spread over the connections). A function of `g` alone, and the
/// result is the least passing nonce for any window size anyway.
///
/// `small-window`: 8 for `g ≤ 4` (one 8-way permutation batch) and 16 for `g ≤ 6`, was 64. A step makes about a
/// thousand grinds of one to three bits (a sumcheck round's), each of which hashed 64 nonces (≈ 3 µs on one thread)
/// where the first passing one is expected within `2^g`. The expected nonces hashed, `w / (1 − (1 − 2^−g)^w)`, are
/// least at `w = 8` up to `g = 4` (`g = 2`: 8.9 against 64); a window that finds nothing is followed by the next.
pub fn window(g: u32) -> u64 {
    if g <= 4 {
        8
    } else if g <= 6 {
        16
    } else if g <= 8 {
        64
    } else {
        (1u64 << (g - 2)).clamp(256, 1 << 16)
    }
}

/// The least `ν ≥ 0` with `pow_ok(O(prefix ‖ LE64 ν), g)` and `usable(χ)`: the nonce, its answer, candidates asked.
pub fn least_nonce(o: &dyn Oracle, prefix: &[u8], g: u32, usable: &dyn Fn(E) -> bool) -> (u64, Digest, u64) {
    // `grind-once`: one parallel search where the oracle has one (the same least nonce as the windows below); a
    // passing nonce that is not usable resumes the search after it
    let (mut from, mut asked) = (0u64, 0u64);
    while let Some((v, a, n)) = o.least_pow_nonce(prefix, from, g) {
        asked += n;
        if usable(codec::chi(&a)) {
            return (v, a, asked);
        }
        from = v + 1;
    }
    assert!(from == 0, "an oracle's search is there for every call or none");
    let w = window(g);
    let mut answers = vec![[0u8; 32]; w as usize];
    let mut first = 0u64;
    loop {
        // `scan-in-task`: each chunk's task finds its first answer passing the PoW (was one thread's scan of the
        // whole window after the batch); the least of them is where the scan for the least usable one starts, so
        // the same nonce is found
        let least = std::sync::atomic::AtomicUsize::new(usize::MAX);
        oracle::batch_nonces_then(o, prefix, first, &mut answers, &|off, sub| {
            if let Some(i) = sub.iter().position(|a| codec::pow_ok(a, g)) {
                least.fetch_min(off + i, std::sync::atomic::Ordering::Relaxed);
            }
        });
        let from = least.into_inner().min(answers.len());
        if let Some(i) = answers[from..].iter().position(|a| codec::pow_ok(a, g) && usable(codec::chi(a))) {
            return (first + (from + i) as u64, answers[from + i], first + w);
        }
        first += w;
    }
}

/// m2a (dev, refv's negative controls on real proofs; never set in a timed run): one wrong prover message, the rest of
/// the proof honest. `LVM6_TAMPER_GROUND=g:n`: the `n`-th ground draw of grind `g` (0-based, in transcript order)
/// takes the least nonce that passes `g − 1` bits and fails `g` (so `V` must reject exactly at that group's PoW).
/// `LVM6_TAMPER_OPEN=ht:n`: the `n`-th opening of a tree of height `ht` gets its leaf's byte 0 flipped, its queries
/// asked of the oracle. Read once; unset, every call is one relaxed load.
pub mod tamper {
    use super::*;
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn spec(var: &str) -> Option<(u32, usize)> {
        let v = std::env::var(var).ok()?;
        let (a, b) = v.split_once(':').unwrap_or_else(|| panic!("{var}: A:N"));
        Some((a.parse().expect("A"), b.parse().expect("N")))
    }
    static G: OnceLock<Option<(u32, usize)>> = OnceLock::new();
    static O: OnceLock<Option<(u32, usize)>> = OnceLock::new();
    static GN: AtomicUsize = AtomicUsize::new(0);
    static ON: AtomicUsize = AtomicUsize::new(0);

    pub(super) fn ground(o: &dyn Oracle, prefix: &[u8], g: u32) -> Option<(u64, Digest, u64)> {
        let (tg, tn) = (*G.get_or_init(|| spec("LVM6_TAMPER_GROUND")))?;
        if tg != g || GN.fetch_add(1, Ordering::Relaxed) != tn {
            return None;
        }
        let mut q = prefix.to_vec();
        q.extend_from_slice(&[0; 8]);
        let at = q.len() - 8;
        for nu in 0u64.. {
            q[at..].copy_from_slice(&nu.to_le_bytes());
            let a = oracle::ask(o, &q);
            if (g == 1 || codec::pow_ok(&a, g - 1)) && !codec::pow_ok(&a, g) {
                eprintln!("LVM6_TAMPER_GROUND: ground #{tn} of grind {g}: nonce {nu} (PoW lane {:#018x}: passes {} bits, fails {g})", codec::pow_lane(&a), g - 1);
                return Some((nu, a, nu + 1));
            }
        }
        unreachable!()
    }

    pub(super) fn open(ht: u32) -> bool {
        let Some((th, tn)) = *O.get_or_init(|| spec("LVM6_TAMPER_OPEN")) else { return false };
        let hit = th == ht && ON.fetch_add(1, Ordering::Relaxed) == tn;
        if hit {
            eprintln!("LVM6_TAMPER_OPEN: opening #{tn} of a height-{ht} tree: leaf byte 0 flipped");
        }
        hit
    }
}
