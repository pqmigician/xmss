//! The stateful signer.
//!
//! # State handling
//!
//! The only security-critical state is the next unused index. It lives
//! behind a mutex together with the tree cache. Reserving an index, taking
//! references to every cached tree the signature needs, and dropping trees no
//! later index can need all happen in one short critical section. The
//! expensive work (WOTS+ signing, building future trees) runs after the lock
//! is released. So an index is handed out at most once, even when many threads
//! sign with the same key, and a tree a slow signer still needs is never freed
//! under it: the signer holds its own `Arc` reference.
//!
//! # Precomputation
//!
//! Every tree of height `h' = h / d` is cached as
//! * a *top* part: all nodes at heights `>= c`, and
//! * *bottom* subtrees of height `c`, of which only the one holding the
//!   current leaf (and the next one, under construction) are kept.
//!
//! With `c = 0` the whole tree is stored and a signature costs only the
//! WOTS+ signature. With `c > 0` each signature also computes one leaf of
//! the next bottom subtree. For XMSS^MT the next tree on each layer is built
//! the same way, one leaf per signature that uses a new leaf on that layer, and
//! the WOTS+ signatures that link a tree to its parent are computed once per tree.
//! Nothing is recomputed from scratch at a tree boundary.

use crate::Error;
use crate::core::Core;
use crate::hash::{HashSuite, PAD_PRF, PAD_PRF_KEYGEN, to_byte};
use crate::params::Params;
use crate::tree::Job;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum JobKey {
    /// Top part of tree `(layer, tree)`.
    Top(u32, u64),
    /// Bottom subtree `(layer, g)`, `g` counting height-`c` subtrees across the whole layer.
    Bottom(u32, u64),
}

type ParentSig = Arc<OnceLock<Box<[u8]>>>;

struct State<const N: usize> {
    next: u64,
    jobs: HashMap<JobKey, Arc<Job<N>>>,
    /// For tree `(layer, t)` with `layer < d - 1`: the WOTS+ signature on its
    /// root by the layer above, followed by that leaf's authentication path.
    parent_sigs: HashMap<(u32, u64), ParentSig>,
}

/// What one signature needs, captured while the index is reserved.
struct Plan<const N: usize> {
    idx: u64,
    top: Vec<Arc<Job<N>>>,
    bottom: Vec<Option<Arc<Job<N>>>>,
    parent_sigs: Vec<ParentSig>,
    contribute: Vec<Arc<Job<N>>>,
}

pub(crate) struct Engine<const N: usize, H: HashSuite<N>> {
    core: Core<N, H>,
    skgen: H::Keyed,
    skprf: H::Keyed,
    root: [u8; N],
    /// Cache level `c`.
    c: u32,
    /// Subtree height `h'`.
    hp: u32,
    d: u32,
    max: u64,
    state: Mutex<State<N>>,
}

impl<const N: usize, H: HashSuite<N>> Engine<N, H> {
    /// Key generation from `SK_SEED || SK_PRF || PUB_SEED`, laid out as in the
    /// reference implementation. The first signature uses index `start`;
    /// every tree that signature needs is built here.
    pub(crate) fn new(params: Params, seed: &[u8], cache_level: u32, start: u64) -> Self {
        let sk_seed: [u8; N] = seed[..N].try_into().unwrap();
        let sk_prf: [u8; N] = seed[N..2 * N].try_into().unwrap();
        let pub_seed: [u8; N] = seed[2 * N..3 * N].try_into().unwrap();
        let hp = params.tree_height();
        let d = params.layers();
        let mut engine = Engine {
            core: Core::new(params, pub_seed),
            skgen: H::keyed(PAD_PRF_KEYGEN, &sk_seed),
            skprf: H::keyed(PAD_PRF, &sk_prf),
            root: [0; N],
            c: cache_level.min(hp),
            hp,
            d,
            max: params.max_signatures(),
            state: Mutex::new(State {
                next: start,
                jobs: HashMap::new(),
                parent_sigs: HashMap::new(),
            }),
        };

        // The public root: the single tree on the top layer.
        let top = engine.job(&mut engine.state.lock().unwrap(), JobKey::Top(d - 1, 0));
        engine.root = *top.complete(&engine.core, &engine.skgen).root();
        if start >= engine.max {
            engine.state.lock().unwrap().jobs.clear();
            return engine;
        }

        // Everything the first signature needs.
        let plan = engine.plan_for(start, false);
        for job in plan.top.iter().chain(plan.bottom.iter().flatten()) {
            job.complete(&engine.core, &engine.skgen);
        }
        for (layer, ps) in plan.parent_sigs.iter().enumerate() {
            let tree = start >> (hp * (layer as u32 + 1));
            ps.get_or_init(|| engine.parent_sig(layer as u32, tree, &plan));
        }
        drop(plan);
        engine
    }

    pub(crate) fn root(&self) -> &[u8; N] {
        &self.root
    }

    pub(crate) fn pub_seed(&self) -> &[u8; N] {
        &self.core.pub_seed
    }

    pub(crate) fn next_index(&self) -> u64 {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).next
    }

    pub(crate) fn cache_level(&self) -> u32 {
        self.c
    }

    /// Heap bytes held by finished cached trees.
    pub(crate) fn cache_bytes(&self) -> usize {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let trees: usize = st
            .jobs
            .values()
            .filter_map(|j| j.get())
            .map(|s| s.heap_bytes())
            .sum();
        let sigs: usize = st
            .parent_sigs
            .values()
            .filter_map(|s| s.get())
            .map(|s| s.len())
            .sum();
        trees + sigs
    }

    fn job(&self, st: &mut State<N>, key: JobKey) -> Arc<Job<N>> {
        st.jobs
            .entry(key)
            .or_insert_with(|| {
                Arc::new(match key {
                    JobKey::Top(layer, tree) => Job::new(layer, tree, 0, self.hp, self.c),
                    JobKey::Bottom(layer, g) => {
                        let per_tree = self.hp - self.c;
                        let tree = g >> per_tree;
                        let start = ((g & ((1u64 << per_tree) - 1)) << self.c) as u32;
                        Job::new(layer, tree, start, self.c, 0)
                    }
                })
            })
            .clone()
    }

    /// Collects the trees signature `idx` needs. With `advance`, also picks
    /// the future trees this signature helps build.
    fn plan_for(&self, idx: u64, advance: bool) -> Plan<N> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.plan_locked(&mut st, idx, advance)
    }

    fn plan_locked(&self, st: &mut State<N>, idx: u64, advance: bool) -> Plan<N> {
        let (hp, c, h) = (self.hp, self.c, self.hp * self.d);
        let mut plan = Plan {
            idx,
            top: Vec::with_capacity(self.d as usize),
            bottom: Vec::with_capacity(self.d as usize),
            parent_sigs: Vec::with_capacity(self.d as usize),
            contribute: Vec::new(),
        };
        for layer in 0..self.d {
            // Index of the leaf used on this layer, counted across the layer.
            let li = idx >> (hp * layer);
            let tree = li >> hp;
            plan.top.push(self.job(st, JobKey::Top(layer, tree)));
            plan.bottom
                .push((c > 0).then(|| self.job(st, JobKey::Bottom(layer, li >> c))));
            if layer + 1 < self.d {
                plan.parent_sigs
                    .push(st.parent_sigs.entry((layer, tree)).or_default().clone());
            }
            // Contribute to this layer's future trees whenever this signature
            // is the first to use a leaf of the layer.
            if advance && idx & ((1u64 << (hp * layer)) - 1) == 0 {
                let trees_on_layer = 1u64 << (h - hp * (layer + 1));
                if tree + 1 < trees_on_layer {
                    plan.contribute
                        .push(self.job(st, JobKey::Top(layer, tree + 1)));
                }
                let bottoms_on_layer = 1u64 << (h - hp * layer - c);
                if c > 0 && (li >> c) + 1 < bottoms_on_layer {
                    plan.contribute
                        .push(self.job(st, JobKey::Bottom(layer, (li >> c) + 1)));
                }
            }
        }
        plan
    }

    fn reserve(&self) -> Result<Plan<N>, Error> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let idx = st.next;
        if idx >= self.max {
            return Err(Error::KeyExhausted);
        }
        st.next = idx + 1;
        let plan = self.plan_locked(&mut st, idx, true);

        // No later index needs trees left of the current ones.
        let (hp, c) = (self.hp, self.c);
        st.jobs.retain(|key, _| match *key {
            JobKey::Top(layer, tree) => tree >= idx >> (hp * (layer + 1)),
            JobKey::Bottom(layer, g) => g >= (idx >> (hp * layer)) >> c,
        });
        st.parent_sigs
            .retain(|&(layer, tree), _| tree >= idx >> (hp * (layer + 1)));
        Ok(plan)
    }

    /// Appends the authentication path of `leaf` in a tree, read from its
    /// cached top part and bottom subtree.
    fn auth_path(&self, top: &Job<N>, bottom: Option<&Arc<Job<N>>>, leaf: u32, out: &mut Vec<u8>) {
        let top = top.wait(&self.core, &self.skgen);
        let bottom = bottom.map(|b| b.wait(&self.core, &self.skgen));
        for k in 0..self.hp {
            let sibling = ((leaf >> k) ^ 1) as u64;
            if k < self.c {
                let b = bottom.as_ref().expect("bottom subtree");
                out.extend_from_slice(b.node(k, sibling & ((1u64 << (self.c - k)) - 1)));
            } else {
                out.extend_from_slice(top.node(k, sibling));
            }
        }
    }

    /// The link from tree `(layer, tree)` to the layer above: WOTS+
    /// signature of its root plus the authentication path.
    fn parent_sig(&self, layer: u32, tree: u64, plan: &Plan<N>) -> Box<[u8]> {
        let l = layer as usize;
        let root = *plan.top[l].wait(&self.core, &self.skgen).root();
        let leaf = (tree & ((1u64 << self.hp) - 1)) as u32;
        let mut out = Vec::with_capacity((self.core.len + self.hp as usize) * N);
        self.core.wots_sign(
            &self.skgen,
            &root,
            layer + 1,
            tree >> self.hp,
            leaf,
            &mut out,
        );
        self.auth_path(
            &plan.top[l + 1],
            plan.bottom[l + 1].as_ref(),
            leaf,
            &mut out,
        );
        out.into_boxed_slice()
    }

    pub(crate) fn sign(&self, msg: &[u8]) -> Result<Vec<u8>, Error> {
        let plan = self.reserve()?;
        let idx = plan.idx;
        let p = &self.core.params;

        let mut sig = Vec::with_capacity(p.signature_bytes());
        sig.extend_from_slice(&idx.to_be_bytes()[8 - p.index_bytes()..]);
        let r = H::keyed_32(&self.skprf, &to_byte::<32>(idx));
        sig.extend_from_slice(&r);
        let mhash = H::h_msg(&r, &self.root, idx, msg);

        let leaf = (idx & ((1u64 << self.hp) - 1)) as u32;
        self.core
            .wots_sign(&self.skgen, &mhash, 0, idx >> self.hp, leaf, &mut sig);
        self.auth_path(&plan.top[0], plan.bottom[0].as_ref(), leaf, &mut sig);
        for (layer, ps) in plan.parent_sigs.iter().enumerate() {
            let tree = idx >> (self.hp * (layer as u32 + 1));
            sig.extend_from_slice(ps.get_or_init(|| self.parent_sig(layer as u32, tree, &plan)));
        }
        debug_assert_eq!(sig.len(), p.signature_bytes());

        for job in &plan.contribute {
            job.contribute(&self.core, &self.skgen);
        }
        Ok(sig)
    }
}

impl<const N: usize, H: HashSuite<N>> Drop for Engine<N, H> {
    fn drop(&mut self) {
        // Best-effort wipe of the secret-derived hash states.
        // SAFETY: the keyed states are plain integer arrays, for which all-zero is valid.
        unsafe {
            core::ptr::write_volatile(&mut self.skgen, core::mem::zeroed());
            core::ptr::write_volatile(&mut self.skprf, core::mem::zeroed());
        }
    }
}

/// Verification (RFC 8391, Algorithms 14 and 17).
pub(crate) fn verify<const N: usize, H: HashSuite<N>>(
    params: Params,
    root: &[u8; N],
    pub_seed: &[u8; N],
    msg: &[u8],
    sig: &[u8],
) -> bool {
    if sig.len() != params.signature_bytes() {
        return false;
    }
    let core = Core::<N, H>::new(params, *pub_seed);
    let ib = params.index_bytes();
    let idx = sig[..ib].iter().fold(0u64, |a, &b| (a << 8) | b as u64);
    if idx >= params.max_signatures() {
        return false;
    }
    let r: &[u8; N] = sig[ib..ib + N].try_into().unwrap();
    let mut node = H::h_msg(r, root, idx, msg);

    let hp = params.tree_height();
    let wots_bytes = core.len * N;
    let auth_bytes = hp as usize * N;
    let mut rest = &sig[ib + N..];
    let mut i = idx;
    for layer in 0..params.layers() {
        let leaf = (i & ((1u64 << hp) - 1)) as u32;
        let tree = i >> hp;
        let (wots, tail) = rest.split_at(wots_bytes);
        let (auth, tail) = tail.split_at(auth_bytes);
        let leaf_node = core.leaf_from_sig(wots, &node, layer, tree, leaf);
        node = core.root_from_auth(leaf_node, leaf, auth, layer, tree);
        rest = tail;
        i = tree;
    }
    // Both values are public; a plain comparison is fine.
    node == *root
}
