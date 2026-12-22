//! WOTS+ (RFC 8391, Section 3), L-trees and Merkle tree hashing (Section 4.1).

use crate::address::{Adrs, TYPE_HASH, TYPE_LTREE, TYPE_OTS};
use crate::hash::{HashSuite, PAD_PRF, xor};
use crate::params::Params;
use core::marker::PhantomData;

/// Largest WOTS+ `len` over all parameter sets (`n = 64`).
pub(crate) const MAX_LEN: usize = 131;
/// `w - 1`, the last chain position.
const W1: u8 = 15;

/// Public, per-key hashing context: parameters and the precomputed
/// `PRF(PUB_SEED, ·)` state.
pub(crate) struct Core<const N: usize, H: HashSuite<N>> {
    pub(crate) params: Params,
    pub(crate) pub_seed: [u8; N],
    seed: H::Keyed,
    pub(crate) len: usize,
    _h: PhantomData<fn() -> H>,
}

impl<const N: usize, H: HashSuite<N>> Clone for Core<N, H> {
    fn clone(&self) -> Self {
        Core {
            seed: self.seed,
            ..*self
        }
    }
}

impl<const N: usize, H: HashSuite<N>> Core<N, H> {
    pub(crate) fn new(params: Params, pub_seed: [u8; N]) -> Self {
        debug_assert_eq!(params.n(), N);
        Core {
            params,
            pub_seed,
            seed: H::keyed(PAD_PRF, &pub_seed),
            len: params.wots_len(),
            _h: PhantomData,
        }
    }

    /// Base-16 digits of `msg` followed by the base-16 checksum (RFC 8391, Algorithm 5).
    #[inline(always)]
    fn chain_lengths(&self, msg: &[u8; N]) -> [u8; MAX_LEN] {
        let mut d = [0u8; MAX_LEN];
        let mut csum: u32 = 0;
        for (i, b) in msg.iter().enumerate() {
            d[2 * i] = b >> 4;
            d[2 * i + 1] = b & 15;
            csum += (W1 - (b >> 4)) as u32 + (W1 - (b & 15)) as u32;
        }
        // len_2 = 3 digits; the shift by 4 in the RFC is undone by reading the
        // top 12 of the 16 bits.
        d[2 * N] = ((csum >> 8) & 15) as u8;
        d[2 * N + 1] = ((csum >> 4) & 15) as u8;
        d[2 * N + 2] = (csum & 15) as u8;
        d
    }

    /// One chain step at position `j` of chain `chain` (RFC 8391, Algorithm 2).
    #[inline(always)]
    fn step(&self, mut a: Adrs, chain: usize, j: u8, x: &[u8; N]) -> [u8; N] {
        a.set_chain(chain as u32);
        a.set_hash(j as u32);
        a.set_key_and_mask(0);
        let key = H::keyed_32(&self.seed, &a.0);
        a.set_key_and_mask(1);
        let bm = H::keyed_32(&self.seed, &a.0);
        H::f(&key, &xor(x, &bm))
    }

    /// Advances every chain `i` of `nodes` from position `start[i]` to
    /// `end[i]`.
    ///
    /// Four chains advance together through the multi-lane hash functions. A
    /// lane that finishes its chain takes the next one, longest chains first,
    /// so lanes rarely sit idle.
    #[inline(always)]
    fn chains(&self, ots: Adrs, nodes: &mut [[u8; N]], start: &[u8], end: &[u8]) {
        let len = nodes.len();
        // Chains with at least one step, longest first (counting sort).
        let mut count = [0usize; 16];
        for i in 0..len {
            count[(end[i] - start[i]) as usize] += 1;
        }
        let mut slot = [0usize; 16];
        let mut total = 0;
        for steps in (1..16).rev() {
            slot[steps] = total;
            total += count[steps];
        }
        let mut order = [0u8; MAX_LEN];
        for i in 0..len {
            let steps = (end[i] - start[i]) as usize;
            if steps > 0 {
                order[slot[steps]] = i as u8;
                slot[steps] += 1;
            }
        }

        // Per lane: chain, next position, end position.
        let mut chain = [0usize; 4];
        let mut pos = [0u8; 4];
        let mut stop = [0u8; 4];
        let mut active = [false; 4];
        let mut next = 0;
        for l in 0..4 {
            if next < total {
                let c = order[next] as usize;
                next += 1;
                (chain[l], pos[l], stop[l], active[l]) = (c, start[c], end[c], true);
            }
        }
        let mut a = ots;
        loop {
            let n_active = active.iter().filter(|&&x| x).count();
            if n_active >= 3 {
                // Idle lanes repeat lane 0's work; their results are dropped.
                let src: [usize; 4] = core::array::from_fn(|l| if active[l] { l } else { 0 });
                let mut ak = [[0u8; 32]; 4];
                let mut am = [[0u8; 32]; 4];
                for l in 0..4 {
                    a.set_chain(chain[src[l]] as u32);
                    a.set_hash(pos[src[l]] as u32);
                    a.set_key_and_mask(0);
                    ak[l] = a.0;
                    a.set_key_and_mask(1);
                    am[l] = a.0;
                }
                let keys = H::keyed_32_x4(&self.seed, &ak);
                let masks = H::keyed_32_x4(&self.seed, &am);
                let x: [[u8; N]; 4] =
                    core::array::from_fn(|l| xor(&nodes[chain[src[l]]], &masks[l]));
                let out = H::f_x4(&keys, &x);
                for l in 0..4 {
                    if active[l] {
                        nodes[chain[l]] = out[l];
                    }
                }
            } else if n_active == 2 {
                // Both lanes' keys and masks in one 4-lane call.
                let (p, q) = {
                    let mut it = (0..4).filter(|&l| active[l]);
                    (it.next().unwrap(), it.next().unwrap())
                };
                let mut m = [[0u8; 32]; 4];
                for (k, &l) in [p, p, q, q].iter().enumerate() {
                    a.set_chain(chain[l] as u32);
                    a.set_hash(pos[l] as u32);
                    a.set_key_and_mask((k % 2) as u32);
                    m[k] = a.0;
                }
                let r = H::keyed_32_x4(&self.seed, &m);
                nodes[chain[p]] = H::f(&r[0], &xor(&nodes[chain[p]], &r[1]));
                nodes[chain[q]] = H::f(&r[2], &xor(&nodes[chain[q]], &r[3]));
            } else if n_active == 1 {
                let l = active.iter().position(|&x| x).unwrap();
                nodes[chain[l]] = self.step(a, chain[l], pos[l], &nodes[chain[l]]);
            } else {
                break;
            }
            for l in 0..4 {
                if active[l] {
                    pos[l] += 1;
                    if pos[l] == stop[l] {
                        if next < total {
                            let c = order[next] as usize;
                            next += 1;
                            (chain[l], pos[l], stop[l]) = (c, start[c], end[c]);
                        } else {
                            active[l] = false;
                        }
                    }
                }
            }
        }
    }

    /// The WOTS+ secret key of one leaf, derived as in the reference
    /// implementation: `sk_i = PRF_keygen(SK_SEED, PUB_SEED || ADRS)`.
    #[inline(always)]
    fn wots_sk(&self, skgen: &H::Keyed, ots: Adrs, out: &mut [[u8; N]]) {
        let len = out.len();
        let mut a = ots;
        for i in (0..len).step_by(4) {
            let mut b = [[0u8; 32]; 4];
            for (l, bl) in b.iter_mut().enumerate() {
                a.set_chain((i + l).min(len - 1) as u32);
                *bl = a.0;
            }
            let r = H::keyed_n_32_x4(skgen, &self.pub_seed, &b);
            let take = (len - i).min(4);
            out[i..i + take].copy_from_slice(&r[..take]);
        }
    }

    #[inline(always)]
    fn ots_adrs(layer: u32, tree: u64, leaf: u32) -> Adrs {
        let mut a = Adrs::new(layer, tree, TYPE_OTS);
        a.set_leaf(leaf);
        a
    }

    /// Computes the WOTS+ signature of `msg` and appends it to `out`.
    pub(crate) fn wots_sign(
        &self,
        skgen: &H::Keyed,
        msg: &[u8; N],
        layer: u32,
        tree: u64,
        leaf: u32,
        out: &mut Vec<u8>,
    ) {
        let ots = Self::ots_adrs(layer, tree, leaf);
        let mut nodes = [[0u8; N]; MAX_LEN];
        let nodes = &mut nodes[..self.len];
        self.wots_sk(skgen, ots, nodes);
        let end = self.chain_lengths(msg);
        self.chains(ots, nodes, &[0u8; MAX_LEN], &end);
        for x in nodes.iter() {
            out.extend_from_slice(x);
        }
    }

    /// Recovers the WOTS+ public key from a signature and compresses it
    /// with the L-tree, giving the leaf node.
    pub(crate) fn leaf_from_sig(
        &self,
        sig: &[u8],
        msg: &[u8; N],
        layer: u32,
        tree: u64,
        leaf: u32,
    ) -> [u8; N] {
        let ots = Self::ots_adrs(layer, tree, leaf);
        let mut nodes = [[0u8; N]; MAX_LEN];
        let nodes = &mut nodes[..self.len];
        for (x, s) in nodes.iter_mut().zip(sig.chunks_exact(N)) {
            x.copy_from_slice(s);
        }
        let start = self.chain_lengths(msg);
        self.chains(ots, nodes, &start, &[W1; MAX_LEN]);
        self.ltree(nodes, layer, tree, leaf)
    }

    /// Computes leaf `leaf` of tree `(layer, tree)`: the L-tree root of the
    /// WOTS+ public key.
    pub(crate) fn leaf(&self, skgen: &H::Keyed, layer: u32, tree: u64, leaf: u32) -> [u8; N] {
        let ots = Self::ots_adrs(layer, tree, leaf);
        let mut nodes = [[0u8; N]; MAX_LEN];
        let nodes = &mut nodes[..self.len];
        self.wots_sk(skgen, ots, nodes);
        self.chains(ots, nodes, &[0u8; MAX_LEN], &[W1; MAX_LEN]);
        self.ltree(nodes, layer, tree, leaf)
    }

    /// `RAND_HASH` (RFC 8391, Algorithm 7).
    #[inline(always)]
    fn rand_hash(&self, mut adrs: Adrs, l: &[u8; N], r: &[u8; N]) -> [u8; N] {
        let mut m = [[0u8; 32]; 4];
        for (k, mk) in m.iter_mut().take(3).enumerate() {
            adrs.set_key_and_mask(k as u32);
            *mk = adrs.0;
        }
        m[3] = m[2];
        let [key, bm0, bm1, _] = H::keyed_32_x4(&self.seed, &m);
        H::h(&key, &xor(l, &bm0), &xor(r, &bm1))
    }

    /// Four `RAND_HASH` evaluations at tree indices `index[k]`, other
    /// address fields from `adrs`.
    #[inline(always)]
    fn rand_hash_x4(
        &self,
        mut adrs: Adrs,
        index: [u32; 4],
        l: &[[u8; N]; 4],
        r: &[[u8; N]; 4],
    ) -> [[u8; N]; 4] {
        let mut m = [[[0u8; 32]; 4]; 3];
        for k in 0..4 {
            adrs.set_index(index[k]);
            for (km, mk) in m.iter_mut().enumerate() {
                adrs.set_key_and_mask(km as u32);
                mk[k] = adrs.0;
            }
        }
        let keys = H::keyed_32_x4(&self.seed, &m[0]);
        let bm0 = H::keyed_32_x4(&self.seed, &m[1]);
        let bm1 = H::keyed_32_x4(&self.seed, &m[2]);
        let ls: [[u8; N]; 4] = core::array::from_fn(|k| xor(&l[k], &bm0[k]));
        let rs: [[u8; N]; 4] = core::array::from_fn(|k| xor(&r[k], &bm1[k]));
        H::h_x4(&keys, &ls, &rs)
    }

    /// L-tree compression of a WOTS+ public key (RFC 8391, Algorithm 8),
    /// four node pairs at a time.
    fn ltree(&self, pk: &mut [[u8; N]], layer: u32, tree: u64, leaf: u32) -> [u8; N] {
        let mut adrs = Adrs::new(layer, tree, TYPE_LTREE);
        adrs.set_leaf(leaf);
        let mut l = pk.len();
        let mut height = 0;
        while l > 1 {
            adrs.set_height(height);
            let pairs = l / 2;
            let mut i = 0;
            while pairs - i >= 2 {
                // Inputs are read before outputs are written; outputs land
                // below index 2i, so later inputs are untouched.
                let idx: [usize; 4] = core::array::from_fn(|k| (i + k).min(pairs - 1));
                let ls = idx.map(|j| pk[2 * j]);
                let rs = idx.map(|j| pk[2 * j + 1]);
                let out = self.rand_hash_x4(adrs, idx.map(|j| j as u32), &ls, &rs);
                let take = (pairs - i).min(4);
                pk[i..i + take].copy_from_slice(&out[..take]);
                i += take;
            }
            if i < pairs {
                adrs.set_index(i as u32);
                pk[i] = self.rand_hash(adrs, &pk[2 * i], &pk[2 * i + 1]);
            }
            if l % 2 == 1 {
                pk[l / 2] = pk[l - 1];
            }
            l = l.div_ceil(2);
            height += 1;
        }
        pk[0]
    }

    /// The parent of two nodes at height `height` of tree `(layer, tree)`;
    /// `index` is the parent's index on its level.
    #[inline(always)]
    pub(crate) fn node_hash(
        &self,
        layer: u32,
        tree: u64,
        height: u32,
        index: u32,
        l: &[u8; N],
        r: &[u8; N],
    ) -> [u8; N] {
        let mut adrs = Adrs::new(layer, tree, TYPE_HASH);
        adrs.set_height(height);
        adrs.set_index(index);
        self.rand_hash(adrs, l, r)
    }

    /// Root of tree `(layer, tree)` from a leaf and its authentication path
    /// (RFC 8391, Algorithm 13).
    pub(crate) fn root_from_auth(
        &self,
        leaf_node: [u8; N],
        leaf: u32,
        auth: &[u8],
        layer: u32,
        tree: u64,
    ) -> [u8; N] {
        let mut node = leaf_node;
        for (k, a) in auth.chunks_exact(N).enumerate() {
            let a: &[u8; N] = a.try_into().unwrap();
            let k = k as u32;
            let index = leaf >> (k + 1);
            node = if (leaf >> k) & 1 == 0 {
                self.node_hash(layer, tree, k, index, &node, a)
            } else {
                self.node_hash(layer, tree, k, index, a, &node)
            };
        }
        node
    }
}
