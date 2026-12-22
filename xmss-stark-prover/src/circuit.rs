//! An XMSS^MT verification as a batch of Keccak-f\[1600\] permutations plus the linear wiring between them.
//!
//! With SHAKE and `n = 32` (SHAKE128, rate 168; or SP 800-208's SHAKE256/256, rate 136), every keyed hash of
//! a verification is one permutation: `PRF`, `F` and `H` absorb 96 or 128 bytes, below either rate. The
//! padding's final bit sits in lane 20 (SHAKE128) or lane 16 (SHAKE256). Each call is one *row* of the batch. A row's input is
//! public constants (the `toByte(X, 32)` prefix, the padding, and for `PRF` the seed and the address)
//! plus at most three digests of other rows:
//!
//! | row   | lanes 0–3     | lanes 4–7 | lanes 8–11          | lanes 12–15         | rest    |
//! |-------|---------------|-----------|---------------------|---------------------|---------|
//! | `PRF` | `toByte(3)`   | `SEED`    | `ADRS`              | padding             | padding |
//! | `F`   | `toByte(0)`   | `KEY`     | `M ⊕ BM`            | padding             | padding |
//! | `H`   | `toByte(1)`   | `KEY`     | `L ⊕ BM_0`          | `R ⊕ BM_1`          | padding |
//!
//! The digest `D(y)` of row `y` is its output's lanes 0–3. Every digest has exactly one [`Use`]: it is a
//! later row's `KEY`, its `M`/`L` (`A`) or `R` (`B`), one of its bitmasks, or a public value (a tree root).
//! A bitmask is committed in its consumer's spare slots ([`SLOT_BMA`], [`SLOT_BMB`]) next to the input, so
//! `M = lanes 8–11 ⊕ BM` is linear in committed words. Chain starts (the WOTS+ signature) and
//! authentication-path nodes are free private inputs.
//!
//! The statement fixes everything but those private inputs: the message digest (hence every chain's
//! start), the leaf index (hence every address) and every layer's root are public.

use primitives::hash::{STATE_LANES, keccak_f};
use xmss_signer::Params;

/// Rounds between two committed states: the input and the state after 12 rounds.
pub(crate) const DEPTH: usize = 12;
/// WHIR's starting rate, `1/2`: the fastest at this size.
pub(crate) const LOG_INV_RATE: usize = 1;
/// The spare slots that hold a row's bitmasks, after the two committed states (`2 × 25` lanes).
pub(crate) const SLOT_BMA: usize = 50;
pub(crate) const SLOT_BMB: usize = 54;
/// Slots per row: the committed stack is `64 · n` words.
pub(crate) const SLOTS: usize = 64;
/// The committed stack has at least `2^16` words.
pub(crate) const MIN_ROWS: usize = 1 << 10;

const FULL_MASK: u32 = (1 << STATE_LANES) - 1;
/// `F` and `PRF` absorb 96 bytes: the padding is in lane 12 and lane 20.
const MASK_F: u32 = 0b1111 | (FULL_MASK & !((1 << 12) - 1));
/// `H` absorbs 128 bytes: the padding is in lane 16 and lane 20.
const MASK_H: u32 = 0b1111 | (FULL_MASK & !((1 << 16) - 1));
const SHAKE_PAD: u64 = 0x1f;
const SHAKE_END: u64 = 0x80 << 56;

const TYPE_OTS: u32 = 0;
const TYPE_LTREE: u32 = 1;
const TYPE_HASH: u32 = 2;
const W1: u8 = 15;

/// Where a row's digest goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Use {
    Unset,
    /// A public value: a layer's root.
    Public([u64; 4]),
    /// Lanes 4–7 of row `x`.
    Key(u32),
    /// Lanes 8–11 of row `x` plus its first bitmask.
    A(u32),
    /// Lanes 12–15 of row `x` plus its second bitmask.
    B(u32),
    /// Row `x`'s first bitmask.
    BmA(u32),
    /// Row `x`'s second bitmask.
    BmB(u32),
}

/// A row's public part: `consts[l]` is lane `l` of the input wherever bit `l` of `mask` is set.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Row {
    pub consts: [u64; STATE_LANES],
    pub mask: u32,
}

/// The padding rows past the last one: an all-zero input, its digest public.
pub(crate) const PADDING: Row = Row {
    consts: [0; STATE_LANES],
    mask: FULL_MASK,
};

pub(crate) fn padding_digest() -> [u64; 4] {
    let mut s = [0u64; STATE_LANES];
    keccak_f(&mut s);
    [s[0], s[1], s[2], s[3]]
}

/// A row's digest, and its value when the prover builds the circuit.
#[derive(Clone, Copy)]
pub(crate) struct Node {
    row: u32,
    val: Option<[u64; 4]>,
}

/// One 32-byte input of `F` or `H`: another row's digest, or a free private value.
#[derive(Clone, Copy)]
pub(crate) enum In {
    Node(Node),
    Free(Option<[u64; 4]>),
}

impl In {
    fn val(&self) -> Option<[u64; 4]> {
        match self {
            In::Node(n) => n.val,
            In::Free(v) => *v,
        }
    }
}

/// The rows and wiring of one batch. With a witness it also holds every row's input and digest.
pub(crate) struct Circuit {
    pub rows: Vec<Row>,
    pub uses: Vec<Use>,
    witness: bool,
    /// The lane of the sponge's last rate byte, which takes the final padding bit: 20 for SHAKE128 (rate
    /// 168), 16 for SHAKE256 (rate 136). Set per signature.
    end_lane: usize,
    pub inputs: Vec<[u64; STATE_LANES]>,
    pub digests: Vec<[u64; 4]>,
}

fn xor4(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
    std::array::from_fn(|i| a[i] ^ b[i])
}

pub(crate) fn lanes4(bytes: &[u8]) -> [u64; 4] {
    std::array::from_fn(|i| u64::from_le_bytes(bytes[8 * i..8 * i + 8].try_into().unwrap()))
}

pub(crate) fn bytes4(lanes: [u64; 4]) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (chunk, lane) in out.chunks_exact_mut(8).zip(lanes) {
        chunk.copy_from_slice(&lane.to_le_bytes());
    }
    out
}

impl Circuit {
    pub fn new(witness: bool) -> Self {
        Circuit {
            rows: Vec::new(),
            uses: Vec::new(),
            witness,
            end_lane: 20,
            inputs: Vec::new(),
            digests: Vec::new(),
        }
    }

    fn push(&mut self, row: Row, input: Option<[u64; STATE_LANES]>) -> Node {
        let index = self.rows.len() as u32;
        self.rows.push(row);
        self.uses.push(Use::Unset);
        let val = if self.witness {
            let input = input.expect("the prover knows every input");
            let mut s = input;
            keccak_f(&mut s);
            let d = [s[0], s[1], s[2], s[3]];
            self.inputs.push(input);
            self.digests.push(d);
            Some(d)
        } else {
            None
        };
        Node { row: index, val }
    }

    fn set_use(&mut self, node: Node, u: Use) {
        let slot = &mut self.uses[node.row as usize];
        assert_eq!(*slot, Use::Unset, "a digest has one use");
        *slot = u;
    }

    fn next(&self) -> u32 {
        self.rows.len() as u32
    }

    /// `PRF(SEED, ADRS)`: every lane public.
    fn prf(&mut self, seed: [u64; 4], adrs: &Adrs) -> Node {
        let mut consts = [0u64; STATE_LANES];
        consts[3] = 3 << 56;
        consts[4..8].copy_from_slice(&seed);
        consts[8..12].copy_from_slice(&lanes4(&adrs.0));
        consts[12] = SHAKE_PAD;
        consts[self.end_lane] ^= SHAKE_END;
        let input = self.witness.then_some(consts);
        self.push(
            Row {
                consts,
                mask: FULL_MASK,
            },
            input,
        )
    }

    /// `F(KEY, M ⊕ BM)`.
    fn f(&mut self, key: Node, bm: Node, m: In) -> Node {
        let x = self.next();
        let mut consts = [0u64; STATE_LANES];
        consts[12] = SHAKE_PAD;
        consts[self.end_lane] ^= SHAKE_END;
        let input = self.witness.then(|| {
            let mut s = consts;
            s[4..8].copy_from_slice(&key.val.unwrap());
            s[8..12].copy_from_slice(&xor4(m.val().unwrap(), bm.val.unwrap()));
            s
        });
        let out = self.push(
            Row {
                consts,
                mask: MASK_F,
            },
            input,
        );
        self.set_use(key, Use::Key(x));
        self.set_use(bm, Use::BmA(x));
        if let In::Node(n) = m {
            self.set_use(n, Use::A(x));
        }
        out
    }

    /// `H(KEY, (L ⊕ BM_0) ‖ (R ⊕ BM_1))`.
    fn h(&mut self, key: Node, bm0: Node, bm1: Node, l: In, r: In) -> Node {
        let x = self.next();
        let mut consts = [0u64; STATE_LANES];
        consts[3] = 1 << 56;
        consts[16] = SHAKE_PAD;
        consts[self.end_lane] ^= SHAKE_END;
        let input = self.witness.then(|| {
            let mut s = consts;
            s[4..8].copy_from_slice(&key.val.unwrap());
            s[8..12].copy_from_slice(&xor4(l.val().unwrap(), bm0.val.unwrap()));
            s[12..16].copy_from_slice(&xor4(r.val().unwrap(), bm1.val.unwrap()));
            s
        });
        let out = self.push(
            Row {
                consts,
                mask: MASK_H,
            },
            input,
        );
        self.set_use(key, Use::Key(x));
        self.set_use(bm0, Use::BmA(x));
        self.set_use(bm1, Use::BmB(x));
        if let In::Node(n) = l {
            self.set_use(n, Use::A(x));
        }
        if let In::Node(n) = r {
            self.set_use(n, Use::B(x));
        }
        out
    }

    /// `RAND_HASH(L, R, SEED, ADRS)` (RFC 8391, Algorithm 7): three `PRF`s and one `H`.
    fn rand_hash(&mut self, seed: [u64; 4], mut adrs: Adrs, l: In, r: In) -> Node {
        adrs.set_key_and_mask(0);
        let key = self.prf(seed, &adrs);
        adrs.set_key_and_mask(1);
        let bm0 = self.prf(seed, &adrs);
        adrs.set_key_and_mask(2);
        let bm1 = self.prf(seed, &adrs);
        self.h(key, bm0, bm1, l, r)
    }

    /// Drops every row from `rows` on. A signature's rows are contiguous and its digests are used only within
    /// them, so truncating to the length before [`add_signature`] removes that signature exactly.
    pub fn truncate(&mut self, rows: usize) {
        self.rows.truncate(rows);
        self.uses.truncate(rows);
        self.inputs.truncate(rows);
        self.digests.truncate(rows);
    }

    /// The circuit is complete: every digest has its use.
    pub fn check_complete(&self) {
        assert!(
            self.uses.iter().all(|u| *u != Use::Unset),
            "every digest has a use"
        );
    }
}

/// A hash address (RFC 8391, Section 2.5), serialized.
#[derive(Clone, Copy)]
struct Adrs([u8; 32]);

impl Adrs {
    fn new(layer: u32, tree: u64, typ: u32) -> Self {
        let mut a = Adrs([0; 32]);
        a.set(0, layer);
        a.set(1, (tree >> 32) as u32);
        a.set(2, tree as u32);
        a.set(3, typ);
        a
    }
    fn set(&mut self, word: usize, v: u32) {
        self.0[4 * word..4 * word + 4].copy_from_slice(&v.to_be_bytes());
    }
    fn set_leaf(&mut self, v: u32) {
        self.set(4, v)
    }
    fn set_chain(&mut self, v: u32) {
        self.set(5, v)
    }
    fn set_hash(&mut self, v: u32) {
        self.set(6, v)
    }
    fn set_height(&mut self, v: u32) {
        self.set(5, v)
    }
    fn set_index(&mut self, v: u32) {
        self.set(6, v)
    }
    fn set_key_and_mask(&mut self, v: u32) {
        self.set(7, v)
    }
}

/// The start of every WOTS+ chain for a 32-byte message: its base-16 digits, then the checksum's three.
fn chain_starts(msg: &[u8; 32]) -> [u8; 67] {
    let mut d = [0u8; 67];
    let mut csum: u32 = 0;
    for (i, b) in msg.iter().enumerate() {
        d[2 * i] = b >> 4;
        d[2 * i + 1] = b & 15;
        csum += (W1 - (b >> 4)) as u32 + (W1 - (b & 15)) as u32;
    }
    d[64] = ((csum >> 8) & 15) as u8;
    d[65] = ((csum >> 4) & 15) as u8;
    d[66] = (csum & 15) as u8;
    d
}

/// One signature's part of the circuit.
pub(crate) struct SigTrace<'a> {
    pub params: Params,
    pub pub_seed: [u8; 32],
    pub index: u64,
    /// `H_msg(R, root, idx, M)`: layer 0's message.
    pub digest: [u8; 32],
    /// The roots of layers `0 .. d - 1` (public), then the public key's root. The prover passes only the
    /// public key's root: it publishes the roots it computes.
    pub roots: Vec<[u8; 32]>,
    /// The signature after the index and `R`: every layer's WOTS+ signature and authentication path.
    pub sig: Option<&'a [u8]>,
}

/// Add one signature's verification to `c`. Returns every layer's root: the computed ones for the prover,
/// or `None` if the signature does not verify.
pub(crate) fn add_signature(c: &mut Circuit, t: &SigTrace) -> Option<Vec<[u8; 32]>> {
    const N: usize = 32;
    let p = t.params;
    let len = p.wots_len();
    let hp = p.tree_height();
    let d = p.layers() as usize;
    let seed = lanes4(&t.pub_seed);
    c.end_lane = crate::shake::rate(p) / 8 - 1;
    let free = |offset: usize| In::Free(t.sig.map(|s| lanes4(&s[offset..offset + N])));
    let mut roots = Vec::with_capacity(d);
    let mut i = t.index;
    let mut msg = t.digest;
    for layer in 0..d {
        let leaf = (i & ((1u64 << hp) - 1)) as u32;
        let tree = i >> hp;
        let layer32 = layer as u32;
        let base = layer * (len + hp as usize) * N;
        let starts = chain_starts(&msg);

        // WOTS+ chains, from the signature to the public key.
        let mut nodes: Vec<In> = Vec::with_capacity(len);
        for (chain, &start) in starts.iter().enumerate().take(len) {
            let mut cur = free(base + chain * N);
            for step in start..W1 {
                let mut a = Adrs::new(layer32, tree, TYPE_OTS);
                a.set_leaf(leaf);
                a.set_chain(chain as u32);
                a.set_hash(step as u32);
                a.set_key_and_mask(0);
                let key = c.prf(seed, &a);
                a.set_key_and_mask(1);
                let bm = c.prf(seed, &a);
                cur = In::Node(c.f(key, bm, cur));
            }
            nodes.push(cur);
        }

        // L-tree (RFC 8391, Algorithm 8).
        let mut a = Adrs::new(layer32, tree, TYPE_LTREE);
        a.set_leaf(leaf);
        let mut l = len;
        let mut height = 0;
        while l > 1 {
            a.set_height(height);
            for k in 0..l / 2 {
                a.set_index(k as u32);
                nodes[k] = In::Node(c.rand_hash(seed, a, nodes[2 * k], nodes[2 * k + 1]));
            }
            if l % 2 == 1 {
                nodes[l / 2] = nodes[l - 1];
            }
            l = l.div_ceil(2);
            height += 1;
        }

        // Authentication path (RFC 8391, Algorithm 13).
        let mut node = nodes[0];
        for k in 0..hp {
            let auth = free(base + (len + k as usize) * N);
            let mut a = Adrs::new(layer32, tree, TYPE_HASH);
            a.set_height(k);
            a.set_index(leaf >> (k + 1));
            node = In::Node(if (leaf >> k) & 1 == 0 {
                c.rand_hash(seed, a, node, auth)
            } else {
                c.rand_hash(seed, a, auth, node)
            });
        }
        let In::Node(root) = node else {
            unreachable!("every tree has height at least one")
        };

        // The root is public: the next layer's message, or the public key's root.
        let last = layer + 1 == d;
        let value = match (t.sig.is_some(), last) {
            (true, false) => bytes4(root.val.unwrap()),
            (true, true) => {
                let pk_root = *t.roots.last().unwrap();
                if bytes4(root.val.unwrap()) != pk_root {
                    return None;
                }
                pk_root
            }
            (false, _) => t.roots[layer],
        };
        c.set_use(root, Use::Public(lanes4(&value)));
        roots.push(value);
        msg = value;
        i = tree;
    }
    Some(roots)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn masks() {
        assert_eq!(MASK_F.count_ones(), 4 + 13);
        assert_eq!(MASK_H.count_ones(), 4 + 9);
        assert_eq!(MASK_F & (0b1111 << 4), 0);
        assert_eq!(MASK_H & (0xfff << 4), 0);
    }
}
