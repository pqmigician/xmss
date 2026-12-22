//! Hash function addresses (RFC 8391, Section 2.5), kept in serialized
//! big-endian form so they can be fed to the PRF without conversion.

pub(crate) const TYPE_OTS: u32 = 0;
pub(crate) const TYPE_LTREE: u32 = 1;
pub(crate) const TYPE_HASH: u32 = 2;

#[derive(Clone, Copy)]
pub(crate) struct Adrs(pub(crate) [u8; 32]);

impl Adrs {
    /// A fresh address: layer, tree and type set, every other word zero.
    #[inline(always)]
    pub(crate) fn new(layer: u32, tree: u64, typ: u32) -> Self {
        let mut a = Adrs([0u8; 32]);
        a.set(0, layer);
        a.set(1, (tree >> 32) as u32);
        a.set(2, tree as u32);
        a.set(3, typ);
        a
    }

    #[inline(always)]
    fn set(&mut self, word: usize, v: u32) {
        self.0[4 * word..4 * word + 4].copy_from_slice(&v.to_be_bytes());
    }

    /// OTS address: OTS index. L-tree address: L-tree index.
    #[inline(always)]
    pub(crate) fn set_leaf(&mut self, v: u32) {
        self.set(4, v)
    }
    /// OTS address: chain index.
    #[inline(always)]
    pub(crate) fn set_chain(&mut self, v: u32) {
        self.set(5, v)
    }
    /// OTS address: hash (step) index.
    #[inline(always)]
    pub(crate) fn set_hash(&mut self, v: u32) {
        self.set(6, v)
    }
    /// L-tree and hash tree addresses: tree height.
    #[inline(always)]
    pub(crate) fn set_height(&mut self, v: u32) {
        self.set(5, v)
    }
    /// L-tree and hash tree addresses: tree index.
    #[inline(always)]
    pub(crate) fn set_index(&mut self, v: u32) {
        self.set(6, v)
    }
    /// Every address type: keyAndMask.
    #[inline(always)]
    pub(crate) fn set_key_and_mask(&mut self, v: u32) {
        self.set(7, v)
    }
}
