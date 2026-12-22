//! RFC 8391 parameter sets (Sections 5.3 and 5.4), and NIST SP 800-208's SHAKE256/256 sets.
//!
//! All sets use the Winternitz parameter `w = 16`. SP 800-208 (Section 5) approves a subset
//! of RFC 8391 (the SHA2_256 sets) and adds sets built on SHAKE256 with 256-bit output
//! ([`SP800_208`]). Its SHA2_192 and SHAKE256_192 sets (`n = 24`) are not supported.

use core::fmt;

/// The hash function family a parameter set is built on (RFC 8391, Section 5.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HashFunction {
    /// SHA2-256, `n = 32`.
    Sha2_256,
    /// SHA2-512, `n = 64`.
    Sha2_512,
    /// SHAKE128 with 256-bit output, `n = 32`.
    Shake128,
    /// SHAKE256 with 512-bit output, `n = 64`.
    Shake256,
    /// SHAKE256 with 256-bit output, `n = 32` (NIST SP 800-208, "SHAKE256/256").
    Shake256_256,
}

impl HashFunction {
    /// Output length `n` in bytes.
    pub const fn n(self) -> usize {
        match self {
            HashFunction::Sha2_256 | HashFunction::Shake128 | HashFunction::Shake256_256 => 32,
            HashFunction::Sha2_512 | HashFunction::Shake256 => 64,
        }
    }
}

/// Whether a parameter set describes single-tree XMSS or multi-tree XMSS^MT.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Variant {
    /// XMSS (RFC 8391, Section 4.1).
    Xmss,
    /// XMSS^MT (RFC 8391, Section 4.2).
    XmssMt,
}

/// An XMSS or XMSS^MT parameter set.
///
/// Use one of the constants in this module (for example [`XMSS_SHA2_10_256`]),
/// [`Params::from_name`], [`Params::from_oid`], or iterate [`ALL`].
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Params {
    name: &'static str,
    oid: u32,
    variant: Variant,
    hash: HashFunction,
    h: u32,
    d: u32,
}

impl fmt::Debug for Params {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name)
    }
}

impl fmt::Display for Params {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name)
    }
}

/// A custom set's name, kept for the life of the process (each distinct name once).
fn intern(name: &str) -> &'static str {
    static NAMES: std::sync::Mutex<Vec<&'static str>> = std::sync::Mutex::new(Vec::new());
    let mut names = NAMES.lock().unwrap();
    if let Some(&n) = names.iter().find(|&&n| n == name) {
        return n;
    }
    let n: &'static str = Box::leak(name.to_owned().into_boxed_str());
    names.push(n);
    n
}

/// Winternitz parameter used by every RFC 8391 parameter set.
pub const WOTS_W: u32 = 16;

impl Params {
    const fn new(
        name: &'static str,
        oid: u32,
        variant: Variant,
        hash: HashFunction,
        h: u32,
        d: u32,
    ) -> Self {
        Params {
            name,
            oid,
            variant,
            hash,
            h,
            d,
        }
    }

    /// A non-standard parameter set with arbitrary heights, mainly for tests.
    ///
    /// The OID is 0, so keys made with it are not interoperable. Returns `None`
    /// unless `1 <= d`, `d` divides `h`, `h <= 60`, and the tree height `h / d`
    /// is between 1 and 30.
    pub const fn custom(hash: HashFunction, h: u32, d: u32) -> Option<Self> {
        if d == 0 || h == 0 || h % d != 0 || h > 60 || h / d > 30 {
            return None;
        }
        let variant = if d == 1 {
            Variant::Xmss
        } else {
            Variant::XmssMt
        };
        Some(Params {
            name: "custom",
            oid: 0,
            variant,
            hash,
            h,
            d,
        })
    }

    /// The RFC name, for example `"XMSSMT-SHA2_20/2_256"`.
    pub const fn name(&self) -> &'static str {
        self.name
    }
    /// The 32-bit OID from the IANA registry (RFC 8391, Section 5.3 / 5.4).
    pub const fn oid(&self) -> u32 {
        self.oid
    }
    /// XMSS or XMSS^MT.
    pub const fn variant(&self) -> Variant {
        self.variant
    }
    /// The hash function family.
    pub const fn hash(&self) -> HashFunction {
        self.hash
    }
    /// Security parameter / hash output length `n` in bytes.
    pub const fn n(&self) -> usize {
        self.hash.n()
    }
    /// Total tree height `h`.
    pub const fn height(&self) -> u32 {
        self.h
    }
    /// Number of layers `d` (1 for XMSS).
    pub const fn layers(&self) -> u32 {
        self.d
    }
    /// Height of each subtree, `h / d`.
    pub const fn tree_height(&self) -> u32 {
        self.h / self.d
    }
    /// `len_1 = ceil(8n / lg(w))`.
    pub const fn wots_len1(&self) -> usize {
        2 * self.n()
    }
    /// `len_2 = floor(log2(len_1 (w - 1)) / lg(w)) + 1`; 3 for every RFC set.
    pub const fn wots_len2(&self) -> usize {
        3
    }
    /// Number of WOTS+ chains, `len = len_1 + len_2`.
    pub const fn wots_len(&self) -> usize {
        self.wots_len1() + self.wots_len2()
    }
    /// Bytes used to encode the signature index: 4 for XMSS, `ceil(h / 8)` for XMSS^MT.
    pub const fn index_bytes(&self) -> usize {
        match self.variant {
            Variant::Xmss => 4,
            Variant::XmssMt => self.h.div_ceil(8) as usize,
        }
    }
    /// Signature length in bytes.
    pub const fn signature_bytes(&self) -> usize {
        self.index_bytes()
            + self.n()
            + self.d as usize * (self.wots_len() + self.tree_height() as usize) * self.n()
    }
    /// Public key length in bytes (`OID || root || SEED`).
    pub const fn public_key_bytes(&self) -> usize {
        4 + 2 * self.n()
    }
    /// Seed length accepted by key generation: `SK_SEED || SK_PRF || PUB_SEED`.
    pub const fn seed_bytes(&self) -> usize {
        3 * self.n()
    }
    /// Total number of signatures a key can produce, `2^h`.
    pub const fn max_signatures(&self) -> u64 {
        1u64 << self.h
    }

    /// Looks up a parameter set by its name, e.g. `"XMSS-SHAKE_16_512"`.
    ///
    /// A name in the RFC's form with heights the RFC does not define, e.g.
    /// `"XMSSMT-SHAKE_32/2_256"`, gives the matching [`Params::custom`] set
    /// (OID 0) under that name.
    pub fn from_name(name: &str) -> Option<Self> {
        if let Some(p) = ALL
            .iter()
            .chain(SP800_208)
            .copied()
            .find(|p| p.name == name)
        {
            return Some(p);
        }
        let (mt, rest) = if let Some(r) = name.strip_prefix("XMSSMT-") {
            (true, r)
        } else {
            (false, name.strip_prefix("XMSS-")?)
        };
        let (family, rest) = rest.split_once('_')?;
        let (heights, bits) = rest.rsplit_once('_')?;
        let hash = match (family, bits) {
            ("SHA2", "256") => HashFunction::Sha2_256,
            ("SHA2", "512") => HashFunction::Sha2_512,
            ("SHAKE", "256") => HashFunction::Shake128,
            ("SHAKE", "512") => HashFunction::Shake256,
            ("SHAKE256", "256") => HashFunction::Shake256_256,
            _ => return None,
        };
        let (h, d) = match (mt, heights.split_once('/')) {
            (true, Some((h, d))) => (h.parse().ok()?, d.parse().ok()?),
            (false, None) => (heights.parse().ok()?, 1),
            _ => return None,
        };
        if mt == (d == 1) {
            return None;
        }
        let mut p = Self::custom(hash, h, d)?;
        p.name = intern(name);
        Some(p)
    }

    /// Looks up an RFC 8391 or SP 800-208 parameter set by variant and OID.
    pub fn from_oid(variant: Variant, oid: u32) -> Option<Self> {
        ALL.iter()
            .chain(SP800_208)
            .copied()
            .find(|p| p.variant == variant && p.oid == oid)
    }
}

macro_rules! param_sets {
    ($(#[$doc:meta])* $all:ident { $( $ident:ident = ($name:literal, $oid:literal, $variant:ident, $hash:ident, $h:literal, $d:literal); )* }) => {
        $(
            #[doc = concat!("`", $name, "`")]
            pub const $ident: Params =
                Params::new($name, $oid, Variant::$variant, HashFunction::$hash, $h, $d);
        )*
        $(#[$doc])*
        pub const $all: &[Params] = &[$($ident),*];
    };
}

param_sets! {
    /// Every parameter set defined in RFC 8391, XMSS first.
    ALL {
    XMSS_SHA2_10_256  = ("XMSS-SHA2_10_256",  0x01, Xmss, Sha2_256, 10, 1);
    XMSS_SHA2_16_256  = ("XMSS-SHA2_16_256",  0x02, Xmss, Sha2_256, 16, 1);
    XMSS_SHA2_20_256  = ("XMSS-SHA2_20_256",  0x03, Xmss, Sha2_256, 20, 1);
    XMSS_SHA2_10_512  = ("XMSS-SHA2_10_512",  0x04, Xmss, Sha2_512, 10, 1);
    XMSS_SHA2_16_512  = ("XMSS-SHA2_16_512",  0x05, Xmss, Sha2_512, 16, 1);
    XMSS_SHA2_20_512  = ("XMSS-SHA2_20_512",  0x06, Xmss, Sha2_512, 20, 1);
    XMSS_SHAKE_10_256 = ("XMSS-SHAKE_10_256", 0x07, Xmss, Shake128, 10, 1);
    XMSS_SHAKE_16_256 = ("XMSS-SHAKE_16_256", 0x08, Xmss, Shake128, 16, 1);
    XMSS_SHAKE_20_256 = ("XMSS-SHAKE_20_256", 0x09, Xmss, Shake128, 20, 1);
    XMSS_SHAKE_10_512 = ("XMSS-SHAKE_10_512", 0x0a, Xmss, Shake256, 10, 1);
    XMSS_SHAKE_16_512 = ("XMSS-SHAKE_16_512", 0x0b, Xmss, Shake256, 16, 1);
    XMSS_SHAKE_20_512 = ("XMSS-SHAKE_20_512", 0x0c, Xmss, Shake256, 20, 1);

    XMSSMT_SHA2_20_2_256   = ("XMSSMT-SHA2_20/2_256",   0x01, XmssMt, Sha2_256, 20, 2);
    XMSSMT_SHA2_20_4_256   = ("XMSSMT-SHA2_20/4_256",   0x02, XmssMt, Sha2_256, 20, 4);
    XMSSMT_SHA2_40_2_256   = ("XMSSMT-SHA2_40/2_256",   0x03, XmssMt, Sha2_256, 40, 2);
    XMSSMT_SHA2_40_4_256   = ("XMSSMT-SHA2_40/4_256",   0x04, XmssMt, Sha2_256, 40, 4);
    XMSSMT_SHA2_40_8_256   = ("XMSSMT-SHA2_40/8_256",   0x05, XmssMt, Sha2_256, 40, 8);
    XMSSMT_SHA2_60_3_256   = ("XMSSMT-SHA2_60/3_256",   0x06, XmssMt, Sha2_256, 60, 3);
    XMSSMT_SHA2_60_6_256   = ("XMSSMT-SHA2_60/6_256",   0x07, XmssMt, Sha2_256, 60, 6);
    XMSSMT_SHA2_60_12_256  = ("XMSSMT-SHA2_60/12_256",  0x08, XmssMt, Sha2_256, 60, 12);
    XMSSMT_SHA2_20_2_512   = ("XMSSMT-SHA2_20/2_512",   0x09, XmssMt, Sha2_512, 20, 2);
    XMSSMT_SHA2_20_4_512   = ("XMSSMT-SHA2_20/4_512",   0x0a, XmssMt, Sha2_512, 20, 4);
    XMSSMT_SHA2_40_2_512   = ("XMSSMT-SHA2_40/2_512",   0x0b, XmssMt, Sha2_512, 40, 2);
    XMSSMT_SHA2_40_4_512   = ("XMSSMT-SHA2_40/4_512",   0x0c, XmssMt, Sha2_512, 40, 4);
    XMSSMT_SHA2_40_8_512   = ("XMSSMT-SHA2_40/8_512",   0x0d, XmssMt, Sha2_512, 40, 8);
    XMSSMT_SHA2_60_3_512   = ("XMSSMT-SHA2_60/3_512",   0x0e, XmssMt, Sha2_512, 60, 3);
    XMSSMT_SHA2_60_6_512   = ("XMSSMT-SHA2_60/6_512",   0x0f, XmssMt, Sha2_512, 60, 6);
    XMSSMT_SHA2_60_12_512  = ("XMSSMT-SHA2_60/12_512",  0x10, XmssMt, Sha2_512, 60, 12);
    XMSSMT_SHAKE_20_2_256  = ("XMSSMT-SHAKE_20/2_256",  0x11, XmssMt, Shake128, 20, 2);
    XMSSMT_SHAKE_20_4_256  = ("XMSSMT-SHAKE_20/4_256",  0x12, XmssMt, Shake128, 20, 4);
    XMSSMT_SHAKE_40_2_256  = ("XMSSMT-SHAKE_40/2_256",  0x13, XmssMt, Shake128, 40, 2);
    XMSSMT_SHAKE_40_4_256  = ("XMSSMT-SHAKE_40/4_256",  0x14, XmssMt, Shake128, 40, 4);
    XMSSMT_SHAKE_40_8_256  = ("XMSSMT-SHAKE_40/8_256",  0x15, XmssMt, Shake128, 40, 8);
    XMSSMT_SHAKE_60_3_256  = ("XMSSMT-SHAKE_60/3_256",  0x16, XmssMt, Shake128, 60, 3);
    XMSSMT_SHAKE_60_6_256  = ("XMSSMT-SHAKE_60/6_256",  0x17, XmssMt, Shake128, 60, 6);
    XMSSMT_SHAKE_60_12_256 = ("XMSSMT-SHAKE_60/12_256", 0x18, XmssMt, Shake128, 60, 12);
    XMSSMT_SHAKE_20_2_512  = ("XMSSMT-SHAKE_20/2_512",  0x19, XmssMt, Shake256, 20, 2);
    XMSSMT_SHAKE_20_4_512  = ("XMSSMT-SHAKE_20/4_512",  0x1a, XmssMt, Shake256, 20, 4);
    XMSSMT_SHAKE_40_2_512  = ("XMSSMT-SHAKE_40/2_512",  0x1b, XmssMt, Shake256, 40, 2);
    XMSSMT_SHAKE_40_4_512  = ("XMSSMT-SHAKE_40/4_512",  0x1c, XmssMt, Shake256, 40, 4);
    XMSSMT_SHAKE_40_8_512  = ("XMSSMT-SHAKE_40/8_512",  0x1d, XmssMt, Shake256, 40, 8);
    XMSSMT_SHAKE_60_3_512  = ("XMSSMT-SHAKE_60/3_512",  0x1e, XmssMt, Shake256, 60, 3);
    XMSSMT_SHAKE_60_6_512  = ("XMSSMT-SHAKE_60/6_512",  0x1f, XmssMt, Shake256, 60, 6);
    XMSSMT_SHAKE_60_12_512 = ("XMSSMT-SHAKE_60/12_512", 0x20, XmssMt, Shake256, 60, 12);
}}

param_sets! {
    /// The parameter sets NIST SP 800-208 adds on SHAKE256 with `n = 32` (Tables 10 and 12), XMSS first.
    /// Together with the RFC's `*_SHA2_*_256` sets, these are the `n = 32` sets SP 800-208 approves.
    SP800_208 {
    XMSS_SHAKE256_10_256 = ("XMSS-SHAKE256_10_256", 0x10, Xmss, Shake256_256, 10, 1);
    XMSS_SHAKE256_16_256 = ("XMSS-SHAKE256_16_256", 0x11, Xmss, Shake256_256, 16, 1);
    XMSS_SHAKE256_20_256 = ("XMSS-SHAKE256_20_256", 0x12, Xmss, Shake256_256, 20, 1);

    XMSSMT_SHAKE256_20_2_256  = ("XMSSMT-SHAKE256_20/2_256",  0x29, XmssMt, Shake256_256, 20, 2);
    XMSSMT_SHAKE256_20_4_256  = ("XMSSMT-SHAKE256_20/4_256",  0x2a, XmssMt, Shake256_256, 20, 4);
    XMSSMT_SHAKE256_40_2_256  = ("XMSSMT-SHAKE256_40/2_256",  0x2b, XmssMt, Shake256_256, 40, 2);
    XMSSMT_SHAKE256_40_4_256  = ("XMSSMT-SHAKE256_40/4_256",  0x2c, XmssMt, Shake256_256, 40, 4);
    XMSSMT_SHAKE256_40_8_256  = ("XMSSMT-SHAKE256_40/8_256",  0x2d, XmssMt, Shake256_256, 40, 8);
    XMSSMT_SHAKE256_60_3_256  = ("XMSSMT-SHAKE256_60/3_256",  0x2e, XmssMt, Shake256_256, 60, 3);
    XMSSMT_SHAKE256_60_6_256  = ("XMSSMT-SHAKE256_60/6_256",  0x2f, XmssMt, Shake256_256, 60, 6);
    XMSSMT_SHAKE256_60_12_256 = ("XMSSMT-SHAKE256_60/12_256", 0x30, XmssMt, Shake256_256, 60, 12);
}}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_is_complete_and_consistent() {
        assert_eq!(
            ALL.iter().filter(|p| p.variant == Variant::Xmss).count(),
            12
        );
        assert_eq!(
            ALL.iter().filter(|p| p.variant == Variant::XmssMt).count(),
            32
        );
        for p in ALL {
            assert_eq!(Params::from_name(p.name), Some(*p));
            assert_eq!(Params::from_oid(p.variant, p.oid), Some(*p));
            assert_eq!(p.h % p.d, 0);
        }
        // RFC 8391 Section 5.3/5.4 signature sizes.
        assert_eq!(XMSS_SHA2_10_256.signature_bytes(), 2500);
        assert_eq!(XMSS_SHA2_10_512.signature_bytes(), 9092);
        assert_eq!(XMSSMT_SHA2_20_2_256.signature_bytes(), 4963);
        assert_eq!(XMSSMT_SHA2_60_12_256.signature_bytes(), 27688);
        assert_eq!(XMSSMT_SHA2_60_12_512.signature_bytes(), 104520);
    }

    #[test]
    fn sp800_208_table() {
        assert_eq!(SP800_208.len(), 11);
        for p in SP800_208 {
            assert_eq!(Params::from_name(p.name), Some(*p));
            assert_eq!(Params::from_oid(p.variant, p.oid), Some(*p));
            assert_eq!(p.hash(), HashFunction::Shake256_256);
            assert_eq!(p.n(), 32);
        }
        // Same sizes as the n = 32 RFC sets.
        assert_eq!(
            XMSSMT_SHAKE256_40_2_256.signature_bytes(),
            XMSSMT_SHAKE_40_2_256.signature_bytes()
        );
        assert_eq!(XMSSMT_SHAKE256_40_2_256.oid(), 0x2b);
        // A custom height on SHAKE256/256.
        let p = Params::from_name("XMSSMT-SHAKE256_32/2_256").unwrap();
        assert_eq!(
            (p.hash(), p.height(), p.oid()),
            (HashFunction::Shake256_256, 32, 0)
        );
    }

    #[test]
    fn custom_names() {
        let p = Params::from_name("XMSSMT-SHAKE_32/2_256").unwrap();
        assert_eq!(
            (p.name(), p.oid(), p.hash(), p.height(), p.layers()),
            ("XMSSMT-SHAKE_32/2_256", 0, HashFunction::Shake128, 32, 2)
        );
        assert_eq!(p.tree_height(), 16);
        assert_eq!(p.max_signatures(), 1 << 32);
        let q = Params::from_name("XMSS-SHA2_12_512").unwrap();
        assert_eq!(
            (q.variant(), q.hash(), q.height(), q.layers()),
            (Variant::Xmss, HashFunction::Sha2_512, 12, 1)
        );
        // The same name twice is one interned string.
        assert!(core::ptr::eq(
            p.name(),
            Params::from_name("XMSSMT-SHAKE_32/2_256").unwrap().name()
        ));
        for bad in [
            "XMSSMT-SHAKE_32_256",
            "XMSS-SHAKE_32/2_256",
            "XMSSMT-SHAKE_33/2_256",
            "XMSSMT-SHA3_32/2_256",
            "XMSSMT-SHAKE_32/2_192",
            "XMSSMT-SHAKE_64/2_256",
            "XMSSMT-SHAKE_32/1_256",
        ] {
            assert_eq!(Params::from_name(bad), None, "{bad}");
        }
    }
}
