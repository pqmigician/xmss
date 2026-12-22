//! Fast XMSS and XMSS^MT signatures (RFC 8391).
//!
//! * Every parameter set of RFC 8391 (SHA2-256, SHA2-512, SHAKE128, SHAKE256;
//!   XMSS heights 10/16/20; XMSS^MT 20/2 to 60/12), plus the NIST SP 800-208
//!   SHAKE256/256 sets. See [`params`].
//! * Signing uses precomputed trees: by default each signature costs a WOTS+
//!   signature, plus one leaf computation when the tree is too tall to store
//!   in full. See [`CacheLevel`].
//! * With the `multithread` feature, one [`SigningKey`] can be shared by many
//!   threads ([`SigningKey::sign_shared`]). Each signature gets a distinct
//!   index, and key generation runs in parallel.
//!
//! The key state is kept in memory only: dropping a [`SigningKey`] discards
//! it. Never generate a key twice from the same seed and sign with both.
//!
//! ```
//! use xmss_signer::{SigningKey, params};
//!
//! let (mut sk, pk) = SigningKey::generate(params::XMSS_SHA2_10_256).unwrap();
//! let sig = sk.sign(b"hello").unwrap();
//! assert!(pk.verify(b"hello", &sig).is_ok());
//! ```

#![forbid(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]

mod address;
mod core;
mod engine;
mod hash;
pub mod params;
mod tree;

use crate::engine::{Engine, verify};
use crate::hash::{
    HashSuite, Sha256Suite, Sha512Suite, Shake128Suite, Shake256Suite, Shake256n32Suite,
};
pub use crate::params::{HashFunction, Params, Variant};
use ::core::fmt;

/// Errors returned by this crate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// The seed passed to key generation does not have `3n` bytes.
    InvalidSeedLength {
        /// Expected length.
        expected: usize,
        /// Length passed.
        got: usize,
    },
    /// Every one-time key has been used.
    KeyExhausted,
    /// The signature is malformed or does not verify.
    InvalidSignature,
    /// The public key encoding is malformed.
    InvalidPublicKey,
    /// The OID does not name an RFC 8391 parameter set.
    UnknownOid(u32),
    /// The operating system's random number generator failed.
    Rng,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::InvalidSeedLength { expected, got } => {
                write!(f, "seed must be {expected} bytes, got {got}")
            }
            Error::KeyExhausted => f.write_str("all signatures of this key have been used"),
            Error::InvalidSignature => f.write_str("invalid signature"),
            Error::InvalidPublicKey => f.write_str("invalid public key"),
            Error::UnknownOid(oid) => write!(f, "unknown OID {oid:#010x}"),
            Error::Rng => f.write_str("random number generator failure"),
        }
    }
}

impl std::error::Error for Error {}

/// How much of each tree the signer keeps in memory.
///
/// Every tree of height `h' = h / d` keeps the nodes at heights `>= c`, plus
/// the height-`c` subtree holding the current leaf and the next one being
/// built.
///
/// | `c`        | memory per tree (nodes)       | extra work per signature |
/// |------------|-------------------------------|--------------------------|
/// | 0 (`Full`) | `2^(h'+1)`                    | none                     |
/// | `c > 0`    | `2^(h'-c+1) + 2 * 2^(c+1)`    | one leaf                 |
///
/// One leaf costs about twice a WOTS+ signature. XMSS^MT also builds the next
/// tree on each layer while the current one is in use, which costs one more
/// leaf per signature on the bottom layer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CacheLevel {
    /// `Full` if `h' <= 16`, otherwise [`Balanced`](CacheLevel::Balanced).
    #[default]
    Auto,
    /// Store whole trees: fastest signing, `2^(h'+1) * n` bytes per tree.
    Full,
    /// `c = h' / 2`: memory `O(2^(h'/2))` per tree, one leaf per signature.
    Balanced,
    /// An explicit `c` (clamped to `h'`).
    Level(u32),
}

impl CacheLevel {
    fn resolve(self, tree_height: u32) -> u32 {
        match self {
            CacheLevel::Auto if tree_height <= 16 => 0,
            CacheLevel::Auto | CacheLevel::Balanced => tree_height / 2,
            CacheLevel::Full => 0,
            CacheLevel::Level(c) => c.min(tree_height),
        }
    }
}

enum Inner {
    Sha256(Engine<32, Sha256Suite>),
    Sha512(Engine<64, Sha512Suite>),
    Shake128(Engine<32, Shake128Suite>),
    Shake256(Engine<64, Shake256Suite>),
    Shake256n32(Engine<32, Shake256n32Suite>),
}

macro_rules! dispatch {
    ($inner:expr, $e:ident => $body:expr) => {
        match $inner {
            Inner::Sha256($e) => $body,
            Inner::Sha512($e) => $body,
            Inner::Shake128($e) => $body,
            Inner::Shake256($e) => $body,
            Inner::Shake256n32($e) => $body,
        }
    };
}

/// An XMSS / XMSS^MT secret key with its signing state.
///
/// Without the `multithread` feature this type is `Send` but not `Sync`.
pub struct SigningKey {
    params: Params,
    inner: Inner,
    #[cfg(not(feature = "multithread"))]
    _not_sync: ::core::marker::PhantomData<::core::cell::Cell<()>>,
}

impl fmt::Debug for SigningKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SigningKey")
            .field("params", &self.params)
            .field("next_index", &self.next_index())
            .finish_non_exhaustive()
    }
}

impl SigningKey {
    /// Generates a key pair from operating-system randomness.
    pub fn generate(params: Params) -> Result<(SigningKey, VerifyingKey), Error> {
        Self::generate_with(params, CacheLevel::Auto)
    }

    /// Generates a key pair from operating-system randomness with an explicit cache level.
    pub fn generate_with(
        params: Params,
        cache: CacheLevel,
    ) -> Result<(SigningKey, VerifyingKey), Error> {
        let mut seed = vec![0u8; params.seed_bytes()];
        getrandom::fill(&mut seed).map_err(|_| Error::Rng)?;
        let out = Self::from_seed_with(params, &seed, cache);
        seed.iter_mut()
            .for_each(|b| unsafe { ::core::ptr::write_volatile(b, 0) });
        out
    }

    /// Deterministic key generation from `SK_SEED || SK_PRF || PUB_SEED`
    /// (`3n` bytes). Uses the same derivation as the XMSS reference
    /// implementation, so both produce identical keys and signatures.
    pub fn from_seed(params: Params, seed: &[u8]) -> Result<(SigningKey, VerifyingKey), Error> {
        Self::from_seed_with(params, seed, CacheLevel::Auto)
    }

    /// [`from_seed`](Self::from_seed) with an explicit cache level.
    pub fn from_seed_with(
        params: Params,
        seed: &[u8],
        cache: CacheLevel,
    ) -> Result<(SigningKey, VerifyingKey), Error> {
        Self::from_seed_at_index(params, seed, cache, 0)
    }

    /// Rebuilds a key from its seed with the next signature at index
    /// `next_index`.
    ///
    /// This is for recovering a key whose earlier indices are known to be
    /// spent. Signing twice with the same index breaks the scheme's security,
    /// so `next_index` must be past every index ever used with this seed.
    pub fn from_seed_at_index(
        params: Params,
        seed: &[u8],
        cache: CacheLevel,
        next_index: u64,
    ) -> Result<(SigningKey, VerifyingKey), Error> {
        if seed.len() != params.seed_bytes() {
            return Err(Error::InvalidSeedLength {
                expected: params.seed_bytes(),
                got: seed.len(),
            });
        }
        let c = cache.resolve(params.tree_height());
        let inner = match params.hash() {
            HashFunction::Sha2_256 => Inner::Sha256(Engine::new(params, seed, c, next_index)),
            HashFunction::Sha2_512 => Inner::Sha512(Engine::new(params, seed, c, next_index)),
            HashFunction::Shake128 => Inner::Shake128(Engine::new(params, seed, c, next_index)),
            HashFunction::Shake256 => Inner::Shake256(Engine::new(params, seed, c, next_index)),
            HashFunction::Shake256_256 => {
                Inner::Shake256n32(Engine::new(params, seed, c, next_index))
            }
        };
        let sk = SigningKey {
            params,
            inner,
            #[cfg(not(feature = "multithread"))]
            _not_sync: ::core::marker::PhantomData,
        };
        let pk = sk.verifying_key();
        Ok((sk, pk))
    }

    /// The parameter set.
    pub fn params(&self) -> Params {
        self.params
    }

    /// The matching public key.
    pub fn verifying_key(&self) -> VerifyingKey {
        let (root, seed) = dispatch!(&self.inner, e => (e.root().to_vec(), e.pub_seed().to_vec()));
        VerifyingKey {
            params: self.params,
            root,
            seed,
        }
    }

    /// Signs `msg`, consuming one index.
    pub fn sign(&mut self, msg: &[u8]) -> Result<Signature, Error> {
        dispatch!(&self.inner, e => e.sign(msg)).map(Signature)
    }

    /// Signs `msg` through a shared reference. Any number of threads may call
    /// this on the same key at once: each call reserves a distinct index
    /// before it starts, and signatures complete in parallel.
    #[cfg(feature = "multithread")]
    pub fn sign_shared(&self, msg: &[u8]) -> Result<Signature, Error> {
        dispatch!(&self.inner, e => e.sign(msg)).map(Signature)
    }

    /// The index the next signature will use.
    pub fn next_index(&self) -> u64 {
        dispatch!(&self.inner, e => e.next_index())
    }

    /// Signatures left before the key is exhausted.
    pub fn remaining_signatures(&self) -> u64 {
        self.params.max_signatures() - self.next_index()
    }

    /// The cache level `c` in use (0 means whole trees are stored).
    pub fn cache_level(&self) -> u32 {
        dispatch!(&self.inner, e => e.cache_level())
    }

    /// Heap bytes currently held by cached trees and link signatures.
    pub fn cache_bytes(&self) -> usize {
        dispatch!(&self.inner, e => e.cache_bytes())
    }
}

/// An XMSS / XMSS^MT signature.
#[derive(Clone, PartialEq, Eq)]
pub struct Signature(Vec<u8>);

impl Signature {
    /// The encoded signature.
    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }
    /// Converts into the encoded signature.
    pub fn into_bytes(self) -> Vec<u8> {
        self.0
    }
    /// The index of the one-time key that produced this signature.
    pub fn index(&self, params: Params) -> u64 {
        self.0[..params.index_bytes()]
            .iter()
            .fold(0u64, |a, &b| (a << 8) | b as u64)
    }
}

impl AsRef<[u8]> for Signature {
    fn as_ref(&self) -> &[u8] {
        &self.0
    }
}

impl fmt::Debug for Signature {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Signature({} bytes)", self.0.len())
    }
}

/// An XMSS / XMSS^MT public key: `OID || root || SEED`.
#[derive(Clone, PartialEq, Eq)]
pub struct VerifyingKey {
    params: Params,
    root: Vec<u8>,
    seed: Vec<u8>,
}

impl fmt::Debug for VerifyingKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VerifyingKey")
            .field("params", &self.params)
            .finish_non_exhaustive()
    }
}

impl VerifyingKey {
    /// Parses `OID || root || SEED`. The variant is needed because XMSS and
    /// XMSS^MT number their OIDs separately.
    pub fn from_bytes(variant: Variant, bytes: &[u8]) -> Result<Self, Error> {
        let oid = u32::from_be_bytes(
            bytes
                .get(..4)
                .ok_or(Error::InvalidPublicKey)?
                .try_into()
                .unwrap(),
        );
        let params = Params::from_oid(variant, oid).ok_or(Error::UnknownOid(oid))?;
        Self::from_bytes_with_params(params, bytes)
    }

    /// Parses `OID || root || SEED` for a known parameter set. The OID field
    /// must match `params`.
    pub fn from_bytes_with_params(params: Params, bytes: &[u8]) -> Result<Self, Error> {
        let n = params.n();
        if bytes.len() != params.public_key_bytes() || bytes[..4] != params.oid().to_be_bytes() {
            return Err(Error::InvalidPublicKey);
        }
        Ok(VerifyingKey {
            params,
            root: bytes[4..4 + n].to_vec(),
            seed: bytes[4 + n..].to_vec(),
        })
    }

    /// Encodes as `OID || root || SEED`.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.params.public_key_bytes());
        out.extend_from_slice(&self.params.oid().to_be_bytes());
        out.extend_from_slice(&self.root);
        out.extend_from_slice(&self.seed);
        out
    }

    /// The parameter set.
    pub fn params(&self) -> Params {
        self.params
    }

    /// Verifies `sig` on `msg`.
    pub fn verify(&self, msg: &[u8], sig: impl AsRef<[u8]>) -> Result<(), Error> {
        fn run<const N: usize, H: HashSuite<N>>(pk: &VerifyingKey, msg: &[u8], sig: &[u8]) -> bool {
            let root: &[u8; N] = pk.root.as_slice().try_into().unwrap();
            let seed: &[u8; N] = pk.seed.as_slice().try_into().unwrap();
            verify::<N, H>(pk.params, root, seed, msg, sig)
        }
        let sig = sig.as_ref();
        let ok = match self.params.hash() {
            HashFunction::Sha2_256 => run::<32, Sha256Suite>(self, msg, sig),
            HashFunction::Sha2_512 => run::<64, Sha512Suite>(self, msg, sig),
            HashFunction::Shake128 => run::<32, Shake128Suite>(self, msg, sig),
            HashFunction::Shake256 => run::<64, Shake256Suite>(self, msg, sig),
            HashFunction::Shake256_256 => run::<32, Shake256n32Suite>(self, msg, sig),
        };
        if ok {
            Ok(())
        } else {
            Err(Error::InvalidSignature)
        }
    }
}
