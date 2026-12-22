//! The tweakable hash functions of RFC 8391, Section 5.1.
//!
//! Every function hashes `toByte(X, n) || KEY || M` for a domain separator
//! `X`. The prefix `toByte(X, n) || KEY` is exactly one SHA-2 block (and fits
//! in the first SHAKE block), so when the key is fixed — `PRF(PUB_SEED, ADRS)`
//! in every chain step, `PRF_keygen(SK_SEED, ·)`, `PRF(SK_PRF, ·)` — the state
//! after the prefix is computed once and reused. That is the [`Keyed`]
//! precomputation below.
//!
//! [`Keyed`]: HashSuite::Keyed

pub(crate) mod lanes;
pub(crate) mod sha2_impl;
pub(crate) mod shake_impl;

pub(crate) use sha2_impl::{Sha256Suite, Sha512Suite};
pub(crate) use shake_impl::{Shake128Suite, Shake256Suite, Shake256n32Suite};

/// Domain separator for `F`.
pub(crate) const PAD_F: u8 = 0;
/// Domain separator for `H`.
pub(crate) const PAD_H: u8 = 1;
/// Domain separator for `H_msg`.
pub(crate) const PAD_HMSG: u8 = 2;
/// Domain separator for `PRF`.
pub(crate) const PAD_PRF: u8 = 3;
/// Domain separator for `PRF_keygen` (secret WOTS+ key derivation).
pub(crate) const PAD_PRF_KEYGEN: u8 = 4;

/// One hash family instantiated for output length `N`.
pub(crate) trait HashSuite<const N: usize>: Send + Sync + 'static {
    /// The hash state after absorbing `toByte(X, N) || KEY`.
    type Keyed: Copy + Send + Sync;

    /// Absorbs `toByte(pad, N) || key`.
    fn keyed(pad: u8, key: &[u8; N]) -> Self::Keyed;

    /// Finishes a keyed hash over a 32-byte input: `PRF(KEY, M)`.
    fn keyed_32(k: &Self::Keyed, m: &[u8; 32]) -> [u8; N];

    /// Finishes a keyed hash over `a || b`: `PRF_keygen(SK_SEED, PUB_SEED || ADRS)`.
    fn keyed_n_32(k: &Self::Keyed, a: &[u8; N], b: &[u8; 32]) -> [u8; N];

    /// `F(KEY, M) = HASH(toByte(0, N) || KEY || M)`.
    fn f(key: &[u8; N], m: &[u8; N]) -> [u8; N];

    /// `H(KEY, L || R) = HASH(toByte(1, N) || KEY || L || R)`.
    fn h(key: &[u8; N], l: &[u8; N], r: &[u8; N]) -> [u8; N];

    /// `H_msg(R || root || toByte(idx, N), M)`.
    fn h_msg(r: &[u8; N], root: &[u8; N], idx: u64, msg: &[u8]) -> [u8; N];

    // Four independent evaluations at once. Backends interleave them (see
    // `lanes`); these defaults just loop.

    /// Four `keyed_32` evaluations with the same key.
    #[inline(always)]
    fn keyed_32_x4(k: &Self::Keyed, m: &[[u8; 32]; 4]) -> [[u8; N]; 4] {
        core::array::from_fn(|l| Self::keyed_32(k, &m[l]))
    }
    /// Four `keyed_n_32` evaluations with the same key and first input.
    #[inline(always)]
    fn keyed_n_32_x4(k: &Self::Keyed, a: &[u8; N], b: &[[u8; 32]; 4]) -> [[u8; N]; 4] {
        core::array::from_fn(|l| Self::keyed_n_32(k, a, &b[l]))
    }
    /// Four `F` evaluations.
    #[inline(always)]
    fn f_x4(key: &[[u8; N]; 4], m: &[[u8; N]; 4]) -> [[u8; N]; 4] {
        core::array::from_fn(|l| Self::f(&key[l], &m[l]))
    }
    /// Four `H` evaluations.
    #[inline(always)]
    fn h_x4(key: &[[u8; N]; 4], l: &[[u8; N]; 4], r: &[[u8; N]; 4]) -> [[u8; N]; 4] {
        core::array::from_fn(|i| Self::h(&key[i], &l[i], &r[i]))
    }
}

/// `toByte(x, N)` for a 64-bit value.
#[inline(always)]
pub(crate) fn to_byte<const N: usize>(x: u64) -> [u8; N] {
    let mut out = [0u8; N];
    out[N - 8..].copy_from_slice(&x.to_be_bytes());
    out
}

#[inline(always)]
pub(crate) fn xor<const N: usize>(a: &[u8; N], b: &[u8; N]) -> [u8; N] {
    let mut out = [0u8; N];
    for i in 0..N {
        out[i] = a[i] ^ b[i];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Plain, unoptimized reference evaluation of every function, for
    /// checking the precomputed fast paths.
    fn naive<const N: usize>(
        hash: fn(&[u8]) -> [u8; N],
        pad: u8,
        key: &[u8; N],
        m: &[u8],
    ) -> [u8; N] {
        let mut buf = to_byte::<N>(pad as u64).to_vec();
        buf.extend_from_slice(key);
        buf.extend_from_slice(m);
        hash(&buf)
    }

    fn sha256(m: &[u8]) -> [u8; 32] {
        use sha2::Digest;
        sha2::Sha256::digest(m).into()
    }
    fn sha512(m: &[u8]) -> [u8; 64] {
        use sha2::Digest;
        sha2::Sha512::digest(m).into()
    }
    fn shake128(m: &[u8]) -> [u8; 32] {
        shake_impl::shake::<168, 32>(&[m])
    }
    fn shake256(m: &[u8]) -> [u8; 64] {
        shake_impl::shake::<136, 64>(&[m])
    }
    fn shake256_32(m: &[u8]) -> [u8; 32] {
        shake_impl::shake::<136, 32>(&[m])
    }

    fn check<const N: usize, H: HashSuite<N>>(hash: fn(&[u8]) -> [u8; N]) {
        let key: [u8; N] = core::array::from_fn(|i| (i * 7 + 1) as u8);
        let a: [u8; N] = core::array::from_fn(|i| (i * 13 + 5) as u8);
        let b: [u8; N] = core::array::from_fn(|i| (i * 3 + 11) as u8);
        let m32: [u8; 32] = core::array::from_fn(|i| (i * 31 + 2) as u8);
        let m32b: [u8; 32] = core::array::from_fn(|i| (i * 17 + 9) as u8);

        assert_eq!(
            H::keyed_32(&H::keyed(PAD_PRF, &key), &m32),
            naive(hash, PAD_PRF, &key, &m32)
        );
        // Multi-lane versions against the single-lane ones.
        let ms: [[u8; 32]; 4] = [m32, m32b, [7; 32], [0xa5; 32]];
        let keys: [[u8; N]; 4] = [key, a, b, [9; N]];
        let ls: [[u8; N]; 4] = [a, b, key, [3; N]];
        let k = H::keyed(PAD_PRF, &key);
        let kg = H::keyed(PAD_PRF_KEYGEN, &key);
        let (x, y, f4, h4) = (
            H::keyed_32_x4(&k, &ms),
            H::keyed_n_32_x4(&kg, &a, &ms),
            H::f_x4(&keys, &ls),
            H::h_x4(&keys, &ls, &keys),
        );
        for l in 0..4 {
            assert_eq!(x[l], H::keyed_32(&k, &ms[l]));
            assert_eq!(y[l], H::keyed_n_32(&kg, &a, &ms[l]));
            assert_eq!(f4[l], H::f(&keys[l], &ls[l]));
            assert_eq!(h4[l], H::h(&keys[l], &ls[l], &keys[l]));
        }
        let mut ab = a.to_vec();
        ab.extend_from_slice(&m32);
        assert_eq!(
            H::keyed_n_32(&H::keyed(PAD_PRF_KEYGEN, &key), &a, &m32),
            naive(hash, PAD_PRF_KEYGEN, &key, &ab)
        );
        assert_eq!(H::f(&key, &a), naive(hash, PAD_F, &key, &a));
        let mut lr = a.to_vec();
        lr.extend_from_slice(&b);
        assert_eq!(H::h(&key, &a, &b), naive(hash, PAD_H, &key, &lr));
        for len in [
            0usize, 1, 7, 8, 55, 64, 100, 135, 136, 167, 168, 169, 300, 1000,
        ] {
            let msg: Vec<u8> = (0..len).map(|i| (i * 5 + 3) as u8).collect();
            let idx = 0x0123_4567_89ab_cdefu64;
            let mut buf = key.to_vec();
            buf.extend_from_slice(&a);
            buf.extend_from_slice(&to_byte::<N>(idx));
            buf.extend_from_slice(&msg);
            let expect = naive(hash, PAD_HMSG, &key, &buf[N..]);
            assert_eq!(H::h_msg(&key, &a, idx, &msg), expect, "len {len}");
        }
    }

    #[test]
    fn sha256_suite() {
        check::<32, Sha256Suite>(sha256);
    }
    #[test]
    fn sha512_suite() {
        check::<64, Sha512Suite>(sha512);
    }
    #[test]
    fn shake128_suite() {
        check::<32, Shake128Suite>(shake128);
    }
    #[test]
    fn shake256_suite() {
        check::<64, Shake256Suite>(shake256);
    }
    #[test]
    fn shake256_n32_suite() {
        check::<32, Shake256n32Suite>(shake256_32);
        // SHAKE256/256 is SHAKE256's output truncated: the first 32 bytes of the 64.
        assert_eq!(shake256_32(b"abc"), shake256(b"abc")[..32]);
    }

    #[test]
    fn shake_known_answers() {
        // FIPS 202 examples: SHAKE128("") and SHAKE256("").
        assert_eq!(
            hex::encode(shake128(b"")),
            "7f9c2ba4e88f827d616045507605853ed73b8093f6efbc88eb1a6eacfa66ef26"
        );
        assert_eq!(
            hex::encode(shake256(b"")),
            "46b9dd2b0ba88d13233b3feb743eeb243fcd52ea62b81b82b50c27646ed5762f\
             d75dc4ddd8c0f200cb05019d67b592f6fc821c49479ab48640292eacb3b7c4be"
        );
    }
}
