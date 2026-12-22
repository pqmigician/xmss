//! SHAKE128 (`n = 32`) and SHAKE256 (`n = 64`) on the raw Keccak-f[1600] permutation.
//!
//! The fixed-length inputs used by XMSS are multiples of 8 bytes, so they are
//! absorbed a 64-bit lane at a time. `H_msg` takes arbitrary messages and uses
//! the general byte-granular path.

use super::lanes::keccak_x2;
use super::{HashSuite, PAD_F, PAD_H, PAD_HMSG, to_byte};
use std::sync::OnceLock;

type State = [u64; 25];

/// The Keccak-f[1600] implementation picked once for this CPU.
#[inline(always)]
fn permute(st: &mut State) {
    static F: OnceLock<keccak::Fn1600> = OnceLock::new();
    let f = F.get_or_init(|| {
        let mut out: Option<keccak::Fn1600> = None;
        keccak::Keccak::new().with_f1600(|f| out = Some(f));
        out.expect("keccak backend")
    });
    f(st)
}

/// A sponge in the absorbing phase.
#[derive(Clone, Copy)]
pub(crate) struct Sponge<const RATE: usize> {
    st: State,
    pos: usize,
}

impl<const RATE: usize> Sponge<RATE> {
    #[inline(always)]
    fn new() -> Self {
        Sponge {
            st: [0; 25],
            pos: 0,
        }
    }

    /// Absorbs data whose length is a multiple of 8 while `pos` is 8-aligned.
    #[inline(always)]
    fn absorb_words(&mut self, data: &[u8]) {
        debug_assert!(data.len() % 8 == 0 && self.pos % 8 == 0);
        for w in data.chunks_exact(8) {
            self.st[self.pos / 8] ^= u64::from_le_bytes(w.try_into().unwrap());
            self.pos += 8;
            if self.pos == RATE {
                permute(&mut self.st);
                self.pos = 0;
            }
        }
    }

    /// Absorbs arbitrary data.
    fn absorb(&mut self, mut data: &[u8]) {
        while !data.is_empty() {
            if self.pos % 8 == 0 && data.len() >= 8 {
                let words = (data.len() / 8).min((RATE - self.pos) / 8);
                let (head, rest) = data.split_at(words * 8);
                self.absorb_words(head);
                data = rest;
            } else {
                self.st[self.pos / 8] ^= (data[0] as u64) << (8 * (self.pos % 8));
                self.pos += 1;
                data = &data[1..];
                if self.pos == RATE {
                    permute(&mut self.st);
                    self.pos = 0;
                }
            }
        }
    }

    /// Pads, permutes and returns the first `N <= RATE` output bytes.
    #[inline(always)]
    fn finish<const N: usize>(mut self) -> [u8; N] {
        self.st[self.pos / 8] ^= 0x1f << (8 * (self.pos % 8));
        self.st[(RATE - 1) / 8] ^= 0x80 << (8 * ((RATE - 1) % 8));
        permute(&mut self.st);
        let mut out = [0u8; N];
        for (chunk, w) in out.chunks_exact_mut(8).zip(&self.st) {
            chunk.copy_from_slice(&w.to_le_bytes());
        }
        out
    }
}

/// Two sponges at the same position absorbing equal-length inputs in
/// lockstep, permuted together.
struct Pair<const RATE: usize> {
    st: [State; 2],
    pos: usize,
}

impl<const RATE: usize> Pair<RATE> {
    #[inline(always)]
    fn new(a: Sponge<RATE>, b: Sponge<RATE>) -> Self {
        debug_assert_eq!(a.pos, b.pos);
        Pair {
            st: [a.st, b.st],
            pos: a.pos,
        }
    }

    #[inline(always)]
    fn absorb_words(&mut self, a: &[u8], b: &[u8]) {
        debug_assert!(a.len() == b.len() && a.len() % 8 == 0);
        for (wa, wb) in a.chunks_exact(8).zip(b.chunks_exact(8)) {
            self.st[0][self.pos / 8] ^= u64::from_le_bytes(wa.try_into().unwrap());
            self.st[1][self.pos / 8] ^= u64::from_le_bytes(wb.try_into().unwrap());
            self.pos += 8;
            if self.pos == RATE {
                keccak_x2(&mut self.st);
                self.pos = 0;
            }
        }
    }

    #[inline(always)]
    fn finish<const N: usize>(mut self) -> [[u8; N]; 2] {
        for st in &mut self.st {
            st[self.pos / 8] ^= 0x1f << (8 * (self.pos % 8));
            st[(RATE - 1) / 8] ^= 0x80 << (8 * ((RATE - 1) % 8));
        }
        keccak_x2(&mut self.st);
        let mut out = [[0u8; N]; 2];
        for (o, st) in out.iter_mut().zip(&self.st) {
            for (chunk, w) in o.chunks_exact_mut(8).zip(st) {
                chunk.copy_from_slice(&w.to_le_bytes());
            }
        }
        out
    }
}

/// One-shot SHAKE over the concatenation of `parts`.
#[cfg(test)]
pub(crate) fn shake<const RATE: usize, const N: usize>(parts: &[&[u8]]) -> [u8; N] {
    let mut s = Sponge::<RATE>::new();
    for p in parts {
        s.absorb(p);
    }
    s.finish()
}

macro_rules! shake_suite {
    ($name:ident, $n:literal, $rate:literal, $doc:literal) => {
        #[doc = $doc]
        pub(crate) struct $name;

        impl $name {
            #[inline(always)]
            fn prefixed(pad: u8, key: &[u8; $n]) -> Sponge<$rate> {
                let mut s = Sponge::<$rate>::new();
                s.absorb_words(&to_byte::<$n>(pad as u64));
                s.absorb_words(key);
                s
            }
        }

        impl HashSuite<$n> for $name {
            type Keyed = Sponge<$rate>;

            #[inline(always)]
            fn keyed(pad: u8, key: &[u8; $n]) -> Self::Keyed {
                Self::prefixed(pad, key)
            }

            #[inline(always)]
            fn keyed_32(k: &Self::Keyed, m: &[u8; 32]) -> [u8; $n] {
                let mut s = *k;
                s.absorb_words(m);
                s.finish()
            }

            #[inline(always)]
            fn keyed_n_32(k: &Self::Keyed, a: &[u8; $n], b: &[u8; 32]) -> [u8; $n] {
                let mut s = *k;
                s.absorb_words(a);
                s.absorb_words(b);
                s.finish()
            }

            #[inline(always)]
            fn f(key: &[u8; $n], m: &[u8; $n]) -> [u8; $n] {
                let mut s = Self::prefixed(PAD_F, key);
                s.absorb_words(m);
                s.finish()
            }

            #[inline(always)]
            fn h(key: &[u8; $n], l: &[u8; $n], r: &[u8; $n]) -> [u8; $n] {
                let mut s = Self::prefixed(PAD_H, key);
                s.absorb_words(l);
                s.absorb_words(r);
                s.finish()
            }

            #[inline(always)]
            fn keyed_32_x4(k: &Self::Keyed, m: &[[u8; 32]; 4]) -> [[u8; $n]; 4] {
                let run = |i: usize| {
                    let mut p = Pair::new(*k, *k);
                    p.absorb_words(&m[i], &m[i + 1]);
                    p.finish::<$n>()
                };
                let ([a, b], [c, d]) = (run(0), run(2));
                [a, b, c, d]
            }

            #[inline(always)]
            fn keyed_n_32_x4(k: &Self::Keyed, a: &[u8; $n], b: &[[u8; 32]; 4]) -> [[u8; $n]; 4] {
                let run = |i: usize| {
                    let mut p = Pair::new(*k, *k);
                    p.absorb_words(a, a);
                    p.absorb_words(&b[i], &b[i + 1]);
                    p.finish::<$n>()
                };
                let ([w, x], [y, z]) = (run(0), run(2));
                [w, x, y, z]
            }

            #[inline(always)]
            fn f_x4(key: &[[u8; $n]; 4], m: &[[u8; $n]; 4]) -> [[u8; $n]; 4] {
                let run = |i: usize| {
                    let mut p = Pair::new(
                        Self::prefixed(PAD_F, &key[i]),
                        Self::prefixed(PAD_F, &key[i + 1]),
                    );
                    p.absorb_words(&m[i], &m[i + 1]);
                    p.finish::<$n>()
                };
                let ([a, b], [c, d]) = (run(0), run(2));
                [a, b, c, d]
            }

            #[inline(always)]
            fn h_x4(key: &[[u8; $n]; 4], l: &[[u8; $n]; 4], r: &[[u8; $n]; 4]) -> [[u8; $n]; 4] {
                let run = |i: usize| {
                    let mut p = Pair::new(
                        Self::prefixed(PAD_H, &key[i]),
                        Self::prefixed(PAD_H, &key[i + 1]),
                    );
                    p.absorb_words(&l[i], &l[i + 1]);
                    p.absorb_words(&r[i], &r[i + 1]);
                    p.finish::<$n>()
                };
                let ([a, b], [c, d]) = (run(0), run(2));
                [a, b, c, d]
            }

            fn h_msg(r: &[u8; $n], root: &[u8; $n], idx: u64, msg: &[u8]) -> [u8; $n] {
                let mut s = Self::prefixed(PAD_HMSG, r);
                s.absorb_words(root);
                s.absorb_words(&to_byte::<$n>(idx));
                s.absorb(msg);
                s.finish()
            }
        }
    };
}

shake_suite!(
    Shake128Suite,
    32,
    168,
    "SHAKE128 with `n = 32` (256-bit output)."
);
shake_suite!(
    Shake256n32Suite,
    32,
    136,
    "SHAKE256 with `n = 32` (256-bit output; NIST SP 800-208's SHAKE256/256)."
);
shake_suite!(
    Shake256Suite,
    64,
    136,
    "SHAKE256 with `n = 64` (512-bit output)."
);
