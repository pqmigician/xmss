//! SHA2-256 (`n = 32`) and SHA2-512 (`n = 64`) at the compression-function level.
//!
//! Inputs have fixed lengths, so the padding blocks are laid out by hand and
//! fed straight to the (hardware-accelerated when available) compression
//! function. `Keyed` is the chaining value after the first block.

use super::lanes::{sha256_x4, sha512_x4};
use super::{HashSuite, PAD_F, PAD_H, PAD_HMSG, to_byte};
use sha2::block_api::{compress256, compress512};

const IV256: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

const IV512: [u64; 8] = [
    0x6a09e667f3bcc908,
    0xbb67ae8584caa73b,
    0x3c6ef372fe94f82b,
    0xa54ff53a5f1d36f1,
    0x510e527fade682d1,
    0x9b05688c2b3e6c1f,
    0x1f83d9abfb41bd6b,
    0x5be0cd19137e2179,
];

/// SHA2-256 with `n = 32`.
pub(crate) struct Sha256Suite;

#[inline(always)]
fn out256(st: &[u32; 8]) -> [u8; 32] {
    let mut o = [0u8; 32];
    for (chunk, w) in o.chunks_exact_mut(4).zip(st) {
        chunk.copy_from_slice(&w.to_be_bytes());
    }
    o
}

/// The first block: `toByte(pad, 32) || key`.
#[inline(always)]
fn prefix256(pad: u8, key: &[u8; 32]) -> [u8; 64] {
    let mut b = [0u8; 64];
    b[31] = pad;
    b[32..].copy_from_slice(key);
    b
}

/// Final block for a 96-byte message whose last 32 bytes are `m`.
#[inline(always)]
fn tail256_32(m: &[u8; 32]) -> [u8; 64] {
    let mut b = [0u8; 64];
    b[..32].copy_from_slice(m);
    b[32] = 0x80;
    b[56..].copy_from_slice(&(96u64 * 8).to_be_bytes());
    b
}

/// Padding-only block for a 128-byte message.
const PAD256_128: [u8; 64] = {
    let mut b = [0u8; 64];
    b[0] = 0x80;
    let len = (128u64 * 8).to_be_bytes();
    let mut i = 0;
    while i < 8 {
        b[56 + i] = len[i];
        i += 1;
    }
    b
};

impl HashSuite<32> for Sha256Suite {
    type Keyed = [u32; 8];

    #[inline(always)]
    fn keyed(pad: u8, key: &[u8; 32]) -> Self::Keyed {
        let mut st = IV256;
        compress256(&mut st, &[prefix256(pad, key)]);
        st
    }

    #[inline(always)]
    fn keyed_32(k: &Self::Keyed, m: &[u8; 32]) -> [u8; 32] {
        let mut st = *k;
        compress256(&mut st, &[tail256_32(m)]);
        out256(&st)
    }

    #[inline(always)]
    fn keyed_n_32(k: &Self::Keyed, a: &[u8; 32], b: &[u8; 32]) -> [u8; 32] {
        let mut blk = [0u8; 64];
        blk[..32].copy_from_slice(a);
        blk[32..].copy_from_slice(b);
        let mut st = *k;
        compress256(&mut st, &[blk, PAD256_128]);
        out256(&st)
    }

    #[inline(always)]
    fn f(key: &[u8; 32], m: &[u8; 32]) -> [u8; 32] {
        let mut st = IV256;
        compress256(&mut st, &[prefix256(PAD_F, key), tail256_32(m)]);
        out256(&st)
    }

    #[inline(always)]
    fn h(key: &[u8; 32], l: &[u8; 32], r: &[u8; 32]) -> [u8; 32] {
        let mut blk = [0u8; 64];
        blk[..32].copy_from_slice(l);
        blk[32..].copy_from_slice(r);
        let mut st = IV256;
        compress256(&mut st, &[prefix256(PAD_H, key), blk, PAD256_128]);
        out256(&st)
    }

    #[inline(always)]
    fn keyed_32_x4(k: &Self::Keyed, m: &[[u8; 32]; 4]) -> [[u8; 32]; 4] {
        let mut st = [*k; 4];
        sha256_x4::<1>(
            &mut st,
            &[
                [tail256_32(&m[0])],
                [tail256_32(&m[1])],
                [tail256_32(&m[2])],
                [tail256_32(&m[3])],
            ],
        );
        [
            out256(&st[0]),
            out256(&st[1]),
            out256(&st[2]),
            out256(&st[3]),
        ]
    }

    #[inline(always)]
    fn keyed_n_32_x4(k: &Self::Keyed, a: &[u8; 32], b: &[[u8; 32]; 4]) -> [[u8; 32]; 4] {
        let blk = |b: &[u8; 32]| {
            let mut blk = [0u8; 64];
            blk[..32].copy_from_slice(a);
            blk[32..].copy_from_slice(b);
            [blk, PAD256_128]
        };
        let mut st = [*k; 4];
        sha256_x4::<2>(&mut st, &[blk(&b[0]), blk(&b[1]), blk(&b[2]), blk(&b[3])]);
        [
            out256(&st[0]),
            out256(&st[1]),
            out256(&st[2]),
            out256(&st[3]),
        ]
    }

    #[inline(always)]
    fn f_x4(key: &[[u8; 32]; 4], m: &[[u8; 32]; 4]) -> [[u8; 32]; 4] {
        let blk = |l: usize| [prefix256(PAD_F, &key[l]), tail256_32(&m[l])];
        let mut st = [IV256; 4];
        sha256_x4::<2>(&mut st, &[blk(0), blk(1), blk(2), blk(3)]);
        [
            out256(&st[0]),
            out256(&st[1]),
            out256(&st[2]),
            out256(&st[3]),
        ]
    }

    #[inline(always)]
    fn h_x4(key: &[[u8; 32]; 4], l: &[[u8; 32]; 4], r: &[[u8; 32]; 4]) -> [[u8; 32]; 4] {
        let blk = |i: usize| {
            let mut lr = [0u8; 64];
            lr[..32].copy_from_slice(&l[i]);
            lr[32..].copy_from_slice(&r[i]);
            [prefix256(PAD_H, &key[i]), lr, PAD256_128]
        };
        let mut st = [IV256; 4];
        sha256_x4::<3>(&mut st, &[blk(0), blk(1), blk(2), blk(3)]);
        [
            out256(&st[0]),
            out256(&st[1]),
            out256(&st[2]),
            out256(&st[3]),
        ]
    }

    fn h_msg(r: &[u8; 32], root: &[u8; 32], idx: u64, msg: &[u8]) -> [u8; 32] {
        use sha2::Digest;
        let mut h = sha2::Sha256::new();
        h.update(to_byte::<32>(PAD_HMSG as u64));
        h.update(r);
        h.update(root);
        h.update(to_byte::<32>(idx));
        h.update(msg);
        h.finalize().into()
    }
}

/// SHA2-512 with `n = 64`.
pub(crate) struct Sha512Suite;

#[inline(always)]
fn out512(st: &[u64; 8]) -> [u8; 64] {
    let mut o = [0u8; 64];
    for (chunk, w) in o.chunks_exact_mut(8).zip(st) {
        chunk.copy_from_slice(&w.to_be_bytes());
    }
    o
}

#[inline(always)]
fn prefix512(pad: u8, key: &[u8; 64]) -> [u8; 128] {
    let mut b = [0u8; 128];
    b[63] = pad;
    b[64..].copy_from_slice(key);
    b
}

/// Final block holding `data` (at most 111 bytes) of a message of `total` bytes.
#[inline(always)]
fn tail512(data: &[u8], total: u64) -> [u8; 128] {
    let mut b = [0u8; 128];
    b[..data.len()].copy_from_slice(data);
    b[data.len()] = 0x80;
    b[120..].copy_from_slice(&(total * 8).to_be_bytes());
    b
}

const PAD512_256: [u8; 128] = {
    let mut b = [0u8; 128];
    b[0] = 0x80;
    let len = (256u64 * 8).to_be_bytes();
    let mut i = 0;
    while i < 8 {
        b[120 + i] = len[i];
        i += 1;
    }
    b
};

impl HashSuite<64> for Sha512Suite {
    type Keyed = [u64; 8];

    #[inline(always)]
    fn keyed(pad: u8, key: &[u8; 64]) -> Self::Keyed {
        let mut st = IV512;
        compress512(&mut st, &[prefix512(pad, key)]);
        st
    }

    #[inline(always)]
    fn keyed_32(k: &Self::Keyed, m: &[u8; 32]) -> [u8; 64] {
        let mut st = *k;
        compress512(&mut st, &[tail512(m, 160)]);
        out512(&st)
    }

    #[inline(always)]
    fn keyed_n_32(k: &Self::Keyed, a: &[u8; 64], b: &[u8; 32]) -> [u8; 64] {
        let mut data = [0u8; 96];
        data[..64].copy_from_slice(a);
        data[64..].copy_from_slice(b);
        let mut st = *k;
        compress512(&mut st, &[tail512(&data, 224)]);
        out512(&st)
    }

    #[inline(always)]
    fn f(key: &[u8; 64], m: &[u8; 64]) -> [u8; 64] {
        let mut st = IV512;
        compress512(&mut st, &[prefix512(PAD_F, key), tail512(m, 192)]);
        out512(&st)
    }

    #[inline(always)]
    fn h(key: &[u8; 64], l: &[u8; 64], r: &[u8; 64]) -> [u8; 64] {
        let mut blk = [0u8; 128];
        blk[..64].copy_from_slice(l);
        blk[64..].copy_from_slice(r);
        let mut st = IV512;
        compress512(&mut st, &[prefix512(PAD_H, key), blk, PAD512_256]);
        out512(&st)
    }

    #[inline(always)]
    fn keyed_32_x4(k: &Self::Keyed, m: &[[u8; 32]; 4]) -> [[u8; 64]; 4] {
        let mut st = [*k; 4];
        sha512_x4::<1>(
            &mut st,
            &[
                [tail512(&m[0], 160)],
                [tail512(&m[1], 160)],
                [tail512(&m[2], 160)],
                [tail512(&m[3], 160)],
            ],
        );
        [
            out512(&st[0]),
            out512(&st[1]),
            out512(&st[2]),
            out512(&st[3]),
        ]
    }

    #[inline(always)]
    fn keyed_n_32_x4(k: &Self::Keyed, a: &[u8; 64], b: &[[u8; 32]; 4]) -> [[u8; 64]; 4] {
        let blk = |b: &[u8; 32]| {
            let mut data = [0u8; 96];
            data[..64].copy_from_slice(a);
            data[64..].copy_from_slice(b);
            [tail512(&data, 224)]
        };
        let mut st = [*k; 4];
        sha512_x4::<1>(&mut st, &[blk(&b[0]), blk(&b[1]), blk(&b[2]), blk(&b[3])]);
        [
            out512(&st[0]),
            out512(&st[1]),
            out512(&st[2]),
            out512(&st[3]),
        ]
    }

    #[inline(always)]
    fn f_x4(key: &[[u8; 64]; 4], m: &[[u8; 64]; 4]) -> [[u8; 64]; 4] {
        let blk = |l: usize| [prefix512(PAD_F, &key[l]), tail512(&m[l], 192)];
        let mut st = [IV512; 4];
        sha512_x4::<2>(&mut st, &[blk(0), blk(1), blk(2), blk(3)]);
        [
            out512(&st[0]),
            out512(&st[1]),
            out512(&st[2]),
            out512(&st[3]),
        ]
    }

    #[inline(always)]
    fn h_x4(key: &[[u8; 64]; 4], l: &[[u8; 64]; 4], r: &[[u8; 64]; 4]) -> [[u8; 64]; 4] {
        let blk = |i: usize| {
            let mut lr = [0u8; 128];
            lr[..64].copy_from_slice(&l[i]);
            lr[64..].copy_from_slice(&r[i]);
            [prefix512(PAD_H, &key[i]), lr, PAD512_256]
        };
        let mut st = [IV512; 4];
        sha512_x4::<3>(&mut st, &[blk(0), blk(1), blk(2), blk(3)]);
        [
            out512(&st[0]),
            out512(&st[1]),
            out512(&st[2]),
            out512(&st[3]),
        ]
    }

    fn h_msg(r: &[u8; 64], root: &[u8; 64], idx: u64, msg: &[u8]) -> [u8; 64] {
        use sha2::Digest;
        let mut h = sha2::Sha512::new();
        h.update(to_byte::<64>(PAD_HMSG as u64));
        h.update(r);
        h.update(root);
        h.update(to_byte::<64>(idx));
        h.update(msg);
        h.finalize().into()
    }
}
