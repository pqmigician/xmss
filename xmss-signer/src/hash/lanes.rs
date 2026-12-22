//! Multi-buffer compression functions: several independent hashes at once.
//!
//! One SHA-2 compression is a long chain of dependent instructions, so a
//! single hash leaves most of the CPU's crypto units idle. Interleaving four
//! independent compressions keeps them busy. On Apple M-series cores this gives
//! about 1.6x the single-stream throughput with the ARMv8 SHA-2 instructions.
//! On other targets the functions fall back to one block at a time.
//!
//! Keccak-f[1600] with the ARMv8 SHA-3 instructions keeps each 64-bit lane in
//! half a NEON register, so two states cost about as much as one.

use std::sync::OnceLock;

/// Runs `B`-block SHA-256 compressions on four independent states.
#[inline]
pub(crate) fn sha256_x4<const B: usize>(st: &mut [[u32; 8]; 4], blocks: &[[[u8; 64]; B]; 4]) {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("sha2") {
            // SAFETY: the `sha2` feature was detected at run time.
            return unsafe { arm::sha256_x4(st, blocks) };
        }
    }
    for (s, b) in st.iter_mut().zip(blocks) {
        sha2::block_api::compress256(s, b);
    }
}

/// Runs `B`-block SHA-512 compressions on four independent states.
#[inline]
pub(crate) fn sha512_x4<const B: usize>(st: &mut [[u64; 8]; 4], blocks: &[[[u8; 128]; B]; 4]) {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("sha3") {
            // SAFETY: the `sha3` feature (which includes the SHA-512 instructions) was detected.
            return unsafe { arm::sha512_x4(st, blocks) };
        }
    }
    for (s, b) in st.iter_mut().zip(blocks) {
        sha2::block_api::compress512(s, b);
    }
}

type State = [u64; 25];
type ParFn = fn(&mut [State; 2]);

/// Keccak-f[1600] on two independent states.
#[inline]
pub(crate) fn keccak_x2(st: &mut [State; 2]) {
    static F: OnceLock<ParFn> = OnceLock::new();
    let f = F.get_or_init(|| {
        struct Pick<'a>(&'a mut Option<ParFn>);
        impl keccak::BackendClosure for Pick<'_> {
            fn call_once<B: keccak::Backend>(self) {
                *self.0 = Some(|s: &mut [State; 2]| {
                    use hybrid_array::typenum::Unsigned;
                    if <B::ParSize1600 as Unsigned>::USIZE == 2 {
                        let arr =
                            <&mut hybrid_array::Array<State, B::ParSize1600>>::try_from(&mut s[..])
                                .expect("two states");
                        (B::get_par_f1600())(arr);
                    } else {
                        let f = B::get_f1600();
                        f(&mut s[0]);
                        f(&mut s[1]);
                    }
                });
            }
        }
        let mut out = None;
        keccak::Keccak::new().with_backend(Pick(&mut out));
        out.expect("keccak backend")
    });
    f(st)
}

#[cfg(target_arch = "aarch64")]
// Indexed loops over lanes keep everything in registers after unrolling.
#[allow(clippy::needless_range_loop)]
mod arm {
    use core::arch::aarch64::*;

    static K256: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    /// Four interleaved SHA-256 compressions (structure as in the `sha2`
    /// crate's single-stream ARMv8 backend, adapted from mbedtls).
    #[target_feature(enable = "sha2")]
    pub(super) unsafe fn sha256_x4<const B: usize>(
        st: &mut [[u32; 8]; 4],
        blocks: &[[[u8; 64]; B]; 4],
    ) {
        // SAFETY: every load/store stays inside the arrays it reads or writes.
        unsafe {
            let mut abcd = [vdupq_n_u32(0); 4];
            let mut efgh = [vdupq_n_u32(0); 4];
            for l in 0..4 {
                abcd[l] = vld1q_u32(st[l].as_ptr());
                efgh[l] = vld1q_u32(st[l].as_ptr().add(4));
            }
            for b in 0..B {
                let (abcd0, efgh0) = (abcd, efgh);
                let mut s = [[vdupq_n_u32(0); 4]; 4];
                for l in 0..4 {
                    for i in 0..4 {
                        let bytes = vld1q_u8(blocks[l][b].as_ptr().add(16 * i));
                        s[l][i] = vreinterpretq_u32_u8(vrev32q_u8(bytes));
                    }
                }
                for t in 0..16 {
                    let k = vld1q_u32(K256.as_ptr().add(4 * t));
                    let i = t % 4;
                    for l in 0..4 {
                        if t >= 4 {
                            s[l][i] = vsha256su1q_u32(
                                vsha256su0q_u32(s[l][i], s[l][(i + 1) % 4]),
                                s[l][(i + 2) % 4],
                                s[l][(i + 3) % 4],
                            );
                        }
                        let w = vaddq_u32(s[l][i], k);
                        let prev = abcd[l];
                        abcd[l] = vsha256hq_u32(prev, efgh[l], w);
                        efgh[l] = vsha256h2q_u32(efgh[l], prev, w);
                    }
                }
                for l in 0..4 {
                    abcd[l] = vaddq_u32(abcd[l], abcd0[l]);
                    efgh[l] = vaddq_u32(efgh[l], efgh0[l]);
                }
            }
            for l in 0..4 {
                vst1q_u32(st[l].as_mut_ptr(), abcd[l]);
                vst1q_u32(st[l].as_mut_ptr().add(4), efgh[l]);
            }
        }
    }

    static K512: [u64; 80] = [
        0x428a2f98d728ae22,
        0x7137449123ef65cd,
        0xb5c0fbcfec4d3b2f,
        0xe9b5dba58189dbbc,
        0x3956c25bf348b538,
        0x59f111f1b605d019,
        0x923f82a4af194f9b,
        0xab1c5ed5da6d8118,
        0xd807aa98a3030242,
        0x12835b0145706fbe,
        0x243185be4ee4b28c,
        0x550c7dc3d5ffb4e2,
        0x72be5d74f27b896f,
        0x80deb1fe3b1696b1,
        0x9bdc06a725c71235,
        0xc19bf174cf692694,
        0xe49b69c19ef14ad2,
        0xefbe4786384f25e3,
        0x0fc19dc68b8cd5b5,
        0x240ca1cc77ac9c65,
        0x2de92c6f592b0275,
        0x4a7484aa6ea6e483,
        0x5cb0a9dcbd41fbd4,
        0x76f988da831153b5,
        0x983e5152ee66dfab,
        0xa831c66d2db43210,
        0xb00327c898fb213f,
        0xbf597fc7beef0ee4,
        0xc6e00bf33da88fc2,
        0xd5a79147930aa725,
        0x06ca6351e003826f,
        0x142929670a0e6e70,
        0x27b70a8546d22ffc,
        0x2e1b21385c26c926,
        0x4d2c6dfc5ac42aed,
        0x53380d139d95b3df,
        0x650a73548baf63de,
        0x766a0abb3c77b2a8,
        0x81c2c92e47edaee6,
        0x92722c851482353b,
        0xa2bfe8a14cf10364,
        0xa81a664bbc423001,
        0xc24b8b70d0f89791,
        0xc76c51a30654be30,
        0xd192e819d6ef5218,
        0xd69906245565a910,
        0xf40e35855771202a,
        0x106aa07032bbd1b8,
        0x19a4c116b8d2d0c8,
        0x1e376c085141ab53,
        0x2748774cdf8eeb99,
        0x34b0bcb5e19b48a8,
        0x391c0cb3c5c95a63,
        0x4ed8aa4ae3418acb,
        0x5b9cca4f7763e373,
        0x682e6ff3d6b2b8a3,
        0x748f82ee5defb2fc,
        0x78a5636f43172f60,
        0x84c87814a1f0ab72,
        0x8cc702081a6439ec,
        0x90befffa23631e28,
        0xa4506cebde82bde9,
        0xbef9a3f7b2c67915,
        0xc67178f2e372532b,
        0xca273eceea26619c,
        0xd186b8c721c0c207,
        0xeada7dd6cde0eb1e,
        0xf57d4f7fee6ed178,
        0x06f067aa72176fba,
        0x0a637dc5a2c898a6,
        0x113f9804bef90dae,
        0x1b710b35131c471b,
        0x28db77f523047d84,
        0x32caab7b40c72493,
        0x3c9ebe0a15c9bebc,
        0x431d67c49c100d4c,
        0x4cc5d4becb3e42b6,
        0x597f299cfc657e2a,
        0x5fcb6fab3ad6faec,
        0x6c44198c4a475817,
    ];

    /// Four interleaved SHA-512 compressions (round structure as in the
    /// `sha2` crate's ARMv8 SHA-512 backend).
    #[target_feature(enable = "sha3")]
    pub(super) unsafe fn sha512_x4<const B: usize>(
        st: &mut [[u64; 8]; 4],
        blocks: &[[[u8; 128]; B]; 4],
    ) {
        // State words per lane: v[l] = [ab, cd, ef, gh].
        // SAFETY: every load/store stays inside the arrays it reads or writes.
        unsafe {
            let mut v = [[vdupq_n_u64(0); 4]; 4];
            for l in 0..4 {
                for j in 0..4 {
                    v[l][j] = vld1q_u64(st[l].as_ptr().add(2 * j));
                }
            }
            for b in 0..B {
                let v0 = v;
                let mut s = [[vdupq_n_u64(0); 8]; 4];
                for l in 0..4 {
                    for i in 0..8 {
                        let bytes = vld1q_u8(blocks[l][b].as_ptr().add(16 * i));
                        s[l][i] = vreinterpretq_u64_u8(vrev64q_u8(bytes));
                    }
                }
                // Two rounds; `t` is the register being replaced, `e`/`c`/`a`
                // the others in the rotation (see the single-stream backend).
                macro_rules! pair {
                    ($si:literal, $k:expr, $t:literal, $e:literal, $c:literal, $a:literal) => {
                        let kk = vld1q_u64(K512.as_ptr().add($k));
                        for l in 0..4 {
                            let init = vaddq_u64(s[l][$si], kk);
                            let sum = vaddq_u64(vextq_u64(init, init, 1), v[l][$t]);
                            let im = vsha512hq_u64(
                                sum,
                                vextq_u64(v[l][$e], v[l][$t], 1),
                                vextq_u64(v[l][$c], v[l][$e], 1),
                            );
                            v[l][$t] = vsha512h2q_u64(im, v[l][$c], v[l][$a]);
                            v[l][$c] = vaddq_u64(v[l][$c], im);
                        }
                    };
                }
                macro_rules! sched {
                    ($i:literal, $i1:literal, $i7:literal, $i4:literal, $i5:literal) => {
                        for l in 0..4 {
                            s[l][$i] = vsha512su1q_u64(
                                vsha512su0q_u64(s[l][$i], s[l][$i1]),
                                s[l][$i7],
                                vextq_u64(s[l][$i4], s[l][$i5], 1),
                            );
                        }
                    };
                }
                for t in 0..5 {
                    let base = 16 * t;
                    if t > 0 {
                        sched!(0, 1, 7, 4, 5);
                    }
                    pair!(0, base, 3, 2, 1, 0);
                    if t > 0 {
                        sched!(1, 2, 0, 5, 6);
                    }
                    pair!(1, base + 2, 2, 1, 0, 3);
                    if t > 0 {
                        sched!(2, 3, 1, 6, 7);
                    }
                    pair!(2, base + 4, 1, 0, 3, 2);
                    if t > 0 {
                        sched!(3, 4, 2, 7, 0);
                    }
                    pair!(3, base + 6, 0, 3, 2, 1);
                    if t > 0 {
                        sched!(4, 5, 3, 0, 1);
                    }
                    pair!(4, base + 8, 3, 2, 1, 0);
                    if t > 0 {
                        sched!(5, 6, 4, 1, 2);
                    }
                    pair!(5, base + 10, 2, 1, 0, 3);
                    if t > 0 {
                        sched!(6, 7, 5, 2, 3);
                    }
                    pair!(6, base + 12, 1, 0, 3, 2);
                    if t > 0 {
                        sched!(7, 0, 6, 3, 4);
                    }
                    pair!(7, base + 14, 0, 3, 2, 1);
                }
                for l in 0..4 {
                    for j in 0..4 {
                        v[l][j] = vaddq_u64(v[l][j], v0[l][j]);
                    }
                }
            }
            for l in 0..4 {
                for j in 0..4 {
                    vst1q_u64(st[l].as_mut_ptr().add(2 * j), v[l][j]);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_lanes_match_scalar() {
        let mut st: [[u32; 8]; 4] =
            core::array::from_fn(|l| core::array::from_fn(|i| (l * 31 + i * 7) as u32));
        let blocks: [[[u8; 64]; 3]; 4] = core::array::from_fn(|l| {
            core::array::from_fn(|b| core::array::from_fn(|i| (l + 3 * b + 5 * i) as u8))
        });
        let mut expect = st;
        for l in 0..4 {
            sha2::block_api::compress256(&mut expect[l], &blocks[l]);
        }
        sha256_x4(&mut st, &blocks);
        assert_eq!(st, expect);
    }

    #[test]
    fn sha512_lanes_match_scalar() {
        let mut st: [[u64; 8]; 4] = core::array::from_fn(|l| {
            core::array::from_fn(|i| (l * 31 + i * 7) as u64 * 0x0101_0101_0101)
        });
        let blocks: [[[u8; 128]; 2]; 4] = core::array::from_fn(|l| {
            core::array::from_fn(|b| core::array::from_fn(|i| (l + 3 * b + 5 * i) as u8))
        });
        let mut expect = st;
        for l in 0..4 {
            sha2::block_api::compress512(&mut expect[l], &blocks[l]);
        }
        sha512_x4(&mut st, &blocks);
        assert_eq!(st, expect);
    }

    #[test]
    fn keccak_pair_matches_scalar() {
        let mut st: [State; 2] =
            core::array::from_fn(|l| core::array::from_fn(|i| (l * 1000 + i) as u64));
        let mut expect = st;
        let mut f = None;
        keccak::Keccak::new().with_f1600(|g| f = Some(g));
        for s in &mut expect {
            f.unwrap()(s);
        }
        keccak_x2(&mut st);
        assert_eq!(st, expect);
    }
}
