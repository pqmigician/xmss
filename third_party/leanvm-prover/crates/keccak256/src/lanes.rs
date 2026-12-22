//! The permutation over any lane type, and the batched entry points that permute [`LANES`] states at once, one
//! vector register per state lane: AVX-512 (eight states), AVX2 (four), NEON (two, with the SHA3 instructions where
//! the target has them), or one at a time elsewhere. Every batched function is byte-identical to its one-input form.

use crate::{END_BIT, OUT_LEN, PAD_FIRST, RATE, RATE_LANES, RC, STATE_LANES, hash_from_state, keccak_f};
use core::ops::Range;

pub mod window;

/// One state lane across [`Lane::WIDTH`] states. The permutation is written once over this trait.
pub(crate) trait Lane: Copy {
    const WIDTH: usize;

    /// The lane of every state, from `src`, which holds exactly `WIDTH` words.
    fn load(src: &[u64]) -> Self;
    /// The inverse of [`load`](Self::load).
    fn store(self, dst: &mut [u64]);
    fn splat(x: u64) -> Self;
    fn xor(self, o: Self) -> Self;
    /// Rotate left by `N`, `0 <= N < 64`.
    fn rotl<const N: i32>(self) -> Self;
    /// χ on one lane: `a ^ (!b & c)`.
    fn chi(a: Self, b: Self, c: Self) -> Self;

    #[inline(always)]
    fn xor5(a: Self, b: Self, c: Self, d: Self, e: Self) -> Self {
        a.xor(b).xor(c).xor(d).xor(e)
    }

    /// θ's column effect: `c_prev ^ rotl(c_next, 1)`.
    #[inline(always)]
    fn theta_d(c_prev: Self, c_next: Self) -> Self {
        c_prev.xor(c_next.rotl::<1>())
    }

    #[inline(always)]
    fn permute_state(a: &mut [Self; STATE_LANES]) {
        permute(a);
    }

    #[inline(always)]
    fn permute_state_first_row(a: &mut [Self; STATE_LANES]) {
        permute_first_row(a);
    }
}

/// The 24 rounds of θ, ρ, π, χ and ι, on x86. Straight-line, so every rotation is an immediate and every lane a
/// register.
///
/// Each round reads one state and writes the other, a whole output row at a time: its five lanes, rotated by their ρ
/// from where π takes them, then χ, then the row is stored and folded into the next round's column parities. A row
/// at a time keeps about sixteen values live, which fits AVX2's sixteen registers, where forming all twenty-five lanes
/// before χ spills.
// The rounds go in pairs, one into each state.
#[cfg(target_arch = "x86_64")]
const _: () = assert!(RC.len().is_multiple_of(2));

#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) fn permute<S: Lane>(a: &mut [S; STATE_LANES]) {
    let mut c: [S; 5] = core::array::from_fn(|x| S::xor5(a[x], a[x + 5], a[x + 10], a[x + 15], a[x + 20]));
    let mut e = *a;
    for &[rc0, rc1] in RC.as_chunks::<2>().0 {
        round::<S, 5>(a, &mut e, &mut c, rc0);
        round::<S, 5>(&e, a, &mut c, rc1);
    }
}

/// [`permute`] where only the first row of the result is read, as a digest, a grind's lane or a challenge reads it:
/// lanes `0..5` come out permuted, the others are left stale. The last round computes that row alone.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) fn permute_first_row<S: Lane>(a: &mut [S; STATE_LANES]) {
    let mut c: [S; 5] = core::array::from_fn(|x| S::xor5(a[x], a[x + 5], a[x + 10], a[x + 15], a[x + 20]));
    let mut e = *a;
    for &[rc0, rc1] in RC[..RC.len() - 2].as_chunks::<2>().0 {
        round::<S, 5>(a, &mut e, &mut c, rc0);
        round::<S, 5>(&e, a, &mut c, rc1);
    }
    round::<S, 5>(a, &mut e, &mut c, RC[RC.len() - 2]);
    round::<S, 1>(&e, a, &mut c, RC[RC.len() - 1]);
}

/// [`permute`] where only output lane 2 is read (PoW check): the last round computes lane 2 alone.
#[cfg(all(target_arch = "x86_64", not(target_feature = "avx512f")))]
#[inline(always)]
pub(crate) fn permute_lane2<S: Lane>(a: &mut [S; STATE_LANES]) -> S {
    let mut c: [S; 5] = core::array::from_fn(|x| S::xor5(a[x], a[x + 5], a[x + 10], a[x + 15], a[x + 20]));
    let mut e = *a;
    for &[rc0, rc1] in RC[..RC.len() - 2].as_chunks::<2>().0 {
        round::<S, 5>(a, &mut e, &mut c, rc0);
        round::<S, 5>(&e, a, &mut c, rc1);
    }
    round::<S, 5>(a, &mut e, &mut c, RC[RC.len() - 2]);
    let d2 = S::theta_d(c[1], c[3]);
    let d3 = S::theta_d(c[2], c[4]);
    let d4 = S::theta_d(c[3], c[0]);
    let b2 = e[12].xor(d2).rotl::<43>();
    let b3 = e[18].xor(d3).rotl::<21>();
    let b4 = e[24].xor(d4).rotl::<14>();
    S::chi(b2, b3, b4)
}

/// One round from `a` into the first `ROWS` rows of `out`, `c` holding the column parities of `a` on entry and, for a
/// whole round, of `out` on exit.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn round<S: Lane, const ROWS: usize>(a: &[S; STATE_LANES], out: &mut [S; STATE_LANES], c: &mut [S; 5], rc: u64) {
    let d: [S; 5] = core::array::from_fn(|x| S::theta_d(c[(x + 4) % 5], c[(x + 1) % 5]));
    let t = |i: usize| a[i].xor(d[i % 5]);
    // Row `y` of the output takes the lanes π sends there, each rotated by its ρ.
    let mut row = |y: usize, [b0, b1, b2, b3, b4]: [S; 5]| {
        let mut r = [
            S::chi(b0, b1, b2),
            S::chi(b1, b2, b3),
            S::chi(b2, b3, b4),
            S::chi(b3, b4, b0),
            S::chi(b4, b0, b1),
        ];
        if y == 0 {
            r[0] = r[0].xor(S::splat(rc));
        }
        for x in 0..5 {
            out[5 * y + x] = r[x];
            c[x] = if y == 0 { r[x] } else { c[x].xor(r[x]) };
        }
    };
    row(
        0,
        [
            t(0),
            t(6).rotl::<44>(),
            t(12).rotl::<43>(),
            t(18).rotl::<21>(),
            t(24).rotl::<14>(),
        ],
    );
    if ROWS > 1 {
        row(
            1,
            [
                t(3).rotl::<28>(),
                t(9).rotl::<20>(),
                t(10).rotl::<3>(),
                t(16).rotl::<45>(),
                t(22).rotl::<61>(),
            ],
        );
    }
    if ROWS > 2 {
        row(
            2,
            [
                t(1).rotl::<1>(),
                t(7).rotl::<6>(),
                t(13).rotl::<25>(),
                t(19).rotl::<8>(),
                t(20).rotl::<18>(),
            ],
        );
    }
    if ROWS > 3 {
        row(
            3,
            [
                t(4).rotl::<27>(),
                t(5).rotl::<36>(),
                t(11).rotl::<10>(),
                t(17).rotl::<15>(),
                t(23).rotl::<56>(),
            ],
        );
    }
    if ROWS > 4 {
        row(
            4,
            [
                t(2).rotl::<62>(),
                t(8).rotl::<55>(),
                t(14).rotl::<39>(),
                t(15).rotl::<41>(),
                t(21).rotl::<2>(),
            ],
        );
    }
}

/// The 24 rounds of θ, ρ, π, χ and ι, elsewhere. Straight-line, so every rotation is an immediate and every lane a
/// register.
///
/// ρ and π are written by output row, χ takes the rows in turn, and the next round's column parities accumulate from
/// the lanes χ writes, which schedules better than forming every lane before χ and every parity after it. With 32
/// vector registers (NEON) nothing spills, and the x86 form's second state only adds loads and stores.
#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
pub(crate) fn permute<S: Lane>(a: &mut [S; STATE_LANES]) {
    let mut c: [S; 5] = core::array::from_fn(|x| S::xor5(a[x], a[x + 5], a[x + 10], a[x + 15], a[x + 20]));
    for &rc in &RC {
        let d: [S; 5] = core::array::from_fn(|x| S::theta_d(c[(x + 4) % 5], c[(x + 1) % 5]));
        let t = |i: usize| a[i].xor(d[i % 5]);
        // Row `y` holds the lanes π sends there, each rotated by its ρ.
        #[rustfmt::skip]
        let rows: [[S; 5]; 5] = [
            [t(0), t(6).rotl::<44>(), t(12).rotl::<43>(), t(18).rotl::<21>(), t(24).rotl::<14>()],
            [t(3).rotl::<28>(), t(9).rotl::<20>(), t(10).rotl::<3>(), t(16).rotl::<45>(), t(22).rotl::<61>()],
            [t(1).rotl::<1>(), t(7).rotl::<6>(), t(13).rotl::<25>(), t(19).rotl::<8>(), t(20).rotl::<18>()],
            [t(4).rotl::<27>(), t(5).rotl::<36>(), t(11).rotl::<10>(), t(17).rotl::<15>(), t(23).rotl::<56>()],
            [t(2).rotl::<62>(), t(8).rotl::<55>(), t(14).rotl::<39>(), t(15).rotl::<41>(), t(21).rotl::<2>()],
        ];
        for (y, &[b0, b1, b2, b3, b4]) in rows.iter().enumerate() {
            let mut row = [
                S::chi(b0, b1, b2),
                S::chi(b1, b2, b3),
                S::chi(b2, b3, b4),
                S::chi(b3, b4, b0),
                S::chi(b4, b0, b1),
            ];
            if y == 0 {
                row[0] = row[0].xor(S::splat(rc));
            }
            for x in 0..5 {
                a[5 * y + x] = row[x];
                c[x] = if y == 0 { row[x] } else { c[x].xor(row[x]) };
            }
        }
    }
}

/// The whole [`permute`]: every lane comes out permuted, which covers the first row the callers read.
#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
pub(crate) fn permute_first_row<S: Lane>(a: &mut [S; STATE_LANES]) {
    permute(a);
}

/// [`permute`] where only output lane 2 is read (PoW check): the last round computes lane 2 alone.
#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
pub(crate) fn permute_lane2<S: Lane>(a: &mut [S; STATE_LANES]) -> S {
    let mut c: [S; 5] = core::array::from_fn(|x| S::xor5(a[x], a[x + 5], a[x + 10], a[x + 15], a[x + 20]));
    for &rc in &RC[..RC.len() - 1] {
        let d: [S; 5] = core::array::from_fn(|x| S::theta_d(c[(x + 4) % 5], c[(x + 1) % 5]));
        let t = |i: usize| a[i].xor(d[i % 5]);
        #[rustfmt::skip]
        let rows: [[S; 5]; 5] = [
            [t(0), t(6).rotl::<44>(), t(12).rotl::<43>(), t(18).rotl::<21>(), t(24).rotl::<14>()],
            [t(3).rotl::<28>(), t(9).rotl::<20>(), t(10).rotl::<3>(), t(16).rotl::<45>(), t(22).rotl::<61>()],
            [t(1).rotl::<1>(), t(7).rotl::<6>(), t(13).rotl::<25>(), t(19).rotl::<8>(), t(20).rotl::<18>()],
            [t(4).rotl::<27>(), t(5).rotl::<36>(), t(11).rotl::<10>(), t(17).rotl::<15>(), t(23).rotl::<56>()],
            [t(2).rotl::<62>(), t(8).rotl::<55>(), t(14).rotl::<39>(), t(15).rotl::<41>(), t(21).rotl::<2>()],
        ];
        for (y, &[b0, b1, b2, b3, b4]) in rows.iter().enumerate() {
            let mut row = [
                S::chi(b0, b1, b2),
                S::chi(b1, b2, b3),
                S::chi(b2, b3, b4),
                S::chi(b3, b4, b0),
                S::chi(b4, b0, b1),
            ];
            if y == 0 {
                row[0] = row[0].xor(S::splat(rc));
            }
            for x in 0..5 {
                a[5 * y + x] = row[x];
                c[x] = if y == 0 { row[x] } else { c[x].xor(row[x]) };
            }
        }
    }
    let d2 = S::theta_d(c[1], c[3]);
    let d3 = S::theta_d(c[2], c[4]);
    let d4 = S::theta_d(c[3], c[0]);
    let b2 = a[12].xor(d2).rotl::<43>();
    let b3 = a[18].xor(d3).rotl::<21>();
    let b4 = a[24].xor(d4).rotl::<14>();
    S::chi(b2, b3, b4)
}

/// One state: the scalar permutation, and the batched one where no vector backend applies.
impl Lane for u64 {
    const WIDTH: usize = 1;

    #[inline(always)]
    fn load(src: &[u64]) -> Self {
        src[0]
    }
    #[inline(always)]
    fn store(self, dst: &mut [u64]) {
        dst[0] = self;
    }
    #[inline(always)]
    fn splat(x: u64) -> Self {
        x
    }
    #[inline(always)]
    fn xor(self, o: Self) -> Self {
        self ^ o
    }
    #[inline(always)]
    fn rotl<const N: i32>(self) -> Self {
        self.rotate_left(N as u32)
    }
    #[inline(always)]
    fn chi(a: Self, b: Self, c: Self) -> Self {
        a ^ (!b & c)
    }
}

cfg_select! {
    all(target_arch = "x86_64", target_feature = "avx512f") => {
        type Backend = x86::Avx512;
    }
    all(target_arch = "x86_64", target_feature = "avx2") => {
        type Backend = x86::Avx2;
    }
    target_arch = "aarch64" => {
        type Backend = arm::Neon;
    }
    _ => {
        type Backend = u64;
    }
}

/// States the batched entry points permute together. They take any count and permute the remainder one at a time.
pub const LANES: usize = Backend::WIDTH;

/// Keccak-f\[1600\] of every state in place, [`LANES`] at a time.
pub fn keccak_f_many(states: &mut [[u64; STATE_LANES]]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    {
        static USE_T8: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *USE_T8.get_or_init(|| std::env::var_os("LVM6_PACK26_KECCAK_MANY").is_none_or(|v| v != "0")) {
            x86::keccak_f_many_avx512(states);
            return;
        }
    }
    let (groups, rest) = states.as_chunks_mut::<LANES>();
    for group in groups {
        // Register `i` holds lane `i` of every state.
        let mut st: [Backend; STATE_LANES] =
            core::array::from_fn(|i| Backend::load(&core::array::from_fn::<u64, LANES, _>(|l| group[l][i])));
        Backend::permute_state(&mut st);
        for (i, lane) in st.iter().enumerate() {
            let mut words = [0; LANES];
            lane.store(&mut words);
            for (state, word) in group.iter_mut().zip(words) {
                state[i] = word;
            }
        }
    }
    rest.iter_mut().for_each(keccak_f);
}

/// The first of `nonces` that, written into lane `at` of `template`, leaves lane `out` of the permuted state zero under
/// `mask`, [`LANES`] nonces at a time.
pub fn first_nonce(template: &[u64; STATE_LANES], at: usize, nonces: Range<u64>, out: usize, mask: u64) -> Option<u64> {
    assert!(
        out < 5,
        "the tested lane is in the first row, all the permutation computes in full"
    );
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    if out == 2 && at < 16 {
        // first_nonce replaces this lane. The aligned scan XORs the nonce
        // into the pretransformed state, so clear the old word first.
        // PowTemplate::scan keeps its own absorbed prefix and is unchanged.
        let mut zeroed = *template;
        zeroed[at] = 0;
        let pre = x86::pow_pretransform(&zeroed);
        let mut first = nonces.start;
        while first < nonces.end {
            let hit = unsafe { x86::rf_keccak_aligned_pow_scan(pre.as_ptr(), at, first, mask, 1) } as u8;
            if hit != 0 {
                let l = hit.trailing_zeros() as usize;
                let n = (nonces.end - first).min(8) as usize;
                if l < n {
                    return Some(first + l as u64);
                }
            }
            first = first.saturating_add(8);
        }
        return None;
    }
    let mut first = nonces.start;
    while first < nonces.end {
        let mut st: [Backend; STATE_LANES] = core::array::from_fn(|i| Backend::splat(template[i]));
        st[at] = Backend::load(&core::array::from_fn::<u64, LANES, _>(|l| first.wrapping_add(l as u64)));
        let mut words = [0; LANES];
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
        if out == 2 {
            permute_lane2(&mut st).store(&mut words);
        } else {
            Backend::permute_state_first_row(&mut st);
            st[out].store(&mut words);
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
        {
            Backend::permute_state_first_row(&mut st);
            st[out].store(&mut words);
        }
        let n = (nonces.end - first).min(LANES as u64) as usize;
        if let Some(l) = words[..n].iter().position(|w| w & mask == 0) {
            return Some(first + l as u64);
        }
        first = first.saturating_add(LANES as u64);
    }
    None
}

/// Batched Keccak-256 of `data` split into `len`-byte inputs, writing one 32-byte digest per input to `out`.
pub fn hash_many(data: &[u8], len: usize, out: &mut [u8]) {
    hash_many_from_state(data, len, &[0; STATE_LANES], out);
}

/// [`hash_many`] continued from one sponge state shared by every input, which has absorbed whole blocks (see
/// [`zero_prefix_state`](crate::zero_prefix_state)). Byte-identical to hashing each full image.
pub fn hash_many_from_state(data: &[u8], len: usize, state: &[u64; STATE_LANES], out: &mut [u8]) {
    let n = out.len() / OUT_LEN;
    assert_eq!((data.len(), out.len()), (n * len, n * OUT_LEN));
    for (g, digests) in out.as_chunks_mut::<{ LANES * OUT_LEN }>().0.iter_mut().enumerate() {
        hash_group(&data[g * LANES * len..][..LANES * len], len, state, digests);
    }
    for i in n / LANES * LANES..n {
        out[i * OUT_LEN..][..OUT_LEN].copy_from_slice(&hash_from_state(&data[i * len..][..len], state));
    }
}

/// Inline byte copy with an empty asm barrier defeating LLVM LoopIdiomRecognize (`vzeroupper; callq memcpy`).
#[inline(always)]
fn copy_bytes_inline(dst: &mut [u8], src: &[u8]) {
    assert_eq!(dst.len(), src.len());
    let mut n = dst.len();
    let mut d = dst.as_mut_ptr();
    let mut s = src.as_ptr();
    // SAFETY: `dst` and `src` are disjoint valid slices of length `n`.
    unsafe {
        while n >= 32 {
            d.cast::<u64>().write_unaligned(s.cast::<u64>().read_unaligned());
            d.add(8).cast::<u64>().write_unaligned(s.add(8).cast::<u64>().read_unaligned());
            d.add(16).cast::<u64>().write_unaligned(s.add(16).cast::<u64>().read_unaligned());
            d.add(24).cast::<u64>().write_unaligned(s.add(24).cast::<u64>().read_unaligned());
            core::arch::asm!("", options(nostack, preserves_flags));
            d = d.add(32);
            s = s.add(32);
            n -= 32;
        }
        while n >= 8 {
            d.cast::<u64>().write_unaligned(s.cast::<u64>().read_unaligned());
            core::arch::asm!("", options(nostack, preserves_flags));
            d = d.add(8);
            s = s.add(8);
            n -= 8;
        }
        while n > 0 {
            d.write(s.read());
            core::arch::asm!("", options(nostack, preserves_flags));
            d = d.add(1);
            s = s.add(1);
            n -= 1;
        }
    }
}

/// Inline zeroing of a small stack byte buffer without `vzeroupper; callq memset`.
#[inline(always)]
fn zero_bytes_inline(dst: &mut [u8]) {
    let mut n = dst.len();
    let mut d = dst.as_mut_ptr();
    // SAFETY: `dst` is valid for `n` writable bytes.
    unsafe {
        while n >= 32 {
            d.cast::<u64>().write_unaligned(0);
            d.add(8).cast::<u64>().write_unaligned(0);
            d.add(16).cast::<u64>().write_unaligned(0);
            d.add(24).cast::<u64>().write_unaligned(0);
            core::arch::asm!("", options(nostack, preserves_flags));
            d = d.add(32);
            n -= 32;
        }
        while n >= 8 {
            d.cast::<u64>().write_unaligned(0);
            core::arch::asm!("", options(nostack, preserves_flags));
            d = d.add(8);
            n -= 8;
        }
        while n > 0 {
            d.write(0);
            core::arch::asm!("", options(nostack, preserves_flags));
            d = d.add(1);
            n -= 1;
        }
    }
}

/// Hash a single trimmed pair `(key || trim(left) || trim(right))` without stack `memset`/`memcpy`.
#[inline(always)]
fn hash_trimmed_pair_scalar(key: &[u8; 32], left: &[u8; 32], right: &[u8; 32]) -> [u8; OUT_LEN] {
    let mut image = core::mem::MaybeUninit::<[u8; 96]>::uninit();
    // SAFETY: all 96 bytes are written via `copy_bytes_inline` before `assume_init_mut`.
    let img = unsafe {
        let p = image.as_mut_ptr().cast::<u8>();
        copy_bytes_inline(core::slice::from_raw_parts_mut(p, 32), key);
        copy_bytes_inline(core::slice::from_raw_parts_mut(p.add(32), 32), left);
        copy_bytes_inline(core::slice::from_raw_parts_mut(p.add(64), 32), right);
        image.assume_init_mut()
    };
    img[32 + 24] &= crate::TRIM_MASK_B24;
    img[64 + 24] &= crate::TRIM_MASK_B24;
    hash_from_state(img, &[0; STATE_LANES])
}

/// 224-bit aligned trim mask for word 3 (clears bytes `24..27`, preserves bytes `28..31`).
pub const TRIM_MASK_224: u64 = 0xFFFF_FFFF_0000_0000u64;

/// Hash a single bipartite 224-bit internal node pair:
/// `key || trim224(left) || trim224(right) || ([0x01] if level % 2 == 0 else [0x02, 0x02])`.
#[inline(always)]
fn hash_bip224_pair_scalar(key: &[u8; 32], left: &[u8; 32], right: &[u8; 32], level: usize) -> [u8; OUT_LEN] {
    let mut image = core::mem::MaybeUninit::<[u8; 98]>::uninit();
    // SAFETY: bytes `0..98` are written before `assume_init_mut`.
    let img = unsafe {
        let p = image.as_mut_ptr().cast::<u8>();
        copy_bytes_inline(core::slice::from_raw_parts_mut(p, 32), key);
        copy_bytes_inline(core::slice::from_raw_parts_mut(p.add(32), 32), left);
        copy_bytes_inline(core::slice::from_raw_parts_mut(p.add(64), 32), right);
        p.add(96).write(if level % 2 == 0 { 1 } else { 2 });
        p.add(97).write(2);
        image.assume_init_mut()
    };
    img[32 + 24] = 0;
    img[32 + 25] = 0;
    img[32 + 26] = 0;
    img[32 + 27] = 0;
    img[64 + 24] = 0;
    img[64 + 25] = 0;
    img[64 + 26] = 0;
    img[64 + 27] = 0;
    let total = if level % 2 == 0 { 97 } else { 98 };
    hash_from_state(&img[..total], &[0; STATE_LANES])
}

/// lvm6 (`grind-lanes`): `out[i]` = the digest of `rest ‖ LE64(first + i)` continued from `state` (which has absorbed
/// whole blocks), for `rest.len() + 8 < RATE`: one final block, built in the lanes (every lane but the one or two the
/// nonce covers is the same in every input), [`LANES`] nonces at a time and no staging copy of the inputs.
/// Byte-identical to [`hash_many_from_state`] on the inputs written out.
pub fn hash_nonces_from_state(state: &[u64; STATE_LANES], rest: &[u8], first: u64, out: &mut [[u8; OUT_LEN]]) {
    let len = rest.len() + 8;
    assert!(len < RATE, "one final block");
    // The final block with the nonce's bytes zero: `rest`, then the padding (`PAD_FIRST` at `len`, `PAD_LAST` last).
    let mut block_uninit = core::mem::MaybeUninit::<[u8; RATE]>::uninit();
    // SAFETY: `0..rest.len()` is copied and `rest.len()..RATE` is zeroed before `assume_init_mut`.
    let block = unsafe {
        let p = block_uninit.as_mut_ptr().cast::<u8>();
        copy_bytes_inline(core::slice::from_raw_parts_mut(p, rest.len()), rest);
        zero_bytes_inline(core::slice::from_raw_parts_mut(p.add(rest.len()), RATE - rest.len()));
        block_uninit.assume_init_mut()
    };
    block[len] ^= crate::PAD_FIRST;
    block[RATE - 1] ^= crate::PAD_LAST;
    let mut template = *state;
    for (t, w) in template.iter_mut().zip(block.as_chunks::<8>().0) {
        *t ^= u64::from_le_bytes(*w);
    }
    // The nonce's bytes `rest.len() .. len`: lane `at` from bit `sh`, and lane `at + 1` below `sh` when unaligned.
    let (at, sh) = (rest.len() / 8, 8 * (rest.len() % 8) as u32);
    let base: [Backend; STATE_LANES] = core::array::from_fn(|i| Backend::splat(template[i]));
    let groups = out.len() / LANES;
    let (whole, tail) = out.split_at_mut(groups * LANES);
    for (g, digest_out) in whole.as_flattened_mut().as_chunks_mut::<{ LANES * OUT_LEN }>().0.iter_mut().enumerate() {
        let f = first.wrapping_add((g * LANES) as u64);
        let nonces: [u64; LANES] = core::array::from_fn(|l| f.wrapping_add(l as u64));
        let mut st = base;
        st[at] = st[at].xor(Backend::load(&nonces.map(|v| v << sh)));
        if sh > 0 {
            st[at + 1] = st[at + 1].xor(Backend::load(&nonces.map(|v| v >> (64 - sh))));
        }
        Backend::permute_state_first_row(&mut st);
        digests(&st, digest_out);
    }
    for (i, d) in tail.iter_mut().enumerate() {
        let v = first.wrapping_add((groups * LANES + i) as u64);
        let mut st = template;
        st[at] ^= v << sh;
        if sh > 0 {
            st[at + 1] ^= v >> (64 - sh);
        }
        crate::keccak_f(&mut st);
        *d = crate::digest_of(&st);
    }
}

/// Precomputed final-block template for repeated PoW nonce searches (`rest ‖ LE64(v)`).
/// Computes the padded `template` (and AVX-512F `pow_pretransform`) once before parallel dispatch.
#[derive(Clone, Copy)]
pub struct PowTemplate {
    template: [u64; STATE_LANES],
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    pre: [u64; STATE_LANES],
    at: usize,
    sh: u32,
}

impl PowTemplate {
    pub fn new(state: &[u64; STATE_LANES], rest: &[u8]) -> Self {
        let len = rest.len() + 8;
        assert!(len < RATE, "one final block");
        let mut block_uninit = core::mem::MaybeUninit::<[u8; RATE]>::uninit();
        // SAFETY: `0..rest.len()` is copied and `rest.len()..RATE` is zeroed before `assume_init_mut`.
        let block = unsafe {
            let p = block_uninit.as_mut_ptr().cast::<u8>();
            copy_bytes_inline(core::slice::from_raw_parts_mut(p, rest.len()), rest);
            zero_bytes_inline(core::slice::from_raw_parts_mut(p.add(rest.len()), RATE - rest.len()));
            block_uninit.assume_init_mut()
        };
        block[len] ^= crate::PAD_FIRST;
        block[RATE - 1] ^= crate::PAD_LAST;
        let mut template = *state;
        for (t, w) in template.iter_mut().zip(block.as_chunks::<8>().0) {
            *t ^= u64::from_le_bytes(*w);
        }
        let (at, sh) = (rest.len() / 8, 8 * (rest.len() % 8) as u32);
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
        let pre = if sh == 0 && at < 16 {
            x86::pow_pretransform(&template)
        } else {
            [0u64; STATE_LANES]
        };
        Self {
            template,
            #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
            pre,
            at,
            sh,
        }
    }

    /// Visit every nonce `v` in `nonces` whose digest has lane 2 zero under `mask`, in increasing `v` order.
    /// Stops early if `f >= stop.load(Relaxed)` (checked every 8 batches) or if `on_hit` returns `true`.
    /// Returns the number of nonces evaluated.
    pub fn for_each_until(
        &self,
        nonces: Range<u64>,
        mask: u64,
        stop: &core::sync::atomic::AtomicU64,
        mut on_hit: impl FnMut(u64, [u8; OUT_LEN]) -> bool,
    ) -> u64 {
        let (template, at, sh) = (&self.template, self.at, self.sh);
        let mut tested = 0u64;
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
        {
            if sh == 0 && at < 16 {
                // Check cancellation at the same eight-group boundaries as the
                // other paths. A scan ends as soon as a group contains a hit.
                let mut f = nonces.start;
                while f < nonces.end && f < stop.load(core::sync::atomic::Ordering::Relaxed) {
                    let end = nonces.end.min(f.saturating_add(64));
                    while f < end {
                        let groups = (end - f).div_ceil(8) as u32;
                        // SAFETY: pre has 25 words, at is below 16, and groups is in 1..=8.
                        let scan = unsafe { x86::rf_keccak_aligned_pow_scan(self.pre.as_ptr(), at, f, mask, groups) };
                        let last = f + 8 * u64::from((scan >> 8) - 1);
                        let n = (end - last).min(8);
                        tested += (last - f) + n;
                        f = last + n;
                        let mut hit = scan as u8;
                        while hit != 0 {
                            let l = u64::from(hit.trailing_zeros());
                            hit &= hit - 1;
                            if l < n {
                                let v = last + l;
                                let mut st = *template;
                                st[at] ^= v;
                                crate::keccak_f(&mut st);
                                if on_hit(v, crate::digest_of(&st)) {
                                    return tested;
                                }
                            }
                        }
                    }
                }
                return tested;
            }
            let mut f = nonces.start;
            let mut iter = 0u32;
            while f < nonces.end {
                if (iter & 7) == 0 && f >= stop.load(core::sync::atomic::Ordering::Relaxed) {
                    break;
                }
                iter = iter.wrapping_add(1);
                let vs: [u64; 8] = core::array::from_fn(|l| f.wrapping_add(l as u64));
                let mut st: [Backend; STATE_LANES] = core::array::from_fn(|i| Backend::splat(template[i]));
                st[at] = st[at].xor(Backend::load(&vs.map(|v| v << sh)));
                if sh > 0 {
                    st[at + 1] = st[at + 1].xor(Backend::load(&vs.map(|v| v >> (64 - sh))));
                }
                let mut hit = unsafe {
                    x86::rf_keccak_permute8(st.as_mut_ptr().cast(), 2, core::ptr::null(), 0, mask)
                };
                let n = (nonces.end - f).min(8);
                tested += n;
                if hit != 0 {
                    while hit != 0 {
                        let l = hit.trailing_zeros() as usize;
                        hit &= hit - 1;
                        if (l as u64) < n {
                            let v = f + l as u64;
                            let mut sc = *template;
                            sc[at] ^= v << sh;
                            if sh > 0 {
                                sc[at + 1] ^= v >> (64 - sh);
                            }
                            crate::keccak_f(&mut sc);
                            if on_hit(v, crate::digest_of(&sc)) {
                                return tested;
                            }
                        }
                    }
                }
                f = f.saturating_add(8);
            }
            return tested;
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
        {
            let base: [Backend; STATE_LANES] = core::array::from_fn(|i| Backend::splat(template[i]));
            let mut f = nonces.start;
            let mut iter = 0u32;
            while f < nonces.end {
                if (iter & 7) == 0 && f >= stop.load(core::sync::atomic::Ordering::Relaxed) {
                    break;
                }
                iter = iter.wrapping_add(1);
                let vs: [u64; LANES] = core::array::from_fn(|l| f.wrapping_add(l as u64));
                let mut st = base;
                st[at] = st[at].xor(Backend::load(&vs.map(|v| v << sh)));
                if sh > 0 {
                    st[at + 1] = st[at + 1].xor(Backend::load(&vs.map(|v| v >> (64 - sh))));
                }
                let lane2 = permute_lane2(&mut st);
                let mut pow = [0u64; LANES];
                lane2.store(&mut pow);
                let n = (nonces.end - f).min(LANES as u64);
                tested += n;
                for l in 0..n as usize {
                    if pow[l] & mask == 0 {
                        let v = f + l as u64;
                        let mut sc = *template;
                        sc[at] ^= v << sh;
                        if sh > 0 {
                            sc[at + 1] ^= v >> (64 - sh);
                        }
                        crate::keccak_f(&mut sc);
                        if on_hit(v, crate::digest_of(&sc)) {
                            return tested;
                        }
                    }
                }
                f = f.saturating_add(LANES as u64);
            }
            tested
        }
    }
}

/// lvm6 (`grind-once`): the least nonce `v` of `nonces` whose digest of `rest ‖ LE64(v)`, continued from `state`
/// (which has absorbed whole blocks), has its lane 2 zero under `mask`, with that digest; for `rest.len() + 8 < RATE`
/// (one final block, built in the lanes as [`hash_nonces_from_state`] builds it), [`LANES`] nonces at a time. The
/// same digests as [`hash_nonces_from_state`], so the same least nonce as a scan of its output.
pub fn first_pow_nonce(state: &[u64; STATE_LANES], rest: &[u8], nonces: Range<u64>, mask: u64) -> Option<(u64, [u8; OUT_LEN])> {
    let tpl = PowTemplate::new(state, rest);
    let stop = core::sync::atomic::AtomicU64::new(u64::MAX);
    let mut found = None;
    tpl.for_each_until(nonces, mask, &stop, |v, d| {
        found = Some((v, d));
        true
    });
    found
}

/// Visit every nonce `v` in `nonces` whose digest of `rest ‖ LE64(v)`, continued from `state`, has its lane 2
/// zero under `mask`, calling `on_hit(v, digest)` in increasing `v` order. Stops early if `on_hit` returns `true`.
pub fn for_each_pow_nonce(
    state: &[u64; STATE_LANES],
    rest: &[u8],
    nonces: Range<u64>,
    mask: u64,
    on_hit: impl FnMut(u64, [u8; OUT_LEN]) -> bool,
) {
    let tpl = PowTemplate::new(state, rest);
    let stop = core::sync::atomic::AtomicU64::new(u64::MAX);
    tpl.for_each_until(nonces, mask, &stop, on_hit);
}

/// The digests of [`LANES`] inputs of `len` bytes, input `l` at `inputs[l * len..]`.
#[inline(always)]
fn hash_group(inputs: &[u8], len: usize, state: &[u64; STATE_LANES], out: &mut [u8; LANES * OUT_LEN]) {
    let (blocks, tail) = (len / RATE, len % RATE);
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    if blocks >= 1 && blocks <= 4 {
        let mut st: [Backend; STATE_LANES] = core::array::from_fn(|i| Backend::splat(state[i]));
        absorb(&mut st, inputs, len, 0, RATE_LANES);
        // Idea 071 §2.4: keep `extra` uninitialized and write ONLY the `blocks` active rate blocks
        // (kills all 22 `4,352 B` `vzeroupper; callq memset` calls inside `LeafHasher::hash`).
        let mut extra = core::mem::MaybeUninit::<[[Backend; RATE_LANES]; 4]>::uninit();
        let extra_ptr = extra.as_mut_ptr().cast::<Backend>();
        // SAFETY: `1 <= blocks <= 4`, every lane in `extra[0..blocks]` is initialized before
        // `rf_keccak_permute8[_zero_cap]` reads `blocks` blocks, and `avx512f` is enabled.
        unsafe {
            for b in 1..blocks {
                x86::absorb_block_ptr(extra_ptr.add((b - 1) * RATE_LANES), inputs, len, b * RATE, RATE_LANES);
            }
            let (words, part) = (tail / 8, tail % 8);
            let last = extra_ptr.add((blocks - 1) * RATE_LANES);
            if words > 0 {
                x86::absorb_block_ptr(last, inputs, len, blocks * RATE, words);
            }
            let mut pad_lane = if part > 0 {
                word(inputs, len, blocks * RATE + 8 * words, part)
            } else {
                Backend::splat(0)
            };
            pad_lane = pad_lane.xor(Backend::splat(u64::from(PAD_FIRST) << (8 * part)));
            if words == RATE_LANES - 1 {
                pad_lane = pad_lane.xor(Backend::splat(END_BIT));
                last.add(words).write(pad_lane);
            } else {
                last.add(words).write(pad_lane);
                let gap = (RATE_LANES - 1) - (words + 1);
                if gap > 0 {
                    x86::zero_zmm_64b(last.add(words + 1).cast(), gap);
                }
                last.add(RATE_LANES - 1).write(Backend::splat(END_BIT));
            }
            if state[RATE_LANES..].iter().fold(0u64, |a, &b| a | b) == 0 {
                x86::rf_keccak_permute8_zero_cap(st.as_mut_ptr().cast(), 1, extra_ptr.cast(), blocks, 0);
            } else {
                x86::rf_keccak_permute8(st.as_mut_ptr().cast(), 1, extra_ptr.cast(), blocks, 0);
            }
        }
        digests(&st, out);
        return;
    }
    let mut st: [Backend; STATE_LANES] = core::array::from_fn(|i| Backend::splat(state[i]));
    for b in 0..blocks {
        absorb(&mut st, inputs, len, b * RATE, RATE_LANES);
        Backend::permute_state(&mut st);
    }
    // The final block: the tail's whole words, its last partial word, then the padding, the same in every input.
    let (words, part) = (tail / 8, tail % 8);
    absorb(&mut st, inputs, len, blocks * RATE, words);
    if part > 0 {
        st[words] = st[words].xor(word(inputs, len, blocks * RATE + 8 * words, part));
    }
    st[words] = st[words].xor(Backend::splat(u64::from(PAD_FIRST) << (8 * part)));
    st[RATE_LANES - 1] = st[RATE_LANES - 1].xor(Backend::splat(END_BIT));
    Backend::permute_state_first_row(&mut st);
    digests(&st, out);
}

/// Const-specialized [`hash_many_keyed`] for a fixed message length `LEN` (a multiple of 8).
#[inline(always)]
pub fn hash_many_keyed_const<const LEN: usize>(
    key: &[u8; 32],
    data: &[u8],
    stride: usize,
    off: usize,
    out: &mut [[u8; OUT_LEN]],
) {
    hash_many_keyed(key, data, stride, off, LEN, out);
}

/// Shared cold scalar tail for [`hash_many_keyed`], [`hash_many_keyed_tagged0`], and their const-specialized
/// AVX-512 kernels. Uses an uninitialized stack buffer for all `len <= 512` (zero heap allocation, zero
/// `malloc`/`RawVec`), falling back to `Vec` only for oversized synthetic inputs.
#[inline(never)]
fn hash_tail_keyed<const TAG0: bool>(
    key: &[u8; 32],
    data: &[u8],
    stride: usize,
    off: usize,
    len: usize,
    start: usize,
    out: &mut [[u8; OUT_LEN]],
) {
    const STACK_MAX: usize = 512;
    if len <= STACK_MAX {
        let mut image = [core::mem::MaybeUninit::<u8>::uninit(); 32 + STACK_MAX + 1];
        let dst = image.as_mut_ptr().cast::<u8>();
        // SAFETY: `32 + len + usize::from(TAG0) <= 32 + STACK_MAX + 1`; `key` is 32 readable bytes.
        unsafe {
            core::ptr::copy_nonoverlapping(key.as_ptr(), dst, 32);
        }
        for (idx, dst_out) in out.iter_mut().enumerate().skip(start) {
            let src = &data[idx * stride + off..][..len];
            // SAFETY: `32 + len + usize::from(TAG0) <= 32 + STACK_MAX + 1`; all read bytes are written first.
            let slice = unsafe {
                core::ptr::copy_nonoverlapping(src.as_ptr(), dst.add(32), len);
                if TAG0 {
                    dst.add(32 + len).write(0);
                }
                core::slice::from_raw_parts(dst, 32 + len + usize::from(TAG0))
            };
            *dst_out = hash_from_state(slice, &[0; STATE_LANES]);
        }
    } else {
        let mut image = Vec::with_capacity(32 + len + usize::from(TAG0));
        for (idx, dst_out) in out.iter_mut().enumerate().skip(start) {
            image.clear();
            image.extend_from_slice(key);
            image.extend_from_slice(&data[idx * stride + off..][..len]);
            if TAG0 {
                image.push(0);
            }
            *dst_out = hash_from_state(&image, &[0; STATE_LANES]);
        }
    }
}

/// lvm6 (H4): `out[i]` = Keccak-256 of `key ‖ data[i·stride + off ..][..len]`, [`LANES`] inputs at a time, read in
/// place (no staging copy of the inputs): a 32-byte key (FORMAT6's oracle `O(q) = Keccak-256(k ‖ q)`) and `len` a
/// multiple of 8. Byte-identical to hashing each full image `key ‖ q`.
pub fn hash_many_keyed(key: &[u8; 32], data: &[u8], stride: usize, off: usize, len: usize, out: &mut [[u8; OUT_LEN]]) {
    assert!(len % 8 == 0, "whole words");
    let n = out.len();
    if n > 0 {
        assert!((n - 1) * stride + off + len <= data.len(), "every input in range");
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    match len {
        64 => return x86::hash_many_keyed_1block::<64, 8, false>(key, data, stride, off, out),
        144 => return x86::hash_many_keyed_multi::<144, 18, 1, 5, 34, false>(key, data, stride, off, out),
        192 => return x86::hash_many_keyed_multi::<192, 24, 1, 11, 34, false>(key, data, stride, off, out),
        208 => return x86::hash_many_keyed_multi::<208, 26, 1, 13, 34, false>(key, data, stride, off, out),
        // Mask27 level-0 leaf (27 words, 216 B; 2 permutations with the 32-byte key)
        216 => return x86::hash_many_keyed_multi::<216, 27, 1, 14, 34, false>(key, data, stride, off, out),
        224 => return x86::hash_many_keyed_multi::<224, 28, 1, 15, 34, false>(key, data, stride, off, out),
        232 => return x86::hash_many_keyed_multi::<232, 29, 1, 16, 34, false>(key, data, stride, off, out),
        248 => return x86::hash_many_keyed_multi::<248, 31, 2, 1, 51, false>(key, data, stride, off, out),
        256 => return x86::hash_many_keyed_multi::<256, 32, 2, 2, 51, false>(key, data, stride, off, out),
        344 => return x86::hash_many_keyed_multi::<344, 43, 2, 13, 51, false>(key, data, stride, off, out),
        352 => return x86::hash_many_keyed_multi::<352, 44, 2, 14, 51, false>(key, data, stride, off, out),
        368 => return x86::hash_many_keyed_multi::<368, 46, 2, 16, 51, false>(key, data, stride, off, out),
        400 => return x86::hash_many_keyed_multi::<400, 50, 3, 3, 68, false>(key, data, stride, off, out),
        416 => return x86::hash_many_keyed_multi::<416, 52, 3, 5, 68, false>(key, data, stride, off, out),
        424 => return x86::hash_many_keyed_multi::<424, 53, 3, 6, 68, false>(key, data, stride, off, out),
        432 => return x86::hash_many_keyed_multi::<432, 54, 3, 7, 68, false>(key, data, stride, off, out),
        440 => return x86::hash_many_keyed_multi::<440, 55, 3, 8, 68, false>(key, data, stride, off, out),
        448 => return x86::hash_many_keyed_multi::<448, 56, 3, 9, 68, false>(key, data, stride, off, out),
        464 => return x86::hash_many_keyed_multi::<464, 58, 3, 11, 68, false>(key, data, stride, off, out),
        336 => return x86::hash_many_keyed_multi::<336, 42, 2, 12, 51, false>(key, data, stride, off, out),
        480 => return x86::hash_many_keyed_multi::<480, 60, 3, 13, 68, false>(key, data, stride, off, out),
        512 => return x86::hash_many_keyed_multi::<512, 64, 4, 0, 85, false>(key, data, stride, off, out),
        _ => {}
    }
    let key_words: [u64; 4] = core::array::from_fn(|w| u64::from_le_bytes(key[8 * w..][..8].try_into().unwrap()));
    let groups = n / LANES;
    for (g, digests) in out[..groups * LANES].as_flattened_mut().as_chunks_mut::<{ LANES * OUT_LEN }>().0.iter_mut().enumerate() {
        let bases: [usize; LANES] = core::array::from_fn(|l| (g * LANES + l) * stride + off);
        hash_group_keyed::<false>(&key_words, data, &bases, len, digests);
    }
    if groups * LANES < n {
        hash_tail_keyed::<false>(key, data, stride, off, len, groups * LANES, out);
    }
}

/// Bipartite 224-bit leaf hashing: `out[i] = Keccak-256(key ‖ data[i·stride + off ..][..len] ‖ 0x00)`,
/// `len` a multiple of 8. Same Keccak permutation count as [`hash_many_keyed`] on 256 B (`3` perms),
/// 464 B (`4` perms), and 480 B (`4` perms), shifting `PAD_FIRST` to byte 1 of the trailing pad word (`0x0100`).
pub fn hash_many_keyed_tagged0(
    key: &[u8; 32],
    data: &[u8],
    stride: usize,
    off: usize,
    len: usize,
    out: &mut [[u8; OUT_LEN]],
) {
    assert!(len % 8 == 0, "whole words");
    let n = out.len();
    if n > 0 {
        assert!((n - 1) * stride + off + len <= data.len(), "every input in range");
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    match len {
        64 => return x86::hash_many_keyed_1block::<64, 8, true>(key, data, stride, off, out),
        256 => return x86::hash_many_keyed_multi::<256, 32, 2, 2, 51, true>(key, data, stride, off, out),
        464 => return x86::hash_many_keyed_multi::<464, 58, 3, 11, 68, true>(key, data, stride, off, out),
        344 => return x86::hash_many_keyed_multi::<344, 43, 2, 13, 51, true>(key, data, stride, off, out),
        336 => return x86::hash_many_keyed_multi::<336, 42, 2, 12, 51, true>(key, data, stride, off, out),
        480 => return x86::hash_many_keyed_multi::<480, 60, 3, 13, 68, true>(key, data, stride, off, out),
        _ => {}
    }
    let key_words: [u64; 4] = core::array::from_fn(|w| u64::from_le_bytes(key[8 * w..][..8].try_into().unwrap()));
    let groups = n / LANES;
    for (g, digests) in out[..groups * LANES].as_flattened_mut().as_chunks_mut::<{ LANES * OUT_LEN }>().0.iter_mut().enumerate() {
        let bases: [usize; LANES] = core::array::from_fn(|l| (g * LANES + l) * stride + off);
        hash_group_keyed::<true>(&key_words, data, &bases, len, digests);
    }
    if groups * LANES < n {
        hash_tail_keyed::<true>(key, data, stride, off, len, groups * LANES, out);
    }
}

/// Zero-copy keyed 64-byte Merkle pair hashing with 29-byte `trimDigest` masking (clearing bytes 24..27 of each
/// 32-byte child directly in registers, no staging copy). `prev` holds `2 * out.len()` 32-byte digests.
/// Word 3's trim mask: the low `TRIM_BITS` bits (`crate::TRIM_MASK_W3`).
pub(crate) const fn super_trim_mask() -> u64 {
    crate::TRIM_MASK_W3
}

pub fn hash_pairs_keyed_trimmed(key: &[u8; 32], prev: &[[u8; OUT_LEN]], out: &mut [[u8; OUT_LEN]]) {
    let n = out.len();
    assert_eq!(prev.len(), 2 * n, "two children per parent");
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    {
        x86::hash_pairs_keyed_trimmed(key, prev, out);
        return;
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
    {
        const TRIM_MASK: u64 = super_trim_mask();
        let key_words: [u64; 4] = core::array::from_fn(|w| u64::from_le_bytes(key[8 * w..][..8].try_into().unwrap()));
        let data = prev.as_flattened();
        let groups = n / LANES;
        for (g, digests_out) in out[..groups * LANES]
            .as_flattened_mut()
            .as_chunks_mut::<{ LANES * OUT_LEN }>()
            .0
            .iter_mut()
            .enumerate()
        {
            let bases: [usize; LANES] = core::array::from_fn(|l| (g * LANES + l) * 64);
            let mut st: [Backend; STATE_LANES] = core::array::from_fn(|_| Backend::splat(0));
            for w in 0..4 {
                st[w] = Backend::splat(key_words[w]);
            }
            for w in 0..8 {
                let mut words = [0u64; LANES];
                let mask = if w == 3 || w == 7 { TRIM_MASK } else { u64::MAX };
                for l in 0..LANES {
                    let p = bases[l] + 8 * w;
                    words[l] = u64::from_le_bytes(data[p..p + 8].try_into().unwrap()) & mask;
                }
                st[4 + w] = Backend::load(&words);
            }
            st[12] = Backend::splat(u64::from(PAD_FIRST));
            st[RATE_LANES - 1] = Backend::splat(END_BIT);
            Backend::permute_state_first_row(&mut st);
            digests(&st, digests_out);
        }
        for i in groups * LANES..n {
            out[i] = hash_trimmed_pair_scalar(key, &prev[2 * i], &prev[2 * i + 1]);
        }
    }
}

/// Hash rows or masked digest pairs with their five-byte position headers.
/// Each input carries a tag byte followed by its little-endian node ID.
/// The sponge state after absorbing the single block `key ‖ 0^104` (zero capacity): the shared first block of every
/// [`POSITION_PAD`]-prefixed leaf query, computed once per call instead of once per leaf.
pub fn position_pad_state(key: &[u8; 32]) -> [u64; STATE_LANES] {
    let mut st = [0u64; STATE_LANES];
    for (w, c) in st.iter_mut().zip(key.chunks_exact(8)) {
        *w = u64::from_le_bytes(c.try_into().unwrap());
    }
    keccak_f(&mut st);
    st
}

/// Zero-prefix length of a prefixed leaf query (`BipartiteMerkle.mchgLeafPad`): `32 + 104 = RATE`.
pub const POSITION_PAD: usize = RATE - 32;

/// C460 (`WIRE-C460.md` §2): the mask of a width-`bits` graded label on LE word 3 (bytes `24..32`) of a digest: the
/// low `256 − bits` bits cleared (`192 ≤ bits ≤ 256`; `256` keeps the word, `192` clears it).
#[inline(always)]
pub const fn graded_mask(bits: usize) -> u64 {
    assert!(192 <= bits && bits <= 256);
    if bits == 192 { 0 } else { u64::MAX << (256 - bits) }
}

/// `out[i] = O(0^pad ‖ row_i ‖ tag ‖ LE32(first_id + i))` (`pad ∈ {0, POSITION_PAD}`; internal nodes `pad = 0`).
/// With `pair_bits = Some(t)` (C460: a width in bits) each row is a digest pair whose LE words 3 and 7 are masked
/// with [`graded_mask`]`(t)`.
pub fn hash_position_rows(
    key: &[u8; 32], data: &[u8], stride: usize, off: usize, len: usize,
    tag: u8, first_id: u32, pair_bits: Option<usize>, pad: usize, out: &mut [[u8; OUT_LEN]],
) {
    if out.is_empty() { return; }
    assert!(data.len() >= (out.len() - 1) * stride + off + len);
    assert!(out.len() - 1 <= (u32::MAX - first_id) as usize);
    // tree 0's full rows (the 43-column control and the rebuilt bottom levels) take the scalar path below
    assert!(pad == 0 || pad == POSITION_PAD || (pad == TERMINAL_PAD && len == 344 && pair_bits.is_none()));
    if let Some(bits) = pair_bits {
        assert!(len == 64 && stride == 64 && off == 0 && (192..=256).contains(&bits) && pad == 0);
    }
    let mut done = 0;
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    {
        let groups = out.len() / 8;
        let dst = &mut out[..8 * groups];
        match (len, pair_bits, pad) {
            (64, Some(bits), 0) => x86::position_batch::<8, 1, true, 0>(key, data, stride, off, tag, first_id, bits, dst),
            (256, None, 0) => x86::position_batch::<32, 3, false, 0>(key, data, stride, off, tag, first_id, 256, dst),
            (344, None, 0) => x86::position_batch::<43, 3, false, 0>(key, data, stride, off, tag, first_id, 256, dst),
            (256, None, POSITION_PAD) => {
                if groups > 0 {
                    x86::position_batch_pad256(&position_pad_state(key), data, stride, off, tag, first_id, dst)
                }
            }
            _ => {}
        }
        if matches!((len, pair_bits, pad), (64, Some(_), 0) | (256 | 344, None, 0) | (256, None, POSITION_PAD)) {
            done = 8 * groups;
        }
    }
    for i in done..out.len() {
        let row = &data[i * stride + off..][..len];
        let mut h = crate::Hasher::new();
        h.update(key);
        h.update(&[0u8; POSITION_PAD][..pad]);
        if let Some(bits) = pair_bits {
            let mut trimmed = [0u8; 64];
            trimmed.copy_from_slice(row);
            for start in [24, 56] {
                let w3 = u64::from_le_bytes(trimmed[start..start + 8].try_into().unwrap()) & graded_mask(bits);
                trimmed[start..start + 8].copy_from_slice(&w3.to_le_bytes());
            }
            h.update(&trimmed);
        } else {
            h.update(row);
        }
        h.update(&[tag]).update(&(first_id + i as u32).to_le_bytes());
        out[i] = h.finalize();
    }
}

/// Raw leaf word positions in the compact transform, in authenticated order: leaf word `w` is half-slot `42 − w`.
/// Leaf words `0 ..= 9` (half-slots `42 … 33`) are zero, word 10 is the plane lane (half-slot 32), words `11 ..= 17`
/// half-slots `31 … 25`, words `18 ..= 20` the page lanes (half-slots `24 … 22`), words `30 ..= 42` half-slots `12 … 0`.
pub const TERMINAL_RAW_WORDS: [usize; 24] = [
    10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
    30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42,
];

/// Zero prefix of a terminal leaf query (`BipartiteMerkle.mchgLeafPad 0`): with the ten zero leaf words after it,
/// `key ‖ 0^24 ‖ 0^80` is one whole Keccak block, the same for every leaf ([`position_pad_state`]); the other 33 leaf
/// words and the header take two more blocks.
pub const TERMINAL_PAD: usize = 24;
/// The first leaf word outside the constant first block, and the first leaf word of the last block.
const TERMINAL_FIRST: usize = (RATE - 32 - TERMINAL_PAD) / 8;
const TERMINAL_SPLIT: usize = TERMINAL_FIRST + RATE / 8;
const _: () = {
    assert!(TERMINAL_FIRST == 10 && TERMINAL_SPLIT == 27 && TERMINAL_SPLIT + RATE / 8 - 1 == 43);
    let mut i = 0;
    while i < TERMINAL_RAW_WORDS.len() {
        assert!(TERMINAL_RAW_WORDS[i] >= TERMINAL_FIRST && TERMINAL_RAW_WORDS[i] < 43);
        i += 1;
    }
};

/// The 43-word authenticated leaf of a compact transform row (the live words at their places, zeros elsewhere).
pub fn terminal_raw_row(row: &[u8]) -> [u8; 8 * 43] {
    assert_eq!(row.len(), 8 * TERMINAL_RAW_WORDS.len());
    let mut raw = [0u8; 8 * 43];
    for (col, &w) in TERMINAL_RAW_WORDS.iter().enumerate() {
        raw[8 * w..8 * w + 8].copy_from_slice(&row[8 * col..8 * col + 8]);
    }
    raw
}

/// `out[i] = O(0^24 ‖ leaf_i ‖ tag ‖ LE32(first + i))` for the compact transform rows `compact` (the live words of
/// each 43-word leaf, [`TERMINAL_RAW_WORDS`]).
pub fn hash_terminal_live_rows(key: &[u8; 32], compact: &[u8], tag: u8, first: u32,
                               out: &mut [[u8; OUT_LEN]]) {
    let stride = 8 * TERMINAL_RAW_WORDS.len();
    assert_eq!(compact.len(), out.len().checked_mul(stride).unwrap());
    assert!(out.is_empty() || out.len() - 1 <= (u32::MAX - first) as usize);

    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    let groups = {
        let end = out.len() / 8 * 8;
        if end > 0 {
            x86::terminal_batch_pad(&position_pad_state(key), compact, tag, first, &mut out[..end]);
        }
        end
    };
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
    let groups = 0;
    for (i, dst) in out.iter_mut().enumerate().skip(groups) {
        let raw = terminal_raw_row(&compact[i * stride..][..stride]);
        let mut h = crate::Hasher::new();
        h.update(key).update(&[0u8; TERMINAL_PAD]).update(&raw);
        h.update(&[tag]).update(&(first + i as u32).to_le_bytes());
        *dst = h.finalize();
    }
}

/// Zero-copy keyed bipartite 224-bit Merkle pair hashing (`BipartiteMerkle.lean` / `CompactBCodec.lean`):
/// clears bytes `24..27` of both children (`TRIM_MASK_224`) in registers and appends `[0x01]` on even
/// `level` (`65 B` query) or `[0x02, 0x02]` on odd `level` (`66 B` query). Single Keccak permutation.
pub fn hash_pairs_keyed_bip224(key: &[u8; 32], prev: &[[u8; OUT_LEN]], level: usize, out: &mut [[u8; OUT_LEN]]) {
    let n = out.len();
    assert_eq!(prev.len(), 2 * n, "two children per parent");
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    {
        x86::hash_pairs_keyed_bip224(key, prev, level, out);
        return;
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
    {
        let pad_lane12: u64 = if level % 2 == 0 {
            u64::from_le_bytes([1, PAD_FIRST, 0, 0, 0, 0, 0, 0])
        } else {
            u64::from_le_bytes([2, 2, PAD_FIRST, 0, 0, 0, 0, 0])
        };
        let key_words: [u64; 4] = core::array::from_fn(|w| u64::from_le_bytes(key[8 * w..][..8].try_into().unwrap()));
        let data = prev.as_flattened();
        let groups = n / LANES;
        for (g, digests_out) in out[..groups * LANES]
            .as_flattened_mut()
            .as_chunks_mut::<{ LANES * OUT_LEN }>()
            .0
            .iter_mut()
            .enumerate()
        {
            let bases: [usize; LANES] = core::array::from_fn(|l| (g * LANES + l) * 64);
            let mut st: [Backend; STATE_LANES] = core::array::from_fn(|_| Backend::splat(0));
            for w in 0..4 {
                st[w] = Backend::splat(key_words[w]);
            }
            for w in 0..8 {
                let mut words = [0u64; LANES];
                let mask = if w == 3 || w == 7 { TRIM_MASK_224 } else { u64::MAX };
                for l in 0..LANES {
                    let p = bases[l] + 8 * w;
                    words[l] = u64::from_le_bytes(data[p..p + 8].try_into().unwrap()) & mask;
                }
                st[4 + w] = Backend::load(&words);
            }
            st[12] = Backend::splat(pad_lane12);
            st[RATE_LANES - 1] = Backend::splat(END_BIT);
            Backend::permute_state_first_row(&mut st);
            digests(&st, digests_out);
        }
        for i in groups * LANES..n {
            out[i] = hash_bip224_pair_scalar(key, &prev[2 * i], &prev[2 * i + 1], level);
        }
    }
}

/// The digests of [`LANES`] keyed inputs, input `l`'s message at `data[bases[l]..][..len]` (plus trailing `0x00`
/// byte when `TAG0` is true): input word `w` is key word `w` for `w < 4`, else message word `w − 4`.
#[inline(always)]
fn hash_group_keyed<const TAG0: bool>(
    key: &[u64; 4],
    data: &[u8],
    bases: &[usize; LANES],
    len: usize,
    out: &mut [u8; LANES * OUT_LEN],
) {
    let total = 4 + len / 8;
    let blocks = total / RATE_LANES;
    let pad_word = if TAG0 { u64::from(PAD_FIRST) << 8 } else { u64::from(PAD_FIRST) };
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    if blocks >= 1 && blocks <= 4 {
        // Idea 071 §2.4: keep both `st` (rate-only for `_zero_cap`) and `extra` uninitialized,
        // writing ONLY the `blocks` active extra blocks (zero stack `memset`).
        let mut st = core::mem::MaybeUninit::<[Backend; RATE_LANES]>::uninit();
        let st_ptr = st.as_mut_ptr().cast::<Backend>();
        let mut extra = core::mem::MaybeUninit::<[[Backend; RATE_LANES]; 4]>::uninit();
        let extra_ptr = extra.as_mut_ptr().cast::<Backend>();
        // SAFETY: `1 <= blocks <= 4`, all `RATE_LANES` of `st` and `extra[0..blocks]` are initialized
        // before `rf_keccak_permute8_zero_cap` reads them; `mode = 1` writes back digest lanes `0..4`.
        unsafe {
            x86::store_key4_u64(st_ptr, key);
            x86::absorb_keyed_slice_ptr(st_ptr.add(4), data, bases, RATE_LANES - 4);
            for b in 1..blocks {
                let w0 = b * RATE_LANES;
                let at: [usize; 8] = core::array::from_fn(|l| bases[l] + 8 * (w0 - 4));
                x86::absorb_keyed_slice_ptr(extra_ptr.add((b - 1) * RATE_LANES), data, &at, RATE_LANES);
            }
            let words = total - blocks * RATE_LANES;
            let last = extra_ptr.add((blocks - 1) * RATE_LANES);
            if words > 0 {
                let w0 = blocks * RATE_LANES;
                let at: [usize; 8] = core::array::from_fn(|l| bases[l] + 8 * (w0 - 4));
                x86::absorb_keyed_slice_ptr(last, data, &at, words);
            }
            if words == RATE_LANES - 1 {
                last.add(words).write(Backend::splat(pad_word | END_BIT));
            } else {
                last.add(words).write(Backend::splat(pad_word));
                let gap = (RATE_LANES - 1) - (words + 1);
                if gap > 0 {
                    x86::zero_zmm_64b(last.add(words + 1).cast(), gap);
                }
                last.add(RATE_LANES - 1).write(Backend::splat(END_BIT));
            }
            x86::rf_keccak_permute8_zero_cap(st_ptr.cast(), 1, extra_ptr.cast(), blocks, 0);
            x86::digests_head_ptr(st_ptr, out);
        }
        return;
    }
    let mut st: [Backend; STATE_LANES] = core::array::from_fn(|_| Backend::splat(0));
    // Absorb input words [w0, w1) into lanes starting at w0 mod RATE_LANES (inside one block).
    let put = |st: &mut [Backend; STATE_LANES], w0: usize, w1: usize| {
        let lane0 = w0 % RATE_LANES;
        let mut w = w0;
        while w < w1.min(4) {
            st[lane0 + w - w0] = st[lane0 + w - w0].xor(Backend::splat(key[w]));
            w += 1;
        }
        if w < w1 {
            let at: [usize; LANES] = core::array::from_fn(|l| bases[l] + 8 * (w - 4));
            absorb_keyed(st, lane0 + w - w0, data, &at, w1 - w);
        }
    };
    for b in 0..blocks {
        put(&mut st, b * RATE_LANES, (b + 1) * RATE_LANES);
        Backend::permute_state(&mut st);
    }
    let words = total - blocks * RATE_LANES;
    put(&mut st, blocks * RATE_LANES, total);
    st[words] = st[words].xor(Backend::splat(pad_word));
    st[RATE_LANES - 1] = st[RATE_LANES - 1].xor(Backend::splat(END_BIT));
    Backend::permute_state_first_row(&mut st);
    digests(&st, out);
}

cfg_select! {
    all(target_arch = "x86_64", target_feature = "avx512f") => {
        use x86::absorb_keyed;
    }
    _ => {
        /// XOR `count` little-endian words of every input, input `l`'s from byte `at[l]` of `data`, into
        /// `st[lane0..lane0 + count]`.
        #[inline(always)]
        fn absorb_keyed(st: &mut [Backend; STATE_LANES], lane0: usize, data: &[u8], at: &[usize; LANES], count: usize) {
            for (j, lane) in st[lane0..lane0 + count].iter_mut().enumerate() {
                *lane = lane.xor(Backend::load(&core::array::from_fn::<u64, LANES, _>(|l| {
                    u64::from_le_bytes(*data[at[l] + 8 * j..].first_chunk().unwrap())
                })));
            }
        }
    }
}

/// Load `n < 8` little-endian bytes from `src` into a `u64` without stack `[0u8; 8]` + `callq memcpy`.
#[inline(always)]
fn load_le_partial(src: &[u8], n: usize) -> u64 {
    debug_assert!(n < 8 && src.len() >= n);
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw", target_feature = "avx512vl"))]
    {
        use core::arch::x86_64::{_mm_cvtsi128_si64, _mm_maskz_loadu_epi8};
        let mask = (1u16 << n) - 1;
        // SAFETY: `mask` only enables loads for bytes `0..n` inside `src`, and avx512bw+vl are enabled.
        unsafe { _mm_cvtsi128_si64(_mm_maskz_loadu_epi8(mask, src.as_ptr().cast())) as u64 }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512bw", target_feature = "avx512vl")))]
    {
        let mut w = 0u64;
        let mut off = 0usize;
        if n & 4 != 0 {
            w |= u64::from(u32::from_le_bytes([src[0], src[1], src[2], src[3]]));
            off = 4;
        }
        if n & 2 != 0 {
            w |= u64::from(u16::from_le_bytes([src[off], src[off + 1]])) << (8 * off);
            off += 2;
        }
        if n & 1 != 0 {
            w |= u64::from(src[off]) << (8 * off);
        }
        w
    }
}

/// The first `n < 8` bytes of every input from byte `at` on, as a little-endian word.
#[inline(always)]
fn word(inputs: &[u8], len: usize, at: usize, n: usize) -> Backend {
    Backend::load(&core::array::from_fn::<u64, LANES, _>(|l| {
        load_le_partial(&inputs[l * len + at..][..n], n)
    }))
}

cfg_select! {
    all(target_arch = "x86_64", target_feature = "avx512f") => {
        use x86::{absorb, digests};
    }
    target_arch = "aarch64" => {
        use arm::{absorb, digests};
    }
    _ => {
        /// XOR the `words` little-endian words of every input from byte `at` on into `st[..words]`.
        #[inline(always)]
        fn absorb(st: &mut [Backend; STATE_LANES], inputs: &[u8], len: usize, at: usize, words: usize) {
            for (w, lane) in st[..words].iter_mut().enumerate() {
                *lane = lane.xor(Backend::load(&core::array::from_fn::<u64, LANES, _>(|l| {
                    u64::from_le_bytes(*inputs[l * len + at + 8 * w..].first_chunk().unwrap())
                })));
            }
        }

        /// Every input's digest, the first [`OUT_LEN`] bytes of its state, input `l`'s at `out[l * OUT_LEN..]`.
        #[inline(always)]
        fn digests(st: &[Backend; STATE_LANES], out: &mut [u8; LANES * OUT_LEN]) {
            let mut words = [[0u64; LANES]; OUT_LEN / 8];
            for (lane, words) in st.iter().zip(&mut words) {
                lane.store(words);
            }
            for (l, digest) in out.as_chunks_mut::<OUT_LEN>().0.iter_mut().enumerate() {
                for (w, bytes) in digest.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                    *bytes = words[w][l].to_le_bytes();
                }
            }
        }
    }
}

/// The first 128 bits of the digest, little endian, of `template`'s input with `values[i]` XORed into its lanes `at`
/// and `at + 1`, into `out[i]`, [`LANES`] values at a time. `template` is that input's
/// [`final_state`](crate::final_state) with those 16 bytes zero, so a value costs one permutation.
pub fn digest_halves_from(template: &[u64; STATE_LANES], at: usize, values: &[u128], out: &mut [u128]) {
    // The final block ends in padding, so the value stops before its last lane.
    assert!(at + 2 < RATE_LANES && values.len() == out.len());
    let (groups, rest) = values.as_chunks::<LANES>();
    for (values, out) in groups.iter().zip(out.as_chunks_mut::<LANES>().0) {
        let mut st: [Backend; STATE_LANES] = core::array::from_fn(|i| Backend::splat(template[i]));
        for (j, shift) in [(0, 0), (1, 64)] {
            st[at + j] = st[at + j].xor(Backend::load(&values.map(|v| (v >> shift) as u64)));
        }
        Backend::permute_state_first_row(&mut st);
        let mut words = [[0u64; LANES]; 2];
        st[0].store(&mut words[0]);
        st[1].store(&mut words[1]);
        *out = core::array::from_fn(|l| u128::from(words[0][l]) | u128::from(words[1][l]) << 64);
    }
    for (&value, out) in rest.iter().zip(&mut out[values.len() - rest.len()..]) {
        let mut state = *template;
        state[at] ^= value as u64;
        state[at + 1] ^= (value >> 64) as u64;
        keccak_f(&mut state);
        *out = u128::from(state[0]) | u128::from(state[1]) << 64;
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
pub use x86::{digest8_tree_items, digest8_tree_nodes, permute8_tree_items, permute8_tree_nodes};

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
mod x86 {
    use super::Lane;
    #[cfg(target_feature = "avx512f")]
    use crate::{END_BIT, OUT_LEN, PAD_FIRST, RATE_LANES, STATE_LANES};
    use core::arch::x86_64::*;

    /// Four states in a YMM register. No 64-bit rotate before AVX-512, so a rotation is a shift pair.
    #[cfg(not(target_feature = "avx512f"))]
    #[derive(Clone, Copy)]
    pub(super) struct Avx2(__m256i);

    #[cfg(not(target_feature = "avx512f"))]
    impl Lane for Avx2 {
        const WIDTH: usize = 4;

        #[inline(always)]
        fn load(src: &[u64]) -> Self {
            let src: &[u64; 4] = src.try_into().unwrap();
            // SAFETY: the module's cfg enables avx2, and `src` is 32 readable bytes.
            Self(unsafe { _mm256_loadu_si256(src.as_ptr().cast()) })
        }
        #[inline(always)]
        fn store(self, dst: &mut [u64]) {
            let dst: &mut [u64; 4] = dst.try_into().unwrap();
            // SAFETY: the module's cfg enables avx2, and `dst` is 32 writable bytes.
            unsafe { _mm256_storeu_si256(dst.as_mut_ptr().cast(), self.0) }
        }
        #[inline(always)]
        fn splat(x: u64) -> Self {
            // SAFETY: the module's cfg enables avx2.
            Self(unsafe { _mm256_set1_epi64x(x as i64) })
        }
        #[inline(always)]
        fn xor(self, o: Self) -> Self {
            // SAFETY: the module's cfg enables avx2.
            Self(unsafe { _mm256_xor_si256(self.0, o.0) })
        }
        #[inline(always)]
        fn rotl<const N: i32>(self) -> Self {
            if N == 0 {
                return self;
            }
            // SAFETY: the module's cfg enables avx2.
            unsafe {
                let l = if N == 1 {
                    _mm256_add_epi64(self.0, self.0)
                } else {
                    _mm256_sll_epi64(self.0, _mm_cvtsi32_si128(N))
                };
                let r = _mm256_srl_epi64(self.0, _mm_cvtsi32_si128(64 - N));
                Self(_mm256_or_si256(l, r))
            }
        }
        #[inline(always)]
        fn chi(a: Self, b: Self, c: Self) -> Self {
            // SAFETY: the module's cfg enables avx2.
            Self(unsafe { _mm256_xor_si256(a.0, _mm256_andnot_si256(b.0, c.0)) })
        }
    }

    /// Eight states in a ZMM register, with a native rotate and `vpternlogq` for χ and the column parity.
    #[cfg(target_feature = "avx512f")]
    #[repr(transparent)]
    #[derive(Clone, Copy)]
    pub(super) struct Avx512(__m512i);

    #[cfg(target_feature = "avx512f")]
    #[inline(always)]
    pub(super) fn siblings(a: Avx512, b: Avx512) -> (Avx512, Avx512) {
        // SAFETY: only compiled on the AVX-512F tiers. Each selector indexes
        // the concatenation of the two packets, with low lanes first.
        unsafe {
            let even = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
            let odd = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
            (
                Avx512(_mm512_permutex2var_epi64(a.0, even, b.0)),
                Avx512(_mm512_permutex2var_epi64(a.0, odd, b.0)),
            )
        }
    }

    #[cfg(target_feature = "avx512f")]
    core::arch::global_asm!(include_str!("keccak_avx512.s"), options(att_syntax, raw));

    #[cfg(target_feature = "avx512f")]
    unsafe extern "C" {
        pub(super) fn rf_keccak_permute8(
            st: *mut u64,
            mode: u32,
            extra_blocks: *const u64,
            n_extra: usize,
            mask: u64,
        ) -> u32;
        pub(super) fn rf_keccak_permute8_zero_cap(
            st: *mut u64,
            mode: u32,
            extra_blocks: *const u64,
            n_extra: usize,
            mask: u64,
        ) -> u32;
        // Return the number of groups scanned in bits 8 and above and the
        // hit mask of the final group in bits 0..7.
        pub(super) fn rf_keccak_aligned_pow_scan(
            template_pre: *const u64,
            at: usize,
            nonce_lo: u64,
            mask: u64,
            groups: u32,
        ) -> u32;
    }

    #[cfg(target_feature = "avx512f")]
    #[inline(always)]
    pub(super) fn pow_pretransform(template: &[u64; STATE_LANES]) -> [u64; STATE_LANES] {
        let c: [u64; 5] = core::array::from_fn(|x| {
            template[x] ^ template[x + 5] ^ template[x + 10] ^ template[x + 15] ^ template[x + 20]
        });
        let d: [u64; 5] = core::array::from_fn(|x| c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1));
        core::array::from_fn(|i| (template[i] ^ d[i % 5]).rotate_left(crate::RHO[i]))
    }

    #[cfg(target_feature = "avx512f")]
    impl Lane for Avx512 {
        const WIDTH: usize = 8;

        #[inline(always)]
        fn permute_state(a: &mut [Self; STATE_LANES]) {
            unsafe {
                rf_keccak_permute8(a.as_mut_ptr().cast(), 0, core::ptr::null(), 0, 0);
            }
        }
        #[inline(always)]
        fn permute_state_first_row(a: &mut [Self; STATE_LANES]) {
            unsafe {
                rf_keccak_permute8(a.as_mut_ptr().cast(), 1, core::ptr::null(), 0, 0);
            }
        }

        #[inline(always)]
        fn load(src: &[u64]) -> Self {
            let src: &[u64; 8] = src.try_into().unwrap();
            // SAFETY: the module's cfg enables avx512f, and `src` is 64 readable bytes.
            Self(unsafe { _mm512_loadu_si512(src.as_ptr().cast()) })
        }
        #[inline(always)]
        fn store(self, dst: &mut [u64]) {
            let dst: &mut [u64; 8] = dst.try_into().unwrap();
            // SAFETY: the module's cfg enables avx512f, and `dst` is 64 writable bytes.
            unsafe { _mm512_storeu_si512(dst.as_mut_ptr().cast(), self.0) }
        }
        #[inline(always)]
        fn splat(x: u64) -> Self {
            // SAFETY: the module's cfg enables avx512f.
            Self(unsafe { _mm512_set1_epi64(x as i64) })
        }
        #[inline(always)]
        fn xor(self, o: Self) -> Self {
            // SAFETY: the module's cfg enables avx512f.
            Self(unsafe { _mm512_xor_si512(self.0, o.0) })
        }
        #[inline(always)]
        fn rotl<const N: i32>(self) -> Self {
            // SAFETY: the module's cfg enables avx512f.
            Self(unsafe { _mm512_rol_epi64::<N>(self.0) })
        }
        #[inline(always)]
        fn chi(a: Self, b: Self, c: Self) -> Self {
            // The truth table of `a ^ (!b & c)` over (a, b, c) = (0xF0, 0xCC, 0xAA).
            // SAFETY: the module's cfg enables avx512f.
            Self(unsafe { _mm512_ternarylogic_epi64::<0xD2>(a.0, b.0, c.0) })
        }
        #[inline(always)]
        fn xor5(a: Self, b: Self, c: Self, d: Self, e: Self) -> Self {
            // SAFETY: the module's cfg enables avx512f.
            unsafe {
                let t = _mm512_ternarylogic_epi64::<0x96>(a.0, b.0, c.0);
                Self(_mm512_ternarylogic_epi64::<0x96>(t, d.0, e.0))
            }
        }
    }

    /// The generic `absorb` on eight inputs: each input's words in rows of eight, transposed into one register per
    /// word.
    #[cfg(target_feature = "avx512f")]
    #[inline(always)]
    pub(super) fn absorb(st: &mut [Avx512; STATE_LANES], inputs: &[u8], len: usize, at: usize, words: usize) {
        assert!(words <= RATE_LANES && at + 8 * words <= len);
        for g in 0..words.div_ceil(8) {
            let n = (words - 8 * g).min(8);
            let rows: [__m512i; 8] = core::array::from_fn(|l| {
                let row = &inputs[l * len + at + 64 * g..][..8 * n];
                // SAFETY: the module's cfg enables avx512f, and the mask reads the row's `n` words and no others.
                unsafe { _mm512_maskz_loadu_epi64(((1u32 << n) - 1) as __mmask8, row.as_ptr().cast()) }
            });
            for (lane, col) in st[8 * g..8 * g + n].iter_mut().zip(transpose8(rows)) {
                *lane = lane.xor(Avx512(col));
            }
        }
    }

    #[cfg(target_feature = "avx512f")]
    #[inline(always)]
    pub(super) unsafe fn absorb_block_ptr(dst: *mut Avx512, inputs: &[u8], len: usize, at: usize, words: usize) {
        assert!(words <= RATE_LANES && at + 8 * words <= len);
        for g in 0..words.div_ceil(8) {
            let n = (words - 8 * g).min(8);
            let rows: [__m512i; 8] = core::array::from_fn(|l| {
                let row = &inputs[l * len + at + 64 * g..][..8 * n];
                // SAFETY: caller guarantees `dst` has `words` writable lanes; avx512f is enabled.
                unsafe { _mm512_maskz_loadu_epi64(((1u32 << n) - 1) as __mmask8, row.as_ptr().cast()) }
            });
            for (i, col) in transpose8(rows).into_iter().take(n).enumerate() {
                unsafe { dst.add(8 * g + i).write(Avx512(col)) };
            }
        }
    }

    #[cfg(target_feature = "avx512f")]
    #[inline(always)]
    pub(super) unsafe fn absorb_keyed_slice_ptr(dst: *mut Avx512, data: &[u8], at: &[usize; 8], count: usize) {
        assert!(count <= RATE_LANES && at.iter().all(|&a| a + 8 * count <= data.len()));
        for g in 0..count.div_ceil(8) {
            let n = (count - 8 * g).min(8);
            let rows: [__m512i; 8] = core::array::from_fn(|l| {
                let row = &data[at[l] + 64 * g..][..8 * n];
                // SAFETY: caller guarantees `dst` has `count` writable lanes; avx512f is enabled.
                unsafe { _mm512_maskz_loadu_epi64(((1u32 << n) - 1) as __mmask8, row.as_ptr().cast()) }
            });
            for (i, col) in transpose8(rows).into_iter().take(n).enumerate() {
                unsafe { dst.add(8 * g + i).write(Avx512(col)) };
            }
        }
    }

    /// lvm6 (H4): `absorb_keyed` on eight inputs at their own byte offsets: rows of eight words, transposed into one
    /// register per word.
    #[cfg(target_feature = "avx512f")]
    #[inline(always)]
    pub(super) fn absorb_keyed(st: &mut [Avx512; STATE_LANES], lane0: usize, data: &[u8], at: &[usize; 8], count: usize) {
        assert!(lane0 + count <= RATE_LANES && at.iter().all(|&a| a + 8 * count <= data.len()));
        for g in 0..count.div_ceil(8) {
            let n = (count - 8 * g).min(8);
            let rows: [__m512i; 8] = core::array::from_fn(|l| {
                let row = &data[at[l] + 64 * g..][..8 * n];
                // SAFETY: the module's cfg enables avx512f, and the mask reads the row's `n` words and no others.
                unsafe { _mm512_maskz_loadu_epi64(((1u32 << n) - 1) as __mmask8, row.as_ptr().cast()) }
            });
            for (lane, col) in st[lane0 + 8 * g..lane0 + 8 * g + n].iter_mut().zip(transpose8(rows)) {
                *lane = lane.xor(Avx512(col));
            }
        }
    }

    /// The generic `digests` on eight inputs: 12-instruction 4×8 transpose of the four digest lanes.
    #[cfg(target_feature = "avx512f")]
    #[inline(always)]
    pub(super) fn digests(st: &[Avx512; STATE_LANES], out: &mut [u8; 8 * OUT_LEN]) {
        digests_head(&st[..4], out);
    }

    /// 12-instruction 4×8 transpose of four digest lanes into eight consecutive 32-byte digests.
    #[cfg(target_feature = "avx512f")]
    #[inline(always)]
    fn digests_head(st: &[Avx512], out: &mut [u8; 8 * OUT_LEN]) {
        debug_assert!(st.len() >= 4);
        // SAFETY: `st.len() >= 4` so `st.as_ptr()` has 4 readable `Avx512` lanes.
        unsafe { digests_head_ptr(st.as_ptr(), out) }
    }

    /// Raw-pointer version of [`digests_head`] for `MaybeUninit` state buffers (avoids creating a shared slice
    /// over potentially uninitialized trailing lanes).
    #[cfg(target_feature = "avx512f")]
    #[inline(always)]
    pub(super) unsafe fn digests_head_ptr(st: *const Avx512, out: &mut [u8; 8 * OUT_LEN]) {
        // SAFETY: the module's cfg enables avx512f, caller guarantees 4 readable `Avx512` lanes at `st`,
        // and `out` is 256 writable bytes.
        unsafe {
            let (r0, r1, r2, r3) = ((*st).0, (*st.add(1)).0, (*st.add(2)).0, (*st.add(3)).0);
            let a0 = _mm512_unpacklo_epi64(r0, r1);
            let a1 = _mm512_unpackhi_epi64(r0, r1);
            let a2 = _mm512_unpacklo_epi64(r2, r3);
            let a3 = _mm512_unpackhi_epi64(r2, r3);
            let t0 = _mm512_shuffle_i64x2::<0x44>(a0, a2);
            let t1 = _mm512_shuffle_i64x2::<0xEE>(a0, a2);
            let t2 = _mm512_shuffle_i64x2::<0x44>(a1, a3);
            let t3 = _mm512_shuffle_i64x2::<0xEE>(a1, a3);
            let ptr = out.as_mut_ptr();
            _mm512_storeu_si512(ptr.cast(), _mm512_shuffle_i64x2::<0x88>(t0, t2));
            _mm512_storeu_si512(ptr.add(64).cast(), _mm512_shuffle_i64x2::<0xDD>(t0, t2));
            _mm512_storeu_si512(ptr.add(128).cast(), _mm512_shuffle_i64x2::<0x88>(t1, t3));
            _mm512_storeu_si512(ptr.add(192).cast(), _mm512_shuffle_i64x2::<0xDD>(t1, t3));
        }
    }

    /// Inline 4x-unrolled AVX-512 zeroing with an empty asm memory barrier so LLVM LoopIdiomRecognize
    /// cannot lower it to `vzeroupper; callq memset`.
    #[cfg(target_feature = "avx512f")]
    #[inline(always)]
    pub(super) unsafe fn zero_zmm_64b(mut ptr: *mut __m512i, mut count: usize) {
        // SAFETY: caller guarantees `count` writable 64-byte lanes at `ptr`; avx512f is enabled.
        unsafe {
            let z = _mm512_setzero_si512();
            while count >= 4 {
                _mm512_storeu_si512(ptr, z);
                _mm512_storeu_si512(ptr.add(1), z);
                _mm512_storeu_si512(ptr.add(2), z);
                _mm512_storeu_si512(ptr.add(3), z);
                core::arch::asm!("", options(nostack, preserves_flags));
                ptr = ptr.add(4);
                count -= 4;
            }
            while count > 0 {
                _mm512_storeu_si512(ptr, z);
                core::arch::asm!("", options(nostack, preserves_flags));
                ptr = ptr.add(1);
                count -= 1;
            }
        }
    }

    /// Explicit 4-ZMM keyed prefix store (keeps `k0..k3` live in ZMM registers and prevents LLVM from
    /// lowering `buf[..4].copy_from_slice(&key_v)` into a 256-byte `vzeroupper; callq memcpy`).
    #[cfg(target_feature = "avx512f")]
    #[inline(always)]
    unsafe fn store_key4(dst: *mut Avx512, k0: __m512i, k1: __m512i, k2: __m512i, k3: __m512i) {
        // SAFETY: caller guarantees 4 writable `Avx512` lanes at `dst`; avx512f is enabled.
        unsafe {
            let p = dst.cast::<__m512i>();
            _mm512_storeu_si512(p, k0);
            _mm512_storeu_si512(p.add(1), k1);
            _mm512_storeu_si512(p.add(2), k2);
            _mm512_storeu_si512(p.add(3), k3);
            core::arch::asm!("", options(nostack, preserves_flags));
        }
    }

    #[cfg(target_feature = "avx512f")]
    #[inline(always)]
    pub(super) unsafe fn store_key4_u64(dst: *mut Avx512, key: &[u64; 4]) {
        // SAFETY: caller guarantees 4 writable `Avx512` lanes at `dst`; avx512f is enabled.
        unsafe {
            store_key4(
                dst,
                Avx512::splat(key[0]).0,
                Avx512::splat(key[1]).0,
                Avx512::splat(key[2]).0,
                Avx512::splat(key[3]).0,
            );
        }
    }

    /// Const-count transposed load of `COUNT` 64-bit words across 8 keyed inputs directly into raw
    /// `MaybeUninit`-backed storage `dst`, avoiding `transpose8` on 1- and 2-word tails and using
    /// unmasked full loads for 8-word chunks.
    #[cfg(target_feature = "avx512f")]
    #[inline(always)]
    pub(super) unsafe fn absorb_keyed_const_ptr<const COUNT: usize>(
        dst: *mut Avx512,
        data: *const u8,
        bases: &[usize; 8],
        byte_off: usize,
    ) {
        let mut done = 0usize;
        while COUNT - done >= 8 {
            let off = byte_off + 8 * done;
            // SAFETY: caller guarantees every `bases[l] + byte_off + 8 * COUNT <= data.len()` and `dst` has `COUNT` lanes.
            let rows: [__m512i; 8] = core::array::from_fn(|l| unsafe {
                _mm512_loadu_si512(data.add(bases[l] + off).cast())
            });
            let cols = transpose8(rows);
            for (i, col) in cols.into_iter().enumerate() {
                unsafe { dst.add(done + i).write(Avx512(col)) };
            }
            done += 8;
        }
        let rem = COUNT - done;
        let off = byte_off + 8 * done;
        match rem {
            0 => {}
            1 => {
                // SAFETY: caller guarantees bounds; x86_64 is little-endian.
                let w: [u64; 8] = core::array::from_fn(|l| unsafe {
                    data.add(bases[l] + off).cast::<u64>().read_unaligned()
                });
                unsafe { dst.add(done).write(Avx512(_mm512_loadu_si512(w.as_ptr().cast()))) };
            }
            2 => {
                // SAFETY: caller guarantees bounds; AVX-512F is enabled at compile time.
                unsafe {
                    let p0 = _mm_loadu_si128(data.add(bases[0] + off).cast());
                    let p1 = _mm_loadu_si128(data.add(bases[1] + off).cast());
                    let p2 = _mm_loadu_si128(data.add(bases[2] + off).cast());
                    let p3 = _mm_loadu_si128(data.add(bases[3] + off).cast());
                    let p4 = _mm_loadu_si128(data.add(bases[4] + off).cast());
                    let p5 = _mm_loadu_si128(data.add(bases[5] + off).cast());
                    let p6 = _mm_loadu_si128(data.add(bases[6] + off).cast());
                    let p7 = _mm_loadu_si128(data.add(bases[7] + off).cast());
                    let lo01 = _mm_unpacklo_epi64(p0, p1);
                    let hi01 = _mm_unpackhi_epi64(p0, p1);
                    let lo23 = _mm_unpacklo_epi64(p2, p3);
                    let hi23 = _mm_unpackhi_epi64(p2, p3);
                    let lo45 = _mm_unpacklo_epi64(p4, p5);
                    let hi45 = _mm_unpackhi_epi64(p4, p5);
                    let lo67 = _mm_unpacklo_epi64(p6, p7);
                    let hi67 = _mm_unpackhi_epi64(p6, p7);
                    let v0 = _mm512_inserti32x4::<3>(
                        _mm512_inserti32x4::<2>(
                            _mm512_inserti32x4::<1>(_mm512_castsi128_si512(lo01), lo23),
                            lo45,
                        ),
                        lo67,
                    );
                    let v1 = _mm512_inserti32x4::<3>(
                        _mm512_inserti32x4::<2>(
                            _mm512_inserti32x4::<1>(_mm512_castsi128_si512(hi01), hi23),
                            hi45,
                        ),
                        hi67,
                    );
                    dst.add(done).write(Avx512(v0));
                    dst.add(done + 1).write(Avx512(v1));
                }
            }
            _ => {
                let mask = ((1u32 << rem) - 1) as __mmask8;
                // SAFETY: caller guarantees bounds and the mask reads only `rem` words.
                let rows: [__m512i; 8] = core::array::from_fn(|l| unsafe {
                    _mm512_maskz_loadu_epi64(mask, data.add(bases[l] + off).cast())
                });
                let cols = transpose8(rows);
                for i in 0..rem {
                    unsafe { dst.add(done + i).write(Avx512(cols[i])) };
                }
            }
        }
    }

    /// Const-specialized single-block keyed hashing (`4 + MSG_WORDS < RATE_LANES`).
    #[cfg(target_feature = "avx512f")]
    #[inline(never)]
    pub(super) fn hash_many_keyed_1block<const LEN: usize, const MSG_WORDS: usize, const TAG0: bool>(
        key: &[u8; 32],
        data: &[u8],
        stride: usize,
        off: usize,
        out: &mut [[u8; OUT_LEN]],
    ) {
        const {
            assert!(LEN == 8 * MSG_WORDS);
            assert!(4 + MSG_WORDS < RATE_LANES);
        }
        let n = out.len();
        let groups = n / 8;
        let k0 = Avx512::splat(u64::from_le_bytes(key[0..8].try_into().unwrap())).0;
        let k1 = Avx512::splat(u64::from_le_bytes(key[8..16].try_into().unwrap())).0;
        let k2 = Avx512::splat(u64::from_le_bytes(key[16..24].try_into().unwrap())).0;
        let k3 = Avx512::splat(u64::from_le_bytes(key[24..32].try_into().unwrap())).0;
        let pad_word = if TAG0 { u64::from(PAD_FIRST) << 8 } else { u64::from(PAD_FIRST) };
        let pad_first = Avx512::splat(pad_word);
        let end_bit = Avx512::splat(END_BIT);
        let pad_both = Avx512::splat(pad_word | END_BIT);
        let data_ptr = data.as_ptr();
        let mut st = core::mem::MaybeUninit::<[Avx512; RATE_LANES]>::uninit();
        let st_ptr = st.as_mut_ptr().cast::<Avx512>();
        // Initialize ONLY the trailing padding lanes `4 + MSG_WORDS .. RATE_LANES` once before the loop;
        // `st[0..4 + MSG_WORDS]` is fully overwritten on every iteration.
        unsafe {
            if 4 + MSG_WORDS == RATE_LANES - 1 {
                st_ptr.add(RATE_LANES - 1).write(pad_both);
            } else {
                st_ptr.add(4 + MSG_WORDS).write(pad_first);
                let gap = (RATE_LANES - 1) - (4 + MSG_WORDS + 1);
                if gap > 0 {
                    zero_zmm_64b(st_ptr.add(4 + MSG_WORDS + 1).cast(), gap);
                }
                st_ptr.add(RATE_LANES - 1).write(end_bit);
            }
        }
        let mut bases: [usize; 8] = core::array::from_fn(|l| l * stride + off);
        let step8 = 8 * stride;
        for digests_out in out[..groups * 8]
            .as_flattened_mut()
            .as_chunks_mut::<{ 8 * OUT_LEN }>()
            .0
            .iter_mut()
        {
            // SAFETY: caller asserted `(n - 1) * stride + off + LEN <= data.len()`.
            // All `RATE_LANES` entries are initialized before `rf_keccak_permute8_zero_cap` reads them.
            unsafe {
                store_key4(st_ptr, k0, k1, k2, k3);
                if LEN == 64 && stride == 64 && off == 0 {
                    let p = data_ptr.add(bases[0]);
                    let rows: [__m512i; 8] = core::array::from_fn(|l| _mm512_loadu_si512(p.add(64 * l).cast()));
                    for (i, col) in transpose8(rows).into_iter().enumerate() {
                        st_ptr.add(4 + i).write(Avx512(col));
                    }
                } else {
                    absorb_keyed_const_ptr::<MSG_WORDS>(st_ptr.add(4), data_ptr, &bases, 0);
                }
                rf_keccak_permute8_zero_cap(st_ptr.cast(), 1, core::ptr::null(), 0, 0);
                digests_head_ptr(st_ptr, digests_out);
            }
            for b in &mut bases {
                *b += step8;
            }
        }
        if groups * 8 < n {
            super::hash_tail_keyed::<TAG0>(key, data, stride, off, LEN, groups * 8, out);
        }
    }

    /// Const-specialized multi-block keyed hashing (`EXTRA_BLOCKS >= 1`).
    /// Transposes all `MSG_WORDS` message words contiguously in 8-word chunks into a single flat
    /// `MaybeUninit<[Avx512; BUF_LANES]>` buffer (`buf[0..17]` = initial block, `buf[17..]` = `EXTRA_BLOCKS`
    /// rate blocks), initializing ONLY the trailing padding gap once before the loop and storing `key` via
    /// 4 register-resident ZMM stores (zero `memset`, zero `memcpy`, zero `vzeroupper`).
    #[cfg(target_feature = "avx512f")]
    #[inline(never)]
    pub(super) fn hash_many_keyed_multi<
        const LEN: usize,
        const MSG_WORDS: usize,
        const EXTRA_BLOCKS: usize,
        const TAIL_WORDS: usize,
        const BUF_LANES: usize,
        const TAG0: bool,
    >(
        key: &[u8; 32],
        data: &[u8],
        stride: usize,
        off: usize,
        out: &mut [[u8; OUT_LEN]],
    ) {
        const {
            assert!(EXTRA_BLOCKS >= 1 && TAIL_WORDS < RATE_LANES);
            assert!(LEN == 8 * MSG_WORDS);
            assert!(4 + MSG_WORDS == EXTRA_BLOCKS * RATE_LANES + TAIL_WORDS);
            assert!(BUF_LANES == (1 + EXTRA_BLOCKS) * RATE_LANES);
        }
        let n = out.len();
        let groups = n / 8;
        let k0 = Avx512::splat(u64::from_le_bytes(key[0..8].try_into().unwrap())).0;
        let k1 = Avx512::splat(u64::from_le_bytes(key[8..16].try_into().unwrap())).0;
        let k2 = Avx512::splat(u64::from_le_bytes(key[16..24].try_into().unwrap())).0;
        let k3 = Avx512::splat(u64::from_le_bytes(key[24..32].try_into().unwrap())).0;
        let pad_word = if TAG0 { u64::from(PAD_FIRST) << 8 } else { u64::from(PAD_FIRST) };
        let pad_first = Avx512::splat(pad_word);
        let end_bit = Avx512::splat(END_BIT);
        let pad_both = Avx512::splat(pad_word | END_BIT);
        let data_ptr = data.as_ptr();
        let mut buf = core::mem::MaybeUninit::<[Avx512; BUF_LANES]>::uninit();
        let buf_ptr = buf.as_mut_ptr().cast::<Avx512>();
        let last_start = EXTRA_BLOCKS * RATE_LANES;
        // Initialize ONLY `buf[last_start + TAIL_WORDS .. BUF_LANES]` once before the loop;
        // `buf[0..last_start + TAIL_WORDS]` (`= buf[0..4 + MSG_WORDS]`) is fully written every iteration.
        unsafe {
            if TAIL_WORDS == RATE_LANES - 1 {
                buf_ptr.add(BUF_LANES - 1).write(pad_both);
            } else {
                buf_ptr.add(last_start + TAIL_WORDS).write(pad_first);
                let gap = (BUF_LANES - 1) - (last_start + TAIL_WORDS + 1);
                if gap > 0 {
                    zero_zmm_64b(buf_ptr.add(last_start + TAIL_WORDS + 1).cast(), gap);
                }
                buf_ptr.add(BUF_LANES - 1).write(end_bit);
            }
        }
        let mut bases: [usize; 8] = core::array::from_fn(|l| l * stride + off);
        let step8 = 8 * stride;
        let aligned_368 = LEN == 368 && off >= 16;
        let aligned_464 = LEN == 464 && off >= 48 && (stride & 63) == 0;
        let aligned_480 = LEN == 480 && off >= 32 && (stride & 63) == 0;
        for digests_out in out[..groups * 8]
            .as_flattened_mut()
            .as_chunks_mut::<{ 8 * OUT_LEN }>()
            .0
            .iter_mut()
        {
            // SAFETY: caller asserted `(n - 1) * stride + off + LEN <= data.len()`.
            // All `BUF_LANES` entries are initialized before `rf_keccak_permute8_zero_cap` reads them.
            unsafe {
                store_key4(buf_ptr, k0, k1, k2, k3);
                if aligned_368 {
                    // P17S L0 rows have `stride = 384` (64B-aligned) and `off = 16`: read 6 full aligned 64B cache lines
                    // starting at `bases[l] - 16` (zero cache-line splits, zero masked loads) and discard the 2 pad words.
                    let rows0: [__m512i; 8] = core::array::from_fn(|l| {
                        _mm512_loadu_si512(data_ptr.add(bases[l] - 16).cast())
                    });
                    let cols0 = transpose8(rows0);
                    for i in 0..6 {
                        buf_ptr.add(4 + i).write(Avx512(cols0[2 + i]));
                    }
                    absorb_keyed_const_ptr::<40>(buf_ptr.add(10), data_ptr, &bases, 48);
                } else if aligned_464 {
                    // CONV-CROWN-24 / CONV-SIZE-25b L0 rows have `stride = 512` (64B-aligned) and `off = 48` (6 pad words):
                    // read 1 full aligned 64B cache line at `bases[l] - 48`, keep words [6..8], then 7 full aligned 64B
                    // cache lines (`56` words) starting at `bases[l] + 16`. ZERO cache-line splits, ZERO masked loads!
                    let rows0: [__m512i; 8] = core::array::from_fn(|l| {
                        _mm512_loadu_si512(data_ptr.add(bases[l] - 48).cast())
                    });
                    let cols0 = transpose8(rows0);
                    buf_ptr.add(4).write(Avx512(cols0[6]));
                    buf_ptr.add(5).write(Avx512(cols0[7]));
                    absorb_keyed_const_ptr::<56>(buf_ptr.add(6), data_ptr, &bases, 16);
                } else if aligned_480 {
                    // 60-lane Shape-B L0 rows have `stride = 512` (64B-aligned) and `off = 32` (4 pad words):
                    // read 1 full aligned 64B cache line at `bases[l] - 32`, keep words [4..8], then 7 full aligned 64B
                    // cache lines (`56` words) starting at `bases[l] + 32`. ZERO cache-line splits, ZERO masked loads!
                    let rows0: [__m512i; 8] = core::array::from_fn(|l| {
                        _mm512_loadu_si512(data_ptr.add(bases[l] - 32).cast())
                    });
                    let cols0 = transpose8(rows0);
                    for i in 0..4 {
                        buf_ptr.add(4 + i).write(Avx512(cols0[4 + i]));
                    }
                    absorb_keyed_const_ptr::<56>(buf_ptr.add(8), data_ptr, &bases, 32);
                } else {
                    absorb_keyed_const_ptr::<MSG_WORDS>(buf_ptr.add(4), data_ptr, &bases, 0);
                }
                rf_keccak_permute8_zero_cap(
                    buf_ptr.cast(),
                    1,
                    buf_ptr.add(RATE_LANES).cast(),
                    EXTRA_BLOCKS,
                    0,
                );
                digests_head_ptr(buf_ptr, digests_out);
            }
            for b in &mut bases {
                *b += step8;
            }
        }
        if groups * 8 < n {
            super::hash_tail_keyed::<TAG0>(key, data, stride, off, LEN, groups * 8, out);
        }
    }

    /// AVX-512 zero-copy keyed Merkle pair hashing with in-register 29-byte / 228-bit child trimming and
    /// zero-cap Round 0 (zero `memset`, zero `memcpy`, zero `vzeroupper`).
    #[cfg(target_feature = "avx512f")]
    pub(super) fn hash_pairs_keyed_trimmed(key: &[u8; 32], prev: &[[u8; OUT_LEN]], out: &mut [[u8; OUT_LEN]]) {
        const TRIM_MASK: u64 = super::super_trim_mask();
        let n = out.len();
        let groups = n / 8;
        let k0 = Avx512::splat(u64::from_le_bytes(key[0..8].try_into().unwrap())).0;
        let k1 = Avx512::splat(u64::from_le_bytes(key[8..16].try_into().unwrap())).0;
        let k2 = Avx512::splat(u64::from_le_bytes(key[16..24].try_into().unwrap())).0;
        let k3 = Avx512::splat(u64::from_le_bytes(key[24..32].try_into().unwrap())).0;
        let pad_first = Avx512::splat(u64::from(PAD_FIRST));
        let end_bit = Avx512::splat(END_BIT);
        // SAFETY: the module's cfg enables avx512f.
        let trim = unsafe { _mm512_set1_epi64(TRIM_MASK as i64) };
        let data = prev.as_flattened().as_ptr();
        let mut st = core::mem::MaybeUninit::<[Avx512; RATE_LANES]>::uninit();
        let st_ptr = st.as_mut_ptr().cast::<Avx512>();
        unsafe {
            st_ptr.add(12).write(pad_first);
            zero_zmm_64b(st_ptr.add(13).cast(), 3);
            st_ptr.add(RATE_LANES - 1).write(end_bit);
        }
        for (g, digests_out) in out[..groups * 8]
            .as_flattened_mut()
            .as_chunks_mut::<{ 8 * OUT_LEN }>()
            .0
            .iter_mut()
            .enumerate()
        {
            // SAFETY: `prev.len() == 2 * n`, so `g * 512 + 512 <= 64 * n == prev.len() * 32`.
            let rows: [__m512i; 8] = core::array::from_fn(|l| unsafe {
                _mm512_loadu_si512(data.add(g * 512 + 64 * l).cast())
            });
            let mut cols = transpose8(rows);
            // SAFETY: the module's cfg enables avx512f; all read lanes are initialized before permute.
            unsafe {
                cols[3] = _mm512_and_si512(cols[3], trim);
                cols[7] = _mm512_and_si512(cols[7], trim);
                store_key4(st_ptr, k0, k1, k2, k3);
                for w in 0..8 {
                    st_ptr.add(4 + w).write(Avx512(cols[w]));
                }
                rf_keccak_permute8_zero_cap(st_ptr.cast(), 1, core::ptr::null(), 0, 0);
                digests_head_ptr(st_ptr, digests_out);
            }
        }
        for i in groups * 8..n {
            out[i] = super::hash_trimmed_pair_scalar(key, &prev[2 * i], &prev[2 * i + 1]);
        }
    }

    /// `bits`: the kept width of each child of a `PAIR` row (C460, [`super::graded_mask`]); `256` otherwise.
    #[cfg(target_feature = "avx512f")]
    pub(super) fn position_batch<const WORDS: usize, const BLOCKS: usize, const PAIR: bool, const ZERO: usize>(
        key: &[u8; 32], data: &[u8], stride: usize, off: usize, tag: u8,
        first_id: u32, bits: usize, out: &mut [[u8; OUT_LEN]],
    ) {
        const { assert!(BLOCKS == (4 + WORDS) / RATE_LANES + 1 && BLOCKS <= 3); }
        let key = core::array::from_fn(|i| u64::from_le_bytes(key[8*i..][..8].try_into().unwrap()));
        let mut blocks = [Avx512::splat(0); 3 * RATE_LANES];
        let ptr = blocks.as_mut_ptr();
        let mask = super::graded_mask(bits);
        let id_prefix = (1u64 << 40) | u64::from(tag);
        for (g, dst) in out.as_flattened_mut().as_chunks_mut::<{8 * OUT_LEN}>().0.iter_mut().enumerate() {
            let base = g * 8;
            let at = core::array::from_fn(|l| (base + l) * stride + off);
            // The public wrapper checked every source row and allocated eight output slots per group.
            unsafe {
                store_key4_u64(ptr, &key);
                if PAIR {
                    let rows = core::array::from_fn(|l| _mm512_loadu_si512(data.as_ptr().add(at[l]).cast()));
                    let mut cols = transpose8(rows);
                    for i in [3, 7] { cols[i] = _mm512_and_si512(cols[i], _mm512_set1_epi64(mask as i64)); }
                    for (i,col) in cols.into_iter().enumerate() { ptr.add(4+i).write(Avx512(col)); }
                } else if ZERO > 0 {
                    const { assert!(ZERO == 0 || (WORDS == 43 && !PAIR && ZERO == 17)); }
                    // Every group has the same zero words. The block buffer was zero-initialized
                    // and the permutation writes its first block, so restore those zeros per group.
                    for k in 1..6 { ptr.add(4 + k).write(Avx512::splat(0)); }
                    for k in 18..30 { ptr.add(4 + k).write(Avx512::splat(0)); }
                    for (chunk, positions) in super::TERMINAL_RAW_WORDS.chunks(8).enumerate() {
                        let rows = core::array::from_fn(|l| {
                            let p = data.as_ptr().add(at[l] + 64 * chunk);
                            if positions.len() == 8 {
                                _mm512_loadu_si512(p.cast())
                            } else {
                                _mm512_maskz_loadu_epi64(((1u16 << positions.len()) - 1) as u8, p.cast())
                            }
                        });
                        for (&raw, col) in positions.iter().zip(transpose8(rows)) {
                            ptr.add(4 + raw).write(Avx512(col));
                        }
                    }
                } else {
                    absorb_keyed_const_ptr::<WORDS>(ptr.add(4),data.as_ptr(),&at,0);
                }
                let words: [u64; 8] = core::array::from_fn(|l| id_prefix | ((u64::from(first_id) + (base+l) as u64) << 8));
                ptr.add(4+WORDS).write(Avx512::load(&words));
                ptr.add(BLOCKS*RATE_LANES-1).write(Avx512::splat(END_BIT));
                rf_keccak_permute8_zero_cap(ptr.cast(), 1, ptr.add(RATE_LANES).cast(), BLOCKS-1, 0);
                digests_head_ptr(ptr, dst);
            }
        }
    }

    /// [`super::hash_terminal_live_rows`]: every query's first block `key ‖ 0^104` is the same (the `24 B` prefix and
    /// the ten zero leaf words), so each group starts from its absorbed state `s1`, adds leaf words `10 ..= 26` and
    /// absorbs leaf words `27 ..= 42` with the header: two permutations a leaf.
    #[cfg(target_feature = "avx512f")]
    pub(super) fn terminal_batch_pad(
        s1: &[u64; STATE_LANES], compact: &[u8], tag: u8, first_id: u32, out: &mut [[u8; OUT_LEN]],
    ) {
        use super::{TERMINAL_FIRST, TERMINAL_RAW_WORDS, TERMINAL_SPLIT};
        let stride = 8 * TERMINAL_RAW_WORDS.len();
        let mut st = [Avx512::splat(0); STATE_LANES + RATE_LANES];
        // Digest mode only writes back the first five lanes. Every group
        // supplies those lanes again. The untouched capacity remains keyed.
        for (lane, &word) in st[..STATE_LANES].iter_mut().zip(s1) {
            *lane = Avx512::splat(word);
        }
        let ptr = st.as_mut_ptr();
        let id_prefix = (1u64 << 40) | u64::from(tag) | END_BIT;
        for (g, dst) in out.as_flattened_mut().as_chunks_mut::<{8 * OUT_LEN}>().0.iter_mut().enumerate() {
            let base = g * 8;
            let at: [usize; 8] = core::array::from_fn(|l| (base + l) * stride);
            // The public wrapper checked every source row and allocated eight output slots per group.
            unsafe {
                let last = ptr.add(STATE_LANES);
                for (chunk, positions) in TERMINAL_RAW_WORDS.chunks(8).enumerate() {
                    let rows = core::array::from_fn(|l| {
                        let p = compact.as_ptr().add(at[l] + 64 * chunk);
                        if positions.len() == 8 {
                            _mm512_loadu_si512(p.cast())
                        } else {
                            _mm512_maskz_loadu_epi64(((1u16 << positions.len()) - 1) as u8, p.cast())
                        }
                    });
                    for (&raw, col) in positions.iter().zip(transpose8(rows)) {
                        if raw < TERMINAL_SPLIT {
                            let k = raw - TERMINAL_FIRST;
                            ptr.add(k).write(Avx512(_mm512_xor_si512(col, _mm512_set1_epi64(s1[k] as i64))));
                        } else {
                            last.add(raw - TERMINAL_SPLIT).write(Avx512(col));
                        }
                    }
                }
                let words: [u64; 8] = core::array::from_fn(|l| id_prefix | ((u64::from(first_id) + (base + l) as u64) << 8));
                last.add(RATE_LANES - 1).write(Avx512::load(&words));
                rf_keccak_permute8(ptr.cast(), 1, last.cast(), 1, 0);
                digests_head_ptr(ptr, dst);
            }
        }
    }

    /// [`super::hash_position_rows`] for `256 B` rows with the [`super::POSITION_PAD`] zero prefix: every query's first
    /// block `key ‖ 0^104` is the same, so each group starts from its absorbed state `s1` and absorbs the row's
    /// `17 + 15` words and the header in two permutations (instead of three for the unprefixed `key ‖ row ‖ hdr`).
    pub(super) fn position_batch_pad256(
        s1: &[u64; STATE_LANES], data: &[u8], stride: usize, off: usize, tag: u8,
        first_id: u32, out: &mut [[u8; OUT_LEN]],
    ) {
        let mut st = [Avx512::splat(0); STATE_LANES + RATE_LANES];
        // Digest mode only writes back the first five lanes. Every group
        // supplies those lanes again. The untouched capacity remains keyed.
        for (lane, &word) in st[..STATE_LANES].iter_mut().zip(s1) {
            *lane = Avx512::splat(word);
        }
        st[STATE_LANES + RATE_LANES - 1] = Avx512::splat(END_BIT);
        let ptr = st.as_mut_ptr();
        let id_prefix = (1u64 << 40) | u64::from(tag);
        for (g, dst) in out.as_flattened_mut().as_chunks_mut::<{8 * OUT_LEN}>().0.iter_mut().enumerate() {
            let base = g * 8;
            let at = core::array::from_fn(|l| (base + l) * stride + off);
            // The public wrapper checked every source row and allocated eight output slots per group.
            unsafe {
                absorb_keyed_const_ptr::<RATE_LANES>(ptr, data.as_ptr(), &at, 0);
                for i in 0..RATE_LANES {
                    let w = (*ptr.add(i)).xor(Avx512::splat(s1[i]));
                    ptr.add(i).write(w);
                }
                let last = ptr.add(STATE_LANES);
                absorb_keyed_const_ptr::<{ 32 - RATE_LANES }>(last, data.as_ptr(), &at, 8 * RATE_LANES);
                let words: [u64; 8] = core::array::from_fn(|l| id_prefix | ((u64::from(first_id) + (base+l) as u64) << 8));
                last.add(32 - RATE_LANES).write(Avx512::load(&words));
                rf_keccak_permute8(ptr.cast(), 1, last.cast(), 1, 0);
                digests_head_ptr(ptr, dst);
            }
        }
    }

    /// AVX-512 zero-copy keyed bipartite 224-bit Merkle pair hashing with in-register `TRIM_MASK_224`
    /// (`0xFFFF_FFFF_0000_0000`) and parity-tagged lane 12 (`[0x01]` even / `[0x02, 0x02]` odd).
    #[cfg(target_feature = "avx512f")]
    pub(super) fn hash_pairs_keyed_bip224(
        key: &[u8; 32],
        prev: &[[u8; OUT_LEN]],
        level: usize,
        out: &mut [[u8; OUT_LEN]],
    ) {
        let n = out.len();
        let groups = n / 8;
        let k0 = Avx512::splat(u64::from_le_bytes(key[0..8].try_into().unwrap())).0;
        let k1 = Avx512::splat(u64::from_le_bytes(key[8..16].try_into().unwrap())).0;
        let k2 = Avx512::splat(u64::from_le_bytes(key[16..24].try_into().unwrap())).0;
        let k3 = Avx512::splat(u64::from_le_bytes(key[24..32].try_into().unwrap())).0;
        let pad_lane12: u64 = if level % 2 == 0 {
            u64::from_le_bytes([1, PAD_FIRST, 0, 0, 0, 0, 0, 0])
        } else {
            u64::from_le_bytes([2, 2, PAD_FIRST, 0, 0, 0, 0, 0])
        };
        let pad_first = Avx512::splat(pad_lane12);
        let end_bit = Avx512::splat(END_BIT);
        // SAFETY: the module's cfg enables avx512f.
        let trim = unsafe { _mm512_set1_epi64(super::TRIM_MASK_224 as i64) };
        let data = prev.as_flattened().as_ptr();
        let mut st = core::mem::MaybeUninit::<[Avx512; RATE_LANES]>::uninit();
        let st_ptr = st.as_mut_ptr().cast::<Avx512>();
        unsafe {
            st_ptr.add(12).write(pad_first);
            zero_zmm_64b(st_ptr.add(13).cast(), 3);
            st_ptr.add(RATE_LANES - 1).write(end_bit);
        }
        for (g, digests_out) in out[..groups * 8]
            .as_flattened_mut()
            .as_chunks_mut::<{ 8 * OUT_LEN }>()
            .0
            .iter_mut()
            .enumerate()
        {
            // SAFETY: `prev.len() == 2 * n`, so `g * 512 + 512 <= 64 * n == prev.len() * 32`.
            let rows: [__m512i; 8] = core::array::from_fn(|l| unsafe {
                _mm512_loadu_si512(data.add(g * 512 + 64 * l).cast())
            });
            let mut cols = transpose8(rows);
            // SAFETY: the module's cfg enables avx512f; all read lanes are initialized before permute.
            unsafe {
                cols[3] = _mm512_and_si512(cols[3], trim);
                cols[7] = _mm512_and_si512(cols[7], trim);
                store_key4(st_ptr, k0, k1, k2, k3);
                for w in 0..8 {
                    st_ptr.add(4 + w).write(Avx512(cols[w]));
                }
                rf_keccak_permute8_zero_cap(st_ptr.cast(), 1, core::ptr::null(), 0, 0);
                digests_head_ptr(st_ptr, digests_out);
            }
        }
        for i in groups * 8..n {
            out[i] = super::hash_bip224_pair_scalar(key, &prev[2 * i], &prev[2 * i + 1], level);
        }
    }

    /// Direct 8-wide AVX-512 lane-major permutation of 8 leaf-item states (`0x48 ‖ block_i`, padded) using
    /// `rf_keccak_permute8_zero_cap(mode = 0)`: builds `st[0..17]` in registers without AoS staging, writes
    /// all 25 permuted lane-major vectors into `out_lanes`, and writes the 8 transposed digests into `digests`.
    #[cfg(target_feature = "avx512f")]
    #[inline]
    pub fn permute8_tree_items(
        blocks: &[[u64; 4]; 8],
        digests: &mut [[u64; 4]; 8],
        out_lanes: &mut [[u64; 8]; STATE_LANES],
    ) {
        tree_items::<0>(blocks, digests, out_lanes)
    }

    /// R13. Compute only the four digest words. The lane buffer is scratch.
    #[cfg(target_feature = "avx512f")]
    #[inline]
    pub fn digest8_tree_items(
        blocks: &[[u64; 4]; 8],
        digests: &mut [[u64; 4]; 8],
        out_lanes: &mut [[u64; 8]; STATE_LANES],
    ) {
        tree_items::<1>(blocks, digests, out_lanes)
    }

    #[cfg(target_feature = "avx512f")]
    #[inline(always)]
    pub fn tree_items<const MODE: u32>(
        blocks: &[[u64; 4]; 8],
        digests: &mut [[u64; 4]; 8],
        out_lanes: &mut [[u64; 8]; STATE_LANES],
    ) {
        // SAFETY: AVX-512F enabled at compile time; all array sizes are fixed and valid.
        unsafe {
            let p = blocks.as_ptr().cast::<u8>();
            let r0 = _mm512_loadu_si512(p.cast());
            let r1 = _mm512_loadu_si512(p.add(64).cast());
            let r2 = _mm512_loadu_si512(p.add(128).cast());
            let r3 = _mm512_loadu_si512(p.add(192).cast());
            let t0 = _mm512_shuffle_i64x2::<0x88>(r0, r1);
            let t1 = _mm512_shuffle_i64x2::<0x88>(r2, r3);
            let t2 = _mm512_shuffle_i64x2::<0xDD>(r0, r1);
            let t3 = _mm512_shuffle_i64x2::<0xDD>(r2, r3);
            let idx_lo = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
            let idx_hi = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
            let w0 = _mm512_permutex2var_epi64(t0, idx_lo, t1);
            let w1 = _mm512_permutex2var_epi64(t0, idx_hi, t1);
            let w2 = _mm512_permutex2var_epi64(t2, idx_lo, t3);
            let w3 = _mm512_permutex2var_epi64(t2, idx_hi, t3);
            let dst = out_lanes.as_mut_ptr().cast::<__m512i>();
            _mm512_storeu_si512(dst.add(0), _mm512_xor_si512(_mm512_slli_epi64::<8>(w0), _mm512_set1_epi64(0x48)));
            _mm512_storeu_si512(dst.add(1), _mm512_or_si512(_mm512_srli_epi64::<56>(w0), _mm512_slli_epi64::<8>(w1)));
            _mm512_storeu_si512(dst.add(2), _mm512_or_si512(_mm512_srli_epi64::<56>(w1), _mm512_slli_epi64::<8>(w2)));
            _mm512_storeu_si512(dst.add(3), _mm512_or_si512(_mm512_srli_epi64::<56>(w2), _mm512_slli_epi64::<8>(w3)));
            _mm512_storeu_si512(dst.add(4), _mm512_xor_si512(_mm512_srli_epi64::<56>(w3), _mm512_set1_epi64(0x100)));
            zero_zmm_64b(dst.add(5), 11);
            _mm512_storeu_si512(dst.add(16), _mm512_set1_epi64(END_BIT as i64));
            rf_keccak_permute8_zero_cap(out_lanes.as_mut_ptr().cast(), MODE, core::ptr::null(), 0, 0);
            let head: [Avx512; 4] = core::array::from_fn(|k| Avx512(_mm512_loadu_si512(dst.add(k))));
            let out_bytes: &mut [u8; 8 * OUT_LEN] = &mut *digests.as_mut_ptr().cast();
            digests_head(&head, out_bytes);
        }
    }

    /// Direct 8-wide AVX-512 lane-major permutation of 8 internal-node states (`0x44 ‖ l_i ‖ r_i`, padded) using
    /// `rf_keccak_permute8_zero_cap(mode = 0)`: builds `st[0..17]` in registers via one `transpose8`, writes
    /// all 25 permuted lane-major vectors into `out_lanes`, and writes the 8 transposed digests into `digests`.
    #[cfg(target_feature = "avx512f")]
    #[inline]
    pub fn permute8_tree_nodes(
        children: &[[u64; 4]; 16],
        digests: &mut [[u64; 4]; 8],
        out_lanes: &mut [[u64; 8]; STATE_LANES],
    ) {
        tree_nodes::<0>(children, digests, out_lanes)
    }

    /// R13. Compute only the four digest words. The lane buffer is scratch.
    #[cfg(target_feature = "avx512f")]
    #[inline]
    pub fn digest8_tree_nodes(
        children: &[[u64; 4]; 16],
        digests: &mut [[u64; 4]; 8],
        out_lanes: &mut [[u64; 8]; STATE_LANES],
    ) {
        tree_nodes::<1>(children, digests, out_lanes)
    }

    #[cfg(target_feature = "avx512f")]
    #[inline(always)]
    pub fn tree_nodes<const MODE: u32>(
        children: &[[u64; 4]; 16],
        digests: &mut [[u64; 4]; 8],
        out_lanes: &mut [[u64; 8]; STATE_LANES],
    ) {
        // SAFETY: AVX-512F enabled at compile time; all array sizes are fixed and valid.
        unsafe {
            let p = children.as_ptr().cast::<u8>();
            let rows: [__m512i; 8] = core::array::from_fn(|l| _mm512_loadu_si512(p.add(64 * l).cast()));
            let w = transpose8(rows);
            let dst = out_lanes.as_mut_ptr().cast::<__m512i>();
            _mm512_storeu_si512(dst.add(0), _mm512_xor_si512(_mm512_slli_epi64::<8>(w[0]), _mm512_set1_epi64(0x44)));
            for k in 1..8 {
                _mm512_storeu_si512(
                    dst.add(k),
                    _mm512_or_si512(_mm512_srli_epi64::<56>(w[k - 1]), _mm512_slli_epi64::<8>(w[k])),
                );
            }
            _mm512_storeu_si512(dst.add(8), _mm512_xor_si512(_mm512_srli_epi64::<56>(w[7]), _mm512_set1_epi64(0x100)));
            zero_zmm_64b(dst.add(9), 7);
            _mm512_storeu_si512(dst.add(16), _mm512_set1_epi64(END_BIT as i64));
            rf_keccak_permute8_zero_cap(out_lanes.as_mut_ptr().cast(), MODE, core::ptr::null(), 0, 0);
            let head: [Avx512; 4] = core::array::from_fn(|k| Avx512(_mm512_loadu_si512(dst.add(k))));
            let out_bytes: &mut [u8; 8 * OUT_LEN] = &mut *digests.as_mut_ptr().cast();
            digests_head(&head, out_bytes);
        }
    }

    /// The 8x8 transpose of 64-bit words: word `j` of row `i` becomes word `i` of row `j`.
    #[cfg(target_feature = "avx512f")]
    #[inline(always)]
    fn transpose8(r: [__m512i; 8]) -> [__m512i; 8] {
        // SAFETY: the module's cfg enables avx512f.
        unsafe {
            // Pairs of words, then 128-bit lane picks to finish.
            let (a0, a1) = (_mm512_unpacklo_epi64(r[0], r[1]), _mm512_unpackhi_epi64(r[0], r[1]));
            let (a2, a3) = (_mm512_unpacklo_epi64(r[2], r[3]), _mm512_unpackhi_epi64(r[2], r[3]));
            let (a4, a5) = (_mm512_unpacklo_epi64(r[4], r[5]), _mm512_unpackhi_epi64(r[4], r[5]));
            let (a6, a7) = (_mm512_unpacklo_epi64(r[6], r[7]), _mm512_unpackhi_epi64(r[6], r[7]));
            let b0 = _mm512_shuffle_i64x2::<0x88>(a0, a2);
            let b1 = _mm512_shuffle_i64x2::<0x88>(a1, a3);
            let b2 = _mm512_shuffle_i64x2::<0xDD>(a0, a2);
            let b3 = _mm512_shuffle_i64x2::<0xDD>(a1, a3);
            let b4 = _mm512_shuffle_i64x2::<0x88>(a4, a6);
            let b5 = _mm512_shuffle_i64x2::<0x88>(a5, a7);
            let b6 = _mm512_shuffle_i64x2::<0xDD>(a4, a6);
            let b7 = _mm512_shuffle_i64x2::<0xDD>(a5, a7);
            [
                _mm512_shuffle_i64x2::<0x88>(b0, b4),
                _mm512_shuffle_i64x2::<0x88>(b1, b5),
                _mm512_shuffle_i64x2::<0x88>(b2, b6),
                _mm512_shuffle_i64x2::<0x88>(b3, b7),
                _mm512_shuffle_i64x2::<0xDD>(b0, b4),
                _mm512_shuffle_i64x2::<0xDD>(b1, b5),
                _mm512_shuffle_i64x2::<0xDD>(b2, b6),
                _mm512_shuffle_i64x2::<0xDD>(b3, b7),
            ]
        }
    }

    /// Idea 104 Part 26C: gather-free `3x transpose8` + lane 24 `keccak_f_many` on AVX-512F.
    #[cfg(target_feature = "avx512f")]
    #[inline]
    pub(super) fn keccak_f_many_avx512(states: &mut [[u64; STATE_LANES]]) {
        let (groups, rest) = states.as_chunks_mut::<8>();
        for group in groups {
            // SAFETY: AVX-512F enabled at compile time; each `group[s]` has 25 contiguous u64s.
            unsafe {
                let mut st = [_mm512_setzero_si512(); STATE_LANES];
                for blk in 0..3 {
                    let off = blk * 8;
                    let rows: [__m512i; 8] =
                        core::array::from_fn(|s| _mm512_loadu_si512(group[s].as_ptr().add(off).cast()));
                    let cols = transpose8(rows);
                    for w in 0..8 {
                        st[off + w] = cols[w];
                    }
                }
                let w24: [u64; 8] = core::array::from_fn(|s| group[s][24]);
                st[24] = _mm512_loadu_si512(w24.as_ptr().cast());

                rf_keccak_permute8(st.as_mut_ptr().cast(), 0, core::ptr::null(), 0, 0);

                for blk in 0..3 {
                    let off = blk * 8;
                    let cols: [__m512i; 8] = core::array::from_fn(|w| st[off + w]);
                    let rows = transpose8(cols);
                    for s in 0..8 {
                        _mm512_storeu_si512(group[s].as_mut_ptr().add(off).cast(), rows[s]);
                    }
                }
                let mut out24 = [0u64; 8];
                _mm512_storeu_si512(out24.as_mut_ptr().cast(), st[24]);
                for s in 0..8 {
                    group[s][24] = out24[s];
                }
            }
        }
        rest.iter_mut().for_each(crate::keccak_f);
    }
}

#[cfg(target_arch = "aarch64")]
mod arm {
    use super::Lane;
    use crate::{OUT_LEN, RATE_LANES, STATE_LANES};
    use core::arch::aarch64::*;

    /// Two states in a NEON register. With the SHA3 extension, χ is one `BCAX`, the column parity two `EOR3` and θ's
    /// rotate-and-XOR one `RAX1`.
    #[derive(Clone, Copy)]
    pub(super) struct Neon(uint64x2_t);

    #[inline(always)]
    pub(super) fn siblings(a: Neon, b: Neon) -> (Neon, Neon) {
        // SAFETY: NEON is enabled in this module.
        unsafe { (Neon(vuzp1q_u64(a.0, b.0)), Neon(vuzp2q_u64(a.0, b.0))) }
    }

    impl Lane for Neon {
        const WIDTH: usize = 2;

        #[inline(always)]
        fn load(src: &[u64]) -> Self {
            let src: &[u64; 2] = src.try_into().unwrap();
            // SAFETY: `src` is 16 readable bytes, and NEON is in the aarch64 baseline.
            Self(unsafe { vld1q_u64(src.as_ptr()) })
        }
        #[inline(always)]
        fn store(self, dst: &mut [u64]) {
            let dst: &mut [u64; 2] = dst.try_into().unwrap();
            // SAFETY: `dst` is 16 writable bytes, and NEON is in the aarch64 baseline.
            unsafe { vst1q_u64(dst.as_mut_ptr(), self.0) }
        }
        #[inline(always)]
        fn splat(x: u64) -> Self {
            // SAFETY: NEON is in the aarch64 baseline.
            Self(unsafe { vdupq_n_u64(x) })
        }
        #[inline(always)]
        fn xor(self, o: Self) -> Self {
            // SAFETY: NEON is in the aarch64 baseline.
            Self(unsafe { veorq_u64(self.0, o.0) })
        }
        #[inline(always)]
        fn rotl<const N: i32>(self) -> Self {
            if N == 0 {
                return self;
            }
            // SAFETY: NEON is in the aarch64 baseline.
            unsafe {
                let l = vshlq_u64(self.0, vdupq_n_s64(N as i64));
                let r = vshlq_u64(self.0, vdupq_n_s64(N as i64 - 64));
                Self(vorrq_u64(l, r))
            }
        }
        #[inline(always)]
        fn chi(a: Self, b: Self, c: Self) -> Self {
            #[cfg(target_feature = "sha3")]
            // BCAX(a, c, b) = a ^ (c & !b).
            // SAFETY: the cfg enables sha3.
            return Self(unsafe { vbcaxq_u64(a.0, c.0, b.0) });
            #[cfg(not(target_feature = "sha3"))]
            // SAFETY: NEON is in the aarch64 baseline.
            Self(unsafe { veorq_u64(a.0, vbicq_u64(c.0, b.0)) })
        }
        #[cfg(target_feature = "sha3")]
        #[inline(always)]
        fn xor5(a: Self, b: Self, c: Self, d: Self, e: Self) -> Self {
            // SAFETY: the cfg enables sha3.
            Self(unsafe { veor3q_u64(veor3q_u64(a.0, b.0, c.0), d.0, e.0) })
        }
        #[cfg(target_feature = "sha3")]
        #[inline(always)]
        fn theta_d(c_prev: Self, c_next: Self) -> Self {
            // SAFETY: the cfg enables sha3.
            Self(unsafe { vrax1q_u64(c_prev.0, c_next.0) })
        }
    }

    /// The generic `absorb` on two inputs: two words of each per load, `ZIP1` and `ZIP2` turning the two rows into
    /// two lanes.
    #[inline(always)]
    pub(super) fn absorb(st: &mut [Neon; STATE_LANES], inputs: &[u8], len: usize, at: usize, words: usize) {
        assert!(words <= RATE_LANES && at + 8 * words <= len);
        let (a, b) = (&inputs[at..][..8 * words], &inputs[len + at..][..8 * words]);
        for (p, (x, y)) in a.as_chunks::<16>().0.iter().zip(b.as_chunks::<16>().0).enumerate() {
            // SAFETY: `x` and `y` are 16 readable bytes each, and NEON is in the aarch64 baseline.
            unsafe {
                let (x, y) = (vld1q_u64(x.as_ptr().cast()), vld1q_u64(y.as_ptr().cast()));
                st[2 * p] = Neon(veorq_u64(st[2 * p].0, vzip1q_u64(x, y)));
                st[2 * p + 1] = Neon(veorq_u64(st[2 * p + 1].0, vzip2q_u64(x, y)));
            }
        }
        if words % 2 == 1 {
            let w = words - 1;
            let word = |input: &[u8]| u64::from_le_bytes(*input[8 * w..].first_chunk().unwrap());
            st[w] = st[w].xor(Neon::load(&[word(a), word(b)]));
        }
    }

    /// The generic `digests` on two inputs: `ZIP1` of two digest lanes is two words of the first input, `ZIP2` of
    /// the second.
    #[inline(always)]
    pub(super) fn digests(st: &[Neon; STATE_LANES], out: &mut [u8; 2 * OUT_LEN]) {
        // SAFETY: NEON is in the aarch64 baseline.
        let halves = unsafe {
            [
                vzip1q_u64(st[0].0, st[1].0),
                vzip1q_u64(st[2].0, st[3].0),
                vzip2q_u64(st[0].0, st[1].0),
                vzip2q_u64(st[2].0, st[3].0),
            ]
        };
        for (bytes, half) in out.as_chunks_mut::<16>().0.iter_mut().zip(halves) {
            // SAFETY: `bytes` is 16 writable bytes, and NEON is in the aarch64 baseline.
            unsafe { vst1q_u64(bytes.as_mut_ptr().cast(), half) }
        }
    }
}

#[cfg(all(test, target_arch = "x86_64", target_feature = "avx512f"))]
mod pack_v5_lanes_tests {
    use super::*;

    fn next_u64(s: &mut u64) -> u64 {
        *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[test]
    fn hash_pairs_trimmed_and_464b_multi_match_scalar() {
        let mut seed = 0x57B0_0004u64;
        let key: [u8; 32] = core::array::from_fn(|_| next_u64(&mut seed) as u8);
        // 1. hash_pairs_keyed_trimmed vs scalar reference (non-multiple of 8: n = 19)
        let n = 19usize;
        let prev: Vec<[u8; OUT_LEN]> = (0..2 * n)
            .map(|_| core::array::from_fn(|_| next_u64(&mut seed) as u8))
            .collect();
        let mut got = vec![[0u8; OUT_LEN]; n];
        hash_pairs_keyed_trimmed(&key, &prev, &mut got);
        let mut image = [0u8; 96];
        image[..32].copy_from_slice(&key);
        for i in 0..n {
            image[32..64].copy_from_slice(&prev[2 * i]);
            image[64..96].copy_from_slice(&prev[2 * i + 1]);
            image[32 + 24] &= crate::TRIM_MASK_B24;
            image[64 + 24] &= crate::TRIM_MASK_B24;
            assert_eq!(got[i], hash_from_state(&image, &[0; STATE_LANES]), "trimmed pair {i}");
        }

        // 2. 464-byte keyed leaf hashing (both packed stride=464 and padded stride=512, off=48)
        for (stride, off) in [(464usize, 0usize), (512usize, 48usize)] {
            let mut data = vec![0u8; n * stride];
            for b in &mut data {
                *b = next_u64(&mut seed) as u8;
            }
            let mut got = vec![[0u8; OUT_LEN]; n];
            x86::hash_many_keyed_multi::<464, 58, 3, 11, 68, false>(&key, &data, stride, off, &mut got);
            for i in 0..n {
                let mut img = Vec::with_capacity(32 + 464);
                img.extend_from_slice(&key);
                img.extend_from_slice(&data[i * stride + off..][..464]);
                assert_eq!(got[i], hash_from_state(&img, &[0; STATE_LANES]), "464B row {i}");
            }
        }
    }

    #[test]
    fn pack_v5_all_specialized_lengths_and_aligned_paths_match_scalar() {
        let mut seed = 0x58B1_0001u64;
        let key: [u8; 32] = core::array::from_fn(|_| next_u64(&mut seed) as u8);
        let n = 19usize; // 2 full 8-wide groups + 3 scalar tail items
        let cases: &[(usize, usize, usize)] = &[
            (64, 64, 0),
            (64, 80, 8),
            (144, 144, 0),
            (192, 192, 0),
            (208, 208, 0),
            (248, 256, 8),
            (256, 256, 0),
            (344, 384, 16),
            (352, 384, 16),
            (368, 368, 0),
            (368, 384, 16), // aligned_368 fast path
            (400, 448, 16),
            (416, 448, 8),
            (424, 448, 8),
            (432, 448, 8),
            (440, 448, 8),
            (448, 448, 0),
            (464, 464, 0),  // unaligned 464
            (464, 512, 48), // aligned_464 fast path (CONV-CROWN-24 / CONV-SIZE-25b L0)
            (464, 520, 48), // stride not % 64 (falls off aligned_464 cleanly)
            (480, 480, 0),  // unaligned 480
            (480, 512, 16), // off < 32 (falls off aligned_480 cleanly)
            (480, 512, 32), // aligned_480 fast path (60L EV544-C5 Shape-B L0)
            (480, 520, 32), // stride not % 64 (falls off aligned_480 cleanly)
            (512, 512, 0),
        ];
        for &(len, stride, off) in cases {
            let mut data = vec![0u8; n * stride + 64];
            for b in &mut data {
                *b = next_u64(&mut seed) as u8;
            }
            let mut got = vec![[0u8; OUT_LEN]; n];
            hash_many_keyed(&key, &data, stride, off, len, &mut got);
            for i in 0..n {
                let mut img = Vec::with_capacity(32 + len);
                img.extend_from_slice(&key);
                img.extend_from_slice(&data[i * stride + off..][..len]);
                assert_eq!(
                    got[i],
                    hash_from_state(&img, &[0; STATE_LANES]),
                    "pack_v5 mismatch len={len} stride={stride} off={off} row={i}"
                );
            }
        }
    }
}

#[cfg(test)]
mod pack_v9_lanes_tests {
    use super::*;

    fn next_u64(s: &mut u64) -> u64 {
        *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[test]
    fn pack_v9_partial_load_nonces_and_trimmed_pairs_match_reference() {
        let mut seed = 0x70B1_0001u64;
        // 1. `load_le_partial` for every n in 0..8
        let buf: [u8; 16] = core::array::from_fn(|_| next_u64(&mut seed) as u8);
        for n in 0..8usize {
            let mut want = [0u8; 8];
            want[..n].copy_from_slice(&buf[3..3 + n]);
            assert_eq!(load_le_partial(&buf[3..3 + n], n), u64::from_le_bytes(want), "n={n}");
        }

        // 2. `hash_nonces_from_state` vs scalar `hash_from_state`
        let state: [u64; STATE_LANES] = core::array::from_fn(|_| next_u64(&mut seed));
        for rest_len in [0usize, 1, 7, 13, 32, 64, 127] {
            let rest: Vec<u8> = (0..rest_len).map(|_| next_u64(&mut seed) as u8).collect();
            let first = next_u64(&mut seed);
            let mut got = vec![[0u8; OUT_LEN]; 19];
            hash_nonces_from_state(&state, &rest, first, &mut got);
            for (i, g) in got.iter().enumerate() {
                let mut msg = rest.clone();
                msg.extend_from_slice(&first.wrapping_add(i as u64).to_le_bytes());
                assert_eq!(*g, hash_from_state(&msg, &state), "rest_len={rest_len} i={i}");
            }
        }

        // 3. `hash_pairs_keyed_trimmed` tail & full groups (n = 1, 7, 9, 19)
        let key: [u8; 32] = core::array::from_fn(|_| next_u64(&mut seed) as u8);
        for n in [1usize, 7, 9, 19] {
            let prev: Vec<[u8; OUT_LEN]> = (0..2 * n)
                .map(|_| core::array::from_fn(|_| next_u64(&mut seed) as u8))
                .collect();
            let mut got = vec![[0u8; OUT_LEN]; n];
            hash_pairs_keyed_trimmed(&key, &prev, &mut got);
            for i in 0..n {
                let mut img = [0u8; 96];
                img[..32].copy_from_slice(&key);
                img[32..64].copy_from_slice(&prev[2 * i]);
                img[64..96].copy_from_slice(&prev[2 * i + 1]);
                img[32 + 24] &= crate::TRIM_MASK_B24;
                img[64 + 24] &= crate::TRIM_MASK_B24;
                assert_eq!(got[i], hash_from_state(&img, &[0; STATE_LANES]), "n={n} i={i}");
            }
        }
    }

    #[test]
    fn pack_v10_maybeuninit_extra_blocks_match_scalar_all_boundaries() {
        let mut seed = 0x071A_B441u64;
        let zero_st = [0u64; STATE_LANES];
        let nonzero_st: [u64; STATE_LANES] = core::array::from_fn(|_| next_u64(&mut seed));
        let key: [u8; 32] = core::array::from_fn(|_| next_u64(&mut seed) as u8);
        let n = 19usize; // 2 full 8-wide groups + 3 scalar tail items

        // 1. `hash_many_from_state` across blocks in 0..=4 and every tail boundary (0, partial, words=15, words=16).
        let unkeyed_lens: &[usize] = &[
            0, 1, 32, 64, 127, 128, 135, // blocks = 0
            136, 137, 200, 256, 263, 264, 271, // blocks = 1 (words = 0, 15, 16)
            272, 340, 399, 400, 407, // blocks = 2 (words = 0, 15, 16)
            408, 464, 535, 536, 543, // blocks = 3 (words = 0, 15, 16)
            544, 600, 663, 664, 671, // blocks = 4 (words = 0, 15, 16)
        ];
        for &state in &[&zero_st, &nonzero_st] {
            for &len in unkeyed_lens {
                let data: Vec<u8> = (0..n * len).map(|_| next_u64(&mut seed) as u8).collect();
                let mut got = vec![0u8; n * OUT_LEN];
                hash_many_from_state(&data, len, state, &mut got);
                for i in 0..n {
                    let want = hash_from_state(&data[i * len..(i + 1) * len], state);
                    assert_eq!(
                        &got[i * OUT_LEN..(i + 1) * OUT_LEN],
                        &want,
                        "hash_many_from_state mismatch len={len} row={i}"
                    );
                }
            }
        }

        // 2. `hash_many_keyed` on non-const-specialized lengths hitting `hash_group_keyed` blocks = 1..=4
        //    (covering words = 0, 1..14, 15, 16!).
        //    `total = 4 + len/8`: blocks=1 -> len in 104..=232 (words=0 at 104, words=15 at 224, words=16 at 232);
        //    blocks=2 -> len in 240..=368 (words=0 at 240, words=15 at 360);
        //    blocks=3 -> len in 376..=504 (words=0 at 376, words=15 at 496, words=16 at 504);
        //    blocks=4 -> len in 512..=640 (words=1 at 520, words=15 at 632, words=16 at 640).
        let keyed_lens: &[usize] = &[104, 112, 224, 232, 240, 288, 360, 376, 432, 496, 504, 520, 632, 640];
        for &len in keyed_lens {
            let stride = len + 16;
            let off = 8;
            let data: Vec<u8> = (0..n * stride + 32).map(|_| next_u64(&mut seed) as u8).collect();
            let mut got = vec![[0u8; OUT_LEN]; n];
            hash_many_keyed(&key, &data, stride, off, len, &mut got);
            for i in 0..n {
                let mut img = Vec::with_capacity(32 + len);
                img.extend_from_slice(&key);
                img.extend_from_slice(&data[i * stride + off..][..len]);
                assert_eq!(
                    got[i],
                    hash_from_state(&img, &[0; STATE_LANES]),
                    "hash_group_keyed mismatch len={len} row={i}"
                );
            }
        }
    }

    #[test]
    fn pack12_keyed_224_232_and_stack_tail_match_scalar() {
        let mut seed = 0x076C_2240_2320_BEEFu64;
        let key: [u8; 32] = core::array::from_fn(|_| next_u64(&mut seed) as u8);
        let lens: &[usize] = &[64, 144, 192, 208, 224, 232, 248, 256, 368, 416, 424, 432, 440, 448, 464, 480, 512, 520];
        for &len in lens {
            let (stride, off) = match len {
                368 => (384, 16),
                464 => (512, 48),
                480 => (512, 32),
                _ => (len + 16, 8),
            };
            // Exercise scalar-only (1..7), exact vector (8), mixed (9, 15, 17, 25) counts.
            for &n in &[0usize, 1, 3, 7, 8, 9, 15, 17, 25] {
                let data: Vec<u8> = (0..n.max(1) * stride + 64).map(|_| next_u64(&mut seed) as u8).collect();
                let mut got = vec![[0u8; OUT_LEN]; n];
                hash_many_keyed(&key, &data, stride, off, len, &mut got);
                for i in 0..n {
                    let mut img = Vec::with_capacity(32 + len);
                    img.extend_from_slice(&key);
                    img.extend_from_slice(&data[i * stride + off..][..len]);
                    assert_eq!(
                        got[i],
                        hash_from_state(&img, &[0; STATE_LANES]),
                        "pack12 keyed mismatch len={len} n={n} i={i}"
                    );
                }
            }
        }
    }

    #[test]
    fn bip224_tagged_leaves_and_pairs_match_reference() {
        let mut seed = 0x224B_4801u64;
        let key: [u8; 32] = core::array::from_fn(|_| next_u64(&mut seed) as u8);

        // 1. Tagged leaves: key || row || [0x00] across specialized & general lengths (incl. 480 B packed & aligned_480!)
        let leaf_cases: &[(usize, usize, usize)] = &[
            (64, 64, 0),
            (104, 120, 8),
            (232, 240, 8),
            (256, 256, 0),
            (368, 384, 16),
            (464, 464, 0),
            (464, 512, 48),
            (480, 480, 0),
            (480, 512, 16),
            (480, 512, 32),
            (480, 520, 32),
            (504, 512, 8),
            (512, 512, 0),
        ];
        for n in [1usize, 7, 8, 9, 19] {
            for &(len, stride, off) in leaf_cases {
                let data: Vec<u8> = (0..n * stride + 64).map(|_| next_u64(&mut seed) as u8).collect();
                let mut got = vec![[0u8; OUT_LEN]; n];
                hash_many_keyed_tagged0(&key, &data, stride, off, len, &mut got);
                for i in 0..n {
                    let mut h = crate::Hasher::new();
                    h.update(&key);
                    h.update(&data[i * stride + off..][..len]);
                    h.update(&[0u8]);
                    assert_eq!(got[i], h.finalize(), "tagged0 mismatch n={n} len={len} stride={stride} off={off} i={i}");
                }
            }
        }

        // 2. Bipartite 224-bit internal pairs: even level ([0x01], 65 B) and odd level ([0x02, 0x02], 66 B)
        for level in [0usize, 1, 2, 3, 22, 23] {
            for n in [1usize, 7, 8, 9, 19] {
                let prev: Vec<[u8; OUT_LEN]> = (0..2 * n)
                    .map(|_| core::array::from_fn(|_| next_u64(&mut seed) as u8))
                    .collect();
                let mut got = vec![[0u8; OUT_LEN]; n];
                hash_pairs_keyed_bip224(&key, &prev, level, &mut got);
                for i in 0..n {
                    let mut l = prev[2 * i];
                    let mut r = prev[2 * i + 1];
                    l[24..28].fill(0);
                    r[24..28].fill(0);
                    let mut h = crate::Hasher::new();
                    h.update(&key);
                    h.update(&l);
                    h.update(&r);
                    if level % 2 == 0 {
                        h.update(&[1u8]);
                    } else {
                        h.update(&[2u8, 2u8]);
                    }
                    assert_eq!(got[i], h.finalize(), "bip224 pair mismatch level={level} n={n} i={i}");
                }
            }
        }

        // 3. Sensitivity: bytes 24..27 ignored, byte 23 and byte 28 preserved
        let base: Vec<[u8; OUT_LEN]> = (0..18)
            .map(|_| core::array::from_fn(|_| next_u64(&mut seed) as u8))
            .collect();
        let mut out_base = vec![[0u8; OUT_LEN]; 9];
        hash_pairs_keyed_bip224(&key, &base, 0, &mut out_base);
        let mut ignored = base.clone();
        for d in &mut ignored {
            d[24] ^= 0xFF;
            d[25] ^= 0xAA;
            d[26] ^= 0x55;
            d[27] ^= 0xFF;
        }
        let mut out_ign = vec![[0u8; OUT_LEN]; 9];
        hash_pairs_keyed_bip224(&key, &ignored, 0, &mut out_ign);
        assert_eq!(out_base, out_ign, "bytes 24..27 must be cleared by TRIM_MASK_224");
        for byte_idx in [23usize, 28usize] {
            let mut flipped = base.clone();
            flipped[0][byte_idx] ^= 1;
            let mut out_flip = vec![[0u8; OUT_LEN]; 9];
            hash_pairs_keyed_bip224(&key, &flipped, 0, &mut out_flip);
            assert_ne!(out_base[0], out_flip[0], "byte {byte_idx} must be preserved");
        }
    }
}

/// The fast path for lane 2 uses the same overwrite convention as the scalar permutation.
#[test]
fn replace_nonce_at_every_lane() {
    let template: [u64; STATE_LANES] = core::array::from_fn(|i| (i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    for at in 0..STATE_LANES {
        for out in 0..5 {
            for range in [7..7, 3..13, 11..90, (u64::MAX - 139)..u64::MAX] {
                for mask in [0, 7, 0x15, 0x7f, u64::MAX] {
                    let expected = range.clone().find(|&n| {
                        let mut st = template;
                        st[at] = n;
                        keccak_f(&mut st);
                        st[out] & mask == 0
                    });
                    assert_eq!(first_nonce(&template, at, range.clone(), out, mask), expected,
                        "lane {at} out {out} range {range:?} mask {mask:#x}");
                }
            }
        }
    }
}
