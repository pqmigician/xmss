//! Adjacent input windows for pruned binary commitments. Each output packet
//! represents LANES consecutive subtrees. Pair within a packet, then join
//! the two half packets. The cursor never jumps between distant subtrees.
use super::*;

type Digests = [Backend; 4];
type Digest = [u8; 32];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindowRows {
    /// 48 words per row, first two are alignment padding (3-perm).
    Aligned46,
    /// 36 source words, expanded in registers to the 46 authenticated words (3-perm).
    Distinct36,
    /// 32 authenticated words in a contiguous row (3-perm).
    Full32,
    /// 29 authenticated words (`232 B`) in a contiguous row (2-perm, `P17-2PERM`).
    Full29,
    /// 28 authenticated words (`224 B`) in a contiguous row (2-perm, `P17-2PERM`).
    Full28,
    /// 58 authenticated words (`464 B`) in a contiguous row (4-perm, Shape-B `58L` `PACK19_WIN4`).
    Full58,
    /// 60 authenticated words (`480 B`) in a contiguous row (4-perm, Shape-B `60L` `PACK19_WIN4`).
    Full60,
    /// 64 words per row (`512 B`), first four are alignment padding, trailing 60 authenticated (`480 B`, 4-perm).
    Aligned60,
}

#[inline(always)]
fn sponge<const N: usize>(input: &mut [Backend; N]) -> Digests {
    const {
        assert!(N == 17 || N == 34 || N == 51 || N == 68);
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    {
        // SAFETY: 17 readable vectors plus N/17 - 1 entire extra blocks.
        // Mode 1 only overwrites words 0..5. Callers restore them each time.
        let p = input.as_mut_ptr();
        unsafe {
            x86::rf_keccak_permute8_zero_cap(p.cast(), 1, p.add(17).cast(), N / 17 - 1, 0);
        }
        input[..4].try_into().unwrap()
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
    {
        let mut state = [Backend::splat(0); STATE_LANES];
        for (i, block) in input.chunks_exact(17).enumerate() {
            for (s, &x) in state.iter_mut().zip(block) {
                *s = s.xor(x);
            }
            if (i + 1) * 17 == N {
                Backend::permute_state_first_row(&mut state);
            } else {
                Backend::permute_state(&mut state);
            }
        }
        state[..4].try_into().unwrap()
    }
}

/// Extract `LANES` 32-byte digests directly from the four head lanes without staging a 25-lane state array.
#[inline(always)]
fn digests4(head: &Digests, out: &mut [u8; LANES * OUT_LEN]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    {
        // SAFETY: `head` has 4 readable `Avx512` lanes and `out` is 256 writable bytes.
        unsafe { x86::digests_head_ptr(head.as_ptr(), out) };
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
    {
        let mut words = [[0u64; LANES]; 4];
        for (lane, w) in head.iter().zip(&mut words) {
            lane.store(w);
        }
        for (l, digest) in out.as_chunks_mut::<OUT_LEN>().0.iter_mut().enumerate() {
            for (w, bytes) in digest.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                *bytes = words[w][l].to_le_bytes();
            }
        }
    }
}

/// Inline copy of `Backend` lanes without triggering `vzeroupper; callq memcpy` on AVX-512.
#[inline(always)]
fn copy_lanes(dst: &mut [Backend], src: &[Backend]) {
    debug_assert_eq!(dst.len(), src.len());
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = s;
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
        // SAFETY: empty asm barrier prevents LoopIdiomRecognize from lowering to `memcpy`.
        unsafe {
            core::arch::asm!("", options(nostack, preserves_flags));
        }
    }
}

/// A single base address and compile-time displacements for all rows in a packet, writing directly into
/// uninitialized lane storage `dst` (`W` writable `Backend` entries).
#[inline(always)]
unsafe fn read_uninit<const W: usize>(data: &[u8], dst: *mut Backend) {
    assert_eq!(data.len(), W * 8 * LANES);
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    {
        let bases = core::array::from_fn(|j| j * W * 8);
        // SAFETY: caller guarantees `W` writable `Avx512` lanes at `dst`; length check covers every read.
        unsafe {
            x86::absorb_keyed_const_ptr::<W>(dst, data.as_ptr(), &bases, 0);
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
    for i in 0..W {
        let v = Backend::load(&core::array::from_fn::<_, LANES, _>(|j| {
            u64::from_le_bytes(*data[8 * (W * j + i)..].first_chunk().unwrap())
        }));
        // SAFETY: caller guarantees `W` writable `Backend` lanes at `dst`.
        unsafe { dst.add(i).write(v) };
    }
}

/// A single base address and compile-time displacements for all rows in a packet.
#[inline(always)]
fn read<const W: usize>(data: &[u8], dst: &mut [Backend; W]) {
    // SAFETY: `dst` has `W` writable `Backend` elements.
    unsafe { read_uninit::<W>(data, dst.as_mut_ptr()) };
}

#[inline(always)]
fn leaf<const W: usize>(key: &[u64; 4], b: &mut [Backend; 51], data: &[u8]) -> Digests {
    match W {
        48 => {
            // Read the aligned image. The last two key words replace the alignment words.
            read::<48>(data, (&mut b[2..50]).try_into().unwrap());
        }
        36 => {
            let mut x = core::mem::MaybeUninit::<[Backend; 36]>::uninit();
            // SAFETY: `read_uninit::<36>` initializes all 36 `Backend` entries before `assume_init`.
            let x = unsafe {
                read_uninit::<36>(data, x.as_mut_ptr().cast());
                x.assume_init()
            };
            // b[5] and b[6] stay zero. Restore b[4] after the previous permutation.
            b[4] = Backend::splat(0);
            copy_lanes(&mut b[7..27], &x[..20]);
            b[27..30].fill(x[20]);
            copy_lanes(&mut b[30..35], &x[21..26]);
            b[35..38].fill(x[26]);
            copy_lanes(&mut b[38..43], &x[27..32]);
            b[43..46].fill(x[26]);
            copy_lanes(&mut b[46..50], &x[32..36]);
        }
        32 => read::<32>(data, (&mut b[4..36]).try_into().unwrap()),
        _ => unreachable!(),
    }
    for i in 0..4 {
        b[i] = Backend::splat(key[i]);
    }
    sponge(b)
}

/// Given two consecutive packets, extract even/odd children in parent order.
#[inline(always)]
fn split(a: Backend, b: Backend) -> (Backend, Backend) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    {
        x86::siblings(a, b)
    }
    #[cfg(target_arch = "aarch64")]
    {
        arm::siblings(a, b)
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        all(target_arch = "x86_64", target_feature = "avx512f")
    )))]
    {
        let mut v = [0u64; 2 * LANES];
        a.store(&mut v[..LANES]);
        b.store(&mut v[LANES..]);
        let which = |bit: usize| Backend::load(&core::array::from_fn::<_, LANES, _>(|j| v[2 * j + bit]));
        (which(0), which(1))
    }
}

#[inline(always)]
fn pair<const TRIM: bool>(key: &[u64; 4], b: &mut [Backend; 17], a: Digests, c: Digests) -> Digests {
    for i in 0..4 {
        b[i] = Backend::splat(key[i]);
    }
    for j in 0..4 {
        (b[4 + j], b[8 + j]) = split(a[j], c[j]);
    }
    if TRIM {
        let clear = Backend::splat(!super_trim_mask());
        for j in [7, 11] {
            b[j] = Backend::chi(Backend::splat(0), clear, b[j]);
        }
    }
    sponge(b)
}

#[inline(always)]
fn leaf2<const W: usize>(key: &[u64; 4], b: &mut [Backend; 34], data: &[u8]) -> Digests {
    const {
        assert!(W == 28 || W == 29);
    }
    read::<W>(data, (&mut b[4..4 + W]).try_into().unwrap());
    for i in 0..4 {
        b[i] = Backend::splat(key[i]);
    }
    sponge(b)
}

/// Hoisted toggle (`LVM6_PACK30A_WIN=8|4|0`, default `8`) for Dossier 109 Part A (`Pack-v30A`):
/// `Q=8` Octet-per-Lane (`-90.3%` `vpermt2q`) or `Q=4` Quartet-per-Lane (`-77.4%` `vpermt2q`) + Skip-Align-Load.
#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
#[inline]
fn pack30a_win_mode() -> usize {
    static MODE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("LVM6_PACK30A_WIN").ok().as_deref() {
        Some("0") => 0,
        Some("4") => 4,
        _ => 8,
    })
}

/// Cross-lane-free direct sibling pair (`Pack-v30A`): lane `l` of `a` and `c` are ALREADY left/right children!
#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
#[inline(always)]
fn pair_direct<const TRIM: bool>(key: &[u64; 4], b: &mut [Backend; 17], a: Digests, c: Digests) -> Digests {
    for i in 0..4 {
        b[i] = Backend::splat(key[i]);
    }
    for j in 0..4 {
        b[4 + j] = a[j];
        b[8 + j] = c[j];
    }
    if TRIM {
        let clear = Backend::splat(!super_trim_mask());
        for j in [7, 11] {
            b[j] = Backend::chi(Backend::splat(0), clear, b[j]);
        }
    }
    sponge(b)
}

/// Strided `Q`-leaf-per-lane transpose loader with optional `BYTE_OFF` alignment-prefix skip (`Pack-v30A`).
#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
#[inline(always)]
fn read_q<const STRIDE_W: usize, const LOAD_W: usize, const BYTE_OFF: usize, const Q: usize>(
    chunk: &[u8],
    k: usize,
    dst: &mut [Backend; LOAD_W],
) {
    assert_eq!(chunk.len(), LANES * Q * STRIDE_W * 8);
    debug_assert!(k < Q);
    let bases = core::array::from_fn(|j| j * Q * STRIDE_W * 8);
    // SAFETY: `chunk.len() == LANES * Q * STRIDE_W * 8`, `k < Q`, and `BYTE_OFF + 8 * LOAD_W <= STRIDE_W * 8`.
    unsafe {
        x86::absorb_keyed_const_ptr::<LOAD_W>(
            dst.as_mut_ptr(),
            chunk.as_ptr().add(k * STRIDE_W * 8),
            &bases,
            BYTE_OFF,
        );
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
#[inline(always)]
fn leaf_q32<const Q: usize>(key: &[u64; 4], b: &mut [Backend; 51], chunk: &[u8], k: usize) -> Digests {
    read_q::<32, 32, 0, Q>(chunk, k, (&mut b[4..36]).try_into().unwrap());
    for i in 0..4 {
        b[i] = Backend::splat(key[i]);
    }
    sponge(b)
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
#[inline(always)]
fn leaf4_q<const W: usize, const Q: usize>(key: &[u64; 4], b: &mut [Backend; 68], chunk: &[u8], k: usize) -> Digests {
    match W {
        // Skip-Align-Load (`Pack-v30A`): skip first 32 B alignment padding, load only 60 authenticated words into `b[4..64]`.
        64 => read_q::<64, 60, 32, Q>(chunk, k, (&mut b[4..64]).try_into().unwrap()),
        60 => read_q::<60, 60, 0, Q>(chunk, k, (&mut b[4..64]).try_into().unwrap()),
        58 => read_q::<58, 58, 0, Q>(chunk, k, (&mut b[4..62]).try_into().unwrap()),
        _ => unreachable!(),
    }
    for i in 0..4 {
        b[i] = Backend::splat(key[i]);
    }
    sponge(b)
}

/// Group four leaf packets at one cursor, fold twice, and carry the result
/// through the remaining three or four levels (3-perm leaves). `#[inline(never)]` keeps each
/// `(W, TRIM)` specialization in its own tight stack frame instead of bloating `hash_windows`.
#[inline(never)]
fn windows<const W: usize, const TRIM: bool>(key: &[u64; 4], data: &[u8], depth: usize, roots: &mut [Digest]) {
    const {
        assert!(W == 32 || W == 36 || W == 48);
    }
    let zero = Backend::splat(0);
    let mut b = [zero; 51];
    let pad = if W == 32 { 36 } else { 50 };
    b[pad] = Backend::splat(u64::from(PAD_FIRST));
    b[50] = b[50].xor(Backend::splat(END_BIT));
    let mut node = [zero; 17];
    node[12] = Backend::splat(u64::from(PAD_FIRST));
    node[16] = Backend::splat(END_BIT);
    let packet = LANES * W * 8;
    let mut pending = [[zero; 4]; 5];
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    if W == 32 && depth >= 3 && pack30a_win_mode() == 8 {
        for (group, out) in data
            .chunks_exact(packet << depth)
            .zip(roots.chunks_exact_mut(LANES))
        {
            for (i, chunk) in group.chunks_exact(8 * packet).enumerate() {
                let l0 = leaf_q32::<8>(key, &mut b, chunk, 0);
                let l1 = leaf_q32::<8>(key, &mut b, chunk, 1);
                let p0 = pair_direct::<TRIM>(key, &mut node, l0, l1);
                let l2 = leaf_q32::<8>(key, &mut b, chunk, 2);
                let l3 = leaf_q32::<8>(key, &mut b, chunk, 3);
                let p1 = pair_direct::<TRIM>(key, &mut node, l2, l3);
                let q0 = pair_direct::<TRIM>(key, &mut node, p0, p1);
                let l4 = leaf_q32::<8>(key, &mut b, chunk, 4);
                let l5 = leaf_q32::<8>(key, &mut b, chunk, 5);
                let p2 = pair_direct::<TRIM>(key, &mut node, l4, l5);
                let l6 = leaf_q32::<8>(key, &mut b, chunk, 6);
                let l7 = leaf_q32::<8>(key, &mut b, chunk, 7);
                let p3 = pair_direct::<TRIM>(key, &mut node, l6, l7);
                let q1 = pair_direct::<TRIM>(key, &mut node, p2, p3);
                let mut cur = pair_direct::<TRIM>(key, &mut node, q0, q1);
                let h = i.trailing_ones() as usize;
                for &prev in &pending[..h] {
                    cur = pair::<TRIM>(key, &mut node, prev, cur);
                }
                pending[h] = cur;
            }
            digests4(&pending[depth - 3], out.as_flattened_mut().try_into().unwrap());
        }
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    if W == 32 && depth >= 2 && pack30a_win_mode() == 4 {
        for (group, out) in data
            .chunks_exact(packet << depth)
            .zip(roots.chunks_exact_mut(LANES))
        {
            for (i, chunk) in group.chunks_exact(4 * packet).enumerate() {
                let l0 = leaf_q32::<4>(key, &mut b, chunk, 0);
                let l1 = leaf_q32::<4>(key, &mut b, chunk, 1);
                let left = pair_direct::<TRIM>(key, &mut node, l0, l1);
                let r0 = leaf_q32::<4>(key, &mut b, chunk, 2);
                let r1 = leaf_q32::<4>(key, &mut b, chunk, 3);
                let right = pair_direct::<TRIM>(key, &mut node, r0, r1);
                let mut cur = pair_direct::<TRIM>(key, &mut node, left, right);
                let h = i.trailing_ones() as usize;
                for &prev in &pending[..h] {
                    cur = pair::<TRIM>(key, &mut node, prev, cur);
                }
                pending[h] = cur;
            }
            digests4(&pending[depth - 2], out.as_flattened_mut().try_into().unwrap());
        }
        return;
    }
    for (group, out) in data
        .chunks_exact(packet << depth)
        .zip(roots.chunks_exact_mut(LANES))
    {
        for (i, window) in group.chunks_exact(4 * packet).enumerate() {
            // The four offsets are constants. A captured, out-of-line
            // closure here would require computing its row bounds per call.
            let l0 = leaf::<W>(key, &mut b, &window[..packet]);
            let l1 = leaf::<W>(key, &mut b, &window[packet..2 * packet]);
            let left = pair::<TRIM>(key, &mut node, l0, l1);
            let r0 = leaf::<W>(key, &mut b, &window[2 * packet..3 * packet]);
            let r1 = leaf::<W>(key, &mut b, &window[3 * packet..]);
            let right = pair::<TRIM>(key, &mut node, r0, r1);
            let mut cur = pair::<TRIM>(key, &mut node, left, right);
            let h = i.trailing_ones() as usize;
            for &prev in &pending[..h] {
                cur = pair::<TRIM>(key, &mut node, prev, cur);
            }
            pending[h] = cur;
        }
        digests4(&pending[depth - 2], out.as_flattened_mut().try_into().unwrap());
    }
}

/// 2-perm (`[Backend; 34]`) variant of [`windows`] for `Full28` (`224 B`) and `Full29` (`232 B`)
/// `P17-2PERM` leaf rows (`32 B` key + `224/232 B` leaf = `32/33` words -> 2 Keccak permutations).
#[inline(never)]
fn windows2<const W: usize, const TRIM: bool>(key: &[u64; 4], data: &[u8], depth: usize, roots: &mut [Digest]) {
    const {
        assert!(W == 28 || W == 29);
    }
    let zero = Backend::splat(0);
    let mut b = [zero; 34];
    if W == 28 {
        b[32] = Backend::splat(u64::from(PAD_FIRST));
        b[33] = Backend::splat(END_BIT);
    } else {
        b[33] = Backend::splat(u64::from(PAD_FIRST) | END_BIT);
    }
    let mut node = [zero; 17];
    node[12] = Backend::splat(u64::from(PAD_FIRST));
    node[16] = Backend::splat(END_BIT);
    let packet = LANES * W * 8;
    let mut pending = [[zero; 4]; 5];
    for (group, out) in data
        .chunks_exact(packet << depth)
        .zip(roots.chunks_exact_mut(LANES))
    {
        for (i, window) in group.chunks_exact(4 * packet).enumerate() {
            let l0 = leaf2::<W>(key, &mut b, &window[..packet]);
            let l1 = leaf2::<W>(key, &mut b, &window[packet..2 * packet]);
            let left = pair::<TRIM>(key, &mut node, l0, l1);
            let r0 = leaf2::<W>(key, &mut b, &window[2 * packet..3 * packet]);
            let r1 = leaf2::<W>(key, &mut b, &window[3 * packet..]);
            let right = pair::<TRIM>(key, &mut node, r0, r1);
            let mut cur = pair::<TRIM>(key, &mut node, left, right);
            let h = i.trailing_ones() as usize;
            for &prev in &pending[..h] {
                cur = pair::<TRIM>(key, &mut node, prev, cur);
            }
            pending[h] = cur;
        }
        digests4(&pending[depth - 2], out.as_flattened_mut().try_into().unwrap());
    }
}

#[inline(always)]
fn leaf4<const W: usize>(key: &[u64; 4], b: &mut [Backend; 68], data: &[u8]) -> Digests {
    match W {
        // Aligned 64-word row: first 4 words are alignment padding overwritten below by `key[0..4]`.
        64 => read::<64>(data, (&mut b[0..64]).try_into().unwrap()),
        60 => read::<60>(data, (&mut b[4..64]).try_into().unwrap()),
        58 => read::<58>(data, (&mut b[4..62]).try_into().unwrap()),
        _ => unreachable!(),
    }
    for i in 0..4 {
        b[i] = Backend::splat(key[i]);
    }
    sponge(b)
}

/// 4-perm (`[Backend; 68]`) variant of [`windows`] for `Full58` (`464 B`), `Full60` (`480 B`), and
/// `Aligned60` (`512 B` stride with 32 B alignment prefix + `480 B` leaf) Shape-B L0 rows.
#[inline(never)]
fn windows4<const W: usize, const TRIM: bool>(key: &[u64; 4], data: &[u8], depth: usize, roots: &mut [Digest]) {
    const {
        assert!(W == 58 || W == 60 || W == 64);
    }
    let zero = Backend::splat(0);
    let mut b = [zero; 68];
    let pad = if W == 58 { 62 } else { 64 };
    b[pad] = Backend::splat(u64::from(PAD_FIRST));
    b[67] = Backend::splat(END_BIT);
    let mut node = [zero; 17];
    node[12] = Backend::splat(u64::from(PAD_FIRST));
    node[16] = Backend::splat(END_BIT);
    let packet = LANES * W * 8;
    let mut pending = [[zero; 4]; 5];
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    if depth >= 2 && pack30a_win_mode() != 0 {
        for (group, out) in data
            .chunks_exact(packet << depth)
            .zip(roots.chunks_exact_mut(LANES))
        {
            for (i, chunk) in group.chunks_exact(4 * packet).enumerate() {
                let l0 = leaf4_q::<W, 4>(key, &mut b, chunk, 0);
                let l1 = leaf4_q::<W, 4>(key, &mut b, chunk, 1);
                let left = pair_direct::<TRIM>(key, &mut node, l0, l1);
                let r0 = leaf4_q::<W, 4>(key, &mut b, chunk, 2);
                let r1 = leaf4_q::<W, 4>(key, &mut b, chunk, 3);
                let right = pair_direct::<TRIM>(key, &mut node, r0, r1);
                let mut cur = pair_direct::<TRIM>(key, &mut node, left, right);
                let h = i.trailing_ones() as usize;
                for &prev in &pending[..h] {
                    cur = pair::<TRIM>(key, &mut node, prev, cur);
                }
                pending[h] = cur;
            }
            digests4(&pending[depth - 2], out.as_flattened_mut().try_into().unwrap());
        }
        return;
    }
    for (group, out) in data
        .chunks_exact(packet << depth)
        .zip(roots.chunks_exact_mut(LANES))
    {
        for (i, window) in group.chunks_exact(4 * packet).enumerate() {
            let l0 = leaf4::<W>(key, &mut b, &window[..packet]);
            let l1 = leaf4::<W>(key, &mut b, &window[packet..2 * packet]);
            let left = pair::<TRIM>(key, &mut node, l0, l1);
            let r0 = leaf4::<W>(key, &mut b, &window[2 * packet..3 * packet]);
            let r1 = leaf4::<W>(key, &mut b, &window[3 * packet..]);
            let right = pair::<TRIM>(key, &mut node, r0, r1);
            let mut cur = pair::<TRIM>(key, &mut node, left, right);
            let h = i.trailing_ones() as usize;
            for &prev in &pending[..h] {
                cur = pair::<TRIM>(key, &mut node, prev, cur);
            }
            pending[h] = cur;
        }
        digests4(&pending[depth - 2], out.as_flattened_mut().try_into().unwrap());
    }
}

/// Full packets only. A declined request leaves the output unchanged.
pub fn hash_windows(
    key: &Digest,
    layout: WindowRows,
    data: &[u8],
    depth: usize,
    trim: bool,
    roots: &mut [Digest],
) -> bool {
    use WindowRows::*;
    if !matches!(depth, 5 | 6) || roots.is_empty() || roots.len() % LANES != 0 {
        return false;
    }
    let stride = match layout {
        Aligned46 => 384,
        Distinct36 => 288,
        Full32 => 256,
        Full29 => 232,
        Full28 => 224,
        Full58 => 464,
        Full60 => 480,
        Aligned60 => 512,
    };
    if roots.len().checked_mul(stride << depth) != Some(data.len()) {
        return false;
    }
    let k = &core::array::from_fn(|i| u64::from_le_bytes(*key[8 * i..].first_chunk().unwrap()));
    match (layout, trim) {
        (Aligned46, false) => windows::<48, false>(k, data, depth, roots),
        (Distinct36, true) => windows::<36, true>(k, data, depth, roots),
        (Full32, false) => windows::<32, false>(k, data, depth, roots),
        (Full32, true) => windows::<32, true>(k, data, depth, roots),
        (Full29, false) => windows2::<29, false>(k, data, depth, roots),
        (Full29, true) => windows2::<29, true>(k, data, depth, roots),
        (Full28, false) => windows2::<28, false>(k, data, depth, roots),
        (Full28, true) => windows2::<28, true>(k, data, depth, roots),
        (Full58, false) => windows4::<58, false>(k, data, depth, roots),
        (Full58, true) => windows4::<58, true>(k, data, depth, roots),
        (Full60, false) => windows4::<60, false>(k, data, depth, roots),
        (Full60, true) => windows4::<60, true>(k, data, depth, roots),
        (Aligned60, false) => windows4::<64, false>(k, data, depth, roots),
        (Aligned60, true) => windows4::<64, true>(k, data, depth, roots),
        _ => return false,
    }
    true
}

#[cfg(test)]
mod pack12_window_tests {
    use super::*;

    fn next_u64(seed: &mut u64) -> u64 {
        *seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn ref_root_from_leaves(key: &Digest, mut leaves: Vec<Digest>, trim: bool) -> Digest {
        while leaves.len() > 1 {
            let mut next = Vec::with_capacity(leaves.len() / 2);
            for pair in leaves.chunks_exact(2) {
                let mut img = [0u8; 96];
                img[..32].copy_from_slice(key);
                img[32..64].copy_from_slice(&pair[0]);
                img[64..96].copy_from_slice(&pair[1]);
                if trim {
                    img[32 + 24] &= crate::TRIM_MASK_B24;
                    img[64 + 24] &= crate::TRIM_MASK_B24;
                }
                next.push(hash_from_state(&img, &[0; STATE_LANES]));
            }
            leaves = next;
        }
        leaves[0]
    }

    fn expand_distinct36(row: &[u8]) -> [u8; 46 * 8] {
        let mut out = [0u8; 46 * 8];
        let w = |i: usize| &row[8 * i..8 * i + 8];
        // Words 0..3 stay zero (matching b[4..7] = 0).
        for i in 0..20 {
            out[8 * (3 + i)..8 * (4 + i)].copy_from_slice(w(i));
        }
        for i in 0..3 {
            out[8 * (23 + i)..8 * (24 + i)].copy_from_slice(w(20));
        }
        for i in 0..5 {
            out[8 * (26 + i)..8 * (27 + i)].copy_from_slice(w(21 + i));
        }
        for i in 0..3 {
            out[8 * (31 + i)..8 * (32 + i)].copy_from_slice(w(26));
        }
        for i in 0..5 {
            out[8 * (34 + i)..8 * (35 + i)].copy_from_slice(w(27 + i));
        }
        for i in 0..3 {
            out[8 * (39 + i)..8 * (40 + i)].copy_from_slice(w(26));
        }
        for i in 0..4 {
            out[8 * (42 + i)..8 * (43 + i)].copy_from_slice(w(32 + i));
        }
        out
    }

    #[test]
    fn pack12_window_matches_reference() {
        let mut seed = 0x076C_51D0_9999_1234u64;
        let key: Digest = core::array::from_fn(|_| next_u64(&mut seed) as u8);
        let configs = [
            (WindowRows::Aligned46, false, 48usize),
            (WindowRows::Distinct36, true, 36usize),
            (WindowRows::Full32, false, 32usize),
            (WindowRows::Full32, true, 32usize),
            (WindowRows::Full29, false, 29usize),
            (WindowRows::Full29, true, 29usize),
            (WindowRows::Full28, false, 28usize),
            (WindowRows::Full28, true, 28usize),
            (WindowRows::Full58, false, 58usize),
            (WindowRows::Full58, true, 58usize),
            (WindowRows::Full60, false, 60usize),
            (WindowRows::Full60, true, 60usize),
            (WindowRows::Aligned60, false, 64usize),
            (WindowRows::Aligned60, true, 64usize),
        ];
        for &(layout, trim, words) in &configs {
            let stride = words * 8;
            for &depth in &[5usize, 6usize] {
                let n_roots = 2 * LANES;
                let n_leaves = n_roots << depth;
                let data: Vec<u8> = (0..n_leaves * stride).map(|_| next_u64(&mut seed) as u8).collect();
                let mut got = vec![[0u8; 32]; n_roots];
                assert!(hash_windows(&key, layout, &data, depth, trim, &mut got));

                // Reference: `group` holds `LANES` consecutive subtrees of `sub = 1 << depth` contiguous leaves each.
                let sub = 1usize << depth;
                let group_bytes = LANES * sub * stride;
                for g in 0..(n_roots / LANES) {
                    let group = &data[g * group_bytes..(g + 1) * group_bytes];
                    for lane in 0..LANES {
                        let sub_data = &group[lane * sub * stride..(lane + 1) * sub * stride];
                        let mut leaves = Vec::with_capacity(sub);
                        for p in 0..sub {
                            let row = &sub_data[p * stride..(p + 1) * stride];
                            let mut img = Vec::new();
                            img.extend_from_slice(&key);
                            match layout {
                                WindowRows::Aligned46 => img.extend_from_slice(&row[16..]),
                                WindowRows::Aligned60 => img.extend_from_slice(&row[32..]),
                                WindowRows::Distinct36 => img.extend_from_slice(&expand_distinct36(row)),
                                WindowRows::Full32
                                | WindowRows::Full29
                                | WindowRows::Full28
                                | WindowRows::Full58
                                | WindowRows::Full60 => img.extend_from_slice(row),
                            }
                            leaves.push(hash_from_state(&img, &[0; STATE_LANES]));
                        }
                        let want = ref_root_from_leaves(&key, leaves, trim);
                        assert_eq!(
                            got[g * LANES + lane],
                            want,
                            "window mismatch layout={layout:?} trim={trim} depth={depth} g={g} lane={lane}"
                        );
                    }
                }
            }
        }
    }
}
