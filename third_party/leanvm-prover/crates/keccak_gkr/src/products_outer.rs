use primitives::field::F128;
use verifier::keccak::{BITS, EMBED_BITS, PACK, PRODUCT_BITS, RMFE_EMBED, RMFE_PROJECT};

use crate::kernels::PACKS;
use crate::prover::{PART, PART_WORDS, Part};
use crate::rmfe::RMFE;
use crate::witness::{BLOCK_WORDS, words};

const OUTER: [usize; 31] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16,
    30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45,
];
const _: () = assert!(PACK == 16 && PACKS == 32 && BLOCK_WORDS == 8 && EMBED_BITS == 24 && PRODUCT_BITS == 47);

const INVERSE: [u64; PRODUCT_BITS] = {
    let mut rows = [0u64; PRODUCT_BITS];
    let mut inverse = [0u64; PRODUCT_BITS];
    let mut index = 0;
    while index < PRODUCT_BITS {
        rows[index] = if index < PACK { RMFE_PROJECT[index] } else { 1 << OUTER[index - PACK] };
        inverse[index] = 1 << index;
        index += 1;
    }
    let mut column = 0;
    while column < PRODUCT_BITS {
        let mut pivot = column;
        while pivot < PRODUCT_BITS && rows[pivot] >> column & 1 == 0 {
            pivot += 1;
        }
        assert!(pivot < PRODUCT_BITS);
        rows.swap(pivot, column);
        inverse.swap(pivot, column);
        let mut row = 0;
        while row < PRODUCT_BITS {
            if row != column && rows[row] >> column & 1 != 0 {
                rows[row] ^= rows[column];
                inverse[row] ^= inverse[column];
            }
            row += 1;
        }
        column += 1;
    }
    inverse
};

pub(super) fn coefficients(sums: &[F128]) -> Vec<[F128; PRODUCT_BITS]> {
    (0..PACKS).map(|pack| {
        let base = PART_WORDS * 64 * (pack / PART) + 16 * (pack % PART);
        INVERSE.map(|mut mask| {
            let mut value = F128::ZERO;
            while mask != 0 {
                let bit = mask.trailing_zeros() as usize;
                let slot = bit + usize::from(bit >= 31);
                value += sums[base + (slot / 16) * 16 * PART + slot % 16];
                mask &= mask - 1;
            }
            value
        })
    }).collect()
}

const SELECT: [u16; EMBED_BITS + 32] = {
    let mut masks = [0; EMBED_BITS + 32];
    let mut position = 0;
    while position < PACK {
        let image = RMFE_EMBED[position] as u64;
        let mut linear = 0;
        let mut bit = 0;
        while bit < EMBED_BITS {
            if RMFE.ones >> bit & 1 != 0 {
                linear ^= image << bit;
            }
            masks[bit] |= (((image >> bit) & 1) as u16) << position;
            bit += 1;
        }
        bit = 0;
        while bit < OUTER.len() {
            let slot = bit + (bit >= 15) as usize;
            masks[EMBED_BITS + slot] |= (((linear >> OUTER[bit]) & 1) as u16) << position;
            bit += 1;
        }
        position += 1;
    }
    masks
};

#[cfg(target_feature = "avx512f")]
use core::arch::x86_64::{__m512i as Register, _mm512_xor_si512 as xor, _mm512_and_si512 as and,
    _mm512_sll_epi64 as shift_left, _mm512_srl_epi64 as shift_right};
#[cfg(not(target_feature = "avx512f"))]
use core::arch::x86_64::{__m128i as Register, _mm_xor_si128 as xor, _mm_and_si128 as and,
    _mm_sll_epi64 as shift_left, _mm_srl_epi64 as shift_right};

#[derive(Clone, Copy)]
struct Plane(Register);

impl Plane {
    const ZERO: Self = Self::new([0; PART / 4]);

    #[inline(always)]
    const fn new(data: [u64; PART / 4]) -> Self {
        Self(unsafe { core::mem::transmute(data) })
    }

    #[inline(always)]
    fn words(self) -> [u64; PART / 4] {
        unsafe { core::mem::transmute(self.0) }
    }

    #[inline(always)]
    fn xor(self, other: Self) -> Self {
        Self(unsafe { xor(self.0, other.0) })
    }

    #[inline(always)]
    fn add_product(self, left: Self, right: Self) -> Self {
        Self(unsafe { xor(self.0, and(left.0, right.0)) })
    }
}

#[inline(always)]
fn exchange<const SHIFT: usize, const MASK: u64>(planes: &mut [Plane; 16]) {
    unsafe {
        let shift = core::arch::x86_64::_mm_cvtsi32_si128(SHIFT as i32);
        let mask = Plane::new([MASK; PART / 4]);
        for pair in 0..8 {
            let first = (pair / SHIFT) * (2 * SHIFT) + pair % SHIFT;
            let second = first + SHIFT;
            let left = planes[first].0;
            let right = planes[second].0;
            let delta = and(xor(shift_right(left, shift), right), mask.0);
            planes[first] = Plane(xor(left, shift_left(delta, shift)));
            planes[second] = Plane(xor(right, delta));
        }
    }
}

#[inline(always)]
fn transpose(planes: &mut [Plane; 16]) {
    exchange::<1, 0x5555555555555555>(planes);
    exchange::<2, 0x3333333333333333>(planes);
    exchange::<4, 0x0f0f0f0f0f0f0f0f>(planes);
    exchange::<8, 0x00ff00ff00ff00ff>(planes);
}

#[inline(always)]
fn images(mut planes: [Plane; 16]) -> [Plane; EMBED_BITS + 32] {
    transpose(&mut planes);
    #[inline(always)]
    fn linear<const INDEX: usize>(planes: &[Plane; PACK]) -> Plane {
        let mut sum = Plane::ZERO;
        for bit in 0..PACK {
            if SELECT[INDEX] >> bit & 1 != 0 {
                sum = sum.xor(planes[bit]);
            }
        }
        sum
    }
    macro_rules! images {
        ($($index:literal),*) => { [$(linear::<$index>(&planes)),*] };
    }
    images!(
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
        16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
        32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47,
        48, 49, 50, 51, 52, 53, 54, 55
    )
}

#[inline(always)]
fn outer<const DEGREE: usize, const SLOT: usize>(
    current: &[Plane; EMBED_BITS + 32],
    middle: &[Plane; EMBED_BITS + 32],
    last: &[Plane; EMBED_BITS + 32],
) -> Plane {
    const { assert!(SLOT == 15 && DEGREE == 47 || DEGREE == OUTER[SLOT - (SLOT >= 16) as usize]) };
    let mut sum = current[EMBED_BITS + SLOT].xor(last[EMBED_BITS + SLOT]);
    for index in DEGREE.saturating_sub(EMBED_BITS - 1)..=DEGREE.min(EMBED_BITS - 1) {
        sum = sum.add_product(middle[index], last[DEGREE - index]);
    }
    sum
}

pub(super) fn block_payloads(block: &[u64], payloads: &mut [[Part; BITS]], active: [bool; 5]) {
    for (part, output) in payloads.iter_mut().enumerate() {
        let offset = part * PART / 4;
        for row in 0..5 {
            // The digit schedules only reference positions with nonzero weight.
            if !active[row] {
                continue;
            }
            for start in (0..64).step_by(16) {
                let position = |column: usize| (5 * row + column) * 64 + start;
                let raw: [[Plane; 16]; 5] = std::array::from_fn(|column| {
                    std::array::from_fn(|slice| {
                        let input = words(block, position(column) + slice);
                        Plane::new(*input[offset..].first_chunk().unwrap())
                    })
                });
                let maps = raw.map(images);
                for column in 0..5 {
                    let middle = (column + 1) % 5;
                    let last = (column + 2) % 5;
                    macro_rules! evaluate {
                        ($($degree:literal => $slot:literal),*) => {
                            [$(outer::<$degree, $slot>(&maps[column], &maps[middle], &maps[last])),*]
                        };
                    }
                    let mut low = evaluate!(
                        1 => 0, 2 => 1, 3 => 2, 4 => 3, 5 => 4, 6 => 5, 7 => 6, 8 => 7,
                        9 => 8, 10 => 9, 11 => 10, 12 => 11, 13 => 12, 15 => 13, 16 => 14, 47 => 15
                    );
                    let mut high = evaluate!(
                        30 => 16, 31 => 17, 32 => 18, 33 => 19, 34 => 20, 35 => 21, 36 => 22, 37 => 23,
                        38 => 24, 39 => 25, 40 => 26, 41 => 27, 42 => 28, 43 => 29, 44 => 30, 45 => 31
                    );
                    transpose(&mut low);
                    transpose(&mut high);
                    let targets = &mut output[position(column)..][..16];
                    for (slice, target) in targets.iter_mut().enumerate() {
                        let chi = raw[column][slice].xor(raw[last][slice]).add_product(raw[middle][slice], raw[last][slice]);
                        let fields = target.0.as_chunks_mut::<{ PART / 4 }>().0;
                        fields[0] = chi.words();
                        fields[1] = low[slice].words();
                        fields[2] = high[slice].words();
                    }
                }
            }
        }
    }
}
