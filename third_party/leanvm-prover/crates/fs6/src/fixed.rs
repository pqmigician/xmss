//! C34: ten level-0 lanes of shape B are fixed public codewords.
//!
//! After the conditional bit exchanges of `Lvm6SpongeTranspose` (lanes 0–15: bits 10–13 with 17–20; lanes 16–23:
//! bits 10–12 with 17–19; lanes 24–27: bits 11–12 with 17–18), lanes 4, 5, 6, 12, 13, 14 hold sponge rows
//! 4096–7167 of a half for state words 0–127, lanes 20, 21, 22 the same rows of both halves for state words
//! 128–191, and lane 26 rows 4096–6143 of both halves for state words 192–199 and the outputs `Y` 0–23. Those rows
//! absorb zero with no continuation, so every coefficient is a word of [`STATES`]: the Keccak-f states of the zero
//! input after 0, 3, …, 24 rounds. A row of the level-0 codeword then carries three values that depend on the
//! position alone ([`lanes`]), which the compact wire row leaves out (`CompactBVerify.L2Recover.recoverSponge`).

/// The zero input's Keccak-f state after `3k` rounds, `k = 0..9`, 25 words each (the first 224 words).
pub const STATES: [u64; 224] = [
    0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000,
    0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000,
    0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000,
    0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000,
    0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000,
    0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000,
    0x0000000000000000, 0x8030500001e0840c, 0x38ca983082300106, 0x08b0340041c14101,
    0x2002783081a00483, 0x10488c0040d14100, 0x00049840d3042220, 0x11932210b0700202,
    0x40038e20070020f0, 0x31953040d0600010, 0x60030c30241400c2, 0x0000a50434031950,
    0x003e0038090a8080, 0xc400828e0c100043, 0x0022263021081812, 0xc41c018a18108081,
    0x01840c580e382590, 0x3e08505001060000, 0x040c0061063a6584, 0x39801c4809030010,
    0x0a08402100074184, 0x80859c8008192199, 0xc700080080e020e2, 0x008584804017321c,
    0x4100180008e801a1, 0x06000c00c0063266, 0x43e30b96ff110a58, 0xd642c7df22b4173c,
    0xbfd660dfe2e0051d, 0xa303b734f55677e6, 0x37c05e405b01af0c, 0x0b5033314f45c5cb,
    0x44f0fbf5606f647a, 0x34fe5a6214181ed1, 0xb42abc5de738ddd5, 0x7a8e099fe258e5d8,
    0x2d6cbeb27c4bc219, 0xa58159b967a3ad93, 0xa4036d7eaf457157, 0x5f252e8e367f3dc8,
    0x5e8f6ad5d330526e, 0x4fcb128386812f6e, 0x02c154103bd90dd0, 0x375463e874af271c,
    0x1cee752edb4b48f6, 0x36e67b423707dcb0, 0xf36ba8b04378f57a, 0xcfcd9cecd3ade3d5,
    0x7fc73c7b61494b4c, 0xb913d9d348a8e89a, 0x1edca3008e4023a2, 0x309632a97ced9ce8,
    0x96cce37672278288, 0xb8b4102d555463a0, 0x781cb76c1b390af6, 0x5efe9079fbd06374,
    0x8c004295c6f66cea, 0x7063b2fd56e7e2e5, 0x5c202896127a3201, 0xde117f77f405d44b,
    0x93350e8d9591bc9e, 0x4735c6634ea08aa2, 0x479dabb00fd1751d, 0xd06cfd3ab48c6998,
    0xe4c33c7972e95e5c, 0x525049f077812bc0, 0x31a6e97ccae2238d, 0x43976056b7e1952d,
    0x4a71a7f66478dd99, 0x2adef1f0f476bc2f, 0xe9231008af083f0c, 0xf19d1873be49dca9,
    0xf7cc92e1c5618e18, 0x3aba6fb87aad63aa, 0x73f3b6a47154402f, 0x4577f0cb2ccb722a,
    0x4089b1d2ef5d3a26, 0x8409f6c9be239ecb, 0x12657d5a4568ead5, 0x4d9f3e32387e66d3,
    0x3be7f6680bb1c847, 0x61ed7fb0ce6ca6af, 0x3671348a3fbd6487, 0x81e9f633f01dcf03,
    0xab5eefa38e5546d9, 0x8298d4e430062494, 0x3229e84a8e1704c2, 0x56f221867a1b3140,
    0xdb7043cf08757bb2, 0x52de6de69935b888, 0x98a1c2d38194eda1, 0x9af85d4549fb53c7,
    0x667e09de6b59e740, 0xc08877b3d1a7a9f3, 0x5da108d19209739f, 0xe0e096ffe4ff71ea,
    0x77badafbfd43d602, 0x50a13329b93c785f, 0xf8ae145adffbe076, 0x366d5164bb8f0bb5,
    0x438298aa08f16a54, 0x06ee364e771b6bcf, 0xe658feaa402f4bd5, 0xd9c51e50969aab69,
    0x9473996fe1bb4ceb, 0xf51cb0626da6f085, 0xd2ea3cac414eb63b, 0xf55fd4ddbf081e7d,
    0xf666c3286f380b1d, 0xc9e47ebe6f50efb2, 0xd19df82730ea16b5, 0x03fb7294d1438d9b,
    0x40b5bb60943d81fe, 0x65dee655c35a4195, 0x53e3c5f2892e6bdb, 0x908c33b016575e0b,
    0xf135e2a8960f74e2, 0x4c225dea370a687d, 0x46230e694915f13e, 0x11c0069f4d346280,
    0x50b4ad11e821c365, 0xa027d4e0e1cd84da, 0x29ff28d8da171496, 0xe5800698cb3ae5b5,
    0x637658693c47003f, 0x8cbcfd35e82d3301, 0xfbdf32a8511a215a, 0x077cc8c29c4070d1,
    0xa1d7456dd43b2098, 0x628b689b07200e95, 0x67a8fa7ccafb6fcc, 0x4bc8b925db11fc4e,
    0x795330566efd965c, 0x12e5367ba3ec4777, 0x6256066085a1c509, 0x9a956cbbb31fa973,
    0x91282d2c07d3c3ea, 0x55c1963ad365f063, 0x471ab241a976b335, 0x8099b9e1f6f6e869,
    0x321a2cfbb72874a4, 0xf35acbbfb66c85ca, 0x56b6b30b89e00255, 0x84b0356a433bf9a8,
    0x853d1f0e8d821215, 0x508c1b026dafdc95, 0x7345ae61eb7c80a2, 0x87ccc9784dd9d4bf,
    0x3a624359f6a8b2b5, 0x6da5463417ce143f, 0xc801eff982630994, 0xcb967722d7e71945,
    0x8e72c3b2db12a66f, 0xeff0aac9862e6863, 0xcbcfe6fa8917f50f, 0xf0388aed43035577,
    0x76c4ebd02adac11a, 0x88f1abd844d153fd, 0x093ca1652def39a7, 0xafbd5eafaa200412,
    0x3cb75a7d2f1410e1, 0x5bbcb96cfede2e86, 0xedb9f9068bf73fef, 0xf29ee305774f5d41,
    0xdf8594cb00c06448, 0xb22a75014d2fbb08, 0x96cf2f872c22d061, 0x50bcac8b9823c48c,
    0xced2c9104a8bc9a6, 0x1064930f71891b9d, 0x6a81ca651589b15e, 0xa256c27254a4eaa6,
    0xf79babacba12d714, 0xa980d201aecc693b, 0xcb631a23adca9452, 0xdbdb6ee4e7362dc1,
    0xf1258f7940e1dde7, 0x84d5ccf933c0478a, 0xd598261ea65aa9ee, 0xbd1547306f80494d,
    0x8b284e056253d057, 0xff97a42d7f8e6fd4, 0x90fee5a0a44647c4, 0x8c5bda0cd6192e76,
    0xad30a6f71b19059c, 0x30935ab7d08ffc64, 0xeb5aa93f2317d635, 0xa9a6e6260d712103,
    0x81a57c16dbcf555f, 0x43b831cd0347c826, 0x01f22f1a11a5569f, 0x05e5635a21d9ae61,
    0x64befef28cc970f2, 0x613670957bc46611, 0xb87c5a554fd00ecb, 0x8c3ee88a1ccf32c8,
    0x940c7922ae3a2614, 0x1841f924a2c509e4, 0x16f53526e70465c2, 0x75f644e97f30a13b,
];

/// The novel basis' subspace-polynomial constants of bits `0..17` and their inverses (`nw9`'s, continued).
pub const SCALES: [u64; 17] = [
    0x0000000000000001, 0x0000000000000006, 0x0000000000000168, 0x0000000001166880,
    0x011616686880801b, 0x726b6e3c6e39234e, 0x796adf34d64462c2, 0x0f1060866be6fa9c,
    0x6a06f1b0a76acb05, 0xd2d14e471a7186d9, 0x6d55ab94bb5f9605, 0xd08c5570c6423a2a,
    0x00a0ca298b954731, 0x3c0e5429ac5cd413, 0x060d6932e7d924b1, 0xaa1f2d87fa7d5331,
    0x39eab2a541e0176a,
];
pub const INVERSES: [u64; 17] = [
    0x0000000000000001, 0x7ffffffffffffffb, 0xe5e85e85e85e85e0, 0xb32fb36d4f72ee46,
    0x1d7d9dd945b7684d, 0x3a59a1c278c8c6fe, 0x5d150a5737232061, 0x14f9e9fc49987a4a,
    0x788229ce420a4df9, 0x01ac2893ecf2d8a8, 0x95d8bbd3d0f01cdc, 0x527f28a9a99aee78,
    0xfbde55b014889276, 0xd46dd070900291c4, 0xfcd38b833613216b, 0xcb7f2c6ab63e6931,
    0x425b8ad6356b544b,
];

/// The level-0 lanes [`lanes`] predicts, with the index of their value.
pub const FIXED: [(usize, usize); 10] =
    [(4, 0), (5, 0), (6, 0), (12, 0), (13, 0), (14, 0), (20, 1), (21, 1), (22, 1), (26, 2)];

/// The coefficient of word `at` of fixed lane `lane` (`None`: the lane is not fixed).
pub const fn coefficient(lane: usize, at: usize) -> Option<u64> {
    let slot = at >> 14;
    Some(match lane {
        4..=6 | 12..=14 => STATES[8 * ((at >> 10) & 15) + slot],
        20..=22 => STATES[128 + 8 * ((at >> 10) & 7) + slot],
        26 => STATES[192 + 8 * ((at >> 11) & 3) + slot],
        _ => return None,
    })
}

/// `GF(2^64)` product, `x^64 = x^4 + x^3 + x + 1`.
pub const fn mul(mut a: u64, mut b: u64) -> u64 {
    let mut r = 0;
    while b != 0 {
        if b & 1 == 1 {
            r ^= a;
        }
        a = (a << 1) ^ ((a >> 63) * 0x1b);
        b >>= 1;
    }
    r
}

fn fold(coefficients: impl Iterator<Item = u64>, weights: &[u64]) -> u64 {
    let mut values: Vec<u64> = coefficients.collect();
    for &weight in weights {
        values = values.chunks_exact(2).map(|pair| pair[0] ^ mul(pair[1], weight)).collect();
    }
    assert_eq!(values.len(), 1);
    values[0]
}

/// The values at codeword position `pos` of lanes 4–6 and 12–14, of lanes 20–22, and of lane 26.
pub fn lanes(pos: usize) -> [u64; 3] {
    let mut weights = [0u64; 17];
    let mut value = pos as u64;
    for (weight, (&scale, &inverse)) in weights.iter_mut().zip(SCALES.iter().zip(&INVERSES)) {
        *weight = mul(value, inverse);
        value = mul(value, value ^ scale);
    }
    let scale = weights[..10].iter().fold(1, |product, &weight| mul(product, 1 ^ weight));
    let first = fold((0..128).map(|idx| STATES[8 * (idx % 16) + idx / 16]), &weights[10..]);
    let middle = fold((0..128).map(|idx| STATES[128 + 8 * (idx % 8) + idx / 16]), &weights[10..]);
    let last = fold((0..64).map(|idx| STATES[192 + 8 * (idx % 4) + idx / 8]), &weights[11..]);
    [mul(scale, first), mul(scale, middle), mul(mul(scale, 1 ^ weights[10]), last)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basis_constants() {
        let power = |base: u64| {
            let (mut result, mut square) = (1u64, base);
            for bit in 0..64 {
                if (u64::MAX - 1) >> bit & 1 == 1 {
                    result = mul(result, square);
                }
                square = mul(square, square);
            }
            result
        };
        let mut scales: Vec<u64> = Vec::new();
        for bit in 0..17 {
            let mut value = 1u64 << bit;
            for &earlier in &scales {
                value = mul(value, value ^ earlier);
            }
            scales.push(value);
            assert_eq!(mul(value, power(value)), 1);
            assert_eq!((SCALES[bit], INVERSES[bit]), (value, power(value)));
        }
    }

    #[test]
    fn coefficients_agree_with_the_tables() {
        for idx in 0..128 {
            assert_eq!(coefficient(13, idx << 10), Some(STATES[8 * (idx % 16) + idx / 16]));
            assert_eq!(coefficient(21, idx << 10), Some(STATES[128 + 8 * (idx % 8) + idx / 16]));
        }
        for idx in 0..64 {
            assert_eq!(coefficient(26, idx << 11), Some(STATES[192 + 8 * (idx % 4) + idx / 8]));
        }
        assert_eq!(coefficient(7, 0), None);
    }
}
