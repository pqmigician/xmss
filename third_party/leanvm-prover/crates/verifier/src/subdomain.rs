//! Base-field coordinates for an additive RS domain contained in GF(2^32).
//! An outer quadratic component spans the rest of GF(2^64) when more than 32 basis vectors are requested.
use std::cell::Cell;
use std::marker::PhantomData;
use std::rc::Rc;
use std::sync::OnceLock;

thread_local! {
    static SUBFIELD: Cell<bool> = const { Cell::new(false) };
}

/// A protocol root chooses its evaluation domain for the duration of the call.
/// The worker pool propagates the root's selection for each dispatch.
pub struct DomainScope {
    previous: bool,
    // Restore only on the originating thread.
    _thread: PhantomData<Rc<()>>,
}

impl Drop for DomainScope {
    fn drop(&mut self) {
        SUBFIELD.set(self.previous);
    }
}

#[must_use]
pub fn enter(enabled: bool) -> DomainScope {
    DomainScope { previous: SUBFIELD.replace(enabled), _thread: PhantomData }
}

pub fn active() -> bool { SUBFIELD.get() }
pub const BASIS: [u64;64] = [
    0x0000000000000001, 0xb8c446ceee050a0a, 0xe59371a0b19f7702, 0x5c79d7311f0ac950,
    0x58ac9a23d208ac45, 0x507db9592f84844d, 0xad24c1983a866600, 0x5e15840fbae936c3,
    0xfcc2ab3699fc7c7d, 0x199a05ca03006052, 0xaf54807df1cabd91, 0x5eb72afd85025c89,
    0xae2f2da36409dd9a, 0xfb20ee9b22f7def3, 0xe9584eecc4a45719, 0x1e04433d5888d53b,
    0x4136253abfe763cc, 0xa00c96c8f614b0f7, 0x1dd8ddac15ac67a8, 0x405b386955231e9e,
    0xfe07faf285508130, 0x0bf4d53553e22d10, 0xec0bb6c37bfb4031, 0xb398486973503bc7,
    0xbf0c6b463a3ced69, 0x1f51dad88c98fb65, 0x05b339124a4e88f3, 0x42ecedebb5f2ae41,
    0x4acae9d1a60e1a70, 0xa125d8e2afb19a15, 0x0d5c41f1e166752e, 0x0b297761883bf096,
    0x0000000000000002, 0x71888d9ddc0a140f, 0xcb26e341633eee1f, 0xb8f3ae623e1592a0,
    0xb1593447a411588a, 0xa0fb72b25f09089a, 0x5a498330750ccc1b, 0xbc2b081f75d26d86,
    0xf985566d33f8f8e1, 0x33340b940600c0a4, 0x5ea900fbe3957b39, 0xbd6e55fb0a04b912,
    0x5c5e5b46c813bb2f, 0xf641dd3645efbdfd, 0xd2b09dd98948ae29, 0x3c08867ab111aa76,
    0x826c4a757fcec798, 0x40192d91ec2961f5, 0x3bb1bb582b58cf50, 0x80b670d2aa463d3c,
    0xfc0ff5e50aa1027b, 0x17e9aa6aa7c45a20, 0xd8176d86f7f68079, 0x673090d2e6a07795,
    0x7e18d68c7479dac9, 0x3ea3b5b11931f6ca, 0x0b667224949d11e6, 0x85d9dbd76be55c82,
    0x9595d3a34c1c34e0, 0x424bb1c55f633431, 0x1ab883e3c2ccea5c, 0x1652eec31077e12c,
];
const INVERSE: [u64;64] = [
    0x0000000000000001, 0x0000000100000000, 0xbdd9e32600000002, 0x4a9daaefdc0ceaf5,
    0xdd3821a1953b55de, 0x70645ecb1dcf6ffb, 0x3b8244a0e0c8bd96, 0x68be7ef777048940,
    0x232a9db8d17cfdee, 0x33ae9a4646553b70, 0x6f34edc9675d348c, 0x8306304dde69db92,
    0x44bbaf9da1b34c23, 0xf0b175a789775f3a, 0x03b4a54246ddc7f7, 0x6b806a8707694a84,
    0xe3ffd00cd700d50e, 0xcf7b5b5160408ca1, 0x8666503839499a1b, 0xc0126955ab738cc9,
    0x2156cb08279bfe13, 0xa893a59142ad9610, 0x4f237c35f698679b, 0x40f3df079e46f86a,
    0xc03e769781e7be0e, 0x6c4d59b627c3c197, 0x507da087d89ab36c, 0x140ed69fa0fb410e,
    0x1d96362e281dad3e, 0xdfa2929b3b2c6c5c, 0xe72928cf18fa098f, 0xac0091c169ed7d27,
    0x6d6cfba7ffbe0f3b, 0x503afd9edad9f74e, 0xe52ff850a075fb3c, 0x44bb23f96de0dc19,
    0xa0a9b6ac897647f2, 0x5d580c72e6ec41e1, 0xf9c30596bab018e4, 0xbab2cda654392795,
    0x21a9c479d2dab7f5, 0xb0910193435388f2, 0x09d14fbbc69d2f9f, 0x215590ad13a29f76,
    0xfa3da77742ab215a, 0xfa439d8653c46257, 0xd49eaed7533817b5, 0x312c86410e827117,
    0xfb60be5462590c82, 0x86b427ff517e5011, 0xf8fdb176aad76347, 0x5cee600556444e55,
    0x792ae9f8b9dcc00a, 0x0d4ac540f255d3f0, 0x51d6e8a21a958a80, 0x656d250aa3add144,
    0x6fa1462ccada4a14, 0xb6636454df428c58, 0xbcc9553bcb79e411, 0xffc4b71cde2d86cf,
    0x903c7d6958364281, 0x7b3de32c87c7d66b, 0x92af9beef67bc658, 0x249bdf9582e01b65,
];

type Table = [[u64;256];8];
fn make_table(b: &[u64;64]) -> Table {
    let mut out = [[0;256];8];
    for (i,row) in out.iter_mut().enumerate() {
        for j in 1usize..256 {
            row[j]=row[j & (j-1)] ^ b[8*i + j.trailing_zeros() as usize];
        }
    }
    out
}
#[inline]
fn mapped(v:u64,table:&Table) -> u64 {
    v.to_le_bytes().into_iter().zip(table).fold(0, |a,(x,row)| a ^ row[x as usize])
}
pub fn expand(v:u64)->u64 {
    static T: OnceLock<Table> = OnceLock::new();
    mapped(v,T.get_or_init(|| make_table(&BASIS)))
}
pub fn contract(v:u64)->u64 {
    static T: OnceLock<Table> = OnceLock::new();
    mapped(v,T.get_or_init(|| make_table(&INVERSE)))
}
#[inline]
pub fn point(p:u64)->u64 { if active() {expand(p)} else {p} }
#[inline]
pub fn vector(i:usize)->u64 { if active() {BASIS[i]} else {1u64<<i} }
