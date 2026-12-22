//! lvm6 (`early-release`): a witness's round states (the data tree's: 1.22 GiB at P17S's 2^18 blocks) are handed,
//! when the witness is dropped, to the release hook the prover may install (`primitives::release`) instead of being
//! freed: the prover returns those pages to the kernel on a helper thread while it proves the rest of the step, so
//! the process's exit (whose teardown is timed) has fewer pages to tear down.

pub use primitives::release::{Release, set_release};

/// 64-byte aligned cache line of 8 `u64` words so `vmovntdq` streaming stores in `rf_fused_round` are always aligned.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Line([u64; 8]);

/// A witness's words: a 64-byte aligned `Vec<Line>`, given to the release hook (if any) when dropped.
pub(crate) struct Words(Vec<Line>);

impl Words {
    /// # Safety
    /// As `primitives::uninit_vec`: the caller writes every word before reading it; `len` must be a multiple of 8.
    pub(crate) unsafe fn uninit(len: usize) -> Self {
        assert!(len.is_multiple_of(8), "witness buffer length must be a multiple of 8 words");
        let n = len / 8;
        let mut v: Vec<Line> = Vec::with_capacity(n);
        // SAFETY: `Line` wraps `[u64; 8]` (plain), and the caller writes every word before reading it.
        unsafe { v.set_len(n) };
        Words(v)
    }
}

impl std::ops::Deref for Words {
    type Target = [u64];
    fn deref(&self) -> &[u64] {
        // SAFETY: `Line` is `#[repr(C, align(64))]` wrapping `[u64; 8]` with no padding.
        unsafe { std::slice::from_raw_parts(self.0.as_ptr().cast::<u64>(), self.0.len() * 8) }
    }
}

impl std::ops::DerefMut for Words {
    fn deref_mut(&mut self) -> &mut [u64] {
        // SAFETY: `Line` is `#[repr(C, align(64))]` wrapping `[u64; 8]` with no padding.
        unsafe { std::slice::from_raw_parts_mut(self.0.as_mut_ptr().cast::<u64>(), self.0.len() * 8) }
    }
}

impl Drop for Words {
    fn drop(&mut self) {
        primitives::release::give(std::mem::take(&mut self.0));
    }
}
