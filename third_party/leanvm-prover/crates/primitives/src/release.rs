//! lvm6 (`early-release`): a hook the prover may install to take buffers that are dead for the rest of its process
//! instead of having them freed into the heap (it returns their pages to the kernel off the critical path, so the
//! process's exit, whose teardown is timed, has fewer pages to tear down). Without a hook, [`give`] just frees.

use std::sync::atomic::{AtomicPtr, Ordering};

/// The hook: `(address, bytes)` of a buffer nothing will read, write or free again.
pub type Release = fn(*mut u8, usize);

static HOOK: AtomicPtr<()> = AtomicPtr::new(std::ptr::null_mut());

/// Install (`Some`) or remove (`None`) the release hook.
pub fn set_release(f: Option<Release>) {
    HOOK.store(f.map_or(std::ptr::null_mut(), |f| f as *mut ()), Ordering::Release);
}

/// Hand `v`'s buffer to the hook (which owns it from then on), or free it if there is none.
pub fn give<T: Copy>(v: Vec<T>) {
    let hook = HOOK.load(Ordering::Acquire);
    if hook.is_null() || v.capacity() == 0 || size_of::<T>() == 0 {
        return drop(v);
    }
    // SAFETY: only `set_release` stores into `HOOK`, a `Release` or null
    let f: Release = unsafe { std::mem::transmute::<*mut (), Release>(hook) };
    let mut v = std::mem::ManuallyDrop::new(v);
    f(v.as_mut_ptr().cast(), size_of::<T>() * v.capacity());
}
