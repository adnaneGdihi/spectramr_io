//! Fork safety of the MKL backend, by the scheme of `core::read_cache`: a `pthread_atfork` handler
//! takes the backend's two locks before `fork` and both sides release them after it, so a child
//! never inherits one held by a thread it does not have, nor a half-opened library.
//!
//! The child keeps the pooled descriptors: they are plain memory, and freeing them inside the
//! handler would call into MKL.

use super::dft::{POOL, Pool};
use std::cell::RefCell;
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};

/// Held while the library is opened (`super::lib`).
static OPENING: Mutex<()> = Mutex::new(());

type Held = (MutexGuard<'static, ()>, MutexGuard<'static, Pool>);

thread_local! {
    static PARKED: RefCell<Option<Held>> = const { RefCell::new(None) };
}

extern "C" fn prepare() {
    let held = (
        OPENING.lock().unwrap_or_else(PoisonError::into_inner),
        POOL.lock().unwrap_or_else(PoisonError::into_inner),
    );
    PARKED.with(|p| *p.borrow_mut() = Some(held));
}

extern "C" fn release() {
    PARKED.with(|p| drop(p.borrow_mut().take()));
}

/// The lock to open the library under, with the fork handlers registered first.
pub(super) fn opening() -> Result<MutexGuard<'static, ()>, String> {
    static RC: OnceLock<i32> = OnceLock::new();
    // SAFETY: the handlers only lock and unlock the two mutexes above.
    let rc = RC.get_or_init(|| unsafe {
        libc::pthread_atfork(Some(prepare), Some(release), Some(release))
    });
    match rc {
        0 => Ok(OPENING.lock().unwrap_or_else(PoisonError::into_inner)),
        rc => Err(format!("pthread_atfork failed ({rc})")),
    }
}
