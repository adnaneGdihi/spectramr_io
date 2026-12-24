//! Buffers a loader worker uses again for its next item: the array a layout pass has just emptied
//! ([`Array::keep_spare`]) serves the next one of its dtype and size ([`Array::scratch`]). A
//! volume's buffer is large enough that the allocator returns it to the kernel on every free, so
//! each new one is zeroed page by page before the first sample lands in it.
//!
//! Only on the worker threads of a loader pass (`scoped_par::in_pool`), which end with the pass;
//! on any other thread `scratch` is `zeros_of` and `keep_spare` frees. Equivalence: bitwise, as
//! `scratch` is only for a caller that writes every byte. Peak memory: [`SLOTS`] arrays per worker
//! held between items.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::Result;
use super::super::super::core::scoped_par::in_pool;
use super::super::super::core::shape::numel;
use super::Array;
use std::cell::RefCell;

/// Arrays a worker holds: an item's read buffer and its permuted copy.
const SLOTS: usize = 2;
/// Smaller buffers come from the allocator's own free lists.
const MIN_BYTES: usize = 1 << 20;

thread_local! {
    static SPARE: RefCell<Vec<Array<'static>>> = const { RefCell::new(Vec::new()) };
}

impl Array<'static> {
    /// An array whose values are unspecified, for a caller that writes all of them: a spare of
    /// this dtype and size, else zeros.
    pub fn scratch(dt: DType, shape: &[usize]) -> Result<Array<'static>> {
        let n = numel(shape, dt.size())?;
        let spare = SPARE.with_borrow_mut(|s| {
            let at = s.iter().position(|a| a.dtype() == dt && a.len() == n)?;
            Some(s.swap_remove(at))
        });
        match spare {
            Some(a) => a.reshaped(shape),
            None => Array::zeros_of(dt, shape),
        }
    }

    /// Gives up the array, whose buffer the next `scratch` on this worker may take. A shared or
    /// borrowed one is dropped: its buffer is not this thread's to write.
    pub fn keep_spare(self) {
        if !in_pool() || self.is_borrowed() || self.is_shared() || self.nbytes() < MIN_BYTES {
            return;
        }
        SPARE.with_borrow_mut(|s| {
            if s.len() == SLOTS {
                s.remove(0);
            }
            s.push(self);
        });
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::super::core::scoped_par::{Ordered, Panicked};
    use super::*;

    const N: usize = MIN_BYTES / 4;

    fn full(v: f32, n: usize) -> Array<'static> {
        Array::owned(&[n], vec![v; n]).unwrap()
    }

    fn on_worker<O: Send + 'static>(f: impl Fn() -> O + Send + Sync + 'static) -> O {
        let mut pass = Ordered::new(1, 1, 1, move |_| Ok::<_, Panicked>(f())).unwrap();
        pass.recv().unwrap().unwrap()
    }

    #[test]
    fn a_worker_reuses_a_buffer_of_the_same_dtype_and_size() {
        let (same, first, shape, other) = on_worker(|| {
            let a = full(7.0, N);
            let at = a.bytes().as_ptr() as usize;
            a.keep_spare();
            let other = Array::scratch(DType::I32, &[N]).unwrap(); // another dtype: not served
            let longer = Array::scratch(DType::F32, &[N + 1]).unwrap(); // another size: not served
            let zero = other.bytes().iter().chain(longer.bytes()).all(|&b| b == 0);
            let b = Array::scratch(DType::F32, &[2, N / 2]).unwrap();
            let first = b.view::<f32>().unwrap()[0];
            (
                b.bytes().as_ptr() as usize == at,
                first,
                b.shape().to_vec(),
                zero,
            )
        });
        assert!(same && other);
        assert_eq!((first, shape), (7.0, vec![2, N / 2]));
    }

    #[test]
    fn a_worker_holds_no_more_than_its_slots_and_no_shared_or_small_buffer() {
        let held = on_worker(|| {
            full(1.0, 8).keep_spare();
            let shared = full(2.0, N).into_shared();
            let sibling = shared.clone();
            shared.keep_spare();
            let none = SPARE.with_borrow(Vec::len);
            (0..SLOTS + 2).for_each(|k| full(3.0, N + k).keep_spare());
            assert_eq!(sibling.view::<f32>().unwrap()[0], 2.0);
            (none, SPARE.with_borrow(Vec::len))
        });
        assert_eq!(held, (0, SLOTS));
    }

    #[test]
    fn another_thread_keeps_nothing() {
        full(5.0, N).keep_spare();
        assert_eq!(SPARE.with_borrow(Vec::len), 0);
        let a = Array::scratch(DType::F32, &[N]).unwrap();
        assert!(a.bytes().iter().all(|&b| b == 0));
    }
}
