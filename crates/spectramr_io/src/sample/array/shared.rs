//! Shared arrays: one immutable buffer that several arrays read, so keys a dataset links (one
//! image served under two names) stay one buffer through the stages that compute them once.
//!
//! A shared array holds the buffer in an `Arc` (`keep`) and views it as a borrowed slice; a clone
//! shares the buffer. It is read-only (`view_mut`/`bytes_mut` refuse it, as a borrowed array), so
//! no stage can write one key of a group through another. `into_data`/`into_owned` move the buffer
//! out when no sibling is left and copy it otherwise. Peak memory: the buffer, once.

use super::{Array, Data, PlaneElem};
use std::borrow::Cow;
use std::sync::Arc;

/// `c`'s elements as a slice that lives as long as the `Arc` holding `c`.
fn extend<T: PlaneElem>(c: &Cow<'static, [T]>) -> Data<'static> {
    let s: &[T] = c;
    // SAFETY: `c` sits in an `Arc<Data>` that every array viewing `s` holds in `keep`; the
    // `Arc` hands out no `&mut`, so the elements neither move nor change while it lives, and
    // `into_data`/`into_owned` (the only ways out of the array) detach the slice from `keep`.
    let s: &'static [T] = unsafe { &*(s as *const [T]) };
    T::wrap(Cow::Borrowed(s))
}

impl Array<'_> {
    /// Whether the array reads a buffer it may share with others ([`Array::into_shared`]).
    pub fn is_shared(&self) -> bool {
        self.keep.is_some()
    }

    /// Whether `self` and `other` read one shared buffer (same buffer, shape and dtype).
    pub fn shares_with(&self, other: &Array<'_>) -> bool {
        match (&self.keep, &other.keep) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b) && self.shape == other.shape,
            _ => false,
        }
    }

    /// The address of the shared buffer, if the array is shared.
    pub fn share_key(&self) -> Option<usize> {
        self.keep.as_ref().map(|a| Arc::as_ptr(a) as usize)
    }

    /// This array as a shared one, its buffer moved (an owned array) or copied (a borrowed one)
    /// into the `Arc`; a shared array comes back as it is. Clone the result to share it.
    pub fn into_shared(self) -> Array<'static> {
        if self.keep.is_some() {
            return Array {
                shape: self.shape,
                data: each!(self.keep.as_deref().expect("shared"), c => extend(c)),
                keep: self.keep,
            };
        }
        let owned = self.into_owned();
        let keep = Arc::new(owned.data);
        Array {
            shape: owned.shape,
            data: each!(&*keep, c => extend(c)),
            keep: Some(keep),
        }
    }

    /// An owned array of the shared buffer: moved when this is its last holder, else copied.
    pub(super) fn unshared(self) -> Array<'static> {
        let keep = self.keep.expect("a shared array");
        let data = match Arc::try_unwrap(keep) {
            Ok(d) => d,
            Err(arc) => each!(&*arc, c => PlaneElem::wrap(Cow::Owned(c.to_vec()))),
        };
        Array {
            shape: self.shape,
            data,
            keep: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::Array;

    #[test]
    fn clones_of_a_shared_array_read_one_buffer_and_refuse_writes() {
        let a = Array::owned(&[2, 2], vec![1.0f32, 2.0, 3.0, 4.0])
            .unwrap()
            .into_shared();
        let mut b = a.clone();
        assert!(a.is_shared() && !a.is_borrowed() && a.shares_with(&b));
        assert_eq!(a.bytes().as_ptr(), b.bytes().as_ptr());
        assert!(b.view_mut::<f32>().is_err() && b.bytes_mut().is_err());
        let lone = Array::owned(&[2, 2], vec![1.0f32, 2.0, 3.0, 4.0]).unwrap();
        assert!(!a.shares_with(&lone) && !lone.is_shared());
    }

    #[test]
    fn the_last_holder_moves_the_buffer_out_and_a_sibling_copies() {
        let a = Array::owned(&[3], vec![1.0f64, 2.0, 3.0]).unwrap();
        let ptr = a.bytes().as_ptr();
        let a = a.into_shared();
        assert_eq!(
            a.bytes().as_ptr(),
            ptr,
            "an owned buffer is moved, not copied"
        );
        let b = a.clone();
        let copied = a.into_owned();
        assert_ne!(copied.bytes().as_ptr(), ptr);
        assert_eq!(copied.view::<f64>().unwrap(), &[1.0, 2.0, 3.0]);
        let moved = b.into_owned();
        assert_eq!(moved.bytes().as_ptr(), ptr);
        assert!(!moved.is_shared() && !moved.is_borrowed());
        let mut m = moved;
        m.view_mut::<f64>().unwrap()[0] = 9.0;
    }

    #[test]
    fn reshaping_keeps_the_share() {
        let a = Array::owned(&[4], vec![1u8, 2, 3, 4])
            .unwrap()
            .into_shared();
        let b = a.clone().reshaped(&[2, 2]).unwrap();
        assert_eq!(a.bytes().as_ptr(), b.bytes().as_ptr());
        assert!(!a.shares_with(&b), "different shapes are different arrays");
    }
}
