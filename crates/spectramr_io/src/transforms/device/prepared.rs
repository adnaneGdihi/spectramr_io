//! What a body made from a call's host values when it was sized, kept for its launch: a stage that
//! plans from whole host arrays converts them once per call.

use super::super::super::core::error::{Error, Result};
use std::any::Any;
use std::sync::OnceLock;

#[derive(Default)]
pub struct Prepared(OnceLock<Box<dyn Any + Send + Sync>>);

impl Prepared {
    /// What the first `make` of this call gave. A call runs one stage, so it holds one type.
    pub fn once<T: Any + Send + Sync>(&self, make: impl FnOnce() -> Result<T>) -> Result<&T> {
        if self.0.get().is_none() {
            let made = make()?;
            // Losing a race keeps the other thread's equal value.
            let _ = self.0.set(Box::new(made));
        }
        (self.0.get())
            .and_then(|v| v.downcast_ref())
            .ok_or_else(|| Error::Value("a device call prepared two kinds of value".into()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_value_is_kept_and_a_failure_is_not() {
        let p = Prepared::default();
        assert!(p.once::<u8>(|| Err(Error::Value("no".into()))).is_err());
        assert_eq!(*p.once(|| Ok(1u8)).unwrap(), 1);
        assert_eq!(*p.once(|| Ok(2u8)).unwrap(), 1);
        assert!(p.once(|| Ok(1u16)).is_err());
    }
}
