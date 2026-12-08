//! A one-slot memo of the value a stage builds for one image size, shared by the stages built
//! from one shell.

use super::super::super::core::error::{Error, Result};
use std::sync::{Arc, Mutex};

pub struct SizeMemo<T> {
    slot: Mutex<Option<Arc<T>>>,
    name: &'static str,
    noun: &'static str,
}

impl<T> SizeMemo<T> {
    /// `name` is the stage and `noun` the cached value, as a poisoned-lock refusal says them.
    pub fn new(name: &'static str, noun: &'static str) -> Self {
        SizeMemo {
            slot: Mutex::new(None),
            name,
            noun,
        }
    }

    /// The held value when `fits` accepts it, else the one `build` makes, which replaces it.
    pub fn get(
        &self,
        fits: impl Fn(&T) -> bool,
        build: impl FnOnce() -> Result<T>,
    ) -> Result<Arc<T>> {
        let mut slot = self.slot.lock().map_err(|_| {
            Error::Runtime(format!(
                "{}: the {} cache is poisoned",
                self.name, self.noun
            ))
        })?;
        if let Some(a) = slot.as_ref().filter(|a| fits(a)) {
            return Ok(Arc::clone(a));
        }
        let a = Arc::new(build()?);
        *slot = Some(Arc::clone(&a));
        Ok(a)
    }
}
