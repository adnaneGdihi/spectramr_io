//! The per-process cache of host-side device plans: what a stage's `describe` computes from its
//! options and shapes alone (NufftAdjointRecon's golden-angle coordinates and planned DCF, cuFFT
//! plans), kept so a repeated call does not plan again. A bounded LRU by entry count.
//!
//! - Capacity: `SPECTRAMR_IO_HOST_PLAN_CACHE` (entries, 0 disables; at most [`MAX`]), read once;
//!   unset means [`DEFAULT`]. Any other value raises at the first use. Stamped by
//!   [`provenance`] into `gpu.provenance()` as `host_plan_cache`.
//! - A key names every input of the value (the caller's stage name, options, sizes and dtype), so
//!   a hit is bitwise the value a fresh plan computes.
//! - The lock is only ever tried, never waited on, and planning runs outside it: a contended
//!   lock, or one a forked child inherited held, plans afresh instead of blocking.

use super::super::super::core::error::{Error, Result};
use std::any::Any;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex, OnceLock, TryLockError};

pub const ENV: &str = "SPECTRAMR_IO_HOST_PLAN_CACHE";
pub const DEFAULT: usize = 32;
pub const MAX: usize = 4096;

type Entry = (String, Arc<dyn Any + Send + Sync>);

static STATE: Mutex<VecDeque<Entry>> = Mutex::new(VecDeque::new());
static CAP: OnceLock<std::result::Result<(usize, &'static str), String>> = OnceLock::new();

/// The capacity a value of [`ENV`] asks for, and where it came from.
pub fn parse(v: Option<&str>) -> std::result::Result<(usize, &'static str), String> {
    let Some(v) = v else {
        return Ok((DEFAULT, "default"));
    };
    match v.trim().parse::<usize>() {
        Ok(n) if n <= MAX => Ok((n, ENV)),
        _ => Err(format!(
            "{ENV}={v:?}: expected a whole number of entries in 0..={MAX} (0 disables the cache)"
        )),
    }
}

/// The capacity in force, read from [`ENV`] once per process.
pub fn capacity() -> Result<(usize, &'static str)> {
    CAP.get_or_init(|| parse(std::env::var(ENV).ok().as_deref()))
        .clone()
        .map_err(Error::Value)
}

/// The `gpu.provenance()` row: the capacity and its source.
pub fn provenance() -> Result<(&'static str, String)> {
    let (n, src) = capacity()?;
    Ok(("host_plan_cache", format!("{n} entries ({src})")))
}

fn lookup<T: Any + Send + Sync>(q: &mut VecDeque<Entry>, key: &str) -> Option<Arc<T>> {
    let at = q.iter().position(|(k, _)| k == key)?;
    let e = q.remove(at)?;
    let hit = e.1.clone().downcast::<T>().ok();
    q.push_back(e);
    hit
}

/// The value cached under `key`, else `make()`'s, kept as the most recent entry.
pub fn get_or_make<T: Any + Send + Sync>(
    key: String,
    make: impl FnOnce() -> Result<T>,
) -> Result<Arc<T>> {
    let (cap, _) = capacity()?;
    if cap == 0 {
        return Ok(Arc::new(make()?));
    }
    if let Some(mut q) = try_state()
        && let Some(v) = lookup::<T>(&mut q, &key)
    {
        return Ok(v);
    }
    let v = Arc::new(make()?);
    if let Some(mut q) = try_state() {
        q.retain(|(k, _)| *k != key);
        q.push_back((key, v.clone()));
        while q.len() > cap {
            q.pop_front();
        }
    }
    Ok(v)
}

fn try_state() -> Option<std::sync::MutexGuard<'static, VecDeque<Entry>>> {
    match STATE.try_lock() {
        Ok(g) => Some(g),
        Err(TryLockError::Poisoned(p)) => Some(p.into_inner()),
        Err(TryLockError::WouldBlock) => None,
    }
}

/// The number of entries held (tests).
pub fn len() -> usize {
    try_state().map_or(0, |q| q.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_env_value_is_validated() {
        assert_eq!(parse(None), Ok((DEFAULT, "default")));
        assert_eq!(parse(Some("0")), Ok((0, ENV)));
        assert_eq!(parse(Some(" 64 ")), Ok((64, ENV)));
        for bad in ["-1", "x", "1.5", "", "4097"] {
            assert!(parse(Some(bad)).unwrap_err().contains(ENV), "{bad}");
        }
    }

    #[test]
    fn a_hit_is_the_made_value_and_the_bound_holds() {
        let cap = capacity().unwrap().0;
        if cap == 0 {
            return;
        }
        let a = get_or_make("plan_cache_test|a".into(), || Ok(vec![1.0f32, 2.0])).unwrap();
        let b = get_or_make("plan_cache_test|a".into(), || -> Result<Vec<f32>> {
            panic!("a hit must not plan again")
        })
        .unwrap();
        assert!(Arc::ptr_eq(&a, &b));
        for i in 0..cap + 3 {
            get_or_make(format!("plan_cache_test|{i}"), || Ok(i)).unwrap();
        }
        assert!(len() <= cap);
    }
}
