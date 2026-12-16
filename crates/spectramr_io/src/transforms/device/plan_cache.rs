//! The per-process cache of host-side device plans: what a stage's `describe` computes from its
//! options and shapes alone (NufftAdjointRecon's golden-angle coordinates and planned DCF, cuFFT
//! plans), kept so a repeated call does not plan again. A bounded LRU by entry count.
//!
//! - Capacity: one env per cache, `SPECTRAMR_IO_<WHAT>_CACHE` ([`HOST`]'s is
//!   `SPECTRAMR_IO_HOST_PLAN_CACHE`; entries, 0 disables, at most [`MAX`]), read once; unset
//!   means [`DEFAULT`]. Any other value raises at the first use. Stamped into `gpu.provenance()`.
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
type Cap = std::result::Result<(usize, &'static str), String>;

/// One bounded LRU by entry count, its capacity read from `env` and stamped as `row`. An evicted
/// value is dropped once its last user lets go, so a value owning a resource frees it in `Drop`.
pub struct Lru {
    env: &'static str,
    row: &'static str,
    state: Mutex<VecDeque<Entry>>,
    cap: OnceLock<Cap>,
}

/// The host plan cache, [`ENV`], stamped as `host_plan_cache`.
pub static HOST: Lru = Lru::new(ENV, "host_plan_cache");

/// The capacity a value of `env` asks for, and where it came from.
pub fn parse_for(env: &'static str, v: Option<&str>) -> Cap {
    let Some(v) = v else {
        return Ok((DEFAULT, "default"));
    };
    match v.trim().parse::<usize>() {
        Ok(n) if n <= MAX => Ok((n, env)),
        _ => Err(format!(
            "{env}={v:?}: expected a whole number of entries in 0..={MAX} (0 disables the cache)"
        )),
    }
}

/// [`parse_for`] of [`ENV`].
pub fn parse(v: Option<&str>) -> Cap {
    parse_for(ENV, v)
}

impl Lru {
    pub const fn new(env: &'static str, row: &'static str) -> Self {
        Lru {
            env,
            row,
            state: Mutex::new(VecDeque::new()),
            cap: OnceLock::new(),
        }
    }

    /// The capacity in force, read from the env once per process.
    pub fn capacity(&self) -> Result<(usize, &'static str)> {
        let env = self.env;
        self.cap
            .get_or_init(|| parse_for(env, std::env::var(env).ok().as_deref()))
            .clone()
            .map_err(Error::Value)
    }

    /// The `gpu.provenance()` row: the capacity and its source.
    pub fn provenance(&self) -> Result<(&'static str, String)> {
        let (n, src) = self.capacity()?;
        Ok((self.row, format!("{n} entries ({src})")))
    }

    /// The value cached under `key`, else `make()`'s, kept as the most recent entry.
    pub fn get_or_make<T: Any + Send + Sync>(
        &self,
        key: String,
        make: impl FnOnce() -> Result<T>,
    ) -> Result<Arc<T>> {
        let (cap, _) = self.capacity()?;
        if cap == 0 {
            return Ok(Arc::new(make()?));
        }
        if let Some(mut q) = self.try_state()
            && let Some(v) = lookup::<T>(&mut q, &key)
        {
            return Ok(v);
        }
        let v = Arc::new(make()?);
        let evicted = match self.try_state() {
            Some(mut q) => {
                let mut out: Vec<Entry> = Vec::new();
                if let Some(at) = q.iter().position(|(k, _)| *k == key) {
                    out.extend(q.remove(at));
                }
                q.push_back((key, v.clone()));
                while q.len() > cap {
                    out.extend(q.pop_front());
                }
                out
            }
            None => Vec::new(),
        };
        // Dropped outside the lock: a value's Drop may release a device resource.
        drop(evicted);
        Ok(v)
    }

    fn try_state(&self) -> Option<std::sync::MutexGuard<'_, VecDeque<Entry>>> {
        match self.state.try_lock() {
            Ok(g) => Some(g),
            Err(TryLockError::Poisoned(p)) => Some(p.into_inner()),
            Err(TryLockError::WouldBlock) => None,
        }
    }

    /// The number of entries held (tests).
    pub fn len(&self) -> usize {
        self.try_state().map_or(0, |q| q.len())
    }

    /// Whether no entry is held.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

fn lookup<T: Any + Send + Sync>(q: &mut VecDeque<Entry>, key: &str) -> Option<Arc<T>> {
    let at = q.iter().position(|(k, _)| k == key)?;
    let e = q.remove(at)?;
    let hit = e.1.clone().downcast::<T>().ok();
    q.push_back(e);
    hit
}

/// [`HOST`]'s capacity.
pub fn capacity() -> Result<(usize, &'static str)> {
    HOST.capacity()
}

/// [`HOST`]'s provenance row.
pub fn provenance() -> Result<(&'static str, String)> {
    HOST.provenance()
}

/// [`Lru::get_or_make`] on [`HOST`].
pub fn get_or_make<T: Any + Send + Sync>(
    key: String,
    make: impl FnOnce() -> Result<T>,
) -> Result<Arc<T>> {
    HOST.get_or_make(key, make)
}

/// [`HOST`]'s entry count (tests).
pub fn len() -> usize {
    HOST.len()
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

    #[test]
    fn an_evicted_value_is_dropped_and_the_bound_holds() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static LIVE: AtomicUsize = AtomicUsize::new(0);
        struct Held;
        impl Drop for Held {
            fn drop(&mut self) {
                LIVE.fetch_sub(1, Ordering::SeqCst);
            }
        }
        static C: Lru = Lru::new("SPECTRAMR_IO_PLAN_CACHE_TEST_CACHE", "test_cache");
        for i in 0..DEFAULT * 3 {
            C.get_or_make(format!("k{i}"), || {
                LIVE.fetch_add(1, Ordering::SeqCst);
                Ok(Held)
            })
            .unwrap();
            assert!(C.len() <= DEFAULT);
            assert_eq!(LIVE.load(Ordering::SeqCst), C.len());
        }
        assert_eq!(C.len(), DEFAULT);
    }
}
