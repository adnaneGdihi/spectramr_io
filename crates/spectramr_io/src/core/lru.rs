//! A bounded per-process LRU by entry count, for values a process would otherwise compute again:
//! device plans, trajectory ladders, dart throws.
//!
//! - Capacity: fixed in the source ([`Lru::fixed`]), or one env per cache ([`Lru::new`]; entries,
//!   0 disables, at most [`MAX`]), read once; unset means [`DEFAULT`]. Any other value raises at
//!   the first use.
//! - A key names every input of the value, so a hit is bitwise the value a fresh call computes.
//! - The lock is only ever tried, never waited on, and values are made outside it: a contended
//!   lock, or one a forked child inherited held, makes the value afresh instead of blocking.

use super::error::{Error, Result};
use std::any::Any;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, TryLockError};

pub const DEFAULT: usize = 32;
pub const MAX: usize = 4096;

type Entry<K> = (K, Arc<dyn Any + Send + Sync>);
pub type Cap = std::result::Result<(usize, &'static str), String>;

/// One LRU. `row` names it in `gpu.provenance()` when its capacity comes from an env. An evicted
/// value is dropped once its last user lets go, so a value owning a resource frees it in `Drop`.
pub struct Lru<K = String> {
    size: Size,
    row: &'static str,
    state: Mutex<VecDeque<Entry<K>>>,
    cap: OnceLock<Cap>,
}

/// Where a capacity comes from.
enum Size {
    Env(&'static str),
    Fixed(usize),
}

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

impl<K: PartialEq> Lru<K> {
    pub const fn new(env: &'static str, row: &'static str) -> Self {
        Self::sized(Size::Env(env), row)
    }

    /// An LRU of `n` entries that no env changes.
    pub const fn fixed(n: usize) -> Self {
        Self::sized(Size::Fixed(n), "")
    }

    const fn sized(size: Size, row: &'static str) -> Self {
        Lru {
            size,
            row,
            state: Mutex::new(VecDeque::new()),
            cap: OnceLock::new(),
        }
    }

    /// The capacity in force and where it came from; an env is read once per process.
    pub fn capacity(&self) -> Result<(usize, &'static str)> {
        let env = match self.size {
            Size::Fixed(n) => return Ok((n, "fixed")),
            Size::Env(env) => env,
        };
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
        key: K,
        make: impl FnOnce() -> Result<T>,
    ) -> Result<Arc<T>> {
        self.get_or_make_if(key, |_| true, make)
    }

    /// [`Lru::get_or_make`] where a cached value that does not `serve` is made again and replaced.
    pub fn get_or_make_if<T: Any + Send + Sync>(
        &self,
        key: K,
        serves: impl Fn(&T) -> bool,
        make: impl FnOnce() -> Result<T>,
    ) -> Result<Arc<T>> {
        let (cap, _) = self.capacity()?;
        if cap == 0 {
            return Ok(Arc::new(make()?));
        }
        if let Some(mut q) = self.try_state()
            && let Some(v) = lookup::<K, T>(&mut q, &key)
            && serves(&v)
        {
            return Ok(v);
        }
        let v = Arc::new(make()?);
        let evicted = match self.try_state() {
            Some(mut q) => {
                let mut out: Vec<Entry<K>> = Vec::new();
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

    fn try_state(&self) -> Option<MutexGuard<'_, VecDeque<Entry<K>>>> {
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

fn lookup<K: PartialEq, T: Any + Send + Sync>(
    q: &mut VecDeque<Entry<K>>,
    key: &K,
) -> Option<Arc<T>> {
    let at = q.iter().position(|(k, _)| k == key)?;
    let e = q.remove(at)?;
    let hit = e.1.clone().downcast::<T>().ok();
    q.push_back(e);
    hit
}

#[cfg(test)]
mod tests {
    #[cfg(unix)]
    use super::super::scoped_par::tests::in_forked_child;
    use super::*;
    use std::sync::mpsc;
    use std::time::Duration;

    fn made(c: &Lru<usize>, k: usize) -> bool {
        let mut fresh = false;
        c.get_or_make(k, || {
            fresh = true;
            Ok(k)
        })
        .unwrap();
        fresh
    }

    #[test]
    fn a_full_cache_drops_only_its_least_recently_used_entry() {
        static C: Lru<usize> = Lru::fixed(4);
        assert!((0..4).all(|k| made(&C, k)));
        assert!(!made(&C, 0)); // now 1 is the oldest
        assert!(made(&C, 4));
        assert_eq!(C.len(), 4);
        assert!([0, 2, 3, 4].iter().all(|&k| !made(&C, k)));
        assert!(made(&C, 1));
    }

    #[test]
    fn a_value_that_does_not_serve_is_replaced() {
        static C: Lru<usize> = Lru::fixed(4);
        let get = |need: usize| {
            let v = C.get_or_make_if(0, |v: &Vec<u8>| v.len() >= need, || Ok(vec![0; need]));
            v.unwrap().len()
        };
        assert_eq!([get(3), get(2), get(5), get(4)], [3, 3, 5, 5]);
        assert_eq!(C.len(), 1);
    }

    #[cfg(unix)]
    /// A lock that waited would hang the child, which has no thread to release it, until SIGALRM.
    #[test]
    fn a_child_forked_while_the_lock_is_held_makes_the_value() {
        static C: Lru<usize> = Lru::fixed(4);
        let (tx, rx) = mpsc::channel();
        let holder = std::thread::spawn(move || {
            let _g = C.state.lock().unwrap();
            tx.send(()).unwrap();
            std::thread::sleep(Duration::from_millis(200));
        });
        rx.recv().unwrap();
        let status = in_forked_child(|| made(&C, 7));
        holder.join().unwrap();
        assert_eq!(status, 0);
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
        static C: Lru = Lru::new("SPECTRAMR_IO_LRU_TEST_CACHE", "test_cache");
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
