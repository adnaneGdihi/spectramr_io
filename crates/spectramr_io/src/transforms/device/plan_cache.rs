//! The per-process cache of host-side device plans: what a stage's `describe` computes from its
//! options and shapes alone (NufftAdjointRecon's golden-angle coordinates and planned DCF, cuFFT
//! plans), kept so a repeated call does not plan again. An [`Lru`] (`core/lru.rs`).
//!
//! Capacity: `SPECTRAMR_IO_HOST_PLAN_CACHE`, stamped into `gpu.provenance()`. A key names the
//! caller's stage name, options, sizes and dtype.

use super::super::super::core::error::Result;
use super::super::super::core::lru::{Cap, Lru, parse_for};
use std::any::Any;
use std::sync::Arc;

pub const ENV: &str = "SPECTRAMR_IO_HOST_PLAN_CACHE";

/// The host plan cache, [`ENV`], stamped as `host_plan_cache`.
pub static HOST: Lru = Lru::new(ENV, "host_plan_cache");

/// [`parse_for`] of [`ENV`].
pub fn parse(v: Option<&str>) -> Cap {
    parse_for(ENV, v)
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
    use super::super::super::super::core::lru::DEFAULT;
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
