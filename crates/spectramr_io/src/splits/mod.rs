//! Dataset splitting over record tables (SPEC-LIFECYCLE-001 D12, H5, F8): `strategy::split` is
//! the one entry point.
//!
//! Pure index and string logic, host-side by nature: no tensors, so there is no CPU/CUDA pair.
//! `strategy`: `split(columns, strategy, seed)` and the few-shot and cap steps after it.
//! `loo`, `presplit`, `partition`: the three strategies; `site`: the site arm of `loo`.
//! `select`: the subject caps; `few_shot`: the seeded subject draw, over `rng::pyrandom`.
//! `identity`: the one resolver of a record's split identity and its source.
//! `partition`: the seeded train/val/test split of `n` records, over `rng::pyrandom`.
//! Resolving a record's site (`site_resolver`, `str.casefold`) stays with the caller; `site`
//! takes the resolved strings.

/// Record indices of the three splits; each producer states the order of its lists.
#[derive(Debug, PartialEq, Eq)]
pub struct Partition {
    pub train: Vec<usize>,
    pub val: Vec<usize>,
    pub test: Vec<usize>,
}

impl Partition {
    /// The records of each side, ascending, from a side per record (0 train, 1 val, 2 test;
    /// anything else joins none).
    pub(crate) fn sweep(side: &[u8]) -> Self {
        let mut out = [vec![], vec![], vec![]];
        for (i, &s) in side.iter().enumerate() {
            if let Some(v) = out.get_mut(s as usize) {
                v.push(i);
            }
        }
        let [train, val, test] = out;
        Self { train, val, test }
    }
}

pub mod few_shot;
pub mod identity;
pub mod loo;
pub mod partition;
pub mod presplit;
pub mod select;
pub mod site;
pub mod strategy;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_identity;
#[cfg(test)]
mod tests_partition;
