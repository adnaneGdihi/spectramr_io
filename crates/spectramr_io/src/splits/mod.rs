//! Dataset splitting over record tables (SPEC-LIFECYCLE-001 D12, H5, F8): `strategy::split` is
//! the one entry point.
//!
//! Pure index and string logic, host-side by nature: no tensors, so there is no CPU/CUDA pair.
//! `strategy`: `split(columns, strategy, seed)` and the few-shot and cap steps after it.
//! `loo`, `presplit`, `partition`: the three strategies; `site`: the site arm of `loo`.
//! `select`: the subject caps; `few_shot`: the seeded subject draw, over `rng::pyrandom`.
//! `identity`: the one resolver of a record's split identity and its source; `naming`: which
//! file names declare a patient; `casefold`: the stripped, casefolded form an identity takes.
//! `guard`, `digest`, `file_id`, `record`, `pytext`: the loader's disjointness guard, the published
//! record digest and key, the `file_id` refusal, the record they read, and CPython's text rules
//! (`pytext` holds the one casefold table).
//! `partition`: the seeded train/val/test split of `n` records, over `rng::pyrandom`.
//! Resolving a record's site (`site_resolver`, `str.casefold`) stays with the caller; `site`
//! takes the resolved strings.

use side::Side;

/// Record indices of the three splits; each producer states the order of its lists.
#[derive(Debug, PartialEq, Eq)]
pub struct Partition {
    pub train: Vec<usize>,
    pub val: Vec<usize>,
    pub test: Vec<usize>,
}

impl Partition {
    /// The records of each side, ascending, from a side per record.
    pub(crate) fn sweep(side: &[Side]) -> Self {
        let mut out = [vec![], vec![], vec![]];
        for (i, &s) in side.iter().enumerate() {
            if s != Side::Dropped {
                out[s as usize].push(i);
            }
        }
        let [train, val, test] = out;
        Self { train, val, test }
    }
}

mod assign;
mod casefold;
pub mod digest;
pub mod echo;
pub mod few_shot;
pub mod file_id;
pub mod guard;
pub mod identity;
mod intern;
mod leak;
pub use leak::Overlap;
pub mod loo;
pub mod naming;
pub mod partition;
pub mod presplit;
pub mod pytext;
pub mod record;
mod select;
mod sha256;
pub(crate) mod side;
pub mod sitehold;
pub mod strategy;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_columns;
#[cfg(test)]
mod tests_guard;
#[cfg(test)]
mod tests_identity;
#[cfg(test)]
mod tests_identity_owner;
#[cfg(test)]
mod tests_partition;
#[cfg(test)]
mod tests_presplit;
#[cfg(test)]
mod tests_pytext;
