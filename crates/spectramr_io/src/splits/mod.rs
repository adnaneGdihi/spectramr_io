//! Site splitting and few-shot selection over record lists (SPEC-LIFECYCLE-001 D12, H5, F8).
//!
//! Pure index and string logic, host-side by nature: no tensors, so there is no CPU/CUDA pair.
//! `site`: leave-one-site-out partition plus the `test_sites` drop, as index lists.
//! `few_shot`: the seeded subject draw, over `rng::torch_perm`.
//! `identity`: the one resolver of a record's split identity and its source.
//! `partition`: the seeded train/val/test split of `n` records, over `rng::pyrandom`.
//! Resolving a record's site (`site_resolver`, `str.casefold`) and the subject lists stay with
//! the caller; `site` and `few_shot` take the resolved strings.

/// Record indices of the three splits; each producer states the order of its lists.
#[derive(Debug, PartialEq, Eq)]
pub struct Partition {
    pub train: Vec<usize>,
    pub val: Vec<usize>,
    pub test: Vec<usize>,
}

pub mod few_shot;
pub mod identity;
pub mod partition;
pub mod site;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_identity;
#[cfg(test)]
mod tests_partition;
