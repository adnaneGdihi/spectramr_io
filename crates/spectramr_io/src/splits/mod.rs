//! Site splitting and few-shot selection over record lists (SPEC-LIFECYCLE-001 D12, H5, F8).
//!
//! Pure index and string logic, host-side by nature: no tensors, so there is no CPU/CUDA pair.
//! `site`: leave-one-site-out partition plus the `test_sites` drop, as index lists.
//! `few_shot`: the seeded subject draw, over `rng::torch_perm`.
//! Resolving a record's site (`site_resolver`, `str.casefold`) and a record's subject identity
//! stay with the caller; this layer takes the resolved strings.

pub mod few_shot;
pub mod site;

#[cfg(test)]
mod tests;
