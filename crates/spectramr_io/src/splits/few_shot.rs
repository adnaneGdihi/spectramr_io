//! `few_shot.select_few_shot`'s draw: sorted unique ids, `torch.randperm` under a manual seed.
//!
//! The caller resolves each record's subject identity (`record_split_identity`) and keeps the
//! records of the returned subjects in input order.

use super::super::core::error::{Error, Result};
use super::super::rng::torch_perm::torch_randperm;

/// The `n` subjects `select_few_shot` keeps from `ids`, sorted. Duplicate ids count once.
///
/// `torch.randperm(len(ids), generator=Generator().manual_seed(seed))[:n]` over the sorted
/// unique ids; torch keeps the low 32 bits of the seed, so `seed` is any value `manual_seed`
/// accepts, which `py/splits.rs` range-checks.
pub fn few_shot_subjects(ids: &[String], n: i64, seed: u32) -> Result<Vec<String>> {
    let mut uniq: Vec<&String> = ids.iter().collect();
    uniq.sort();
    uniq.dedup();
    if n < 1 || n as u64 > uniq.len() as u64 {
        return Err(Error::Value(format!(
            "few_shot num_subjects={n} must lie in [1, {}]: the train split holds {} subject(s) \
             after test sites are dropped.",
            uniq.len(),
            uniq.len()
        )));
    }
    let order = torch_randperm(seed, uniq.len())?;
    let mut chosen: Vec<String> = order[..n as usize]
        .iter()
        .map(|&i| uniq[i as usize].clone())
        .collect();
    chosen.sort();
    Ok(chosen)
}
