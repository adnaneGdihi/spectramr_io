//! The collate strategies of `data/collation/strategies.py` (`CollateStrategyFactory`), as plans
//! over item shapes and one writer of every batch key ([`column::write`]).
//!
//! A strategy here never touches a Python object: it takes the items' shapes (and dtypes where
//! the owner checks them), decides the owner's output shape, padding and errors, and returns a
//! [`column::Column`] per batch key. The writer moves the items' bytes into a caller-owned
//! destination through the library's one stack (`kernels::math::stack`) and one gather
//! (`transforms::spatial::gather_bytes`, the pad maps of `kernels::math::pad`), so a pinned ring
//! can supply the memory. Structure walks (dict keys, lists, metadata) stay in the binding.
//!
//! Equivalence: data movement only, so every tensor is **bitwise** the owner's for the paths
//! that exist in both; messages are the owner's text. Differences, all refusals where the owner
//! returns a value or raises later: items of different dtypes are refused (`torch.stack`
//! promotes them), an unknown padding mode raises when the strategy is built (the owner raises
//! only once an item needs padding), items of different rank raise the stack check's message.
//! Peak memory: the output; a permuting key (`flatten_3d_to_2d`, slab flatten) of a padded
//! item also holds that one padded item.

pub mod column;
pub mod finite;
pub mod graph;
pub mod guard;
pub mod image;
pub mod physics;
pub mod sequence;
pub mod slab;
pub mod subjects;

#[cfg(test)]
mod tests;

use super::core::error::{Error, Result};
use super::sample::pyrepr;

/// The names `CollateStrategyFactory.STRATEGIES` builds, in its order; `mixed` has no name there
/// and is composed from these by its caller.
pub const STRATEGIES: [&str; 7] = [
    "image", "graph", "sequence", "robust", "physics", "slab", "flow",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Strategy {
    Image,
    Graph,
    Sequence,
    Robust,
    Physics,
    Slab,
    Flow,
}

impl Strategy {
    /// `CollateStrategyFactory.create`'s lookup and its refusal.
    pub fn parse(name: &str) -> Result<Strategy> {
        Ok(match name {
            "image" => Strategy::Image,
            "graph" => Strategy::Graph,
            "sequence" => Strategy::Sequence,
            "robust" => Strategy::Robust,
            "physics" => Strategy::Physics,
            "slab" => Strategy::Slab,
            "flow" => Strategy::Flow,
            _ => {
                let list: Vec<String> = STRATEGIES.iter().map(|s| format!("'{s}'")).collect();
                return Err(Error::Value(format!(
                    "Unknown data type: {name}. Supported: [{}]",
                    list.join(", ")
                )));
            }
        })
    }
}

/// `validate_batch`: an empty batch is refused.
pub fn non_empty(n: usize) -> Result<()> {
    if n == 0 {
        return Err(Error::Value("Empty batch".into()));
    }
    Ok(())
}

/// The owner's refusal when the samples of a batch carry different key sets.
pub fn refuse_partial_keys(key_sets: &[Vec<String>]) -> Result<()> {
    let first: std::collections::BTreeSet<&String> = key_sets[0].iter().collect();
    if key_sets[1..]
        .iter()
        .all(|ks| ks.iter().collect::<std::collections::BTreeSet<_>>() == first)
    {
        return Ok(());
    }
    let union: std::collections::BTreeSet<&String> = key_sets.iter().flatten().collect();
    let entries: Vec<String> = union
        .into_iter()
        .map(|k| (k, key_sets.iter().filter(|ks| !ks.contains(k)).count()))
        .filter(|&(_, n)| n > 0)
        .map(|(k, n)| {
            format!(
                "{}: '{n}/{} samples missing'",
                pyrepr::string(k),
                key_sets.len()
            )
        })
        .collect();
    Err(Error::Value(format!(
        "Batch samples disagree about which keys they carry: {{{}}}. Collating the intersection \
         would silently drop a mechanism's input; collating the union would stack absent \
         tensors. Emit the same keys for every sample, or route this dataset through the \
         'robust' collate strategy, which is built for ragged batches.",
        entries.join(", ")
    )))
}
