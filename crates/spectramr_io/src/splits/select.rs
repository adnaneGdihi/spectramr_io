//! `ManifestLoader._first_subjects`: the records of the first `limit` distinct subjects of one
//! side, in index order (the `max_{train,val,test}_subjects` smoke caps).

use std::collections::HashMap;

/// The entries of `side` (record indices) whose identity is among the first `limit` distinct
/// ones seen along `side`; `who[i]` is record `i`'s identity.
pub fn first_subjects(side: &[usize], who: &[&str], limit: usize) -> Vec<usize> {
    let mut rank: HashMap<&str, usize> = HashMap::new();
    for &i in side {
        let next = rank.len();
        rank.entry(who[i]).or_insert(next);
    }
    side.iter()
        .copied()
        .filter(|&i| rank[who[i]] < limit)
        .collect()
}
