//! The batch-layer wrapper of `MetaLearningDataset` (`data/datasets/meta_learning_dataset.py`):
//! which base items make one task, and at which acceleration. It reads no file and computes no
//! value; the masked input is the stage `transforms::project::meta_task`, the stacking is the
//! loader's collate. It wraps any base, so it is not a `Family`.
//!
//! Options (the option-list pattern of `datasets::options`, until the table of `Spec`s replaces it):
//! `support_size`, `query_size`, `tasks_per_epoch` (ints >= 1) and `acceleration_factors` (floats,
//! the owner's `task_params`; empty: no acceleration, the input is a copy of the target).
//!
//! Draws: task `t` of pass `p` draws from the stream keyed by (run seed, loader role, `t`, `p`),
//! built by the caller. The pass index is part of the key here, unlike the per-sample degradation
//! draws, because the owner draws a new task at every call: a task index repeating in every pass
//! would serve the same `tasks_per_epoch` tasks for the whole run. Draw 0 picks the acceleration
//! (the owner's `random.choice`); draws `1..` are a sparse Fisher-Yates over the base indices
//! (the owner's `random.sample`, distinct, in draw order: the first `support_size` are the support).
//! They equal the owner's in distribution only; parity injects the owner's draws.
//! Peak memory: `support_size + query_size` indices.

use super::super::core::error::{Error, Result};
use super::super::rng::Stream;
use std::collections::HashMap;

/// The options a task wrapper declares; any other name is refused.
pub const OPTIONS: [&str; 4] = [
    "support_size",
    "query_size",
    "tasks_per_epoch",
    "acceleration_factors",
];

/// The keys `task_params` may carry (the owner reads only `acceleration_factors`).
pub const TASK_PARAMS: [&str; 1] = ["acceleration_factors"];

#[derive(Clone, Debug, PartialEq)]
pub struct MetaTask {
    pub support: usize,
    pub query: usize,
    pub tasks_per_epoch: usize,
    pub factors: Vec<f64>,
}

/// One task: the acceleration (None: the owner's `task_params` had none) and the base indices.
#[derive(Clone, Debug, PartialEq)]
pub struct Task {
    pub acceleration: Option<f64>,
    pub support: Vec<usize>,
    pub query: Vec<usize>,
}

fn size(name: &str, v: i64) -> Result<usize> {
    usize::try_from(v).ok().filter(|&n| n >= 1).ok_or_else(|| {
        Error::Value(format!(
            "MetaTask option {name} must be an int >= 1, got {v}"
        ))
    })
}

impl MetaTask {
    pub fn new(support: i64, query: i64, tasks: i64, factors: Vec<f64>) -> Result<Self> {
        if let Some(f) = factors.iter().find(|f| !f.is_finite()) {
            return Err(Error::Value(format!(
                "MetaTask option acceleration_factors must be finite, got {f}"
            )));
        }
        Ok(Self {
            support: size("support_size", support)?,
            query: size("query_size", query)?,
            tasks_per_epoch: size("tasks_per_epoch", tasks)?,
            factors,
        })
    }

    /// A task from `s`: draw 0 the acceleration, draws `1..` the distinct base indices.
    pub fn draw(&self, s: &Stream, n_base: usize) -> Result<Task> {
        let total = self.support + self.query;
        if total > n_base {
            return Err(Error::Value(format!(
                "MetaTask needs support_size + query_size = {total} distinct base items, but the \
                 base dataset has {n_base}"
            )));
        }
        let acceleration = if self.factors.is_empty() {
            None
        } else {
            let mut pick = [0u64];
            s.fill_below(self.factors.len() as u64, 0, &mut pick)?;
            Some(self.factors[pick[0] as usize])
        };
        // A virtual array of 0..n_base: `moved` holds the positions a swap has changed.
        let mut moved: HashMap<usize, usize> = HashMap::new();
        let mut chosen = Vec::with_capacity(total);
        for i in 0..total {
            let mut j = [0u64];
            s.fill_below((n_base - i) as u64, 1 + i as u64, &mut j)?;
            let j = i + j[0] as usize;
            let at = |m: &HashMap<usize, usize>, p: usize| *m.get(&p).unwrap_or(&p);
            let (vi, vj) = (at(&moved, i), at(&moved, j));
            moved.insert(j, vi);
            chosen.push(vj);
        }
        let query = chosen.split_off(self.support);
        Ok(Task {
            acceleration,
            support: chosen,
            query,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn task(support: i64, query: i64, factors: &[f64]) -> MetaTask {
        MetaTask::new(support, query, 10, factors.to_vec()).unwrap()
    }

    #[test]
    fn a_task_has_distinct_in_range_indices_and_a_listed_acceleration() {
        let t = task(3, 5, &[2.0, 4.0, 8.0]);
        for seed in 0..200 {
            let d = t.draw(&Stream::from_owner_seed(seed), 9).unwrap();
            let mut all: Vec<usize> = d.support.iter().chain(&d.query).copied().collect();
            all.sort_unstable();
            all.dedup();
            assert_eq!((d.support.len(), d.query.len(), all.len()), (3, 5, 8));
            assert!(all.iter().all(|&i| i < 9));
            assert!([2.0, 4.0, 8.0].contains(&d.acceleration.unwrap()));
        }
    }

    #[test]
    fn a_task_is_a_function_of_its_stream_and_every_item_and_split_occurs() {
        let t = task(2, 2, &[]);
        let a = t.draw(&Stream::from_owner_seed(5), 6).unwrap();
        assert_eq!(a, t.draw(&Stream::from_owner_seed(5), 6).unwrap());
        assert_eq!(a.acceleration, None);
        let (mut hits, mut first) = ([0usize; 6], [0usize; 6]);
        for seed in 0..3000 {
            let d = t.draw(&Stream::from_owner_seed(seed), 6).unwrap();
            d.support.iter().chain(&d.query).for_each(|&i| hits[i] += 1);
            first[d.support[0]] += 1;
        }
        // Each index is in 4 of 6 slots on average, and leads the support one time in six.
        assert!(hits.iter().all(|&h| (1800..2200).contains(&h)), "{hits:?}");
        assert!(first.iter().all(|&h| (400..600).contains(&h)), "{first:?}");
    }

    #[test]
    fn the_whole_base_can_be_drawn_and_one_more_is_refused() {
        let t = task(2, 2, &[]);
        let d = t.draw(&Stream::from_owner_seed(1), 4).unwrap();
        let mut all: Vec<usize> = d.support.iter().chain(&d.query).copied().collect();
        all.sort_unstable();
        assert_eq!(all, [0, 1, 2, 3]);
        let e = t
            .draw(&Stream::from_owner_seed(1), 3)
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("4 distinct base items, but the base dataset has 3"),
            "{e}"
        );
    }

    #[test]
    fn a_bad_size_or_factor_is_refused_by_name() {
        for (s, q, n, want) in [
            (0, 1, 1, "support_size"),
            (1, 0, 1, "query_size"),
            (1, 1, -3, "tasks_per_epoch"),
        ] {
            let e = MetaTask::new(s, q, n, vec![]).unwrap_err().to_string();
            assert!(e.contains(want) && e.contains(">= 1"), "{e}");
        }
        let e = MetaTask::new(1, 1, 1, vec![4.0, f64::NAN])
            .unwrap_err()
            .to_string();
        assert!(e.contains("acceleration_factors must be finite"), "{e}");
    }
}
