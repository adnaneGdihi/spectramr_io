//! `split`: the one entry point of dataset splitting, over a record table and a strategy.
//!
//! Three shapes: `Random` (unsplit data, partitioned by a seeded shuffle), `PreSplit` (the data
//! ships its val and test records) and `LeaveOneOut` (hold a site, subject or contrast out).
//! After the strategy come the few-shot draw on train and the per-side subject caps, in the
//! order the old loader applied them. `seed` is required by every shape and read only where a
//! shuffle happens; a few-shot draw carries its own seed.

use super::super::core::error::{Error, Result};
use super::Partition;
use super::few_shot::few_shot_subjects;
use super::identity::{Columns, Source, resolve_all};
use super::loo::{LeaveOneOut, leave_one_out};
use super::partition::partition;
use super::presplit::{Pick, pre_split};
use super::select::first_subjects;

pub enum SplitStrategy<'a> {
    Random {
        val_fraction: f64,
        test_fraction: f64,
        group_by_identity: bool,
    },
    PreSplit(Pick<'a>),
    LeaveOneOut(LeaveOneOut<'a>),
}

/// Steps after the strategy: `few_shot` is `(num_subjects, seed)` on train; `caps` keeps the
/// first N subjects of train, val and test.
#[derive(Default)]
pub struct Post {
    pub few_shot: Option<(i64, u64)>,
    pub caps: [Option<usize>; 3],
}

pub struct Split<'a> {
    pub part: Partition,
    /// The few-shot subjects drawn, sorted; empty without a draw.
    pub few_shot: Vec<&'a str>,
}

pub fn split<'a>(
    cols: &Columns<'a>,
    strategy: &SplitStrategy<'_>,
    seed: u64,
    post: &Post,
) -> Result<Split<'a>> {
    let mut part = match strategy {
        SplitStrategy::Random {
            val_fraction,
            test_fraction,
            group_by_identity,
        } => {
            let n = cols.rows_required()?;
            let labels: Option<Vec<&str>> = group_by_identity
                .then(|| resolve_all(cols))
                .transpose()?
                .map(|w| w.into_iter().map(|(id, _)| id).collect());
            partition(n, labels.as_deref(), *val_fraction, *test_fraction, seed)?
        }
        SplitStrategy::PreSplit(pick) => pre_split(cols, pick)?,
        SplitStrategy::LeaveOneOut(l) => leave_one_out(cols, l, seed)?,
    };
    if post.few_shot.is_some() && post.caps[0].is_some() {
        return Err(Error::Value(
            "few_shot and a train subject cap are both declared; they are different knobs and \
             the pair is refused"
                .into(),
        ));
    }
    let mut few_shot = Vec::new();
    if post.few_shot.is_some() || post.caps.iter().any(Option::is_some) {
        let who: Vec<&str> = resolve_all(cols)?.into_iter().map(|(id, _)| id).collect();
        if let Some((n, few_seed)) = post.few_shot {
            let ids: Vec<&str> = part.train.iter().map(|&i| who[i]).collect();
            few_shot = few_shot_subjects(&ids, n, few_seed)?;
            part.train
                .retain(|&i| few_shot.binary_search(&who[i]).is_ok());
        }
        let sides = [&mut part.train, &mut part.val, &mut part.test];
        for (side, cap) in sides.into_iter().zip(post.caps) {
            if let Some(limit) = cap {
                *side = first_subjects(side, &who, limit);
            }
        }
    }
    Ok(Split { part, few_shot })
}

/// The identities' sources, for a caller that stamps provenance.
pub fn identity_sources(cols: &Columns<'_>) -> Result<Vec<Source>> {
    Ok(resolve_all(cols)?.into_iter().map(|(_, s)| s).collect())
}
