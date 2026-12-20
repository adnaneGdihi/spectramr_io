//! `split`: the one entry point of dataset splitting, over a record table and a strategy.
//!
//! Three shapes: `Random` (unsplit data, partitioned by a seeded shuffle), `PreSplit` (the data
//! ships its val and test records) and `LeaveOneOut` (hold a site, subject or contrast out).
//! After the strategy come the few-shot draw on train and the per-side subject caps, in the
//! order the old loader applied them, and the disjointness postcondition. Identities are resolved
//! once, and only when a step reads them. A caller of `split` gets every refusal: `validate`
//! runs before anything else.

use super::super::core::error::{Error, Result};
use super::Partition;
use super::few_shot::few_shot_codes;
use super::identity::{
    Columns, IDENTITY_FIELDS, INPUT_CONTRAST, Identities, KEY_NAMES, SITE, SPLIT_HINT,
    TARGET_CONTRAST, identities, resolve_all,
};
use super::leak::{Check, Overlap, count, disjoint};
use super::loo::{Axis, Dest, LeaveOneOut, run as leave_one_out};
use super::naming::Naming;
use super::partition::partition;
use super::presplit::{PreSplit, run as pre_split};
use super::select::first_subjects;
use super::side::Side;
use super::sitehold::SiteHold;

pub enum SplitStrategy<'a> {
    Random {
        val_fraction: f64,
        test_fraction: f64,
        group_by_identity: bool,
    },
    /// A pre-split, optionally with a site hold-out composed in the same call.
    PreSplit(PreSplit<'a>, SiteHold<'a>),
    LeaveOneOut(LeaveOneOut<'a>),
}

impl SplitStrategy<'_> {
    pub fn validate(&self) -> Result<()> {
        match self {
            SplitStrategy::Random {
                val_fraction,
                test_fraction,
                ..
            } => {
                for (name, v) in [("val", val_fraction), ("test", test_fraction)] {
                    if !(0.0..1.0).contains(v) {
                        return Err(Error::Value(format!(
                            "{name} must be a fraction in [0, 1), got {v}"
                        )));
                    }
                }
                Ok(())
            }
            SplitStrategy::PreSplit(_, sites) => sites.validate(),
            SplitStrategy::LeaveOneOut(l) => l.validate(),
        }
    }

    /// Whether the strategy reads resolved identities, for its own rules or its postcondition.
    pub fn needs_identity(&self) -> bool {
        self.check().subject
            || match self {
                SplitStrategy::Random {
                    group_by_identity, ..
                } => *group_by_identity,
                SplitStrategy::PreSplit(p, _) => p.needs_identity(),
                SplitStrategy::LeaveOneOut(l) => l.needs_identity(),
            }
    }

    /// The columns this strategy and the steps after it read, by slot.
    pub fn reads(&self, post_identity: bool) -> [bool; KEY_NAMES.len()] {
        let mut slots = [false; KEY_NAMES.len()];
        if self.needs_identity() || self.check().file || post_identity {
            slots[..IDENTITY_FIELDS].fill(true);
        }
        match self {
            SplitStrategy::PreSplit(PreSplit::Hints, _) => slots[SPLIT_HINT] = true,
            SplitStrategy::LeaveOneOut(l) => match l.knobs.axis {
                Axis::Site => slots[SITE] = true,
                Axis::Subject => {}
                Axis::Contrast => {
                    slots[INPUT_CONTRAST] = true;
                    slots[TARGET_CONTRAST] = true;
                }
            },
            _ => {}
        }
        if matches!(self, SplitStrategy::PreSplit(_, s) if !s.is_empty()) {
            slots[SITE] = true;
        }
        slots
    }

    /// The overlaps the postcondition checks. Flat shuffles and contrast hold-outs share
    /// subjects between sides on purpose; a strategy disjoint by construction skips that check.
    fn check(&self) -> Check {
        let both = Check {
            subject: true,
            file: true,
        };
        match self {
            SplitStrategy::Random { .. } => Check::default(),
            SplitStrategy::PreSplit(PreSplit::Subjects { .. }, _) => Check {
                subject: false,
                file: true,
            },
            SplitStrategy::PreSplit(p, _) if p.allows_overlap() => Check::default(),
            SplitStrategy::PreSplit(..) => both,
            SplitStrategy::LeaveOneOut(l) => Check {
                subject: l.knobs.axis == Axis::Site
                    && !matches!(
                        l.knobs.dest,
                        Dest::HeldToTest {
                            group_by_identity: false,
                            ..
                        }
                    ),
                file: true,
            },
        }
    }
}

/// Steps after the strategy: `few_shot` is `(num_subjects, seed)` on train; `caps` keeps the
/// first N subjects of train, val and test.
#[derive(Clone, Copy, Default)]
pub struct Post {
    pub few_shot: Option<(i64, u64)>,
    pub caps: [Option<usize>; 3],
}

impl Post {
    pub fn validate(&self) -> Result<()> {
        if self.few_shot.is_some() && self.caps[0].is_some() {
            return Err(Error::Value(
                "few_shot and a train subject cap are both declared; they are different knobs and \
                 the pair is refused"
                    .into(),
            ));
        }
        Ok(())
    }

    pub fn needs_identity(&self) -> bool {
        self.few_shot.is_some() || self.caps.iter().any(Option::is_some)
    }
}

pub struct Split {
    pub part: Partition,
    /// The few-shot subjects drawn, sorted; empty without a draw.
    pub few_shot: Vec<String>,
    /// The subjects and files on more than one side; `Some` only when the strategy allows it.
    pub overlap: Option<Overlap>,
}

pub fn split(
    cols: &Columns<'_>,
    strategy: &SplitStrategy<'_>,
    seed: u64,
    post: &Post,
    naming: Naming,
) -> Result<Split> {
    strategy.validate()?;
    post.validate()?;
    let n = cols.rows_required()?;
    let who = (strategy.needs_identity() || post.needs_identity())
        .then(|| resolve_all(cols, naming))
        .transpose()?;
    let ids: Option<Identities<'_>> = who.as_deref().map(identities).transpose()?;
    let sides: Vec<Side> = match strategy {
        SplitStrategy::Random {
            val_fraction,
            test_fraction,
            group_by_identity,
        } => {
            let groups = group_by_identity
                .then(|| ids.as_ref().map(|i| i.ids.codes.as_slice()))
                .flatten();
            let p = partition(n, groups, *val_fraction, *test_fraction, seed)?;
            let mut sides = vec![Side::Train; n];
            for (list, to) in [(&p.val, Side::Val), (&p.test, Side::Test)] {
                list.iter().for_each(|&i| sides[i] = to);
            }
            sides
        }
        SplitStrategy::PreSplit(p, sites) => {
            let mut sides = pre_split(cols, ids.as_ref(), p)?;
            sites.apply(cols, &mut sides)?;
            sides
        }
        SplitStrategy::LeaveOneOut(l) => leave_one_out(cols, ids.as_ref(), l, seed)?,
    };
    let subject_ids = ids.as_ref().map(|i| &i.ids);
    disjoint(strategy.check(), &sides, subject_ids, cols)?;
    let overlap = matches!(strategy, SplitStrategy::PreSplit(p, _) if p.allows_overlap())
        .then(|| count(&sides, subject_ids, cols));
    let mut part = Partition::sweep(&sides);
    let mut few_shot = Vec::new();
    if let Some(ids) = ids.as_ref().filter(|_| post.needs_identity()) {
        let (codes, names) = (&ids.ids.codes, &ids.ids.names);
        if let Some((k, few_seed)) = post.few_shot {
            let chosen = few_shot_codes(part.train.iter().map(|&i| codes[i]), names, k, few_seed)?;
            let mut keep = vec![false; names.len()];
            chosen.iter().for_each(|&c| keep[c as usize] = true);
            part.train.retain(|&i| keep[codes[i] as usize]);
            few_shot = chosen
                .into_iter()
                .map(|c| names[c as usize].to_owned())
                .collect();
        }
        let sides = [&mut part.train, &mut part.val, &mut part.test];
        for (side, cap) in sides.into_iter().zip(post.caps) {
            if let Some(limit) = cap {
                *side = first_subjects(side, codes, limit);
            }
        }
    }
    Ok(Split {
        part,
        few_shot,
        overlap,
    })
}
