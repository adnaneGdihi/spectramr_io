//! The kind `m4raw_group`: one family, `M4RawGroup`, over the four M4Raw members, picked by the
//! option `group` through the one table `kind::M4RAW_GROUP`. A member parses its own options with
//! today's texts and serves its item; the family owns what is per kind: which member draws, that
//! only `repetitions` derives build-time values, binds the registering head's shifts and
//! substitutes an unreadable group on a substituting split (`skip`).
//!
//! - `repetitions`, `options`, `serve`, `window`, `stores`, `vendor`, `draw`:
//!   `M4RawRepetitionDataset`'s single-contrast route (family B; the repetition arithmetic is
//!   `kernels::repetition`, in head stages); `cross`: its cross-contrast route.
//! - `contrasts`: `M4RawTripletDataset`; `rep_contrasts`: `M4RawRepetitionTripletDataset`.
//! - `merged`: the reads of `load_kspace_volume` (family B; its NEX merge is the head stage
//!   `RepetitionAverage`).
//! - `read`: the one read path: every member's k-space reads and every repetition stack.

pub mod contrasts;
pub mod cross;
pub mod draw;
pub mod kind;
pub mod merged;
pub mod options;
pub mod read;
pub mod rep_contrasts;
pub mod repetitions;
pub mod serve;
pub mod skip;
pub mod snapshot;
pub mod stores;
pub mod vendor;
pub mod window;

#[cfg(test)]
mod tests_family;
#[cfg(test)]
mod tests_skip;
#[cfg(test)]
mod tests_snapshot;
#[cfg(test)]
mod tests_vendor;

use super::super::core::advise::advise_hdf5;
use super::super::core::error::{Error, Result};
use super::super::sample::repetition::Known;
use super::family::{CoilHeadUse, Family, Key};
use super::index::{Entry, Index};
use super::item::Item;
use super::options::Options as Opts;
use super::steps::selector;
use super::trace::Trace;
use contrasts::Triplet;
use merged::KspaceVolume;
use rep_contrasts::RepTriplet;
use repetitions::M4Raw;
use std::path::Path;

/// The member a `group` value picks, with what it parsed.
pub enum Member {
    Repetitions(M4Raw),
    Contrasts(Triplet),
    RepContrasts(RepTriplet),
    Merged(KspaceVolume),
}

/// The constructor of one member: its options read in its old source's order.
pub type Make = fn(&Opts<'_>) -> Result<Member>;

fn make_repetitions(o: &Opts<'_>) -> Result<Member> {
    M4Raw::parse(o).map(Member::Repetitions)
}

fn make_contrasts(o: &Opts<'_>) -> Result<Member> {
    Triplet::parse(o).map(Member::Contrasts)
}

fn make_rep_contrasts(o: &Opts<'_>) -> Result<Member> {
    RepTriplet::parse(o).map(Member::RepContrasts)
}

fn make_merged(o: &Opts<'_>) -> Result<Member> {
    KspaceVolume::parse(o).map(Member::Merged)
}

/// `m4raw_group`: the member its `group` picked.
pub struct M4RawGroup {
    member: Member,
}

impl Family for M4RawGroup {
    fn parse(o: &Opts<'_>) -> Result<Self> {
        let value = o.text(kind::M4RAW_GROUP.option)?;
        let make = kind::make(value)
            .ok_or_else(|| Error::Value(format!("m4raw_group has no member {value:?}")))?;
        Ok(M4RawGroup { member: make(o)? })
    }

    fn derive(&self, entries: &mut [Entry]) -> Result<()> {
        match &self.member {
            Member::Repetitions(m) => m.derive(entries),
            _ => Ok(()),
        }
    }

    fn draws(&self) -> bool {
        match &self.member {
            Member::Repetitions(m) => m.draws(),
            Member::Contrasts(t) => t.draws(),
            Member::RepContrasts(r) => r.draws(),
            Member::Merged(_) => false,
        }
    }

    fn coil_head_use(&self) -> CoilHeadUse {
        match &self.member {
            Member::Repetitions(m) if m.options.rss => {
                CoilHeadUse::Last(&["measured_kspace", "kspace"])
            }
            Member::Repetitions(_) => CoilHeadUse::Idle,
            _ => CoilHeadUse::Last(&[]),
        }
    }

    fn bind_known(&self, k: Known) {
        if let Member::Repetitions(m) = &self.member {
            let _ = m.known.set(k);
        }
    }

    /// The entry's slice of `kspace` in each of its files (the group's links: the repetitions or
    /// contrasts an item and its target read), or in the one repetition the item serves alone.
    fn advise(&self, i: usize, e: &Entry, key: &Key) -> Result<u64> {
        let sel = selector(e.slice, "kspace");
        if let Member::Repetitions(m) = &self.member
            && let Some(path) = m.served_alone(i, e, key)
        {
            return advise_hdf5(Path::new(path), &sel);
        }
        let mut paths: Vec<&str> = e.links.iter().map(|(_, p)| p.as_str()).collect();
        paths.push(&e.path);
        paths.sort_unstable();
        paths.dedup();
        paths
            .into_iter()
            .try_fold(0, |n, p| Ok(n + advise_hdf5(Path::new(p), &sel)?))
    }

    fn item(&self, i: usize, e: &Entry, key: &Key) -> Result<Item> {
        match &self.member {
            Member::Repetitions(m) => m.item(i, e, key),
            Member::Contrasts(t) => t.item(i, e, key),
            Member::RepContrasts(r) => r.item(i, e, key),
            Member::Merged(v) => v.item(e),
        }
    }

    /// Only `repetitions` skips a group: on a substituting split the probe moves on (`skip`),
    /// elsewhere a skip raises the owner's validation-split text.
    fn item_at(&self, index: &Index, i: usize, key: &Key) -> Result<Item> {
        let Member::Repetitions(m) = &self.member else {
            return self.item(i, index.entry(i)?, key);
        };
        served_at(m, index, i, |p| m.item(p, index.entry(p)?, key), |it| it)
    }

    /// The owner records on the `repetitions` member only (`trace`).
    fn item_traced(&self, index: &Index, i: usize, key: &Key) -> Result<(Item, Trace)> {
        let Member::Repetitions(m) = &self.member else {
            return Err(Error::Unsupported(
                "this m4raw_group member's owner takes no loader snapshot records".into(),
            ));
        };
        let traced = |p| m.item_traced(p, index.entry(p)?, key);
        served_at(m, index, i, traced, |t| &mut t.0)
    }
}

/// Item `i` through `get`, a skipped group substituted on a substituting split, else raising the
/// owner's validation-split text; `item` reaches the served item's notes.
fn served_at<T>(
    m: &M4Raw,
    index: &Index,
    i: usize,
    get: impl Fn(usize) -> Result<T>,
    item: fn(&mut T) -> &mut Item,
) -> Result<T> {
    if !m.substitute {
        return get(i).map_err(|x| match x {
            Error::Skip(why) => Error::Runtime(format!(
                "[M4Raw] idx={i} is unreadable and this split does not substitute groups \
                 (validation/test): {why}"
            )),
            x => x,
        });
    }
    skip::substitute(index, i, get, |mut served, notes| {
        item(&mut served).notes.splice(0..0, notes);
        served
    })
}
