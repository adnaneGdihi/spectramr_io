//! A dataset index that leaves its coil head to the caller's device: the item path stops before
//! the head, and [`Tail`] says which stage the caller runs instead, with the options the head was
//! built with. The index option [`DEFERRED`] carries it, so such an index pickles, digests and
//! caches apart from the one that runs its head.
//!
//! Only a coil head that is the last thing an item goes through can be left out. The item keeps
//! the private stamps the stage reads; the stage removes them.

use super::super::core::error::{Error, Result};
use super::super::datasets::family::{CoilHeadUse, Family};
use super::super::datasets::heads::Given;
use super::super::datasets::item::Item;
use super::super::sample::Meta;
use super::super::transforms::project::coil_head_phase_ref::SUPPORT;

/// The index option that stops the item path before the coil head.
pub const DEFERRED: &str = "head.deferred";

/// The stage name of a coil head.
pub const COIL_HEAD: &str = "CoilCombineTransform";

/// The options of the coil head whose values name stamps it reads off the item.
const STAMPS: [&str; 3] = ["split_key", "layout_key", "divisors"];

/// The head stage the caller runs.
#[derive(Clone, Debug, PartialEq)]
pub struct Tail {
    pub stage: &'static str,
    pub options: Vec<(String, Meta)>,
}

/// `options` without [`DEFERRED`], and whether it was there.
pub fn taken(options: &[(String, Meta)]) -> (Vec<(String, Meta)>, bool) {
    let own: Vec<_> = (options.iter())
        .filter(|(n, _)| n != DEFERRED)
        .cloned()
        .collect();
    let deferred = own.len() < options.len();
    (own, deferred)
}

fn names(m: Option<&Meta>) -> Vec<&str> {
    match m {
        Some(Meta::Str(s)) => vec![s],
        Some(Meta::List(l)) => (l.iter())
            .filter_map(|m| match m {
                Meta::Str(s) => Some(s.as_str()),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    }
}

impl Tail {
    /// The coil head of `source`'s heads `given`; `None` when the source has none or it leaves
    /// every item as it is, `Unsupported` when something reads the combined item.
    pub fn of(source: &str, family: &dyn Family, given: &Given) -> Result<Option<Tail>> {
        let Some(at) = given.iter().position(|(s, _)| *s == COIL_HEAD) else {
            return Ok(None);
        };
        let (stage, mut options) = given[at].clone();
        let method = |(n, v): &(String, Meta)| n == "method" && *v == Meta::Str("none".into());
        if options.iter().any(method) {
            return Ok(None);
        }
        let refused = |why: &str| {
            Error::Unsupported(format!(
                "the coil head of source {source:?} cannot be left to the device: {why}"
            ))
        };
        let shared = match family.coil_head_use() {
            CoilHeadUse::Idle => return Ok(None),
            CoilHeadUse::Read(why) => return Err(refused(why)),
            CoilHeadUse::Last(shared) => shared,
        };
        if let Some((next, _)) = given.get(at + 1) {
            return Err(refused(&format!("{next} runs after it")));
        }
        // On the host the shared names are linked after the head has run; here they exist before.
        if let Some((_, Meta::List(keys))) = options.iter_mut().find(|(n, _)| n == "keys") {
            keys.extend(shared.iter().map(|n| Meta::Str((*n).to_owned())));
        }
        Ok(Some(Tail { stage, options }))
    }

    fn option(&self, name: &str) -> Vec<&str> {
        names(self.options.iter().find(|(n, _)| n == name).map(|o| &o.1))
    }

    /// Whether the stage reads the item's stamp `key`.
    pub fn reads(&self, key: &str) -> bool {
        STAMPS.iter().any(|s| self.option(s).contains(&key))
    }

    /// `item` as the caller gets it: without the place held for the label the stage adds. A name
    /// that shares a buffer the stage replaces must be one of its keys, or it would stay raw.
    pub fn leave(&self, item: &mut Item) -> Result<()> {
        item.order.retain(|k| k != SUPPORT);
        // A stage takes its stamps as plain values, not as the tensors an item gives numbers as.
        let stamps = item.order.iter().filter(|k| self.reads(k)).cloned();
        item.plain.extend(stamps);
        let keys = self.option("keys");
        let missed = |l: &&super::super::datasets::item::Link| {
            keys.contains(&l.of.as_str()) && !keys.contains(&l.name.as_str())
        };
        match item.links.iter().find(missed) {
            None => Ok(()),
            Some(l) => Err(Error::Runtime(format!(
                "{:?} shares {:?} and is no key of the deferred {}: it would keep every coil",
                l.name, l.of, self.stage
            ))),
        }
    }
}
