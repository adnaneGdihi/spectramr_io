//! The dataset families behind `DatasetIndex`, one per Python owner. A family reads its options
//! by name with no defaults (`parse`), derives build-time values for the entries (`derive`) and
//! serves item `i` (`item`), from the steps in `steps`, `held` and `coil`. The `sources!` table
//! in `sources` maps a family name to its constructor, its option `Spec` and the options it does
//! not serve yet (`Planned`); an unknown name raises. A family that draws says so (`draws`) and
//! keys its draws on the active draw scope's root and pass (`Key`, as the plane stages do).

use super::super::core::error::{Error, Result};
use super::super::core::refusal::Refusal;
pub use super::super::rng::scope::{DrawKey, Missing};
use super::super::sample::Meta;
use super::super::sample::pyrepr::scalar_repr;
use super::index::{Entry, Index};
use super::item::Item;
use super::options::Options;
pub use super::sources::{head, names, parse, refuse, spec};
use super::trace::Trace;

/// The active draw scope's key, or why there is none.
pub type Key = std::result::Result<DrawKey, Missing>;

/// What a family does with its items around the coil head, for an index that leaves the head out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoilHeadUse {
    /// The head, where the row has one, passes every item of this index unchanged.
    Idle,
    /// Nothing reads the item after the heads; these names are linked to a key the head replaces.
    Last(&'static [&'static str]),
    /// The family reads the combined item, for this reason.
    Read(&'static str),
}

pub trait Family: Send + Sync {
    /// The family from the index's options; a name it does not read raises after it returns.
    fn parse(o: &Options<'_>) -> Result<Self>
    where
        Self: Sized;
    /// Values each entry derives from its files at build (no samples read); none by default.
    fn derive(&self, _entries: &mut [Entry]) -> Result<()> {
        Ok(())
    }
    /// Whether `item` reads `key`; when false the binding passes `Missing::Scope` unread.
    fn draws(&self) -> bool {
        false
    }
    /// Item `i`, which is entry `e` of the index, drawing (if it draws) under `key`.
    fn item(&self, i: usize, e: &Entry, key: &Key) -> Result<Item>;
    /// Item `i` of `index`. A family that substitutes a skipped group overrides this.
    fn item_at(&self, index: &Index, i: usize, key: &Key) -> Result<Item> {
        self.item(i, index.entry(i)?, key)
    }
    /// Item `i` of `index` with the loader's snapshot records the family takes on its item path
    /// (`trace`). A family whose owner records none refuses by default.
    fn item_traced(&self, _index: &Index, _i: usize, _key: &Key) -> Result<(Item, Trace)> {
        Err(Error::Unsupported(
            "this dataset family takes no loader snapshot records".into(),
        ))
    }
    /// What the owner reads off the item its head stages processed, for entry `e`; none by default.
    fn after_heads(&self, _e: &Entry, _item: &mut Item) -> Result<()> {
        Ok(())
    }
    /// What this index does around its coil head (`plan::heads_deferred`).
    fn coil_head_use(&self) -> CoilHeadUse {
        CoilHeadUse::Last(&[])
    }
    /// Hint the kernel to fetch the stored bytes item `i` of entry `e` will read under `key`
    /// (`core::advise`); returns the bytes hinted. None by default: a family hints only what it
    /// reads.
    fn advise(&self, _i: usize, _e: &Entry, _key: &Key) -> Result<u64> {
        Ok(0)
    }
    /// Read access to what a head stage keeps (`plan::heads::bind`); unused by default.
    fn bind_known(&self, _known: super::super::sample::repetition::Known) {}
}

/// What a family's Python owner serves that the family does not yet: the plane class, the
/// owner's file under `data/datasets/`, and per option `(name, what)`, where `{value}` in `what`
/// is the given value's Python repr. A shell passes such an option only when it is refused.
pub struct Planned {
    pub class: &'static str,
    pub owner: &'static str,
    pub options: &'static [(&'static str, &'static str)],
}

impl Planned {
    /// The first option of `self.options` (in its order) that `options` gives, refused by name.
    pub(super) fn refuse(&self, options: &[(String, Meta)]) -> Result<()> {
        for (name, what) in self.options {
            let Some((_, v)) = options.iter().find(|(n, _)| n == name) else {
                continue;
            };
            let value = scalar_repr(v).unwrap_or_else(|| format!("{v:?}"));
            return Err(Refusal::not_ported(
                self.class,
                self.owner,
                &what.replace("{value}", &value),
            )
            .into());
        }
        Ok(())
    }
}
