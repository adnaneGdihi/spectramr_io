//! The dataset families behind `DatasetIndex`, one per Python owner. A family reads its options
//! by name with no defaults (`parse`), derives build-time values for the entries (`derive`) and
//! serves item `i` (`item`), from the steps in `steps`, `held` and `coil`. The registry maps a
//! family name to its constructor; an unknown name raises. A family that draws says so (`draws`)
//! and keys its draws on the active draw scope's root and pass (`Key`, as the plane stages do).

use super::super::core::error::{Error, Result};
use super::super::sample::Meta;
pub use super::super::transforms::stage::{DrawKey, Missing};
use super::index::Entry;
use super::item::Item;
use super::options::Options;

/// The active draw scope's key, or why there is none.
pub type Key = std::result::Result<DrawKey, Missing>;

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
}

type Build = fn(&Options<'_>) -> Result<Box<dyn Family>>;

fn build<F: Family + 'static>(o: &Options<'_>) -> Result<Box<dyn Family>> {
    Ok(Box::new(F::parse(o)?))
}

const REGISTRY: &[(&str, Build)] = &[
    ("flow_synthetic", build::<super::flow::Flow>),
    ("pde_burgers", build::<super::burgers::Burgers>),
    ("pde_darcy", build::<super::darcy::Darcy>),
    ("universal_fastmri_h5", build::<super::kspace_h5::Universal>),
    ("m4raw_repetition", build::<super::m4raw::M4Raw>),
    ("m4raw_triplet", build::<super::m4raw_triplet::Triplet>),
    (
        "m4raw_repetition_triplet",
        build::<super::m4raw_rep_triplet::RepTriplet>,
    ),
];

/// The family names, in the registry's order.
pub fn names() -> Vec<&'static str> {
    REGISTRY.iter().map(|(n, _)| *n).collect()
}

/// The family `name` built from `options`, every option read or refused.
pub fn parse(name: &str, options: &[(String, Meta)]) -> Result<Box<dyn Family>> {
    let Some((_, make)) = REGISTRY.iter().find(|(n, _)| *n == name) else {
        let known: Vec<&str> = REGISTRY.iter().map(|(n, _)| *n).collect();
        return Err(Error::Value(format!(
            "unknown dataset family {name:?}; known: {known:?}"
        )));
    };
    let o = Options::new(name, options);
    let family = make(&o)?;
    o.finish()?;
    Ok(family)
}
