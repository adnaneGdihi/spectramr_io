//! A source's declared head stages (`datasets::heads`), built once at index build through `STAGES`
//! and applied in the item path right after `item_at`. Here and not in `datasets/`, which names
//! no stage (B4), nor in `transforms/`, which names no source (B5).
//!
//! A head stage's options are validated by its own `Spec` and `Args::finish`; an unknown name or
//! a refused option raises at index build with the refusal's class, naming the source and the
//! stage. A key a head adds joins the item's order after the keys the source declared.

use super::super::core::error::{Error, Result};
use super::super::core::refusal::Refusal;
use super::super::datasets::family::{Family, Key};
use super::super::datasets::heads::{Given, Head};
use super::super::datasets::item::Item;
use super::super::datasets::sources::{self, Source};
use super::super::sample::Meta;
use super::super::sample::args::{Args, Spec};
use super::super::transforms::stage::{Stage, StageCtx};
use super::super::transforms::stage_kinds::row;

/// One source's head stages, built.
pub struct Heads {
    stages: Vec<Box<dyn Stage>>,
}

fn named(source: &str, stage: &str, r: Refusal) -> Error {
    r.class()
        .error(format!("dataset {source:?} head stage {stage:?}: {r}"))
}

fn build(source: &str, stage: &str, given: &[(String, Meta)]) -> Result<Box<dyn Stage>> {
    let r = row(stage).ok_or_else(|| {
        Error::Value(format!(
            "dataset {source:?} head stage {stage:?}: no stage serves that name"
        ))
    })?;
    let args = Args::new(r.build.spec, given).map_err(|e| named(source, stage, e))?;
    let built = (r.build.make)(&args).map_err(|e| named(source, stage, e))?;
    args.finish().map_err(|e| named(source, stage, e))?;
    Ok(built)
}

impl Heads {
    /// The stages of `source`, each given its options from `given`.
    pub fn build(source: &str, given: &Given) -> Result<Heads> {
        let stages = given
            .iter()
            .map(|(stage, opts)| build(source, stage, opts))
            .collect::<Result<_>>()?;
        Ok(Heads { stages })
    }

    #[cfg(test)]
    pub(super) fn of(stages: Vec<Box<dyn Stage>>) -> Heads {
        Heads { stages }
    }

    /// Whether the source declares no head stage.
    pub fn is_empty(&self) -> bool {
        self.stages.is_empty()
    }

    /// Runs the stages over `item` in their declared order under `key`; a stage's warnings join
    /// the item's notes.
    pub fn apply(&self, item: &mut Item, key: &Key) -> Result<()> {
        if self.stages.is_empty() {
            return Ok(());
        }
        let mut ctx = StageCtx::new(key.clone(), 0, 1);
        for s in &self.stages {
            s.apply(&mut item.subject, &mut ctx)?;
        }
        let added: Vec<String> = item
            .subject
            .keys()
            .filter(|k| !item.order.iter().any(|o| o == k))
            .map(str::to_owned)
            .collect();
        item.order.extend(added);
        item.notes
            .extend(ctx.warnings.into_iter().map(|w| w.message));
        Ok(())
    }
}

/// The family of source `name` and its built head stages, from the index's options.
pub fn open(name: &str, options: &[(String, Meta)]) -> Result<(Box<dyn Family>, Heads)> {
    let (family, given) = sources::parse_with_heads(name, options)?;
    Ok((family, Heads::build(name, &given)?))
}

/// Item `i` of `index` read by `family`, its head stages applied: the one item path.
pub fn item_at(
    family: &dyn Family,
    heads: &Heads,
    index: &super::super::datasets::index::Index,
    i: usize,
    key: &Key,
) -> Result<Item> {
    let mut item = family.item_at(index, i, key)?;
    heads.apply(&mut item, key)?;
    Ok(item)
}

/// The spec a head stage `name` is built with, or None for a name no stage serves.
pub fn stage_spec(name: &str) -> Option<&'static Spec> {
    row(name).map(|r| r.build.spec)
}

/// A head of a row in `rows` that names no stage `STAGES` serves, as `(source, stage)`.
pub fn unserved(rows: &[Source]) -> Option<(&'static str, &'static str)> {
    rows.iter().find_map(|r| {
        r.head
            .iter()
            .find(|h: &&Head| row(h.stage).is_none())
            .map(|h| (r.name, h.stage))
    })
}
