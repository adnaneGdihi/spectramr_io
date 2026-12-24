//! A source's declared head stages (`datasets::heads`), built once at index build through `STAGES`
//! and applied in the item path right after `item_at`. Here and not in `datasets/`, which names
//! no stage (B4), nor in `transforms/`, which names no source (B5).
//!
//! A head stage's options are validated by its own `Spec` and `Args::finish`; an unknown name or
//! a refused option raises at index build with the refusal's class, naming the source and the
//! stage. A key a head adds keeps the slot the source reserved for it in the item's order, else
//! joins the end; a private key (leading underscore) left unserved after the heads raises.

use super::super::core::error::{Error, Result};
use super::super::core::refusal::Refusal;
use super::super::datasets::family::{Family, Key};
use super::super::datasets::heads::{Given, Head};
use super::super::datasets::item::Item;
use super::super::datasets::sources::{self, Source};
use super::super::datasets::trace::{Record, Trace};
use super::super::sample::Meta;
use super::super::sample::args::{Args, Spec, Ty};
use super::super::transforms::stage::{Stage, StageCtx};
use super::super::transforms::stage_kinds::row;
use super::heads_deferred::{self, Tail};

/// One source's head stages, built.
pub struct Heads {
    stages: Vec<Box<dyn Stage>>,
    /// Each stage's name in `STAGES`, for the taps of a traced item.
    names: Vec<&'static str>,
    /// The coil head the caller runs in the item path's place (`heads_deferred`).
    deferred: Option<Tail>,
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
        let names = given.iter().map(|(stage, _)| *stage).collect();
        Ok(Heads {
            stages,
            names,
            deferred: None,
        })
    }

    #[cfg(test)]
    pub(super) fn of(stages: Vec<Box<dyn Stage>>) -> Heads {
        let names = vec![""; stages.len()];
        Heads {
            stages,
            names,
            deferred: None,
        }
    }

    /// Whether a stage keeps state across items (`known_shifts`), which a cached item would skip.
    pub fn keeps_state(&self) -> bool {
        self.stages.iter().any(|s| s.known_shifts().is_some())
    }

    /// The coil head left to the caller, if any.
    pub fn deferred(&self) -> Option<&Tail> {
        self.deferred.as_ref()
    }

    /// Leaves `tail`, the last stage, to the caller.
    fn defer(&mut self, tail: Tail) {
        self.stages.pop();
        self.names.pop();
        self.deferred = Some(tail);
    }

    /// Whether the source declares no head stage.
    pub fn is_empty(&self) -> bool {
        self.stages.is_empty()
    }

    /// Runs the stages over `item` in their declared order under `key`; a stage's warnings join
    /// the item's notes. A key the source reserved in `item.order` keeps its slot; any other key a
    /// head added joins the end. A private key the order does not serve raises: no head consumed it.
    pub fn apply(&self, item: &mut Item, key: &Key) -> Result<()> {
        self.run(item, key, None)
    }

    /// `apply`, firing `trace`'s taps after each stage.
    fn run(&self, item: &mut Item, key: &Key, mut trace: Option<&mut Trace>) -> Result<()> {
        if !self.stages.is_empty() {
            let mut ctx = StageCtx::new(key.clone(), 0, 1);
            for (s, name) in self.stages.iter().zip(&self.names) {
                s.apply(&mut item.subject, &mut ctx)?;
                if let Some(t) = trace.as_deref_mut() {
                    t.fire(name, &item.subject)?;
                }
            }
            item.notes
                .extend(ctx.warnings.into_iter().map(|w| w.message));
        }
        let added: Vec<String> = item
            .subject
            .keys()
            .filter(|k| !item.order.iter().any(|o| o == k))
            .map(str::to_owned)
            .collect();
        let kept = |k: &str| self.deferred.as_ref().is_some_and(|t| t.reads(k));
        if let Some(k) = added.iter().find(|k| k.starts_with('_') && !kept(k)) {
            return Err(Error::Runtime(format!(
                "private key {k:?} is left in the item after its head stages: no stage consumed it"
            )));
        }
        if !self.stages.is_empty() || self.deferred.is_some() {
            item.order.extend(added);
        }
        if let Some(t) = &self.deferred {
            t.leave(item)?;
            if let Some(trace) = trace {
                trace.leave(t.stage);
            }
        }
        Ok(())
    }
}

/// The family of source `name` and its built head stages, from the index's options.
pub fn open(name: &str, options: &[(String, Meta)]) -> Result<(Box<dyn Family>, Heads)> {
    let (options, deferred) = heads_deferred::taken(options);
    let (family, given) = sources::parse_with_heads(name, &options)?;
    let mut heads = Heads::build(name, &given)?;
    if deferred {
        let tail = Tail::of(name, family.as_ref(), &given)?;
        heads.defer(tail.ok_or_else(|| {
            Error::Value(format!("dataset {name:?} runs no coil head to leave out"))
        })?);
    }
    bind(family.as_ref(), &heads);
    Ok((family, heads))
}

/// The coil head an index of source `name` under `options` could leave to its caller.
pub fn coil_tail(name: &str, options: &[(String, Meta)]) -> Result<Option<Tail>> {
    let (options, deferred) = heads_deferred::taken(options);
    if deferred {
        return Err(Error::Value(format!(
            "dataset {name:?} has already left its coil head to the caller"
        )));
    }
    let (family, given) = sources::parse_with_heads(name, &options)?;
    Tail::of(name, family.as_ref(), &given)
}

/// Gives `family` read access to what its first registering head keeps (`KnownShifts`).
pub fn bind(family: &dyn Family, heads: &Heads) {
    if let Some(k) = heads.stages.iter().find_map(|s| s.known_shifts()) {
        family.bind_known(k);
    }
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
    family.after_heads(index.entry(i)?, &mut item)?;
    Ok(item)
}

/// `item_at` with the loader's snapshot records the family takes on that same path
/// (`Family::item_traced`); never served from or offered to a cache tier.
pub fn item_traced(
    family: &dyn Family,
    heads: &Heads,
    index: &super::super::datasets::index::Index,
    i: usize,
    key: &Key,
) -> Result<(Item, Vec<Record>)> {
    let (mut item, mut trace) = family.item_traced(index, i, key)?;
    heads.run(&mut item, key, Some(&mut trace))?;
    family.after_heads(index.entry(i)?, &mut item)?;
    Ok((item, trace.finish()?))
}

/// The spec a head stage `name` is built with, or None for a name no stage serves.
pub fn stage_spec(name: &str) -> Option<&'static Spec> {
    row(name).map(|r| r.build.spec)
}

fn resource(t: Ty) -> bool {
    match t {
        Ty::Array | Ty::Arrays | Ty::ArrayList | Ty::Core => true,
        Ty::Maybe(inner) => resource(*inner),
        Ty::Any | Ty::Bool | Ty::Int | Ty::Number | Ty::Float | Ty::Ints | Ty::Text | Ty::Texts => {
            false
        }
    }
}

fn head_fault_of(source: &str, h: &Head) -> Option<String> {
    let Some(spec) = stage_spec(h.stage) else {
        return Some(format!(
            "source {source:?} head stage {:?}: no stage serves that name",
            h.stage
        ));
    };
    for o in h.per_arm {
        match spec.options.iter().find(|s| s.name == *o) {
            None => {
                return Some(format!(
                    "source {source:?} head stage {:?} lists per-arm option {o:?}, which the \
                     stage does not read",
                    h.stage
                ));
            }
            Some(s) if resource(s.ty) => {
                return Some(format!(
                    "source {source:?} head stage {:?} lists per-arm option {o:?}, a resource a \
                     call carries",
                    h.stage
                ));
            }
            Some(_) => {}
        }
    }
    None
}

/// What is wrong with the heads of `rows` that only a reader of `STAGES` can see, or `None`: a
/// head naming no stage, or a per-arm option its stage does not read or carries as a resource.
pub fn head_fault(rows: &[Source]) -> Option<String> {
    rows.iter()
        .find_map(|r| r.head.iter().find_map(|h| head_fault_of(r.name, h)))
}
