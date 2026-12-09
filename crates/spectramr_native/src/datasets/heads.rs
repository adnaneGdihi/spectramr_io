//! The stages a source requires at the head of every item, declared on its `sources!` row as plain
//! data. A source names a stage and the index options the stage reads; it builds and runs no stage
//! itself (B4). `plan::heads` resolves the names through `STAGES` once, at index build, and the
//! item path applies them right after `item_at`, so every reader of an item gets the same bytes.
//!
//! Per-arm options reach a head as `head.<Stage>.<option>` index options, forwarded as `<option>`
//! to the stage, whose own `Spec` and `Args::finish` refuse what it does not read. A `head.` option
//! naming a stage the row does not declare raises here, at index build, naming source and stage.
//! A row may also pin options that never vary per arm (`fixed`); they are not index options, so
//! they stay out of the index digest, and a per-arm option that names one is refused.

use super::super::core::error::{Error, Result};
use super::super::sample::Meta;
use super::super::sample::args::Spec;

/// One stage a source requires at its head.
#[derive(Clone, Copy, Debug)]
pub struct Head {
    /// The stage's name in `STAGES`.
    pub stage: &'static str,
    /// `(stage option, index option)`: index options the stage reads, under the stage's name.
    pub options: &'static [(&'static str, &'static str)],
    /// `(stage option, value)`: options the row pins for every arm.
    pub fixed: &'static [(&'static str, Fixed)],
}

/// A pinned head option's value, a `Meta` a row can spell as a constant.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Fixed {
    None,
    Bool(bool),
    Int(i64),
    Ints(&'static [i64]),
    Float(f64),
    Text(&'static str),
    Texts(&'static [&'static str]),
}

impl Fixed {
    pub fn meta(self) -> Meta {
        match self {
            Fixed::None => Meta::None,
            Fixed::Bool(b) => Meta::Bool(b),
            Fixed::Int(i) => Meta::Int(i),
            Fixed::Ints(l) => Meta::List(l.iter().map(|i| Meta::Int(*i)).collect()),
            Fixed::Float(x) => Meta::Float(x),
            Fixed::Text(t) => Meta::Str(t.to_owned()),
            Fixed::Texts(l) => Meta::List(l.iter().map(|t| Meta::Str((*t).to_owned())).collect()),
        }
    }

    /// The value as Python writes it, for `plane_table()`.
    pub fn repr(self) -> String {
        match self {
            Fixed::None => "None".into(),
            Fixed::Bool(b) => (if b { "True" } else { "False" }).into(),
            Fixed::Int(i) => i.to_string(),
            Fixed::Ints(l) => {
                let items: Vec<String> = l.iter().map(i64::to_string).collect();
                format!("[{}]", items.join(", "))
            }
            Fixed::Float(x) => format!("{x:?}"),
            Fixed::Text(t) => format!("'{t}'"),
            Fixed::Texts(l) => {
                let items: Vec<String> = l.iter().map(|t| format!("'{t}'")).collect();
                format!("[{}]", items.join(", "))
            }
        }
    }
}

/// A row with no head stage.
pub const NO_HEAD: &[Head] = &[];

/// The prefix of a per-arm head option: `head.<Stage>.<option>`.
pub const PREFIX: &str = "head.";

/// The options each of `heads` is given, in head order: its fixed options, its mapped index
/// options, then its `head.<Stage>.*` options, each under the stage's own option name.
pub type Given = Vec<(&'static str, Vec<(String, Meta)>)>;

/// `options` split for source `source`: what the family reads (every option but the `head.` ones
/// and those only a head reads) and what each head is given.
pub fn split(
    source: &str,
    spec: &Spec,
    heads: &[Head],
    options: &[(String, Meta)],
) -> Result<(Vec<(String, Meta)>, Given)> {
    let mut given: Given = heads.iter().map(|h| (h.stage, Vec::new())).collect();
    let mut family = Vec::new();
    for (name, value) in options {
        if let Some(rest) = name.strip_prefix(PREFIX) {
            let (stage, option) = rest
                .split_once('.')
                .filter(|(s, o)| !s.is_empty() && !o.is_empty())
                .ok_or_else(|| {
                    Error::Value(format!(
                        "dataset {source:?} option {name:?} is not head.<Stage>.<option>"
                    ))
                })?;
            let Some((h, slot)) = heads
                .iter()
                .zip(given.iter_mut())
                .find(|(h, _)| h.stage == stage)
            else {
                let declared: Vec<&str> = heads.iter().map(|h| h.stage).collect();
                return Err(Error::Value(format!(
                    "dataset {source:?} has no head stage {stage:?} (option {name:?}); its head \
                     stages are {declared:?}"
                )));
            };
            if h.fixed.iter().any(|(f, _)| *f == option) {
                return Err(Error::Value(format!(
                    "dataset {source:?} head stage {stage:?} pins option {option:?}; an arm \
                     cannot give it (option {name:?})"
                )));
            }
            slot.1.push((option.to_owned(), value.clone()));
            continue;
        }
        let mapped = heads
            .iter()
            .any(|h| h.options.iter().any(|(_, index)| index == name));
        if !mapped || spec.names().contains(&name.as_str()) {
            family.push((name.clone(), value.clone()));
        }
    }
    for (h, (_, opts)) in heads.iter().zip(given.iter_mut()) {
        let mut mapped: Vec<(String, Meta)> = h
            .fixed
            .iter()
            .map(|(own, v)| ((*own).to_owned(), v.meta()))
            .collect();
        mapped.extend(h.options.iter().filter_map(|(own, index)| {
            let v = options.iter().find(|(n, _)| n == index)?;
            Some(((*own).to_owned(), v.1.clone()))
        }));
        mapped.append(opts);
        *opts = mapped;
    }
    Ok((family, given))
}

/// What is wrong with one row's heads, or `None`: a stage declared twice, a stage option one head
/// maps or pins twice.
pub fn heads_fault(source: &str, heads: &[Head]) -> Option<String> {
    for (i, h) in heads.iter().enumerate() {
        if heads[..i].iter().any(|p| p.stage == h.stage) {
            return Some(format!(
                "source {source:?} declares head stage {:?} twice",
                h.stage
            ));
        }
        let own: Vec<&str> = h
            .options
            .iter()
            .map(|o| o.0)
            .chain(h.fixed.iter().map(|f| f.0))
            .collect();
        if let Some((_, d)) = own.iter().enumerate().find(|(j, o)| own[..*j].contains(o)) {
            return Some(format!(
                "source {source:?} maps head option {d:?} of {:?} twice",
                h.stage
            ));
        }
    }
    None
}
