//! The stages a source requires at the head of every item, declared on its `sources!` row as plain
//! data. A source names a stage and the index options the stage reads; it builds and runs no stage
//! itself (B4). `plan::heads` resolves the names through `STAGES` once, at index build, and the
//! item path applies them right after `item_at`, so every reader of an item gets the same bytes.
//!
//! Per-arm options reach a head as `head.<Stage>.<option>` index options, forwarded as `<option>`
//! to the stage, whose own `Spec` and `Args::finish` refuse a value it cannot take. Only the
//! options the row lists in `per_arm` are an arm's to give: a stage's `Spec` may serve other mounts
//! with options this one never reads, and advertising those would advertise unread knobs. A `head.`
//! option naming a stage the row does not declare, or an option not in its `per_arm`, raises here,
//! at index build, naming source, stage and option.
//! A row may also pin options that never vary per arm (`fixed`); they are not index options, so
//! they stay out of the index digest, and a per-arm option that names one is refused.
//! On a kind's row a head may name one `member`; only that member's items pass through it.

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
    /// The stage options an arm may give as `head.<Stage>.<option>`, and the only ones listed.
    pub per_arm: &'static [&'static str],
    /// On a kind's row, the one member whose items pass through this head; `None` for every item.
    pub member: Option<&'static str>,
}

impl Head {
    /// Whether this head runs on the items of `member` (`None`: a one-family row, or no member
    /// picked yet).
    pub fn serves(&self, member: Option<&str>) -> bool {
        self.member.is_none() || self.member == member
    }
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
    /// `ConcatRole`'s `groups`: `(keys, into)` per group.
    Groups(&'static [(&'static [&'static str], &'static str)]),
}

fn texts(l: &[&str]) -> Meta {
    Meta::List(l.iter().map(|t| Meta::Str((*t).to_owned())).collect())
}

fn texts_repr(l: &[&str]) -> String {
    let items: Vec<String> = l.iter().map(|t| format!("'{t}'")).collect();
    format!("[{}]", items.join(", "))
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
            Fixed::Texts(l) => texts(l),
            Fixed::Groups(g) => Meta::List(
                g.iter()
                    .map(|(keys, into)| {
                        Meta::Map(vec![
                            ("keys".into(), texts(keys)),
                            ("into".into(), Meta::Str((*into).to_owned())),
                        ])
                    })
                    .collect(),
            ),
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
            Fixed::Texts(l) => texts_repr(l),
            Fixed::Groups(g) => {
                let items: Vec<String> = g
                    .iter()
                    .map(|(k, i)| format!("{{'keys': {}, 'into': '{i}'}}", texts_repr(k)))
                    .collect();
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

/// `options` split for source `source`: what the family reads (every option but the `head.` ones)
/// and what each head is given. A mapped index option is one the row's spec lists (`heads_fault`),
/// so the family reads it too and it is advertised like any other.
pub fn split(
    source: &str,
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
            if !h.per_arm.contains(&option) {
                return Err(Error::Value(format!(
                    "dataset {source:?} head stage {stage:?} takes no per-arm option {option:?} \
                     (option {name:?}); its per-arm options are {:?}",
                    h.per_arm
                )));
            }
            slot.1.push((option.to_owned(), value.clone()));
            continue;
        }
        family.push((name.clone(), value.clone()));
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

/// What is wrong with one row's heads, or `None`: a stage declared twice over one member (`None`,
/// every member, meets any other declaration of the stage), an index option the row's
/// `spec` does not list mapped (it would be read but never advertised), a stage option one head
/// maps or pins twice, or a per-arm option listed twice or also mapped or pinned. Whether the stage
/// reads a per-arm option is `plan::heads::head_fault`'s, which can name stages.
pub fn heads_fault(source: &str, spec: &Spec, heads: &[Head]) -> Option<String> {
    for (i, h) in heads.iter().enumerate() {
        if let Some((_, index)) = h
            .options
            .iter()
            .find(|(_, index)| !spec.names().contains(index))
        {
            return Some(format!(
                "source {source:?} head stage {:?} maps index option {index:?}, which the source \
                 does not list",
                h.stage
            ));
        }
        // A stage repeats only over disjoint members, so one item meets it at most once.
        let overlaps = |p: &Head| p.member.is_none() || h.member.is_none() || p.member == h.member;
        if heads[..i].iter().any(|p| p.stage == h.stage && overlaps(p)) {
            return Some(format!(
                "source {source:?} declares head stage {:?} twice over member {:?}",
                h.stage, h.member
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
        for (j, o) in h.per_arm.iter().enumerate() {
            if h.per_arm[..j].contains(o) || own.contains(o) {
                return Some(format!(
                    "source {source:?} head stage {:?} lists per-arm option {o:?} twice, or also \
                     maps or pins it",
                    h.stage
                ));
            }
        }
    }
    None
}
