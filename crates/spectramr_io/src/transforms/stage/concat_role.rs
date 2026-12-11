//! `ConcatRole`: role images made of other images, `torch.cat` of their data on axis 0 with
//! torch's checks and float promotion (`sample::concat`), each served as a new scalar image with
//! the identity affine. The head of `quantitative` (its maps concatenated into `target`) and of the
//! M4Raw triplets (the contrasts' images into `input`, and `target`).
//!
//! - `groups: [{keys: [..], into: ".."}, ..]` run in order; `keys`/`into` is one group.
//! - A key with a leading underscore is private: the group that reads it removes it, so it is
//!   read by one group only, and a private `into` must be read by a later group.
//! - Refused at build: no group, an empty group, an `into` written twice or among its own parts, a
//!   private key read twice or never read, both forms given, or neither.
//!
//! Equivalence: bitwise (casts that widen exactly, and a byte concatenation). Peak memory: one
//! group's widened parts and its output.

use super::super::super::core::error::Result;
use super::super::super::core::refusal::{Class, Refusal};
use super::super::super::sample::args::{Args, Opt, Spec, Ty};
use super::super::super::sample::concat::cat;
use super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::super::sample::{Domain, Image, Kind};
use super::{Stage, StageCtx, StageSpec};

/// Whether `key` is private to the head: read once, then removed.
pub fn private(key: &str) -> bool {
    key.starts_with('_')
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Group {
    keys: Vec<String>,
    into: String,
}

pub struct ConcatRole {
    groups: Vec<Group>,
}

fn refuse(text: String) -> Refusal {
    Refusal::owner(Class::Value, format!("ConcatRole {text}"))
}

fn strings(m: &Meta) -> Option<Vec<String>> {
    match m {
        Meta::List(v) => v
            .iter()
            .map(|t| match t {
                Meta::Str(s) => Some(s.clone()),
                _ => None,
            })
            .collect(),
        _ => None,
    }
}

/// One group of `groups`: a map with exactly `keys` (texts) and `into` (a text).
fn group(m: &Meta) -> Option<Group> {
    let Meta::Map(fields) = m else { return None };
    let mut keys = None;
    let mut into = None;
    for (k, v) in fields {
        match (k.as_str(), v) {
            ("keys", v) if keys.is_none() => keys = Some(strings(v)?),
            ("into", Meta::Str(s)) if into.is_none() => into = Some(s.clone()),
            _ => return None,
        }
    }
    Some(Group {
        keys: keys?,
        into: into?,
    })
}

fn groups(a: &Args<'_>) -> std::result::Result<Vec<Group>, Refusal> {
    match (a.optional("groups")?, a.optional("keys")?) {
        (Some(g), None) => {
            let Meta::List(list) = g else {
                return Err(a.wrong_value("groups"));
            };
            list.iter()
                .map(|m| group(m).ok_or_else(|| a.wrong_value("groups")))
                .collect()
        }
        (None, Some(_)) => Ok(vec![Group {
            keys: a.texts("keys")?.into_iter().map(str::to_owned).collect(),
            into: a.text("into")?.to_owned(),
        }]),
        (Some(_), Some(_)) => Err(refuse("takes groups or keys/into, not both".into())),
        (None, None) => Err(refuse("needs groups, or keys and into".into())),
    }
}

/// What is wrong with `groups` as a sequence, or `None`.
fn fault(groups: &[Group]) -> Option<String> {
    if groups.is_empty() {
        return Some("has no group".into());
    }
    for (i, g) in groups.iter().enumerate() {
        if g.keys.is_empty() {
            return Some(format!("group {i} (into {:?}) joins no key", g.into));
        }
        if groups[..i].iter().any(|p| p.into == g.into) {
            return Some(format!("writes {:?} twice", g.into));
        }
        if g.keys.contains(&g.into) {
            return Some(format!(
                "group {i} writes {:?}, one of its own parts",
                g.into
            ));
        }
        let earlier = groups[..i].iter().flat_map(|p| &p.keys);
        let read: Vec<&String> = earlier.chain(&g.keys).collect();
        let n = read.len() - g.keys.len();
        for (j, k) in g.keys.iter().enumerate() {
            if private(k) && read[..n + j].contains(&k) {
                return Some(format!(
                    "reads private key {k:?} twice; the first read removed it"
                ));
            }
        }
        if private(&g.into) && !groups[i + 1..].iter().any(|l| l.keys.contains(&g.into)) {
            return Some(format!(
                "writes private key {:?}, which no later group reads",
                g.into
            ));
        }
    }
    None
}

impl StageSpec for ConcatRole {
    const SPEC: Spec = Spec {
        name: "ConcatRole",
        options: &[
            Opt::optional("groups", Ty::Any),
            Opt::optional("keys", Ty::Texts),
            Opt::optional("into", Ty::Text),
        ],
    };

    fn build(a: &Args<'_>) -> std::result::Result<Self, Refusal> {
        let groups = groups(a)?;
        if let Some(text) = fault(&groups) {
            return Err(refuse(text));
        }
        Ok(ConcatRole { groups })
    }
}

impl ConcatRole {
    /// Each group's `(keys, into)`, in order (the device description's reading).
    pub fn groups(&self) -> Vec<(Vec<String>, String)> {
        self.groups
            .iter()
            .map(|g| (g.keys.clone(), g.into.clone()))
            .collect()
    }
}

impl Stage for ConcatRole {
    fn apply(&self, s: &mut Subject<'_>, _ctx: &mut StageCtx) -> Result<()> {
        for g in &self.groups {
            let parts = g
                .keys
                .iter()
                .map(|k| s.image(k).map(Image::data))
                .collect::<Result<Vec<_>>>()?;
            let joined = cat(&parts)?;
            let image = Image::new(joined, None, Kind::Scalar, Domain::Image)?;
            // Inserted first: a subject refuses to lose its last image.
            s.insert(g.into.clone(), Entry::Image(image));
            for k in g.keys.iter().filter(|k| private(k)) {
                s.remove(k)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "tests_concat_role.rs"]
mod tests;
