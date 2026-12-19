//! Source kinds that serve several of the old sources (step C9): `volume` (`kinds_volume`: the
//! whole-file readers) and `m4raw_group` (the four M4Raw routes; its table is `m4raw_group::kind`).
//! A kind has one `Spec`, the union of its members' options plus the option that picks the member
//! (`By::option`); each `Member` lists the options it reads, in its old source's order, which of
//! them it requires, and what its Python owner serves that it does not yet (`Planned`). An old
//! source name is refused by name (`retired`).
//!
//! A call under a kind is checked in the old order: an option the member does not read, then
//! (through `Args`) a repeated, mistyped or missing kind option, then a missing member option.
//! `kind_fault` names a kind the table cannot serve.

use super::super::core::error::{Error, Result};
use super::super::core::refusal::Refusal;
use super::super::sample::Meta;
use super::super::sample::args::{Spec, Ty, unknown_option};
use super::family::{Family, Planned};
use super::options::{Options, value};

pub type Build = fn(&Options<'_>) -> Result<Box<dyn Family>>;

pub fn build<F: Family + 'static>(o: &Options<'_>) -> Result<Box<dyn Family>> {
    Ok(Box::new(F::parse(o)?))
}

/// One member of a kind: the value of `By::option` that picks it, its family, the options it
/// reads as `(name, required)` and the options its owner serves that it does not yet.
pub struct Member {
    pub value: &'static str,
    pub build: Build,
    pub options: &'static [(&'static str, bool)],
    pub planned: Option<&'static Planned>,
}

/// The option that picks a kind's member, and the members.
pub struct By {
    pub option: &'static str,
    pub members: &'static [Member],
}

pub(super) type Reads = &'static [(&'static str, bool)];

pub(super) const fn member(value: &'static str, build: Build, options: Reads) -> Member {
    Member {
        value,
        build,
        options,
        planned: None,
    }
}

/// `member` with the options its owner serves and it does not yet.
pub(super) const fn planned(m: Member, p: &'static Planned) -> Member {
    Member {
        planned: Some(p),
        ..m
    }
}

pub(super) const PC: Reads = &[("precision", true), ("compute", true)];

impl By {
    /// The member `options` pick, the first text under `self.option` (the head filter's rule too).
    pub fn picked<'o>(&self, options: &'o [(String, Meta)]) -> Option<&'o str> {
        for (k, v) in options {
            if let (true, Meta::Str(s)) = (k == self.option, v) {
                return Some(s.as_str());
            }
        }
        None
    }

    /// The member `options` pick, when they name one.
    pub fn picked_member(&self, options: &[(String, Meta)]) -> Option<&'static Member> {
        let value = self.picked(options)?;
        let members: &'static [Member] = self.members;
        members.iter().find(|m| m.value == value)
    }

    fn member(&self, of: &str, value: &str) -> Result<&'static Member> {
        let members: &'static [Member] = self.members;
        members.iter().find(|m| m.value == value).ok_or_else(|| {
            let values: Vec<&str> = members.iter().map(|m| m.value).collect();
            Error::Value(format!(
                "{of} option {}: {value:?} is not one of {values:?}",
                self.option
            ))
        })
    }

    /// The family of the member `all` picks, built from `all` under the kind's `spec`.
    pub fn parse(&self, spec: &'static Spec, all: &[(String, Meta)]) -> Result<Box<dyn Family>> {
        let member = (self.picked(all))
            .map(|v| self.member(spec.name, v))
            .transpose()?;
        if let Some(m) = member {
            let reads: Vec<&str> = m.options.iter().map(|o| o.0).collect();
            if let Some((k, _)) = all
                .iter()
                .find(|(k, _)| k != self.option && !reads.contains(&k.as_str()))
            {
                let mut listed = vec![self.option];
                listed.extend(&reads);
                return Err(value(unknown_option(spec.name, k, &listed)));
            }
        }
        let o = Options::new(spec, all)?;
        let m = match member {
            Some(m) => m,
            None => self.member(spec.name, o.text(self.option)?)?,
        };
        if let Some((k, _)) = m
            .options
            .iter()
            .find(|(k, req)| *req && !all.iter().any(|(n, _)| n == k))
        {
            return Err(value(Refusal::Option {
                option: format!("{} option {k}", spec.name),
                rule: "is required and was not given".into(),
            }));
        }
        o.text(self.option)?;
        let family = (m.build)(&o)?;
        o.finish()?;
        Ok(family)
    }
}

/// The options a member serves, `(name, required, type)` with the types of `spec`.
pub fn member_listing(spec: &Spec, m: &Member) -> Vec<(&'static str, bool, Ty)> {
    m.options
        .iter()
        .filter_map(|(n, req)| {
            spec.options
                .iter()
                .find(|o| o.name == *n)
                .map(|o| (o.name, *req, o.ty))
        })
        .collect()
}

/// What is wrong with kind `spec` picked by `by`, or `None`: the picking option absent, optional
/// or not text; two members sharing a value; a member reading an option the spec lacks, or not
/// requiring one the spec requires; a spec option no member reads.
pub fn kind_fault(spec: &Spec, by: &By) -> Option<String> {
    let name = spec.name;
    match spec.options.iter().find(|o| o.name == by.option) {
        Some(o) if o.required && o.ty == Ty::Text => {}
        _ => {
            return Some(format!(
                "kind {name:?} needs a required text option {:?}",
                by.option
            ));
        }
    }
    for (i, m) in by.members.iter().enumerate() {
        if by.members[..i].iter().any(|p| p.value == m.value) {
            return Some(format!("kind {name:?} lists member {:?} twice", m.value));
        }
        if let Some((k, _)) = m
            .options
            .iter()
            .find(|(k, _)| spec.options.iter().all(|o| o.name != *k))
        {
            return Some(format!(
                "member {:?} of {name:?} reads {k:?}, which the spec lacks",
                m.value
            ));
        }
        let required = spec
            .options
            .iter()
            .filter(|o| o.required && o.name != by.option);
        if let Some(o) = required
            .clone()
            .find(|o| !m.options.contains(&(o.name, true)))
        {
            return Some(format!(
                "member {:?} of {name:?} does not require {:?}",
                m.value, o.name
            ));
        }
    }
    let orphan = spec.options.iter().find(|o| {
        o.name != by.option
            && by
                .members
                .iter()
                .all(|m| m.options.iter().all(|(k, _)| *k != o.name))
    });
    orphan.map(|o| format!("kind {name:?} declares {:?}, which no member reads", o.name))
}
