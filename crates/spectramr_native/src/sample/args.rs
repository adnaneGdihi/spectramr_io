//! The typed option reader: a `Spec` declares a component's options (name, type, whether a build
//! needs it) and `Args` binds one call's given values to it. Construction refuses an unknown
//! name, a name given twice, a value of the wrong type and a missing required option; a read
//! names the option it wants; `finish` refuses an option a build never read, so an option is
//! served or refused, never ignored. Pure Rust, no Python types.
//! Peak memory: the given values are borrowed, a read returns a view or one scalar.

use super::super::core::refusal::{Class, Refusal};
use super::subject::Meta;
use std::cell::RefCell;

/// The shape a value of one option must have.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ty {
    /// Any value; the read that takes it checks it.
    Any,
    Bool,
    Int,
    /// An int or a float.
    Number,
    Text,
    /// A list or tuple of texts.
    Texts,
    /// `None`, or a value of the inner type.
    Maybe(&'static Ty),
}

impl Ty {
    pub fn admits(self, v: &Meta) -> bool {
        match (self, v) {
            (Ty::Any, _)
            | (Ty::Bool, Meta::Bool(_))
            | (Ty::Int, Meta::Int(_))
            | (Ty::Number, Meta::Int(_) | Meta::Float(_))
            | (Ty::Text, Meta::Str(_))
            | (Ty::Maybe(_), Meta::None) => true,
            (Ty::Texts, Meta::List(l) | Meta::Tuple(l)) => {
                l.iter().all(|m| matches!(m, Meta::Str(_)))
            }
            (Ty::Maybe(inner), v) => inner.admits(v),
            _ => false,
        }
    }

    fn label(self) -> String {
        match self {
            Ty::Any => "any value".into(),
            Ty::Bool => "a bool".into(),
            Ty::Int => "an int".into(),
            Ty::Number => "a number".into(),
            Ty::Text => "text".into(),
            Ty::Texts => "a list of texts".into(),
            Ty::Maybe(inner) => format!("{} or None", inner.label()),
        }
    }
}

/// One option: its name, its type and whether a build needs it given.
#[derive(Clone, Copy, Debug)]
pub struct Opt {
    pub name: &'static str,
    pub ty: Ty,
    pub required: bool,
}

impl Opt {
    /// A named option whose value no build reads through a typed read yet.
    pub const fn any(name: &'static str) -> Self {
        Opt {
            name,
            ty: Ty::Any,
            required: false,
        }
    }

    pub const fn required(name: &'static str, ty: Ty) -> Self {
        Opt {
            name,
            ty,
            required: true,
        }
    }
}

/// A component's name and the options it serves.
#[derive(Debug)]
pub struct Spec {
    pub name: &'static str,
    pub options: &'static [Opt],
}

/// `kind` has no option `k`; `allowed` are the ones it has.
pub fn unknown_option(kind: &str, k: &str, allowed: &[&str]) -> Refusal {
    Refusal::owner(
        Class::Value,
        format!("{kind} has no option {k:?}; its options are {allowed:?}"),
    )
}

impl Spec {
    pub fn names(&self) -> Vec<&'static str> {
        self.options.iter().map(|o| o.name).collect()
    }

    fn opt(&self, k: &str) -> Option<&'static Opt> {
        self.options.iter().find(|o| o.name == k)
    }

    /// The first of `given` this spec does not declare.
    pub fn refuse_unknown<'k>(
        &self,
        given: impl IntoIterator<Item = &'k str>,
    ) -> Result<(), Refusal> {
        match given.into_iter().find(|k| self.opt(k).is_none()) {
            Some(k) => Err(unknown_option(self.name, k, &self.names())),
            None => Ok(()),
        }
    }

    fn option(&self, k: &str, rule: String) -> Refusal {
        Refusal::Option {
            option: format!("{} option {k}", self.name),
            rule,
        }
    }
}

/// One call's given values, bound to its `Spec`.
#[derive(Debug)]
pub struct Args<'a> {
    spec: &'static Spec,
    given: &'a [(String, Meta)],
    read: RefCell<Vec<&'static str>>,
}

impl<'a> Args<'a> {
    /// Binds `given` to `spec`, refusing an unknown name, a repeated name, a value its option's
    /// type does not admit, and a required option that is absent.
    pub fn new(spec: &'static Spec, given: &'a [(String, Meta)]) -> Result<Self, Refusal> {
        spec.refuse_unknown(given.iter().map(|(k, _)| k.as_str()))?;
        for (i, (k, v)) in given.iter().enumerate() {
            if given[..i].iter().any(|(p, _)| p == k) {
                return Err(spec.option(k, "is given twice".into()));
            }
            let want = spec.opt(k).map_or(Ty::Any, |o| o.ty);
            if !want.admits(v) {
                return Err(Self::wrong(spec, k, v, want));
            }
        }
        if let Some(o) = spec
            .options
            .iter()
            .find(|o| o.required && !given.iter().any(|(k, _)| k == o.name))
        {
            return Err(spec.option(o.name, "is required and was not given".into()));
        }
        Ok(Args {
            spec,
            given,
            read: RefCell::new(Vec::new()),
        })
    }

    fn wrong(spec: &Spec, k: &str, v: &Meta, want: Ty) -> Refusal {
        let text = format!("{} option {k}: {v:?} is not {}", spec.name, want.label());
        Refusal::owner(Class::Type, text)
    }

    fn get(&self, k: &'static str) -> Result<&'a Meta, Refusal> {
        if self.spec.opt(k).is_none() {
            return Err(self.spec.option(k, "is not declared by its spec".into()));
        }
        self.read.borrow_mut().push(k);
        self.given
            .iter()
            .find(|(n, _)| n == k)
            .map(|(_, v)| v)
            .ok_or_else(|| self.spec.option(k, "is required and was not given".into()))
    }

    fn typed<T>(
        &self,
        k: &'static str,
        want: Ty,
        pick: impl Fn(&'a Meta) -> Option<T>,
    ) -> Result<T, Refusal> {
        let v = self.get(k)?;
        pick(v).ok_or_else(|| Self::wrong(self.spec, k, v, want))
    }

    pub fn text(&self, k: &'static str) -> Result<&'a str, Refusal> {
        self.typed(k, Ty::Text, |v| match v {
            Meta::Str(s) => Some(s.as_str()),
            _ => None,
        })
    }

    pub fn flag(&self, k: &'static str) -> Result<bool, Refusal> {
        self.typed(k, Ty::Bool, |v| match v {
            Meta::Bool(b) => Some(*b),
            _ => None,
        })
    }

    pub fn int(&self, k: &'static str) -> Result<i64, Refusal> {
        self.typed(k, Ty::Int, |v| match v {
            Meta::Int(i) => Some(*i),
            _ => None,
        })
    }

    pub fn number(&self, k: &'static str) -> Result<f64, Refusal> {
        self.typed(k, Ty::Number, |v| match v {
            Meta::Int(i) => Some(*i as f64),
            Meta::Float(x) => Some(*x),
            _ => None,
        })
    }

    pub fn texts(&self, k: &'static str) -> Result<Vec<&'a str>, Refusal> {
        self.typed(k, Ty::Texts, |v| match v {
            Meta::List(l) | Meta::Tuple(l) => l
                .iter()
                .map(|m| match m {
                    Meta::Str(s) => Some(s.as_str()),
                    _ => None,
                })
                .collect(),
            _ => None,
        })
    }

    /// Refuses a given option no read asked for.
    pub fn finish(self) -> Result<(), Refusal> {
        let read = self.read.into_inner();
        match self.given.iter().find(|(k, _)| !read.contains(&k.as_str())) {
            Some((k, _)) => Err(self.spec.option(k, "was given and not read".into())),
            None => Ok(()),
        }
    }
}

#[cfg(test)]
#[path = "args_tests.rs"]
mod tests;
