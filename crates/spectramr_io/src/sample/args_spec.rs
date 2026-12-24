//! The declarations `Args` binds against: an option's type (`Ty`), the option (`Opt`), a
//! component's options (`Spec`), the per-image parameter shape and the unknown-option refusal.
//! Pure Rust, no Python types. Peak memory: none; every declaration is static.

use super::super::super::core::error::Error;
use super::super::super::core::refusal::{Class, Refusal};
use super::super::subject::Meta;

/// The shape a value of one option must have.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ty {
    /// Any value; the read that takes it checks it.
    Any,
    Bool,
    Int,
    /// An int or a float.
    Number,
    /// A float, or an int read as one: `Number` under the name a float option declares.
    Float,
    /// A list or tuple of ints.
    Ints,
    Text,
    /// A list or tuple of texts.
    Texts,
    /// `None`, or a value of the inner type.
    Maybe(&'static Ty),
    /// A resource, not a value: one tensor (`args_res`).
    Array,
    /// A resource: tensors by image name.
    Arrays,
    /// A resource: tensors in the order given.
    ArrayList,
    /// A resource: a handle to a built core.
    Core,
}

impl Ty {
    pub fn admits(self, v: &Meta) -> bool {
        match (self, v) {
            (Ty::Any, _)
            | (Ty::Bool, Meta::Bool(_))
            | (Ty::Int, Meta::Int(_))
            | (Ty::Number | Ty::Float, Meta::Int(_) | Meta::Float(_))
            | (Ty::Text, Meta::Str(_))
            | (Ty::Maybe(_), Meta::None) => true,
            (Ty::Ints, Meta::List(l) | Meta::Tuple(l)) => {
                l.iter().all(|m| matches!(m, Meta::Int(_)))
            }
            (Ty::Texts, Meta::List(l) | Meta::Tuple(l)) => {
                l.iter().all(|m| matches!(m, Meta::Str(_)))
            }
            (Ty::Maybe(inner), v) => inner.admits(v),
            _ => false,
        }
    }

    pub(super) fn label(self) -> String {
        match self {
            Ty::Any => "any value".into(),
            Ty::Bool => "a bool".into(),
            Ty::Int => "an int".into(),
            Ty::Number => "a number".into(),
            Ty::Float => "a float".into(),
            Ty::Ints => "a list of ints".into(),
            Ty::Text => "text".into(),
            Ty::Texts => "a list of texts".into(),
            Ty::Maybe(inner) => format!("{} or None", inner.label()),
            Ty::Array => "a tensor resource".into(),
            Ty::Arrays => "a map of tensor resources".into(),
            Ty::ArrayList => "a list of tensor resources".into(),
            Ty::Core => "a core handle".into(),
        }
    }
}

/// A parameter given once for every image or per image name (`IntensityTransform.get_parameter`).
#[derive(Clone, Debug)]
pub enum PerImage<T> {
    All(T),
    By(Vec<(String, T)>),
}

impl<T: Clone> PerImage<T> {
    /// The value for image `name`; a name the map does not hold is the KeyError the owner's dict
    /// lookup raises.
    pub fn get(&self, name: &str) -> std::result::Result<T, Error> {
        match self {
            PerImage::All(v) => Ok(v.clone()),
            PerImage::By(m) => m
                .iter()
                .find(|(k, _)| k == name)
                .map(|(_, v)| v.clone())
                .ok_or_else(|| Error::Key(name.to_owned())),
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

    /// A typed option a build may leave out.
    pub const fn optional(name: &'static str, ty: Ty) -> Self {
        Opt {
            name,
            ty,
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

    pub(super) fn opt(&self, k: &str) -> Option<&'static Opt> {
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

    pub(super) fn option(&self, k: &str, rule: String) -> Refusal {
        Refusal::Option {
            option: format!("{} option {k}", self.name),
            rule,
        }
    }
}
