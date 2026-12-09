//! The typed option reader: a `Spec` declares a component's options (name, type, whether a build
//! needs it) and `Args` binds one call's given values to it. Construction refuses an unknown
//! name, a name given twice, a value of the wrong type and a missing required option; a read
//! names the option it wants; `finish` refuses an option a build never read, so an option is
//! served or refused, never ignored. Pure Rust, no Python types.
//! Peak memory: the given values are borrowed, a read returns a view or one scalar.

use super::super::core::error::Error;
use super::super::core::refusal::{Class, Refusal};
use super::subject::Meta;
use std::cell::RefCell;

#[path = "args_res.rs"]
mod res;
#[cfg(test)]
#[path = "args_res_tests.rs"]
mod res_tests;

pub use res::Res;

/// The shape a value of one option must have.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ty {
    /// Any value; the read that takes it checks it.
    Any,
    Bool,
    Int,
    /// An int or a float.
    Number,
    /// A float; an int is not one.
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
            | (Ty::Number, Meta::Int(_) | Meta::Float(_))
            | (Ty::Float, Meta::Float(_))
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

    fn label(self) -> String {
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

/// A 64-bit unsigned value: an int read as its two's complement (`int(v) & (2**64 - 1)`), or the
/// decimal text a shell gives for a value above `i64::MAX`.
pub fn wide_of(v: &Meta) -> Option<u64> {
    match v {
        Meta::Int(i) => Some(*i as u64),
        Meta::Str(s) => s.parse().ok(),
        _ => None,
    }
}

/// Rows of three numbers (`np.asarray(v).reshape(-1, 3)`), from a list of lists.
pub fn rows_of(v: &Meta) -> Option<Vec<[f64; 3]>> {
    match v {
        Meta::List(l) | Meta::Tuple(l) => l
            .iter()
            .map(|r| numbers_of(r).and_then(|x| <[f64; 3]>::try_from(x).ok()))
            .collect(),
        _ => None,
    }
}

/// A count, read as the owner's `int(v) as u64`.
pub fn count_of(v: &Meta) -> Option<u64> {
    match v {
        Meta::Int(i) => Some(*i as u64),
        _ => None,
    }
}

/// An int or a float.
pub fn number_of(v: &Meta) -> Option<f64> {
    match v {
        Meta::Int(i) => Some(*i as f64),
        Meta::Float(x) => Some(*x),
        _ => None,
    }
}

/// The numbers of a list, tuple or float array value.
pub fn numbers_of(v: &Meta) -> Option<Vec<f64>> {
    match v {
        Meta::List(l) | Meta::Tuple(l) => l
            .iter()
            .map(|m| match m {
                Meta::Int(i) => Some(*i as f64),
                Meta::Float(x) => Some(*x),
                _ => None,
            })
            .collect(),
        Meta::Floats { values, .. } => Some(values.clone()),
        _ => None,
    }
}

/// One call's given values, bound to its `Spec`.
#[derive(Debug)]
pub struct Args<'a> {
    spec: &'static Spec,
    given: &'a [(String, Meta)],
    res: &'a [(String, Res)],
    read: RefCell<Vec<&'static str>>,
}

impl<'a> Args<'a> {
    /// Binds `given` to `spec`, refusing an unknown name, a repeated name, a value its option's
    /// type does not admit, and a required option that is absent.
    pub fn new(spec: &'static Spec, given: &'a [(String, Meta)]) -> Result<Self, Refusal> {
        Self::with_resources(spec, given, &[])
    }

    /// `new`, with the resources (tensors, core handles) the call carries beside its values; they
    /// are refused by the same rules, by option name.
    pub fn with_resources(
        spec: &'static Spec,
        given: &'a [(String, Meta)],
        res: &'a [(String, Res)],
    ) -> Result<Self, Refusal> {
        let names = || {
            given
                .iter()
                .map(|(k, _)| k.as_str())
                .chain(res.iter().map(|(k, _)| k.as_str()))
        };
        spec.refuse_unknown(names())?;
        let all: Vec<&str> = names().collect();
        if let Some((_, k)) = all.iter().enumerate().find(|(i, k)| all[..*i].contains(k)) {
            return Err(spec.option(k, "is given twice".into()));
        }
        for (k, v) in given {
            let want = spec.opt(k).map_or(Ty::Any, |o| o.ty);
            if !want.admits(v) {
                return Err(Self::wrong(spec, k, v, want));
            }
        }
        for (k, r) in res {
            let want = spec.opt(k).map_or(Ty::Any, |o| o.ty);
            if !r.fits(want) {
                let text = format!(
                    "{} option {k}: {} is not {}",
                    spec.name,
                    r.label(),
                    want.label()
                );
                return Err(Refusal::owner(Class::Type, text));
            }
        }
        if let Some(o) = spec
            .options
            .iter()
            .find(|o| o.required && !names().any(|k| k == o.name))
        {
            return Err(spec.option(o.name, "is required and was not given".into()));
        }
        Ok(Args {
            spec,
            given,
            res,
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

    /// The value of option `k` when it was given.
    pub fn optional(&self, k: &'static str) -> Result<Option<&'a Meta>, Refusal> {
        if self.spec.opt(k).is_none() {
            return Err(self.spec.option(k, "is not declared by its spec".into()));
        }
        self.read.borrow_mut().push(k);
        Ok(self.given.iter().find(|(n, _)| n == k).map(|(_, v)| v))
    }

    /// The value of option `k`, whatever its type.
    pub fn value(&self, k: &'static str) -> Result<&'a Meta, Refusal> {
        self.get(k)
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

    pub fn float(&self, k: &'static str) -> Result<f64, Refusal> {
        self.typed(k, Ty::Float, |v| match v {
            Meta::Float(x) => Some(*x),
            _ => None,
        })
    }

    pub fn ints(&self, k: &'static str) -> Result<Vec<i64>, Refusal> {
        self.typed(k, Ty::Ints, |v| match v {
            Meta::List(l) | Meta::Tuple(l) => l
                .iter()
                .map(|m| match m {
                    Meta::Int(i) => Some(*i),
                    _ => None,
                })
                .collect(),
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

    /// A value given once or as a map of image name to value, each read by `pick`; a value `pick`
    /// refuses is named with its option.
    pub fn per_image<T>(
        &self,
        k: &'static str,
        want: Ty,
        pick: impl Fn(&'a Meta) -> Option<T>,
    ) -> Result<PerImage<T>, Refusal> {
        let v = self.get(k)?;
        let bad = || Self::wrong(self.spec, k, v, want);
        match v {
            Meta::Map(m) => m
                .iter()
                .map(|(n, x)| Ok((n.clone(), pick(x).ok_or_else(bad)?)))
                .collect::<Result<_, Refusal>>()
                .map(PerImage::By),
            x => pick(x).map(PerImage::All).ok_or_else(bad),
        }
    }

    /// The refusal of option `k`'s value, which a build found out of range.
    pub fn wrong_value(&self, k: &'static str) -> Refusal {
        let v = self.get(k).unwrap_or(&Meta::None);
        Self::wrong(self.spec, k, v, Ty::Any)
    }

    /// A list or tuple of numbers.
    pub fn numbers(&self, k: &'static str) -> Result<Vec<f64>, Refusal> {
        let v = self.get(k)?;
        numbers_of(v).ok_or_else(|| Self::wrong(self.spec, k, v, Ty::Any))
    }

    /// A pair of counts, `(low, high)`.
    pub fn count_range(&self, k: &'static str) -> Result<(u64, u64), Refusal> {
        let v = self.get(k)?;
        match v {
            Meta::List(l) | Meta::Tuple(l) if l.len() == 2 => {
                match (count_of(&l[0]), count_of(&l[1])) {
                    (Some(lo), Some(hi)) => Ok((lo, hi)),
                    _ => Err(Self::wrong(self.spec, k, v, Ty::Any)),
                }
            }
            _ => Err(Self::wrong(self.spec, k, v, Ty::Any)),
        }
    }

    /// Six numbers.
    pub fn six(&self, k: &'static str) -> Result<[f64; 6], Refusal> {
        let v = self.get(k)?;
        numbers_of(v)
            .and_then(|x| <[f64; 6]>::try_from(x).ok())
            .ok_or_else(|| Self::wrong(self.spec, k, v, Ty::Any))
    }

    /// A pair of numbers, `(low, high)`.
    pub fn range(&self, k: &'static str) -> Result<(f64, f64), Refusal> {
        let v = self.get(k)?;
        match numbers_of(v).as_deref() {
            Some(&[lo, hi]) => Ok((lo, hi)),
            _ => Err(Self::wrong(self.spec, k, v, Ty::Any)),
        }
    }

    /// A list of texts, or `None`.
    pub fn maybe_texts(&self, k: &'static str) -> Result<Option<Vec<&'a str>>, Refusal> {
        match self.get(k)? {
            Meta::None => Ok(None),
            _ => self.texts(k).map(Some),
        }
    }

    /// Refuses a given option no read asked for.
    pub fn finish(self) -> Result<(), Refusal> {
        let read = self.read.into_inner();
        let names = self
            .given
            .iter()
            .map(|(k, _)| k.as_str())
            .chain(self.res.iter().map(|(k, _)| k.as_str()));
        match names.into_iter().find(|k| !read.contains(k)) {
            Some(k) => Err(self.spec.option(k, "was given and not read".into())),
            None => Ok(()),
        }
    }
}

#[cfg(test)]
#[path = "args_tests.rs"]
mod tests;
