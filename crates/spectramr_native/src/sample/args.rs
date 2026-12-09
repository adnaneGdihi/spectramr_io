//! The typed option reader: a `Spec` declares a component's options (name, type, whether a build
//! needs it) and `Args` binds one call's given values to it. Construction refuses an unknown
//! name, a name given twice, a value of the wrong type and a missing required option; a read
//! names the option it wants; `finish` refuses an option a build never read, so an option is
//! served or refused, never ignored. The declarations are `args_spec.rs`, the typed reads
//! `args_read.rs` and the resource channel `args_res.rs`. Pure Rust, no Python types.
//! Peak memory: the given values are borrowed, a read returns a view or one scalar.

use super::super::core::refusal::{Class, Refusal};
use super::subject::Meta;
use std::cell::RefCell;

#[path = "args_read.rs"]
mod read;
#[path = "args_res.rs"]
mod res;
#[cfg(test)]
#[path = "args_res_tests.rs"]
mod res_tests;
#[path = "args_spec.rs"]
mod spec;

pub use read::{count_of, number_of, numbers_of, rows_of, wide_of};
pub use res::Res;
pub use spec::{Opt, PerImage, Spec, Ty, unknown_option};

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

    /// The refusal of option `k`'s value, which a build found out of range.
    pub fn wrong_value(&self, k: &'static str) -> Refusal {
        let v = self.get(k).unwrap_or(&Meta::None);
        Self::wrong(self.spec, k, v, Ty::Any)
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
