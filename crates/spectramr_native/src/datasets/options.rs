//! A dataset's options as its index records them, read by name over `sample::args::Args`: the
//! source's `Spec` makes `Args` refuse an unknown, repeated, mistyped or missing required option
//! when it binds and an unread one at `finish`, so an option is served or refused, never ignored.
//! Every read is required: a family never supplies a default. A dataset option of the wrong type
//! is a `ValueError`, as it always was here (`Args` itself raises `TypeError`).
//!
//! `Args` has no typed read for a float, a list of numbers or a `None`-able int and text; those
//! reads go through `raw`, which `Args` records as read.

use super::super::core::error::{Error, Result};
use super::super::core::refusal::{Class, Refusal};
use super::super::sample::Meta;
use super::super::sample::args::{Args, Opt, Spec, Ty};
use super::super::sample::precision::PrecisionPlan;
use std::cell::RefCell;

/// An option a family reads on every build.
pub const fn req(name: &'static str, ty: Ty) -> Opt {
    Opt::required(name, ty)
}

/// An option a family reads only when it is given.
pub const fn opt(name: &'static str, ty: Ty) -> Opt {
    Opt {
        name,
        ty,
        required: false,
    }
}

pub const MAYBE_TEXT: Ty = Ty::Maybe(&Ty::Text);
pub const MAYBE_INT: Ty = Ty::Maybe(&Ty::Int);
pub const PRECISION: Opt = req("precision", Ty::Text);
pub const COMPUTE: Opt = req("compute", MAYBE_TEXT);

pub(super) fn value(r: Refusal) -> Error {
    match r {
        Refusal::Owner {
            class: Class::Type,
            text,
        } => Error::Value(text),
        r => r.into(),
    }
}

pub struct Options<'a> {
    spec: &'static Spec,
    args: Args<'a>,
    all: &'a [(String, Meta)],
    /// Names `given` was asked about that the spec does not declare.
    refused: RefCell<Vec<&'static str>>,
}

impl<'a> Options<'a> {
    /// `all` bound to `spec`: an unknown, repeated, mistyped or absent required option raises.
    pub fn new(spec: &'static Spec, all: &'a [(String, Meta)]) -> Result<Self> {
        Ok(Options {
            spec,
            args: Args::new(spec, all).map_err(value)?,
            all,
            refused: RefCell::new(Vec::new()),
        })
    }

    /// The owner's family name.
    pub fn family(&self) -> &'static str {
        self.spec.name
    }

    fn wrong(&self, k: &str, v: &Meta, what: &str) -> Error {
        Error::Value(format!(
            "{} option {k}: {v:?} is not {what}",
            self.spec.name
        ))
    }

    /// `k`'s given value. `Args` records a name as read before it checks the value, so this read
    /// counts whatever its type; an absent or undeclared `k` raises `Args`' own refusal.
    pub(super) fn raw(&self, k: &'static str) -> Result<&'a Meta> {
        let marked = self.args.number(k);
        match self.all.iter().find(|(n, _)| n == k) {
            Some((_, v)) => Ok(v),
            None => Err(marked.err().map_or_else(
                || Error::Value(format!("{} option {k} is not given", self.spec.name)),
                value,
            )),
        }
    }

    pub fn text(&self, k: &'static str) -> Result<&'a str> {
        self.args.text(k).map_err(value)
    }

    pub fn flag(&self, k: &'static str) -> Result<bool> {
        self.args.flag(k).map_err(value)
    }

    pub fn int(&self, k: &'static str) -> Result<i64> {
        self.args.int(k).map_err(value)
    }

    /// A list of texts.
    pub fn texts(&self, k: &'static str) -> Result<Vec<String>> {
        let v = self.raw(k)?;
        let Meta::List(items) = v else {
            return Err(self.wrong(k, v, "a list of texts"));
        };
        items
            .iter()
            .map(|m| match m {
                Meta::Str(s) => Ok(s.clone()),
                _ => Err(self.wrong(k, v, "a list of texts")),
            })
            .collect()
    }

    /// Text, or `None` when the option is given as `None`.
    pub fn maybe_text(&self, k: &'static str) -> Result<Option<&'a str>> {
        match self.raw(k)? {
            Meta::Str(s) => Ok(Some(s)),
            Meta::None => Ok(None),
            v => Err(self.wrong(k, v, "text or None")),
        }
    }

    /// Whether option `k` is given: only for an option the index records when its step is on, so
    /// indexes built before the option existed keep their bytes. It does not count as a read.
    pub fn given(&self, k: &'static str) -> bool {
        if self.spec.options.iter().all(|o| o.name != k) {
            self.refused.borrow_mut().push(k);
            return false;
        }
        self.all.iter().any(|(n, _)| n == k)
    }

    /// Whether option `k`, which a head stage reads and validates, is given; counts as a read
    /// whatever its value, so the stage is the one place that checks it.
    pub fn head_owned(&self, k: &'static str) -> Result<bool> {
        if !self.given(k) {
            return Ok(false);
        }
        self.raw(k).map(|_| true)
    }

    /// An integer, or `None` when the option is given as `None`.
    pub fn maybe_int(&self, k: &'static str) -> Result<Option<i64>> {
        match self.raw(k)? {
            Meta::Int(i) => Ok(Some(*i)),
            Meta::None => Ok(None),
            v => Err(self.wrong(k, v, "an int or None")),
        }
    }

    /// A list of integers.
    pub fn ints(&self, k: &'static str) -> Result<Vec<i64>> {
        let v = self.raw(k)?;
        let Meta::List(items) = v else {
            return Err(self.wrong(k, v, "a list of ints"));
        };
        items
            .iter()
            .map(|m| match m {
                Meta::Int(i) => Ok(*i),
                _ => Err(self.wrong(k, v, "a list of ints")),
            })
            .collect()
    }

    /// A Python float; an int is refused, so the recorded value is the one computed with.
    pub fn float(&self, k: &'static str) -> Result<f64> {
        match self.raw(k)? {
            Meta::Float(x) => Ok(*x),
            v => Err(self.wrong(k, v, "a float")),
        }
    }

    /// A list of ints (`float = false`) or of Python floats, each as f64.
    pub fn numbers(&self, k: &'static str, float: bool) -> Result<Vec<f64>> {
        let each = |m: &Meta| match (m, float) {
            (Meta::Int(i), false) => Ok(*i as f64),
            (Meta::Float(x), true) => Ok(*x),
            (v, _) => Err(self.wrong(k, v, if float { "a float" } else { "an int" })),
        };
        match self.raw(k)? {
            Meta::List(l) => l.iter().map(each).collect(),
            v => Err(self.wrong(k, v, "a list")),
        }
    }

    /// `precision` (a mode) and `compute` (a torch dtype name, or `None`).
    pub fn precision(&self) -> Result<PrecisionPlan> {
        PrecisionPlan::named(self.text("precision")?, self.maybe_text("compute")?)
    }

    /// Raises on a name `given` asked about that the spec lacks, then on any option no read asked
    /// for.
    pub fn finish(self) -> Result<()> {
        if let Some(k) = self.refused.into_inner().first() {
            return Err(Error::Value(format!(
                "{} asked for option {k}, which it does not declare",
                self.spec.name
            )));
        }
        self.args.finish().map_err(value)
    }
}
