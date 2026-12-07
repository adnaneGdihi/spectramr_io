//! A dataset's options as its index records them, read by name. Every name a read asks for is
//! recorded and `finish` raises on any option no read asked for, so an option is served or
//! refused, never ignored. Every read is required: a family never supplies a default.

use super::super::core::dtype::DType;
use super::super::core::error::{Error, Result};
use super::super::sample::Meta;
use super::super::sample::precision::{Mode, PrecisionPlan};
use std::cell::RefCell;

/// One option a family reads: its name and whether `parse` requires it (a read with no default).
pub type Decl = (&'static str, bool);

pub struct Options<'a> {
    family: &'a str,
    all: &'a [(String, Meta)],
    declared: &'a [Decl],
    read: RefCell<Vec<&'static str>>,
    /// Names `given` was asked about that the family does not declare.
    refused: RefCell<Vec<&'static str>>,
}

impl<'a> Options<'a> {
    pub fn new(family: &'a str, all: &'a [(String, Meta)], declared: &'a [Decl]) -> Self {
        Options {
            family,
            all,
            declared,
            read: RefCell::new(Vec::new()),
            refused: RefCell::new(Vec::new()),
        }
    }

    fn declares(&self, k: &str) -> bool {
        self.declared.iter().any(|(n, _)| *n == k)
    }

    /// The owner's family name.
    pub fn family(&self) -> &'a str {
        self.family
    }

    fn get(&self, k: &'static str) -> Result<&'a Meta> {
        if !self.declares(k) {
            return Err(Error::Value(format!(
                "{} reads option {k}, which it does not declare",
                self.family
            )));
        }
        self.read.borrow_mut().push(k);
        let mut hits = self.all.iter().filter(|(n, _)| n == k).map(|(_, v)| v);
        match (hits.next(), hits.next()) {
            (Some(v), None) => Ok(v),
            (None, _) => Err(Error::Value(format!(
                "{} option {k} is required and was not given",
                self.family
            ))),
            (Some(_), Some(_)) => Err(Error::Value(format!(
                "{} option {k} is given twice",
                self.family
            ))),
        }
    }

    fn wrong(&self, k: &str, v: &Meta, what: &str) -> Error {
        Error::Value(format!("{} option {k}: {v:?} is not {what}", self.family))
    }

    pub fn text(&self, k: &'static str) -> Result<&'a str> {
        match self.get(k)? {
            Meta::Str(s) => Ok(s),
            v => Err(self.wrong(k, v, "text")),
        }
    }

    /// A list of texts.
    pub fn texts(&self, k: &'static str) -> Result<Vec<String>> {
        let v = self.get(k)?;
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
        match self.get(k)? {
            Meta::Str(s) => Ok(Some(s)),
            Meta::None => Ok(None),
            v => Err(self.wrong(k, v, "text or None")),
        }
    }

    /// Whether option `k` is given: only for an option the index records when its step is on, so
    /// indexes built before the option existed keep their bytes. Absent counts as read.
    pub fn given(&self, k: &'static str) -> bool {
        if !self.declares(k) {
            self.refused.borrow_mut().push(k);
            return false;
        }
        let given = self.all.iter().any(|(n, _)| n == k);
        if !given {
            self.read.borrow_mut().push(k);
        }
        given
    }

    /// An integer, or `None` when the option is given as `None`.
    pub fn maybe_int(&self, k: &'static str) -> Result<Option<i64>> {
        match self.get(k)? {
            Meta::Int(i) => Ok(Some(*i)),
            Meta::None => Ok(None),
            v => Err(self.wrong(k, v, "an int or None")),
        }
    }

    /// A list of integers.
    pub fn ints(&self, k: &'static str) -> Result<Vec<i64>> {
        let v = self.get(k)?;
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

    pub fn int(&self, k: &'static str) -> Result<i64> {
        match self.get(k)? {
            Meta::Int(i) => Ok(*i),
            v => Err(self.wrong(k, v, "an int")),
        }
    }

    /// A Python float; an int is refused, so the recorded value is the one computed with.
    pub fn float(&self, k: &'static str) -> Result<f64> {
        match self.get(k)? {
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
        match self.get(k)? {
            Meta::List(l) => l.iter().map(each).collect(),
            v => Err(self.wrong(k, v, "a list")),
        }
    }

    pub fn flag(&self, k: &'static str) -> Result<bool> {
        match self.get(k)? {
            Meta::Bool(b) => Ok(*b),
            v => Err(self.wrong(k, v, "a bool")),
        }
    }

    /// `precision` (a mode) and `compute` (a torch dtype name, or `None`).
    pub fn precision(&self) -> Result<PrecisionPlan> {
        let mode = Mode::parse(self.text("precision")?)?;
        let compute = match self.maybe_text("compute")? {
            None => None,
            Some(n) => Some(DType::from_torch_name(n).ok_or_else(|| {
                Error::Value(format!("compute dtype {n:?} is not a torch dtype"))
            })?),
        };
        PrecisionPlan::new(mode, compute)
    }

    /// Raises on any option no read asked for.
    pub fn finish(self) -> Result<()> {
        let refused = self.refused.into_inner();
        if !refused.is_empty() {
            return Err(Error::Value(format!(
                "{} asked for option(s) {refused:?} it does not declare",
                self.family
            )));
        }
        let read = self.read.into_inner();
        let unread: Vec<&str> = self
            .all
            .iter()
            .map(|(n, _)| n.as_str())
            .filter(|n| !read.contains(n))
            .collect();
        if unread.is_empty() {
            return Ok(());
        }
        Err(Error::Value(format!(
            "{} does not take the option(s) {unread:?}; it reads {read:?}",
            self.family
        )))
    }
}
