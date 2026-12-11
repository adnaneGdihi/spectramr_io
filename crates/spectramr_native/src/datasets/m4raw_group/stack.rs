//! A repetition group's files read straight into its group stack (`serve`), so the
//! stack costs what reading the files did and no copy. Each loaded file's `kspace` (the entry's
//! slice) is decoded into its row block of one array sized for every link of the side, when the
//! file is C-ordered complex that the precision plan holds as read. Any other file is read and held
//! as `read_rep` does and copied into its block by [`Parts::stack`]; a side whose files did not
//! all load is copied once onto its loaded rows. The per-file notes and errors are `read_links`'s.
//!
//! Peak memory: the side's stack at its link count, plus a file read apart.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::hdf5_source::Hdf5Source;
use super::super::super::core::reader::{Order, Reader};
use super::super::super::sample::precision::PrecisionPlan;
use super::super::super::sample::{Array, Meta};
use super::super::index::Entry;
use super::super::steps::{Linked, Missing, read_links, selector};
use super::repetitions::{M4Raw, read_rep, skip};
use std::path::Path;

/// A loaded file's shape and dtype as held (a slice entry's with its leading 1).
pub struct Header {
    pub shape: Vec<usize>,
    pub dtype: DType,
}

/// Where a side's loaded files are: blocks of `stack` by load position, or held apart.
pub struct Parts {
    stack: Option<(Array<'static>, Vec<usize>)>,
    apart: Vec<(usize, Array<'static>)>,
}

/// A side's files as read: their headers and where their values are.
pub type Read = (Linked<Header>, Parts);

/// The entry's derived repetition group of `role` (`repetition_group_key` of its first file).
fn group_name<'e>(e: &'e Entry, role: &str) -> Result<&'e str> {
    let name = format!("group_{role}");
    match e.derived(&name) {
        Some(Meta::Str(s)) => Ok(s),
        _ => Err(Error::Value(format!("{}: no derived {name}", e.path))),
    }
}

/// Side `role` of item `idx` read, and its context `idx=<i> <role>=<group>`; a side whose files
/// all failed skips with the owner's text.
pub fn links(idx: usize, e: &Entry, m: &M4Raw, role: &str) -> Result<(Read, String)> {
    let (l, parts) = read_side(e, role, &m.plan)?;
    let context = format!("idx={idx} {role}={}", group_name(e, role)?);
    if l.arrays.is_empty() {
        return Err(skip(format!(
            "[M4Raw] {context}: all {} repetition files failed to load. Failures: {}",
            l.n_links,
            l.failures.join("; ")
        )));
    }
    Ok(((l, parts), context))
}

/// Every `role` link of `e` read as [`read_links`] reads them, into [`Parts`].
pub fn read_side(e: &Entry, role: &str, plan: &PrecisionPlan) -> Result<Read> {
    let n_links = e.links.iter().filter(|(r, _)| r == role).count();
    let mut parts = Parts {
        stack: None,
        apart: Vec::new(),
    };
    let mut at = 0;
    let l = read_links(e, role, "kspace", Missing::Note, |path| {
        let got = parts.one(path, e, plan, (at, n_links));
        if let Ok(Some(_)) = got {
            at += 1;
        }
        got
    })?;
    Ok((l, parts))
}

impl Parts {
    /// File `path`, the `at`-th to load of `n_links`.
    fn one(
        &mut self,
        path: &str,
        e: &Entry,
        plan: &PrecisionPlan,
        (at, n_links): (usize, usize),
    ) -> Result<Option<Header>> {
        let src = match Hdf5Source::open(Path::new(path), &selector(e.slice, "kspace")) {
            Ok(s) => s,
            Err(Error::Key(_)) => return Ok(None),
            Err(x) => return Err(x),
        };
        let lay = src.layout();
        let mut shape = lay.shape.clone();
        if e.slice.is_some() {
            shape.insert(0, 1);
        }
        let dtype = lay.dtype;
        let direct = lay.order == Order::C && dtype.is_complex() && plan.target(dtype) == dtype;
        if direct && self.stack.is_none() && !shape.is_empty() {
            let mut all = shape.clone();
            all[0] *= n_links;
            self.stack = Some((Array::zeros_of(dtype, &all)?, shape.clone()));
        }
        if let Some((stack, per)) = &mut self.stack
            && direct
            && *per == shape
            && stack.dtype() == dtype
        {
            let nb = lay.nbytes()?;
            src.read_into(&mut stack.bytes_mut()?[at * nb..(at + 1) * nb])?;
            return Ok(Some(Header { shape, dtype }));
        }
        drop(src);
        let Some(a) = read_rep(path, e, plan)? else {
            return Ok(None);
        };
        let h = Header {
            shape: a.shape().to_vec(),
            dtype: a.dtype(),
        };
        self.apart.push((at, a));
        Ok(Some(h))
    }

    /// The `n` loaded files' values, one block each in load order, every file `per` held as `dt`
    /// (the caller checked the headers).
    pub fn stack(self, n: usize, per: &[usize], dt: DType) -> Result<Array<'static>> {
        let mut all = per.to_vec();
        all[0] *= n;
        let (mut stack, rows) = match self.stack {
            Some((s, _)) if s.shape()[0] == all[0] => (s, n),
            Some((s, p)) => {
                let rows = s.shape()[0] / p[0].max(1);
                (s, rows)
            }
            None => (Array::zeros_of(dt, &all)?, n),
        };
        let nb = stack.nbytes() / rows.max(1);
        let bytes = stack.bytes_mut()?;
        for (at, a) in &self.apart {
            if a.nbytes() != nb {
                return Err(Error::Value(
                    "a repetition read apart has another size".into(),
                ));
            }
            bytes[at * nb..(at + 1) * nb].copy_from_slice(a.bytes());
        }
        if rows == n {
            return Ok(stack);
        }
        let mut kept = Array::zeros_of(dt, &all)?;
        kept.bytes_mut()?.copy_from_slice(&stack.bytes()[..n * nb]);
        Ok(kept)
    }
}
