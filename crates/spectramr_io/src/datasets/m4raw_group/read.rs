//! The one read path of `m4raw_group`: every member reads a file's `kspace` here and holds it as the
//! precision plan says, and every stack of held repetitions is built by [`Parts::stack`].
//!
//! - [`held`], [`read_rep`]: one repetition, a slice read given its leading slice axis back
//!   (`repetitions`, `cross`, `window`); [`held_slice`], [`private_kspace`]: one series' slice
//!   `(C, H, W)` and its private image (`contrasts`, `rep_contrasts`); [`volume`]: one whole
//!   `(S, C, H, W)` repetition (`merged`).
//! - [`read_side`], [`links`]: a repetition group's files read straight into its group stack, so
//!   the stack costs what reading the files did and no copy. Each loaded file's `kspace` (the
//!   entry's slice) is decoded into its row block of one array sized for every link of the side,
//!   when the file is C-ordered complex that the plan holds as read. Any other file is read and
//!   held as [`read_rep`] does and copied into its block by [`Parts::stack`]; a side whose files did
//!   not all load is copied once onto its loaded rows. The per-file notes and errors are
//!   `read_links`'s. [`concat`] stacks repetitions already held (`merged`, `window`).
//!
//! Peak memory: the side's stack at its link count, plus a file read apart.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::hdf5_source::Hdf5Source;
use super::super::super::core::reader::{Order, Reader};
use super::super::super::sample::precision::PrecisionPlan;
use super::super::super::sample::pyrepr;
use super::super::super::sample::{Array, Domain, Entry as Slot, Image, Kind, Meta};
use super::super::held::held_kspace;
use super::super::index::Entry;
use super::super::steps::{Linked, Missing, read, read_links, selector};
use super::repetitions::{M4Raw, skip};
use std::path::Path;

/// A loaded file's shape and dtype as held (a slice entry's with its leading 1).
#[derive(PartialEq)]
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

/// A read repetition held as complex, a slice read given its leading slice axis back.
pub fn held(a: Array<'static>, slice: Option<i64>, plan: &PrecisionPlan) -> Result<Array<'static>> {
    let a = held_kspace(a, plan)?;
    if slice.is_none() {
        return Ok(a);
    }
    let mut s = vec![1];
    s.extend_from_slice(a.shape());
    a.reshaped(&s)
}

/// Repetition `path` of `e`: its `kspace` (the entry's slice) read and held as complex.
pub fn read_rep(path: &str, e: &Entry, plan: &PrecisionPlan) -> Result<Option<Array<'static>>> {
    read(path, e.slice, "kspace").and_then(|a| a.map(|a| held(a, e.slice, plan)).transpose())
}

/// Slice `slice` of one series' `kspace`, held as complex `(coils, H, W)`.
pub fn held_slice(path: &str, slice: Option<i64>, plan: &PrecisionPlan) -> Result<Array<'static>> {
    let a = read(path, slice, "kspace")?.ok_or_else(|| Error::Key(format!("{path}: 'kspace'")))?;
    let a = held_kspace(a, plan)?;
    if a.ndim() != 3 {
        return Err(Error::Value(format!(
            "{path}: a k-space slice of shape {:?} is not (coils, H, W)",
            a.shape()
        )));
    }
    Ok(a)
}

/// A held `(coils, H, W)` slice as the private k-space image `(coils, H, W, 1)` a head combines.
pub fn private_kspace(a: Array<'static>) -> Result<Slot<'static>> {
    let mut shape = a.shape().to_vec();
    shape.push(1);
    let image = Image::new(a.reshaped(&shape)?, None, Kind::Scalar, Domain::KSpace)?;
    Ok(Slot::Image(image))
}

pub fn name(path: &str) -> String {
    Path::new(path)
        .file_name()
        .map_or(path.into(), |n| n.to_string_lossy().into())
}

/// `_as_volume(load_kspace_from_h5(path))`: the held complex `(S, C, H, W)` volume.
pub fn volume(path: &str, plan: &PrecisionPlan) -> Result<Array<'static>> {
    if !Path::new(path).exists() {
        return Err(Error::Io(format!("H5 file not found: {path}")));
    }
    let raw = read(path, None, "kspace")?.ok_or_else(|| Error::Key(format!("{path}: 'kspace'")))?;
    let (dt, shape) = (raw.dtype(), raw.shape().to_vec());
    let a = held_kspace(raw, plan)?;
    if !a.dtype().is_complex() {
        return Err(Error::Value(format!(
            "kspace of dtype {} and shape {} is neither complex nor real with a trailing \
             real/imaginary axis of 2",
            dt.name(),
            pyrepr::shape(&shape)
        )));
    }
    match a.shape().to_vec()[..] {
        [s, h, w] => a.reshaped(&[s, 1, h, w]),
        [_, _, _, _] => Ok(a),
        ref sh => Err(Error::Value(format!(
            "{}: kspace must be (S, C, H, W) or (S, H, W); got {}",
            name(path),
            pyrepr::shape(sh)
        ))),
    }
}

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

/// The side `role` with only its link `draw(n)` decoded, when nothing else of the
/// group is served: every link opens on one shape and dtype, held as stored. `None` sends the
/// caller to [`read_side`], which owns every failure, note and refusal.
pub fn read_drawn(
    e: &Entry,
    role: &str,
    plan: &PrecisionPlan,
    draw: impl FnOnce(usize) -> Result<usize>,
) -> Result<Option<Read>> {
    let paths: Vec<&String> = (e.links.iter())
        .filter_map(|(r, p)| (r == role).then_some(p))
        .collect();
    let mut srcs = Vec::with_capacity(paths.len());
    for path in &paths {
        match Hdf5Source::open(Path::new(path), &selector(e.slice, "kspace")) {
            Ok(s) => srcs.push(s),
            Err(_) => return Ok(None),
        }
    }
    let Some((h, true)) = srcs.first().map(|s| as_stored(s, e, plan)) else {
        return Ok(None);
    };
    if !srcs.iter().all(|s| as_stored(s, e, plan).0 == h) {
        return Ok(None);
    }
    let k = draw(srcs.len())?;
    let (shape, mut one) = (h.shape.clone(), Array::zeros_of(h.dtype, &h.shape)?);
    if srcs.swap_remove(k).read_into(one.bytes_mut()?).is_err() {
        return Ok(None);
    }
    let l = Linked {
        arrays: vec![h],
        positions: vec![k],
        n_links: paths.len(),
        failures: Vec::new(),
    };
    let parts = Parts {
        stack: Some((one, shape)),
        apart: Vec::new(),
    };
    Ok(Some((l, parts)))
}

/// File `src` as held, and whether its bytes are held as they are stored.
fn as_stored(src: &Hdf5Source, e: &Entry, plan: &PrecisionPlan) -> (Header, bool) {
    let (lay, dtype) = (src.layout(), src.layout().dtype);
    let mut shape = lay.shape.clone();
    if e.slice.is_some() {
        shape.insert(0, 1);
    }
    let stored = lay.order == Order::C && dtype.is_complex() && plan.target(dtype) == dtype;
    (Header { shape, dtype }, stored)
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
        let (Header { shape, dtype }, direct) = as_stored(&src, e, plan);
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
            let nb = src.layout().nbytes()?;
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

/// Repetitions held apart, `per` each as `dt`, stacked in order `(n per[0], ...)` as a group
/// stack is.
pub fn concat(held: Vec<Array<'static>>, per: &[usize], dt: DType) -> Result<Array<'static>> {
    let n = held.len();
    let parts = Parts {
        stack: None,
        apart: held.into_iter().enumerate().collect(),
    };
    parts.stack(n, per, dt)
}
