//! What M4Raw serves for a repetition group's estimated registration (`nex_shifts: estimate`): the
//! loaded files' identity tokens, and on a slice entry the registration window read from disk.
//!
//! - [`tokens`]: `FileId::token` of each loaded repetition's file in load order (`None` for a file
//!   that cannot be stat'ed), the key the estimate is kept under.
//! - [`read_window`]: the central slices (`kernels::repetition::register::window` of the first
//!   loaded file's slice count) of every loaded repetition, read and held as the entry's k-space is,
//!   `(N S_w, C, H, W)` complex (`C = 1` without a coil axis). A failed read skips the group with the
//!   owner's text. A group entry serves no window: the stage cuts it from the group's stack.
//!
//! Peak memory: the window, `N S_w` slices.

use super::super::core::error::{Error, Result};
use super::super::core::read_cache::FileId;
use super::super::kernels::fft::FftReal;
use super::super::kernels::math::Real;
use super::super::kernels::repetition::register::{group_shifts, window};
use super::super::sample::array::PlaneElem;
use super::super::sample::precision::PrecisionPlan;
use super::super::sample::repetition::Known;
use super::super::sample::{Array, Meta};
use super::index::Entry;
use super::kspace_h5::kspace_shape;
use super::m4raw::{held, skip};
use super::steps::{by_complex, read};
use num_complex::Complex;
use std::path::Path;

/// The entry's repetition paths linked as `role`, in link order (load positions index them).
pub fn rep_paths<'e>(e: &'e Entry, role: &str) -> Vec<&'e str> {
    e.links
        .iter()
        .filter(|(r, _)| r == role)
        .map(|(_, p)| p.as_str())
        .collect()
}

/// The paths of the loaded link positions `loaded` of `role`.
fn loaded_paths<'e>(e: &'e Entry, role: &str, loaded: &[usize]) -> Result<Vec<&'e str>> {
    let all = rep_paths(e, role);
    loaded
        .iter()
        .map(|&p| all.get(p).copied())
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| Error::Value(format!("{}: a loaded repetition has no link", e.path)))
}

/// Each loaded file's identity token in load order, `Meta::None` for one that cannot be stat'ed.
pub fn tokens(e: &Entry, role: &str, loaded: &[usize]) -> Result<Meta> {
    let paths = loaded_paths(e, role, loaded)?;
    Ok(Meta::List(
        paths
            .iter()
            .map(|p| match FileId::stat(Path::new(p)) {
                Ok(id) => Meta::Str(id.token()),
                Err(_) => Meta::None,
            })
            .collect(),
    ))
}

fn concat<T>(
    parts: Vec<Array<'static>>,
    [c, h, w]: [usize; 3],
    path: &str,
) -> Result<Array<'static>>
where
    T: Copy,
    Complex<T>: PlaneElem,
{
    let mut out: Vec<Complex<T>> = Vec::with_capacity(parts.len() * c * h * w);
    for a in &parts {
        let v = a.view::<Complex<T>>().map_err(|_| {
            Error::Type(format!(
                "[M4Raw] {path}: repetition held as {}",
                a.dtype().name()
            ))
        })?;
        if v.len() != c * h * w {
            return Err(Error::Value(format!(
                "[M4Raw] {path}: a registration slice is {:?}, not (C, H, W) = {:?}",
                a.shape(),
                [c, h, w]
            )));
        }
        out.extend_from_slice(v);
    }
    Array::owned(&[parts.len(), c, h, w], out)
}

/// The registration window of the loaded repetitions `loaded` of `role`, `(C, H, W)` one slice's.
pub fn read_window(
    e: &Entry,
    role: &str,
    loaded: &[usize],
    chw: [usize; 3],
    plan: &PrecisionPlan,
) -> Result<Array<'static>> {
    let paths = loaded_paths(e, role, loaded)?;
    let Some(shape) = paths.first().and_then(|p| kspace_shape(p)) else {
        return Err(Error::Value(format!(
            "{}: no kspace shape to register on",
            e.path
        )));
    };
    let win = window(shape[0]);
    let mut parts = Vec::with_capacity(paths.len() * win.len());
    for path in &paths {
        for sl in win.clone() {
            let got = read(path, Some(sl as i64), "kspace").map_err(|err| {
                skip(format!(
                    "[M4Raw] {path}: slice {sl} the registration reads failed: {err}"
                ))
            })?;
            let Some(a) = got else {
                return Err(skip(format!("[M4Raw] {path}: slice {sl} has no kspace")));
            };
            parts.push(held(a, Some(sl as i64), plan)?);
        }
    }
    let Some(first) = parts.first() else {
        return Err(Error::Value(format!(
            "[M4Raw] registration needs repetitions of one (S, C, H, W) volume: {} has {shape:?}",
            paths[0]
        )));
    };
    by_complex!(first.dtype(), "M4Raw k-space held as", |T| concat::<T>(
        parts, chw, paths[0]
    ))
}

/// The single route's shifts on a slice entry, estimated on the window read from disk.
pub fn window_shifts<T>(
    e: &Entry,
    role: &str,
    loaded: &[usize],
    [c, h, w]: [usize; 3],
    plan: &PrecisionPlan,
    threads: usize,
) -> Result<Vec<(f64, f64)>>
where
    T: FftReal + Real + PlaneElem,
    Complex<T>: PlaneElem,
{
    let win = read_window(e, role, loaded, [c, h, w], plan)?;
    let sw = win.shape()[0] / loaded.len();
    let z = win.view::<Complex<T>>()?;
    let volumes: Vec<Vec<Complex<T>>> = z
        .chunks((sw * c * h * w).max(1))
        .map(<[_]>::to_vec)
        .collect();
    group_shifts(&volumes, [sw, c, h, w], threads)
}

/// Whether the registering head already keeps the shifts of the files `t` (`tokens`).
pub fn known_files(k: Option<&Known>, t: &Meta) -> bool {
    let Meta::List(v) = t else { return false };
    let ids: Vec<Option<String>> = v
        .iter()
        .map(|m| match m {
            Meta::Str(s) => Some(s.clone()),
            _ => None,
        })
        .collect();
    k.is_some_and(|k| k.known(&ids))
}
