//! The k-space half of `load_kspace_volume` (`kspace_volume_stack.py:225`): one content's
//! repetitions read whole and stacked for the NEX merge. The header voxel, ESPIRiT, SENSE and the
//! p99 stay with the owner (Python, torch).
//!
//! - Each `rep` link is read whole and held as complex (`held_kspace`, the owner's
//!   `kspace_to_held_complex`); a `(S, H, W)` file is one coil; another rank raises the owner's text.
//! - `_select_consistent_reps`: the shape most repetitions share (ties: more slices, then coils,
//!   then rows; first seen), the others dropped with the owner's warning as a note.
//! - Served as `kspace`, the kept repetitions concatenated `(N S, C, H, W)`, then `n_reps` (N).
//!   `nex_merge` is the row's head stage `RepetitionAverage(mode=phase_aligned)`, which every item
//!   passes through (`plan::heads`): each repetition phase-aligned onto the first, then the mean,
//!   inner products in float64 (allclose to the owner), into the `(S, C, H, W)` image.
//!
//! Peak memory: every repetition held, then the stack (the held copies dropped); a single
//! repetition is served as held, with no stack.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::math::Real;
use super::super::super::sample::array::PlaneElem;
use super::super::super::sample::precision::PrecisionPlan;
use super::super::super::sample::pyrepr;
use super::super::super::sample::{Array, Domain, Entry as Slot, Image, Kind, Meta, Subject};
use super::super::family::{Family, Key};
use super::super::held::held_kspace;
use super::super::index::Entry;
use super::super::item::Item;
use super::super::options::Options;
use super::super::steps::read;
use num_complex::Complex;
use std::path::Path;

fn name(path: &str) -> String {
    Path::new(path)
        .file_name()
        .map_or(path.into(), |n| n.to_string_lossy().into())
}

/// `_as_volume(load_kspace_from_h5(path))`: the held complex `(S, C, H, W)` volume.
fn volume(path: &str, plan: &PrecisionPlan) -> Result<Array<'static>> {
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

/// `_select_consistent_reps`: the kept positions and, when some are dropped, the owner's warning.
fn consistent(paths: &[&str], shapes: &[Vec<usize>]) -> (Vec<usize>, Option<String>) {
    let mut seen: Vec<(&Vec<usize>, usize)> = Vec::new();
    for s in shapes {
        match seen.iter_mut().find(|(t, _)| *t == s) {
            Some((_, n)) => *n += 1,
            None => seen.push((s, 1)),
        }
    }
    if seen.len() <= 1 {
        return ((0..shapes.len()).collect(), None);
    }
    let rank = |(s, n): &(&Vec<usize>, usize)| (*n, s[0], s[1], s[2]);
    let mut winner = &seen[0];
    for c in &seen[1..] {
        if rank(c) > rank(winner) {
            winner = c;
        }
    }
    let kept: Vec<usize> = (0..shapes.len())
        .filter(|&j| &shapes[j] == winner.0)
        .collect();
    let dropped: Vec<String> = (0..shapes.len())
        .filter(|&j| &shapes[j] != winner.0)
        .map(|j| format!("{}={}", name(paths[j]), pyrepr::shape(&shapes[j])))
        .collect();
    let note = format!(
        "Repetition group has heterogeneous coil/matrix shapes — not a valid NEX set. Averaging \
         only the {} rep(s) at (Coils, H, W)={}; dropping {} mismatched rep(s): {}. NEX \
         averaging requires identical coil geometry, so reps with a different coil count or \
         matrix size cannot be complex-averaged.",
        kept.len(),
        pyrepr::shape(winner.0),
        dropped.len(),
        dropped.join(", ")
    );
    (kept, Some(note))
}

/// The kept repetitions `(S, C, H, W)` each, concatenated in order as `(N S, C, H, W)`.
fn stacked<T: Real>(held: &[&Array<'static>], shape: &[usize]) -> Result<Array<'static>>
where
    Complex<T>: PlaneElem,
{
    let mut out = Vec::with_capacity(held.len() * shape.iter().product::<usize>());
    for a in held {
        out.extend_from_slice(a.view::<Complex<T>>()?);
    }
    Array::owned(&[held.len() * shape[0], shape[1], shape[2], shape[3]], out)
}

/// `load_kspace_volume`'s reads: the precision plan.
pub struct KspaceVolume {
    plan: PrecisionPlan,
}

impl Family for KspaceVolume {
    fn parse(o: &Options<'_>) -> Result<Self> {
        Ok(KspaceVolume {
            plan: o.precision()?,
        })
    }

    fn item(&self, _i: usize, e: &Entry, _key: &Key) -> Result<Item> {
        let paths: Vec<&str> = e
            .links
            .iter()
            .filter(|(r, _)| r == "rep")
            .map(|(_, p)| p.as_str())
            .collect();
        let held = paths
            .iter()
            .map(|p| volume(p, &self.plan))
            .collect::<Result<Vec<_>>>()?;
        let shapes: Vec<Vec<usize>> = held.iter().map(|a| a.shape().to_vec()).collect();
        let (kept_at, note) = consistent(&paths, &shapes);
        let kept: Vec<&Array<'static>> = kept_at.iter().map(|&j| &held[j]).collect();
        let Some(first) = kept.first() else {
            return Err(Error::Value(format!("{}: no repetitions", e.path)));
        };
        let (dt, shape) = (first.dtype(), first.shape().to_vec());
        if kept.iter().any(|a| a.dtype() != dt) {
            return Err(Error::Type(format!(
                "{}: repetitions held in different dtypes",
                e.path
            )));
        }
        let n = kept.len();
        // One repetition already is its own `(1 S, C, H, W)` stack.
        let y = if let [j] = kept_at[..] {
            drop(kept);
            let mut held = held;
            held.swap_remove(j).into_owned()
        } else {
            let y = match dt {
                DType::C64 => stacked::<f32>(&kept, &shape)?,
                _ => stacked::<f64>(&kept, &shape)?,
            };
            drop(kept);
            drop(held);
            y
        };
        let slots = vec![
            (
                "kspace".to_owned(),
                Slot::Image(Image::new(y, None, Kind::Scalar, Domain::KSpace)?),
            ),
            ("n_reps".to_owned(), Slot::Meta(Meta::Int(n as i64))),
        ];
        Ok(Item {
            subject: Subject::new(slots)?,
            links: Vec::new(),
            order: vec!["kspace".into(), "n_reps".into()],
            plain: vec!["n_reps".into()],
            notes: note.into_iter().collect(),
        })
    }
}
