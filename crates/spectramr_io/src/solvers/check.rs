//! A call held against its method's [`SolverMeta`] before any work.
//!
//! A hard requirement that fails raises, naming the method, the requirement and what was given. A
//! quality requirement is measured and reported with its limit; a strict call raises on it. No
//! method is ever replaced by another.

use super::denoised::every_row;
use super::meta::{Axis, Input, Limit, Look, MapView, OnFail, SolverMeta, Trajectory};
use super::params::Params;
use super::space::{Coils, Grid, Lead};
use crate::core::error::{Error, Result};
use crate::core::meta::Meta;
use crate::core::scoped_par::{self, map_runs};
use std::borrow::Cow;

/// The shapes of a call and which optional inputs it carries.
#[derive(Clone, Debug)]
pub struct Shape {
    pub coils: Coils,
    /// The extents of the coupled axes; `coils.grid.frames` is their product.
    pub axes: Vec<usize>,
    pub mask: Lead,
    pub maps: bool,
    /// Every other input given.
    pub inputs: Vec<Input>,
    /// The method's own arrays and their dims, those of a per-item one behind its items, 1 or all.
    pub arrays: Vec<(String, Vec<usize>)>,
}

impl Shape {
    pub fn array(&self, name: &str) -> Option<&[usize]> {
        (self.arrays.iter().find(|a| a.0 == name)).map(|a| &a.1[..])
    }

    /// The last two dims of the method's array `name`, the plane of one that has at least two.
    pub fn plane_of(&self, name: &str) -> Option<&[usize]> {
        self.array(name).map(|d| &d[d.len() - 2..])
    }

    /// Samples per coil and frame where `m` takes data off the grid.
    pub fn samples(&self, m: &SolverMeta) -> Option<usize> {
        samples(m, self.array("trajectory"))
    }

    /// Elements of one plane of the mask (or of the weights of samples off the grid).
    pub fn mask_plane(&self, m: &SolverMeta) -> usize {
        self.samples(m).unwrap_or(self.coils.grid.plane())
    }

    /// Elements of one item's data.
    pub fn data(&self, m: &SolverMeta) -> usize {
        self.samples(m).map_or(self.coils.data(), |m| {
            self.coils.coils * self.coils.grid.frames * m
        })
    }
}

/// Whether data is off the grid is `m`'s row; its samples per coil and frame are then the last dim
/// of the trajectory.
pub fn samples(m: &SolverMeta, trajectory: Option<&[usize]>) -> Option<usize> {
    match m.trajectory {
        Trajectory::Cartesian => None,
        _ => trajectory.and_then(|d| d.last().copied()),
    }
}

/// A measured quality requirement.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Measured {
    pub name: &'static str,
    pub value: f64,
    pub limit: Limit,
}

impl Measured {
    /// Not unmet: also true where nothing was measured.
    pub fn ok(&self) -> bool {
        match self.limit {
            _ if self.value.is_nan() => true,
            Limit::AtMost(v) => self.value <= v,
            Limit::AtLeast(v) => self.value >= v,
        }
    }
}

/// The row of `name`, of a method that runs alone or of one that asks for a denoiser.
pub fn solver(name: &str) -> Result<&'static SolverMeta> {
    every_row().find(|m| m.name == name).ok_or_else(|| {
        let names: Vec<&str> = every_row().map(|m| m.name).collect();
        Error::Value(format!(
            "unknown solver {name:?}; the solvers are {names:?}"
        ))
    })
}

/// The resolved parameters of a call that meets every hard requirement of `m`.
pub fn hard(m: &SolverMeta, s: &Shape, given: &[(String, Meta)]) -> Result<Params> {
    let fail = |what: String| Err(Error::Value(format!("{}: {what}", m.name)));
    let Grid {
        items,
        frames,
        h,
        w,
    } = s.coils.grid;
    if items * frames * h * w * s.coils.coils * s.coils.sets == 0 {
        return fail(format!("an empty problem, {:?}", s.coils));
    }
    let shared = |l: Lead| [1, items].contains(&l.items) && [1, frames].contains(&l.frames);
    if !shared(s.mask) || !shared(s.coils.maps) {
        return fail(format!(
            "the mask's leading {:?} and the maps' {:?} must be 1 or the data's {items} x {frames}",
            s.mask, s.coils.maps
        ));
    }
    if m.map_sets == Axis::One && s.coils.sets != 1 {
        return fail(format!("one map set only, got {}", s.coils.sets));
    }
    for &need in m.required {
        let absent = match need {
            // One coil without maps is the plain Fourier model.
            Input::Maps => !s.maps && s.coils.coils > 1,
            i => !s.inputs.contains(&i),
        };
        if absent {
            return fail(format!(
                "requires {}; the data has {} coil(s) and the call gave maps={}, {:?}",
                need.name(),
                s.coils.coils,
                s.maps,
                s.inputs.iter().map(|i| i.name()).collect::<Vec<_>>()
            ));
        }
    }
    let maps = s.maps.then_some(Input::Maps);
    if let Some(i) = s.inputs.iter().copied().chain(maps).find(|i| !m.takes(*i)) {
        return fail(format!("does not read {}, which was given", i.name()));
    }
    if s.axes.len() != m.coupled.len() || s.axes.iter().product::<usize>() != frames {
        return fail(format!(
            "solves the axes {:?} together, got extents {:?} for {frames} planes",
            m.coupled, s.axes
        ));
    }
    if let Some(a) = (m.arrays.iter()).find(|a| a.required && s.array(a.name).is_none()) {
        return fail(format!("requires the array {}: {}", a.name, a.doc));
    }
    for (name, dims) in &s.arrays {
        match m.arrays.iter().find(|a| a.name == name) {
            None => return fail(format!("does not read the array {name}, which was given")),
            Some(a) if a.rank + usize::from(a.per_item) != dims.len() || dims.contains(&0) => {
                return fail(format!("{name} must have {} dims, got {dims:?}", a.rank));
            }
            Some(a) if a.per_item && dims[0] != 1 && dims[0] != items => {
                return fail(format!(
                    "{name} is given for {} items, the data has {items}",
                    dims[0]
                ));
            }
            Some(a) if !a.shape.is_empty() => {
                let want = a.wanted(&s.axes, (s.coils.grid.h, s.coils.grid.w));
                let got = &dims[dims.len() - a.rank..];
                let fits = |(w, g): (&Option<usize>, &usize)| w.is_none_or(|w| w == *g);
                if want.len() != got.len() || !want.iter().zip(got).all(fits) {
                    let name_of = |w: &Option<usize>| w.map_or("any".into(), |w| w.to_string());
                    let want: Vec<String> = want.iter().map(name_of).collect();
                    let per = if a.per_item { " per item" } else { "" };
                    return fail(format!(
                        "{name} must be ({}){per}, got {got:?}: {}",
                        want.join(", "),
                        a.doc
                    ));
                }
            }
            Some(_) => {}
        }
    }
    let params = Params::resolve(m.name, m.specs(), given)?;
    (m.refuse)(s, &params)?;
    Ok(params)
}

/// A mask's values are 0 and 1; weights are finite and not negative; every one of the `items` the
/// mask is given for has a sample with a weight.
pub fn sampling(m: &SolverMeta, mask: &[f32], weights: Option<&[f32]>, items: usize) -> Result<()> {
    if let Some(v) = mask.iter().find(|v| **v != 0.0 && **v != 1.0) {
        return Err(Error::Value(format!(
            "{}: the mask must hold only 0 and 1, got {v}; pass weights of the squared error as \
             weights=",
            m.name
        )));
    }
    let bad = |v: &&f32| !v.is_finite() || **v < 0.0;
    if let Some(v) = weights.and_then(|w| w.iter().find(bad)) {
        return Err(Error::Value(format!(
            "{}: weights must be finite and not negative, got {v}",
            m.name
        )));
    }
    let n = (mask.len() / items.max(1)).max(1);
    let measured = |i: usize| {
        let at = i * n..((i + 1) * n).min(mask.len());
        let w = weights.and_then(|w| w.get(at.clone()));
        (mask[at].iter().enumerate()).any(|(e, m)| *m != 0.0 && w.is_none_or(|w| w[e] > 0.0))
    };
    if let Some(i) = (0..items).find(|&i| !m.blank_items && !measured(i)) {
        return Err(Error::Value(format!(
            "{}: item {i} has no sample: its mask{} is 0 everywhere",
            m.name,
            if weights.is_some() {
                " times weights"
            } else {
                ""
            }
        )));
    }
    Ok(())
}

/// The host arrays the quality requirements are measured on.
#[derive(Clone, Copy)]
pub struct Seen<'a> {
    /// `(lead, h, w)`, and the weights alike.
    pub mask: &'a [f32],
    pub weights: Option<&'a [f32]>,
    pub lead: Lead,
    pub plane: (usize, usize),
    pub coils: usize,
    /// Every item's [`MapView`] in one, and how the items share it.
    pub maps: Option<(MapView<'a>, usize)>,
    /// The method's own arrays as in [`Shape`].
    pub arrays: &'a [(String, Vec<usize>)],
}

/// The quality requirements of `m`, the worst item of each; one that says nothing about any item
/// has the value NaN. Raises on an unmet one that says so, and with `strict` on any.
pub fn quality(m: &SolverMeta, a: &Seen, params: &Params, strict: bool) -> Result<Vec<Measured>> {
    let n = a.lead.frames * a.plane.0 * a.plane.1;
    let same = |w: &[f32]| w.len() == a.mask.len();
    if a.mask.len() != a.lead.items * n || !a.weights.is_none_or(same) {
        return Err(Error::Value(format!(
            "{}: a mask of {} elements for {:?} planes of {:?}",
            m.name,
            a.mask.len(),
            a.lead,
            a.plane
        )));
    }
    let kept: Cow<[f32]> = match a.weights.filter(|_| !m.quality.is_empty()) {
        Some(w) => (a.mask.iter().zip(w))
            .map(|(m, w)| if *w > 0.0 { *m } else { 0.0 })
            .collect(),
        None => a.mask.into(),
    };
    let threads = scoped_par::unpinned()?;
    let items = a.lead.items.max(a.maps.map_or(1, |m| m.1));
    let mut out = Vec::with_capacity(m.quality.len());
    for q in m.quality {
        let maps = a.maps.filter(|_| q.reads_maps);
        // Items that share the mask and what else the measurement reads are measured once.
        let looks = if maps.is_some() { items } else { a.lead.items };
        let one = |i: usize| {
            let at = i % a.lead.items * n;
            (q.measure)(&Look {
                mask: &kept[at..at + n],
                frames: a.lead.frames,
                plane: a.plane,
                weights: a.weights.map(|w| &w[at..at + n]),
                coils: a.coils,
                maps: maps.map(|(v, own)| {
                    let len = v.data.len() / own.max(1);
                    let data = &v.data[i % own * len..][..len];
                    MapView { data, ..v }
                }),
                arrays: a.arrays,
                params,
            })
        };
        let looks: Vec<usize> = (0..looks).collect();
        let some = |run: &[usize]| run.iter().map(|&i| one(i)).collect::<Vec<f64>>();
        let values = (map_runs(&looks, threads, some).into_iter()).flatten();
        // `f64::max` and `min` pass over a NaN.
        let (value, need) = match q.limit {
            Limit::AtMost(v) => (values.fold(f64::NAN, f64::max), format!("<= {v}")),
            Limit::AtLeast(v) => (values.fold(f64::NAN, f64::min), format!(">= {v}")),
        };
        let got = Measured {
            name: q.name,
            value,
            limit: q.limit,
        };
        if !got.ok() && (strict || q.on_fail == OnFail::Raise) {
            return Err(Error::Value(format!(
                "{} needs {} {need}, the inputs measure {value:.4}",
                m.name, q.name
            )));
        }
        out.push(got);
    }
    Ok(out)
}
