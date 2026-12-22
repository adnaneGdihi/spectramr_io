//! A call held against its method's [`SolverMeta`] before any work.
//!
//! A hard requirement that fails raises, naming the method, the requirement and what was given. A
//! quality requirement is measured and reported with its limit; a strict call raises on it. No
//! method is ever replaced by another.

use super::meta::{Axis, Input, Limit, Look, OnFail, SolverMeta};
use super::methods::solvers;
use super::params::Params;
use super::space::{Coils, Grid, Lead};
use crate::core::error::{Error, Result};
use crate::core::meta::Meta;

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
    /// The method's own arrays and their dims.
    pub arrays: Vec<(String, Vec<usize>)>,
}

impl Shape {
    pub fn array(&self, name: &str) -> Option<&[usize]> {
        (self.arrays.iter().find(|a| a.0 == name)).map(|a| &a.1[..])
    }

    /// Samples per coil and frame of data off the grid: the last dim of `trajectory`.
    pub fn samples(&self) -> Option<usize> {
        self.array("trajectory").and_then(|d| d.last().copied())
    }

    /// Elements of one plane of the mask (or of the weights of samples off the grid).
    pub fn mask_plane(&self) -> usize {
        self.samples().unwrap_or(self.coils.grid.plane())
    }

    /// Elements of one item's data.
    pub fn data(&self) -> usize {
        self.samples().map_or(self.coils.data(), |m| {
            self.coils.coils * self.coils.grid.frames * m
        })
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
    pub fn ok(&self) -> bool {
        match self.limit {
            Limit::AtMost(v) => self.value <= v,
            Limit::AtLeast(v) => self.value >= v,
        }
    }
}

/// The row of `name`.
pub fn solver(name: &str) -> Result<&'static SolverMeta> {
    solvers().find(|m| m.name == name).ok_or_else(|| {
        let names: Vec<&str> = solvers().map(|m| m.name).collect();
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
    if let Some(i) = s.inputs.iter().find(|i| !m.takes(**i)) {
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
            Some(a) if a.rank != dims.len() || dims.contains(&0) => {
                return fail(format!("{name} must have {} dims, got {dims:?}", a.rank));
            }
            Some(_) => {}
        }
    }
    let params = Params::resolve(m.name, m.specs(), given)?;
    (m.refuse)(s, &params)?;
    Ok(params)
}

/// A mask's values are 0 and 1; weights are finite and not negative.
pub fn sampling(m: &SolverMeta, mask: &[f32], weights: Option<&[f32]>) -> Result<()> {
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
    Ok(())
}

/// The quality requirements of `m` measured on the `(planes, h, w)` mask, the worst plane of each.
/// Raises on an unmet one that says so, and with `strict` on any.
pub fn quality(
    m: &SolverMeta,
    mask: &[f32],
    (plane, coils): ((usize, usize), usize),
    params: &Params,
    strict: bool,
) -> Result<Vec<Measured>> {
    let mut out = Vec::with_capacity(m.quality.len());
    for q in m.quality {
        let values = mask.chunks(plane.0 * plane.1).map(|mask| {
            (q.measure)(&Look {
                mask,
                plane,
                coils,
                params,
            })
        });
        let (value, need) = match q.limit {
            Limit::AtMost(v) => (values.fold(f64::NEG_INFINITY, f64::max), format!("<= {v}")),
            Limit::AtLeast(v) => (values.fold(f64::INFINITY, f64::min), format!(">= {v}")),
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
