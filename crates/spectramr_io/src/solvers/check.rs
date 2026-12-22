//! A call held against its method's [`SolverMeta`] before any work.
//!
//! A hard requirement that fails raises, naming the method, the requirement and what was given. A
//! quality requirement is measured and reported with its limit; a strict call raises on it. No
//! method is ever replaced by another.

use super::meta::{Axis, Input, Quality, SolverMeta};
use super::methods::SOLVERS;
use super::params::Params;
use super::space::{Coils, Grid, Lead};
use crate::core::error::{Error, Result};
use crate::core::meta::Meta;
use crate::kernels::fft::{Conv, Dir, UnitPlan};
use num_complex::Complex;

/// The shapes of a call and which optional inputs it carries.
#[derive(Clone, Debug)]
pub struct Shape {
    pub coils: Coils,
    pub mask: Lead,
    pub maps: bool,
    /// Every other input given.
    pub inputs: Vec<Input>,
}

/// A measured quality requirement.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Measured {
    pub what: Quality,
    pub value: f64,
    pub limit: f64,
}

impl Measured {
    pub fn ok(&self) -> bool {
        self.value <= self.limit
    }
}

/// The row of `name`.
pub fn solver(name: &str) -> Result<&'static SolverMeta> {
    SOLVERS
        .iter()
        .find(|m| m.name == name)
        .copied()
        .ok_or_else(|| {
            let names: Vec<&str> = SOLVERS.iter().map(|m| m.name).collect();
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

/// The quality requirements of `m` measured on the `(planes, h, w)` mask, the worst plane of each;
/// `strict` raises on the first that fails.
pub fn quality(
    m: &SolverMeta,
    mask: &[f32],
    plane: (usize, usize),
    strict: bool,
) -> Result<Vec<Measured>> {
    let mut out = Vec::with_capacity(m.quality.len());
    for q in m.quality {
        let value = match q.what {
            Quality::Incoherence => (mask.chunks(plane.0 * plane.1))
                .map(|p| sidelobe(p, plane))
                .fold(0.0, f64::max),
        };
        let got = Measured {
            what: q.what,
            value,
            limit: q.limit,
        };
        if strict && !got.ok() {
            return Err(Error::Value(format!(
                "{} needs {} <= {}, the inputs measure {value:.4} (strict)",
                m.name,
                q.what.name(),
                q.limit
            )));
        }
        out.push(got);
    }
    Ok(out)
}

/// The largest side lobe of the mask's point-spread function over its peak: `max |F^H M|` off the
/// origin over its value there. An empty mask measures 1.
fn sidelobe(mask: &[f32], (h, w): (usize, usize)) -> f64 {
    let mut psf: Vec<Complex<f32>> = mask.iter().map(|&v| Complex::new(v, 0.0)).collect();
    let plan = UnitPlan::<f32>::new(&[h, w], &[0, 1], Dir::Inverse, Conv::Plain);
    plan.run(None, &mut psf, &mut plan.scratch());
    let size = |z: &Complex<f32>| f64::from(z.re).hypot(f64::from(z.im));
    let peak = size(&psf[0]);
    if peak == 0.0 {
        return 1.0;
    }
    psf[1..].iter().map(size).fold(0.0, f64::max) / peak
}
