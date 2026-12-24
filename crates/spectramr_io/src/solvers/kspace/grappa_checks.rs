//! What `grappa` asks of a call: its windows, its calibration array and the measured requirements.

use super::super::check::Shape;
use super::super::meta::{ArraySpec, Look};
use super::super::params::Params;
use super::geometry::{Block, Geometry, Pattern, geometry, off_lattice};
use super::raster::Raster;
use super::{grappa_options, grappa_poly};
use crate::core::error::{Error, Result};
use std::sync::Arc;

pub(super) const CALIBRATION: ArraySpec = ArraySpec::complex(
    "calibration",
    3,
    "(C, h, w): fully sampled k-space of the same coils to fit the kernels on, of any size from the \
     window up; the mask then needs no calibration block. For TGRAPPA the temporal average of an \
     interleaved series (solvers.temporal_calibration). Rows or columns between samples that \
     are zero in every coil are refused; zeros around the samples are padding.",
)
.optional()
.per_item();

/// An error naming `method` for an even window.
pub(super) fn odd_windows(method: &str, p: &Params) -> Result<()> {
    for name in ["window_h", "window_w"] {
        if p.maybe(name)?
            .is_some_and(|v| (v as usize).is_multiple_of(2))
        {
            return Err(Error::Value(format!("{method}: {name} must be odd")));
        }
    }
    Ok(())
}

/// The calibration array's `(coils, h, w)`.
fn dims(calibration: Option<&[usize]>) -> Option<[usize; 3]> {
    match calibration {
        Some(&[_, c, h, w]) => Some([c, h, w]),
        _ => None,
    }
}

pub(super) fn refuse(s: &Shape, p: &Params) -> Result<()> {
    odd_windows("grappa", p)?;
    grappa_options::refuse(s, p)?;
    match dims(s.array(CALIBRATION.name)) {
        Some([c, ..]) if c != s.coils.coils => Err(Error::Value(format!(
            "grappa: the calibration has {c} coils, the data {}",
            s.coils.coils
        ))),
        _ => Ok(()),
    }
}

/// The window, block and patterns of one `(h, w)` mask.
pub(super) fn geometry_of(
    mask: &[f32],
    plane: (usize, usize),
    params: &Params,
) -> Result<Arc<Geometry>> {
    let given = |k| Ok::<_, Error>(params.maybe(k)?.map(|v| v as usize));
    Ok(geometry(
        mask,
        plane,
        (given("window_h")?, given("window_w")?),
    ))
}

/// Calibration windows over the unknowns of the largest kernel.
pub(super) fn equations(l: &Look) -> f64 {
    let Ok(g) = geometry_of(l.mask, l.plane, l.params) else {
        return 0.0;
    };
    let rows = Raster::new(l.mask, l.plane).is_some_and(|r| r.line_step == 1);
    let polynomial = grappa_options::polynomial(l.params).unwrap_or(false);
    let unknowns = |p: &Pattern| match polynomial {
        true => grappa_poly::unknowns(&p.taps, g.window.1, rows, l.coils),
        false => p.taps.len() * l.coils,
    };
    let most = g.patterns.iter().map(unknowns).max().unwrap_or(0);
    let block = match dims(l.array(CALIBRATION.name)) {
        Some([_, height, width]) => Block {
            height,
            width,
            ..Block::default()
        },
        None => g.block,
    };
    match most {
        0 => f64::INFINITY,
        n => block.windows(g.window) as f64 / n as f64,
    }
}

/// The share of the mask outside the calibration block that breaks its lattice.
pub(super) fn irregular(l: &Look) -> f64 {
    geometry_of(l.mask, l.plane, l.params)
        .map_or(f64::NAN, |g| off_lattice(l.mask, l.plane, g.block))
}

/// Unsampled points whose window holds no sample: they stay zero.
pub(super) fn holes(l: &Look) -> f64 {
    let Ok(g) = geometry_of(l.mask, l.plane, l.params) else {
        return 0.0;
    };
    (g.patterns.iter().filter(|p| p.taps.is_empty()))
        .map(|p| p.points.len())
        .sum::<usize>() as f64
}
