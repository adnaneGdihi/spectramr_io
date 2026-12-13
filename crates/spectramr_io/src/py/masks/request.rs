//! The binding's one reader of a trajectory request: `kind` and a parameter dict become a
//! `masks::spec::Spec`, in the dialect of the namespace the caller names. Unknown kinds and keys
//! raise; the NUFFT dialect also refuses out-of-range fields and sizes.

use super::super::plane::{Params, err};
use crate::masks::names::{Kind, Namespace, lookup, unknown};
use crate::masks::spec::{MAX_SAMPLES, Spec, TrajKind};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

fn refusal(ns: Namespace, kind: &str) -> PyErr {
    PyValueError::new_err(unknown(ns, kind))
}

/// `get_trajectory(kind, (h, w), **params)`'s request (NUFFT dialect).
pub fn nufft_spec(
    kind: &str,
    h: usize,
    w: usize,
    params: Option<&Bound<'_, PyDict>>,
) -> PyResult<Spec> {
    let mut p = Params::new(params);
    let side = h.max(w);
    let Some(Kind::Traj(k)) = lookup(Namespace::Nufft, kind) else {
        return Err(refusal(Namespace::Nufft, kind));
    };
    let spec = match k {
        TrajKind::Radial | TrajKind::GoldenAngle => {
            let spokes = p.opt::<usize>("num_spokes")?.unwrap_or(128);
            let per = p.opt::<usize>("samples_per_spoke")?.unwrap_or(side);
            let golden = if k == TrajKind::Radial {
                p.opt::<bool>("golden_angle")?.unwrap_or(false)
            } else {
                true
            };
            Spec::Radial {
                per,
                spokes,
                golden,
            }
        }
        TrajKind::Spiral => Spec::Spiral {
            arms: p.opt::<usize>("num_arms")?.unwrap_or(16),
            turns: p.opt::<f64>("num_turns")?.unwrap_or(4.0),
            per: p.opt::<usize>("samples_per_arm")?.unwrap_or(2 * side),
            golden: p.opt::<bool>("golden_angle")?.unwrap_or(false),
        },
        TrajKind::Epi => Spec::Epi {
            h,
            w,
            accel: p.opt::<usize>("acceleration")?.unwrap_or(1),
        },
        _ => return Err(refusal(Namespace::Nufft, kind)),
    };
    spec.validate().map_err(err)?;
    p.done()?;
    let n = spec.samples().map_err(err)?;
    if n == 0 || n > MAX_SAMPLES {
        return Err(PyValueError::new_err(format!(
            "{kind} trajectory of {n} samples is outside 1..={MAX_SAMPLES}"
        )));
    }
    Ok(spec)
}

/// An ordering's request and its drawn `angle_offset` (cold-diffusion dialect).
#[cfg(feature = "parity")]
pub fn ordering_spec(
    kind: &str,
    h: usize,
    w: usize,
    params: Option<&Bound<'_, PyDict>>,
) -> PyResult<(Spec, f64)> {
    let mut p = Params::new(params);
    let golden = p.opt("golden_angle")?.unwrap_or(true);
    let Some(Kind::Traj(k)) = lookup(Namespace::Ordering, kind) else {
        return Err(refusal(Namespace::Ordering, kind));
    };
    let spec = match k {
        TrajKind::Radial => {
            let spokes = p.f("num_spokes")? as usize;
            let per = p.opt::<usize>("samples_per_spoke")?.unwrap_or(h.max(w));
            Spec::Radial {
                per,
                spokes,
                golden,
            }
        }
        TrajKind::Spiral => Spec::Spiral {
            arms: p.f("num_arms")? as usize,
            turns: p.f("num_turns")?,
            per: p.f("samples_per_arm")? as usize,
            golden,
        },
        TrajKind::GoldenRadial => Spec::GoldenRadial { h, w },
        TrajKind::GoldenSpiral => Spec::GoldenSpiral {
            h,
            w,
            turns: p.f("num_turns")?,
            per: p.f("samples_per_arm")? as usize,
        },
        _ => return Err(refusal(Namespace::Ordering, kind)),
    };
    let offset = p.opt("angle_offset")?.unwrap_or(0.0);
    p.done()?;
    Ok((spec, offset))
}
