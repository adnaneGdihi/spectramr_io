//! Python bindings of `masks/` (accelerator families, line sets, first-drop map). Masks are
//! C-contiguous `uint8` (1 sampled), written into the caller's array with the GIL released.
//! `draws` injects the owner's random draws (bitwise parity); without it the draw is `(seed,
//! index)` of a `rng::Stream`. An unknown family, kind or parameter raises.

use super::super::plane::{Params, err, no_overlap, refuse_unknown, threads_of};
use super::super::{c_slice, c_slice_mut};
use crate::masks::family::{Draws, Family, Geometry};
use crate::masks::line_draw::random_gap_lines;
use crate::masks::line_sets::LinePlan;
use crate::masks::names::{Kind, LineKind, Namespace, lookup, unknown};
use crate::masks::traj_family::Sweep;
use crate::masks::{self, rank};
use crate::rng::Stream;
use numpy::{
    PyReadonlyArray1, PyReadonlyArray3, PyReadwriteArray1, PyReadwriteArray2, PyReadwriteArray3,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

pub(super) fn family(name: &str, params: Option<&Bound<'_, PyDict>>) -> PyResult<Family> {
    let mut p = Params::new(params);
    let rows = |p: &mut Params| p.axis("line_axis", true).map(|a| a.unwrap_or(true));
    let Some(Kind::Geometry(geometry)) = lookup(Namespace::Family, name) else {
        return Err(PyValueError::new_err(unknown(Namespace::Family, name)));
    };
    refuse_named(geometry, params)?;
    if let Some(f) = composed(geometry, &mut p)? {
        p.done()?;
        return Ok(f);
    }
    let f = match geometry {
        Geometry::RandomCartesian => Family::RandomCartesian {
            core_fraction: p.f("core_fraction")?,
            fraction: p.f("fraction")?,
        },
        Geometry::Linear => Family::Linear {
            core_fraction: p.f("core_fraction")?,
            fraction: p.f("fraction")?,
        },
        Geometry::Nested => Family::Nested {
            core_fraction: p.f("core_fraction")?,
            fraction: p.f("fraction")?,
        },
        Geometry::UniformCartesian => Family::UniformCartesian {
            rows: rows(&mut p)?,
            center_fraction: p.f("center_fraction")?,
            fraction: p.f("fraction")?,
        },
        Geometry::VdCartesian1d => Family::VdCartesian1d {
            rows: rows(&mut p)?,
            center_fraction: p.f("center_fraction")?,
            current_center_fraction: p.f("current_center_fraction")?,
            fraction: p.f("fraction")?,
            density_power: p.f("density_power")?,
        },
        Geometry::Vd2dGaussian => Family::Vd2dGaussian {
            core_fraction: p.f("core_fraction")?,
            fraction: p.f("fraction")?,
            sigma_scaling: p.f("sigma_scaling")?,
        },
        Geometry::VariableDensity => Family::VariableDensity {
            core_fraction: p.f("core_fraction")?,
            fraction: p.f("fraction")?,
            density_power: p.f("density_power")?,
        },
        Geometry::DensityNested => Family::DensityNested {
            line_rows: p.axis("line_axis", false)?,
            core_fraction: p.f("core_fraction")?,
            fraction: p.f("fraction")?,
            density_power: p.f("density_power")?,
        },
        Geometry::Cava => Family::Cava {
            center_fraction: p.f("center_fraction")?,
            fraction: p.f("fraction")?,
        },
        Geometry::PartialFourier => Family::PartialFourier {
            rows: rows(&mut p)?,
            pf_fraction: p.f("pf_fraction")?,
            center_fraction: p.f("center_fraction")?,
        },
        Geometry::LowPass => Family::LowPass {
            fraction: p.f("fraction")?,
        },
        Geometry::Radial | Geometry::Spiral | Geometry::PoissonDisk | Geometry::MultiMask => {
            unreachable!("composed above")
        }
        Geometry::LearnedPattern => {
            let path: String = p.opt("pattern_path")?.ok_or_else(|| {
                PyValueError::new_err("learned_pattern needs pattern_path (a .npy or .npz mask)")
            })?;
            let pattern = masks::learned::Pattern::load(&path).map_err(err)?;
            Family::LearnedPattern {
                pattern: std::sync::Arc::new(pattern),
            }
        }
    };
    p.done()?;
    Ok(f)
}

/// The owner clamps `center_fraction` to `[0, 0.5]` when it builds the accelerator.
fn clamped(c: f64) -> f64 {
    if c.is_nan() { 0.0 } else { c.clamp(0.0, 0.5) }
}

/// Knobs the owners accept and never read, refused by name rather than advertised unread.
fn refuse_named(g: Geometry, params: Option<&Bound<'_, PyDict>>) -> PyResult<()> {
    let Some(d) = params else { return Ok(()) };
    let (key, why) = match g {
        Geometry::PoissonDisk => (
            "max_radius_fraction",
            "the owner stores and clamps it but no mask reads it",
        ),
        Geometry::MultiMask => (
            "line_axis",
            "multi_mask alternates both axes and cannot honour one declared direction",
        ),
        _ => return Ok(()),
    };
    let keys: &[&str] = if g == Geometry::MultiMask {
        &["line_axis", "mask_direction"]
    } else {
        &[key]
    };
    for k in keys {
        if d.contains(*k)? {
            return Err(PyValueError::new_err(format!("{k:?} is refused: {why}")));
        }
    }
    Ok(())
}

fn sweep_family(p: &mut Params<'_, '_>, sweep: Sweep) -> PyResult<Family> {
    Ok(Family::Trajectory {
        sweep,
        core_fraction: clamped(p.f("center_fraction")?),
        fraction: p.f("fraction")?,
    })
}

/// The families whose parameters need more than a field copy: the trajectory sweeps, the Poisson
/// disk and the alternating-axis multi mask.
fn composed(geometry: Geometry, p: &mut Params<'_, '_>) -> PyResult<Option<Family>> {
    Ok(Some(match geometry {
        Geometry::Radial => sweep_family(p, Sweep::Radial)?,
        Geometry::Spiral => {
            let (turns, per_arm) = (p.f("num_turns")?, p.req::<i64>("samples_per_arm")?);
            if turns <= 0.0 || per_arm < 1 {
                return Err(PyValueError::new_err(format!(
                    "num_turns and samples_per_arm must be positive, got {turns}, {per_arm}"
                )));
            }
            let s = Sweep::Spiral {
                turns,
                per_arm: per_arm as usize,
            };
            sweep_family(p, s)?
        }
        Geometry::PoissonDisk => {
            let low = p.opt::<f64>("min_density")?.unwrap_or(0.0).clamp(0.0, 1.0);
            Family::PoissonDisk {
                center_fraction: clamped(p.f("center_fraction")?),
                fraction: p.f("fraction")?,
                min_radius: p.req::<i64>("min_radius")?.max(1) as usize,
                max_density: p.f("max_density")?.min(1.0).max(low),
            }
        }
        Geometry::MultiMask => Family::MultiMask {
            rows: true,
            center_fraction: p.f("center_fraction")?,
            fraction: p.f("fraction")?,
        },
        _ => return Ok(None),
    }))
}

fn ints(d: &Bound<'_, PyDict>, k: &str) -> PyResult<Vec<i64>> {
    match d.get_item(k)? {
        Some(v) => Ok(c_slice(k, &v.extract::<PyReadonlyArray1<'_, i64>>()?)?.to_vec()),
        None => Ok(Vec::new()),
    }
}

pub(super) fn draws(d: &Bound<'_, PyDict>, keys: &[&str]) -> PyResult<Vec<Vec<i64>>> {
    refuse_unknown(d, keys, |k| {
        PyValueError::new_err(format!("unknown draw {k:?}; one of {keys:?}"))
    })?;
    keys.iter().map(|k| ints(d, k)).collect()
}

/// One `(H, W)` mask of `family`: from the injected `draws` (`ranking`, `perm`, `budget`, int64)
/// when given, else draw `index` of `Stream(seed)`. Returns the realised sampled fraction
/// (sampled bins / `H W`), the provenance of what the mask actually keeps.
#[pyfunction]
#[pyo3(signature = (family_name, params, out, draws=None, seed=0, index=0))]
fn mask_into(
    py: Python<'_>,
    family_name: &str,
    params: Option<Bound<'_, PyDict>>,
    mut out: PyReadwriteArray2<'_, u8>,
    draws: Option<Bound<'_, PyDict>>,
    seed: u64,
    index: u64,
) -> PyResult<f64> {
    let f = family(family_name, params.as_ref())?;
    let (h, w) = (out.shape()[0], out.shape()[1]);
    let given = match &draws {
        Some(d) => {
            let mut v = self::draws(d, &["ranking", "perm", "budget"])?.into_iter();
            let mut next = || v.next().unwrap_or_default();
            Some(Draws {
                ranking: next(),
                perm: next(),
                budget: next(),
            })
        }
        None => None,
    };
    let dst = c_slice_mut("out", &mut out)?;
    py.detach(|| {
        let d = match given {
            Some(d) => d,
            None => f.draw(h, w, &Stream::from_owner_seed(seed), index)?,
        };
        f.mask_into(h, w, &d, dst)?;
        let kept = dst.iter().filter(|&&v| v != 0).count();
        Ok((kept as f64) / ((h * w).max(1) as f64))
    })
    .map_err(err)
}

/// `out` `(B, H, W)`: item `b` is draw `first_index + b` of `Stream(seed)`, on scoped threads.
#[pyfunction]
#[pyo3(signature = (family_name, params, out, seed, first_index=0, threads=None))]
fn mask_batch_into(
    py: Python<'_>,
    family_name: &str,
    params: Option<Bound<'_, PyDict>>,
    mut out: PyReadwriteArray3<'_, u8>,
    seed: u64,
    first_index: u64,
    threads: Option<usize>,
) -> PyResult<()> {
    let f = family(family_name, params.as_ref())?;
    let (h, w, n) = (out.shape()[1], out.shape()[2], threads_of(threads)?);
    let dst = c_slice_mut("out", &mut out)?;
    py.detach(|| {
        masks::batch_into(
            &f,
            h,
            w,
            &Stream::from_owner_seed(seed),
            first_index,
            dst,
            n,
        )
    })
    .map_err(err)
}

type Plan = (LinePlan, i64, LineKind);

fn plan(kind: &str, n: usize, params: Option<&Bound<'_, PyDict>>) -> PyResult<Plan> {
    let mut p = Params::new(params);
    let found = lookup(Namespace::Line, kind);
    let r = p.f("acceleration")?;
    let mut gap = 0;
    let plan = match found {
        Some(Kind::Line(LineKind::Peripheral)) => {
            LinePlan::peripheral(n, p.f("center_skip_fraction")?, r)
        }
        Some(Kind::Line(LineKind::Loader)) => {
            LinePlan::loader(n, p.f("center_fraction")?, r, p.opt("density_power")?)
        }
        _ => {
            let cf = p.f("center_fraction")?;
            match found {
                Some(Kind::Line(LineKind::Cartesian)) => {
                    LinePlan::cartesian_lines(n, cf, r, p.f("decay_power")?)
                }
                Some(Kind::Line(LineKind::Equispaced)) => LinePlan::equispaced(n, cf, r),
                Some(Kind::Line(LineKind::Gaussian)) => {
                    LinePlan::gaussian(n, cf, r, p.f("std_scale")?)
                }
                Some(Kind::Line(LineKind::Random)) => {
                    gap = p.f("min_gap")? as i64;
                    LinePlan::random(n, cf, r)
                }
                Some(Kind::Line(LineKind::VariableDensity)) => {
                    LinePlan::variable_density(n, cf, r, p.f("density_power")?)
                }
                _ => return Err(PyValueError::new_err(unknown(Namespace::Line, kind))),
            }
        }
    };
    p.done()?;
    let Some(Kind::Line(which)) = found else {
        unreachable!("an unknown line kind returned above")
    };
    Ok((plan, gap, which))
}

/// A `(n,)` line mask of `kind` (`MaskGenerator` line patterns, the loader's lines). Injected
/// `draws`: `chosen` (candidate positions in the owner's draw order), `lines` (the line numbers
/// the owner drew) or, for `random`, `shuffled` and `extra` (line numbers). Returns the count.
#[pyfunction]
#[pyo3(signature = (kind, params, out, draws=None, seed=0, index=0))]
fn line_mask_into(
    py: Python<'_>,
    kind: &str,
    params: Option<Bound<'_, PyDict>>,
    mut out: PyReadwriteArray1<'_, u8>,
    draws: Option<Bound<'_, PyDict>>,
    seed: u64,
    index: u64,
) -> PyResult<usize> {
    let n = out.len();
    let (plan, gap, which) = plan(kind, n, params.as_ref())?;
    let given = match &draws {
        Some(d) => Some(self::draws(d, &["chosen", "lines", "shuffled", "extra"])?),
        None => None,
    };
    let dst = c_slice_mut("out", &mut out)?;
    py.detach(|| {
        dst.fill(0);
        let s = Stream::from_owner_seed(seed);
        match (which, given) {
            (LineKind::Random, Some(g)) => {
                plan.lines_with(&random_gap_lines(&g[2], plan.count, gap, &g[3]), dst)
            }
            (LineKind::Random, None) => plan.lines_with(
                &masks::line_draw::random_gap_draw(&plan, gap, &s, index)?,
                dst,
            ),
            (_, Some(g)) if g[0].is_empty() => plan.lines_with(&g[1], dst),
            (_, Some(g)) => plan.lines_into(&g[0], dst),
            (_, None) => plan.lines_into(&plan.draw(&s, index)?, dst),
        }?;
        // `_generate_variable_density` keeps the DC line when nothing else was sampled.
        if which == LineKind::VariableDensity && dst.iter().all(|&v| v == 0) {
            dst[n / 2] = 1;
        }
        Ok(dst.iter().filter(|&&v| v != 0).count())
    })
    .map_err(err)
}

/// `ColdDiffusionAccelerator._first_drop_map`: per bin, the first step of `masks` `(T, H, W)`
/// that drops it (`T` when none does), written into `out` `(H, W)` int16.
#[pyfunction]
fn first_drop_into(
    py: Python<'_>,
    masks: PyReadonlyArray3<'_, u8>,
    mut out: PyReadwriteArray2<'_, i16>,
) -> PyResult<()> {
    no_overlap(py, masks.as_any(), out.as_any())?;
    let (t, h, w) = (masks.shape()[0], masks.shape()[1], masks.shape()[2]);
    let src = c_slice("masks", &masks)?;
    let dst = c_slice_mut("out", &mut out)?;
    py.detach(|| rank::first_drop(src, t, h, w, dst))
        .map_err(err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("PARTIAL_FOURIER_SIDE", masks::lines::PARTIAL_FOURIER_SIDE)?;
    m.add_function(wrap_pyfunction!(mask_into, m)?)?;
    m.add_function(wrap_pyfunction!(mask_batch_into, m)?)?;
    m.add_function(wrap_pyfunction!(line_mask_into, m)?)?;
    m.add_function(wrap_pyfunction!(first_drop_into, m)?)?;
    Ok(())
}
