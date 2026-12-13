//! `KeptMeasurementCheck` (`data/transforms/kept_measurement.py:163`): a guard that the kept
//! measurement `measured_kspace = mask * fft2c(sensitivity_complex * x)` still holds on the
//! acquisition grid. It reads `measured_kspace`, `mask`, `sensitivity_complex`,
//! `measurement_grid`, `kspace_log_scaled` and `coil_maps_calibration`, raises the owner's
//! messages in the owner's order, and changes nothing.
//!
//! The calibration window is `espirit_acs_window(H, W, acs_size)` of the grid
//! (`infrastructure/physics/coil_sensitivity.py:604`); the acquired share is the float32 mean of
//! `window != 0`, printed as Python's `.0%`. Peak memory: one bool per mask element (`mask != 0`),
//! read over the window once.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::math::axis::centred;
use super::super::super::sample::array::Array;
use super::super::super::sample::pyrepr;
use super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::stage::{Stage, StageCtx};
use super::coils::MAPS;
use num_complex::Complex;

const Y: &str = "measured_kspace";
const GRID: &str = "measurement_grid";
const PREFIX: &str = "data.coils.keep_measurement:";

pub struct KeptMeasurementCheck;

/// `x != 0` per element, for every plane dtype.
fn nonzero(a: &Array<'_>) -> Result<Vec<bool>> {
    Ok(match a.dtype() {
        DType::F32 => a.view::<f32>()?.iter().map(|&v| v != 0.0).collect(),
        DType::F64 => a.view::<f64>()?.iter().map(|&v| v != 0.0).collect(),
        DType::U8 => a.view::<u8>()?.iter().map(|&v| v != 0).collect(),
        DType::I16 => a.view::<i16>()?.iter().map(|&v| v != 0).collect(),
        DType::U16 => a.view::<u16>()?.iter().map(|&v| v != 0).collect(),
        DType::I32 => a.view::<i32>()?.iter().map(|&v| v != 0).collect(),
        DType::I64 => a.view::<i64>()?.iter().map(|&v| v != 0).collect(),
        DType::C64 => (a.view::<Complex<f32>>()?.iter())
            .map(|z| z.re != 0.0 || z.im != 0.0)
            .collect(),
        DType::C128 => (a.view::<Complex<f64>>()?.iter())
            .map(|z| z.re != 0.0 || z.im != 0.0)
            .collect(),
        d => return Err(Error::Type(format!("{PREFIX} a {} mask", d.name()))),
    })
}

/// `bool(subject.get(name, False))` for a scalar entry.
/// A host flag's truth, Python's `bool(v)`.
pub(crate) fn meta_truthy(m: Option<&Meta>, name: &str) -> Result<bool> {
    Ok(match m {
        None | Some(Meta::None) => false,
        Some(Meta::Bool(b)) => *b,
        Some(Meta::Int(i)) => *i != 0,
        Some(Meta::Float(f)) => *f != 0.0,
        Some(Meta::Str(v)) => !v.is_empty(),
        Some(_) => return Err(Error::Type(format!("{name} is not a scalar flag"))),
    })
}

fn truthy(s: &Subject<'_>, name: &str) -> Result<bool> {
    Ok(match s.get(name) {
        None => false,
        Some(Entry::Meta(m)) => meta_truthy(Some(m), name)?,
        Some(Entry::Array { data, .. }) if data.len() == 1 => nonzero(data)?[0],
        Some(_) => return Err(Error::Type(format!("{name} is not a scalar flag"))),
    })
}

/// `tuple(int(v) for v in subject[GRID])`.
fn grid(s: &Subject<'_>) -> Result<Vec<i64>> {
    match s.get(GRID) {
        Some(Entry::Meta(m)) => meta_grid(Some(m)),
        Some(Entry::Array { data, .. }) => match data.dtype() {
            DType::I64 => Ok(data.view::<i64>()?.to_vec()),
            DType::I32 => Ok(data.view::<i32>()?.iter().map(|&v| i64::from(v)).collect()),
            d => Err(Error::Type(format!("{GRID} of dtype {}", d.name()))),
        },
        _ => meta_grid(None),
    }
}

/// `measurement_grid` held host-side.
pub(crate) fn meta_grid(m: Option<&Meta>) -> Result<Vec<i64>> {
    match m {
        Some(Meta::List(v) | Meta::Tuple(v)) => (v.iter())
            .map(|m| match m {
                Meta::Int(i) => Ok(*i),
                _ => Err(Error::Type(format!("{GRID} holds a non-integer"))),
            })
            .collect(),
        _ => Err(Error::Type(format!("{GRID} is not an integer sequence"))),
    }
}

/// `int(dict(part.split("=", 1) for part in tag.split(";"))["acs_size"])`.
pub(crate) fn calibration_acs(tag: &str) -> Result<i64> {
    let mut acs = None;
    for (i, part) in tag.split(';').enumerate() {
        let Some((k, v)) = part.split_once('=') else {
            return Err(Error::Value(format!(
                "dictionary update sequence element #{i} has length 1; 2 is required"
            )));
        };
        if k == "acs_size" {
            acs = Some(v);
        }
    }
    let v = acs.ok_or_else(|| Error::Key("acs_size".into()))?;
    v.trim().replace('_', "").parse().map_err(|_| {
        Error::Value(format!(
            "invalid literal for int() with base 10: {}",
            pyrepr::string(v)
        ))
    })
}

fn image<'s, 'a>(s: &'s Subject<'a>, name: &str) -> Result<&'s Array<'a>> {
    Ok(s.image(name)?.data())
}

impl KeptMeasurementCheck {
    fn check(&self, s: &Subject<'_>) -> Result<()> {
        let absent: Vec<&str> = [Y, "mask", MAPS]
            .into_iter()
            .filter(|k| !s.contains(k))
            .collect();
        lacks(absent, s.contains(GRID))?;
        if truthy(s, "kspace_log_scaled")? {
            return Err(log_scaled());
        }
        let (y, mask, maps) = (image(s, Y)?, image(s, "mask")?, image(s, MAPS)?);
        let g = grid(s)?;
        let depth = on_grid(
            (y.shape(), y.dtype()),
            mask.shape(),
            (maps.shape(), maps.dtype()),
            &g,
        )?;
        let tag = match s.get("coil_maps_calibration") {
            Some(Entry::Meta(m)) => calibration_tag(Some(m))?,
            _ => calibration_tag(None)?,
        };
        let acs = calibration_acs(&tag)?;
        let (h, w) = (g[0] as usize, g[1] as usize);
        if acs <= 0 {
            return Ok(()); // an empty window is acquired, as the owner's `.all()` of nothing
        }
        let (rows, cols) = (centred(h, acs as usize), centred(w, acs as usize));
        let nz = nonzero(mask)?;
        let (c, d) = (mask.shape()[0], depth);
        let mut seen = (0usize, 0usize);
        for ch in 0..c {
            for i in rows.clone() {
                for j in cols.clone() {
                    let base = ((ch * h + i) * w + j) * d;
                    seen.0 += nz[base..base + d].iter().filter(|&&v| v).count();
                    seen.1 += d;
                }
            }
        }
        if seen.0 < seen.1 {
            let sampled = f64::from(seen.0 as f32 / seen.1 as f32);
            return Err(short(acs, format!("{:.0}", sampled * 100.0)));
        }
        Ok(())
    }
}

/// The window message, `pct` being the acquired share as Python's `.0%` prints it.
pub(crate) fn short(acs: i64, pct: String) -> Error {
    Error::Value(format!(
        "{PREFIX} the maps were calibrated on a centre {acs}x{acs} window, of which the \
                 mask acquired {pct}%; maps built from unacquired k-space are not a property of \
                 this measurement. Write the store with --acs-size at most the mask's centre band \
                 and declare data.coil_maps_acs_size to match."
    ))
}

impl Stage for KeptMeasurementCheck {
    fn apply(&self, s: &mut Subject<'_>, _ctx: &mut StageCtx) -> Result<()> {
        self.check(s)
    }
}

/// The owner's first check: every keyed entry present.
pub(crate) fn lacks(absent: Vec<&str>, has_grid: bool) -> Result<()> {
    if absent.is_empty() && has_grid {
        return Ok(());
    }
    let shown = if absent.is_empty() {
        vec![GRID]
    } else {
        absent
    };
    Err(Error::Value(format!(
        "{PREFIX} the validation subject lacks {}; the dataset attaches the maps and the \
         loader mask writes y and the mask.",
        pyrepr::list(&shown)
    )))
}

pub(crate) fn log_scaled() -> Error {
    Error::Value(format!(
        "{PREFIX} the k-space was log1p-scaled, so y is not linear in the image and mask \
         * fft2c(maps * x) does not describe it."
    ))
}

pub(crate) fn calibration_tag(m: Option<&Meta>) -> Result<String> {
    match m {
        Some(Meta::Str(t)) => Ok(t.clone()),
        None => Err(Error::Key("coil_maps_calibration".into())),
        Some(_) => Err(Error::Type("coil_maps_calibration is not a string".into())),
    }
}

/// The coil and grid checks of one item's `y`, `mask` and maps; returns the depth.
pub(crate) fn on_grid(
    y: (&[usize], DType),
    mask: &[usize],
    maps: (&[usize], DType),
    g: &[i64],
) -> Result<usize> {
    let coils = if y.1.is_complex() {
        y.0[0]
    } else if !y.0[0].is_multiple_of(2) {
        return Err(Error::Value(format!(
            "{PREFIX} {Y} has {} real channels; an odd count is a combined image, not \
         interleaved coil k-space.",
            y.0[0]
        )));
    } else {
        y.0[0] / 2
    };
    if coils < 2 {
        return Err(Error::Value(format!(
            "{PREFIX} {Y} carries {coils} coil; a single-coil source has no coil maps to keep."
        )));
    }
    if maps.0[0] != coils || !maps.1.is_complex() {
        return Err(Error::Value(format!(
            "{PREFIX} maps {} (torch.{}) do not describe {coils} complex coils.",
            pyrepr::shape(maps.0),
            maps.1.name()
        )));
    }
    let gv: Vec<f64> = g.iter().map(|&v| v as f64).collect();
    let depth = y.0[y.0.len() - 1];
    for (name, t) in [(Y, y.0), ("mask", mask), (MAPS, maps.0)] {
        let sh = t;
        let on = sh.len() >= 3 && g.len() == 2 && sh[1] as i64 == g[0] && sh[2] as i64 == g[1];
        if !on || sh[sh.len() - 1] != depth {
            return Err(Error::Value(format!(
                "{PREFIX} {name} {} is off the acquisition grid {} (depth {depth}); a spatial \
             transform resized the k-space after the maps were read.",
                pyrepr::shape(t),
                pyrepr::tuple(&gv, true)
            )));
        }
    }
    Ok(depth)
}
