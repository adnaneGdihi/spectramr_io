//! `KeptMeasurementCheck` (`data/transforms/kept_measurement.py:163`): a guard that the kept
//! measurement `measured_kspace = mask * fft2c(sensitivity_complex * x)` still holds on the
//! acquisition grid. It reads `measured_kspace`, `mask`, `sensitivity_complex`,
//! `measurement_grid`, `kspace_log_scaled` and `coil_maps_calibration`, raises the owner's
//! messages in the owner's order, and changes nothing.
//!
//! The calibration window is `espirit_acs_window(H, W, acs_size)` of the grid
//! (`infrastructure/physics/coil_sensitivity.py:604`); the acquired share is the float32 mean of
//! `window != 0`, printed as Python's `.0%`. Cost: one pass over the window.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::sample::array::Array;
use super::super::super::sample::pyrepr;
use super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::stage::{Stage, StageCtx};
use num_complex::Complex;

const Y: &str = "measured_kspace";
const MAPS: &str = "sensitivity_complex";
const GRID: &str = "measurement_grid";
const PREFIX: &str = "data.coils.keep_measurement:";

pub struct KeptMeasurementCheck;

fn shape_repr(a: &Array<'_>) -> String {
    let v: Vec<f64> = a.shape().iter().map(|&n| n as f64).collect();
    pyrepr::tuple(&v, true)
}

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
fn truthy(s: &Subject<'_>, name: &str) -> Result<bool> {
    Ok(match s.get(name) {
        None | Some(Entry::Meta(Meta::None)) => false,
        Some(Entry::Meta(Meta::Bool(b))) => *b,
        Some(Entry::Meta(Meta::Int(i))) => *i != 0,
        Some(Entry::Meta(Meta::Float(f))) => *f != 0.0,
        Some(Entry::Meta(Meta::Str(v))) => !v.is_empty(),
        Some(Entry::Array { data, .. }) if data.len() == 1 => nonzero(data)?[0],
        Some(_) => return Err(Error::Type(format!("{name} is not a scalar flag"))),
    })
}

/// `tuple(int(v) for v in subject[GRID])`.
fn grid(s: &Subject<'_>) -> Result<Vec<i64>> {
    match s.get(GRID) {
        Some(Entry::Array { data, .. }) => match data.dtype() {
            DType::I64 => Ok(data.view::<i64>()?.to_vec()),
            DType::I32 => Ok(data.view::<i32>()?.iter().map(|&v| i64::from(v)).collect()),
            d => Err(Error::Type(format!("{GRID} of dtype {}", d.name()))),
        },
        Some(Entry::Meta(Meta::List(v) | Meta::Tuple(v))) => (v.iter())
            .map(|m| match m {
                Meta::Int(i) => Ok(*i),
                _ => Err(Error::Type(format!("{GRID} holds a non-integer"))),
            })
            .collect(),
        _ => Err(Error::Type(format!("{GRID} is not an integer sequence"))),
    }
}

/// `int(dict(part.split("=", 1) for part in tag.split(";"))["acs_size"])`.
fn calibration_acs(tag: &str) -> Result<i64> {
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
        if !absent.is_empty() || !s.contains(GRID) {
            let shown = if absent.is_empty() {
                vec![GRID]
            } else {
                absent
            };
            return Err(Error::Value(format!(
                "{PREFIX} the validation subject lacks {}; the dataset attaches the maps and the \
                 loader mask writes y and the mask.",
                pyrepr::list(&shown)
            )));
        }
        if truthy(s, "kspace_log_scaled")? {
            return Err(Error::Value(format!(
                "{PREFIX} the k-space was log1p-scaled, so y is not linear in the image and mask \
                 * fft2c(maps * x) does not describe it."
            )));
        }
        let (y, mask, maps) = (image(s, Y)?, image(s, "mask")?, image(s, MAPS)?);
        let g = grid(s)?;
        let coils = if y.dtype().is_complex() {
            y.shape()[0]
        } else if !y.shape()[0].is_multiple_of(2) {
            return Err(Error::Value(format!(
                "{PREFIX} {Y} has {} real channels; an odd count is a combined image, not \
                 interleaved coil k-space.",
                y.shape()[0]
            )));
        } else {
            y.shape()[0] / 2
        };
        if coils < 2 {
            return Err(Error::Value(format!(
                "{PREFIX} {Y} carries {coils} coil; a single-coil source has no coil maps to keep."
            )));
        }
        if maps.shape()[0] != coils || !maps.dtype().is_complex() {
            return Err(Error::Value(format!(
                "{PREFIX} maps {} (torch.{}) do not describe {coils} complex coils.",
                shape_repr(maps),
                maps.dtype().name()
            )));
        }
        let gv: Vec<f64> = g.iter().map(|&v| v as f64).collect();
        let depth = y.shape()[y.ndim() - 1];
        for (name, t) in [(Y, y), ("mask", mask), (MAPS, maps)] {
            let sh = t.shape();
            let on = sh.len() >= 3 && g.len() == 2 && sh[1] as i64 == g[0] && sh[2] as i64 == g[1];
            if !on || sh[sh.len() - 1] != depth {
                return Err(Error::Value(format!(
                    "{PREFIX} {name} {} is off the acquisition grid {} (depth {depth}); a spatial \
                     transform resized the k-space after the maps were read.",
                    shape_repr(t),
                    pyrepr::tuple(&gv, true)
                )));
            }
        }
        let tag = match s.get("coil_maps_calibration") {
            Some(Entry::Meta(Meta::Str(t))) => t.clone(),
            None => return Err(Error::Key("coil_maps_calibration".into())),
            Some(_) => return Err(Error::Type("coil_maps_calibration is not a string".into())),
        };
        let acs = calibration_acs(&tag)?;
        let (h, w) = (g[0] as usize, g[1] as usize);
        if acs <= 0 {
            return Ok(()); // an empty window is acquired, as the owner's `.all()` of nothing
        }
        let (ah, aw) = ((acs as usize).min(h), (acs as usize).min(w));
        let (h0, w0) = (h / 2 - ah / 2, w / 2 - aw / 2);
        let nz = nonzero(mask)?;
        let (c, d) = (mask.shape()[0], depth);
        let mut seen = (0usize, 0usize);
        for ch in 0..c {
            for i in h0..h0 + ah {
                for j in w0..w0 + aw {
                    let base = ((ch * h + i) * w + j) * d;
                    seen.0 += nz[base..base + d].iter().filter(|&&v| v).count();
                    seen.1 += d;
                }
            }
        }
        if seen.0 < seen.1 {
            let sampled = f64::from(seen.0 as f32 / seen.1 as f32);
            return Err(Error::Value(format!(
                "{PREFIX} the maps were calibrated on a centre {acs}x{acs} window, of which the \
                 mask acquired {:.0}%; maps built from unacquired k-space are not a property of \
                 this measurement. Write the store with --acs-size at most the mask's centre band \
                 and declare data.coil_maps_acs_size to match.",
                sampled * 100.0
            )));
        }
        Ok(())
    }
}

impl Stage for KeptMeasurementCheck {
    fn apply(&self, s: &mut Subject<'_>, _ctx: &mut StageCtx) -> Result<()> {
        self.check(s)
    }
}
