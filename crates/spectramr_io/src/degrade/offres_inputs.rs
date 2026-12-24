//! D59's readout and off-resonance map as given by the caller: the `trajectory` (`[2, N]`,
//! radians per voxel, row 0 on image axis 0), `readout_times_s` (`[N]`) and `b0_map_hz`
//! (`[B|1, 1|C, H, W]`) inputs. The checks are the torch owner's (`sequence_offres._trajectory`,
//! `_unit_field`) and run alike on the host and the device; [`counts`] reads shapes only, so the
//! device can size its workspace from it.

use super::super::core::error::{Error, Result};
use super::super::kernels::nufft::Geometry;
use super::super::masks::traj::Trajectory;
use super::inputs::{InputShapes, Inputs};
use super::offres::{OffresBlur, count, readout_times, refuse_unserved, t_ro_s};

const NAME: &str = "offres_blur_noncartesian";

/// The call's sizes. `table` is the length of one row of readout positions (a spoke, or the
/// whole given trajectory), `samples` the trajectory's length, `fields` the map's channels.
pub(crate) struct Counts {
    pub table: usize,
    pub spokes: usize,
    pub samples: usize,
    pub fields: usize,
    pub given: bool,
}

/// The checked readout of a call.
pub(crate) struct Readout {
    pub t_ro: f64,
    /// `table` readout times.
    pub times: Vec<f32>,
    /// `None`: the golden-angle radial trajectory.
    pub traj: Option<Trajectory>,
}

/// The map's channel count (1 without a map), its shape checked.
fn fields(shape: [usize; 4], inputs: &InputShapes) -> Result<usize> {
    let [b, c, h, w] = shape;
    let Some(m) = inputs.get("b0_map_hz") else {
        return Ok(1);
    };
    if m.complex == Some(true) {
        return Err(Error::Type("input \"b0_map_hz\" must be real".into()));
    }
    match m.shape[..] {
        [mb, mc, mh, mw] if (mb == 1 || mb == b) && (mc == 1 || mc == c) && (mh, mw) == (h, w) => {
            Ok(mc)
        }
        _ => Err(Error::Value(format!(
            "b0_map_hz must be (B|1, 1|C, {h}, {w}), got {:?}",
            m.shape
        ))),
    }
}

pub(crate) fn counts(o: &OffresBlur, shape: [usize; 4], inputs: &InputShapes) -> Result<Counts> {
    let [_, _, h, w] = shape;
    refuse_unserved(o)?;
    t_ro_s(&o.t_ro_ms)?;
    let n = h.max(w) as i64;
    let sps = count("samples_per_spoke", &o.samples_per_spoke)?.unwrap_or(n);
    let n_spokes = count("n_spokes", &o.n_spokes)?;
    let traj = inputs.get("trajectory");
    let times = inputs.get("readout_times_s");
    let Some(traj) = traj else {
        if times.is_some() {
            return Err(Error::Value(
                "readout_times_s accompanies a supplied trajectory".into(),
            ));
        }
        let default = (std::f64::consts::PI / 2.0 * n as f64).ceil() as i64;
        let spokes = n_spokes.unwrap_or(default);
        if sps < 2 || spokes < 1 {
            return Err(bad_counts(spokes, sps));
        }
        let (table, spokes) = (sps as usize, spokes as usize);
        return Ok(Counts {
            table,
            spokes,
            samples: table.saturating_mul(spokes),
            fields: fields(shape, inputs)?,
            given: false,
        });
    };
    let (Some(times), None) = (times, n_spokes) else {
        return Err(Error::Value(
            "a supplied trajectory needs readout_times_s (and no n_spokes)".into(),
        ));
    };
    if !matches!(o.t_ro_ms, None | Some(super::super::core::meta::Meta::None)) {
        return Err(Error::Value(
            "t_ro_ms is the span of readout_times_s for a supplied trajectory".into(),
        ));
    }
    let m = match (&traj.shape[..], &times.shape[..]) {
        (&[2, m], &[k]) if m == k => m,
        _ => {
            return Err(Error::Value(format!(
                "trajectory must be [2, N] with readout_times_s [N], got {:?}",
                traj.shape
            )));
        }
    };
    if sps < 2 || m == 0 {
        return Err(bad_counts(0, sps));
    }
    if !(m as u64).is_multiple_of(sps as u64) {
        return Err(Error::Value(format!(
            "{m} samples are not a whole number of {sps}-sample spokes"
        )));
    }
    Ok(Counts {
        table: m,
        spokes: m / sps as usize,
        samples: m,
        fields: fields(shape, inputs)?,
        given: true,
    })
}

fn bad_counts(spokes: i64, sps: i64) -> Error {
    Error::Value(format!(
        "n_spokes >= 1 and samples_per_spoke >= 2 required, got {spokes}, {sps}"
    ))
}

/// The readout of the call, with the given values checked.
pub(crate) fn readout(o: &OffresBlur, c: &Counts, inputs: &Inputs) -> Result<Readout> {
    if !c.given {
        let t_ro = t_ro_s(&o.t_ro_ms)?;
        return Ok(Readout {
            t_ro,
            times: readout_times(c.table, t_ro),
            traj: None,
        });
    }
    let values = |name: &str| -> Result<Vec<f32>> {
        let a = inputs
            .get(name)
            .ok_or_else(|| Error::Value(format!("{NAME}: input {name} is missing")))?;
        Ok(a.real()?.iter().map(|&v| v as f32).collect())
    };
    let mut kx = values("trajectory")?;
    let ky = kx.split_off(c.samples);
    Geometry::check_angles(&kx)?;
    Geometry::check_angles(&ky)?;
    let times = values("readout_times_s")?;
    if !times.iter().all(|t| t.is_finite()) {
        return Err(Error::Value("readout_times_s must be finite".into()));
    }
    let lo = times.iter().copied().fold(f32::INFINITY, f32::min);
    let hi = times.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let t_ro = f64::from(hi - lo);
    // Written so that a NaN span is refused too.
    if t_ro.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        return Err(Error::Value(
            "readout_times_s must span a positive duration".into(),
        ));
    }
    Ok(Readout {
        t_ro,
        times,
        traj: Some(Trajectory { kx, ky }),
    })
}

/// The given map scaled to unit peak per map sample and broadcast over the batch,
/// `(B, fields, H, W)`; `None` without a map (the seeded field is drawn).
pub(crate) fn unit_map(
    shape: [usize; 4],
    fields: usize,
    inputs: &Inputs,
) -> Result<Option<Vec<f32>>> {
    let [b, _, h, w] = shape;
    let Some(m) = inputs.get("b0_map_hz") else {
        return Ok(None);
    };
    let one = fields * h * w;
    let mut unit: Vec<f32> = m.real()?.iter().map(|&v| v as f32).collect();
    for sample in unit.chunks_exact_mut(one) {
        let peak = sample
            .iter()
            .fold(0f32, |p, v| if v.is_nan() { *v } else { p.max(v.abs()) });
        if peak.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
            return Err(Error::Value(format!(
                "{NAME}: b0_map_hz has no positive peak (all zero or NaN)"
            )));
        }
        sample.iter_mut().for_each(|v| *v /= peak);
    }
    if unit.len() != b * one {
        unit = unit.repeat(b);
    }
    Ok(Some(unit))
}
