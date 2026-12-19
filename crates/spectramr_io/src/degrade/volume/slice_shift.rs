//! `off_resonance_slice_shift` (`catalogue/multislice_offres.py`, D63): off-resonance moves the
//! excited slice along the slice-select axis, `dz = thk df / BW_rf` (pitches `(thk / pitch) df /
//! BW_rf`), `df = theta` times the field: a seeded smooth field of peak `peak_hz field_scale`
//! (default 200 Hz) or the measured `b0_map_hz` input (the field at theta = 1, `[B, 1, D, H, W]`).
//! Multislice resamples along D (trilinear pull-back); 3-D keeps the fraction of each voxel inside
//! the shifted slab (`slab_coverage`, `thk` the slab, `D` pitches). Equivalence: float32 as the
//! owner's; bitwise given the field for 3-D, the warp's own parity for multislice.

use super::super::super::core::error::{Error, Result};
use super::super::C32;
use super::fields::{scale_by, smooth_draws, smooth_from};
use super::geometry::Mode;
use super::plan::{ShiftField, ShiftPlan, VolPlan};
use super::profile::{positive, slab_coverage};
use super::warp::warp_dz;
use super::{Vol, VolRun};

pub(super) const NAME: &str = "off_resonance_slice_shift";
const PEAK_HZ: f64 = 200.0;
pub(super) const DEFAULT_BW_RF_HZ: f64 = 1000.0;

pub(crate) struct SliceShift {
    pub bw_rf_hz: (f64, String),
    pub peak_hz: Option<(f64, String)>,
    pub field_scale: Option<(f64, String)>,
    pub gradient_max: Option<(f64, String)>,
    pub profile_field_scale: Option<(f64, String)>,
}

impl SliceShift {
    /// The checks that precede theta = 0's shortcut, as the owner orders them; returns
    /// `(bw, peak, scale)`.
    fn checked(&self, v: &Vol, b0_map: bool) -> Result<(f64, f64, f64)> {
        let bw = positive(NAME, "bw_rf_hz", self.bw_rf_hz.0, &self.bw_rf_hz.1)?;
        if b0_map && (self.peak_hz.is_some() || self.field_scale.is_some()) {
            return Err(Error::Value(format!(
                "{NAME}: b0_map_hz is a measured field in Hz; peak_hz and field_scale scale the \
                 seeded field only, so drop them or the map"
            )));
        }
        if self.field_scale.is_some() && self.profile_field_scale.is_some() {
            return Err(Error::Value(format!(
                "{NAME}: field_scale and a profile's B0 scaling were both given"
            )));
        }
        let pick = |o: &Option<(f64, String)>, d: f64, k: &str| match o {
            Some((x, s)) => positive(NAME, k, *x, s),
            None => positive(NAME, k, d, &format!("{d:?}")),
        };
        let peak = pick(&self.peak_hz, PEAK_HZ, "peak_hz")?;
        let seeded = self
            .field_scale
            .as_ref()
            .or(self.profile_field_scale.as_ref());
        let scale = pick(&seeded.cloned(), 1.0, "field_scale")?;
        if let Some((g_max, shown)) = &self.gradient_max {
            let d = v.shape[2] as f64;
            let thk = match (v.geom.mode, v.geom.voxel_mm) {
                (Mode::Volume3d, Some(vx)) => d * vx[0],
                _ => v.geom.thickness_mm(NAME)?,
            };
            let g = 1e3 * bw / (crate::degrade::chemical::GAMMA_BAR * thk * 1e-3);
            if g > positive(NAME, "gradient_max_mT_per_m", *g_max, shown)? {
                return Err(Error::Value(format!(
                    "{NAME}: slice-select gradient {g:.3} mT/m (BW_rf {bw} Hz, thickness {thk} \
                     mm) exceeds gradient_max_mT_per_m={g_max}"
                )));
            }
        }
        Ok((bw, peak, scale))
    }

    /// The field for the call: θ times the measured map, else the seeded smooth field's draws.
    fn field(&self, v: &Vol, peak: f64, scale: f64) -> Result<ShiftField> {
        let [b, _, d, h, w] = v.shape;
        let vol = d * h * w;
        if let Some(m) = v.ctx.inputs.get("b0_map_hz") {
            let want = [b, 1, d, h, w];
            let data = m.real()?;
            let ok =
                m.shape.len() == 5 && m.shape.iter().zip(want).all(|(s, t)| *s == t || *s == 1);
            if !ok {
                return Err(Error::Value(format!(
                    "{NAME}: b0_map_hz must be a real (B, 1, D, H, W) tensor that broadcasts to \
                     {want:?}, got {:?}",
                    m.shape
                )));
            }
            let st = crate::core::shape::c_strides(&m.shape);
            let at = |bi: usize, i: usize| -> f64 {
                let (k, rem) = (i / (h * w), i % (h * w));
                let idx = [bi, 0, k, rem / w, rem % w];
                let o: usize = idx
                    .iter()
                    .zip(&m.shape)
                    .zip(&st)
                    .map(|((&p, &s), &t)| if s == 1 { 0 } else { p * t })
                    .sum();
                data[o]
            };
            return Ok(ShiftField::Hz(
                (0..b)
                    .flat_map(|bi| (0..vol).map(move |i| (bi, i)))
                    .map(|(bi, i)| (v.theta as f32) * (at(bi, i) as f32))
                    .collect(),
            ));
        }
        Ok(ShiftField::Seeded {
            k: (v.theta * peak * scale) as f32,
            modes: smooth_draws(v.ctx, b)?,
        })
    }
}

impl VolRun for SliceShift {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        let (bw, peak, scale) = self.checked(v, v.ctx.inputs.get("b0_map_hz").is_some())?;
        if v.theta <= 0.0 {
            return Ok(None);
        }
        let volume = v.geom.mode == Mode::Volume3d;
        let ratio = if volume {
            v.shape[2] as f64
        } else {
            v.geom.thickness_over_pitch(NAME)?
        };
        Ok(Some(VolPlan::Shift(ShiftPlan {
            volume,
            ratio: ratio as f32,
            bw: bw as f32,
            field: self.field(v, peak, scale)?,
        })))
    }
}

/// The excited locus moves by `+thk df / BW_rf`: minus the assignment shift `-thk df / BW_rf`.
pub(crate) fn shift_of(ratio: f32, bw: f32, f: f32) -> f32 {
    -((-ratio * f) / bw)
}

pub(super) fn run_host(p: &ShiftPlan, v: &Vol, x: &[C32], out: &mut [C32]) -> Result<()> {
    let [b, _, d, h, w] = v.shape;
    let hz = match &p.field {
        ShiftField::Hz(f) => f.clone(),
        ShiftField::Seeded { k, modes } => smooth_from(modes, [b, d, h, w])
            .into_iter()
            .map(|f| k * f)
            .collect(),
    };
    let shift: Vec<f32> = hz.iter().map(|&f| shift_of(p.ratio, p.bw, f)).collect();
    if p.volume {
        let cov: Vec<f32> = (0..b * d * h * w)
            .map(|i| slab_coverage(shift[i], (i / (h * w)) % d, d))
            .collect();
        scale_by(x, &cov, v.shape, out);
        return Ok(());
    }
    warp_dz(x, &shift, v.shape, v.threads, out)
}
