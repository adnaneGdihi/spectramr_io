//! `inflow_enhancement` (`catalogue/flow.py`, D39): vessel signal times the inflow gain at
//! `v = max_velocity_cm_s theta` (default 50 cm/s). Inflowing spins start fully relaxed and see
//! `n = depth / (v TR)` pulses: `M_n = M_ss + (1 - M_ss)(E1 cos a)^n`, gain `M_n / M_ss`, depth the
//! slice centre `(k + 1/2) voxel_mm[0]` along D (1 mm unset), entry at index 0. The vessel map is
//! the owner's seeded discs (cylinders along D, [`flow::discs`], draw `rand`: eleven uniforms per
//! sample) or a rank-5 `vessel_map` input broadcast to the volume, clamped to `[0, 1]`.
//! Equivalence: the gain in float64 rounded to float32, then bitwise given the vessels.

use super::super::super::core::error::{Error, Result};
use super::super::super::core::meta::Meta;
use super::super::draws::Kind;
use super::super::flow::{discs, positive};
use super::super::{C32, Ctx};
use super::{Vol, VolRun};

pub(super) const NAME: &str = "inflow_enhancement";
const N_DRAWS: usize = 11;
pub(super) const MAX_CM_S: f64 = 50.0;
const MM_PER_MS_PER_CM_S: f64 = 0.01;

pub(super) struct InflowEnhancement {
    pub tr_ms: (f64, Option<Meta>),
    pub t1_ms: (f64, Option<Meta>),
    pub fa_deg: (f64, Option<Meta>),
    pub max_velocity_cm_s: f64,
}

/// `inflow_gain` for one depth (mm), float64.
fn gain_at(depth_mm: f64, v_cm_s: f64, tr_ms: f64, t1_ms: f64, fa_deg: f64) -> f64 {
    let e1 = (-tr_ms / t1_ms).exp();
    let ec = e1 * fa_deg.to_radians().cos();
    let m_ss = (1.0 - e1) / (1.0 - ec);
    let n = depth_mm / (v_cm_s * MM_PER_MS_PER_CM_S * tr_ms);
    (m_ss + (1.0 - m_ss) * ec.powf(n)) / m_ss
}

/// The vessel weight of `(b, c, h, w)` and its sample's depth-independent map (`D` stride 0).
fn vessel_map(ctx: &Ctx, [b, c, d, h, w]: [usize; 5]) -> Result<Option<Vec<f32>>> {
    let Some(m) = ctx.inputs.get("vessel_map") else {
        return Ok(None);
    };
    let bad = || {
        Error::Value(format!(
            "{NAME}: vessel_map of shape {:?} does not broadcast to the input {:?}",
            m.shape,
            [b, c, d, h, w]
        ))
    };
    if m.shape.len() != 5 {
        return Err(Error::Value(format!(
            "{NAME}: vessel_map must be a tensor of rank 5 like the input; got rank {}",
            m.shape.len()
        )));
    }
    let full = [b, c, d, h, w];
    if m.shape.iter().zip(full).any(|(s, f)| *s != f && *s != 1) {
        return Err(bad());
    }
    let st = crate::core::shape::c_strides(&m.shape);
    let v = m.real()?;
    let mut out = Vec::with_capacity(b * c * d * h * w);
    for bi in 0..b {
        for ci in 0..c {
            for k in 0..d {
                for j in 0..h {
                    for i in 0..w {
                        let at = [bi, ci, k, j, i];
                        let o: usize = (0..5)
                            .map(|a| if m.shape[a] == 1 { 0 } else { at[a] * st[a] })
                            .sum();
                        out.push((v[o] as f32).clamp(0.0, 1.0));
                    }
                }
            }
        }
    }
    Ok(Some(out))
}

impl VolRun for InflowEnhancement {
    fn run(&self, v: &Vol, x: &[C32], out: &mut [C32]) -> Result<()> {
        let [b, c, d, h, w] = v.shape;
        let (tr, t1, fa) = (
            positive(NAME, "tr_ms", &self.tr_ms)?,
            positive(NAME, "t1_ms", &self.t1_ms)?,
            positive(NAME, "fa_deg", &self.fa_deg)?,
        );
        if fa > 90.0 {
            return Err(Error::Value(format!(
                "{NAME}: fa_deg must be <= 90 (cos a >= 0); got {fa:?}"
            )));
        }
        if v.theta <= 0.0 {
            out.copy_from_slice(x);
            return Ok(());
        }
        let u = v.ctx.draw("rand", Kind::Uniform, b, N_DRAWS)?;
        let given = vessel_map(v.ctx, v.shape)?;
        let pitch = v.geom.voxel_mm.map_or(1.0, |m| m[0]);
        let gain: Vec<f32> = (0..d)
            .map(|k| {
                gain_at(
                    (k as f64 + 0.5) * pitch,
                    v.theta * self.max_velocity_cm_s,
                    tr,
                    t1,
                    fa,
                ) as f32
            })
            .collect();
        let plane = h * w;
        for bi in 0..b {
            let disc = if given.is_none() {
                Some(discs(&u.sample(bi)?, h, w))
            } else {
                None
            };
            for ci in 0..c {
                for (k, &gk) in gain.iter().enumerate() {
                    let base = (((bi * c + ci) * d) + k) * plane;
                    for i in 0..plane {
                        let ves = match (&given, &disc) {
                            (Some(g), _) => g[base + i],
                            (_, Some(dm)) => dm[i],
                            _ => 0.0,
                        };
                        out[base + i] = x[base + i] * (1.0 + ves * (gk - 1.0));
                    }
                }
            }
        }
        Ok(())
    }
}
