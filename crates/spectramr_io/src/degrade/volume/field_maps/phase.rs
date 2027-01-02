//! The phase axes on a volume: D10 `b0` (`volume/fields_b0.py`) and D23 `concomitant_phase`
//! (`volume/fields_maps.py`), and the factor they share with [`super::dipole`]. A complex factor
//! per subject: the phase, times the axis's dropout, times in multislice the dephasing
//! `|sinc(dphi / 2 pi)|` of a phase that changes by `dphi` across the slice thickness.
//!
//! - `b0`: `exp(i pi f) exp(-4 s |grad f|^2 / max)`, `f` the quadratic in `(x, y, z)` with
//!   coefficients `N(0, s^2)`; the gradient is in-plane in multislice, 3-D in a volume. Draw
//!   `randn`, 10 per sample (`xx, yy, zz, xy, xz, yz, x, y, z, 1`).
//! - `concomitant_phase`: `exp(2 pi i f_c tau)`, `f_c` the Maxwell field of a slice gradient: one
//!   plane for every slice and subject. No draws.

use super::super::super::draws::Kind;
use super::super::super::field_maps::B0;
use super::super::super::grid::volume_axes;
use super::super::super::kspace::{grid, table};
use super::super::super::op::{Args, OpSpec, Refused, Spec, spec};
use super::super::super::op_read::endpoint_override;
use super::super::geometry::{B0Axis, Mode};
use super::super::plan::VolPlan;
use super::super::{Vol, VolRun};
use super::grids::{Poly, phasor};
use super::{FieldPlan, peak, wrap};
use crate::core::error::{Error, Result};
use crate::degrade::C32;
use crate::kernels::math::powpos::exp_f32;
use crate::kernels::math::sincos::sincos_f32;

const PI: f32 = std::f32::consts::PI;
const TWO_PI: f32 = std::f64::consts::TAU as f32;
/// The proton's gyromagnetic ratio in rad/s/T (`maxwell_concomitant.GAMMA_BAR_PROTON_RAD_S_T`).
const GAMMA_RAD: f32 = 2.675_222_005e8_f64 as f32;

pub(crate) struct Concomitant {
    pub b0_t: (f64, String),
    pub max_gradient: f64,
    pub duration_ms: f64,
}

impl OpSpec for Concomitant {
    const SPEC: Spec = spec!(
        "concomitant_phase",
        ["b0_T", "max_gradient_mT_per_m", "duration_ms"]
    );
    fn read(a: &Args<'_>) -> Refused<Self> {
        Ok(Self {
            b0_t: a.opt_shown("b0_T", 0.3)?,
            max_gradient: a.opt("max_gradient_mT_per_m", 30.0)?,
            duration_ms: a.opt("duration_ms", 5.0)?,
        })
    }
}

/// `through_slice_factor`'s thickness over pitch; `None` where the factor is one (a volume, or a
/// single slice).
pub(super) fn slice_ratio(v: &Vol) -> Option<f32> {
    let through = v.geom.mode == Mode::Multislice2d && v.shape[2] > 1;
    through.then(|| match (v.geom.slice_thickness_mm, v.geom.voxel_mm) {
        (Some(t), Some(vx)) => (t / vx[0]) as f32,
        _ => 1.0,
    })
}

/// `|sinc(dphi / 2 pi)|`, `dphi` the phase's central difference along D (one-sided at the ends)
/// times `ratio`; `phase(k)` is the phase of slice `k`.
fn through_slice(ratio: f32, k: usize, d: usize, phase: impl Fn(usize) -> f32) -> f32 {
    let (lo, hi) = (k.saturating_sub(1), (k + 1).min(d - 1));
    let diff = phase(hi) - phase(lo);
    let diff = if hi - lo == 2 { diff / 2.0 } else { diff };
    let a = diff * ratio / TWO_PI;
    if a == 0.0 {
        return 1.0;
    }
    let p = PI * a;
    (sincos_f32(p).0 / p).abs()
}

/// The `[B, D H W]` factor `exp(i phase) keep`, with the through-slice factor when `slice`.
pub(super) fn phase_factor(
    v: &Vol,
    slice: Option<f32>,
    phase: impl Fn(usize) -> f32 + Sync,
    keep: impl Fn(usize) -> f32 + Sync,
) -> Result<Vec<C32>> {
    let [b, _, d, h, w] = v.shape;
    let plane = h * w;
    grid(b * d * h, w, v.threads, |line, x| {
        let i = line * w + x;
        let mut g = keep(i);
        if let Some(ratio) = slice {
            let k = line / h % d;
            let first = i - k * plane;
            g *= through_slice(ratio, k, d, |q| phase(first + q * plane));
        }
        phasor(phase(i), g)
    })
}

pub(crate) struct B0Plan {
    pub poly: Poly,
    /// `-4 strength`.
    pub k: f32,
    pub slice: Option<f32>,
    /// The gradient counts the slice axis (a volume).
    pub through: bool,
}

impl VolRun for B0 {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        let over = ("strength", self.strength);
        let (given, max) = endpoint_override("b0", over, ("max_strength", self.max_strength), 1.0)?;
        let s = given.unwrap_or(v.theta * max);
        if s == 0.0 {
            return Ok(None);
        }
        let [b, _, d, h, w] = v.shape;
        let exps = [
            [0, 0, 2],
            [0, 2, 0],
            [2, 0, 0],
            [0, 1, 1],
            [1, 0, 1],
            [1, 1, 0],
            [0, 0, 1],
            [0, 1, 0],
            [1, 0, 0],
            [0, 0, 0],
        ];
        let mut coef = vec![0f32; 10 * b];
        let draw = v.ctx.draw("randn", Kind::Normal, b, exps.len())?;
        draw.fill(0, &mut coef)?;
        coef.iter_mut().for_each(|c| *c *= s as f32);
        wrap(FieldPlan::B0(B0Plan {
            poly: Poly {
                axes: volume_axes([d, h, w], v.geom.voxel_mm),
                terms: exps.map(|e| (e, 1.0)).to_vec(),
                comps: 1,
                coef,
            },
            k: (-4.0 * s) as f32,
            slice: slice_ratio(v),
            through: v.geom.mode == Mode::Volume3d,
        }))
    }
}

impl B0Plan {
    pub(super) fn factor(&self, v: &Vol) -> Result<Vec<C32>> {
        let [b, _, d, h, w] = v.shape;
        let (plane, vol, t) = (h * w, d * h * w, v.threads);
        let xp = self.poly.x_powers();
        let f = table(b * d * h, w, t, |line, row| {
            let at = (line / h % d, line % h);
            self.poly.row(&xp, (line / (d * h), 0), at, row);
        })?;
        // `_forward_diff_sq`: zero at each axis's far edge.
        let g = grid(b * d * h, w, t, |line, x| {
            let i = line * w + x;
            let step = |more: bool, by: usize| if more { f[i + by] - f[i] } else { 0.0 };
            let (gy, gx) = (step(line % h + 1 < h, w), step(x + 1 < w, 1));
            let gz = step(self.through && line / h % d + 1 < d, plane);
            gz * gz + gy * gy + gx * gx
        })?;
        let tops: Vec<f32> = g.chunks(vol).map(|g| peak(g, t, 1e-12, |v| v)).collect();
        phase_factor(
            v,
            self.slice,
            |i| PI * f[i],
            |i| exp_f32(self.k * (g[i] / tops[i / vol])),
        )
    }
}

/// The squared positions along H and W (m^2) and the scalars that turn `x^2 + y^2` into radians.
pub(crate) struct ConcomitantPlan {
    pub y2: Vec<f32>,
    pub x2: Vec<f32>,
    /// `Gz^2 / 4`, `2 B0`, gamma, `2 pi`, `2 pi tau`, applied in turn as the owner does.
    pub scale: [f32; 5],
}

impl VolRun for Concomitant {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        let axis = match v.geom.b0_axis {
            B0Axis::Slice => None,
            B0Axis::Pe => Some("pe"),
            B0Axis::Ro => Some("ro"),
        };
        if let Some(a) = axis {
            return Err(Error::Value(format!(
                "concomitant_phase supports b0_axis='slice' only, got '{a}': the Maxwell field \
                 model fixes B0 along the slice axis (D)"
            )));
        }
        let Some(voxel) = v.geom.voxel_mm else {
            return Err(Error::Value(format!(
                "concomitant_phase in {} needs geometry.voxel_mm: the phase depends on the \
                 physical distance from isocentre",
                v.geom.mode.name()
            )));
        };
        if v.theta <= 0.0 {
            return Ok(None);
        }
        let (b0, shown) = &self.b0_t;
        if *b0 <= 0.0 {
            return Err(Error::Value(format!(
                "field_strength_t must be > 0 T, got {shown}"
            )));
        }
        let [_, _, _, h, w] = v.shape;
        let squares = |n: usize, mm: f64| -> Vec<f32> {
            let (mid, step) = (((n - 1) as f64 / 2.0) as f32, (mm * 1e-3) as f32);
            let at = (0..n).map(|i| (i as f32 - mid) * step);
            at.map(|r| r * r).collect()
        };
        let g = v.theta * self.max_gradient * 1e-3;
        wrap(FieldPlan::Concomitant(ConcomitantPlan {
            y2: squares(h, voxel[1]),
            x2: squares(w, voxel[2]),
            scale: [
                (0.25 * (g * g)) as f32,
                (2.0 * b0) as f32,
                GAMMA_RAD,
                TWO_PI,
                (std::f64::consts::TAU * self.duration_ms * 1e-3) as f32,
            ],
        }))
    }
}

impl ConcomitantPlan {
    /// The one `[H, W]` plane of factors.
    pub(super) fn factor(&self, v: &Vol) -> Result<Vec<C32>> {
        let [_, _, _, h, w] = v.shape;
        let [g2, two_b0, gamma, two_pi, tau] = self.scale;
        grid(h, w, v.threads, |j, i| {
            let field = g2 * (self.x2[i] + self.y2[j]) / two_b0;
            phasor(tau * (gamma * field / two_pi), 1.0)
        })
    }
}
