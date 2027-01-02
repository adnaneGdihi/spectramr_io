//! D11 `bias` and D18 `coil_miscal` on a volume (`volume/fields_maps.py`): a real gain per subject,
//! shared by its coils.
//!
//! - `bias`: `exp(theta max_log_b cos(x-mode) cos(y-mode) cos(z-mode))`, each mode up to one cycle
//!   per FOV. Draw `rand`, 6 uniforms per sample: `fx, fy, fz` then their phases.
//! - `coil_miscal`: `1 + theta max_relative_error mean_m cos(pi f_m . r + phi_m)` over four modes.
//!   Draw `rand`, `[4, 4]` uniforms per sample: `fx, fy, fz, phi`, four modes each.

use super::super::super::draws::Kind;
use super::super::super::fields::CoilMiscal;
use super::super::super::grid::field_axes_3d;
use super::super::super::kspace::table;
use super::super::super::level::Bias;
use super::super::plan::VolPlan;
use super::super::{Vol, VolRun};
use super::grids::Waves;
use super::{FieldPlan, wrap};
use crate::core::error::Result;
use crate::kernels::math::powpos::exp_f32;
use crate::kernels::math::sincos::sincos_f32;
use multiversion::multiversion;

const TWO_PI: f32 = std::f64::consts::TAU as f32;
const PI: f32 = std::f32::consts::PI;

pub(crate) struct BiasPlan {
    /// The cosine tables along D, H and W, `[B, n]` each.
    pub cos: [Vec<f32>; 3],
    pub a: f32,
}

pub(crate) struct MiscalPlan {
    pub waves: Waves,
    pub a: f32,
}

impl VolRun for Bias {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        if v.theta <= 0.0 {
            return Ok(None);
        }
        let [b, _, d, h, w] = v.shape;
        let u = v.ctx.draw("rand", Kind::Uniform, b, 6)?;
        let (axes, _) = field_axes_3d([d, h, w], v.geom.voxel_mm);
        let mut cos = [const { Vec::new() }; 3];
        for s in 0..b {
            let r = u.sample(s)?;
            for (a, table) in cos.iter_mut().enumerate() {
                // The draws run x, y, z.
                let (f, ph) = (r[2 - a] * 2.0 * PI, r[5 - a] * TWO_PI);
                table.extend(axes[a].iter().map(|&q| sincos_f32(f * q + ph).1));
            }
        }
        wrap(FieldPlan::Bias(BiasPlan {
            cos,
            a: (v.theta * self.max_log_b) as f32,
        }))
    }
}

impl BiasPlan {
    pub(super) fn factor(&self, v: &Vol) -> Result<Vec<f32>> {
        let [b, _, d, h, w] = v.shape;
        let [cz, cy, cx] = &self.cos;
        table(b * d * h, w, v.threads, |line, row| {
            let (s, k, j) = (line / (d * h), line / h % d, line % h);
            let (y, z) = (cy[s * h + j], cz[s * d + k]);
            for (o, &x) in row.iter_mut().zip(&cx[s * w..]) {
                *o = exp_f32(self.a * x * y * z);
            }
        })
    }
}

impl VolRun for CoilMiscal {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        if v.theta <= 0.0 {
            return Ok(None);
        }
        let [b, _, d, h, w] = v.shape;
        let u = v.ctx.draw("rand", Kind::Uniform, b, 16)?;
        let mut modes = Vec::with_capacity(4 * b);
        for s in 0..b {
            let r = u.sample(s)?;
            modes.extend((0..4).map(|m| {
                let f = |a: usize| r[4 * a + m] * 3.0;
                [f(2), f(1), f(0), r[12 + m] * TWO_PI]
            }));
        }
        let (axes, _) = field_axes_3d([d, h, w], v.geom.voxel_mm);
        wrap(FieldPlan::Miscal(MiscalPlan {
            waves: Waves::new(&axes, &modes, 4),
            a: (v.theta * self.max_relative_error) as f32,
        }))
    }
}

#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn add_cos(out: &mut [f32], [s, c]: [f64; 2], x: &[[f64; 2]]) {
    for (o, &[sx, cx]) in out.iter_mut().zip(x) {
        *o += (c * cx - s * sx) as f32;
    }
}

impl MiscalPlan {
    pub(super) fn factor(&self, v: &Vol) -> Result<Vec<f32>> {
        let [b, _, d, h, w] = v.shape;
        table(b * d * h, w, v.threads, |line, row| {
            row.fill(0.0);
            for (zy, _, x) in self.waves.rows(line / (d * h), (line / h % d, line % h)) {
                add_cos(row, zy, x);
            }
            row.iter_mut().for_each(|o| *o = 1.0 + self.a * (*o / 4.0));
        })
    }
}
