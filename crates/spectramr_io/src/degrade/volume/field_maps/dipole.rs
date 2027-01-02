//! D17 `susceptibility` on a volume (`volume/fields_b0.py`): `f = ifftn(fftn(chi) D)`, `D = 1/3 -
//! k_b0^2 / |k|^2` along `geometry.b0_axis`, scaled to unit peak, and the factor
//! `exp(2 pi i theta f) exp(-8 theta max_dropout f^2)` of [`super::phase`]. Draw `randn`, one normal
//! per coarse node `max(2, n // 16 + 1)` per sample. The owner scales `chi` to unit peak first,
//! which the peak of `f` cancels.

use super::super::super::draws::Kind;
use super::super::super::kspace::{centred_freqs, table};
use super::super::super::op::{Args, OpSpec, Refused, Spec, spec};
use super::super::geometry::B0Axis;
use super::super::plan::VolPlan;
use super::super::{Vol, VolRun};
use super::grids::Upsampled;
use super::phase::{phase_factor, slice_ratio};
use super::{FieldPlan, peak, wrap};
use crate::core::error::Result;
use crate::core::scoped_par::for_each_run;
use crate::degrade::C32;
use crate::kernels::fft::{Conv, Dir, transform_threads};
use crate::kernels::math::powpos::exp_f32;

pub(crate) struct Susceptibility {
    pub max_dropout_pct: f64,
}

impl OpSpec for Susceptibility {
    const SPEC: Spec = spec!("susceptibility", ["max_dropout_pct"]);
    fn read(a: &Args<'_>) -> Refused<Self> {
        Ok(Self {
            max_dropout_pct: a.opt("max_dropout_pct", 0.5)?,
        })
    }
}

pub(crate) struct DipolePlan {
    pub chi: Upsampled,
    /// Squared frequencies along D, H and W in FFT order (cycles/mm, or cycles/px).
    pub k2: [Vec<f32>; 3],
    /// The axis of `k2` along B0.
    pub along: usize,
    pub phase: f32,
    pub drop: f32,
    pub slice: Option<f32>,
}

impl VolRun for Susceptibility {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        if v.theta <= 0.0 {
            return Ok(None);
        }
        let [b, _, d, h, w] = v.shape;
        let coarse = [d, h, w].map(|n| (n / 16 + 1).max(2));
        let per = coarse.iter().product();
        let mut noise = vec![0f32; b * per];
        v.ctx
            .draw("randn", Kind::Normal, b, per)?
            .fill(0, &mut noise)?;
        let spacing = v.geom.voxel_mm.unwrap_or([1.0; 3]);
        let squares = |a: usize, n: usize| -> Vec<f32> {
            let mut f = centred_freqs(n);
            f.rotate_left(n / 2);
            let scaled = f.iter().map(|k| k / spacing[a] as f32);
            scaled.map(|k| k * k).collect()
        };
        wrap(FieldPlan::Dipole(DipolePlan {
            chi: Upsampled::new(&noise, coarse, [d, h, w]),
            k2: [squares(0, d), squares(1, h), squares(2, w)],
            along: match v.geom.b0_axis {
                B0Axis::Slice => 0,
                B0Axis::Pe => 1,
                B0Axis::Ro => 2,
            },
            phase: (std::f64::consts::TAU * v.theta) as f32,
            drop: (-8.0 * v.theta * self.max_dropout_pct) as f32,
            slice: slice_ratio(v),
        }))
    }
}

impl DipolePlan {
    /// `D(k)` at FFT-order indices, zero at DC.
    fn kernel(&self, at: [usize; 3]) -> f32 {
        let q: [f32; 3] = std::array::from_fn(|a| self.k2[a][at[a]]);
        let k2 = q[0] + q[1] + q[2];
        if k2 > 0.0 {
            (1.0f64 / 3.0) as f32 - q[self.along] / k2.max(f32::MIN_POSITIVE)
        } else {
            0.0
        }
    }

    pub(super) fn factor(&self, v: &Vol) -> Result<Vec<C32>> {
        let [b, _, d, h, w] = v.shape;
        let (vol, t) = (d * h * w, v.threads);
        // The centring shifts cancel around a diagonal factor, so neither FFT is centred.
        let mut f = table(b * d * h, w, t, |line, row| {
            let mut r = vec![0f32; w];
            let at = (line / h % d, line % h);
            self.chi.row(line / (d * h), at, &mut r);
            for (o, &re) in row.iter_mut().zip(&r) {
                *o = C32::new(re, 0.0);
            }
        })?;
        let shape = [b, d, h, w];
        transform_threads(
            None,
            &mut f,
            &shape,
            &[1, 2, 3],
            Dir::Forward,
            Conv::Plain,
            t,
        )?;
        for_each_run(&mut f, w, t, |first, run| {
            for (n, row) in run.chunks_mut(w).enumerate() {
                let line = first + n;
                for (x, z) in row.iter_mut().enumerate() {
                    *z *= self.kernel([line / h % d, line % h, x]);
                }
            }
        });
        transform_threads(
            None,
            &mut f,
            &shape,
            &[1, 2, 3],
            Dir::Inverse,
            Conv::Plain,
            t,
        )?;
        let tops: Vec<f32> = f
            .chunks(vol)
            .map(|f| peak(f, t, 1e-8, |z| z.re.abs()))
            .collect();
        let db0 = |i: usize| f[i].re / tops[i / vol];
        phase_factor(
            v,
            self.slice,
            |i| self.phase * db0(i),
            |i| {
                let f = db0(i);
                exp_f32(self.drop * (f * f)).clamp(0.0, 1.0)
            },
        )
    }
}
