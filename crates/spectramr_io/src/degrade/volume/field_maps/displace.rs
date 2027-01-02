//! The displacement axes on a volume: D10b `b0_geometric_distortion` (`volume/fields_b0.py`), D20
//! `geometric_warp` and D21 `gradient_nonlinearity` (`volume/geometric.py`), each a smooth field
//! per subject and the pull-back `out(r) = x(r + d(r))` of `blocks/volume_warp.py` (trilinear,
//! border padded, `align_corners`; an axis of one sample does not move).
//!
//! - `b0_geometric_distortion`: `dx = dB0 / BW`, `BW = 1 / (W dwell)`, `dB0` of peak `600 s` Hz: 80 %
//!   a quadratic (`x, y, z` at 0.1, `xx, yy, zz` at 1, the products at 0.3) less its mean and at
//!   unit peak, 20 % an upsampled Gaussian grid of `max(2, n // 16)` nodes. Draw `randn`, 9
//!   coefficients then the nodes per sample. The mean is exact where the owner's is a float32 sum.
//! - `geometric_warp`: `n_modes` sin/cos waves of up to 3 half-cycles, peak displacement
//!   `theta max_amplitude_px` in-plane voxels. Draw `rand`, `[4, n_modes]` per sample: `fz, fy,
//!   fx, phi`.
//! - `gradient_nonlinearity`: an order 2..3 polynomial per component, coefficients
//!   `N(0, (256 theta max_severity)^2)`. Draw `randn`, `[3, 16]` per sample (`dz, dy, dx`).

use super::super::super::draws::Kind;
use super::super::super::geometric::B0Geometric;
use super::super::super::geowarp::{GeometricWarp, GradientNonlinearity};
use super::super::super::grid::{half_extent, volume_axes};
use super::super::super::kspace::table;
use super::super::super::op_read::{endpoint_override, retired_repr};
use super::super::plan::VolPlan;
use super::super::{Vol, VolRun};
use super::grids::{Poly, Upsampled, Waves};
use super::{FieldPlan, peak, wrap};
use crate::core::error::{Error, Result};
use crate::core::scoped_par::for_each_run;
use crate::degrade::C32;
use crate::kernels::alloc::reserve;
use crate::kernels::interp::grid_sample::{Padding, grid_sample_3d};
use crate::kernels::math::axis::linspace_f32;
use multiversion::multiversion;

const TWO_PI: f32 = std::f64::consts::TAU as f32;

/// A subject's displacement field before its peak is known.
pub(crate) enum DisplacePlan {
    /// `dx = (poly / peak g0 + noise / peak g1) / bw`.
    Readout {
        poly: Poly,
        mean: Vec<f32>,
        noise: Upsampled,
        gains: [f32; 2],
        bw: f32,
    },
    /// The waves' `(dz, dy, dx)` at peak `target` mm, over the voxel size.
    Waves {
        waves: Waves,
        target: f32,
        voxel: [f32; 3],
    },
    /// The polynomials' `(dz, dy, dx)` times `to_px`.
    Poly { poly: Poly, to_px: [f32; 3] },
}

impl VolRun for B0Geometric {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        let axis = "b0_geometric_distortion";
        if self.sequence != "spin_warp" {
            return Err(Error::Value(format!(
                "{axis} on a volume models the spin-warp shift only; got '{}'",
                self.sequence
            )));
        }
        if self.dwell_time <= 0.0 {
            return Err(Error::Value(format!(
                "dwell_time must be > 0 s; got {:?}",
                self.dwell_time
            )));
        }
        let over = ("b0_strength", self.b0_strength);
        let endpoint = ("max_b0_strength", self.max_b0_strength);
        let (given, max) = endpoint_override(axis, over, endpoint, 1.0)?;
        let s = given.unwrap_or(v.theta * max);
        if s == 0.0 {
            return Ok(None);
        }
        let [b, _, d, h, w] = v.shape;
        let terms = vec![
            ([0, 0, 1], 0.1),
            ([0, 1, 0], 0.1),
            ([1, 0, 0], 0.1),
            ([0, 0, 2], 1.0),
            ([0, 2, 0], 1.0),
            ([2, 0, 0], 1.0),
            ([0, 1, 1], 0.3),
            ([1, 0, 1], 0.3),
            ([1, 1, 0], 0.3),
        ];
        let coarse = [d, h, w].map(|n| (n / 16).max(2));
        let per = terms.len() + coarse.iter().product::<usize>();
        let z = v.ctx.draw("randn", Kind::Normal, b, per)?;
        let (mut coef, mut nodes) = (Vec::new(), Vec::new());
        for i in 0..b {
            let r = z.sample(i)?;
            coef.extend_from_slice(&r[..terms.len()]);
            nodes.extend_from_slice(&r[terms.len()..]);
        }
        let poly = Poly {
            axes: volume_axes([d, h, w], v.geom.voxel_mm),
            terms,
            comps: 1,
            coef,
        };
        let peak_hz = 600.0 * s;
        wrap(FieldPlan::Displace(DisplacePlan::Readout {
            mean: poly.means(),
            poly,
            noise: Upsampled::new(&nodes, coarse, [d, h, w]),
            gains: [(0.8 * peak_hz) as f32, (0.2 * peak_hz) as f32],
            bw: (1.0 / (w as f64 * self.dwell_time)) as f32,
        }))
    }
}

impl VolRun for GeometricWarp {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        if v.theta <= 0.0 {
            return Ok(None);
        }
        let modes = match &self.n_modes {
            Ok(n) if *n >= 1 => *n as usize,
            Ok(n) => {
                return Err(Error::Value(format!(
                    "geometric_warp: n_modes must be >= 1; got {n}"
                )));
            }
            Err(m) => {
                return Err(Error::Type(format!(
                    "geometric_warp: n_modes must be an int; got {}",
                    retired_repr(m)
                )));
            }
        };
        if self.max_amplitude_px < 0.0 {
            return Err(Error::Value(format!(
                "geometric_warp: max_amplitude_px must be >= 0; got {:?}",
                self.max_amplitude_px
            )));
        }
        let [b, _, d, h, w] = v.shape;
        let row = size_of::<[f64; 2]>() * b * (d + h + w);
        reserve(modes, row, "geometric_warp", "n_modes")?;
        let voxel = v.geom.voxel_mm.unwrap_or([1.0; 3]);
        let u = v.ctx.draw("rand", Kind::Uniform, b, 4 * modes)?;
        let mut waves = Vec::with_capacity(b * modes);
        for s in 0..b {
            let r = u.sample(s)?;
            waves.extend((0..modes).map(|m| {
                let f = |a: usize| r[a * modes + m] * 3.0;
                [f(0), f(1), f(2), r[3 * modes + m] * TWO_PI]
            }));
        }
        let axes = volume_axes([d, h, w], Some(voxel));
        wrap(FieldPlan::Displace(DisplacePlan::Waves {
            waves: Waves::new(&axes, &waves, modes),
            target: (v.theta * self.max_amplitude_px * voxel[1]) as f32,
            voxel: voxel.map(|v| v as f32),
        }))
    }
}

/// The monomials of total order 2..3 in `itertools.product` order: orders 0 and 1 are a shift and a
/// scale, not a non-linearity.
fn gnl_terms() -> Vec<super::grids::Term> {
    let all = (0..64u8).map(|i| [i / 16, i / 4 % 4, i % 4]);
    all.filter(|e| (2..=3).contains(&e.iter().sum::<u8>()))
        .map(|e| (e, 1.0))
        .collect()
}

impl VolRun for GradientNonlinearity {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        if self.severity.is_some() {
            return Err(Error::Value(
                "gradient_nonlinearity: the severity= override is 2-D only; in volume modes theta \
                 sets the coefficient scale (theta * 7e-5)"
                    .into(),
            ));
        }
        if v.theta <= 0.0 {
            return Ok(None);
        }
        let [b, _, d, h, w] = v.shape;
        let (dims, terms) = ([d, h, w], gnl_terms());
        let to_px = match v.geom.voxel_mm {
            None => dims.map(|n| (n as f64 / 2.0) as f32),
            Some(vx) => vx.map(|v| (half_extent(dims, vx) / v) as f32),
        };
        let mut coef = vec![0f32; b * 3 * terms.len()];
        let z = v.ctx.draw("randn", Kind::Normal, b, 3 * terms.len())?;
        z.fill(0, &mut coef)?;
        let scale = (v.theta * self.max_severity * 256.0) as f32;
        coef.iter_mut().for_each(|c| *c *= scale);
        wrap(FieldPlan::Displace(DisplacePlan::Poly {
            poly: Poly {
                axes: volume_axes(dims, v.geom.voxel_mm),
                terms,
                comps: 3,
                coef,
            },
            to_px,
        }))
    }
}

/// `dz = cos(y + x - z)`, `dy = cos(z - y + x)`, `dx = sin(z + y + x)`, the phase in `x`.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn add_wave(out: &mut [[f32; 3]], sum: [f64; 2], diff: [f64; 2], x: &[[f64; 2]], on: [f32; 3]) {
    for (o, &[sx, cx]) in out.iter_mut().zip(x) {
        let (a, b) = (diff[1] * cx, diff[0] * sx);
        o[0] += (a + b) as f32 * on[0];
        o[1] += (a - b) as f32 * on[1];
        o[2] += (sum[0] * cx + sum[1] * sx) as f32 * on[2];
    }
}

/// 1 for an axis that can move, 0 for one of a single sample.
pub(crate) fn moves(dims: [usize; 3]) -> [f32; 3] {
    dims.map(|n| if n > 1 { 1.0 } else { 0.0 })
}

impl DisplacePlan {
    /// The raw `(dz, dy, dx)` of sample `s`, row by row ([`DisplacePlan::Readout`]: the centred
    /// polynomial, the noise and nothing).
    fn raw(&self, s: usize, [d, h, w]: [usize; 3], threads: usize) -> Result<Vec<[f32; 3]>> {
        let on = moves([d, h, w]);
        let xp = match self {
            Self::Readout { poly, .. } | Self::Poly { poly, .. } => poly.x_powers(),
            Self::Waves { .. } => Default::default(),
        };
        table(d * h, w, threads, |line, out: &mut [[f32; 3]]| {
            let at = (line / h, line % h);
            let mut r = vec![0f32; w];
            let mut put = |slot: usize, less: f32, r: &[f32]| {
                out.iter_mut().zip(r).for_each(|(o, v)| o[slot] = v - less);
            };
            match self {
                Self::Readout {
                    poly, mean, noise, ..
                } => {
                    poly.row(&xp, (s, 0), at, &mut r);
                    put(0, mean[s], &r);
                    noise.row(s, at, &mut r);
                    put(1, 0.0, &r);
                }
                Self::Poly { poly, .. } => {
                    for comp in 0..3 {
                        poly.row(&xp, (s, comp), at, &mut r);
                        put(comp, 0.0, &r);
                    }
                }
                Self::Waves { waves, .. } => {
                    for (sum, diff, x) in waves.rows(s, at) {
                        add_wave(out, sum, diff, x, on);
                    }
                }
            }
        })
    }

    /// The raw triple to `(dz, dy, dx)` in voxels, from the sample's peaks.
    fn scaled(
        &self,
        raw: &[[f32; 3]],
        threads: usize,
    ) -> impl Fn([f32; 3]) -> [f32; 3] + Sync + use<'_> {
        let tiny = f32::MIN_POSITIVE;
        let tops = match self {
            Self::Readout { .. } => [
                peak(raw, threads, 1e-8, |t| t[0].abs()),
                peak(raw, threads, tiny, |t| t[1].abs()),
            ],
            // torch divides the target by the peak as `reciprocal(peak) target`.
            Self::Waves { target, .. } => {
                let norm = |t: [f32; 3]| (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt();
                [(1.0 / peak(raw, threads, tiny, norm)) * target, 0.0]
            }
            Self::Poly { .. } => [0.0; 2],
        };
        move |t| match self {
            Self::Readout { gains, bw, .. } => {
                let hz = t[0] / tops[0] * gains[0] + t[1] / tops[1] * gains[1];
                [0.0, 0.0, hz / bw]
            }
            Self::Waves { voxel, .. } => std::array::from_fn(|a| t[a] * tops[0] / voxel[a]),
            Self::Poly { to_px, .. } => std::array::from_fn(|a| t[a] * to_px[a]),
        }
    }

    pub(super) fn run_host(&self, v: &Vol, x: &[C32], out: &mut [C32]) -> Result<()> {
        let [_, c, d, h, w] = v.shape;
        let (dims, n) = ([d, h, w], c * d * h * w);
        let axes = dims.map(|n| linspace_f32(-1.0, 1.0, n));
        let (on, steps) = (moves(dims), dims.map(|n| n.saturating_sub(1).max(1) as f32));
        for (s, (src, dst)) in x.chunks(n).zip(out.chunks_mut(n)).enumerate() {
            let mut points = self.raw(s, dims, v.threads)?;
            let to_px = self.scaled(&points, v.threads);
            for_each_run(&mut points, w, v.threads, |first, run| {
                for (i, t) in run.iter_mut().enumerate() {
                    let (line, i) = (first + i / w, i % w);
                    let px = to_px(*t);
                    let at = [line / h, line % h, i];
                    // `identity + 2 flow / steps moves`, channels (x, y, z).
                    *t = std::array::from_fn(|q| {
                        let a = 2 - q;
                        axes[a][at[a]] + 2.0 * px[a] / steps[a] * on[a]
                    });
                }
            });
            grid_sample_3d(
                src,
                [1, c, d, h, w],
                points.as_flattened(),
                dims,
                dst,
                Padding::Border,
                true,
                v.threads,
            )?;
        }
        Ok(())
    }
}
