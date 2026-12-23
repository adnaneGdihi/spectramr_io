//! The 3-D realisations of the k-space mask and window axes (`degradations/volume/sampling.py`,
//! `volume/kspace_phase.py`, `catalogue/recon_kspace.py`): `cartesian_undersamp`, `vd_cartesian`,
//! `vd_undersamp`, `partial_fourier`, `gibbs`, `eddy`, `recon_apodization`, `zero_fill_interp` on
//! the centred 3-D k-space, and `iq_ghost` ([`run_ghost`]) in the image. Multislice stays the
//! per-slice fold. The fold, sequence-blur and CS realisations are in [`super::sequence`] and
//! [`super::cs`].
//!
//! Random masks and phases are one realisation per sample, shared by its coils: sample `b` takes
//! permutation / weighted sample `b` of the axis stream, or its own block of counters, so it does
//! not depend on the batch. Injected draws are the owner's, `perm` / `lines` / `rand` / `randn`,
//! each per sample.

use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::fft::Dir;
use super::super::super::kernels::math::elementwise::mul_real;
use super::super::C32;
use super::super::cs::CsRecon;
use super::super::draws::Kind;
use super::super::fold::FovFoldover;
use super::super::grid::unit_axis;
use super::super::kspace::{Mul, Per, abs, centred_freqs, cis, grid, scale};
use super::super::lines::PartialFourier;
use super::super::op::OpSpec;
use super::super::op_read::endpoint_override;
use super::super::phase::{Eddy, IqGhost, add_dc_spike, iq_gains, mirrored};
use super::super::sequence::{T1ShotBlur, TseT2Blur};
use super::super::undersample::{Cartesian, Vd2d, VdCartesian};
use super::super::windows::{Apodization, Gibbs, ZeroFill, central_keep, window_1d};
use super::noise::{Counters, encoded_fft};
use super::plan::VolPlan;
use super::{NO_DETAIL, VOL_ONLY, Vol, VolOp, VolRun, boxed};

/// What a k-space axis runs. The windows are kept as per-axis tables, so the device evaluates
/// them per element instead of taking a `D H W` table from the host.
pub(crate) enum KspacePlan {
    /// A real factor `[samples, D, H]` (`samples` 1 or B), constant along the readout.
    Lines {
        mask: Vec<f32>,
        #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
        samples: usize,
    },
    /// `1 - a (1 - z[k] y[j] x[i])`: apodization, and with `a = 1` and 0/1 axes a box.
    Separable { axes: [Vec<f32>; 3], a: f32 },
    /// `gibbs`: keep `sqrt(z2[k] + y2[j] + x2[i]) / root3 <= t`.
    Radial {
        squares: [Vec<f32>; 3],
        root3: f32,
        t: f32,
    },
    /// `eddy`: a complex factor `[B, D, H]`, constant along the readout.
    Phase(Vec<C32>),
    /// `vd_undersamp`: sample `(b, k, j, i)` is kept when its uniform is below
    /// `thr[(index[0][k] ny + index[1][j]) nx + index[2][i]]`, `thr` holding one octant
    /// (`ny = H / 2 + 1`, `nx = W / 2 + 1`).
    Bernoulli {
        thr: Vec<f32>,
        index: [Vec<u32>; 3],
        #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
        draws: Counters,
    },
}

pub(super) fn ops() -> [VolOp; 13] {
    [
        op!(Cartesian, VOL_ONLY, &["perm"], &[], NO_DETAIL),
        op!(VdCartesian, VOL_ONLY, &["lines"], &[], NO_DETAIL),
        op!(Vd2d, VOL_ONLY, &["rand"], &[], NO_DETAIL),
        op!(PartialFourier, VOL_ONLY, &[], &[], NO_DETAIL),
        op!(Gibbs, VOL_ONLY, &[], &[], NO_DETAIL),
        op!(Eddy, VOL_ONLY, &["randn"], &[], NO_DETAIL),
        op!(Apodization, VOL_ONLY, &[], &[], NO_DETAIL),
        op!(ZeroFill, VOL_ONLY, &[], &[], NO_DETAIL),
        op!(IqGhost, VOL_ONLY, &["rand"], &[], NO_DETAIL),
        op!(FovFoldover, VOL_ONLY, &[], &[], NO_DETAIL),
        op!(TseT2Blur, VOL_ONLY, &[], &[], NO_DETAIL),
        op!(T1ShotBlur, VOL_ONLY, &[], &[], NO_DETAIL),
        op!(CsRecon, VOL_ONLY, &["lines"], &[], NO_DETAIL),
    ]
}

pub(super) fn wrap(p: KspacePlan) -> Result<Option<VolPlan>> {
    Ok(Some(VolPlan::Kspace(p)))
}

pub(super) fn lines_mask(mask: Vec<f32>, samples: usize) -> Result<Option<VolPlan>> {
    wrap(KspacePlan::Lines { mask, samples })
}

/// A box of the axes' 0/1 keeps.
pub(super) fn boxed_keep(keep: [Vec<bool>; 3]) -> Result<Option<VolPlan>> {
    let axes = keep.map(|k| k.into_iter().map(|b| f32::from(u8::from(b))).collect());
    wrap(KspacePlan::Separable { axes, a: 1.0 })
}

impl VolRun for Gibbs {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        let over = ("truncation_fraction", self.truncation_fraction);
        let endpoint = ("min_truncation_radius", self.min_truncation_radius);
        let (given, min_r) = endpoint_override("gibbs", over, endpoint, 0.085)?;
        let t = given.unwrap_or(1.0 - v.theta * (1.0 - min_r));
        if t >= 1.0 {
            return Ok(None);
        }
        let [_, _, d, h, w] = v.shape;
        let squares = [d, h, w].map(|n| unit_axis(n).iter().map(|k| k * k).collect());
        wrap(KspacePlan::Radial {
            squares,
            root3: 3f64.sqrt() as f32,
            t: t as f32,
        })
    }
}

impl VolRun for Apodization {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        let w1 = window_1d(&self.window)?;
        if v.theta <= 0.0 {
            return Ok(None);
        }
        let [_, _, d, h, w] = v.shape;
        let rho = |n| -> Vec<f32> { centred_freqs(n).iter().map(|f| w1(2.0 * f.abs())).collect() };
        wrap(KspacePlan::Separable {
            axes: [rho(d), rho(h), rho(w)],
            a: (v.theta * self.max_strength) as f32,
        })
    }
}

impl VolRun for ZeroFill {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        let f = self.max_fraction;
        if !(0.0..1.0).contains(&f) {
            return Err(Error::Value(format!(
                "zero_fill_interp: max_fraction must be in [0, 1); got {f:?}"
            )));
        }
        if v.theta <= 0.0 {
            return Ok(None);
        }
        let frac = 1.0 - v.theta * f;
        let [_, _, d, h, w] = v.shape;
        boxed_keep([
            central_keep(d, frac)?,
            central_keep(h, frac)?,
            central_keep(w, frac)?,
        ])
    }
}

impl VolRun for Eddy {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        let (over, endpoint) = (
            ("strength", self.strength),
            ("linear_phase_scale", self.linear_phase_scale),
        );
        let (given, lps) = endpoint_override("eddy", over, endpoint, 5.0)?;
        let [b, _, d, h, _] = v.shape;
        let n = v.ctx.draw("randn", Kind::Normal, b, 4)?;
        let s = given.unwrap_or(v.theta * lps) as f32;
        if s == 0.0 {
            return Ok(None);
        }
        let (uz, uy) = (unit_axis(d), unit_axis(h));
        let pi = std::f32::consts::PI;
        let mut m = Vec::with_capacity(b * d * h);
        for sample in 0..b {
            let z = n.sample(sample)?;
            let (ay, by, az, bz) = (z[0] * s, z[1] * (0.5 * s), z[2] * s, z[3] * (0.5 * s));
            for &q in &uz {
                m.extend(
                    uy.iter()
                        .map(|&p| cis(pi * (ay * p + by * (p * p) + az * q + bz * (q * q)))),
                );
            }
        }
        wrap(KspacePlan::Phase(m))
    }
}

impl VolRun for IqGhost {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        if v.theta <= 0.0 {
            return Ok(None);
        }
        let (dc, iq) = iq_gains(self, v.ctx)?;
        Ok(Some(VolPlan::Ghost { dc, iq }))
    }
}

/// The factor of a plan on the centred k-space and what one value of it covers, the grid's lines
/// being the `D H` readout rows.
fn factor(p: &KspacePlan, v: &Vol) -> Result<(Vec<f32>, Per)> {
    let [b, _, d, h, w] = v.shape;
    let t = v.threads;
    Ok(match p {
        KspacePlan::Lines { mask, .. } => (mask.clone(), Per::Line),
        &KspacePlan::Separable { ref axes, a } => {
            let m = grid(d * h, w, t, |r, i| {
                1.0 - a * (1.0 - axes[0][r / h] * axes[1][r % h] * axes[2][i])
            })?;
            (m, Per::Point)
        }
        &KspacePlan::Radial {
            ref squares,
            root3,
            t: cut,
        } => {
            let m = grid(d * h, w, t, |r, i| {
                let r2 = squares[0][r / h] + squares[1][r % h] + squares[2][i];
                f32::from(u8::from(r2.sqrt() / root3 <= cut))
            })?;
            (m, Per::Point)
        }
        KspacePlan::Bernoulli { thr, index, .. } => {
            let n = d * h * w;
            let src = v.ctx.draw("rand", Kind::Uniform, b, n)?;
            let mut u = Vec::with_capacity(b * n);
            for s in 0..b {
                u.extend(src.sample(s)?);
            }
            let (ny, nx) = (h / 2 + 1, w / 2 + 1);
            let m = grid(b * d * h, w, t, |r, i| {
                let (k, j) = (r / h % d, r % h);
                let at = (index[0][k] as usize * ny + index[1][j] as usize) * nx;
                f32::from(u8::from(u[r * w + i] < thr[at + index[2][i] as usize]))
            })?;
            (m, Per::Point)
        }
        KspacePlan::Phase(_) => (Vec::new(), Per::Line),
    })
}

pub(super) fn run_host(p: &KspacePlan, v: &Vol, x: &[C32], out: &mut [C32]) -> Result<()> {
    let [b, c, d, h, w] = v.shape;
    out.copy_from_slice(x);
    encoded_fft(out, v, Dir::Forward)?;
    let shape = [b, c, d * h, w];
    match p {
        KspacePlan::Phase(m) => scale(out, shape, Mul::Complex(m), Per::Line, v.threads)?,
        _ => {
            let (m, per) = factor(p, v)?;
            scale(out, shape, Mul::Real(&m), per, v.threads)?;
        }
    }
    encoded_fft(out, v, Dir::Inverse)
}

/// D25 in the volume: the conjugate mirror about the centre voxel, then the sample's peak `|y|`
/// there.
pub(super) fn run_ghost((dc, iq): (f32, f32), v: &Vol, x: &[C32], out: &mut [C32]) -> Result<()> {
    let [_, c, d, h, w] = v.shape;
    let n = d * h * w;
    let (mz, my, mx) = (mirrored(d), mirrored(h), mirrored(w));
    for (src, dst) in x.chunks(n).zip(out.chunks_mut(n)) {
        for (i, z) in dst.iter_mut().enumerate() {
            let m = (mz[i / (h * w)] * h + my[i / w % h]) * w + mx[i % w];
            *z = src[i] + mul_real(src[m].conj(), iq);
        }
    }
    let centre = (d / 2) * h * w + (h / 2) * w + w / 2;
    for sample in out.chunks_mut(c * n) {
        add_dc_spike(sample, v.threads, dc, (n, centre), abs);
    }
    Ok(())
}
