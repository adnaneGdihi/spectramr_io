//! The 3-D realisations of the k-space mask and window axes (`degradations/volume/sampling.py`,
//! `volume/kspace_phase.py`, `catalogue/recon_kspace.py`): `cartesian_undersamp`, `vd_cartesian`,
//! `vd_undersamp`, `partial_fourier`, `gibbs`, `eddy`, `recon_apodization`, `zero_fill_interp` on
//! the centred 3-D k-space, and `iq_ghost` in the image. Multislice stays the per-slice fold.
//!
//! Random masks and phases are one realisation per sample, shared by its coils: sample `b` takes
//! permutation / weighted sample `b` of the axis stream, or its own block of counters, so it does
//! not depend on the batch. Injected draws are the owner's, `perm` / `lines` / `rand` / `randn`,
//! each per sample.

use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::fft::Dir;
use super::super::super::kernels::math::elementwise::mul_real;
use super::super::C32;
use super::super::draws::Kind;
use super::super::grid::unit_axis;
use super::super::kspace::{abs, centred_freqs, cis};
use super::super::lines::PartialFourier;
use super::super::op::OpSpec;
use super::super::op_read::endpoint_override;
use super::super::phase::{Eddy, IqGhost, add_dc_spike, iq_gains, mirrored};
use super::super::undersample::{Cartesian, Vd2d, VdCartesian};
use super::super::windows::{Apodization, Gibbs, ZeroFill, central_keep, window_1d};
use super::noise::{Counters, encoded_fft};
use super::plan::VolPlan;
use super::{Mode, NO_DETAIL, Vol, VolOp, VolRun, boxed};

/// What a k-space axis runs.
pub(crate) enum KspacePlan {
    /// A real factor `[samples, D, H, width]` (`samples` 1 or B, `width` 1 or W) on k-space.
    Mul {
        mask: Vec<f32>,
        samples: usize,
        width: usize,
    },
    /// `eddy`: a complex factor `[B, D, H]`, constant along the readout.
    Phase(Vec<C32>),
    /// `vd_undersamp`: sample `(b, k, j, i)` is kept when its uniform is below `thr[k, j, i]`.
    Bernoulli { thr: Vec<f32>, draws: Counters },
    /// `iq_ghost`: the conjugate-mirror gain and the centre DC gain.
    Ghost { dc: f32, iq: f32 },
}

pub(super) const AXES: [&str; 9] = [
    "cartesian_undersamp",
    "vd_cartesian",
    "vd_undersamp",
    "partial_fourier",
    "gibbs",
    "eddy",
    "recon_apodization",
    "zero_fill_interp",
    "iq_ghost",
];

pub(super) fn ops() -> [VolOp; 9] {
    const VOL: &[Mode] = &[Mode::Volume3d];
    [
        op!(Cartesian, VOL, &["perm"], &[], NO_DETAIL),
        op!(VdCartesian, VOL, &["lines"], &[], NO_DETAIL),
        op!(Vd2d, VOL, &["rand"], &[], NO_DETAIL),
        op!(PartialFourier, VOL, &[], &[], NO_DETAIL),
        op!(Gibbs, VOL, &[], &[], NO_DETAIL),
        op!(Eddy, VOL, &["randn"], &[], NO_DETAIL),
        op!(Apodization, VOL, &[], &[], NO_DETAIL),
        op!(ZeroFill, VOL, &[], &[], NO_DETAIL),
        op!(IqGhost, VOL, &["rand"], &[], NO_DETAIL),
    ]
}

pub(super) fn wrap(p: KspacePlan) -> Result<Option<VolPlan>> {
    Ok(Some(VolPlan::Kspace(p)))
}

pub(super) fn mul(mask: Vec<f32>, samples: usize, width: usize) -> Result<Option<VolPlan>> {
    wrap(KspacePlan::Mul {
        mask,
        samples,
        width,
    })
}

/// `f(k, j, i)` over a `[D, H, W]` grid.
fn grid3([d, h, w]: [usize; 3], f: impl Fn(usize, usize, usize) -> f32) -> Vec<f32> {
    let f = &f;
    (0..d)
        .flat_map(|k| (0..h).flat_map(move |j| (0..w).map(move |i| f(k, j, i))))
        .collect()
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
        let (kz, ky, kx) = (unit_axis(d), unit_axis(h), unit_axis(w));
        let (t, root3) = (t as f32, 3f64.sqrt() as f32);
        let mask = grid3([d, h, w], |k, j, i| {
            let r = (kz[k] * kz[k] + ky[j] * ky[j] + kx[i] * kx[i]).sqrt() / root3;
            f32::from(u8::from(r <= t))
        });
        mul(mask, 1, w)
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
        let (wz, wy, wx, a) = (rho(d), rho(h), rho(w), (v.theta * self.max_strength) as f32);
        let mask = grid3([d, h, w], |k, j, i| 1.0 - a * (1.0 - wz[k] * wy[j] * wx[i]));
        mul(mask, 1, w)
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
        let (kz, ky, kx) = (
            central_keep(d, frac)?,
            central_keep(h, frac)?,
            central_keep(w, frac)?,
        );
        let mask = grid3([d, h, w], |k, j, i| {
            f32::from(u8::from(kz[k] && ky[j] && kx[i]))
        });
        mul(mask, 1, w)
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
        wrap(KspacePlan::Ghost { dc, iq })
    }
}

/// `x` through the centred 3-D k-space with `f(sample, index in volume, k)` on every value.
fn in_kspace(
    v: &Vol,
    x: &[C32],
    out: &mut [C32],
    f: impl Fn(usize, usize, C32) -> C32,
) -> Result<()> {
    let [_, c, d, h, w] = v.shape;
    out.copy_from_slice(x);
    encoded_fft(out, v, Dir::Forward)?;
    for (q, vol) in out.chunks_mut(d * h * w).enumerate() {
        vol.iter_mut()
            .enumerate()
            .for_each(|(i, z)| *z = f(q / c, i, *z));
    }
    encoded_fft(out, v, Dir::Inverse)
}

pub(super) fn run_host(p: &KspacePlan, v: &Vol, x: &[C32], out: &mut [C32]) -> Result<()> {
    let [b, c, d, h, w] = v.shape;
    let n = d * h * w;
    match p {
        &KspacePlan::Mul {
            ref mask,
            samples,
            width,
        } => in_kspace(v, x, out, |s, i, z| {
            let line = (s % samples) * d * h + i / w;
            mul_real(z, mask[line * width + if width == 1 { 0 } else { i % w }])
        }),
        KspacePlan::Phase(m) => in_kspace(v, x, out, |s, i, z| z * m[s * d * h + i / w]),
        KspacePlan::Bernoulli { thr, .. } => {
            let src = v.ctx.draw("rand", Kind::Uniform, b, n)?;
            let mut u = Vec::with_capacity(b * n);
            for s in 0..b {
                u.extend(src.sample(s)?);
            }
            in_kspace(v, x, out, |s, i, z| {
                mul_real(z, f32::from(u8::from(u[s * n + i] < thr[i])))
            })
        }
        &KspacePlan::Ghost { dc, iq } => {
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
    }
}
