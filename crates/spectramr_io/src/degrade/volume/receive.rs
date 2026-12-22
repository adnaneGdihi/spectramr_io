//! The receive chain's volume realisations (`catalogue/receive_adc.py`, `receive_noise.py`):
//! `adc_clipping`, `adc_quantization`, `receiver_gain_drift`, `coil_dropout`, `emi_burst` and
//! `correlated_coil_noise`, in both modes. Peaks and RMS are per subject (coils and every slice /
//! kz), and the lines are the `(slice or kz, ky)` lines in the geometry's acquisition order. The
//! options, checks, draws and value arithmetic are the 2-D kernels' on `(B, C, D H, W)`.
//!
//! `correlated_coil_noise`: native draws are the 2-D kernel on the folded stack (white noise is
//! white in either k-space); injected draws are k-space noise and use the mode's FFT.

use super::super::super::core::error::Result;
use super::super::super::kernels::fft::Dir;
use super::super::super::kernels::math::canon::canonical_nan;
use super::super::super::kernels::math::elementwise::{mul_real, try_for_chunks};
use super::super::burst::{Burst, EmiBurst, burst_plan};
use super::super::coils::{
    CoilDropout, CorrelatedCoilNoise, coloured_noise, corr_plan, dropout_plan,
};
use super::super::kspace::fft2c;
use super::super::noise::{add_scaled, sample_rms};
use super::super::receive::{
    Clipping, GainDrift, Quantization, clip, clip_factor, drift_gains, peaks, quant_den,
};
use super::super::{C32, Ctx};
use super::geometry::Mode;
use super::noise::{Counters, counters, encoded_fft, folded};
use super::plan::VolPlan;
use super::timing::line_ranks;
use super::{Vol, VolRun};

/// One receive axis's plan; `rank[line]` is a `(slice or kz, ky)` line's place in acquisition order.
pub(crate) enum ReceivePlan {
    /// Re and Im clamped to the sample's peak times the factor.
    Clip(f32),
    /// Re and Im rounded to multiples of the sample's peak over the divisor.
    Quantize(f32),
    /// One gain per `(sample, line)`.
    LineGain(Vec<f32>),
    Drop {
        dead: Vec<bool>,
        first: Vec<usize>,
        partial: bool,
        rank: Vec<u32>,
    },
    Burst(BurstPlan),
    Corr {
        sigma_max: f64,
        n_coils: Option<usize>,
    },
}

/// `emi_burst`: ranks `starts[s] .. starts[s] + n_burst` of every coil gain the noise.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) struct BurstPlan {
    pub sigma_max: f64,
    pub frac_max: f64,
    pub n_burst: usize,
    pub span: usize,
    pub g: f32,
    pub starts: Vec<usize>,
    pub rank: Vec<u32>,
    pub draws: (Counters, Counters),
}

fn receive(p: ReceivePlan) -> Option<VolPlan> {
    Some(VolPlan::Receive(p))
}

impl VolRun for Clipping {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        Ok(clip_factor(self, &folded(v))?.and_then(|f| receive(ReceivePlan::Clip(f))))
    }
}

impl VolRun for Quantization {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        Ok(quant_den(self, &folded(v)).and_then(|d| receive(ReceivePlan::Quantize(d))))
    }
}

impl VolRun for GainDrift {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        let [_, _, d, h, _] = v.shape;
        let (times, _) = line_ranks(v.geom, v.shape[2], v.shape[3])?;
        let end = times.iter().fold(0f32, |a, &b| a.max(b)) + 1.0;
        let tau: Vec<f32> = times.iter().map(|t| t / end).collect();
        let centre = |l: usize| match v.geom.mode {
            Mode::Multislice2d => l / h * h + h / 2,
            Mode::Volume3d => d / 2 * h + h / 2,
        };
        Ok(drift_gains(self, &folded(v), &tau, centre)?
            .and_then(|g| receive(ReceivePlan::LineGain(g))))
    }
}

impl VolRun for CoilDropout {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        let Some((dead, first, partial)) = dropout_plan(self, &folded(v))? else {
            return Ok(None);
        };
        let (_, rank) = line_ranks(v.geom, v.shape[2], v.shape[3])?;
        Ok(receive(ReceivePlan::Drop {
            dead,
            first,
            partial,
            rank,
        }))
    }
}

impl VolRun for EmiBurst {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        let ctx = folded(v);
        let Some(Burst {
            n_burst,
            span,
            g,
            starts,
            re,
            im,
        }) = burst_plan(self, &ctx)?
        else {
            return Ok(None);
        };
        let (_, rank) = line_ranks(v.geom, v.shape[2], v.shape[3])?;
        Ok(receive(ReceivePlan::Burst(BurstPlan {
            sigma_max: self.sigma_max,
            frac_max: self.frac_max,
            n_burst,
            span,
            g,
            starts,
            rank,
            draws: (counters(&re), counters(&im)),
        })))
    }
}

impl VolRun for CorrelatedCoilNoise {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        Ok(corr_plan(self, &folded(v))?.and_then(|_| {
            receive(ReceivePlan::Corr {
                sigma_max: self.sigma_max,
                n_coils: self.n_coils,
            })
        }))
    }
}

/// `f(value, level of the sample)` on Re and Im of the mode's k-space.
fn per_part(
    ctx: &Ctx,
    v: &Vol,
    out: &mut [C32],
    level: impl Fn(f32) -> f32,
    f: impl Fn(f32, f32) -> f32 + Sync,
) -> Result<()> {
    encoded_fft(out, v, Dir::Forward)?;
    let per = ctx.per_sample();
    let level: Vec<f32> = peaks(ctx, out).iter().map(|&p| level(p)).collect();
    try_for_chunks(out, ctx.threads, |start, piece| {
        for (i, z) in piece.iter_mut().enumerate() {
            let l = level[(start + i) / per];
            *z = C32::new(f(z.re, l), f(z.im, l));
        }
        Ok(())
    })?;
    encoded_fft(out, v, Dir::Inverse)
}

fn run_drop(
    v: &Vol,
    (dead, first, partial, rank): (&[bool], &[usize], bool, &[u32]),
    x: &[C32],
    out: &mut [C32],
) -> Result<()> {
    let [_, c, d, h, w] = v.shape;
    out.copy_from_slice(x);
    for (p, plane) in out.chunks_mut(d * h * w).enumerate() {
        if !dead[p] {
            continue;
        }
        if !partial {
            plane.fill(C32::new(0.0, 0.0));
            continue;
        }
        encoded_fft(plane, v, Dir::Forward)?;
        for (row, &r) in plane.chunks_mut(w).zip(rank) {
            if r as usize >= first[p / c] {
                row.fill(C32::new(0.0, 0.0));
            }
        }
        encoded_fft(plane, v, Dir::Inverse)?;
        canonical_nan(plane);
    }
    Ok(())
}

fn run_burst(p: &BurstPlan, v: &Vol, x: &[C32], out: &mut [C32]) -> Result<()> {
    let ctx = folded(v);
    let [_, c, lines, w] = ctx.shape;
    let o = EmiBurst {
        sigma_max: p.sigma_max,
        frac_max: p.frac_max,
    };
    out.copy_from_slice(x);
    let Some(Burst { re, im, .. }) = burst_plan(&o, &ctx)? else {
        return Ok(());
    };
    encoded_fft(out, v, Dir::Forward)?;
    let rms = sample_rms(out, c * lines * w, ctx.threads)?;
    let unit = std::f64::consts::FRAC_1_SQRT_2 as f32;
    let per = c * p.span * w;
    let (mut a, mut b) = (vec![0f32; w], vec![0f32; w]);
    for (plane, k) in out.chunks_mut(lines * w).enumerate() {
        let (s, coil) = (plane / c, plane % c);
        let sigma = p.g * rms[s];
        for (row, &r) in k.chunks_mut(w).zip(&p.rank) {
            let t = (r as usize).wrapping_sub(p.starts[s]);
            if t >= p.n_burst {
                continue;
            }
            let from = s * per + coil * p.span * w + t * w;
            re.fill(from, &mut a)?;
            im.fill(from, &mut b)?;
            for ((z, &a), &b) in row.iter_mut().zip(&a).zip(&b) {
                *z += mul_real(mul_real(C32::new(a, b), unit), sigma);
            }
        }
    }
    encoded_fft(out, v, Dir::Inverse)
}

fn run_corr(o: &CorrelatedCoilNoise, v: &Vol, x: &[C32], out: &mut [C32]) -> Result<()> {
    let ctx = folded(v);
    out.copy_from_slice(x);
    let Some(plan) = corr_plan(o, &ctx)? else {
        return Ok(());
    };
    let [_, c, lines, w] = ctx.shape;
    let fft = |buf: &mut [C32], dir| {
        if ctx.draws.is_native() {
            fft2c(buf, (lines, w, 1), dir, ctx.threads)
        } else {
            encoded_fft(buf, v, dir)
        }
    };
    fft(out, Dir::Forward)?;
    let (sigma, z) = coloured_noise(&plan, &ctx, out)?;
    let per = c * lines * w;
    for ((k, z), &s) in out.chunks_mut(per).zip(z.chunks(per)).zip(&sigma) {
        k.iter_mut()
            .zip(z)
            .for_each(|(d, &n)| add_scaled(d, n, None, s));
    }
    fft(out, Dir::Inverse)
}

pub(super) fn run_host(p: &ReceivePlan, v: &Vol, x: &[C32], out: &mut [C32]) -> Result<()> {
    let ctx = folded(v);
    match p {
        &ReceivePlan::Clip(f) => {
            out.copy_from_slice(x);
            per_part(&ctx, v, out, |p| f * p, clip)
        }
        &ReceivePlan::Quantize(den) => {
            out.copy_from_slice(x);
            let round = |v: f32, d: f32| (v / d).round_ties_even() * d;
            per_part(&ctx, v, out, |p| p / den, round)
        }
        ReceivePlan::LineGain(g) => {
            let [_, c, lines, w] = ctx.shape;
            out.copy_from_slice(x);
            encoded_fft(out, v, Dir::Forward)?;
            for (row, k) in out.chunks_mut(w).enumerate() {
                let gain = g[row / lines / c * lines + row % lines];
                k.iter_mut().for_each(|z| *z = mul_real(*z, gain));
            }
            encoded_fft(out, v, Dir::Inverse)
        }
        ReceivePlan::Drop {
            dead,
            first,
            partial,
            rank,
        } => run_drop(v, (dead, first, *partial, rank), x, out),
        ReceivePlan::Burst(b) => run_burst(b, v, x, out),
        &ReceivePlan::Corr { sigma_max, n_coils } => {
            run_corr(&CorrelatedCoilNoise { n_coils, sigma_max }, v, x, out)
        }
    }
}
