//! The noise family's volume realisations (`degradations/volume/noise.py`): `complex_gaussian`,
//! `rician`, `emi`, `resolution_snr` (multislice, 3-D) and the 3-D `spike`. Every statistic is
//! taken over the whole subject (coils and every slice / kz), and the draws are the 2-D kernels'
//! on `(B, C, D H, W)`, so a one-slice multislice stack reproduces the 2-D output.
//!
//! - `complex_gaussian`, `rician` are the 2-D kernels on the folded stack: their statistics are
//!   image-space (Parseval), so no encoded axis enters. Injected `complex_gaussian` draws are
//!   k-space noise and go through the mode's inverse FFT.
//! - `emi`: the 2-D tone model on the `D H` lines of the mode's k-space; `resolution_snr`: the
//!   Gaussian window over the encoded axes; `spike`: hits among the `D H W` samples of the 3-D
//!   k-space.

use super::super::super::core::error::Result;
use super::super::super::kernels::fft::{Conv, Dir, transform_threads};
use super::super::draws::{Kind, Src};
use super::super::interference::{self as itf, Emi, SpikeNoise, accumulate_tone, tone_weight};
use super::super::kspace::{Steps, centred_freqs, planes};
use super::super::noise::{
    self, ComplexGaussian, Rician, add_noise, add_scaled, normal_pair, sample_rms, sample_rms_floor,
};
use super::super::windows::{self, ResolutionSnr};
use super::super::{C32, Ctx, Data, DataMut, domain};
use super::geometry::Mode;
use super::plan::VolPlan;
use super::{Vol, VolRun};

/// `emi`'s planned tones: per-line and per-coil weights `[B, C, D H, J]` and the `[J, W]` table.
pub(crate) struct TonePlan {
    pub j: usize,
    pub weights: Vec<C32>,
    pub tone: Vec<C32>,
    pub ratio: f64,
}

/// A native draw's `(seed, stride, offset)`, for the device; `None` for injected draws.
pub(crate) type Counters = Option<(u64, u64, u64)>;

/// `resolution_snr`: the window over the encoded samples (empty: none) and the noise scales.
pub(crate) struct ApodPlan {
    pub window: Vec<f32>,
    pub scales: (f32, f32, f32),
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub draws: (Counters, Counters),
}

/// `spike`: the hit probability.
pub(crate) struct SpikePlan {
    pub p: f32,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub draws: Counters,
}

pub(super) fn counters(src: &Src) -> Counters {
    src.counters()
        .map(|(s, _, stride, off)| (s.seed(), stride, off))
}

/// The call's context on `(B, C, D H, W)`: the lines of the stack on one phase-encode axis.
pub(super) fn folded<'a>(v: &Vol<'a>) -> Ctx<'a> {
    let [b, c, d, h, w] = v.shape;
    Ctx {
        shape: [b, c, d * h, w],
        theta: v.theta,
        ..*v.ctx
    }
}

/// The centred unitary FFT over the mode's encoded axes of the whole planes `buf` holds, in place.
pub(super) fn encoded_fft(buf: &mut [C32], v: &Vol, dir: Dir) -> Result<()> {
    encoded_fft_of(None, buf, v, dir, true)
}

/// [`encoded_fft`] of `src` into `buf` (`None`: in place), without the `readout` axis if so told.
pub(super) fn encoded_fft_of(
    src: Option<&[C32]>,
    buf: &mut [C32],
    v: &Vol,
    dir: Dir,
    readout: bool,
) -> Result<()> {
    let [_, _, d, h, w] = v.shape;
    let n = buf.len() / (d * h * w);
    let (shape, axes): (&[usize], &[usize]) = match v.geom.mode {
        Mode::Multislice2d => (&[n * d, h, w], &[1, 2]),
        Mode::Volume3d => (&[n, d, h, w], &[1, 2, 3]),
    };
    let axes = &axes[..axes.len() - usize::from(!readout)];
    transform_threads(src, buf, shape, axes, dir, Conv::Centred, v.threads)
}

impl VolRun for ComplexGaussian {
    fn plan(&self, _: &Vol) -> Result<Option<VolPlan>> {
        Ok(Some(VolPlan::Gaussian {
            snr_max_db: self.snr_max_db,
            snr_min_db: self.snr_min_db,
        }))
    }
}

impl VolRun for Rician {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        Ok((v.theta > 0.0).then_some(VolPlan::Rician {
            sigma_max: self.sigma_max,
        }))
    }
}

impl VolRun for Emi {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        let ctx = folded(v);
        let Some(t) = itf::emi_plan(self, &ctx)? else {
            return Ok(None);
        };
        let [b, c, lines, _] = ctx.shape;
        let mut rows = vec![0f32; b * t.per];
        t.u.fill(0, &mut rows)?;
        let mut weights = Vec::with_capacity(b * c * lines * t.j);
        for r in rows.chunks(t.per) {
            for coil in 0..c {
                for ky in 0..lines {
                    weights.extend(
                        (0..t.j).map(|j| tone_weight(r, (lines, t.j), coil, (ky, j), &t.a)),
                    );
                }
            }
        }
        Ok(Some(VolPlan::Tones(TonePlan {
            j: t.j,
            weights,
            tone: t.tone,
            ratio: t.ratio,
        })))
    }
}

impl VolRun for ResolutionSnr {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        let ctx = folded(v);
        let (re, im) = normal_pair(&ctx, "re", "im")?;
        let Some((psf, scales)) = windows::resolution_plan(self, &ctx) else {
            return Ok(None);
        };
        let [_, _, d, h, w] = v.shape;
        let window = psf.map_or_else(Vec::new, |sigma| {
            let c = windows::gaussian_c(sigma);
            let kz = match v.geom.mode {
                Mode::Multislice2d => vec![0.0],
                Mode::Volume3d => centred_freqs(d),
            };
            let (fy, fx) = (centred_freqs(h), centred_freqs(w));
            let mut m = Vec::with_capacity(kz.len() * h * w);
            for &z in &kz {
                for &y in &fy {
                    m.extend(fx.iter().map(|&x| (c * (z * z + y * y + x * x)).exp()));
                }
            }
            m
        });
        Ok(Some(VolPlan::Apodize(ApodPlan {
            window,
            scales,
            draws: (counters(&re), counters(&im)),
        })))
    }
}

/// `spike`'s `rand`: `n + 2 C n` uniforms per sample over the `n = D H W` samples.
fn spike_draw<'a>(v: &Vol<'a>) -> Result<Src<'a>> {
    let [b, c, d, h, w] = v.shape;
    let n = d * h * w;
    folded(v).draw("rand", Kind::Uniform, b, n + 2 * c * n)
}

impl VolRun for SpikeNoise {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        let p = itf::spike_p(self, &folded(v))?;
        let u = spike_draw(v)?;
        Ok((p > 0.0).then(|| {
            VolPlan::Spike(SpikePlan {
                p,
                draws: counters(&u),
            })
        }))
    }
}

pub(super) fn run_gaussian(o: &ComplexGaussian, v: &Vol, x: &[C32], out: &mut [C32]) -> Result<()> {
    out.copy_from_slice(x);
    noise::complex_gaussian_in(o, &folded(v), out, |k| encoded_fft(k, v, Dir::Inverse))?;
    Ok(())
}

pub(super) fn run_rician(o: &Rician, v: &Vol, x: &[C32], out: &mut [C32]) -> Result<()> {
    let body = |ctx: &Ctx, mag: &mut [f32]| noise::rician(o, ctx, mag);
    domain::run_magnitude(&folded(v), body, Data::Complex(x), DataMut::Complex(out))
}

pub(super) fn run_tones(p: &TonePlan, v: &Vol, x: &[C32], out: &mut [C32]) -> Result<()> {
    let ctx = folded(v);
    let [_, c, lines, w] = ctx.shape;
    out.copy_from_slice(x);
    encoded_fft(out, v, Dir::Forward)?;
    let gains: Vec<f32> = sample_rms_floor(out, ctx.per_sample(), None, ctx.threads)?
        .iter()
        .map(|rms| p.ratio as f32 * rms)
        .collect();
    planes(&ctx, out, &[1, 2], None, Steps::Image, |plane, k, tmp| {
        let weights = &p.weights[plane * lines * p.j..(plane + 1) * lines * p.j];
        for (row, wt) in k.chunks_mut(w).zip(weights.chunks(p.j)) {
            tmp.c.clear();
            tmp.c.resize(w, C32::new(0.0, 0.0));
            for (&a, tone) in wt.iter().zip(p.tone.chunks(w)) {
                accumulate_tone(&mut tmp.c, a, tone);
            }
            for (z, &f) in row.iter_mut().zip(&tmp.c) {
                add_scaled(z, f, None, gains[plane / c]);
            }
        }
        Ok(())
    })?;
    encoded_fft(out, v, Dir::Inverse)
}

pub(super) fn run_apodize(p: &ApodPlan, v: &Vol, x: &[C32], out: &mut [C32]) -> Result<()> {
    let ctx = folded(v);
    let n = ctx.per_sample();
    let (re, im) = normal_pair(&ctx, "re", "im")?;
    let (tf, den, root2) = p.scales;
    out.copy_from_slice(x);
    encoded_fft(out, v, Dir::Forward)?;
    let sigma: Vec<f32> = sample_rms(out, n, ctx.threads)?
        .iter()
        .map(|r| tf * r / den / root2)
        .collect();
    if !p.window.is_empty() {
        for block in out.chunks_mut(p.window.len()) {
            block.iter_mut().zip(&p.window).for_each(|(z, &m)| *z *= m);
        }
    }
    add_noise(out, n, &sigma, &re, &im, None, ctx.threads)?;
    encoded_fft(out, v, Dir::Inverse)
}

pub(super) fn run_spike(p: &SpikePlan, v: &Vol, x: &[C32], out: &mut [C32]) -> Result<()> {
    let ctx = folded(v);
    let [b, c, lines, w] = ctx.shape;
    let n = lines * w;
    let u = spike_draw(v)?;
    let hits = itf::spike_hits(&u, b, n + 2 * c * n, n, p.p)?;
    out.copy_from_slice(x);
    if hits.iter().all(Vec::is_empty) {
        return Ok(());
    }
    encoded_fft(out, v, Dir::Forward)?;
    let scales = itf::spike_scales(out, c * n, &hits, ctx.threads)?;
    planes(&ctx, out, &[1, 2], None, Steps::Image, |plane, k, _| {
        let s = plane / c;
        itf::add_spikes(k, &hits[s], &u, (s, plane % c, c), scales[s])
    })?;
    encoded_fft(out, v, Dir::Inverse)
}
