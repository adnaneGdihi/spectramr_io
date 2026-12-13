//! D45 `emi_burst` (`catalogue/receive_noise.py`, `SLICE_2D`): a transient interferer corrupts a
//! contiguous run of acquired lines with white complex noise.
//!
//! `n_burst = min(n_max, max(1, ceil(θ f H - 1e-9)))` lines from `start = floor(u (H - n_max +
//! 1))`, `n_max = max(1, ceil(f H))`, in acquisition order (`ky` for a slice); each coil of those
//! lines gains `σ (n_re + i n_im) sqrt(0.5)`, `σ = f32(θ sigma_max) rms`, `rms` the sample's
//! k-space RMS floored at 1e-8. θ <= 0 returns `x` untouched, after the options are checked.
//!
//! Draws: `start`, one uniform per sample (the owner's control stream, `seed + 0x5EED`), and
//! `re`, `im`, `C n_burst W` normals per sample (`per_sample_normal_pair(B, C, n_burst, W)`).
//! Natively the noise of line `start + t` sits at `t` within an `n_max`-line span per coil, so a
//! longer burst at a higher θ keeps the shorter one's lines and values (nested); `start` does not
//! depend on θ. Equivalence given the owner's draws: the FFT pair, `FFT_RTOL`. Peak memory: in
//! place, plus one row of `W` normals and the FFT's per-thread tiles.

use super::super::core::error::{Error, Result, positive};
use super::super::kernels::fft::Dir;
use super::super::kernels::math::elementwise::mul_real;
use super::draws::{Kind, Src};
use super::kspace::{Steps, fft2c, planes};
use super::noise::sample_rms;
use super::{Applied, C32, Ctx};

super::op::numbers!(Complex EmiBurst = "emi_burst" by emi_burst { sigma_max = 0.5, frac_max = 0.2 });

/// D45's plan: `n_burst` lines from `starts[s]` of every coil gain `g rms (re + i im) sqrt(0.5)`,
/// the noise of line `start + t` of coil `k` at `k span W + t W` of the sample's draws.
pub(crate) struct Burst<'a> {
    pub n_burst: usize,
    pub span: usize,
    pub g: f32,
    pub starts: Vec<usize>,
    pub re: Src<'a>,
    pub im: Src<'a>,
}

/// D45's plan; `None` at θ <= 0 (`x` untouched).
pub(crate) fn burst_plan<'a>(o: &EmiBurst, ctx: &Ctx<'a>) -> Result<Option<Burst<'a>>> {
    let sigma_max = positive("sigma_max", o.sigma_max)?;
    let f = positive("frac_max", o.frac_max)?;
    if f > 1.0 {
        return Err(Error::Value(format!("frac_max must be <= 1, got {f:?}")));
    }
    if ctx.theta <= 0.0 {
        return Ok(None);
    }
    let [b, c, h, w] = ctx.shape;
    let n_max = ((f * h as f64).ceil() as usize).max(1);
    let n_burst = n_max.min(((ctx.theta * f * h as f64 - 1e-9).ceil() as usize).max(1));
    // The owner's layout when its draws are given, else an n_max span per coil (nested in θ).
    let span = if ctx.draws.is_native() {
        n_max
    } else {
        n_burst
    };
    let per = c * span * w;
    let re = ctx.draw_at("re", Kind::Normal, b, per, 2 * per, 0)?;
    let im = ctx.draw_at("im", Kind::Normal, b, per, 2 * per, per)?;
    let at = 2 * b * per;
    let u = ctx.draw_at("start", Kind::Uniform, b, 1, 1, at)?;
    let g = (ctx.theta * sigma_max) as f32;
    let starts = (0..b)
        .map(|s| {
            let v = u.sample(s)?[0];
            let start = (v * (h - n_max + 1) as f32).floor() as usize;
            // An injected draw outside torch.rand's [0, 1) would put the burst past the plane.
            if !(0.0..1.0).contains(&v) || start + n_burst > h {
                return Err(Error::Value(format!(
                    "emi_burst: the start draw of sample {s} is {v:?}; it must be a uniform in \
                     [0, 1)"
                )));
            }
            Ok(start)
        })
        .collect::<Result<Vec<usize>>>()?;
    Ok(Some(Burst {
        n_burst,
        span,
        g,
        starts,
        re,
        im,
    }))
}

fn emi_burst(o: &EmiBurst, ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    let Some(Burst {
        n_burst,
        span,
        g,
        starts,
        re,
        im,
    }) = burst_plan(o, ctx)?
    else {
        return Ok(Applied::Identity);
    };
    let [_, c, h, w] = ctx.shape;
    let (n, per) = (c * h * w, c * span * w);
    fft2c(buf, (h, w, 1), Dir::Forward, ctx.threads)?;
    let rms = sample_rms(buf, n, ctx.threads)?;
    let unit = std::f64::consts::FRAC_1_SQRT_2 as f32;
    planes(ctx, buf, &[1, 2], None, Steps::Inverse, |p, plane, tmp| {
        let (s, coil) = (p / c, p % c);
        let sigma = g * rms[s];
        tmp.f.resize(w, 0.0);
        tmp.g.resize(w, 0.0);
        for t in 0..n_burst {
            let from = s * per + coil * span * w + t * w;
            re.fill(from, &mut tmp.f)?;
            im.fill(from, &mut tmp.g)?;
            let row = &mut plane[(starts[s] + t) * w..][..w];
            // The owner's `scatter_add` adds the parts as they are, not in torch's complex alpha form.
            for ((z, &a), &bb) in row.iter_mut().zip(&tmp.f).zip(&tmp.g) {
                *z += mul_real(mul_real(C32::new(a, bb), unit), sigma);
            }
        }
        Ok(())
    })?;
    Ok(Applied::Computed)
}
