//! `CornerFiducialEmbedder` and the multi-coil RSS path of `embed_markers` on the host
//! (`digital_twin/fiducials.py`, `stages_embed.py`): the corner marker template (`gaussian` or
//! `cross`, `none` is zeros), the scale `2 q75(|anatomy|)` and `joint = anatomy + template scale`.
//!
//! - one channel, or several without coil maps: the 0.75 quantile of `|x|` over the whole batch
//!   (one channel), or per `(sample, channel)` row; the prior is the template at the batch scale
//!   (the mean of the row scales, or the row scales themselves with `per_channel_prior`);
//! - coil maps with C > 1: the scale is the quantile of the RSS `sqrt(sum |x|^2 + 1e-8)`, each
//!   coil gets `template scale S_c`, and the prior is the template at the RSS of the motion image.
//!
//! Equivalence: the quantile is the torch rank rule (`quantile_torch_threads`), the RSS the
//! `rss_eps_threads` kernel; `exp` of the gaussian template is libm here and SLEEF in torch, so the
//! template differs by an ulp or two and everything built on it by that.

use super::super::core::error::{Error, Result};
use super::super::kernels::math::elementwise::magnitude_threads;
use super::super::kernels::math::reduce::rss_eps_threads;
use super::super::kernels::select::quantile::quantile_torch_threads;
use super::C32;

const Q: f64 = 0.75;
const CAP: usize = 1 << 24;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Kind {
    Gaussian,
    Cross,
    None,
}

/// The embedder's constructor arguments.
#[derive(Clone, Debug)]
pub struct MarkerSpec {
    pub kind: Kind,
    pub corner_offset: f64,
    pub sigma: f64,
    pub arm_length: f64,
    pub arm_width: Option<f64>,
    pub per_channel_prior: bool,
}

impl MarkerSpec {
    pub fn kind_of(name: &str) -> Result<Kind> {
        match name {
            "gaussian" => Ok(Kind::Gaussian),
            "cross" => Ok(Kind::Cross),
            "none" => Ok(Kind::None),
            other => Err(Error::Value(format!(
                "Unknown marker_type={other:?}. Valid: [\"gaussian\", \"cross\", \"none\"]"
            ))),
        }
    }

    /// The real template `(H, W)`, peak one (the owner's imaginary part is zero).
    pub fn template(&self, h: usize, w: usize) -> Vec<f32> {
        let ys = super::super::kernels::math::axis::linspace_f32(-1.0, 1.0, h);
        let xs = super::super::kernels::math::axis::linspace_f32(-1.0, 1.0, w);
        let o = self.corner_offset as f32;
        let corners = [(-o, -o), (-o, o), (o, -o), (o, o)];
        let mut m = vec![0f32; h * w];
        match self.kind {
            Kind::None => return m,
            Kind::Gaussian => {
                let s = self.sigma as f32;
                for (cx, cy) in corners {
                    for (i, v) in m.iter_mut().enumerate() {
                        let (dx, dy) = (xs[i % w] - cx, ys[i / w] - cy);
                        *v += (-(dx * dx + dy * dy) / s).exp();
                    }
                }
            }
            Kind::Cross => {
                let len = self.arm_length as f32;
                let wid = self.arm_width.unwrap_or(2.0 / h.min(w) as f64) as f32;
                for (i, v) in m.iter_mut().enumerate() {
                    let on = corners.iter().any(|&(cx, cy)| {
                        let (dx, dy) = ((xs[i % w] - cx).abs(), (ys[i / w] - cy).abs());
                        (dx <= len && dy <= wid) || (dy <= len && dx <= wid)
                    });
                    if on {
                        *v = 1.0;
                    }
                }
            }
        }
        let top = m.iter().copied().fold(f32::MIN, f32::max).max(1e-8);
        m.iter_mut().for_each(|v| *v /= top);
        m
    }

    /// `1 - marker_mask`, the anatomy support the twin's magic angle stage is restricted to.
    pub fn foreground(&self, h: usize, w: usize) -> Vec<f32> {
        let t = self.template(h, w);
        let cut = 0.01 * t.iter().fold(0f32, |a, &v| a.max(v.abs()));
        t.iter().map(|&v| 1.0 - f32::from(v.abs() > cut)).collect()
    }
}

fn q75(v: &[f32], threads: usize) -> Result<f32> {
    quantile_torch_threads(v, Q, CAP, threads)
}

fn mags(x: &[C32], threads: usize) -> Result<Vec<f32>> {
    let mut m = vec![0f32; x.len()];
    magnitude_threads(x, &mut m, threads)?;
    Ok(m)
}

/// `sqrt(sum_c |x|^2 + 1e-8)` per sample and pixel, `(B, H W)`.
fn rss(x: &[C32], [b, c, h, w]: [usize; 4], threads: usize) -> Result<Vec<f32>> {
    let mut r = vec![0f32; b * h * w];
    rss_eps_threads(x, &[b, c, h * w], 1, 1e-8, &mut r, threads)?;
    Ok(r)
}

/// The embedded image, the prior and the prior's `(B, C)` extent (1 for a shared one).
pub struct Embedded {
    pub joint: Vec<C32>,
    pub prior: Vec<C32>,
    pub prior_bc: [usize; 2],
}

fn scaled(t: &[f32], s: f32) -> Vec<C32> {
    t.iter().map(|&v| C32::new(v * s, 0.0)).collect()
}

/// `embedder(anatomy[, coil_sensitivities])` on `(B, C, H, W)`; `coil` is `(Bc, C, H, W)` with
/// `Bc` 1 or B.
pub fn embed(
    spec: &MarkerSpec,
    shape: [usize; 4],
    x: &[C32],
    coil: Option<(&[C32], usize)>,
    threads: usize,
) -> Result<Embedded> {
    let [b, c, h, w] = shape;
    let t = spec.template(h, w);
    let hw = h * w;
    let mut joint = x.to_vec();
    if let Some((s, bc)) = coil.filter(|_| c > 1) {
        let scale = q75(&rss(x, shape, threads)?, threads)? * 2.0;
        let a = scaled(&t, scale);
        for (i, j) in joint.iter_mut().enumerate() {
            let (bi, ci, p) = (i / (c * hw), (i / hw) % c, i % hw);
            let sv = s[((if bc == 1 { 0 } else { bi }) * c + ci) * hw + p];
            *j += C32::new(a[p].re * sv.re, a[p].re * sv.im);
        }
        return Ok(Embedded {
            joint,
            prior: a,
            prior_bc: [1, 1],
        });
    }
    if c > 1 {
        let m = mags(x, threads)?;
        let scales = m
            .chunks(hw)
            .map(|row| Ok(q75(row, 1)? * 2.0))
            .collect::<Result<Vec<f32>>>()?;
        for (i, j) in joint.iter_mut().enumerate() {
            *j += C32::new(t[i % hw] * scales[i / hw], 0.0);
        }
        let (prior, prior_bc) = if spec.per_channel_prior {
            let mut p = Vec::with_capacity(b * c * hw);
            for s in &scales {
                p.extend(scaled(&t, *s));
            }
            (p, [b, c])
        } else {
            let mean = scales.iter().sum::<f32>() / scales.len() as f32;
            (scaled(&t, mean), [1, 1])
        };
        return Ok(Embedded {
            joint,
            prior,
            prior_bc,
        });
    }
    let scale = q75(&mags(x, threads)?, threads)? * 2.0;
    let a = scaled(&t, scale);
    for (i, j) in joint.iter_mut().enumerate() {
        *j += a[i % hw];
    }
    Ok(Embedded {
        joint,
        prior: a,
        prior_bc: [1, 1],
    })
}
