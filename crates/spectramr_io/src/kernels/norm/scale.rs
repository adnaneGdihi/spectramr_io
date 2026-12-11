//! The k-space scale of `KSpaceNormalizationSpec.compute_scale`, by `scale_domain`: `kspace` (a
//! quantile of the magnitude, `stats.rs`), and `image`, `acs`, `acs_window`, which are the
//! `kspace_image_domain_scale` of the k-space with everything outside the ACS band or window
//! zeroed: `ifft2c` per coil (`kernels::fft`, `Centred`), the coil RSS with `eps` under the root
//! (`reduce::rss_eps_threads`; one coil: `|x|`), then `clamp(robust_quantile(rss, q), min=eps)`.
//!
//! Input: complex64 `(c, n, h, w)`, coils first, `n` the stacked rest the owner's `movedim`
//! leaves; the caller moves the axes. Peak memory: a copy of the k-space and `n h w` floats.

use super::super::super::core::error::{Error, Result};
use super::super::fft::{self, Dir};
use super::super::math::elementwise::magnitude_threads;
use super::super::math::reduce::rss_eps_threads;
use super::stats::{crop2, quantile_scale};
use num_complex::Complex32;
use std::ops::Range;

/// The k-space kept before the transform: all of it, a band of rows or of columns, or a box.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Keep {
    All,
    Rows(Range<usize>),
    Cols(Range<usize>),
    Window(Range<usize>, Range<usize>),
}

impl Keep {
    #[cfg(test)]
    pub(super) fn holds(&self, r: usize, c: usize) -> bool {
        match self {
            Keep::All => true,
            Keep::Rows(b) => b.contains(&r),
            Keep::Cols(b) => b.contains(&c),
            Keep::Window(a, b) => a.contains(&r) && b.contains(&c),
        }
    }
}

/// `k`'s kept values into `buf` (zeroed), plane by plane, row segment by row segment.
fn kept_into(k: &[Complex32], h: usize, w: usize, keep: &Keep, buf: &mut [Complex32]) {
    let all = 0..usize::MAX;
    let (rows, cols) = match keep {
        Keep::All => (&all, &all),
        Keep::Rows(r) => (r, &all),
        Keep::Cols(b) => (&all, b),
        Keep::Window(r, b) => (r, b),
    };
    let (c0, c1) = (cols.start.min(w), cols.end.min(w));
    for (src, dst) in k.chunks_exact(h * w).zip(buf.chunks_exact_mut(h * w)) {
        for r in rows.start.min(h)..rows.end.min(h) {
            let at = r * w;
            if c0 < c1 {
                dst[at + c0..at + c1].copy_from_slice(&src[at + c0..at + c1]);
            }
        }
    }
}

/// The image-domain scale of `k` `(c, n, h, w)` after keeping `keep`.
#[allow(clippy::too_many_arguments)]
pub fn image_scale(
    k: &[Complex32],
    c: usize,
    n: usize,
    h: usize,
    w: usize,
    keep: &Keep,
    q: f64,
    eps: f64,
    threads: usize,
) -> Result<f32> {
    if c * n * h * w != k.len() || k.is_empty() {
        return Err(Error::Value(format!(
            "{} k-space values for ({c}, {n}, {h}, {w})",
            k.len()
        )));
    }
    let mut buf = vec![Complex32::new(0.0, 0.0); k.len()];
    if *keep == Keep::All {
        fft::fft2c_into(k, &mut buf, (h, w, 1), Dir::Inverse, threads)?;
    } else {
        kept_into(k, h, w, keep, &mut buf);
        fft::fft2c(&mut buf, (h, w, 1), Dir::Inverse, threads)?;
    }
    let mut rss = vec![0f32; n * h * w];
    if c > 1 {
        rss_eps_threads(&buf, &[c, n * h * w], 0, eps as f32, &mut rss, threads)?;
    } else {
        magnitude_threads(&buf, &mut rss, threads)?;
    }
    quantile_scale(&rss, q, eps, threads)
}

/// `_kspace_patch_scale`: the clamped quantile of the magnitude `m` (shape `shape`), cut under
/// `log` and a `center_fraction` to the centred `int(n cf)` patch of axes `axis` and `axis + 1`.
#[allow(clippy::too_many_arguments)]
pub fn patch_scale(
    m: Vec<f32>,
    shape: &[usize],
    axis: usize,
    center_fraction: Option<f64>,
    log: bool,
    q: f64,
    eps: f64,
    threads: usize,
) -> Result<f32> {
    let sample = match center_fraction {
        Some(cf) if log && shape.len() >= axis + 2 => {
            let (h, w) = (shape[axis], shape[axis + 1]);
            let ch = ((h as f64 * cf) as usize).max(1);
            let cw = ((w as f64 * cf) as usize).max(1);
            if ch > h || cw > w {
                return Err(Error::Value(format!(
                    "center_fraction={cf} asks for a {ch}x{cw} centre patch of a {h}x{w} plane; \
                     a fraction in (0, 1] fits"
                )));
            }
            crop2(
                &m,
                shape,
                (axis, axis + 1),
                ((h - ch) / 2, (w - cw) / 2),
                (ch, cw),
            )?
        }
        _ => m,
    };
    quantile_scale(&sample, q, eps, threads)
}
