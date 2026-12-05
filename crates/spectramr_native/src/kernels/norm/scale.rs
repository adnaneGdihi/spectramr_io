//! The k-space scale of `KSpaceNormalizationSpec.compute_scale`, by `scale_domain`: `kspace` (a
//! quantile of the magnitude, `stats.rs`), and `image`, `acs`, `acs_window`, which are the
//! `kspace_image_domain_scale` of the k-space with everything outside the ACS band or window
//! zeroed: `ifft2c` per coil (`kernels::fft`, `Centred`), the coil RSS with `eps` under the root
//! (`reduce::rss_eps_threads`; one coil: `|x|`), then `clamp(robust_quantile(rss, q), min=eps)`.
//!
//! Input: complex64 `(c, n, h, w)`, coils first, `n` the stacked rest the owner's `movedim`
//! leaves; the caller moves the axes. Peak memory: a copy of the k-space and `n h w` floats.

use super::super::super::core::error::{Error, Result};
use super::super::fft::{self, Conv, Dir};
use super::super::math::elementwise::magnitude_threads;
use super::super::math::reduce::rss_eps_threads;
use super::stats::quantile_scale;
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
    fn holds(&self, r: usize, c: usize) -> bool {
        match self {
            Keep::All => true,
            Keep::Rows(b) => b.contains(&r),
            Keep::Cols(b) => b.contains(&c),
            Keep::Window(a, b) => a.contains(&r) && b.contains(&c),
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
    let mut buf: Vec<Complex32> = k
        .iter()
        .enumerate()
        .map(|(i, &z)| {
            if keep.holds(i / w % h, i % w) {
                z
            } else {
                Complex32::new(0.0, 0.0)
            }
        })
        .collect();
    fft::transform_threads(
        None,
        &mut buf,
        &[c * n, h, w],
        &[1, 2],
        Dir::Inverse,
        Conv::Centred,
        threads,
    )?;
    let mut rss = vec![0f32; n * h * w];
    if c > 1 {
        rss_eps_threads(&buf, &[c, n * h * w], 0, eps as f32, &mut rss, threads)?;
    } else {
        magnitude_threads(&buf, &mut rss, threads)?;
    }
    quantile_scale(&rss, q, eps, threads)
}
