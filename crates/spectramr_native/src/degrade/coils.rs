//! Coil axes on 2-D k-space: D50 `coil_dropout` (`catalogue/receive_adc.py`, `SLICE_2D`), through
//! the coil-selection kernels of `coils/dropout.rs`.
//!
//! `n_drop = min(ceil(θ f C - 1e-9), C // 2)` coils die: `full` zeroes them, `partial` zeroes
//! their k-space lines from `first` on and returns the `ifft2c` (acquisition order is `ky`, the
//! order of the geometry the 2-D kernel resolves); the other coils are `x` untouched. θ = 0
//! returns `x` after the options are validated.
//!
//! Draws: the owner's `rand` is `C + 1` float32 uniforms per sample, the `n_drop` smallest of the
//! first `C` die and `first = floor(u_C H)`. Natively a per-sample permutation's first `n_drop`
//! coils die and `first` is uniform in `[0, H)` (`d50_dead_stream`): equal in distribution, and
//! the dead set is nested in θ.
//!
//! Equivalence given the owner's draws: `full` is bitwise; `partial` is the FFT pair against
//! torch's (`FFT_RTOL` in the tests). Peak memory: in place, plus the FFT's per-thread tiles.

use super::super::coils::dropout::{d50_dead_from, d50_dead_stream, d50_n_drop};
use super::super::core::error::{Error, Result};
use super::super::kernels::fft::{Conv, Dir, transform_threads};
use super::{Applied, C32, Ctx};

fn plane_fft(plane: &mut [C32], h: usize, w: usize, dir: Dir, threads: usize) -> Result<()> {
    transform_threads(
        None,
        plane,
        &[1, h, w],
        &[1, 2],
        dir,
        Conv::Centred,
        threads,
    )
}

pub(super) fn coil_dropout(ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    let partial = match ctx.opt_str("mode", "full")? {
        "full" => false,
        "partial" => true,
        m => {
            return Err(Error::Value(format!(
                "coil_dropout mode must be one of ('full', 'partial'), got '{m}'"
            )));
        }
    };
    let [b, c, h, w] = ctx.shape;
    if let Some(n) = ctx.opt_count("n_coils")?
        && n != c
    {
        return Err(Error::Value(format!(
            "the scanner profile declares n_coils={n} but the input has {c} channels"
        )));
    }
    let n_drop = d50_n_drop(ctx.theta, ctx.opt("max_fraction", 0.5)?, c)?;
    if ctx.theta <= 0.0 {
        return Ok(Applied::Identity);
    }
    let given = ctx.draws.take("rand");
    if let Some(u) = given
        && u.len() != b * (c + 1)
    {
        return Err(Error::Value(format!(
            "draw \"rand\" has {} values, want {}",
            u.len(),
            b * (c + 1)
        )));
    }
    let plane = h * w;
    let mut dead = vec![false; c];
    for (s, sample) in buf.chunks_mut(c * plane).enumerate() {
        let first = match given {
            Some(u) => d50_dead_from(&u[s * (c + 1)..(s + 1) * (c + 1)], n_drop, h, &mut dead)?,
            None => d50_dead_stream(&ctx.stream, s as u64, n_drop, h, &mut dead)?,
        };
        for (p, _) in sample.chunks_mut(plane).zip(&dead).filter(|(_, d)| **d) {
            if !partial {
                p.fill(C32::new(0.0, 0.0));
                continue;
            }
            plane_fft(p, h, w, Dir::Forward, ctx.threads)?;
            p[first.min(h) * w..].fill(C32::new(0.0, 0.0));
            plane_fft(p, h, w, Dir::Inverse, ctx.threads)?;
        }
    }
    Ok(Applied::Done)
}
