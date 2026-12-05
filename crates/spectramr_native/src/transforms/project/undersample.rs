//! `RetrospectiveImageUndersampling` (`data/transforms/image_undersampling.py:32`): `input`
//! replaced by `|ifft2c(mask * fft2c(input))|`, through `kernels::fft` (centred, axes H and W)
//! and `masks::line_sets::LinePlan::cartesian_lines` expanded along H (`masks::rules::set_line`).
//!
//! The owner's mask is `MaskGenerator().generate_mask(cartesian_lines, ...)`: fixed per shape,
//! its outer lines drawn by NumPy's MT19937 with seed 42. Here the lines are drawn from a Philox
//! stream of seed 42, also fixed per shape (one mask for every subject, as the owner's), so the
//! geometry matches the owner's in distribution only; `lines` replaces the draw with the owner's
//! (parity). Only `cartesian_lines` is ported; another mask type raises naming it.
//! FFTs agree with torch to float32 rounding. Peak memory: two complex copies of `input`.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::fft::{Conv, Dir, transform_threads};
use super::super::super::masks::line_sets::LinePlan;
use super::super::super::masks::rules::set_line;
use super::super::super::rng::Stream;
use super::super::super::sample::array::Array;
use super::super::super::sample::subject::Subject;
use super::super::stage::{Stage, StageCtx, put};
use num_complex::Complex;

const MASK_SEED: u64 = 42;

pub struct ImageUndersampling {
    pub acceleration: f64,
    pub center_fraction: f64,
    pub decay_power: f64,
    pub image_key: String,
    /// The owner's drawn outer lines, replacing the draw (parity).
    pub lines: Option<Vec<i64>>,
}

impl ImageUndersampling {
    /// The `(h, w)` mask, sampled rows set.
    fn mask(&self, h: usize, w: usize) -> Result<Vec<u8>> {
        let plan =
            LinePlan::cartesian_lines(h, self.center_fraction, self.acceleration, self.decay_power);
        let mut rows = vec![0u8; h];
        match &self.lines {
            Some(l) => plan.lines_with(l, &mut rows)?,
            None => plan.lines_into(&plan.draw(&Stream::from_seed(MASK_SEED), 0)?, &mut rows)?,
        }
        let mut mask = vec![0u8; h * w];
        for (r, &on) in rows.iter().enumerate() {
            if on != 0 {
                set_line(&mut mask, h, w, true, r, 1);
            }
        }
        Ok(mask)
    }
}

impl Stage for ImageUndersampling {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        if !s.contains(&self.image_key) {
            let mut keys: Vec<String> = s.keys().map(str::to_string).collect();
            keys.sort();
            let shown: Vec<String> = keys.iter().map(|k| format!("'{k}'")).collect();
            return Err(Error::Key(format!(
                "RetrospectiveImageUndersampling: subject has no '{}' key to undersample (keys: [{}])",
                self.image_key,
                shown.join(", ")
            )));
        }
        if self.acceleration == 1.0 {
            return Ok(());
        }
        let x = s.image(&self.image_key)?.data();
        if x.dtype() != DType::F32 {
            return Err(Error::Type(format!(
                "RetrospectiveImageUndersampling reads a float32 magnitude image, not {}",
                x.dtype().name()
            )));
        }
        let sh = x.shape().to_vec();
        let (h, w, d) = (sh[1], sh[2], sh[3]);
        let mask = self.mask(h, w)?;
        let mut k: Vec<Complex<f32>> = x
            .view::<f32>()?
            .iter()
            .map(|&v| Complex::new(v, 0.0))
            .collect();
        transform_threads(
            None,
            &mut k,
            &sh,
            &[1, 2],
            Dir::Forward,
            Conv::Centred,
            ctx.threads,
        )?;
        for (i, z) in k.iter_mut().enumerate() {
            if mask[(i / d) % (h * w)] == 0 {
                *z = Complex::new(0.0, 0.0);
            }
        }
        transform_threads(
            None,
            &mut k,
            &sh,
            &[1, 2],
            Dir::Inverse,
            Conv::Centred,
            ctx.threads,
        )?;
        let out: Vec<f32> = k.iter().map(|z| z.norm()).collect();
        put(s, &self.image_key, Array::owned(&sh, out)?)
    }
}
