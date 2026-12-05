//! `RetrospectiveImageUndersampling` (`data/transforms/image_undersampling.py:32`): `input`
//! replaced by `|ifft2c(mask * fft2c(input))|`, through `kernels::fft` (centred, axes H and W),
//! the mask built by [`mask_gen`](super::mask_gen) for every `MaskType` the owner offers.
//!
//! The owner's mask is `MaskGenerator().generate_mask(mask_type, ...)`, fixed per shape. Its
//! random types draw from NumPy's MT19937 with seed 42 (`sle_kappa` from torch's global
//! generator); here they draw from a Philox stream of seed 42, also fixed per shape, so those
//! geometries match the owner's in distribution only and `mask` replaces the draw with the
//! owner's `(h, w)` mask (parity). float32 and float64 images are undersampled in their precision
//! (complex64 / complex128 k-space, as `fft2c`), on `project::planes`; FFTs agree with torch to
//! rounding. Peak memory: one complex copy of `input` and two real ones.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::fft::FftReal;
use super::super::super::kernels::math::Real;
use super::super::super::rng::Stream;
use super::super::super::sample::array::{Array, PlaneElem};
use super::super::super::sample::pyrepr;
use super::super::super::sample::subject::Subject;
use super::super::stage::{Stage, StageCtx, put};
use super::mask_gen::generate;
use super::planes::{fft2c, from_planes, to_planes};
use num_complex::Complex;

const MASK_SEED: u64 = 42;

pub struct ImageUndersampling {
    pub acceleration: f64,
    pub center_fraction: f64,
    pub mask_type: String,
    pub image_key: String,
    /// The owner's `(h, w)` mask, replacing the draw (parity).
    pub given: Option<Vec<u8>>,
}

impl ImageUndersampling {
    /// The `(h, w)` mask.
    fn mask(&self, h: usize, w: usize) -> Result<Vec<u8>> {
        match &self.given {
            Some(m) if m.len() == h * w => Ok(m.clone()),
            Some(m) => Err(Error::Value(format!(
                "a given mask of {} bins for {h}x{w}",
                m.len()
            ))),
            None => {
                let s = Stream::from_seed(MASK_SEED);
                let (r, cf) = (self.acceleration, self.center_fraction);
                generate(&self.mask_type, h, w, r, cf, &s)
            }
        }
    }

    fn run<T: Real + FftReal + PlaneElem>(
        &self,
        src: &[T],
        sh: &[usize],
        t: usize,
    ) -> Result<Array<'static>> {
        let (c, h, w, d) = (sh[0], sh[1], sh[2], sh[3]);
        let mask = self.mask(h, w)?;
        let units = [c, d, h, w];
        let mut k: Vec<Complex<T>> = to_planes(src, sh, t)?
            .iter()
            .map(|&v| Complex::new(v, T::ZERO))
            .collect();
        fft2c(&mut k, units, true, t)?;
        for (plane, z) in k.iter_mut().enumerate() {
            if mask[plane % (h * w)] == 0 {
                *z = Complex::new(T::ZERO, T::ZERO);
            }
        }
        fft2c(&mut k, units, false, t)?;
        let mag: Vec<T> = k.iter().map(|z| <T as Real>::hypot(z.re, z.im)).collect();
        Array::owned(sh, from_planes(&mag, units, t)?)
    }
}

impl Stage for ImageUndersampling {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        if !s.contains(&self.image_key) {
            let mut keys: Vec<String> = s.keys().map(str::to_string).collect();
            keys.sort();
            return Err(Error::Key(format!(
                "RetrospectiveImageUndersampling: subject has no '{}' key to undersample (keys: {})",
                self.image_key,
                pyrepr::list(&keys)
            )));
        }
        if self.acceleration == 1.0 {
            return Ok(());
        }
        let x = s.image(&self.image_key)?.data();
        let out = match x.dtype() {
            DType::F32 => self.run(x.view::<f32>()?, x.shape(), ctx.threads)?,
            DType::F64 => self.run(x.view::<f64>()?, x.shape(), ctx.threads)?,
            d => {
                return Err(Error::Type(format!(
                    "RetrospectiveImageUndersampling on the plane reads a float32 or float64 \
                     magnitude image, not {}",
                    d.name()
                )));
            }
        };
        put(s, &self.image_key, out)
    }
}
