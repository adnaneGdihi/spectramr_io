//! `RetrospectiveImageUndersampling` (`data/transforms/image_undersampling.py:32`): `input`
//! replaced by `|ifft2c(mask * fft2c(input))|`, through `kernels::fft` (centred, axes H and W),
//! the mask built by [`generate`](crate::masks::generator::generate) for every `MaskType` the owner offers.
//!
//! The owner's mask is `MaskGenerator().generate_mask(mask_type, ...)`, fixed per shape. Its
//! random types draw from NumPy's MT19937 with seed 42 (`sle_kappa` from torch's global
//! generator); here they draw from a Philox stream of seed 42, also fixed per shape, so those
//! geometries match the owner's in distribution only, and a replayed `mask` (op
//! `RetrospectiveImageUndersampling`) replaces the draw with the owner's `(h, w)` mask (parity;
//! no counter draw on either path). float32 and float64 images are undersampled in their precision
//! (complex64 / complex128 k-space, as `fft2c`), through `kernels::fft::fft2c` in place; FFTs
//! agree with torch to rounding. Peak memory: one complex copy of `input` and the real output.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::fft::{Dir, FftReal, fft2c};
use super::super::super::kernels::math::Real;
use super::super::super::kernels::math::elementwise::magnitude_threads;
use super::super::super::masks::generator::generate;
use super::super::super::rng::Stream;
use super::super::super::sample::array::{Array, PlaneElem};
use super::super::super::sample::pyrepr;
use super::super::super::sample::subject::Subject;
use super::super::stage::{Stage, StageCtx, put};
use num_complex::Complex;

pub const MASK_SEED: u64 = 42;

pub struct ImageUndersampling {
    pub acceleration: f64,
    pub center_fraction: f64,
    pub mask_type: String,
    pub image_key: String,
}

/// The op a replayed `(h, w)` mask is injected under (role `mask`).
pub const UNDERSAMPLE: &str = "RetrospectiveImageUndersampling";

impl ImageUndersampling {
    /// The `(h, w)` mask: the replayed one (nonzero bins kept), else the fixed per-shape draw.
    fn mask(&self, given: Option<&[u8]>, h: usize, w: usize) -> Result<Vec<u8>> {
        match given {
            Some(m) if m.len() == h * w => Ok(m.to_vec()),
            Some(m) => Err(Error::Value(format!(
                "a given mask of {} bins for {h}x{w}",
                m.len()
            ))),
            None => {
                let s = Stream::from_owner_seed(MASK_SEED);
                let (r, cf) = (self.acceleration, self.center_fraction);
                generate(&self.mask_type, h, w, r, cf, &s)
            }
        }
    }

    fn run<T: Real + FftReal + PlaneElem>(
        &self,
        src: &[T],
        sh: &[usize],
        given: Option<&[u8]>,
        t: usize,
    ) -> Result<Array<'static>> {
        let (h, w, d) = (sh[1], sh[2], sh[3]);
        let mask = self.mask(given, h, w)?;
        let mut k: Vec<Complex<T>> = src.iter().map(|&v| Complex::new(v, T::ZERO)).collect();
        fft2c(&mut k, (h, w, d), Dir::Forward, t)?;
        for (i, z) in k.iter_mut().enumerate() {
            if mask[i / d % (h * w)] == 0 {
                *z = Complex::new(T::ZERO, T::ZERO);
            }
        }
        fft2c(&mut k, (h, w, d), Dir::Inverse, t)?;
        let mut mag = vec![T::ZERO; k.len()];
        magnitude_threads(&k, &mut mag, t)?;
        Array::owned(sh, mag)
    }
}

impl Stage for ImageUndersampling {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        if !s.contains(&self.image_key) {
            let keys: Vec<String> = s.sorted_keys().into_iter().map(str::to_string).collect();
            return Err(Error::Key(format!(
                "RetrospectiveImageUndersampling: subject has no '{}' key to undersample (keys: {})",
                self.image_key,
                pyrepr::list(&keys)
            )));
        }
        if self.acceleration == 1.0 {
            return Ok(());
        }
        // The fresh mask is keyed off the counter, so the replayed one stands for no draw.
        let given: Option<Vec<u8>> = ctx
            .replayed_as::<Vec<f64>>(UNDERSAMPLE, "mask", 0)?
            .map(|m| m.into_iter().map(|x| u8::from(x != 0.0)).collect());
        let given = given.as_deref();
        let x = s.image(&self.image_key)?.data();
        let t = ctx.threads;
        let out = match x.dtype() {
            DType::F32 => self.run(x.view::<f32>()?, x.shape(), given, t)?,
            DType::F64 => self.run(x.view::<f64>()?, x.shape(), given, t)?,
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
