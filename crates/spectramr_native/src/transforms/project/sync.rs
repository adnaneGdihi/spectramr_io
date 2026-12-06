//! `PhysicsSynchronization` (`data/transforms/physics_sync.py:19`): `kspace_key` becomes
//! `fft2c(source)` of the `(C, H, W, D)` source, Re/Im-interleaved per coil as `(2C, H, W, D)`
//! (`complex_to_channel_stacked(dim=0)`), with the source's affine.
//!
//! The source computes as the owner's `complex_working`: complex as is, float64 in complex128,
//! float32 and the integer dtypes in complex64; float16 raises the owner's message. FFTs agree
//! with torch to rounding. Peak memory: one complex copy of the source and the stacked output.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::fft::{Dir, FftReal, fft2c};
use super::super::super::kernels::math::Real;
use super::super::super::sample::array::{Array, PlaneElem};
use super::super::super::sample::cast::{ToFloat, real_to_complex};
use super::super::super::sample::image::{Domain, Image, Kind};
use super::super::super::sample::layout::complex_to_channel_stacked;
use super::super::super::sample::subject::{Entry, Subject};
use super::super::stage::{Stage, StageCtx};
use num_complex::Complex;

pub struct PhysicsSynchronization {
    pub source_key: String,
    pub kspace_key: String,
}

fn stacked<T: Real + FftReal + PlaneElem>(
    z: Vec<Complex<T>>,
    sh: &[usize],
    t: usize,
) -> Result<Array<'static>> {
    let mut k = z;
    fft2c(&mut k, (sh[1], sh[2], sh[3]), Dir::Forward, t)?;
    let mut out = vec![T::ZERO; 2 * k.len()];
    let shape = complex_to_channel_stacked(&k, sh, 0, &mut out)?;
    Array::owned(&shape, out)
}

/// The owner's `complex_working` of a real source: complex64, as torch's `.to(complex64)`.
fn widened<S: ToFloat + PlaneElem>(x: &Array<'_>) -> Result<Vec<Complex<f32>>> {
    Ok(real_to_complex(x.view::<S>()?))
}

impl Stage for PhysicsSynchronization {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        if !s.contains(&self.source_key) {
            let mut names: Vec<String> =
                s.images(false).iter().map(|(n, _)| n.to_string()).collect();
            names.sort();
            return Err(Error::Key(format!(
                "PhysicsSynchronization: source key '{}' is not in the subject (images: {}).",
                self.source_key,
                super::super::super::sample::pyrepr::list(&names)
            )));
        }
        let src = s.image(&self.source_key)?;
        let (x, t) = (src.data(), ctx.threads);
        let sh = x.shape().to_vec();
        let out = match x.dtype() {
            DType::C64 => stacked(x.view::<Complex<f32>>()?.to_vec(), &sh, t)?,
            DType::C128 => stacked(x.view::<Complex<f64>>()?.to_vec(), &sh, t)?,
            DType::F64 => stacked(real_to_complex::<f64, f64>(x.view::<f64>()?), &sh, t)?,
            DType::F32 => stacked(widened::<f32>(x)?, &sh, t)?,
            DType::U8 => stacked(widened::<u8>(x)?, &sh, t)?,
            DType::I16 => stacked(widened::<i16>(x)?, &sh, t)?,
            DType::U16 => stacked(widened::<u16>(x)?, &sh, t)?,
            DType::I32 => stacked(widened::<i32>(x)?, &sh, t)?,
            d => {
                return Err(Error::Type(format!(
                    "PhysicsSynchronization computes in float32 or float64 and got torch.{}, a \
                     held precision. A loader chain lifts held data at its entry; called on its \
                     own, lift it first.",
                    d.name()
                )));
            }
        };
        let image = Image::new(out, Some(*src.affine()), Kind::Scalar, Domain::Image)?;
        s.insert(self.kspace_key.clone(), Entry::Image(image));
        Ok(())
    }
}
