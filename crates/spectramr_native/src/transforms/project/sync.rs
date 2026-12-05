//! `PhysicsSynchronization` (`data/transforms/physics_sync.py:19`): `kspace_key` becomes
//! `fft2c(source)` of the `(C, H, W, D)` source, Re/Im-interleaved per coil as `(2C, H, W, D)`
//! (`complex_to_channel_stacked(dim=0)`), with the source's affine.
//!
//! The source computes as the owner's `complex_working`: complex as is, float64 in complex128,
//! float32 and the integer dtypes in complex64; float16 raises the owner's message. FFTs agree
//! with torch to rounding. Peak memory: two complex copies of the source.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::fft::FftReal;
use super::super::super::kernels::math::Real;
use super::super::super::sample::array::{Array, PlaneElem};
use super::super::super::sample::image::{Domain, Image, Kind};
use super::super::super::sample::subject::{Entry, Subject};
use super::super::stage::{Stage, StageCtx};
use super::planes::{fft2c, from_planes, to_planes};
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
    let (c, h, w, d) = (sh[0], sh[1], sh[2], sh[3]);
    let mut k = to_planes(&z, sh, t)?;
    fft2c(&mut k, [c, d, h, w], true, t)?;
    let k = from_planes(&k, [c, d, h, w], t)?;
    let block = h * w * d;
    let mut out = Vec::with_capacity(2 * k.len());
    for coil in k.chunks_exact(block.max(1)) {
        out.extend(coil.iter().map(|z| z.re));
        out.extend(coil.iter().map(|z| z.im));
    }
    Array::owned(&[2 * c, h, w, d], out)
}

fn widened<S: Copy + PlaneElem>(x: &Array<'_>, f: impl Fn(S) -> f32) -> Result<Vec<Complex<f32>>> {
    Ok(x.view::<S>()?
        .iter()
        .map(|&v| Complex::new(f(v), 0.0))
        .collect())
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
            DType::F64 => {
                let z = x
                    .view::<f64>()?
                    .iter()
                    .map(|&v| Complex::new(v, 0.0))
                    .collect();
                stacked(z, &sh, t)?
            }
            DType::F32 => stacked(widened::<f32>(x, |v| v)?, &sh, t)?,
            DType::U8 => stacked(widened::<u8>(x, f32::from)?, &sh, t)?,
            DType::I16 => stacked(widened::<i16>(x, f32::from)?, &sh, t)?,
            DType::U16 => stacked(widened::<u16>(x, f32::from)?, &sh, t)?,
            DType::I32 => stacked(widened::<i32>(x, |v| v as f32)?, &sh, t)?,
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
