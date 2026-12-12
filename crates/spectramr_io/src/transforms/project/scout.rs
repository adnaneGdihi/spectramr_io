//! `ScoutAcquisitionTransform` (`data/transforms/scout_acquisition.py:44`): for each present key,
//! a copy of its image (class, affine, metadata) named `scout` (one key) or `scout_<key>`, whose
//! data keeps only the centred `scout_resolution` window of k-space over axes `H` and `W`
//! (`x0 = (H - sx) // 2`).
//!
//! `domain = "kspace"`: the data are k-space; everything outside the window is zeroed, bitwise in
//! any dtype. `domain = "image"`: `ifft2c(window(fft2c(x)))`, a complex result (complex64, or
//! complex128 for float64), FFTs to torch's rounding; a real input is promoted as
//! `torch.complex(x, 0)`, so only float32 and float64 are read. Peak memory: one output the size of
//! the image (complex in the image domain), transformed in place.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::fft::{Dir, FftReal, fft2c};
use super::super::super::kernels::math::Real;
use super::super::super::sample::array::{Array, PlaneElem};
use super::super::super::sample::cast::real_to_complex;
use super::super::super::sample::pyrepr;
use super::super::super::sample::subject::{Entry, Subject};
use super::super::stage::{Stage, StageCtx};
use num_complex::Complex;

pub struct ScoutAcquisition {
    pub resolution: (usize, usize),
    pub image_domain: bool,
    pub keys: Vec<String>,
}

impl ScoutAcquisition {
    fn window(&self, h: usize, w: usize) -> (usize, usize) {
        ((h - self.resolution.0) / 2, (w - self.resolution.1) / 2)
    }

    /// `x` zeroed outside the window, in its own bytes.
    fn kspace(&self, x: &Array<'_>) -> Result<Array<'static>> {
        let sh = x.shape();
        let (h, w, d, n) = (sh[1], sh[2], sh[3], x.itemsize());
        let (x0, y0) = self.window(h, w);
        let (sx, sy) = self.resolution;
        let mut out = Array::zeros_of(x.dtype(), sh)?;
        let (src, dst) = (x.bytes(), out.bytes_mut()?);
        for c in 0..sh[0] {
            for i in x0..x0 + sx {
                let a = (((c * h + i) * w + y0) * d) * n;
                let len = sy * d * n;
                dst[a..a + len].copy_from_slice(&src[a..a + len]);
            }
        }
        Ok(out)
    }

    fn image<T: Real + FftReal + PlaneElem>(
        &self,
        z: Vec<Complex<T>>,
        sh: &[usize],
        t: usize,
    ) -> Result<Array<'static>>
    where
        Complex<T>: PlaneElem,
    {
        let (h, w, d) = (sh[1], sh[2], sh[3]);
        let (x0, y0) = self.window(h, w);
        let (sx, sy) = self.resolution;
        let mut k = z;
        fft2c(&mut k, (h, w, d), Dir::Forward, t)?;
        for (q, v) in k.iter_mut().enumerate() {
            let (i, j) = (q / (w * d) % h, q / d % w);
            if !(x0..x0 + sx).contains(&i) || !(y0..y0 + sy).contains(&j) {
                *v = Complex::new(T::ZERO, T::ZERO);
            }
        }
        fft2c(&mut k, (h, w, d), Dir::Inverse, t)?;
        Array::owned(sh, k)
    }

    fn scout(&self, x: &Array<'_>, t: usize) -> Result<Array<'static>> {
        let sh = x.shape();
        let (sx, sy) = self.resolution;
        if sx > sh[1] || sy > sh[2] {
            return Err(Error::Value(format!(
                "scout_resolution {} larger than input spatial dims ({}, {})",
                pyrepr::tuple(&[sx as f64, sy as f64], true),
                sh[1],
                sh[2]
            )));
        }
        if !self.image_domain {
            return self.kspace(x);
        }
        match x.dtype() {
            DType::C64 => self.image(x.view::<Complex<f32>>()?.to_vec(), sh, t),
            DType::C128 => self.image(x.view::<Complex<f64>>()?.to_vec(), sh, t),
            DType::F32 => self.image(real_to_complex::<f32, f32>(x.view()?), sh, t),
            DType::F64 => self.image(real_to_complex::<f64, f64>(x.view()?), sh, t),
            d => Err(Error::Type(format!(
                "ScoutAcquisitionTransform promotes float32 or float64 to complex, not {}",
                d.name()
            ))),
        }
    }
}

impl Stage for ScoutAcquisition {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        for key in &self.keys {
            if !s.contains(key) {
                continue;
            }
            let mut copy = s.image(key)?.clone();
            let mut data = self.scout(copy.data(), ctx.threads)?;
            data.canonical_nan();
            copy.set_data(data)?;
            let name = if self.keys.len() == 1 {
                "scout".to_string()
            } else {
                format!("scout_{key}")
            };
            s.insert(name, Entry::Image(copy));
        }
        Ok(())
    }
}
