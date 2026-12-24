//! `KSpaceTruncation` (`data/transforms/kspace_truncation.py:65`): every image's in-plane grid
//! `(H, W)` cut to `size` by keeping the centred k-space window `[n//2 - k//2, +k)`.
//!
//! - k-space (`kspace_dataset` and a name of `KSPACE_KEYS`): the window itself,
//!   cut bitwise in any dtype (`stage::crop_pad::cropped`);
//! - a label map otherwise raises the owner's message;
//! - any other image: `ifft2c(window(fft2c(x))) * sqrt(kh kw / (H W))` through `kernels::fft`, in
//!   complex64 (complex128 for float64), the real part kept for real data. FFTs agree with torch
//!   to rounding. Integer and float16 images are refused (a plane choice; the owner casts the
//!   result back to an integer dtype, or raises for float16).
//!
//! Each affine's first two columns scale by `H / kh` and `W / kw`. `native_matrix` (int64) is
//! the last image's `(H, W)`; a `voxel_spacing_mm` tensor is cast to float32 and scaled by the
//! float32 `(H / kh, W / kw)`, as the owner's. Peak memory: one complex copy of an image and its
//! window.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::geometry::Affine;
use super::super::super::kernels::fft::{Dir, FftReal, fft2c};
use super::super::super::kernels::math::Real;
use super::super::super::kernels::math::axis::centred;
use super::super::super::kernels::math::canon::canon_c;
use super::super::super::kernels::math::elementwise::mul_real;
use super::super::super::sample::array::{Array, PlaneElem};
use super::super::super::sample::cast::cast_real;
use super::super::super::sample::image::Kind;
use super::super::super::sample::subject::{Entry, Subject};
use super::super::stage::crop_pad::cropped;
use super::super::stage::{ItemDesc, Published, Stage, StageCtx};
use num_complex::Complex;

/// `measured_kspace` is masked into `input` later, so it is cut as `input` is.
pub(crate) const KSPACE_KEYS: [&str; 4] = ["input", "target", "kspace", "measured_kspace"];

pub struct KSpaceTruncation {
    pub size: (usize, usize),
    pub kspace_dataset: bool,
}

/// `fft2c` -> centred `(kh, kw)` window -> `ifft2c` -> `* scale` of `(C, H, W, D)` `z`.
fn resampled<T: Real + FftReal>(
    z: Vec<Complex<T>>,
    sh: &[usize],
    (kh, kw): (usize, usize),
    t: usize,
) -> Result<Vec<Complex<T>>>
where
    Complex<T>: PlaneElem,
{
    let (c, h, w, d) = (sh[0], sh[1], sh[2], sh[3]);
    let mut k = z;
    fft2c(&mut k, (h, w, d), Dir::Forward, t)?;
    let (rows, cols) = (centred(h, kh), centred(w, kw));
    let mut cut = Vec::with_capacity(c * d * kh * kw);
    for plane in k.chunks_exact((h * w * d).max(1)) {
        for row in plane.chunks_exact(w * d).skip(rows.start).take(rows.len()) {
            cut.extend_from_slice(&row[cols.start * d..cols.end * d]);
        }
    }
    fft2c(&mut cut, (kh, kw, d), Dir::Inverse, t)?;
    // torch multiplies by the Python float rounded to the tensor's precision (T's own).
    let s = <T as Real>::from_f64(((kh * kw) as f64 / (h * w) as f64).sqrt());
    for z in &mut cut {
        *z = canon_c(mul_real(*z, s));
    }
    Ok(cut)
}

fn image_domain<T: Real + FftReal + PlaneElem>(
    x: &Array<'_>,
    size: (usize, usize),
    t: usize,
) -> Result<Array<'static>>
where
    Complex<T>: PlaneElem,
{
    let sh = x.shape();
    let out_shape = [sh[0], size.0, size.1, sh[3]];
    if x.dtype().is_complex() {
        let z = x.view::<Complex<T>>()?.to_vec();
        return Array::owned(&out_shape, resampled(z, sh, size, t)?);
    }
    let z = x
        .view::<T>()?
        .iter()
        .map(|&v| Complex::new(v, T::ZERO))
        .collect();
    let re: Vec<T> = resampled(z, sh, size, t)?
        .into_iter()
        .map(|z| z.re)
        .collect();
    Array::owned(&out_shape, re)
}

impl KSpaceTruncation {
    /// `affine` after an in-plane grid `(h, w)` is cut to `size`.
    fn scaled(&self, mut affine: Affine, (h, w): (usize, usize)) -> Affine {
        for row in affine.iter_mut().take(3) {
            row[0] *= h as f64 / self.size.0 as f64;
            row[1] *= w as f64 / self.size.1 as f64;
        }
        affine
    }

    fn truncated(&self, name: &str, x: &Array<'_>, kind: Kind, t: usize) -> Result<Array<'static>> {
        let (h, w) = (x.shape()[1], x.shape()[2]);
        let (kh, kw) = self.size;
        if self.kspace_dataset && KSPACE_KEYS.contains(&name) {
            let (a, b) = (centred(h, kh).start, centred(w, kw).start);
            return cropped(x, [a, h - a - kh, b, w - b - kw, 0, 0], t);
        }
        if kind == Kind::Label {
            return Err(Error::Value(format!(
                "image '{name}' is a label map in the image domain, which cannot be \
                 Fourier-resampled; drop it from the subject or the truncation"
            )));
        }
        match x.dtype() {
            DType::F32 | DType::C64 => image_domain::<f32>(x, self.size, t),
            DType::F64 | DType::C128 => image_domain::<f64>(x, self.size, t),
            d => Err(Error::Type(format!(
                "KSpaceTruncation on the plane resamples float32, float64 or complex images, \
                 not {} ('{name}')",
                d.name()
            ))),
        }
    }
}

impl Stage for KSpaceTruncation {
    fn publish(&self, item: &ItemDesc<'_>) -> Result<Published> {
        let affines = item.0.iter().map(|i| {
            let affine = self.scaled(*i.affine, (i.shape[1], i.shape[2]));
            (i.name.to_owned(), affine)
        });
        Ok(Published {
            affines: affines.collect(),
            entries: Vec::new(),
        })
    }

    fn once(&self, _: &ItemDesc<'_>, twins: &[String]) -> Option<String> {
        let cut = |n: &String| self.kspace_dataset && KSPACE_KEYS.contains(&n.as_str());
        let first = cut(&twins[0]);
        (twins.iter().all(|n| cut(n) == first)).then(|| twins[0].clone())
    }

    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        let names: Vec<String> = s.images(false).iter().map(|(n, _)| n.to_string()).collect();
        let (kh, kw) = self.size;
        let mut grid = None;
        for name in &names {
            let img = s.image(name)?;
            let (h, w) = (img.data().shape()[1], img.data().shape()[2]);
            if kh > h || kw > w {
                return Err(Error::Value(format!(
                    "data.sampling.kspace_truncation [{kh}, {kw}] exceeds the in-plane size \
                     [{h}, {w}] of subject image '{name}'"
                )));
            }
            grid = Some((h, w));
            let out = self.truncated(name, img.data(), img.kind, ctx.threads)?;
            let affine = self.scaled(*img.affine(), (h, w));
            let img = s.image_mut(name)?;
            img.set_data(out)?;
            img.set_affine(affine);
        }
        let Some((h, w)) = grid else {
            return Ok(());
        };
        s.insert_array(
            "native_matrix",
            Array::owned(&[2], vec![h as i64, w as i64])?,
            false,
        );
        let spacing = match s.get("voxel_spacing_mm") {
            None => return Ok(()),
            Some(Entry::Array { data, .. }) => data.clone(),
            Some(_) => {
                return Err(Error::Type(
                    "voxel_spacing_mm is not a tensor; KSpaceTruncation scales a tensor".into(),
                ));
            }
        };
        let scale = [(h as f64 / kh as f64) as f32, (w as f64 / kw as f64) as f32];
        if spacing.ndim() > 1 {
            return Err(Error::Unsupported(format!(
                "KSpaceTruncation on the plane scales a 0-d or 1-d voxel_spacing_mm, not {:?}",
                spacing.shape()
            )));
        }
        let v = spacing_f32(&spacing)?;
        if v.len() != 2 && v.len() != 1 {
            return Err(Error::Runtime(format!(
                "The size of tensor a ({}) must match the size of tensor b (2) at non-singleton \
                 dimension 0",
                v.len()
            )));
        }
        let out: Vec<f32> = (0..2).map(|i| v[i.min(v.len() - 1)] * scale[i]).collect();
        s.insert_array("voxel_spacing_mm", Array::owned(&[2], out)?, false);
        Ok(())
    }
}

/// `spacing.to(torch.float32)` of a float or integer tensor, flattened.
fn spacing_f32(a: &Array<'_>) -> Result<Vec<f32>> {
    let mut out = vec![0f32; a.len()];
    match a.dtype() {
        DType::F32 => cast_real(a.view::<f32>()?, &mut out)?,
        DType::F64 => cast_real(a.view::<f64>()?, &mut out)?,
        DType::I64 => cast_real(a.view::<i64>()?, &mut out)?,
        DType::I32 => cast_real(a.view::<i32>()?, &mut out)?,
        d => {
            return Err(Error::Type(format!(
                "voxel_spacing_mm of dtype {} is not scaled on the plane",
                d.name()
            )));
        }
    }
    Ok(out)
}
