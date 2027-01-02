//! An image in the layout a degradation kernel reads, for every stage that runs one: slices
//! `(D, C, PE, RO)`, or one volume `(1, C, D, PE, RO)`, permuted from the subject's `(C, W, H, D)`
//! and back. The permutes are bitwise. Peak memory: the canonical input and output, one copy each.

use super::super::super::core::dtype::{DType, Sample};
use super::super::super::core::error::{Error, Result};
use super::super::super::core::shape::permuted_shape;
use super::super::super::degrade::inputs::{Input, Values};
use super::super::super::degrade::{Data, DataMut};
use super::super::super::kernels::math::permute::permute_threads;
use super::super::super::sample::array::Array;
use super::super::super::sample::layout::{PeAxis, TensorLayout, perm};
use super::super::promote::{Work, working};
use super::operator_sim::complex_as;
use num_complex::Complex;

/// The layout a kernel reads: which in-plane axis is phase-encode, and whether the slices run
/// each on their own or as one volume.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub pe_w: bool,
    pub volume: bool,
}

impl Layout {
    /// The permutation of `(C, W, H, D)` into this layout.
    fn perm(self) -> [usize; 4] {
        let pe = if self.pe_w { PeAxis::W } else { PeAxis::H };
        let [d, c, pe, ro] = perm(TensorLayout::Tio, TensorLayout::Canonical, pe);
        if self.volume {
            [c, d, pe, ro]
        } else {
            [d, c, pe, ro]
        }
    }

    /// `(W, H, D)` sizes as `(slice, pe, ro)`.
    pub fn voxel<T: Copy>(self, [w, h, d]: [T; 3]) -> [T; 3] {
        if self.pe_w { [d, w, h] } else { [d, h, w] }
    }

    /// `(D, C, PE, RO)`, or `(C, D, PE, RO)` of a volume, for an image of `dims`.
    pub fn shape(self, dims: [usize; 4]) -> [usize; 4] {
        self.perm().map(|p| dims[p])
    }

    /// `src` `(C, W, H, D)` of `dims` in this layout.
    pub(super) fn there<T: Sample + Send + Sync + Default>(
        self,
        src: &[T],
        dims: &[usize],
        threads: usize,
    ) -> Result<Vec<T>> {
        let mut out = vec![T::default(); src.len()];
        permute_threads(src, dims, &self.perm(), &mut out, threads)?;
        Ok(out)
    }

    /// The inverse of [`Layout::there`]; `dims` are the image's.
    pub(super) fn back<T: Sample + Send + Sync + Default>(
        self,
        src: &[T],
        dims: &[usize],
        threads: usize,
    ) -> Result<Vec<T>> {
        let p = self.perm();
        let mut inverse = [0; 4];
        p.iter().enumerate().for_each(|(i, &a)| inverse[a] = i);
        let mut out = vec![T::default(); src.len()];
        permute_threads(src, &permuted_shape(dims, &p)?, &inverse, &mut out, threads)?;
        Ok(out)
    }
}

/// The `(C, W, H, D)` of `x`, which `who` reads as `image`.
pub fn dims_of(x: &Array<'_>, who: &str, image: &str) -> Result<[usize; 4]> {
    <[usize; 4]>::try_from(x.shape()).map_err(|_| {
        Error::Value(format!(
            "{who} reads a (C, W, H, D) image; {image} has shape {:?}",
            x.shape()
        ))
    })
}

/// `run` on `x` in `layout`, its answer in `x`'s own shape: a complex64 image, or a float32
/// magnitude (`run` gives `|y|`, so a negative value is refused).
pub fn on_canon(
    x: &Array<'_>,
    layout: Layout,
    (who, image): (&str, &str),
    threads: usize,
    run: impl FnOnce(Data<'_>, DataMut<'_>) -> Result<()>,
) -> Result<Array<'static>> {
    let sh = x.shape();
    match x.dtype() {
        DType::C64 => {
            let src = layout.there(x.view::<Complex<f32>>()?, sh, threads)?;
            let mut o = vec![Complex::<f32>::default(); src.len()];
            run(Data::Complex(&src), DataMut::Complex(&mut o))?;
            Array::owned(sh, layout.back(&o, sh, threads)?)
        }
        DType::F32 => {
            let v = x.view::<f32>()?;
            if v.iter().any(|&a| a < 0.0) {
                return Err(Error::Value(format!(
                    "{who}: {image} has negative values, so it is not a magnitude image (a \
                     signed normalization ran before this transform?); the degradation returns \
                     |x|."
                )));
            }
            let src = layout.there(v, sh, threads)?;
            let mut o = vec![0f32; src.len()];
            run(Data::Real(&src), DataMut::Real(&mut o))?;
            Array::owned(sh, layout.back(&o, sh, threads)?)
        }
        dt => Err(Error::Type(format!(
            "{who} on the plane takes a complex64 or float32 image, not torch.{}",
            dt.name()
        ))),
    }
}

/// The values of `a` as a degradation input holds them.
fn values(a: &Array<'_>) -> Result<Values> {
    Ok(match a.dtype() {
        DType::C64 | DType::C128 => Values::Complex(complex_as(a)?),
        dt => Values::Real(match working(dt, a.bytes(), true)? {
            Work::F32(v) => v.iter().map(|&x| f64::from(x)).collect(),
            Work::F64(v) => v.to_vec(),
        }),
    })
}

/// The array `a` as the input `name`, as it is.
pub fn input_of(name: &str, a: &Array<'_>) -> Result<Input> {
    Ok(Input {
        name: name.to_owned(),
        shape: a.shape().to_vec(),
        values: values(a)?,
    })
}

/// The subject image `a`, a map on the grid of an image, as the input `name` in `layout`.
pub fn map_of(name: &str, a: &Array<'_>, layout: Layout, threads: usize) -> Result<Input> {
    let sh = a.shape();
    let mut shape = layout
        .shape(dims_of(a, "a degradation input", name)?)
        .to_vec();
    if layout.volume {
        shape.insert(0, 1);
    }
    Ok(Input {
        name: name.to_owned(),
        shape,
        values: match values(a)? {
            Values::Real(v) => Values::Real(layout.there(&v, sh, threads)?),
            Values::Complex(v) => Values::Complex(layout.there(&v, sh, threads)?),
            Values::None => Values::None,
        },
    })
}
