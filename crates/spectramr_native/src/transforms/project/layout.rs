//! Family 5, pure data movement over the byte gather and permute kernels (bitwise in any dtype):
//! `SlabToChannel` and `SelectMiddleSlice` (`slab_transforms.py`), `ComplexToRealTransform`
//! (`kspace_coil_transforms.py:42`), `_EnsureMinimumSpatialSize` (`minimum_spatial_size.py`) and
//! `CoordinateGridTransform` (`coordinate_grid.py`). Peak memory: one output image at a time.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::shape::permuted_shape;
use super::super::super::kernels::math::Real;
use super::super::super::kernels::math::pad::PadMode;
use super::super::super::kernels::math::permute::permute_threads;
use super::super::super::masks::traj::linspace_f32;
use super::super::super::sample::array::Array;
use super::super::super::sample::image::{Domain, Image};
use super::super::super::sample::layout::complex_to_channel_stacked;
use super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::stage::crop_pad::{cropped, padded};
use super::super::stage::{Stage, StageCtx, put};
use super::bookkeeping::ACQUIRED_EXTENT_KEY;
use num_complex::Complex;

fn typed<const N: usize>(
    x: &Array<'_>,
    perm: &[usize],
    out: &mut Array<'_>,
    t: usize,
) -> Result<()> {
    let src = x.bytes().as_chunks::<N>().0;
    let dst = out.bytes_mut()?.as_chunks_mut::<N>().0;
    permute_threads(src, x.shape(), perm, dst, t)
}

/// `x.permute(perm)` made contiguous, in its own dtype.
pub fn permuted(x: &Array<'_>, perm: &[usize], t: usize) -> Result<Array<'static>> {
    let mut out = Array::zeros_of(x.dtype(), &permuted_shape(x.shape(), perm)?)?;
    match x.itemsize() {
        1 => typed::<1>(x, perm, &mut out, t)?,
        2 => typed::<2>(x, perm, &mut out, t)?,
        4 => typed::<4>(x, perm, &mut out, t)?,
        8 => typed::<8>(x, perm, &mut out, t)?,
        16 => typed::<16>(x, perm, &mut out, t)?,
        n => return Err(Error::Unsupported(format!("elements of {n} bytes"))),
    }
    Ok(out)
}

/// The images named in `include`, in subject order; `None` is the owner's `name in None`.
fn included(s: &Subject<'_>, include: &Option<Vec<String>>) -> Result<Vec<String>> {
    let inc = include
        .as_ref()
        .ok_or_else(|| Error::Type("argument of type 'NoneType' is not iterable".into()))?;
    Ok(s.images(false)
        .into_iter()
        .map(|(n, _)| n.to_owned())
        .filter(|n| inc.contains(n))
        .collect())
}

pub struct SlabToChannel {
    pub include: Option<Vec<String>>,
    /// The owner tests `shape[1] > 1` (the first spatial axis, not the depth): every image wider
    /// than one voxel is flattened (`slab_transforms.py:37`). `false` tests the depth.
    pub owner_axis: bool,
}

impl Stage for SlabToChannel {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        for name in included(s, &self.include)? {
            let x = s.image(&name)?.data();
            let sh = x.shape().to_vec();
            if sh[if self.owner_axis { 1 } else { 3 }] <= 1 {
                continue;
            }
            let out = permuted(x, &[0, 3, 1, 2], ctx.threads)?.reshaped(&[
                sh[0] * sh[3],
                sh[1],
                sh[2],
                1,
            ])?;
            put(s, &name, out)?;
        }
        Ok(())
    }
}

pub struct SelectMiddleSlice {
    pub include: Option<Vec<String>>,
}

impl Stage for SelectMiddleSlice {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        for name in included(s, &self.include)? {
            let x = s.image(&name)?.data();
            let d = x.shape()[3];
            let mid = d / 2;
            let out = cropped(x, [0, 0, 0, 0, mid, d - mid - 1], ctx.threads)?;
            put(s, &name, out)?;
        }
        Ok(())
    }
}

/// The `_interleaved_dtype` names (rule `coil.interleaved_dtype`): `float32` narrows
/// complex128 as the owner's `.float()` does; `source` keeps float64.
pub const INTERLEAVED_DTYPE: [(&str, bool); 2] = [("float32", true), ("source", false)];

pub struct ComplexToReal {
    pub keys: Vec<String>,
    pub interleave: bool,
    /// The owner's interleaved output is `.float()`: complex128 narrows to float32
    /// (`kspace_coil_transforms.py:89`); `false` keeps float64.
    pub narrow: bool,
}

/// `(2C, ...)` real of `(C, ...)` complex: `[Re c0, Im c0, ..]` (`interleave`) or `[Re c.., Im c..]`.
fn stacked<T: Real>(v: &[Complex<T>], sh: &[usize], interleave: bool) -> Result<Vec<T>> {
    let mut out = vec![T::ZERO; 2 * v.len()];
    if interleave {
        complex_to_channel_stacked(v, sh, 0, &mut out)?;
    } else {
        let (re, im) = out.split_at_mut(v.len());
        for ((r, i), z) in re.iter_mut().zip(im.iter_mut()).zip(v) {
            (*r, *i) = (z.re, z.im);
        }
    }
    Ok(out)
}

impl Stage for ComplexToReal {
    fn apply(&self, s: &mut Subject<'_>, _ctx: &mut StageCtx) -> Result<()> {
        let names: Vec<String> = s.images(false).iter().map(|(n, _)| n.to_string()).collect();
        for name in names.into_iter().filter(|n| self.keys.contains(n)) {
            let x = s.image(&name)?.data();
            let sh = x.shape().to_vec();
            let mut out_sh = sh.clone();
            out_sh[0] *= 2;
            let out = match x.dtype() {
                DType::C64 => Array::owned(
                    &out_sh,
                    stacked(x.view::<Complex<f32>>()?, &sh, self.interleave)?,
                )?,
                DType::C128 => {
                    let v = stacked(x.view::<Complex<f64>>()?, &sh, self.interleave)?;
                    if self.interleave && self.narrow {
                        Array::owned(&out_sh, v.into_iter().map(|a| a as f32).collect())?
                    } else {
                        Array::owned(&out_sh, v)?
                    }
                }
                _ => continue,
            };
            let img = s.image_mut(&name)?;
            img.domain = Domain::Image;
            img.set_data(out)?;
            if !self.interleave {
                img.meta.retain(|(k, _)| k != "complex_layout");
                img.meta
                    .push(("complex_layout".into(), Meta::Str("block".into())));
            }
        }
        Ok(())
    }
}

pub struct MinimumSpatialSize {
    pub min: [usize; 3],
}

impl Stage for MinimumSpatialSize {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        let names: Vec<String> = s.images(false).iter().map(|(n, _)| n.to_string()).collect();
        let Some(first) = names.first() else {
            return Ok(());
        };
        let cur = s.image(first)?.spatial_shape();
        let mut pads = [(0usize, 0usize); 3];
        for a in 0..3 {
            if self.min[a] > 1 && cur[a] < self.min[a] {
                let diff = self.min[a] - cur[a];
                pads[a] = (diff / 2, diff - diff / 2);
            }
        }
        if pads.iter().all(|&p| p == (0, 0)) {
            return Ok(());
        }
        if let Some((stamp, _)) = s.array(ACQUIRED_EXTENT_KEY) {
            let mut v = stamp.view::<i64>()?.to_vec();
            for a in 0..3 {
                v[a] += pads[a].0 as i64;
            }
            s.insert_array(ACQUIRED_EXTENT_KEY, Array::owned(&[v.len()], v)?, false);
        }
        let six = [
            pads[0].0, pads[0].1, pads[1].0, pads[1].1, pads[2].0, pads[2].1,
        ];
        for name in names {
            let img = s.image(&name)?;
            let out = padded(img.data(), six, PadMode::Constant, 0.0, ctx.threads)?;
            let new = Image::new(out, Some(*img.affine()), img.kind, Domain::Image)?;
            s.reinsert(&name, Entry::Image(new));
        }
        s.request_sync();
        Ok(())
    }
}

pub struct CoordinateGrid {
    pub enabled: bool,
    pub normalize: bool,
    pub batch: bool,
}

impl Stage for CoordinateGrid {
    fn apply(&self, s: &mut Subject<'_>, _ctx: &mut StageCtx) -> Result<()> {
        if !self.enabled || !s.contains("input") {
            return Ok(());
        }
        let sp = s.image("input")?.spatial_shape();
        let axis = |n: usize| -> Vec<f32> {
            match (self.normalize, n) {
                (true, 1) => vec![0.0],
                (true, _) => linspace_f32(-1.0, 1.0, n),
                (false, _) => (0..n).map(|i| i as f32).collect(),
            }
        };
        let axes: Vec<Vec<f32>> = sp.iter().map(|&n| axis(n)).collect();
        let n = sp.iter().product::<usize>();
        let mut grid = Vec::with_capacity(3 * n);
        for (a, values) in axes.iter().enumerate() {
            let inner: usize = sp[a + 1..].iter().product();
            grid.extend((0..n).map(|q| values[(q / inner) % sp[a]]));
        }
        let mut shape = vec![3, sp[0], sp[1], sp[2]];
        if self.batch {
            shape.insert(0, 1);
        }
        s.insert_array("coords", Array::owned(&shape, grid)?, false);
        let res = sp.iter().map(|&v| Meta::Int(v as i64)).collect();
        s.insert("coord_resolution".into(), Entry::Meta(Meta::Tuple(res)));
        Ok(())
    }
}
