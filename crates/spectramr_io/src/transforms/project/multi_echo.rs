//! `BundleMultiEcho` (`multi_echo.py:54`): sibling echo volumes cast to the compute dtype and
//! concatenated on the first axis into `input`, `n_echoes` set to the channel count, and the
//! per-echo TE list checked against it. The shell reads the siblings with the native NIfTI reader
//! and hands each over in file order, the reversed-shape C array of its Fortran layout; the stage
//! permutes it back. Owner behaviour kept: a 3-D echo gains a channel axis but a 4-D one is
//! concatenated on its first spatial axis (`multi_echo.py:101-103`), and the new `input` has an
//! identity affine. Bitwise given the reader's voxels (the owner's `get_fdata` then the cast).
//! Peak memory: the stacked output plus one cast echo. SIMD: none; the casts and the permute are
//! element copies (no SIMD variant), bounded by memory bandwidth.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::half::F16;
use super::super::super::kernels::math::permute::permute_threads;
use super::super::super::sample::array::{Array, PlaneElem};
use super::super::super::sample::cast::{FromFloat, cast_real};
use super::super::super::sample::image::{Domain, Image, Kind};
use super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::stage::{Stage, StageCtx};

pub struct BundleMultiEcho {
    pub echoes: Vec<Array<'static>>,
    /// float32 or float64 (`active_precision().compute`).
    pub compute: DType,
    /// The length of `acquisition_metadata["TE"]` when it is a list in a dict.
    pub te_len: Option<usize>,
    pub validate: bool,
}

fn cast_to<D: FromFloat + Default + Clone>(x: &Array<'_>) -> Result<Vec<D>> {
    let mut v = vec![D::default(); x.len()];
    match x.dtype() {
        DType::F32 => cast_real(x.view::<f32>()?, &mut v)?,
        DType::F64 => cast_real(x.view::<f64>()?, &mut v)?,
        DType::F16 => cast_real(x.view::<F16>()?, &mut v)?,
        DType::Bool | DType::U8 => cast_real(x.view::<u8>()?, &mut v)?,
        DType::I8 => cast_real(x.view::<i8>()?, &mut v)?,
        DType::I16 => cast_real(x.view::<i16>()?, &mut v)?,
        DType::U16 => cast_real(x.view::<u16>()?, &mut v)?,
        DType::I32 => cast_real(x.view::<i32>()?, &mut v)?,
        DType::U32 => cast_real(x.view::<u32>()?, &mut v)?,
        DType::I64 => cast_real(x.view::<i64>()?, &mut v)?,
        DType::U64 => cast_real(x.view::<u64>()?, &mut v)?,
        d => {
            return Err(Error::Type(format!(
                "BundleMultiEcho reads real echoes (nibabel's get_fdata), got {}",
                d.name()
            )));
        }
    }
    Ok(v)
}

/// The echoes stacked as the owner's `torch.cat` of `(1, X, Y, Z)` (3-D) or `(X, Y, Z, T)` items.
fn stacked<D: FromFloat + PlaneElem + Default + Copy + Send + Sync>(
    echoes: &[Array<'_>],
    t: usize,
) -> Result<Array<'static>> {
    let shapes: Vec<Vec<usize>> = echoes
        .iter()
        .map(|e| {
            let mut s: Vec<usize> = e.shape().iter().rev().copied().collect();
            match s.len() {
                3 => s.insert(0, 1),
                4 => {}
                n => {
                    return Err(Error::Value(format!(
                        "BundleMultiEcho stacks 3-D or 4-D echoes, got a {n}-D volume"
                    )));
                }
            }
            Ok(s)
        })
        .collect::<Result<_>>()?;
    for (k, s) in shapes.iter().enumerate().skip(1) {
        if let Some(a) = (1..4).find(|&a| s[a] != shapes[0][a]) {
            return Err(Error::Runtime(format!(
                "Sizes of tensors must match except in dimension 0. Expected size {} but got size \
                 {} for tensor number {k} in the list.",
                shapes[0][a], s[a]
            )));
        }
    }
    let rows: usize = shapes.iter().map(|s| s[0]).sum();
    let mut shape = shapes[0].clone();
    shape[0] = rows;
    let mut out = vec![D::default(); shape.iter().product()];
    let mut at = 0;
    for e in echoes {
        let v = cast_to::<D>(e)?;
        let perm: Vec<usize> = (0..e.ndim()).rev().collect();
        permute_threads(&v, e.shape(), &perm, &mut out[at..at + v.len()], t)?;
        at += v.len();
    }
    Array::owned(&shape, out)
}

impl Stage for BundleMultiEcho {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        if !self.echoes.is_empty() {
            let data = match self.compute {
                DType::F32 => stacked::<f32>(&self.echoes, ctx.threads)?,
                DType::F64 => stacked::<f64>(&self.echoes, ctx.threads)?,
                d => return Err(Error::Value(format!("compute dtype {}", d.name()))),
            };
            let image = Image::new(data, None, Kind::Scalar, Domain::Image)?;
            s.insert("input".into(), Entry::Image(image));
            s.insert(
                "n_echoes".into(),
                Entry::Meta(Meta::Int(self.echoes.len() as i64)),
            );
        }
        let n = match s.get("input") {
            None => return Ok(()),
            Some(Entry::Image(i)) => i.data().shape()[0],
            Some(Entry::Array { data, .. }) if data.ndim() > 0 => data.shape()[0],
            Some(_) => {
                return Err(Error::Type("BundleMultiEcho: input has no data".into()));
            }
        };
        s.insert("n_echoes".into(), Entry::Meta(Meta::Int(n as i64)));
        match self.te_len {
            Some(te) if self.validate && te != n => Err(Error::Value(format!(
                "BundleMultiEcho: input has {n} channels but acquisition_metadata['TE'] has {te} \
                 entries. Silent mismatch corrupts T2 fitting — fix the source or update the \
                 BIDS sidecar."
            ))),
            _ => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::stage::Missing;
    use super::*;

    fn run(echoes: Vec<Array<'static>>, te: Option<usize>) -> Result<Subject<'static>> {
        let aux = Array::owned(&[1, 1, 1, 1], vec![0f32]).unwrap();
        let aux = Entry::Image(Image::new(aux, None, Kind::Scalar, Domain::Image).unwrap());
        let mut s = Subject::new(vec![("aux".into(), aux)]).unwrap();
        let stage = BundleMultiEcho {
            echoes,
            compute: DType::F32,
            te_len: te,
            validate: true,
        };
        stage.apply(&mut s, &mut StageCtx::new(Err(Missing::Scope), 0, 1))?;
        Ok(s)
    }

    #[test]
    fn echoes_return_from_fortran_order_and_stack() {
        // (X, Y, Z) = (2, 3, 1) on disk arrives as its (1, 3, 2) C array.
        let e = |k: i16| Array::owned(&[1, 3, 2], (0..6).map(|v| v + 10 * k).collect()).unwrap();
        let s = run(vec![e(0), e(1)], Some(2)).unwrap();
        let x = s.image("input").unwrap().data();
        assert_eq!(x.shape(), &[2, 2, 3, 1]);
        let want = [0., 2., 4., 1., 3., 5., 10., 12., 14., 11., 13., 15.];
        assert_eq!(x.view::<f32>().unwrap(), want);
        assert!(matches!(s.get("n_echoes"), Some(Entry::Meta(Meta::Int(2)))));
    }

    #[test]
    fn errors_and_zero_sizes_are_named() {
        let z = |sh: &[usize]| Array::owned(sh, vec![0f32; sh.iter().product()]).unwrap();
        let s = run(vec![z(&[0, 3, 2]), z(&[0, 3, 2])], None).unwrap();
        assert_eq!(s.image("input").unwrap().data().shape(), &[2, 2, 3, 0]);
        let e = run(vec![z(&[1, 3, 2]), z(&[1, 4, 2])], None).err().unwrap();
        assert!(
            e.to_string()
                .contains("Expected size 3 but got size 4 for tensor number 1")
        );
        assert!(run(vec![z(&[3, 2])], None).is_err());
        assert!(
            run(vec![z(&[1, 3, 2])], Some(4))
                .err()
                .unwrap()
                .to_string()
                .contains("TE")
        );
        let c = Array::owned(&[1, 1, 1], vec![num_complex::Complex::new(1f32, 0.)]).unwrap();
        assert!(run(vec![c], None).is_err());
    }
}
