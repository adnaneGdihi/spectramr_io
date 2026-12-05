//! `Batch`: key -> stacked array, plus each sample's metadata, the output of collation.
//!
//! [`Batch::collate`] stacks one image key across subjects with `kernels::math::stack` (shapes
//! and dtypes must agree, as `torch.stack` requires) and keeps each subject's metadata entries
//! per sample, in subject order. Pinned destinations are the binding's: `stack_into` writes any
//! caller-owned buffer, and `collate` is the allocating wrapper for Rust callers.

use super::super::core::dtype::DType;
use super::super::core::error::{Error, Result};
use super::super::core::half::F16;
use super::super::kernels::math::stack::stack_threads;
use super::array::{Array, PlaneElem, plane_dtype};
use super::subject::{Meta, Subject};

#[derive(Clone, Debug, Default)]
pub struct Batch {
    fields: Vec<(String, Array<'static>)>,
    /// One entry per sample: that subject's metadata, in its insertion order.
    pub samples: Vec<Vec<(String, Meta)>>,
}

fn stack_typed<T: PlaneElem + Copy>(
    arrays: &[&Array<'_>],
    shape: &[usize],
    threads: usize,
) -> Result<Array<'static>> {
    let views = arrays
        .iter()
        .map(|a| a.view::<T>())
        .collect::<Result<Vec<&[T]>>>()?;
    let mut out_shape = vec![arrays.len()];
    out_shape.extend_from_slice(shape);
    let mut out = Array::zeros::<T>(&out_shape)?;
    stack_threads(&views, out.view_mut::<T>()?, threads)?;
    Ok(out)
}

impl Batch {
    /// Stack `keys` of every subject (each key must name an image in each) on `threads` threads.
    pub fn collate(subjects: &[&Subject<'_>], keys: &[&str], threads: usize) -> Result<Batch> {
        if subjects.is_empty() {
            return Err(Error::Value(
                "cannot collate an empty list of subjects".into(),
            ));
        }
        let mut fields = Vec::with_capacity(keys.len());
        for &key in keys {
            let arrays = subjects
                .iter()
                .map(|s| s.image(key).map(|i| i.data()))
                .collect::<Result<Vec<_>>>()?;
            let (dt, shape) = (arrays[0].dtype(), arrays[0].shape().to_vec());
            if let Some((k, a)) = arrays
                .iter()
                .enumerate()
                .find(|(_, a)| a.dtype() != dt || a.shape() != shape)
            {
                return Err(Error::Value(format!(
                    "{key}: sample 0 is {} {shape:?}, sample {k} is {} {:?}",
                    dt.name(),
                    a.dtype().name(),
                    a.shape()
                )));
            }
            let out = plane_dtype!(dt, T => stack_typed::<T>(&arrays, &shape, threads)?,
                else return Err(Error::Type(format!("{key}: {} is not a plane dtype", dt.name()))));
            fields.push((key.to_owned(), out));
        }
        let samples = subjects
            .iter()
            .map(|s| {
                s.metadata()
                    .into_iter()
                    .map(|(k, m)| (k.to_owned(), m.clone()))
                    .collect()
            })
            .collect();
        Ok(Batch { fields, samples })
    }

    pub fn get(&self, key: &str) -> Option<&Array<'static>> {
        self.fields.iter().find(|(k, _)| k == key).map(|(_, a)| a)
    }

    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.fields.iter().map(|(k, _)| k.as_str())
    }

    pub fn len(&self) -> usize {
        self.samples.len()
    }

    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }
}
