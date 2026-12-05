//! `Batch`: key -> stacked array, plus each sample's metadata, the output of collation.
//!
//! [`Batch::collate`] stacks one image key across subjects with `kernels::math::stack` (shapes
//! and dtypes must agree, as `torch.stack` requires: [`stackable`], the one check every stack in
//! this library runs, the bindings' included) and keeps each subject's metadata entries
//! per sample, in subject order. Pinned destinations are the binding's: `stack_into` writes any
//! caller-owned buffer, and `collate` is the allocating wrapper for Rust callers.

use super::super::core::dtype::DType;
use super::super::core::error::{Error, Result};
use super::super::core::half::F16;
use super::super::kernels::math::stack::stack_threads;
use super::array::{Array, PlaneElem, plane_dtype};
use super::subject::{Meta, Subject};

/// What a stack is over, which decides `stackable`'s wording and error kind.
#[derive(Clone, Copy, Debug)]
pub enum Stacked {
    /// torch tensors: `torch.stack`'s RuntimeError messages.
    Tensors,
    /// numpy arrays: the same messages as a ValueError.
    Arrays,
}

/// The one check before any stack: every entry has entry 0's dtype (by name; empty when the
/// caller checked them against its destination) and shape, dtype first as `torch.stack` checks.
pub fn stackable<S: AsRef<[usize]>>(what: Stacked, dtypes: &[&str], shapes: &[S]) -> Result<()> {
    let (noun, fail): (&str, fn(String) -> Error) = match what {
        Stacked::Tensors => ("tensor", Error::Runtime),
        Stacked::Arrays => ("array", Error::Value),
    };
    let Some(first) = shapes.first().map(AsRef::as_ref) else {
        return Err(fail(format!("stack expects a non-empty list of {noun}s")));
    };
    if let Some(k) = dtypes.iter().position(|d| *d != dtypes[0]) {
        return Err(fail(format!(
            "stack expects each {noun} to have the same dtype, but got {} at entry 0 and {} at \
             entry {k}",
            dtypes[0], dtypes[k]
        )));
    }
    if let Some(k) = shapes.iter().position(|s| s.as_ref() != first) {
        return Err(fail(format!(
            "stack expects each {noun} to be equal size, but got {first:?} at entry 0 and {:?} \
             at entry {k}",
            shapes[k].as_ref()
        )));
    }
    Ok(())
}

/// `str(dtype)` of the torch dtype holding `dt`.
pub fn torch_name(dt: DType) -> String {
    format!("torch.{}", dt.name())
}

/// Per sample of one key, `(before, after)` per axis of a padding collate; `None` where the
/// sample was already at the maximum.
pub type PadRecord = Vec<Option<Vec<(usize, usize)>>>;

#[derive(Clone, Debug, Default)]
pub struct Batch {
    fields: Vec<(String, Array<'static>)>,
    /// One entry per sample: that subject's metadata, in its insertion order.
    pub samples: Vec<Vec<(String, Meta)>>,
    /// `<key>_padding` of a padding collate (`collate::image`).
    pub padding: Vec<(String, PadRecord)>,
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
            let names: Vec<String> = arrays.iter().map(|a| torch_name(a.dtype())).collect();
            let names: Vec<&str> = names.iter().map(String::as_str).collect();
            let shapes: Vec<&[usize]> = arrays.iter().map(|a| a.shape()).collect();
            stackable(Stacked::Tensors, &names, &shapes)?;
            let (dt, shape) = (arrays[0].dtype(), arrays[0].shape().to_vec());
            let out = plane_dtype!(dt, T => stack_typed::<T>(&arrays, &shape, threads)?,
                else return Err(Error::Type(format!("{key}: {} is not a plane dtype", dt.name()))));
            fields.push((key.to_owned(), out));
        }
        let mut batch = Batch::of_metadata(subjects);
        batch.fields = fields;
        Ok(batch)
    }

    /// A batch with no fields yet and each subject's metadata.
    pub fn of_metadata(subjects: &[&Subject<'_>]) -> Batch {
        let samples = subjects
            .iter()
            .map(|s| {
                s.metadata()
                    .into_iter()
                    .map(|(k, m)| (k.to_owned(), m.clone()))
                    .collect()
            })
            .collect();
        Batch {
            samples,
            ..Batch::default()
        }
    }

    /// Add the stacked field `key` (a collate's output).
    pub fn insert(&mut self, key: &str, a: Array<'static>) {
        self.fields.push((key.to_owned(), a));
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
