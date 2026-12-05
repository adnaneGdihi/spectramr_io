//! The image collate over `sample::Subject`s: the Rust item path's batch, through the same plan
//! (`image::plan_key`), non-finite check and writer (`column::write`) as the tensor binding, into
//! a `sample::Batch` (fields, per-sample metadata, `<key>_padding` records). Peak memory: the
//! batch's arrays.

use super::super::core::dtype::DType;
use super::super::core::error::{Error, Result};
use super::super::core::half::F16;
use super::super::sample::array::{Array, plane_dtype};
use super::super::sample::batch::{Batch, Stacked, stackable, torch_name};
use super::super::sample::subject::Subject;
use super::column::{fill_bytes, write};
use super::image::{ImageOptions, KeyPlan, check_finite, plan_key};
use super::non_empty;

/// `ImageCollateStrategy.collate` of the images `keys` of `subjects` (`allow_variable_shapes`
/// has no array form here and raises).
pub fn collate_image(
    subjects: &[&Subject<'_>],
    keys: &[&str],
    o: &ImageOptions,
    threads: usize,
) -> Result<Batch> {
    non_empty(subjects.len())?;
    let mut batch = Batch::of_metadata(subjects);
    for &key in keys {
        let arrays = subjects
            .iter()
            .map(|s| s.image(key).map(|i| i.data()))
            .collect::<Result<Vec<_>>>()?;
        let names: Vec<String> = arrays.iter().map(|a| torch_name(a.dtype())).collect();
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        stackable(
            Stacked::Tensors,
            &names,
            &vec![arrays[0].shape(); arrays.len()],
        )?;
        let shapes: Vec<&[usize]> = arrays.iter().map(|a| a.shape()).collect();
        let items: Vec<&[u8]> = arrays.iter().map(|a| a.bytes()).collect();
        let plan = plan_key(key, &shapes, o)?;
        let KeyPlan::Tensor { col, record, .. } = &plan else {
            return Err(Error::Unsupported(format!(
                "{key}: unequal shapes with allow_variable_shapes have no batch array"
            )));
        };
        let dt = arrays[0].dtype();
        if o.validate_nans {
            check_finite(key, &plan, &items, dt, o.value, threads)?;
        }
        let fill = if col.has_fill() {
            fill_bytes(dt, o.value)?
        } else {
            Vec::new()
        };
        let mut out = plane_dtype!(dt, T => Array::zeros::<T>(&col.out_shape())?,
            else return Err(Error::Type(format!("{key}: {} is not a plane dtype", dt.name()))));
        write(
            col,
            &items,
            &shapes,
            arrays[0].itemsize(),
            &fill,
            out.bytes_mut()?,
            threads,
        )?;
        if let Some(r) = record {
            batch.padding.push((key.to_owned(), r.clone()));
        }
        batch.insert(key, out);
    }
    Ok(batch)
}
