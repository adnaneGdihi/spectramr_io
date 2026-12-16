//! What `write_h5`, `rewrite_h5` and `append_h5` share when they turn Python arrays and an
//! existing file's nodes into the writer's [`Dataset`]s: typed views, the `threads` default, and
//! the dataset (with its [`Extra`] when typed or resizable) of one array.

use super::core::dtype::DType;
use super::core::error::Result as CoreResult;
use super::core::gzip_writer::MAX_THREADS;
use super::core::hdf5_copy::{Node, Owned, Value};
use super::core::hdf5_writer::{Attr, Dataset, Extra, Storage};
use super::core::scoped_par;
use super::core::strided::View;
use super::plane::err;
use super::writers::threads_arg;
use super::writers_h5::Item;
use pyo3::prelude::*;

/// `threads=` or the run's thread setting; the bytes do not depend on it (chunks compress alone).
pub(super) fn thread_count(threads: Option<&Bound<'_, PyAny>>) -> PyResult<usize> {
    match threads {
        None => Ok(scoped_par::threads()
            .map_err(|e| err(e.into()))?
            .min(MAX_THREADS)),
        t => threads_arg(t),
    }
}

/// The contiguous view of each typed item (`None` for a plain one, which carries its own).
pub(super) fn typed_views<'a>(
    stored: &'a [(Item<'_, '_>, Storage)],
) -> PyResult<Vec<Option<View<'a>>>> {
    stored
        .iter()
        .map(|(i, _)| match i {
            Item::Typed(t) => View::contiguous(t.data.bytes(), t.shape.clone(), t.ty.size())
                .map(Some)
                .map_err(err),
            Item::Plain(_) => Ok(None),
        })
        .collect()
}

pub(super) fn attr_of(o: &Owned) -> (&str, Attr<'_>) {
    match o {
        Owned::Text(n, v, utf8) => (
            n,
            Attr::Text {
                value: v,
                utf8: *utf8,
            },
        ),
        Owned::Texts(n, v, utf8) => (
            n,
            Attr::Texts {
                values: v,
                utf8: *utf8,
            },
        ),
        Owned::Data(n, dtype, shape, bytes) => (
            n,
            Attr::Data {
                dtype: *dtype,
                big: false,
                shape,
                bytes,
            },
        ),
        Owned::Raw(n, ty, shape, bytes) => (n, Attr::Raw { ty, shape, bytes }),
    }
}

/// The writer's dataset of a new array; its [`Extra`] goes to `extras` when it is typed or has a
/// `max` shape.
pub(super) fn from_item<'a>(
    name: &'a str,
    (item, storage): &'a (Item<'_, '_>, Storage),
    view: &'a Option<View<'a>>,
    max: Option<&'a [Option<usize>]>,
    extras: &mut Vec<Extra<'a>>,
) -> Dataset<'a> {
    match (item, view) {
        (Item::Plain(b), _) => {
            extras.extend(max.map(|m| Extra {
                name,
                ty: None,
                vlen: &[],
                max_shape: Some(m),
            }));
            Dataset {
                name,
                view: &b.view,
                dtype: b.dtype,
                big: b.big,
                storage: storage.clone(),
            }
        }
        (Item::Typed(t), v) => {
            extras.push(Extra {
                name,
                ty: Some(t.ty.clone()),
                vlen: &t.vlen,
                max_shape: max,
            });
            Dataset {
                name,
                view: v.as_ref().expect("a typed item has a view"),
                // The type is `Extra::ty`; these two are not read for it.
                dtype: DType::U8,
                big: false,
                storage: storage.clone(),
            }
        }
    }
}

pub(super) fn array_view(n: &Node) -> CoreResult<Option<View<'_>>> {
    match &n.value {
        Value::Array {
            dtype,
            shape,
            bytes,
            ..
        } => View::contiguous(bytes, shape.clone(), dtype.size()).map(Some),
        Value::Raw {
            ty, shape, bytes, ..
        } => View::contiguous(bytes, shape.clone(), ty.size()).map(Some),
        _ => Ok(None),
    }
}
