//! Synthetic NIfTI and `.npy` files for the family tests, and the scalar reference they hold:
//! element `(i0, i1, i2, i3)` of the owner's axis order is `val`, so every element is distinct.

use super::super::core::dtype::DType;
use super::super::core::geometry::Affine;
use super::super::core::nifti_writer::{Recipe, Spec, header};
use super::super::core::npy_writer;
use super::super::sample::Meta;
use super::family::{self, Missing};
use super::index::{Entry, Index};
use super::item::Item;
use std::path::{Path, PathBuf};

pub fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("spectramr_ds_{tag}_{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

pub fn val(i: &[usize]) -> f32 {
    i.iter().rev().fold(0.0f32, |acc, &k| acc * 10.0 + k as f32) * 0.5 - 3.0
}

/// Every index of `shape`, the LAST axis fastest when `c_order`, else the first.
pub fn indices(shape: &[usize], c_order: bool) -> Vec<Vec<usize>> {
    let mut out = vec![Vec::new()];
    let axes: Vec<usize> = if c_order {
        (0..shape.len()).collect()
    } else {
        (0..shape.len()).rev().collect()
    };
    for &a in &axes {
        out = out
            .into_iter()
            .flat_map(|p| {
                (0..shape[a]).map(move |k| {
                    let mut q = p.clone();
                    q.push(k);
                    q
                })
            })
            .collect();
    }
    if !c_order {
        for q in &mut out {
            q.reverse();
        }
    }
    out
}

fn bytes(shape: &[usize], c_order: bool, f: &dyn Fn(&[usize]) -> f32) -> Vec<u8> {
    indices(shape, c_order)
        .iter()
        .flat_map(|i| f(i).to_le_bytes())
        .collect()
}

/// A float32 NIfTI of `shape` (on-disk axes) holding `f`.
pub fn nifti(path: &Path, shape: &[usize], f: &dyn Fn(&[usize]) -> f32) -> String {
    let eye = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    nifti_at(path, shape, &eye, f)
}

/// `nifti` with an affine of its own.
pub fn nifti_at(
    path: &Path,
    shape: &[usize],
    affine: &Affine,
    f: &dyn Fn(&[usize]) -> f32,
) -> String {
    let spec = Spec {
        dtype: DType::F32,
        shape,
        affine,
        zooms: None,
        units: None,
        recipe: Recipe::Image,
    };
    let mut out = header(&spec).unwrap().to_vec();
    out.extend(bytes(shape, false, f));
    std::fs::write(path, out).unwrap();
    path.to_string_lossy().into_owned()
}

/// A C-order `.npy` of `shape` holding `f` as `dtype` (float32 or float64).
pub fn npy(path: &Path, shape: &[usize], dtype: DType, f: &dyn Fn(&[usize]) -> f32) -> String {
    let mut out =
        npy_writer::header(&npy_writer::descr(dtype, false).unwrap(), false, shape).unwrap();
    for i in indices(shape, true) {
        match dtype {
            DType::F64 => out.extend(f64::from(f(&i)).to_le_bytes()),
            _ => out.extend(f(&i).to_le_bytes()),
        }
    }
    std::fs::write(path, out).unwrap();
    path.to_string_lossy().into_owned()
}

pub fn options(extra: &[(&str, Meta)]) -> Vec<(String, Meta)> {
    let mut o = vec![
        ("precision".to_owned(), Meta::Str("single".into())),
        ("compute".to_owned(), Meta::None),
    ];
    o.extend(extra.iter().map(|(k, v)| ((*k).to_owned(), v.clone())));
    o
}

pub fn index(family: &str, options: Vec<(String, Meta)>, entries: Vec<Entry>) -> Index {
    Index {
        family: family.into(),
        options,
        entries,
    }
}

/// Item `i` of `idx`, drawn under `key`.
pub fn item(idx: &Index, i: usize, key: &family::Key) -> super::super::core::error::Result<Item> {
    // The one item path: the family's item, then the source's head stages.
    let (f, heads) = super::super::plan::heads::open(&idx.family, &idx.options)?;
    super::super::plan::heads::item_at(&*f, &heads, idx, i, key)
}

pub fn no_scope() -> family::Key {
    Err(Missing::Scope)
}

/// The bytes of every item of `idx` under `key`, computed on one thread and on four.
pub fn one_vs_four(idx: &Index, n: usize, key: &family::Key, name: &str) {
    let get = |i: usize| -> Vec<u8> {
        let it = item(idx, i, key).unwrap();
        match it.subject.array(name) {
            Some((a, _)) => a.bytes().to_vec(),
            None => it.subject.image(name).unwrap().data().bytes().to_vec(),
        }
    };
    let serial: Vec<Vec<u8>> = (0..n).map(get).collect();
    let parallel: Vec<Vec<u8>> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..4)
            .map(|t| s.spawn(move || (t..n).step_by(4).map(|i| (i, get(i))).collect::<Vec<_>>()))
            .collect();
        let mut all: Vec<(usize, Vec<u8>)> =
            hs.into_iter().flat_map(|h| h.join().unwrap()).collect();
        all.sort_by_key(|(i, _)| *i);
        all.into_iter().map(|(_, b)| b).collect()
    });
    assert_eq!(serial, parallel);
}
