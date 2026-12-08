//! `PreprocessedMRIDataset` (`preprocessed_dataset.py`, family `preprocessed`): the item
//! `PreprocessedSubjectBuilder.build` makes from the owner's record, before the transform and the
//! output-domain conversion (both stay with the shell).
//!
//! - `target` (the entry's `target` link, else the entry's file), then `input` (the entry's file):
//!   a k-space role (option `kspace_roles`) is `_stored_kspace_to_torchio` of the stored array (an
//!   HDF5 file's `kspace` dataset as stored), any other role `_ensure_4d_tensor` of
//!   `load_tensor_from_file` with the image key preference;
//! - `sensitivity` (`|maps|`) and `sensitivity_complex` (the maps) from the `sensitivity` link;
//! - the stamps in the entry's order (`statistics`, `physics`, `source_path`, `subject_id`,
//!   `task_type`), `statistics` as a plain dict.
//!
//! `load_tensor_from_file`: `.pt`, `.npy` and HDF5 floats held in the plan's dtype (`_hold_real`;
//! integers and complex as stored); NIfTI `get_fdata(dtype=compute).to(float_dtype(stored))`, axes
//! as on disk. Refused by name: a scaled NIfTI held as float64 (the reader scales into float32),
//! bfloat16 (torch's held dtype for it is not the plan's). Identity affines on every image.
//!
//! Equivalence: bitwise (reads, casts, permutations, `abs` of real and complex64 maps); complex128
//! maps' `abs` within 1 ulp (libm `hypot`).

use super::super::core::dtype::DType;
use super::super::core::error::{Error, Result};
use super::super::core::hdf5;
use super::super::core::hdf5_list::members;
use super::super::core::nifti_data::Opened;
use super::super::core::npy::Npy;
use super::super::core::reader::Reader;
use super::super::core::select::Selector;
use super::super::kernels::math::elementwise::magnitude_threads;
use super::super::kernels::math::permute::permute_bytes;
use super::super::sample::precision::PrecisionPlan;
use super::super::sample::pyrepr;
use super::super::sample::{Array, Domain, Entry as Slot, Image, Kind, Subject};
use super::family::{Family, Key};
use super::held::{held, held_permuted};
use super::index::Entry;
use super::item::Item;
use super::nifti_volume::read_raw;
use super::options::Options;
use super::steps::{read, read_file, read_pt, stamp};
use num_complex::Complex;
use std::path::Path;

const IMAGE_KEYS: &[&str] = &["reconstruction_rss", "image", "data", "target"];
const SENSITIVITY_KEYS: &[&str] = &["sensitivity", "smaps", "sens_maps"];

pub struct Preprocessed {
    plan: PrecisionPlan,
    kspace: Vec<String>,
}

/// `_hold_real`: a real float held in the plan's dtype; integers and complex as they are.
fn hold_real(a: Array<'static>, plan: &PrecisionPlan, path: &str) -> Result<Array<'static>> {
    match a.dtype() {
        DType::BF16 => Err(Error::Unsupported(format!(
            "plane PreprocessedMRIDataset: the bfloat16 tensor {path:?} is not served; see the \
             port table in native/README.md."
        ))),
        d @ (DType::F16 | DType::F32 | DType::F64) => held(a, plan.target(d)),
        _ => Ok(a),
    }
}

/// `Path(path).suffix.lower()`, with `.nii.gz` kept whole.
fn suffix(path: &str) -> String {
    let p = Path::new(path);
    let ext = |q: &Path| {
        q.extension()
            .map(|e| format!(".{}", e.to_string_lossy().to_lowercase()))
    };
    match ext(p).unwrap_or_default().as_str() {
        ".gz"
            if p.file_stem()
                .is_some_and(|s| s.to_string_lossy().to_lowercase().ends_with(".nii")) =>
        {
            ".nii.gz".into()
        }
        s => s.into(),
    }
}

/// `_resolve_h5_tensor_key`: the single dataset, else the first preferred key present.
fn h5_key(path: &str, prefs: &[&str]) -> Result<String> {
    let keys: Vec<String> = members(&*hdf5::open(path)?, "/")?
        .into_iter()
        .map(|m| m.name)
        .collect();
    if let [one] = &keys[..] {
        return Ok(one.clone());
    }
    if let Some(k) = prefs.iter().find(|k| keys.iter().any(|n| n == *k)) {
        return Ok((*k).to_owned());
    }
    let quoted: Vec<String> = keys.iter().map(|k| format!("'{k}'")).collect();
    let wanted: Vec<String> = prefs.iter().map(|k| format!("'{k}'")).collect();
    Err(Error::Value(format!(
        "{path} holds {} datasets [{}] and none of the requested keys [{}] is present; refusing \
         to guess which one is the tensor.",
        keys.len(),
        quoted.join(", "),
        wanted.join(", ")
    )))
}

/// `torch.from_numpy(img.get_fdata(dtype=compute)).to(held)`, the on-disk axis order.
fn nifti(path: &str, plan: &PrecisionPlan) -> Result<Array<'static>> {
    let src = Opened::open(Path::new(path), &Selector::all())?;
    let stored = src.header.dtype;
    if stored.is_complex() {
        return Err(Error::Type(format!(
            "{path} holds {} samples; nibabel's get_fdata reads no complex image",
            stored.name()
        )));
    }
    let to = plan.float_dtype(stored);
    if src.scaling.is_some() && to == DType::F64 {
        return Err(Error::Unsupported(format!(
            "plane PreprocessedMRIDataset: the scaled NIfTI {path:?} held as float64 is not \
             served (the owner scales in float64, the reader into float32); see the port table \
             in native/README.md."
        )));
    }
    let a = read_raw(src)?;
    let perm: Vec<usize> = (0..a.ndim()).rev().collect();
    held_permuted(a, None, to, &perm)
}

/// `load_tensor_from_file(path, h5_keys=prefs)`.
fn load_tensor(path: &str, prefs: &[&str], plan: &PrecisionPlan) -> Result<Array<'static>> {
    let s = suffix(path);
    match s.as_str() {
        ".pt" => hold_real(read_pt(path, None)?, plan, path),
        ".npy" => hold_real(read_file::<Npy>(path)?, plan, path),
        ".nii" | ".nii.gz" => nifti(path, plan),
        ".h5" | ".hdf5" => {
            let key = h5_key(path, prefs)?;
            let a = read(path, None, &key)?.ok_or_else(|| Error::Key(format!("'{key}'")))?;
            hold_real(a, plan, path)
        }
        _ => Err(Error::Value(format!(
            "Unsupported file format: {s} ({path})"
        ))),
    }
}

/// `a` permuted by `perm` (any dtype), reshaped to `shape`.
fn permuted(a: &Array<'_>, perm: &[usize], shape: &[usize]) -> Result<Array<'static>> {
    let mut out = Array::zeros_of(a.dtype(), shape)?;
    permute_bytes(
        a.bytes(),
        a.itemsize(),
        a.shape(),
        perm,
        out.bytes_mut()?,
        1,
    )?;
    Ok(out)
}

/// `_ensure_4d_tensor`; what it would hand the image constructor in another rank raises.
fn ensure_4d(a: Array<'static>, path: &str) -> Result<Array<'static>> {
    let sh = a.shape().to_vec();
    let out = match sh.len() {
        2 => a.reshaped(&[1, sh[0], sh[1], 1])?,
        3 => a.reshaped(&[sh[0], sh[1], sh[2], 1])?,
        4 => a,
        5 => {
            let mut first = Array::zeros_of(a.dtype(), &sh[1..])?;
            let n = first.nbytes();
            first.bytes_mut()?.copy_from_slice(&a.bytes()[..n]);
            first
        }
        _ => {
            return Err(Error::Value(format!(
                "{path}: a tensor of shape {sh:?} is not a (C, H, W, D) image"
            )));
        }
    };
    Ok(out)
}

/// `_stored_kspace_to_torchio`: `(S, H, W)` -> `(1, H, W, S)`, `(S, C, H, W)` -> `(C, H, W, S)`.
fn stored_kspace(a: Array<'static>, path: &str) -> Result<Array<'static>> {
    let shape = a.shape().to_vec();
    match shape[..] {
        [h, w] => a.reshaped(&[1, h, w, 1]),
        [s, h, w] => permuted(&a, &[1, 2, 0], &[1, h, w, s]),
        [s, c, h, w] => permuted(&a, &[1, 2, 3, 0], &[c, h, w, s]),
        _ => Err(Error::Value(format!(
            "{path}: k-space of shape {}; expected (S, H, W) or (S, coils, H, W).",
            pyrepr::shape(&shape)
        ))),
    }
}

/// `tensor.abs()`: a float's sign bit cleared, an integer's `wrapping_abs`, complex `|z|`.
fn abs(a: &Array<'_>) -> Result<Array<'static>> {
    let mut out = match a.dtype() {
        DType::C64 => Array::zeros_of(DType::F32, a.shape())?,
        DType::C128 => Array::zeros_of(DType::F64, a.shape())?,
        d => Array::zeros_of(d, a.shape())?,
    };
    macro_rules! int_abs {
        ($T:ty) => {
            for (o, &x) in out.view_mut::<$T>()?.iter_mut().zip(a.view::<$T>()?) {
                *o = x.wrapping_abs();
            }
        };
    }
    match a.dtype() {
        DType::C64 => magnitude_threads(a.view::<Complex<f32>>()?, out.view_mut()?, 1)?,
        DType::C128 => magnitude_threads(a.view::<Complex<f64>>()?, out.view_mut()?, 1)?,
        DType::F16 | DType::F32 | DType::F64 => {
            let n = a.itemsize();
            let o = out.bytes_mut()?;
            o.copy_from_slice(a.bytes());
            // Little-endian: the sign bit is the top bit of each element's last byte.
            o.chunks_exact_mut(n).for_each(|e| e[n - 1] &= 0x7f);
        }
        DType::I8 => int_abs!(i8),
        DType::I16 => int_abs!(i16),
        DType::I32 => int_abs!(i32),
        DType::I64 => int_abs!(i64),
        DType::U8 | DType::U16 | DType::U32 | DType::U64 => {
            out.bytes_mut()?.copy_from_slice(a.bytes())
        }
        d => {
            return Err(Error::Type(format!(
                "abs is not served for {} maps",
                d.name()
            )));
        }
    }
    Ok(out)
}

impl Preprocessed {
    fn role(&self, path: &str, role: &str) -> Result<Array<'static>> {
        if !self.kspace.iter().any(|r| r == role) {
            return ensure_4d(load_tensor(path, IMAGE_KEYS, &self.plan)?, path);
        }
        let stored = if matches!(suffix(path).as_str(), ".h5" | ".hdf5") {
            read(path, None, "kspace")?.ok_or_else(|| Error::Key("'kspace'".into()))?
        } else {
            load_tensor(path, &["kspace"], &self.plan)?
        };
        stored_kspace(stored, path)
    }
}

impl Family for Preprocessed {
    fn parse(o: &Options<'_>) -> Result<Self> {
        let kspace = o.texts("kspace_roles")?;
        if let Some(r) = kspace
            .iter()
            .find(|r| !matches!(r.as_str(), "input" | "target"))
        {
            return Err(Error::Value(format!(
                "PreprocessedMRIDataset kspace_roles: {r:?} is not 'input' or 'target'"
            )));
        }
        Ok(Preprocessed {
            plan: o.precision()?,
            kspace,
        })
    }

    fn item(&self, _i: usize, e: &Entry, _key: &Key) -> Result<Item> {
        let image = |x: Array<'static>| -> Result<Slot<'static>> {
            Image::new(x, None, Kind::Scalar, Domain::Image).map(Slot::Image)
        };
        let target = self.role(e.link("target").unwrap_or(&e.path), "target")?;
        let input = self.role(&e.path, "input")?;
        let mut slots = vec![
            ("target".to_owned(), image(target)?),
            ("input".to_owned(), image(input)?),
        ];
        if let Some(p) = e.link("sensitivity") {
            let maps = ensure_4d(load_tensor(p, SENSITIVITY_KEYS, &self.plan)?, p)?;
            slots.push(("sensitivity".to_owned(), image(abs(&maps)?)?));
            slots.push(("sensitivity_complex".to_owned(), image(maps)?));
        }
        let mut order: Vec<String> = slots.iter().map(|(k, _)| k.clone()).collect();
        stamp(&mut slots, &mut order, &e.meta);
        let plain = match e.meta.iter().any(|(k, _)| k == "statistics") {
            true => vec!["statistics".to_owned()],
            false => Vec::new(),
        };
        Ok(Item {
            subject: Subject::new(slots)?,
            links: Vec::new(),
            order,
            plain,
            notes: Vec::new(),
        })
    }
}
