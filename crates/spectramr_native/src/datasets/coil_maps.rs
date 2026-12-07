//! The coil-map store read (`m4raw_coil_maps.load_coil_maps`, the file half of `CoilMapSource`):
//! the `maps` tensor of `<root>/<patient>_<contrast>.pt` through the `.pt` reader, checked against
//! the k-space it describes, and served on the two routes that consume it.
//!
//! - The file's `meta` (version, recipe, calibration) is checked once per file at construction by
//!   the owner's `check_map_meta` in the Python shell; the owner checks it per item. The path, the
//!   `file:` stamp and the calibration tag are the owner's, computed there and passed in the entry.
//! - Item: dtype and rank, then the shape (a slice record: coils and matrix only, then the slice
//!   range), with the owner's texts as `ValueError` (the owner's `CoilMapMismatchError` is a
//!   `ValueError`). A slice record reads its slice of the file only.
//! - M4Raw (`_attach_coil_maps`): `sensitivity_complex` `(C, H, W, S)` in the file's complex dtype
//!   (no precision cast) and `sensitivity`, its magnitude (`magnitude_threads`, torch's `abs`).
//! - fastMRI (`kept_measurement.attach_store_maps`): `sensitivity_complex` on the `kspace` image's
//!   grid and affine, its coil count read off that image, and `measurement_grid` int64 `(H, W)`.
//!
//! Equivalence: bitwise (a copy, a permute, `hypot`). Peak memory: the selection plus its permuted
//! copy (and its magnitude).

use super::super::core::error::{Error, Result};
use super::super::core::geometry::Affine;
use super::super::core::pt_read::PtTensor;
use super::super::core::reader::Reader;
use super::super::kernels::math::Real;
use super::super::kernels::math::elementwise::magnitude_threads;
use super::super::kernels::math::permute::permute_threads;
use super::super::sample::array::PlaneElem;
use super::super::sample::{Array, Domain, Entry as Slot, Image, Kind, Meta};
use super::index::Entry;
use super::steps::{read_as, selector};
use num_complex::Complex;
use std::path::Path;

pub const LINK: &str = "coil_maps";

/// A shape as Python prints a tuple.
fn tuple(s: &[usize]) -> String {
    let parts: Vec<String> = s.iter().map(usize::to_string).collect();
    match parts.len() {
        1 => format!("({},)", parts[0]),
        _ => format!("({})", parts.join(", ")),
    }
}

/// The file's `maps` for k-space of `expect` `(S, C, H, W)`: whole, or with `slice` that slice of
/// the file as `(1, C, H, W)` (`expect` then `(1, C, H, W)`).
pub fn read(path: &str, expect: &[usize], slice: Option<i64>) -> Result<Array<'static>> {
    let not_maps = || {
        Error::Value(format!(
            "{path}: 'maps' is not a (S, C, H, W) complex tensor."
        ))
    };
    let lay = match PtTensor::open(Path::new(path), &selector(None, "maps")) {
        Ok(t) => t.layout(),
        Err(Error::Key(_)) => return Err(not_maps()),
        Err(e) => return Err(e),
    };
    if !lay.dtype.is_complex() || lay.shape.len() != 4 {
        return Err(not_maps());
    }
    let shape = &lay.shape;
    if let Some(s) = slice {
        if shape[1..] != expect[1..] {
            return Err(Error::Value(format!(
                "{path}: maps {} do not match k-space slices {} (coil count or matrix size).",
                tuple(shape),
                tuple(&expect[1..])
            )));
        }
        if !(0..shape[0] as i64).contains(&s) {
            return Err(Error::Value(format!(
                "{path}: slice {s} is outside the {} slices on file.",
                shape[0]
            )));
        }
        let a = read_as::<PtTensor>(path, Some(s), "maps")?.ok_or_else(not_maps)?;
        let mut one = vec![1];
        one.extend_from_slice(a.shape());
        return a.reshaped(&one);
    }
    if shape.as_slice() != expect {
        return Err(Error::Value(format!(
            "{path}: maps {} do not match the k-space {} (slice count, coil count or matrix size).",
            tuple(shape),
            tuple(expect)
        )));
    }
    read_as::<PtTensor>(path, None, "maps")?.ok_or_else(not_maps)
}

fn moved<T: Real + PlaneElem>(
    maps: &Array<'_>,
    abs: bool,
) -> Result<(Array<'static>, Option<Array<'static>>)>
where
    Complex<T>: PlaneElem,
{
    let [s, c, h, w] = <[usize; 4]>::try_from(maps.shape())
        .map_err(|_| Error::Value("coil maps are (S, C, H, W)".into()))?;
    let z = maps.view::<Complex<T>>()?;
    let mut out = vec![Complex::new(T::ZERO, T::ZERO); z.len()];
    permute_threads(z, &[s, c, h, w], &[1, 2, 3, 0], &mut out, 1)?;
    let mag = if abs {
        let mut m = vec![T::ZERO; out.len()];
        magnitude_threads(&out, &mut m, 1)?;
        Some(Array::owned(&[c, h, w, s], m)?)
    } else {
        None
    };
    Ok((Array::owned(&[c, h, w, s], out)?, mag))
}

/// `(S, C, H, W)` maps as `(C, H, W, S)` (`permute(1, 2, 3, 0)`), and with `abs` their magnitude.
fn served(maps: &Array<'_>, abs: bool) -> Result<(Array<'static>, Option<Array<'static>>)> {
    match maps.dtype() {
        super::super::core::dtype::DType::C64 => moved::<f32>(maps, abs),
        super::super::core::dtype::DType::C128 => moved::<f64>(maps, abs),
        d => Err(Error::Type(format!("coil maps held as {}", d.name()))),
    }
}

fn image(a: Array<'static>, affine: Option<Affine>) -> Result<Slot<'static>> {
    Ok(Slot::Image(Image::new(
        a,
        affine,
        Kind::Scalar,
        Domain::Image,
    )?))
}

/// The entry's map file, when the family serves maps.
fn link(e: &Entry, on: bool) -> Result<Option<&str>> {
    if !on {
        return Ok(None);
    }
    e.link(LINK).map(Some).ok_or_else(|| {
        Error::Value(format!(
            "{}: the coil-map store declares no file for it",
            e.path
        ))
    })
}

/// The read maps `(S, C, H, W)` (a null-space split reads them) and `_attach_coil_maps`'s two images.
pub type M4RawMaps = (Option<Array<'static>>, Vec<(String, Slot<'static>)>);

/// `_attach_coil_maps`'s two images for k-space reps of `shape` (`(S, C, H, W)` or `(S, H, W)`).
pub fn m4raw(e: &Entry, on: bool, shape: &[usize]) -> Result<M4RawMaps> {
    let Some(path) = link(e, on)? else {
        return Ok((None, Vec::new()));
    };
    let mut expect = shape.to_vec();
    if expect.len() == 3 {
        expect.insert(0, 1);
    }
    let maps = read(path, &expect, e.slice)?;
    let (z, mag) = served(&maps, true)?;
    let mag = mag.ok_or_else(|| Error::Value("no magnitude".into()))?;
    Ok((
        Some(maps),
        vec![
            ("sensitivity_complex".into(), image(z, None)?),
            ("sensitivity".into(), image(mag, None)?),
        ],
    ))
}

/// `attach_store_maps` on an item whose `kspace` image has `(shape, complex, affine)`: the maps
/// image, placed before the `coil_maps_source` stamp, and `measurement_grid` last.
pub fn fastmri(
    e: &Entry,
    (shape, complex, affine): &(Vec<usize>, bool, Affine),
    slots: &mut Vec<(String, Slot<'static>)>,
    order: &mut Vec<String>,
) -> Result<()> {
    let Some(path) = link(e, true)? else {
        return Ok(());
    };
    let [ch, h, w, d] = <[usize; 4]>::try_from(shape.as_slice())
        .map_err(|_| Error::Value("kspace is (C, H, W, D)".into()))?;
    let coils = if *complex {
        ch
    } else if ch % 2 == 1 {
        return Err(Error::Value(format!(
            "data.coils.keep_measurement: kspace has {ch} real channels; an odd count is a \
             combined image, not interleaved coil k-space."
        )));
    } else {
        ch / 2
    };
    if coils < 2 {
        return Err(Error::Value(format!(
            "data.coils.keep_measurement keeps multi-coil k-space, and {} serves {coils} coil.",
            e.path
        )));
    }
    let maps = read(path, &[d, coils, h, w], e.slice)?;
    let (z, _) = served(&maps, false)?;
    let at = order
        .iter()
        .position(|k| k == "coil_maps_source")
        .unwrap_or(order.len());
    order.insert(at, "sensitivity_complex".into());
    slots.push(("sensitivity_complex".into(), image(z, Some(*affine))?));
    order.push("measurement_grid".into());
    let grid = Meta::List(vec![Meta::Int(h as i64), Meta::Int(w as i64)]);
    slots.push(("measurement_grid".into(), Slot::Meta(grid)));
    Ok(())
}
