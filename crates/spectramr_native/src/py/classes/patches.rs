//! Bindings of the patch samplers and the grid aggregator over `sampling::` and `rng::Stream`
//! (nothing reimplemented). Inputs are read in place,
//! the work runs with the GIL released, outputs are new tensors or the caller's arrays.

use super::super::super::core::half::F16;
use super::super::super::core::reader::as_bytes;
use super::super::super::core::shape::unravel;
use super::super::super::rng::Stream;
use super::super::super::sampling::{aggregate, grid, weighted};
use super::super::alloc;
use super::super::plane::{dispatch, dtype_name, err, no_overlap};
use super::tensor::{alloc as new_tensor, readable, torch, view};
use super::working::{Work, working};
use numpy::{
    PyArrayMethods, PyReadonlyArray1, PyReadonlyArrayDyn, PyReadwriteArrayDyn,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

/// The corner of a uniformly drawn patch: axis `a` uniform in `[0, valid[a]]`.
#[pyfunction]
fn plane_patch_corner(seed: u64, valid: [u64; 3]) -> PyResult<[u64; 3]> {
    let s = Stream::from_owner_seed(seed);
    let mut out = [0u64; 3];
    for a in 0..3 {
        s.fill_below(valid[a] + 1, a as u64, &mut out[a..=a])
            .map_err(err)?;
    }
    Ok(out)
}

fn spatial(shape: &[usize], what: &str) -> PyResult<[usize; 3]> {
    match shape {
        [_, x, y, z] => Ok([*x, *y, *z]),
        _ => Err(PyValueError::new_err(format!(
            "{what} must be (C, X, Y, Z), got shape {shape:?}"
        ))),
    }
}

/// The cumulative weights of a probability map's first channel with its borders cleared
/// (`WeightedSampler`); raises on a negative voxel or an empty admissible region.
#[pyfunction]
fn plane_weighted_cdf<'py>(
    map: &Bound<'py, PyAny>,
    patch: [usize; 3],
    name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let cdf = weighted_cdf(map, patch, name)?;
    Ok(numpy::PyArray1::from_vec(map.py(), cdf).into_any())
}

/// [`plane_weighted_cdf`] as a vector (the queue visit's table).
pub fn weighted_cdf(map: &Bound<'_, PyAny>, patch: [usize; 3], name: &str) -> PyResult<Vec<f64>> {
    let py = map.py();
    let map = readable(map, "probability map")?;
    let v = view(&map)?;
    let shape = spatial(&v.shape, "the probability map")?;
    let n = shape.iter().product::<usize>();
    let dtype = map.getattr("dtype")?.str()?.to_string();
    // SAFETY: `map` is held for the whole call.
    let work = working(&dtype, unsafe { v.bytes() }, true)?;
    let mut out = vec![0.0f64; n];
    {
        let cdf = &mut out[..];
        let (negative, total) = py
            .detach(|| {
                let negative = match &work {
                    Work::F32(s) => s.iter().any(|&x| x < 0.0),
                    Work::F64(s) => s.iter().any(|&x| x < 0.0),
                };
                if negative {
                    return Ok((true, 0.0));
                }
                match &work {
                    Work::F32(s) => weighted::cumulative(&s[..n], shape, patch, cdf),
                    Work::F64(s) => weighted::cumulative(&s[..n], shape, patch, cdf),
                }
                .map(|t| (false, t))
            })
            .map_err(err)?;
        if negative {
            return Err(PyValueError::new_err(format!(
                "Negative values found in probability map \"{name}\""
            )));
        }
        if total <= 0.0 {
            let h = patch.map(|p| p / 2);
            return Err(PyRuntimeError::new_err(format!(
                "Empty probability map found: voxels with positive probability might be near the \
                 image border; try padding the volume by half the patch size ({}, {}, {})",
                h[0], h[1], h[2]
            )));
        }
    }
    Ok(out)
}

/// The voxel `(i, j, k)` a draw keyed by `seed` picks from cumulative weights over `shape`.
#[pyfunction]
fn plane_sample_cdf(
    py: Python<'_>,
    cdf: PyReadonlyArray1<'_, f64>,
    shape: [usize; 3],
    seed: u64,
) -> PyResult<[usize; 3]> {
    let c = cdf.as_slice()?;
    if c.len() != shape.iter().product::<usize>() {
        return Err(PyValueError::new_err(format!(
            "{} cumulative weights for a {shape:?} map",
            c.len()
        )));
    }
    let k = py
        .detach(|| Stream::from_owner_seed(seed).sample_cdf(0, c))
        .map_err(err)?;
    let v = unravel(k, &shape);
    Ok([v[0], v[1], v[2]])
}

/// `clear_probability_borders` on a float `(X, Y, Z)` numpy map, in place.
#[pyfunction]
fn plane_clear_borders(map: &Bound<'_, PyAny>, patch: [usize; 3]) -> PyResult<()> {
    let d = dtype_name("probability_map", map)?;
    dispatch!(d, "clear_probability_borders", |T| {
        let mut w: PyReadwriteArrayDyn<'_, T> = map.extract()?;
        let shape: [usize; 3] = w
            .shape()
            .try_into()
            .map_err(|_| PyValueError::new_err("the probability map must be 3-D"))?;
        let s = super::super::c_slice_mut("probability_map", &mut w)?;
        weighted::clear_borders(s, shape, patch).map_err(err)
    }, [f64 => "float64", f32 => "float32"])
}

/// `cumsum(x / x.sum())` of a float64 map (`get_cumulative_distribution_function`).
#[pyfunction]
fn plane_normalised_cdf<'py>(map: PyReadonlyArrayDyn<'py, f64>) -> PyResult<Bound<'py, PyAny>> {
    let py = map.py();
    let x = super::super::c_slice("probability_map", &map)?;
    let out = alloc::zeros::<f64>(py, &[x.len()], false)?;
    {
        let mut w = out.readwrite();
        let o = w
            .as_slice_mut()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        weighted::normalised_cumulative(x, o).map_err(err)?;
    }
    Ok(out.into_any())
}

/// `get_probabilities_from_label_map`: a `(1, X, Y, Z)` float32 tensor (`sampling::weighted`).
#[pyfunction]
fn plane_label_probability<'py>(
    label: &Bound<'py, PyAny>,
    labels: Vec<(i64, f32)>,
    patch: [usize; 3],
) -> PyResult<Bound<'py, PyAny>> {
    let py = label.py();
    let label = readable(label, "label map")?;
    let v = view(&label)?;
    let shape = spatial(&v.shape, "the label map")?;
    let dtype = label.getattr("dtype")?.str()?.to_string();
    // SAFETY: `label` is held for the whole call.
    let work = working(&dtype, unsafe { v.bytes() }, false)?;
    let Work::F32(values) = work else {
        unreachable!("working() rounds to float32 unless asked to keep float64")
    };
    let map = py
        .detach(|| weighted::label_probability(&values, v.shape[0], shape, &labels, patch))
        .map_err(err)?;
    new_tensor(
        py,
        &torch(py)?.getattr("float32")?,
        &[1, shape[0], shape[1], shape[2]],
        |dst| {
            dst.copy_from_slice(as_bytes(&map));
            Ok(())
        },
    )
}

/// `GridSampler`'s locations for an `image`-sized volume.
#[pyfunction]
fn plane_grid_locations(
    image: [usize; 3],
    patch: [usize; 3],
    overlap: [usize; 3],
) -> PyResult<Vec<[usize; 6]>> {
    grid::locations(image, patch, overlap).map_err(err)
}

fn shape4(s: &[usize]) -> PyResult<[usize; 4]> {
    s.try_into()
        .map_err(|_| PyValueError::new_err(format!("expected (C, X, Y, Z), got {s:?}")))
}

/// Crop mode: paste each patch of `batch` `(B, C, px, py, pz)` into `out` at its location.
#[pyfunction]
fn plane_aggregate_paste(
    py: Python<'_>,
    out: &Bound<'_, PyAny>,
    batch: &Bound<'_, PyAny>,
    locations: Vec<[usize; 6]>,
    overlap: [usize; 3],
    padded: bool,
) -> PyResult<()> {
    no_overlap(py, batch, out)?;
    let d = dtype_name("out", out)?;
    dispatch!(d, "GridAggregator", |T| {
        let b: PyReadonlyArrayDyn<'_, T> = batch.extract()?;
        let mut o: PyReadwriteArrayDyn<'_, T> = out.extract()?;
        let os = shape4(o.shape())?;
        let bs = b.shape().to_vec();
        let ps = shape4(&bs[1..])?;
        let src = super::super::c_slice("batch", &b)?;
        let dst = super::super::c_slice_mut("out", &mut o)?;
        let unit = ps.iter().product::<usize>();
        py.detach(|| {
            for (n, loc) in locations.iter().enumerate() {
                let boxes = aggregate::crop_box(*loc, overlap, [os[1], os[2], os[3]], padded, [ps[1], ps[2], ps[3]])?;
                aggregate::paste(dst, os, &src[n * unit..(n + 1) * unit], ps, boxes)?;
            }
            Ok(())
        })
        .map_err(err)
    }, [f32 => "float32", f64 => "float64", F16 => "float16", i64 => "int64", i32 => "int32",
        i16 => "int16", u8 => "uint8", bool => "bool"])
}

/// Average / Hann mode: add each patch (times `window`) and the weight at its location.
#[pyfunction]
#[pyo3(signature = (out, mask, batch, locations, window=None))]
fn plane_aggregate_add(
    py: Python<'_>,
    out: &Bound<'_, PyAny>,
    mask: &Bound<'_, PyAny>,
    batch: &Bound<'_, PyAny>,
    locations: Vec<[usize; 6]>,
    window: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    for (a, b) in [(batch, out), (batch, mask), (mask, out)] {
        no_overlap(py, a, b)?;
    }
    if let Some(w) = window {
        no_overlap(py, w, out)?;
        no_overlap(py, w, mask)?;
    }
    let d = dtype_name("out", out)?;
    dispatch!(d, "GridAggregator average/hann", |T| {
        let b: PyReadonlyArrayDyn<'_, T> = batch.extract()?;
        let w: Option<PyReadonlyArrayDyn<'_, T>> = window.map(|w| w.extract()).transpose()?;
        let mut o: PyReadwriteArrayDyn<'_, T> = out.extract()?;
        let mut m: PyReadwriteArrayDyn<'_, T> = mask.extract()?;
        let os = shape4(o.shape())?;
        let ps = shape4(&b.shape()[1..])?;
        let src = super::super::c_slice("batch", &b)?;
        let ws = w.as_ref().map(|w| super::super::c_slice("window", w)).transpose()?;
        let dst = super::super::c_slice_mut("out", &mut o)?;
        let msk = super::super::c_slice_mut("mask", &mut m)?;
        let unit = ps.iter().product::<usize>();
        py.detach(|| {
            for (n, loc) in locations.iter().enumerate() {
                let at = [loc[0], loc[1], loc[2]];
                aggregate::accumulate(dst, msk, os, &src[n * unit..(n + 1) * unit], ps, at, ws)?;
            }
            Ok(())
        })
        .map_err(err)
    }, [f32 => "float32", f64 => "float64"])
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(plane_patch_corner, m)?)?;
    m.add_function(wrap_pyfunction!(plane_weighted_cdf, m)?)?;
    m.add_function(wrap_pyfunction!(plane_sample_cdf, m)?)?;
    m.add_function(wrap_pyfunction!(plane_clear_borders, m)?)?;
    m.add_function(wrap_pyfunction!(plane_normalised_cdf, m)?)?;
    m.add_function(wrap_pyfunction!(plane_label_probability, m)?)?;
    m.add_function(wrap_pyfunction!(plane_grid_locations, m)?)?;
    m.add_function(wrap_pyfunction!(plane_aggregate_paste, m)?)?;
    m.add_function(wrap_pyfunction!(plane_aggregate_add, m)?)
}
