//! The voxel work of `Blur`, `RescaleIntensity`, `Ghosting` and `Spike`: one Rust pass per image
//! over the working float, a new tensor over a Rust buffer back. `Blur` is `kernels::conv`'s
//! `gaussian_filter` per channel (float32 / float64 only, as scipy keeps the dtype); the others
//! promote as `working.rs` does (float64 kept, other real dtypes to float32).

use super::super::super::core::reader::cast_mut;
use super::super::super::kernels::conv::{ExtendMode, gaussian_filter_threads};
use super::super::super::transforms::kspace;
use super::super::super::transforms::rescale::{Rescaled, rescale};
use super::super::plane::threads_of;
use super::tensor::{alloc, readable, torch, view};
use super::working::{Work, working};
use pyo3::exceptions::{PyNotImplementedError, PyValueError};
use pyo3::prelude::*;

fn volume(shape: &[usize]) -> PyResult<[usize; 4]> {
    <[usize; 4]>::try_from(shape)
        .map_err(|_| PyValueError::new_err(format!("a volume is (C, X, Y, Z), got {shape:?}")))
}

/// A new working-float tensor of `x`'s shape, written by `$f` (`|src, dst|` over `$T`).
macro_rules! on_float {
    ($x:expr, |$s:ident, $d:ident: $T:ident| $body:expr) => {{
        let py = $x.py();
        let v = view(&$x)?;
        let name = $x.getattr("dtype")?.str()?.to_string();
        // SAFETY: `x` is held for the whole call.
        match working(&name, unsafe { v.bytes() }, true)? {
            Work::F32(held) => alloc(py, &torch(py)?.getattr("float32")?, &v.shape, |o| {
                type $T = f32;
                let $s: &[f32] = &held;
                let $d = cast_mut::<f32>(o, $s.len())?;
                $body
            }),
            Work::F64(held) => alloc(py, &torch(py)?.getattr("float64")?, &v.shape, |o| {
                type $T = f64;
                let $s: &[f64] = held;
                let $d = cast_mut::<f64>(o, $s.len())?;
                $body
            }),
        }
    }};
}

/// `Blur`: per channel `ndi.gaussian_filter(channel, std_mm / spacing)` (reflect, truncate 4).
#[pyfunction]
fn plane_blur<'py>(
    x: &Bound<'py, PyAny>,
    stds: Vec<[f64; 3]>,
    spacing: [f64; 3],
) -> PyResult<Bound<'py, PyAny>> {
    let x = readable(x, "image data")?;
    let name = x.getattr("dtype")?.str()?.to_string();
    if name != "torch.float32" && name != "torch.float64" {
        return Err(PyNotImplementedError::new_err(format!(
            "Blur of {name} data is not implemented by spectramr.data.plane (scipy filters it \
             in that dtype); convert it to float32 or float64 first"
        )));
    }
    let shape = volume(&view(&x)?.shape)?;
    if stds.len() != shape[0] {
        return Err(PyValueError::new_err(format!(
            "{} standard deviations for {} channels",
            stds.len(),
            shape[0]
        )));
    }
    let t = threads_of(None)?;
    let n = shape[1] * shape[2] * shape[3];
    on_float!(x, |src, dst: T| {
        for (c, std) in stds.iter().enumerate() {
            let sigmas = [0, 1, 2].map(|a| std[a] / spacing[a]);
            let (s, d) = (&src[c * n..(c + 1) * n], &mut dst[c * n..(c + 1) * n]);
            gaussian_filter_threads::<T>(s, d, &shape[1..], &sigmas, 4.0, ExtendMode::Reflect, t)?;
        }
        Ok(())
    })
}

/// `RescaleIntensity.rescale`: the tensor, or None with the reason (`"empty"` mask or
/// `"constant"` range) when the owner warns and keeps the input.
#[pyfunction]
#[pyo3(signature = (x, percentiles, out_min_max, in_min_max=None, mask=None))]
fn plane_rescale<'py>(
    x: &Bound<'py, PyAny>,
    percentiles: [f64; 2],
    out_min_max: (f64, f64),
    in_min_max: Option<(f64, f64)>,
    mask: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Option<Bound<'py, PyAny>>, &'static str)> {
    let x = readable(x, "image data")?;
    let m = mask.map(|m| readable(m, "mask")).transpose()?;
    let mv = m.as_ref().map(view).transpose()?;
    let shape = view(&x)?.shape;
    if mv
        .as_ref()
        .is_some_and(|mv| mv.itemsize != 1 || mv.shape != shape)
    {
        return Err(PyValueError::new_err(
            "the mask must be a bool tensor of the image's shape",
        ));
    }
    // SAFETY: the mask is held for the whole call.
    let mb = unsafe { mv.as_ref().map(|m| m.bytes()) };
    let mut status = Rescaled::Done;
    let t = threads_of(None)?;
    let out = on_float!(x, |src, dst: T| {
        status = rescale::<T>(src, mb, percentiles, in_min_max, out_min_max, dst, t)?;
        Ok(())
    })?;
    Ok(match status {
        Rescaled::Done => (Some(out), "done"),
        Rescaled::EmptyMask => (None, "empty"),
        Rescaled::Constant => (None, "constant"),
    })
}

/// `Ghosting.add_artifact` on every channel (`num_ghosts > 0`, `intensity != 0`).
#[pyfunction]
#[pyo3(signature = (x, num_ghosts, axis, intensity, restore=None))]
fn plane_ghosting<'py>(
    x: &Bound<'py, PyAny>,
    num_ghosts: usize,
    axis: usize,
    intensity: f64,
    restore: Option<f64>,
) -> PyResult<Bound<'py, PyAny>> {
    let x = readable(x, "image data")?;
    let shape = volume(&view(&x)?.shape)?;
    let t = threads_of(None)?;
    on_float!(x, |src, dst: T| kspace::ghosting::<T>(
        src, shape, axis, num_ghosts, intensity, restore, dst, t
    ))
}

/// `Spike.add_artifact` on every channel, spikes at `positions` (fractions of each axis).
#[pyfunction]
fn plane_spike<'py>(
    x: &Bound<'py, PyAny>,
    positions: Vec<[f64; 3]>,
    intensity: f64,
    invert: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let x = readable(x, "image data")?;
    let shape = volume(&view(&x)?.shape)?;
    let t = threads_of(None)?;
    on_float!(x, |src, dst: T| kspace::spike::<T>(
        src, shape, &positions, intensity, invert, dst, t
    ))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(plane_blur, m)?)?;
    m.add_function(wrap_pyfunction!(plane_rescale, m)?)?;
    m.add_function(wrap_pyfunction!(plane_ghosting, m)?)?;
    m.add_function(wrap_pyfunction!(plane_spike, m)?)
}
