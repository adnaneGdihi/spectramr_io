//! The voxel work of `Resample`, `Affine` and `ElasticDeformation` (`transforms::warp`): the
//! image's RAS affine becomes SimpleITK's grid in Rust, `kernels::interp` resamples with the GIL
//! released, and a new tensor over a Rust buffer comes back. `Resample` keeps the dtype (labels
//! stay bitwise); `Affine` and the warp compute in float32, or float64 for float64 data, as the
//! owner's `SetOutputPixelType`.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::reader::{Sample, cast, cast_mut};
use super::super::super::kernels::interp::{self, Grid, Interp, Pixel, PointMap};
use super::super::super::kernels::math::Real;
use super::super::super::kernels::math::reduce;
use super::super::super::rng::Stream;
use super::super::super::sample::itk_grid::{affine_of as ras_of, grid_of};
use super::super::super::transforms::pad_value::{Source, borders, borders_mean};
use super::super::super::transforms::warp::{
    AffineParams, Target, affine_map, coarse_field, elastic_coefficients, resample_antialiased,
    resample_grids,
};
use super::super::plane::{affine_of, err, threads_of, torch_dtype};
use super::tensor::{alloc, readable, torch, view};
use super::working::{Work, working};
use numpy::{
    PyArray1, PyArray2, PyArrayDyn, PyArrayMethods, PyReadonlyArray2, PyReadonlyArrayDyn,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyString;

fn volume(shape: &[usize]) -> PyResult<(usize, [usize; 3])> {
    match shape {
        [c, x, y, z] => Ok((*c, [*x, *y, *z])),
        _ => Err(PyValueError::new_err(format!(
            "a volume is (C, X, Y, Z), got {shape:?}"
        ))),
    }
}

fn affine_array<'py>(py: Python<'py>, g: &Grid) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let rows: Vec<Vec<f64>> = ras_of(g).iter().map(|r| r.to_vec()).collect();
    PyArray2::from_vec2(py, &rows).map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Resample every channel of `bytes` (`T` voxels) from `src` onto `dst` into `out`.
#[allow(clippy::too_many_arguments)]
fn resample_t<T: Pixel + Sample>(
    bytes: &[u8],
    out: &mut [u8],
    channels: usize,
    src: &Grid,
    dst: &Grid,
    chain: &[PointMap],
    it: Interp,
    default: f64,
    threads: usize,
) -> Result<()> {
    let n_in = channels * src.len().unwrap_or(0);
    let n_out = channels * dst.len().unwrap_or(0);
    let s = cast::<T>(bytes, n_in)?;
    let d = cast_mut::<T>(out, n_out)?;
    interp::resample_threads(s, src, d, dst, channels, chain, it, default, threads)
}

/// `Resample` of `x` `(C, X, Y, Z)` with RAS `affine` onto a spacing or a `(shape, affine)`
/// grid; returns the resampled tensor (same dtype, float32 when `antialias`) and its affine.
#[pyfunction]
#[pyo3(signature = (x, affine, interpolation, spacing=None, shape=None, target_affine=None, antialias=false))]
#[allow(clippy::too_many_arguments)]
fn plane_resample<'py>(
    x: &Bound<'py, PyAny>,
    affine: PyReadonlyArray2<'py, f64>,
    interpolation: &str,
    spacing: Option<[f64; 3]>,
    shape: Option<[usize; 3]>,
    target_affine: Option<PyReadonlyArray2<'py, f64>>,
    antialias: bool,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyArray2<f64>>)> {
    let py = x.py();
    let x = readable(x, "image data")?;
    let v = view(&x)?;
    let (channels, size) = volume(&v.shape)?;
    let target = match (spacing, shape, target_affine) {
        (Some(s), None, None) => Target::Spacing(s),
        (None, Some(n), Some(a)) => Target::Grid(n, affine_of(&a)?),
        _ => {
            return Err(PyValueError::new_err(
                "give either spacing, or shape and target_affine",
            ));
        }
    };
    let (src, dst) = resample_grids(&affine_of(&affine)?, size, &target).map_err(err)?;
    let it = interp::interp_of(interpolation).map_err(err)?;
    let t = threads_of(None)?;
    let dtype = x.getattr("dtype")?;
    let name = dtype.str()?.to_string();
    let out_shape = [channels, dst.size[0], dst.size[1], dst.size[2]];
    // SAFETY: `x` is held for the whole call.
    let bytes = unsafe { v.bytes() };
    let f32_dtype = torch(py)?.getattr("float32")?;
    let n_in = channels * src.len().unwrap_or(0);
    macro_rules! go {
        ($T:ty) => {
            if antialias {
                alloc(py, &f32_dtype, &out_shape, |o| {
                    let d = cast_mut::<f32>(o, o.len() / 4)?;
                    resample_antialiased(cast::<$T>(bytes, n_in)?, &src, d, &dst, channels, it, t)
                })?
            } else {
                alloc(py, &dtype, &out_shape, |o| {
                    resample_t::<$T>(bytes, o, channels, &src, &dst, &[], it, 0.0, t)
                })?
            }
        };
    }
    let out = match torch_dtype(&name) {
        Some(DType::F32) => go!(f32),
        Some(DType::F64) => go!(f64),
        Some(DType::I8) => go!(i8),
        Some(DType::U8) => go!(u8),
        Some(DType::I16) => go!(i16),
        Some(DType::I32) => go!(i32),
        Some(DType::I64) => go!(i64),
        _ => {
            return Err(PyTypeError::new_err(format!(
                "Resample takes float32, float64, int8, uint8, int16, int32 or int64 data \
                 (SimpleITK's pixel types the owner round-trips unchanged), got {name}"
            )));
        }
    };
    Ok((out, affine_array(py, &dst)?))
}

/// How a channel's default value is chosen (`Affine.default_pad_value`).
enum Pad {
    Number(f64),
    Minimum,
    Borders { otsu: bool },
}

fn pad_of(v: &Bound<'_, PyAny>) -> PyResult<Pad> {
    if v.is_instance_of::<PyString>() {
        return match v.extract::<String>()?.as_str() {
            "minimum" => Ok(Pad::Minimum),
            "mean" => Ok(Pad::Borders { otsu: false }),
            "otsu" => Ok(Pad::Borders { otsu: true }),
            other => Err(PyValueError::new_err(format!(
                "Value for default_pad_value must be \"minimum\", \"otsu\", \"mean\" or a \
                 number, not {other:?}"
            ))),
        };
    }
    Ok(Pad::Number(v.extract::<f64>()?))
}

fn source_of(name: &str) -> Source {
    match torch_dtype(name) {
        Some(DType::F64) => Source::F64,
        Some(DType::F32 | DType::F16 | DType::BF16) | None => Source::F32,
        _ => Source::Int,
    }
}

/// One channel's default value under `pad`.
fn channel_default<T: Real>(ch: &[T], size: [usize; 3], pad: &Pad, src: Source) -> Result<f64> {
    match pad {
        Pad::Number(v) => Ok(*v),
        Pad::Minimum => Ok(reduce::min(ch, 1)?.to_f64()),
        Pad::Borders { otsu } => {
            let flat: Vec<f64> = borders(ch, size).iter().map(|v| v.to_f64()).collect();
            borders_mean(&flat, src, *otsu)
        }
    }
}

/// Resample each channel of the working-float `s` with `run`, each with the default value `pad`
/// gives it.
fn per_channel<T: Real + Pixel + Sample>(
    s: &[T],
    out: &mut [u8],
    grid: &Grid,
    run: impl Fn(&[T], &mut [T], f64) -> Result<()>,
    pad: &Pad,
    src: Source,
) -> Result<()> {
    let n = grid
        .len()
        .ok_or_else(|| Error::Value("grid overflows".into()))?;
    let d = cast_mut::<T>(out, s.len())?;
    for (ch, o) in s.chunks(n.max(1)).zip(d.chunks_mut(n.max(1))) {
        let default = channel_default(ch, grid.size, pad, src)?;
        run(ch, o, default)?;
    }
    Ok(())
}

/// `x` promoted to the working float and transformed channel by channel by `run`.
fn on_float<'py>(
    x: &Bound<'py, PyAny>,
    pad: &Pad,
    grid_size: [usize; 3],
    run32: impl Fn(&[f32], &mut [f32], f64) -> Result<()> + Send,
    run64: impl Fn(&[f64], &mut [f64], f64) -> Result<()> + Send,
) -> PyResult<Bound<'py, PyAny>> {
    let py = x.py();
    let v = view(x)?;
    let name = x.getattr("dtype")?.str()?.to_string();
    let src = source_of(&name);
    let grid = Grid {
        size: grid_size,
        origin: [0.0; 3],
        spacing: [1.0; 3],
        direction: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    };
    // SAFETY: `x` is held for the whole call.
    match working(&name, unsafe { v.bytes() }, true)? {
        Work::F32(held) => alloc(py, &torch(py)?.getattr("float32")?, &v.shape, |o| {
            per_channel(&held, o, &grid, run32, pad, src)
        }),
        Work::F64(held) => alloc(py, &torch(py)?.getattr("float64")?, &v.shape, |o| {
            per_channel(held, o, &grid, run64, pad, src)
        }),
    }
}

/// `Affine` of `x` with RAS `affine`: scales, degrees and RAS translation about the image centre
/// (or the origin), inverted when `invert`, each channel's default from `default`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn plane_affine<'py>(
    x: &Bound<'py, PyAny>,
    affine: PyReadonlyArray2<'py, f64>,
    scales: [f64; 3],
    degrees: [f64; 3],
    translation: [f64; 3],
    image_centre: bool,
    invert: bool,
    interpolation: &str,
    default: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let x = readable(x, "image data")?;
    let (_, size) = volume(&view(&x)?.shape)?;
    let a = affine_of(&affine)?;
    let p = AffineParams {
        scales,
        degrees,
        translation,
        image_centre,
        invert,
    };
    let chain = [affine_map(&p, &a, size).map_err(err)?];
    let grid = grid_of(&a, size);
    let it = interp::interp_of(interpolation).map_err(err)?;
    let t = threads_of(None)?;
    let pad = pad_of(default)?;
    let (g, c) = (&grid, &chain);
    on_float(
        &x,
        &pad,
        size,
        |s, o, d| interp::resample_threads(s, g, o, g, 1, c, it, d, t),
        |s, o, d| interp::resample_threads(s, g, o, g, 1, c, it, d, t),
    )
}

/// `ElasticDeformation` of `x` with RAS `affine` through `control_points` `(nx, ny, nz, 3)`;
/// returns the warped tensor and the control grid's spacing (for the folding warning).
#[pyfunction]
fn plane_elastic<'py>(
    x: &Bound<'py, PyAny>,
    affine: PyReadonlyArray2<'py, f64>,
    control_points: PyReadonlyArrayDyn<'py, f64>,
    invert: bool,
    interpolation: &str,
) -> PyResult<(Bound<'py, PyAny>, [f64; 3])> {
    let x = readable(x, "image data")?;
    let (_, size) = volume(&view(&x)?.shape)?;
    let cs = control_points.shape().to_vec();
    if cs.len() != 4 || cs[3] != 3 || cs[..3].iter().any(|&n| n < 4) {
        return Err(PyValueError::new_err(format!(
            "control points {cs:?} must be (nx, ny, nz, 3) with at least 4 per axis"
        )));
    }
    let cp = super::super::c_slice("control_points", &control_points)?;
    let coef = elastic_coefficients(cp, invert, size[2]).map_err(err)?;
    let grid = grid_of(&affine_of(&affine)?, size);
    let control = interp::bspline_field::control_grid(&grid, [cs[0] - 3, cs[1] - 3, cs[2] - 3])
        .map_err(err)?;
    let it = interp::interp_of(interpolation).map_err(err)?;
    let t = threads_of(None)?;
    let (g, k, cf) = (&grid, &control, &coef[..]);
    let out = on_float(
        &x,
        &Pad::Minimum,
        size,
        |s, o, d| interp::warp_bspline_threads(s, g, o, 1, k, cf, it, d, t),
        |s, o, d| interp::warp_bspline_threads(s, g, o, 1, k, cf, it, d, t),
    )?;
    Ok((out, control.spacing))
}

/// `RandomElasticDeformation.get_params`'s float32 coarse field `(nx, ny, nz, 3)`, its uniforms
/// drawn from the stream keyed by `seed`.
#[pyfunction]
fn plane_coarse_field<'py>(
    py: Python<'py>,
    seed: u64,
    shape: [usize; 3],
    max_displacement: [f64; 3],
    locked: usize,
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let n = shape.iter().product::<usize>() * 3;
    let mut u = vec![0f32; n];
    Stream::from_seed(seed)
        .fill_uniform_f32(0, &mut u)
        .map_err(err)?;
    coarse_field(&mut u, shape, max_displacement, locked).map_err(err)?;
    PyArray1::from_vec(py, u).reshape(vec![shape[0], shape[1], shape[2], 3])
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(plane_resample, m)?)?;
    m.add_function(wrap_pyfunction!(plane_affine, m)?)?;
    m.add_function(wrap_pyfunction!(plane_elastic, m)?)?;
    m.add_function(wrap_pyfunction!(plane_coarse_field, m)?)
}
