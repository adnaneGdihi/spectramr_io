//! Python bindings of `kernels/interp`: SimpleITK-semantics resampling of `(C, X, Y, Z)`
//! C-contiguous arrays (borrowed) into caller-owned outputs, GIL released, overlap refused.
//!
//! A grid is 18 floats in SimpleITK's LPS terms: size (3), origin (3), spacing (3), direction
//! (9, row-major) -- `[*img.GetSize(), *img.GetOrigin(), *img.GetSpacing(), *img.GetDirection()]`.
//! An affine is 12 floats: the 3x3 matrix row-major, then the offset (`q = m p + offset`).

use super::super::kernels::interp::{self, Grid, Pixel, PointMap, bspline_field, grid};
use super::plane::err;
use super::plane::{dispatch, dtype_name, no_overlap, shape_of, threads_of};
use numpy::{Element, PyReadonlyArrayDyn, PyReadwriteArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

fn bad(msg: String) -> PyErr {
    PyValueError::new_err(msg)
}

fn grid_of(name: &str, g: &[f64]) -> PyResult<Grid> {
    if g.len() != 18 {
        return Err(bad(format!(
            "{name} must hold 18 floats (size, origin, spacing, direction)"
        )));
    }
    let mut size = [0usize; 3];
    for (s, &v) in size.iter_mut().zip(&g[..3]) {
        if !(v >= 0.0 && v.fract() == 0.0 && v < (1u64 << 40) as f64) {
            return Err(bad(format!(
                "{name} size {:?} must be non-negative integers",
                &g[..3]
            )));
        }
        *s = v as usize;
    }
    let d = &g[9..18];
    Ok(Grid {
        size,
        origin: [g[3], g[4], g[5]],
        spacing: [g[6], g[7], g[8]],
        direction: [[d[0], d[1], d[2]], [d[3], d[4], d[5]], [d[6], d[7], d[8]]],
    })
}

fn flat(g: &Grid) -> Vec<f64> {
    let mut v: Vec<f64> = g.size.iter().map(|&s| s as f64).collect();
    v.extend(g.origin);
    v.extend(g.spacing);
    v.extend(g.direction.iter().flatten());
    v
}

fn affine_of(a: &[f64]) -> PyResult<PointMap> {
    if a.len() != 12 {
        return Err(bad(
            "an affine must hold 12 floats (3x3 matrix, offset)".into()
        ));
    }
    Ok(PointMap {
        m: [[a[0], a[1], a[2]], [a[3], a[4], a[5]], [a[6], a[7], a[8]]],
        offset: [a[9], a[10], a[11]],
    })
}

/// `(channels)` after checking `x` is `(C, *src.size)` and `out` is `(C, *dst.size)`.
fn channels(
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    src: &Grid,
    dst: &Grid,
) -> PyResult<usize> {
    let (xs, os) = (shape_of(x)?, shape_of(out)?);
    if xs.len() != 4
        || os.len() != 4
        || xs[0] != os[0]
        || xs[1..] != src.size
        || os[1..] != dst.size
    {
        return Err(bad(format!(
            "x {xs:?} and out {os:?} must be (C, *src size {:?}) and (C, *dst size {:?})",
            src.size, dst.size
        )));
    }
    Ok(xs[0])
}

enum Job<'a> {
    Resample { chain: &'a [PointMap] },
    Warp { control: Grid, coef: &'a [f64] },
}

#[allow(clippy::too_many_arguments)]
fn run_t<T: Pixel + Element>(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    src: &Grid,
    dst: &Grid,
    job: Job<'_>,
    it: interp::Interp,
    default: f64,
    threads: usize,
) -> PyResult<()> {
    let c = channels(x, out, src, dst)?;
    let a: PyReadonlyArrayDyn<'_, T> = x.extract()?;
    let mut o: PyReadwriteArrayDyn<'_, T> = out.extract()?;
    let s = super::c_slice("x", &a)?;
    let d = super::c_slice_mut("out", &mut o)?;
    py.detach(|| match job {
        Job::Resample { chain } => {
            interp::resample_threads(s, src, d, dst, c, chain, it, default, threads)
        }
        Job::Warp { control, coef } => {
            interp::warp_bspline_threads(s, src, d, c, &control, coef, it, default, threads)
        }
    })
    .map_err(err)
}

#[allow(clippy::too_many_arguments)]
fn dispatch_job(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    src: &Grid,
    dst: &Grid,
    job: Job<'_>,
    interpolation: &str,
    default: f64,
    threads: Option<usize>,
) -> PyResult<()> {
    let d = dtype_name("x", x)?;
    if dtype_name("out", out)? != d {
        return Err(PyTypeError::new_err("out must have the dtype of x"));
    }
    no_overlap(py, x, out)?;
    let it = interp::interp_of(interpolation).map_err(err)?;
    let t = threads_of(threads)?;
    dispatch!(d, "resampling", |T| run_t::<T>(py, x, out, src, dst, job, it, default, t), [
        f32 => "float32", f64 => "float64", i8 => "int8", i16 => "int16", i32 => "int32",
        i64 => "int64", u8 => "uint8", u16 => "uint16", u32 => "uint32", u64 => "uint64",
    ])
}

/// Resample `x` (on `src_grid`) onto `dst_grid` into `out`, through `chain` (affines from output
/// to input points, applied in order; empty is `Resample`'s identity).
#[pyfunction]
#[pyo3(signature = (x, out, src_grid, dst_grid, interpolation, default=0.0, chain=vec![], threads=None))]
#[allow(clippy::too_many_arguments)]
fn resample_into(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    src_grid: Vec<f64>,
    dst_grid: Vec<f64>,
    interpolation: &str,
    default: f64,
    chain: Vec<Vec<f64>>,
    threads: Option<usize>,
) -> PyResult<()> {
    let (src, dst) = (
        grid_of("src_grid", &src_grid)?,
        grid_of("dst_grid", &dst_grid)?,
    );
    let chain: Vec<PointMap> = chain
        .iter()
        .map(|a| affine_of(a))
        .collect::<PyResult<_>>()?;
    let job = Job::Resample { chain: &chain };
    dispatch_job(py, x, out, &src, &dst, job, interpolation, default, threads)
}

/// `ElasticDeformation`'s warp of `x` on `grid` (output on the same grid) through the B-spline
/// transform with control grid `control_grid` and `coef` (float64 `(nx, ny, nz, 3)`).
#[pyfunction]
#[pyo3(signature = (x, out, grid, control_grid, coef, interpolation, default=0.0, threads=None))]
#[allow(clippy::too_many_arguments)]
fn warp_bspline_into(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    grid: Vec<f64>,
    control_grid: Vec<f64>,
    coef: PyReadonlyArrayDyn<'_, f64>,
    interpolation: &str,
    default: f64,
    threads: Option<usize>,
) -> PyResult<()> {
    let g = grid_of("grid", &grid)?;
    let control = grid_of("control_grid", &control_grid)?;
    let cs = coef.shape();
    if cs.len() != 4 || cs[..3] != control.size || cs[3] != 3 {
        return Err(bad(format!(
            "coef {cs:?} must be (*control size {:?}, 3)",
            control.size
        )));
    }
    no_overlap(py, coef.as_any(), out)?;
    let job = Job::Warp {
        control,
        coef: super::c_slice("coef", &coef)?,
    };
    dispatch_job(py, x, out, &g, &g, job, interpolation, default, threads)
}

/// The control grid `sitk.BSplineTransformInitializer(image, mesh)` builds (order 3), as 18 floats.
#[pyfunction]
fn bspline_control_grid(grid: Vec<f64>, mesh: [usize; 3]) -> PyResult<Vec<f64>> {
    let g = grid_of("grid", &grid)?;
    Ok(flat(&bspline_field::control_grid(&g, mesh).map_err(err)?))
}

/// `data/volumes/affine.py::PointMap`'s output-to-input map as 12 floats (LPS radians,
/// translation and centre): `Composite([Scale, Euler3D]).GetInverse()` composed in float64.
#[pyfunction]
fn affine_py_inverse(
    scales: [f64; 3],
    radians: [f64; 3],
    translation: [f64; 3],
    centre: [f64; 3],
) -> Vec<f64> {
    let a = grid::affine_py_inverse(scales, radians, translation, centre);
    a.m.iter().flatten().copied().chain(a.offset).collect()
}

/// `torch.nn.functional.grid_sample(x, grid, "bilinear", padding_mode, align_corners)` of float32
/// `x` `[N, C, H, W]` with `grid` `[N, Ho, Wo, 2]`, or `x` `[N, C, D, H, W]` with `grid`
/// `[N, Do, Ho, Wo, 3]`, into `out` `[N, C, *grid.shape[1:-1]]`.
#[pyfunction]
#[pyo3(signature = (x, grid, out, padding_mode="zeros", align_corners=false, threads=None))]
fn grid_sample_into(
    py: Python<'_>,
    x: PyReadonlyArrayDyn<'_, f32>,
    grid: PyReadonlyArrayDyn<'_, f32>,
    mut out: PyReadwriteArrayDyn<'_, f32>,
    padding_mode: &str,
    align_corners: bool,
    threads: Option<usize>,
) -> PyResult<()> {
    no_overlap(py, x.as_any(), out.as_any())?;
    no_overlap(py, grid.as_any(), out.as_any())?;
    let (xs, gs, os) = (
        x.shape().to_vec(),
        grid.shape().to_vec(),
        out.shape().to_vec(),
    );
    let k = xs.len().saturating_sub(2);
    let want: Vec<usize> = [
        xs.first().copied().unwrap_or(0),
        xs.get(1).copied().unwrap_or(0),
    ]
    .into_iter()
    .chain(
        gs.get(1..gs.len().saturating_sub(1))
            .unwrap_or(&[])
            .iter()
            .copied(),
    )
    .collect();
    if !(k == 2 || k == 3) || gs.len() != k + 2 || gs[k + 1] != k || gs[0] != xs[0] || os != want {
        return Err(bad(format!(
            "grid_sample_into wants x [N, C, (D,) H, W], grid [N, (Do,) Ho, Wo, 2 or 3], out \
             [N, C, (Do,) Ho, Wo]; got {xs:?}, {gs:?}, {os:?}"
        )));
    }
    no_overlap(py, x.as_any(), out.as_any())?;
    no_overlap(py, grid.as_any(), out.as_any())?;
    let pad = interp::grid_sample::Padding::parse(padding_mode).map_err(err)?;
    let t = threads_of(threads)?;
    let (s, g) = (super::c_slice("x", &x)?, super::c_slice("grid", &grid)?);
    let d = super::c_slice_mut("out", &mut out)?;
    py.detach(|| {
        if k == 2 {
            interp::grid_sample::grid_sample_2d(
                s,
                [xs[0], xs[1], xs[2], xs[3]],
                g,
                [gs[1], gs[2]],
                d,
                pad,
                align_corners,
                t,
            )
        } else {
            interp::grid_sample::grid_sample_3d(
                s,
                [xs[0], xs[1], xs[2], xs[3], xs[4]],
                g,
                [gs[1], gs[2], gs[3]],
                d,
                pad,
                align_corners,
                t,
            )
        }
    })
    .map_err(err)
}

/// `torch.nn.functional.interpolate(x, (Ho, Wo), mode="bicubic", align_corners)` of float32 `x`
/// `[N, C, H, W]` into `out` `[N, C, Ho, Wo]`.
#[pyfunction]
#[pyo3(signature = (x, out, align_corners=false, threads=None))]
fn interpolate_bicubic_into(
    py: Python<'_>,
    x: PyReadonlyArrayDyn<'_, f32>,
    mut out: PyReadwriteArrayDyn<'_, f32>,
    align_corners: bool,
    threads: Option<usize>,
) -> PyResult<()> {
    no_overlap(py, x.as_any(), out.as_any())?;
    let (xs, os) = (x.shape().to_vec(), out.shape().to_vec());
    if xs.len() != 4 || os.len() != 4 || xs[..2] != os[..2] {
        return Err(bad(format!(
            "interpolate_bicubic_into wants x [N, C, H, W], out [N, C, Ho, Wo]; got {xs:?}, {os:?}"
        )));
    }
    no_overlap(py, x.as_any(), out.as_any())?;
    let t = threads_of(threads)?;
    let s = super::c_slice("x", &x)?;
    let d = super::c_slice_mut("out", &mut out)?;
    py.detach(|| {
        interp::bicubic::bicubic(
            s,
            [xs[0] * xs[1], xs[2], xs[3]],
            [os[2], os[3]],
            d,
            align_corners,
            t,
        )
    })
    .map_err(err)
}

fn bilinear_typed<T: Element + interp::bilinear::Lerp>(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    align_corners: bool,
    t: usize,
) -> PyResult<()> {
    let x: PyReadonlyArrayDyn<'_, T> = x.extract()?;
    let mut out: PyReadwriteArrayDyn<'_, T> = out.extract()?;
    let (xs, os) = (x.shape().to_vec(), out.shape().to_vec());
    if xs.len() != 4 || os.len() != 4 || xs[0] != os[0] || xs[1] != 1 || os[1] != 1 {
        return Err(bad(format!(
            "interpolate_bilinear_into wants x [N, 1, H, W], out [N, 1, Ho, Wo] (the one-channel \
             dispatch); got {xs:?}, {os:?}"
        )));
    }
    let s = super::c_slice("x", &x)?;
    let d = super::c_slice_mut("out", &mut out)?;
    py.detach(|| {
        interp::bilinear::bilinear(
            s,
            [xs[0], xs[2], xs[3]],
            [os[2], os[3]],
            d,
            align_corners,
            t,
        )
    })
    .map_err(err)
}

/// `torch.nn.functional.interpolate(x, (Ho, Wo), mode="bilinear", align_corners)` of float32 or
/// float64 `x` `[N, 1, H, W]` into `out` `[N, 1, Ho, Wo]` of the same dtype.
#[pyfunction]
#[pyo3(signature = (x, out, align_corners=false, threads=None))]
fn interpolate_bilinear_into(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    align_corners: bool,
    threads: Option<usize>,
) -> PyResult<()> {
    let t = threads_of(threads)?;
    no_overlap(py, x, out)?;
    if x.extract::<PyReadonlyArrayDyn<'_, f32>>().is_ok() {
        bilinear_typed::<f32>(py, x, out, align_corners, t)
    } else if x.extract::<PyReadonlyArrayDyn<'_, f64>>().is_ok() {
        bilinear_typed::<f64>(py, x, out, align_corners, t)
    } else {
        Err(PyTypeError::new_err(
            "interpolate_bilinear_into takes float32 or float64 arrays",
        ))
    }
}

/// torch's nearest source index per output along one axis (`small`: `Ho + Wo <= 128`).
#[pyfunction]
fn interpolate_nearest_taps(n_in: usize, n_out: usize, small: bool, double: bool) -> Vec<usize> {
    interp::bilinear::nearest_taps(n_in, n_out, small, double)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(interpolate_bilinear_into, m)?)?;
    m.add_function(wrap_pyfunction!(interpolate_nearest_taps, m)?)?;
    m.add_function(wrap_pyfunction!(grid_sample_into, m)?)?;
    m.add_function(wrap_pyfunction!(interpolate_bicubic_into, m)?)?;
    m.add_function(wrap_pyfunction!(resample_into, m)?)?;
    m.add_function(wrap_pyfunction!(warp_bspline_into, m)?)?;
    m.add_function(wrap_pyfunction!(bspline_control_grid, m)?)?;
    m.add_function(wrap_pyfunction!(affine_py_inverse, m)?)
}
