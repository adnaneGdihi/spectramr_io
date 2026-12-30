//! Python bindings of `patient`: `patient_build` turns a spec into the flat scene and material
//! table, which `patient_render_cpu` (here) or `gpu_patient_render` (`patient_cuda.rs`) samples.

use super::super::degrade::timing::{Trace, breathing_state};
use super::super::patient::draw::{Rec, Record};
use super::super::patient::render::{Grid, render};
use super::super::patient::shape::{Scene, Warp};
use super::super::patient::{self, Phase, Request, Spec, tissue, values, ventricle};
use super::plane::{err, no_overlap};
use super::{c_slice, c_slice_mut};
use numpy::{PyArray1, PyReadonlyArray1, PyReadwriteArray1, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

fn rec<'py>(py: Python<'py>, v: &Rec) -> PyResult<Bound<'py, PyAny>> {
    Ok(match v {
        Rec::F(x) => x.into_pyobject(py)?.into_any(),
        Rec::I(x) => x.into_pyobject(py)?.into_any(),
        Rec::S(x) => x.into_pyobject(py)?.into_any(),
        Rec::L(x) => {
            let items = x.iter().map(|v| rec(py, v)).collect::<PyResult<Vec<_>>>()?;
            PyList::new(py, items)?.into_any()
        }
        Rec::M(x) => record(py, x)?.into_any(),
    })
}

fn record<'py>(py: Python<'py>, r: &Record) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    for (k, v) in r {
        d.set_item(k, rec(py, v)?)?;
    }
    Ok(d)
}

/// `(pathology, stage, severity, hours, territory, contrast_agent)` of a further disease.
type Further = (
    String,
    Option<String>,
    Option<f64>,
    Option<f64>,
    Option<String>,
    bool,
);

/// `(ejection fraction, cavity, wall, wall motion, scar thickness, border)` of a heart.
/// A wall motion of `None` follows the depth of the infarct.
type Working = (Option<(f64, f64)>, f64, f64, Option<f64>, f64, f64);

fn disease(
    (pathology, stage, severity, hours, territory, contrast_agent): Further,
) -> patient::Disease {
    patient::Disease {
        pathology,
        stage,
        severity,
        hours,
        territory,
        contrast_agent,
    }
}

#[pyfunction]
#[pyo3(signature = (anatomy, pathology, seed, stage, severity, hours, territory, contrast_agent,
                    matrix, fov_mm, field_t, slice_index, oversample, z_mm = None, knee_adc = false,
                    phase = (0.0, 0.0), tissue_cv = None,
                     also = Vec::new(), heart = None, head_height_cv = None, sizes = None,
                     details = Vec::new(), tissue_scale = Vec::new(), gland = None))]
#[allow(clippy::too_many_arguments)]
fn patient_build<'py>(
    py: Python<'py>,
    anatomy: String,
    pathology: String,
    seed: u64,
    stage: Option<String>,
    severity: Option<f64>,
    hours: Option<f64>,
    territory: Option<String>,
    contrast_agent: bool,
    matrix: (usize, usize),
    fov_mm: (f64, f64),
    field_t: f64,
    slice_index: i32,
    oversample: usize,
    z_mm: Option<f64>,
    knee_adc: bool,
    phase: (f64, f64),
    tissue_cv: Option<[f64; 4]>,
    also: Vec<Further>,
    heart: Option<Working>,
    head_height_cv: Option<f64>,
    sizes: Option<(f64, f64, f64, f64)>,
    details: Vec<String>,
    tissue_scale: Vec<(String, [f64; 4])>,
    gland: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let spec = Spec {
        anatomy,
        pathology,
        seed,
        stage,
        severity,
        hours,
        territory,
        contrast_agent,
        knee_adc,
        tissue_cv,
        head_height_cv,
        sizes: sizes.map(|(head, brain, ventricles, inner)| patient::sizes::Sizes {
            head,
            brain,
            ventricles,
            inner,
        }),
        tissue_scale,
        gland,
        details,
        also: also.into_iter().map(disease).collect(),
        heart: heart.map(|(ejection, cavity, wall, region, scar, border_deg)| {
            ventricle::Function {
                ejection,
                cavity,
                wall,
                region: region.map_or(ventricle::Motion::Graded, ventricle::Motion::Share),
                scar,
                border_deg,
            }
        }),
    };
    let req = Request {
        matrix,
        fov: fov_mm,
        field_t,
        slice_index,
        z_mm,
        oversample,
        phase: Phase {
            breath: phase.0,
            beat: phase.1,
        },
    };
    let p = patient::build(&spec, &req).map_err(err)?;
    let d = PyDict::new(py);
    d.set_item("rows", PyArray1::from_slice(py, &p.scene.rows))?;
    d.set_item("warp", PyArray1::from_slice(py, &p.scene.warp.flat()))?;
    d.set_item("table", PyArray1::from_slice(py, &p.table))?;
    if let Some(fat) = &p.fat_table {
        d.set_item("fat_table", PyArray1::from_slice(py, fat))?;
    }
    d.set_item("cells", p.grid.cells)?;
    d.set_item("step", p.grid.step)?;
    d.set_item("origin", p.grid.origin)?;
    d.set_item("z", p.grid.z)?;
    d.set_item("record", record(py, &p.record)?)?;
    d.set_item("adc_known", p.adc_known)?;
    d.set_item("slice_mm", p.slice_mm)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (rows, warp, table, cells, step, origin, z, maps, labels, slope = (0.0, 0.0)))]
#[allow(clippy::too_many_arguments)]
fn patient_render_cpu(
    py: Python<'_>,
    rows: PyReadonlyArray1<'_, f64>,
    warp: [f64; 6],
    table: PyReadonlyArray1<'_, f32>,
    cells: (usize, usize),
    step: (f64, f64),
    origin: (f64, f64),
    z: f64,
    mut maps: PyReadwriteArray1<'_, f32>,
    mut labels: PyReadwriteArray1<'_, u8>,
    slope: (f64, f64),
) -> PyResult<()> {
    no_overlap(py, table.as_any(), maps.as_any())?;
    let grid = Grid {
        cells,
        step,
        origin,
        slope,
        z,
    };
    let [cx, cy, cz, radius, amp, width] = warp;
    let scene = Scene {
        rows: c_slice("rows", &rows)?.to_vec(),
        warp: Warp {
            centre: [cx, cy, cz],
            radius,
            amp,
            width,
        },
    };
    let t = c_slice("table", &table)?;
    if t.len() != tissue::N_STATE * tissue::N_TISSUE * values::COLS || maps.len() != 6 * grid.len()
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "patient_render_cpu: table or maps of the wrong size",
        ));
    }
    let m = c_slice_mut("maps", &mut maps)?;
    let l = c_slice_mut("labels", &mut labels)?;
    py.detach(|| render(&scene, t, &grid, m, l)).map_err(err)
}

/// The breathing state (0 end-expiration, 1 end-inspiration) at `times_s`, of the trace of
/// `respiratory_motion` started at the share `start` of a period.
#[pyfunction]
fn patient_breathing(times_s: Vec<f64>, period_s: f64, start: f64) -> Vec<f64> {
    breathing_state(&times_s, Trace::Breathing, period_s, start)
}

/// Every valid `(anatomy, pathology, stage)`.
#[pyfunction]
fn patient_list() -> Vec<(&'static str, &'static str, Option<&'static str>)> {
    patient::list()
}

/// Every `(detail, anatomy)` a spec may ask for.
#[pyfunction]
fn patient_details() -> Vec<(&'static str, &'static str)> {
    patient::detail::list()
}

/// `patient::body_heights`: what `spectramr_io.connected_body` makes its stations of.
#[pyfunction]
fn patient_body_heights() -> (f64, f64, f64) {
    patient::body_heights()
}

#[pyfunction]
fn patient_labels() -> Vec<&'static str> {
    tissue::LABELS.to_vec()
}

#[pyfunction]
#[pyo3(signature = (field_t = None))]
fn patient_tissue_table(field_t: Option<f64>) -> Vec<values::Listed> {
    field_t.map_or_else(values::listing, values::listing_at)
}

/// `patient::right::sections`: what `spectramr_io.chamber_flow` makes a table of.
#[pyfunction]
fn patient_right_sections<'py>(
    py: Python<'py>,
    long: f64,
    want: f64,
    heights: usize,
    z: PyReadonlyArray1<'_, f64>,
    walls: PyReadonlyArray1<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (z, walls) = (c_slice("z", &z)?, c_slice("walls", &walls)?);
    let out = patient::right::sections(long, want, heights, z, walls).map_err(err)?;
    Ok(PyArray1::from_vec(py, out))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(patient_build, m)?)?;
    m.add_function(wrap_pyfunction!(patient_render_cpu, m)?)?;
    m.add_function(wrap_pyfunction!(patient_breathing, m)?)?;
    m.add_function(wrap_pyfunction!(patient_list, m)?)?;
    m.add_function(wrap_pyfunction!(patient_right_sections, m)?)?;
    m.add_function(wrap_pyfunction!(patient_details, m)?)?;
    m.add_function(wrap_pyfunction!(patient_body_heights, m)?)?;
    m.add_function(wrap_pyfunction!(patient_labels, m)?)?;
    m.add_function(wrap_pyfunction!(patient_tissue_table, m)?)
}
