//! Python bindings of `kernels/saturation`: the checked specification and the CPU path.
//! `spectramr_io.saturation_entries` owns the arrays.

use super::super::kernels::saturation::{self as sat, Lineshape, Maps, Solute, Spec};
use super::plane::{err, threads_of};
use super::{c_slice, c_slice_mut};
use numpy::{PyReadonlyArray1, PyReadwriteArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[pyclass(name = "SaturationSpec", frozen)]
pub(super) struct PySpec {
    pub s: Spec,
}

#[pymethods]
impl PySpec {
    /// Times in s, amplitudes in uT, offsets in ppm; `solutes` are `(ppm, t1, t2)`, `images`
    /// `(offset, amplitude)`, `fields` the row of B0 and B1+ of each image (None: one for all).
    #[new]
    #[pyo3(signature = (field_t, solutes, bound_t1_s, lineshape, pulse, step_s, pulses, gap_s, delay_s,
                        tr_s, flip_deg, steady, images, fields=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        field_t: f64,
        solutes: Vec<[f64; 3]>,
        bound_t1_s: f64,
        lineshape: &str,
        pulse: Vec<f64>,
        step_s: f64,
        pulses: usize,
        gap_s: f64,
        delay_s: f64,
        tr_s: f64,
        flip_deg: f64,
        steady: bool,
        images: Vec<[f64; 2]>,
        fields: Option<Vec<usize>>,
    ) -> PyResult<Self> {
        let s = Spec {
            field_t,
            solutes: solutes
                .iter()
                .map(|&[ppm, t1_s, t2_s]| Solute { ppm, t1_s, t2_s })
                .collect(),
            bound_t1_s,
            lineshape: Lineshape::from_name(lineshape).map_err(err)?,
            pulse,
            step_s,
            pulses,
            gap_s,
            delay_s,
            tr_s,
            flip_deg,
            steady,
            images,
            fields: fields.unwrap_or_default(),
        };
        s.check().map_err(err)?;
        Ok(PySpec { s })
    }

    /// Rows of the pool maps: ratio, rate, T2 (us) and ppm of the bound pool, ratio and rate per solute.
    fn rows(&self) -> usize {
        self.s.rows()
    }

    fn images(&self) -> usize {
        self.s.images.len()
    }

    fn flat(&self) -> Vec<f64> {
        self.s.flat()
    }

    /// `maps` are t1_ms, t2_ms, pd, ppm and, a row per `fields`, b0_hz, b1_scale; `out` `(image, cell)`, flat.
    #[pyo3(signature = (maps, pools, out, threads=None))]
    fn prepare_cpu(
        &self,
        py: Python<'_>,
        maps: Vec<PyReadonlyArray1<'_, f32>>,
        pools: PyReadonlyArray1<'_, f32>,
        mut out: PyReadwriteArray1<'_, f32>,
        threads: Option<usize>,
    ) -> PyResult<()> {
        let t = threads_of(threads)?;
        let names = ["t1_ms", "t2_ms", "pd", "ppm", "b0_hz", "b1_scale"];
        if maps.len() != names.len() {
            return Err(PyValueError::new_err(format!("maps must be {names:?}")));
        }
        let mut s: [&[f32]; 6] = [&[]; 6];
        for ((slot, m), name) in s.iter_mut().zip(&maps).zip(names) {
            *slot = c_slice(name, m)?;
        }
        let maps = Maps {
            t1_ms: s[0],
            t2_ms: s[1],
            pd: s[2],
            ppm: s[3],
            b0_hz: s[4],
            b1: s[5],
            pools: c_slice("pools", &pools)?,
        };
        if out.len()? != self.s.images.len() * maps.pd.len() {
            return Err(PyValueError::new_err("out must hold (image, cell) values"));
        }
        let out = c_slice_mut("out", &mut out)?;
        py.detach(|| {
            out.copy_from_slice(&sat::prepare(&self.s, &maps, t)?);
            Ok(())
        })
        .map_err(err)
    }
}

/// Seconds: the lineshape `name` of a bound pool of `t2_us` at `offset_hz`.
#[pyfunction]
fn saturation_lineshape(name: &str, offset_hz: f64, t2_us: f64) -> PyResult<f64> {
    if !(offset_hz.is_finite() && t2_us.is_finite() && t2_us > 0.0) {
        return Err(PyValueError::new_err(
            "saturation_lineshape: needs a finite offset and a positive T2",
        ));
    }
    Ok(Lineshape::from_name(name)
        .map_err(err)?
        .g(offset_hz, t2_us * 1e-6))
}

/// Raises what the status bits of the device kernel mean.
#[pyfunction]
fn saturation_refusal(flags: u32) -> PyResult<()> {
    match flags {
        0 => Ok(()),
        f => Err(err(sat::refusal(f))),
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySpec>()?;
    m.add_function(wrap_pyfunction!(saturation_lineshape, m)?)?;
    m.add_function(wrap_pyfunction!(saturation_refusal, m)?)
}
