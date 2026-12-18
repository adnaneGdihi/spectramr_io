//! Python surface of the self-calibrated noise-covariance fit (`coils/noisefit`) and its store
//! (`core/noise_store.rs`). The CPU entry takes numpy arrays and a caller-owned `out`; the CUDA
//! entry (`noise_fit_cuda.rs`) takes device pointers. `spectramr_io.noise_fit` picks by device.

use super::plane::{dtype_name, err, no_overlap, shape_of, threads_of};
use crate::coils::noisefit::{self, Calibration, Fit, Policy};
use crate::core::noise_store::{self, Entry, Groups, Header, Settings, StoreError};
use num_complex::Complex;
use numpy::{
    Element, PyReadonlyArray1, PyReadonlyArrayDyn, PyReadwriteArrayDyn, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::path::PathBuf;

pyo3::create_exception!(
    spectramr_io,
    CovarianceSettingsMismatch,
    PyValueError,
    "A noise-covariance store fitted with other settings than the reader's; `stored` and \
     `requested` are dicts of the header settings (`None` where the store has none)."
);

fn settings_dict<'py>(py: Python<'py>, s: &Settings) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("format", s.format)?;
    d.set_item("fit_slices", s.fit_slices)?;
    d.set_item("support_policy", s.support_policy.as_deref())?;
    d.set_item("acs_size", s.acs_size)?;
    d.set_item("kernel_size", s.kernel_size)?;
    d.set_item("eigen_threshold", s.eigen_threshold)?;
    Ok(d)
}

/// A store failure as its exception: the typed mismatch carries both settings, the rest map as
/// every other core error.
fn store_err(py: Python<'_>, e: StoreError) -> PyErr {
    let m = match e {
        StoreError::Mismatch(m) => m,
        StoreError::Other(e) => return err(e),
    };
    let exc = CovarianceSettingsMismatch::new_err(m.message.clone());
    let set = |name: &str, s: &Settings| -> PyResult<()> {
        exc.value(py).setattr(name, settings_dict(py, s)?)
    };
    match set("stored", &m.stored).and_then(|()| set("requested", &m.requested)) {
        Ok(()) => exc,
        Err(e) => e,
    }
}

/// `(key, file, C, interleaved re/im float32)` per stored group.
type StoredGroups = Vec<(String, String, usize, Vec<f32>)>;

/// The knobs the fit reads, validated: an unknown policy raises.
pub(super) fn settings(
    policy: &str,
    (acs_size, kernel_size): (usize, usize),
    (eigen_threshold, sigma_threshold): (f64, f64),
) -> PyResult<(Policy, Calibration)> {
    let policy = Policy::parse(policy).map_err(err)?;
    Ok((
        policy,
        Calibration {
            acs_size,
            kernel_size,
            eigen_threshold,
            sigma_threshold,
        },
    ))
}

/// What the fit measured, stamped by the caller into provenance next to the backend.
pub(super) fn info<'py>(py: Python<'py>, f: &Fit, backend: &str) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("backend", backend)?;
    d.set_item("fit_fraction", f.fit_fraction)?;
    d.set_item("sampled_fraction", f.sampled_fraction)?;
    d.set_item("restricted", f.restricted)?;
    d.set_item("condition", f.condition)?;
    Ok(d)
}

#[allow(clippy::too_many_arguments)]
fn fit_t<'py, T: noisefit_float::Float>(
    py: Python<'py>,
    kspace: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    support: &[bool],
    policy: Policy,
    cal: &Calibration,
    max_condition: f64,
    t: usize,
) -> PyResult<Fit>
where
    Complex<T>: Element,
{
    let kr: PyReadonlyArrayDyn<'_, Complex<T>> = kspace.extract()?;
    let mut ow: PyReadwriteArrayDyn<'_, Complex<T>> = out.extract()?;
    let sh = kr.shape().to_vec();
    let [s, c, h, w] = sh[..] else {
        return Err(PyValueError::new_err(format!(
            "kspace must be (S, C, H, W), got {sh:?}"
        )));
    };
    if ow.shape() != [c, c] {
        return Err(PyValueError::new_err(format!(
            "out must be ({c}, {c}) in kspace's dtype, got {:?}",
            ow.shape()
        )));
    }
    let (k, o) = (
        super::c_slice("kspace", &kr)?,
        super::c_slice_mut("out", &mut ow)?,
    );
    let fit = py
        .detach(|| noisefit::fit_host(k, (s, c, h, w), support, policy, cal, max_condition, t))
        .map_err(err)?;
    for (d, z) in o.iter_mut().zip(&fit.covariance) {
        *d = Complex::new(T::of(z.re), T::of(z.im));
    }
    Ok(fit)
}

/// The float types the fit accepts, with the one conversion the result needs.
mod noisefit_float {
    pub trait Float: crate::kernels::fft::FftReal {
        fn of(v: f64) -> Self;
    }
    impl Float for f32 {
        fn of(v: f64) -> f32 {
            v as f32
        }
    }
    impl Float for f64 {
        fn of(v: f64) -> f64 {
            v
        }
    }
}

/// `fit_scan_covariance(kspace, support, support_policy=policy)` of complex64 or complex128
/// `kspace` `(S, C, H, W)` on the host into `out` `(C, C)` of that dtype; returns what it measured.
#[pyfunction]
#[pyo3(signature = (kspace, support, out, policy="band", acs_size=24, kernel_size=6, eigen_threshold=0.95, sigma_threshold=0.02, max_condition=1e6, threads=None))]
#[allow(clippy::too_many_arguments)]
fn noise_fit_cpu<'py>(
    py: Python<'py>,
    kspace: &Bound<'py, PyAny>,
    support: PyReadonlyArray1<'_, bool>,
    out: &Bound<'py, PyAny>,
    policy: &str,
    acs_size: usize,
    kernel_size: usize,
    eigen_threshold: f64,
    sigma_threshold: f64,
    max_condition: f64,
    threads: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    no_overlap(py, kspace, out)?;
    let (policy, cal) = settings(
        policy,
        (acs_size, kernel_size),
        (eigen_threshold, sigma_threshold),
    )?;
    let sup = super::c_slice("support", &support)?.to_vec();
    let t = threads_of(threads)?;
    let fit = match dtype_name("kspace", kspace)?.as_str() {
        "complex64" => fit_t::<f32>(py, kspace, out, &sup, policy, &cal, max_condition, t),
        "complex128" => fit_t::<f64>(py, kspace, out, &sup, policy, &cal, max_condition, t),
        other => Err(PyTypeError::new_err(format!(
            "kspace must be complex64 or complex128, got {other}"
        ))),
    }?;
    let _ = shape_of(kspace)?;
    info(py, &fit, "cpu")
}

fn header(support_policy: &str, fit_slices: i64) -> PyResult<Header> {
    Policy::parse(support_policy).map_err(err)?;
    Ok(Header {
        fit_slices,
        support_policy: support_policy.to_owned(),
    })
}

/// Merges `groups` (`(key, fitted file name, (C, C) complex64 array)`) into the store under
/// `root` (a group given again replaces the stored one) and publishes it atomically.
#[pyfunction]
fn write_noise_covariances(
    py: Python<'_>,
    root: PathBuf,
    groups: Vec<(String, String, Bound<'_, PyAny>)>,
    support_policy: &str,
    fit_slices: i64,
) -> PyResult<PathBuf> {
    let h = header(support_policy, fit_slices)?;
    let mut all = Groups::new();
    for (key, file, a) in &groups {
        let r: PyReadonlyArrayDyn<'_, Complex<f32>> = a.extract().map_err(|_| {
            PyTypeError::new_err(format!("covariance of {key:?} must be a complex64 array"))
        })?;
        let c = match r.shape() {
            [a, b] if a == b => *a,
            other => {
                return Err(PyValueError::new_err(format!(
                    "covariance of {key:?} must be (C, C), got {other:?}"
                )));
            }
        };
        let sigma = super::c_slice("covariance", &r)?.to_vec();
        let e = Entry {
            file: file.clone(),
            c,
            sigma,
        };
        if all.insert(key.clone(), e).is_some() {
            return Err(PyValueError::new_err(format!(
                "group {key:?} is given twice"
            )));
        }
    }
    py.detach(|| noise_store::write(&root, &h, all))
        .map_err(|e| store_err(py, e))
}

/// Every group under `root` as `(key, file, C, interleaved re/im float32)`, sorted by key; empty
/// when none was written. A store fitted with other settings raises.
#[pyfunction]
fn read_noise_covariances(
    py: Python<'_>,
    root: PathBuf,
    support_policy: &str,
    fit_slices: i64,
) -> PyResult<StoredGroups> {
    let h = header(support_policy, fit_slices)?;
    let g = py
        .detach(|| noise_store::read(&root, &h))
        .map_err(|e| store_err(py, e))?;
    Ok(g.into_iter()
        .map(|(k, e)| {
            let flat = e.sigma.iter().flat_map(|z| [z.re, z.im]).collect();
            (k, e.file, e.c, flat)
        })
        .collect())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(noise_fit_cpu, m)?)?;
    m.add_function(wrap_pyfunction!(write_noise_covariances, m)?)?;
    m.add_function(wrap_pyfunction!(read_noise_covariances, m)?)?;
    m.add(
        "CovarianceSettingsMismatch",
        m.py().get_type::<CovarianceSettingsMismatch>(),
    )?;
    #[cfg(feature = "cuda")]
    super::noise_fit_cuda::register(m)?;
    Ok(())
}
