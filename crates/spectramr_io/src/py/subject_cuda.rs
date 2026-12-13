//! CUDA Subject-stage bindings (`--features cuda`): the stage table, status reasons and
//! messages, and the conversions `subject_run` (the one call of `gpu_stage.stage`) shares.
//! `gpu_init` must run first.

use super::super::backend::cuda::subject as cuda;
use super::super::core::dtype::DType;
use super::super::core::meta::Meta;
use super::super::sample::args::{Res, Ty};
use super::super::transforms::device::{self, TensorDesc};
use super::super::transforms::stage_kinds;
use super::classes::core_handles::handle_of;
use super::classes::lift_entries::borrow_tensor;
use super::classes::stage_args::{given_of, meta_pair};
#[cfg(feature = "parity")]
use super::cuda_arg::buf;
use super::plane::err;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

pub(super) type Entries = Vec<Vec<(String, Meta)>>;
/// Each item's resources (core handles).
pub(super) type Resources = Vec<Vec<(String, Res)>>;

pub(super) fn descs(
    inputs: Vec<(String, Vec<usize>, String)>,
) -> PyResult<Vec<(String, TensorDesc)>> {
    inputs
        .into_iter()
        .map(|(k, shape, dt)| {
            let dtype = DType::from_name(&dt)
                .ok_or_else(|| PyTypeError::new_err(format!("{k}: unknown dtype {dt:?}")))?;
            Ok((k, TensorDesc { shape, dtype }))
        })
        .collect()
}

pub(super) fn entries(v: &[Bound<'_, PyDict>]) -> PyResult<Entries> {
    v.iter().map(given_of).collect()
}

/// Each item's options, with its core handles and the tensor lists its spec types `ArrayList`
/// (a shell's read echoes) split off as resources (`Args::with_resources`). The lists are copied
/// to owned host arrays: the plan packs their bytes into its upload.
pub(super) fn split(name: &str, v: &[Bound<'_, PyDict>]) -> PyResult<(Entries, Resources)> {
    let spec = stage_kinds::row(name).map(|r| r.build.spec);
    let listed = |k: &str| {
        spec.is_some_and(|s| {
            s.options
                .iter()
                .any(|o| o.name == k && matches!(o.ty, Ty::ArrayList))
        })
    };
    let (mut items, mut res) = (Vec::new(), Vec::new());
    for d in v {
        let (mut given, mut held) = (Vec::new(), Vec::new());
        for (k, val) in d.iter() {
            let k = k.extract::<String>()?;
            if listed(&k) && !val.is_none() {
                let mut keep = Vec::new();
                let mut out = Vec::new();
                for (i, t) in val.try_iter()?.enumerate() {
                    out.push(borrow_tensor(&t?, &format!("{k}[{i}]"), &mut keep)?.into_owned());
                }
                held.push((k, Res::ArrayList(out)));
                continue;
            }
            match handle_of(&k, &val) {
                Ok(Some(h)) => held.push((k, Res::Core(h))),
                Ok(None) => {}
                Err(_) => {
                    let m = meta_pair(&k, &val)?;
                    given.push((k, m));
                }
            }
        }
        items.push(given);
        res.push(held);
    }
    Ok((items, res))
}

/// Every stage name the CUDA backend runs on a batch dict.
#[pyfunction]
fn gpu_stage_ops() -> Vec<&'static str> {
    cuda::names()
}

/// The host's text for status `code` of item `file_id`, from the item's aux slots and options
/// (the dict the launch took for that item) and the call's image key `image`. A negative code's
/// text is the host's warning; a positive code's, the error it raises.
#[pyfunction]
#[pyo3(signature = (name, code, file_id, aux=(0.0, 0.0), item=None, image="input"))]
fn gpu_stage_message(
    name: &str,
    code: i32,
    file_id: &str,
    aux: (f64, f64),
    item: Option<Bound<'_, PyDict>>,
    image: &str,
) -> PyResult<String> {
    let (items, _) = split(name, item.as_slice())?;
    let m = device::MsgCtx {
        aux: [aux.0, aux.1],
        file_id,
        item: items.first().map_or(&[], Vec::as_slice),
        image,
    };
    Ok(device::message(name, code, &m))
}

/// The status codes stage `name` writes, with their reasons.
/// The per-item stamps stage `name` reads under `items`' options; the caller forwards each from
/// the batch as item meta.
#[pyfunction]
fn gpu_stage_stamps(name: &str, items: Vec<Bound<'_, PyDict>>) -> PyResult<Vec<String>> {
    let (items, _) = split(name, &items)?;
    device::stamps(name, &items).map_err(err)
}

#[pyfunction]
fn gpu_stage_reasons(name: &str) -> Vec<(i32, i32, &'static str)> {
    device::reasons(name).to_vec()
}

/// The reason for status `code` of stage `name`; a code outside every range raises.
#[pyfunction]
fn gpu_stage_reason(name: &str, code: i32) -> PyResult<&'static str> {
    device::reason(name, code).map_err(err)
}

/// Device probe `name` (`subject::probe::PROBES`) over `n` values of the tensor `x` into the
/// tensor `out`, each held to the probe's bytes (parity builds).
#[cfg(feature = "parity")]
#[pyfunction]
fn gpu_probe(
    py: Python<'_>,
    name: &str,
    device: i32,
    stream: u64,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    n: usize,
) -> PyResult<()> {
    let (_, i, o) = cuda::PROBES
        .iter()
        .find(|(k, _, _)| *k == name)
        .copied()
        .ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(format!("no device probe {name:?}"))
        })?;
    let x = super::cuda_arg::at_least(buf(x, "x", device, None)?, i * n, "x")?;
    let out = super::cuda_arg::at_least(buf(out, "out", device, None)?, o * n, "out")?;
    py.detach(|| cuda::probe(name, (device, stream), (x, out), n))
        .map_err(err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    #[cfg(feature = "parity")]
    m.add_function(wrap_pyfunction!(gpu_probe, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_stage_ops, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_stage_message, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_stage_reason, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_stage_reasons, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_stage_stamps, m)?)?;
    super::subject_run::register(m)
}
