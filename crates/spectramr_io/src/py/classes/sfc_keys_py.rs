//! `SfcKeysCore`: the `SFCConformalFMRIKeysWrapper` keys (`transforms::project::sfc_keys`) attached
//! in place to a plain dict sample. The sample's tensors are read for dtype, shape and device only,
//! never their data, so a CUDA sample is served without a copy; the grid, the design matrix and the
//! `conformal_map` Jacobian are built on the host and moved to the reference's device, the owner's
//! placement. An unknown option raises by name. It pickles by its options.
//! The jacobian, grid and design matrix depend only on shape, dtype and device, so each instance keeps
//! the built tensor per `(key, shape, dtype, device)` and hands the same tensor to every later sample,
//! as the Python owner's cache did; consumers only read them (collation copies). The cache is not
//! pickled and holds at most `CACHE_CAP` entries.
//! Peak memory: the grid, `B * 64 * 64 * 2` elements, times the cached shapes.

use super::super::super::core::dtype::DType;
use super::super::super::sample::args::Args;
use super::super::super::sample::subject::Meta;
use super::super::super::transforms::project::sfc_keys::{
    Out, SfcKeys, TensorInfo, Value, View, Want,
};
use super::super::super::transforms::project::sfc_keys_conformal::{ConformalMap, Plane};
use super::super::super::transforms::stage::StageSpec;
use super::super::plane::err;
use super::meta_py::{As, meta_in, meta_out};
use super::tensor::{from_array, torch};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use std::collections::HashMap;
use std::sync::Mutex;

/// Distinct shapes kept per instance; past it the cache starts over (a run sees one or two).
const CACHE_CAP: usize = 16;

/// `(output key, b, h, w, dtype name, device)`; `h`/`w` are 0 for the grid and design matrix.
type CacheKey = (&'static str, usize, usize, usize, &'static str, String);

fn cache_key(key: &'static str, w: &Want, device: &str) -> Option<CacheKey> {
    let d = device.to_owned();
    match *w {
        Want::Jacobian(Plane { b, h, w, f32_out }) => {
            Some((key, b, h, w, if f32_out { "f32" } else { "f64" }, d))
        }
        Want::Grid { b, dtype } | Want::Design { b, dtype } => {
            Some((key, b, 0, 0, dtype.name(), d))
        }
        _ => None,
    }
}

/// The keys the stage reads; every other entry of the sample is left alone.
const READ: [&str; 14] = [
    "image",
    "input",
    "target",
    "kspace",
    "conformal_jacobian",
    "_conformal_jacobian_override",
    "_cortex_flatten_grid_override",
    "_design_matrix_override",
    "scanner_id",
    "site_id",
    "field_strength",
    "scanner",
    "vendor",
    "site",
];

enum Slot {
    Tensor(TensorInfo),
    Plain(Meta),
    Opaque,
}

struct Dict(HashMap<String, Slot>);

impl View for Dict {
    fn get(&self, key: &str) -> Option<Value<'_>> {
        Some(match self.0.get(key)? {
            Slot::Tensor(t) => Value::Tensor(*t),
            Slot::Plain(m) => Value::Plain(m),
            Slot::Opaque => Value::Opaque,
        })
    }
}

fn slot(v: &Bound<'_, PyAny>) -> PyResult<Slot> {
    if v.is_instance(&torch(v.py())?.getattr("Tensor")?)? {
        let name = v.getattr("dtype")?.str()?.to_string();
        let dtype = DType::from_torch_name(&name)
            .ok_or_else(|| PyTypeError::new_err(format!("the plane holds no {name}")))?;
        let shape: Vec<usize> = v.getattr("shape")?.extract()?;
        return Ok(Slot::Tensor(TensorInfo::of(dtype, &shape)));
    }
    Ok(meta_in(v, false)
        .ok()
        .flatten()
        .map_or(Slot::Opaque, Slot::Plain))
}

fn read(sample: &Bound<'_, PyDict>) -> PyResult<Dict> {
    let mut m = HashMap::new();
    for k in READ {
        if let Some(v) = sample.get_item(k)? {
            m.insert(k.to_owned(), slot(&v)?);
        }
    }
    Ok(Dict(m))
}

#[pyclass(name = "SfcKeysCore", module = "spectramr_io", frozen)]
pub struct SfcKeysCore {
    stage: SfcKeys,
    cache: Mutex<HashMap<CacheKey, Py<PyAny>>>,
}

impl SfcKeysCore {
    fn cached(&self, py: Python<'_>, k: &CacheKey) -> Option<Py<PyAny>> {
        let c = self
            .cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        c.get(k).map(|t| t.clone_ref(py))
    }

    fn keep(&self, k: CacheKey, t: Py<PyAny>) {
        let mut c = self
            .cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if c.len() >= CACHE_CAP && !c.contains_key(&k) {
            c.clear();
        }
        c.insert(k, t);
    }
}

#[pymethods]
impl SfcKeysCore {
    #[new]
    #[pyo3(signature = (**options))]
    fn new(options: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut given = Vec::new();
        for (k, v) in options.into_iter().flat_map(|d| d.iter()) {
            let meta = meta_in(&v, false)?
                .ok_or_else(|| PyTypeError::new_err("an option must be a plain value"))?;
            given.push((k.extract::<String>()?, meta));
        }
        let args = Args::new(&SfcKeys::SPEC, &given).map_err(|r| err(r.into()))?;
        let stage = SfcKeys::build(&args).map_err(|r| err(r.into()))?;
        args.finish().map_err(|r| err(r.into()))?;
        Ok(Self {
            stage,
            cache: Mutex::new(HashMap::new()),
        })
    }

    /// The resolved options, for provenance and pickling.
    fn options<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s = &self.stage;
        let d = PyDict::new(py);
        for (k, v) in [
            ("conformal_jacobian", s.jacobian),
            ("cortex_flatten_grid", s.grid),
            ("glm_design_matrix", s.design),
            ("scanner_id", s.scanner),
            ("site_id", s.site),
            ("field_strength", s.field_strength),
        ] {
            d.set_item(k, v)?;
        }
        let default = s.field_default.map_or(Meta::None, Meta::Float);
        d.set_item(
            "field_strength_default",
            meta_out(py, &default, As::Python)?,
        )?;
        d.set_item("glm_design_n_timepoints", s.n_timepoints)?;
        let c = s.conformal.as_ref();
        let (name, radius, mobius) = match c.map(|c| &c.map) {
            None => (None, None, None),
            Some(ConformalMap::Radial { radius }) => (Some("radial"), Some(*radius), None),
            Some(ConformalMap::Mobius { re, im, theta }) => {
                (Some("mobius"), None, Some((*re, *im, *theta)))
            }
        };
        d.set_item("conformal_map", name)?;
        d.set_item("dc_alpha", c.map(|c| c.dc_alpha))?;
        d.set_item("conformal_radius", radius)?;
        d.set_item("conformal_mobius_alpha_re", mobius.map(|m| m.0))?;
        d.set_item("conformal_mobius_alpha_im", mobius.map(|m| m.1))?;
        d.set_item("conformal_mobius_theta", mobius.map(|m| m.2))?;
        Ok(d)
    }

    fn __getnewargs_ex__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(
            py,
            [PyTuple::empty(py).into_any(), self.options(py)?.into_any()],
        )
    }

    /// Attaches the keys to `sample` in place and returns it; a failure writes nothing.
    fn __call__<'py>(&self, sample: &Bound<'py, PyDict>) -> PyResult<Bound<'py, PyDict>> {
        let py = sample.py();
        let wants = self.stage.want(&read(sample)?).map_err(err)?;
        let tensor_cls = torch(py)?.getattr("Tensor")?;
        let mut device = None;
        for k in ["image", "input", "target"] {
            if let Some(v) = sample.get_item(k)?
                && v.is_instance(&tensor_cls)?
            {
                device = Some(v.getattr("device")?);
                break;
            }
        }
        let device_name: String = match &device {
            Some(d) => d.str()?.extract()?,
            None => String::new(),
        };
        // Built in full before the first write (lock released across every Python call).
        let mut values = Vec::with_capacity(wants.len());
        for (key, want) in wants {
            let ck = cache_key(key, &want, &device_name);
            if let Some(t) = ck.as_ref().and_then(|k| self.cached(py, k)) {
                values.push((key, t.into_bound(py)));
                continue;
            }
            let value = match self.stage.build_key(want).map_err(err)? {
                Out::Pass(from) => sample
                    .get_item(from)?
                    .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(from))?,
                Out::New(array, on_ref) => {
                    let t = from_array(py, array)?;
                    match (&device, on_ref) {
                        (Some(d), true) => t.call_method1("to", (d,))?,
                        _ => t,
                    }
                }
            };
            if let Some(k) = ck {
                self.keep(k, value.clone().unbind());
            }
            values.push((key, value));
        }
        for (key, value) in values {
            sample.set_item(key, value)?;
        }
        Ok(sample.clone())
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<SfcKeysCore>()
}
