//! `SfcKeysCore`: the `SFCConformalFMRIKeysWrapper` keys (`transforms::project::sfc_keys`) attached
//! in place to a plain dict sample. The sample's tensors are read for dtype, shape and device only,
//! never their data, so a CUDA sample is served without a copy; the grid, the design matrix and the
//! `conformal_map` Jacobian are built on the host and moved to the reference's device, the owner's
//! placement. An unknown option raises by name. It pickles by its options.
//! Peak memory: the grid, `B * 64 * 64 * 2` elements.

use super::super::super::core::dtype::DType;
use super::super::super::sample::args::Args;
use super::super::super::sample::subject::Meta;
use super::super::super::transforms::project::sfc_keys::{Out, SfcKeys, TensorInfo, Value, View};
use super::super::super::transforms::project::sfc_keys_conformal::ConformalMap;
use super::super::super::transforms::stage::StageSpec;
use super::super::plane::err;
use super::meta_py::{As, meta_in, meta_out};
use super::tensor::{from_array, torch};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use std::collections::HashMap;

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
        Ok(Self { stage })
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
        let outs = self.stage.attach(&read(sample)?).map_err(err)?;
        let device = ["image", "input", "target"]
            .iter()
            .find_map(|k| {
                sample
                    .get_item(k)
                    .ok()
                    .flatten()
                    .filter(|v| matches!(slot(v), Ok(Slot::Tensor(_))))
            })
            .map(|r| r.getattr("device"))
            .transpose()?;
        for (key, out) in outs {
            let value = match out {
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
            sample.set_item(key, value)?;
        }
        Ok(sample.clone())
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<SfcKeysCore>()
}
