//! `ChainCursor`: a plane chain planned for a device batch (`transforms::stage::cursor`). Each
//! `next` says which stage to call, on which items, with which options and stream keys, and what
//! host metadata the stage publishes; `spectramr_io.gpu_chain.run_chain` makes the calls. The
//! tree, the gates and the draws are the host chain's own. Peak memory: the drawn parameters.

use super::super::super::core::geometry::Affine;
use super::super::super::sample::Kind;
use super::super::super::sample::subject::Meta;
use super::super::super::transforms::stage::cursor::{Cursor, ImageCall, Next, Work};
use super::super::super::transforms::stage::{
    DrawKey, ImageDesc, ItemDesc, Node, Options, Published, StageCtx,
};
use super::super::plane::err;
use super::chain::warn;
use super::meta_py::{As, meta_in, meta_out};
use super::stages::{self, Plan};
use pyo3::exceptions::{PyNotImplementedError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// An image of the batch: name, `(B, C, X, Y[, Z])`, the items' types and row-major affines, and
/// a number equal for images over one buffer.
type BatchImage = (String, Vec<usize>, Vec<String>, Vec<[f64; 16]>, usize);
/// One device call: image (None: the batch), one options dict per item, stream keys.
type Call<'py> = (Option<String>, Vec<Bound<'py, PyDict>>, Option<Vec<u64>>);
/// What a stage publishes for one item: `[(image, affine)]` and `{entry: value}`.
type Told<'py> = (Vec<(String, Affine)>, Bound<'py, PyDict>);
/// `(stage, rows, calls, per row what it publishes, [(image, the images it also serves)])`.
type Step<'py> = (
    String,
    Vec<usize>,
    Vec<Call<'py>>,
    Vec<Told<'py>>,
    Vec<(String, Vec<String>)>,
);

#[pyclass(module = "spectramr_io")]
pub struct ChainCursor {
    plan: Plan,
    node: Node,
    cursor: Cursor,
}

fn affine(v: &[f64; 16]) -> Affine {
    std::array::from_fn(|r| std::array::from_fn(|c| v[4 * r + c]))
}

fn kind(name: &str, t: &str) -> PyResult<Kind> {
    match t {
        "intensity" => Ok(Kind::Scalar),
        "label" => Ok(Kind::Label),
        _ => Err(PyValueError::new_err(format!(
            "image {name:?} has type {t:?}, not \"intensity\" or \"label\""
        ))),
    }
}

/// An array value as nested lists, the form the device's option reader takes.
fn plain(m: Meta) -> Meta {
    match m {
        Meta::Floats { shape, values, .. } if shape.len() == 2 => {
            let row = |r: &[f64]| Meta::List(r.iter().map(|&v| Meta::Float(v)).collect());
            Meta::List(values.chunks(shape[1].max(1)).map(row).collect())
        }
        Meta::Map(v) => Meta::Map(v.into_iter().map(|(k, m)| (k, plain(m))).collect()),
        m => m,
    }
}

/// `step`'s `_plane_keeps(images)`: whether it leaves an item unchanged, from each image's
/// `((C, X, Y, Z), affine)` alone. Read from its own class, as a subclass may do more; a gated
/// step draws, so it has none.
fn hook<'py>(step: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyAny>>> {
    if stages::own_class_attr(step, "_plane_keeps")?.is_none() || stages::gate(step)?.p < 1.0 {
        return Ok(None);
    }
    step.getattr("_plane_keeps").map(Some)
}

fn keeps(step: &Bound<'_, PyAny>, item: &ItemDesc<'_>, r: usize) -> PyResult<()> {
    let images = PyDict::new(step.py());
    for i in &item.0 {
        images.set_item(i.name, (i.shape, *i.affine))?;
    }
    if step.call_method1("_plane_keeps", (images,))?.is_truthy()? {
        return Ok(());
    }
    Err(PyNotImplementedError::new_err(format!(
        "{} changes item {r} of the batch, and a device chain runs no Python step",
        step.get_type().name()?
    )))
}

/// A stage's declared options.
fn own<'py>(op: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    match op.getattr_opt("_plane_options")? {
        Some(f) => Ok(f.call0()?.cast_into::<PyDict>()?),
        None => Ok(PyDict::new(op.py())),
    }
}

/// [`own`] as values Rust compares; `None` when one has no such form.
fn comparable(op: &Bound<'_, PyAny>) -> Option<Options> {
    let options = own(op).ok()?;
    let read = |(k, v): (Bound<'_, PyAny>, Bound<'_, PyAny>)| {
        Some((k.extract().ok()?, meta_in(&v, false).ok()??))
    };
    options.iter().map(read).collect()
}

impl ChainCursor {
    fn calls<'py>(
        &self,
        op: &Bound<'py, PyAny>,
        work: Work,
        rows: usize,
    ) -> PyResult<(Option<&'static str>, Vec<Call<'py>>)> {
        let py = op.py();
        let (twin, calls) = match work {
            Work::Nothing | Work::Python => return Ok((None, Vec::new())),
            Work::Batch(seeds) => {
                let o = own(op)?;
                return Ok((None, vec![(None, vec![o; rows], seeds)]));
            }
            Work::Images { twin, calls } => (twin, calls),
        };
        let base = if twin.is_some() {
            PyDict::new(py)
        } else {
            own(op)?
        };
        let call = |c: ImageCall| -> PyResult<Call<'py>> {
            let options = c.options.into_iter().map(|o| {
                let d = base.copy()?;
                for (k, v) in o {
                    d.set_item(k, meta_out(py, &plain(v), As::Python)?)?;
                }
                Ok(d)
            });
            Ok((Some(c.image), options.collect::<PyResult<_>>()?, c.seeds))
        };
        Ok((twin, calls.into_iter().map(call).collect::<PyResult<_>>()?))
    }
}

#[pymethods]
impl ChainCursor {
    /// `chain` for one item per entry of `samples`, their draws keyed by `(root, pass_index,
    /// sample)` from the counters `counters` on. A step no device chain runs raises here.
    #[new]
    fn new(
        chain: &Bound<'_, PyAny>,
        root: &Bound<'_, PyAny>,
        pass_index: i64,
        samples: Vec<String>,
        counters: Vec<u64>,
    ) -> PyResult<Self> {
        if samples.len() != counters.len() {
            return Err(PyValueError::new_err(format!(
                "{} draw counters for {} samples",
                counters.len(),
                samples.len()
            )));
        }
        let mut plan = Plan::default();
        let node = stages::node(chain, &mut plan)?;
        let mut refused = Vec::new();
        for (step, name) in plan.python.iter().zip(plan.python_names(chain.py())?) {
            if hook(step.bind(chain.py()))?.is_none() {
                refused.push(name);
            }
        }
        if !refused.is_empty() {
            return Err(PyNotImplementedError::new_err(format!(
                "a device chain runs no Python step, and these members are: {refused:?}"
            )));
        }
        let root = root.str()?.to_string();
        let item = |(sample, draws)| {
            let key = DrawKey {
                root: root.clone(),
                pass: pass_index,
                sample,
            };
            StageCtx::new(Ok(key), draws, 1)
        };
        let items = samples.into_iter().zip(counters).map(item).collect();
        let cursor = Cursor::new(&node, items).map_err(err)?;
        Ok(ChainCursor { plan, node, cursor })
    }

    /// Each item's draw counter, as the host chain leaves its subject's.
    #[getter]
    fn counters(&self) -> Vec<u64> {
        self.cursor.counters()
    }

    /// The next stage some item runs, or None at the end. `images` describe the batch as the
    /// calls made so far left it.
    fn next<'py>(
        &mut self,
        py: Python<'py>,
        images: Vec<BatchImage>,
    ) -> PyResult<Option<Step<'py>>> {
        let b = self.cursor.counters().len();
        let mut parsed = Vec::with_capacity(images.len());
        for (name, shape, types, affines, buffer) in &images {
            let (rank, n) = (shape.len(), [types.len(), affines.len()]);
            if !(rank == 4 || rank == 5) || shape[0] != b || n != [b, b] {
                return Err(PyValueError::new_err(format!(
                    "image {name:?} of shape {shape:?} with {} types and {} affines is no \
                     (B, C, X, Y[, Z]) batch of {b} items",
                    n[0], n[1]
                )));
            }
            let kinds: Vec<Kind> = (types.iter())
                .map(|t| kind(name, t))
                .collect::<PyResult<_>>()?;
            let affines: Vec<Affine> = affines.iter().map(affine).collect();
            let depth = shape.get(4).copied().unwrap_or(1);
            parsed.push((
                name,
                [shape[1], shape[2], shape[3], depth],
                kinds,
                affines,
                *buffer,
            ));
        }
        let describe = |r: usize| {
            let image = parsed
                .iter()
                .map(|(name, shape, kinds, affines, buffer)| ImageDesc {
                    name: name.as_str(),
                    shape: *shape,
                    kind: kinds[r],
                    affine: &affines[r],
                    buffer: Some(*buffer),
                });
            ItemDesc(image.collect())
        };
        let descs: Vec<ItemDesc<'_>> = (0..b).map(describe).collect();
        let own = |id: u32| comparable(self.plan.ops[id as usize].bind(py));
        let next = loop {
            match self.cursor.next(&self.node, &descs, &own).map_err(err)? {
                None => return Ok(None),
                Some(n) if n.work == Work::Python => {
                    let step = self.plan.python[n.id as usize].bind(py);
                    n.rows.iter().try_for_each(|&r| keeps(step, &descs[r], r))?;
                }
                Some(n) => break n,
            }
        };
        for ctx in self.cursor.contexts() {
            warn(py, ctx)?;
        }
        let Next {
            id,
            rows,
            work,
            published,
            once,
        } = next;
        let op = self.plan.ops[id as usize].bind(py);
        let (twin, calls) = self.calls(op, work, rows.len())?;
        let name = match twin {
            Some(t) => t.to_owned(),
            None => op.getattr("_plane_stage")?.extract()?,
        };
        let published = published.into_iter().map(|Published { affines, entries }| {
            let d = PyDict::new(py);
            for (k, v) in entries {
                d.set_item(k, meta_out(py, &v, As::Tensor)?)?;
            }
            Ok((affines, d))
        });
        Ok(Some((
            name,
            rows,
            calls,
            published.collect::<PyResult<_>>()?,
            once,
        )))
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<ChainCursor>()
}
