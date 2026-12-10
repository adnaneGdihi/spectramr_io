//! A queue visit on the item path: after the subject's chain (or its `dataset[i]` item), the
//! `UniformSampler`, `WeightedSampler` or `LabelSampler` patches of one subject, drawn and cropped
//! on the worker with the GIL released.
//!
//! Bitwise the owner's sampler (`sampler(subject)` inside `draw_scope("patch:i", pass)`, frozen
//! in the digest gate's `queue` sections): the patch count is the subject's `num_samples` (else
//! `samples_per_volume`) and must fit `max_length`; the sampler's own consistency and size checks
//! run on the subject; patch `k`'s corner is the `k`-th draw keyed by the sampler's class name in
//! `draw_scope("patch:i", pass)` from the counter the chain left (a weighted sampler's centre is
//! drawn from the cumulative weights of its map, built once per visit with the GIL held, and the
//! corner is the centre less half the patch); a patch is the subject's
//! copy-on-write copy with every image cropped (no history entry, as `crop_subject`), its
//! `location` and the counter of its draw. The GIL is taken to hand the chain back, to run the
//! Python checks, and to wrap the cropped arrays into patch subjects (no voxel is copied there).
//! Peak memory: the subject after its chain plus the visit's patches. The draws and crops are
//! `batch::visit`'s; this file holds the Python side.

use super::super::super::batch::visit::{Draw, crops};
use super::super::super::transforms::stage::crop_pad::Crop;
use super::super::super::transforms::stage::{DrawKey, Missing, Select, StageCtx};
use super::super::plane::err;
use super::chain::PyHost;
use super::lift::Lifted;
use super::patches::weighted_cdf;
use super::subject::SubjectCore;
use super::tensor::torch;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyList;

/// A visit's sampler, patch count and queue length (the queue passes only the exact classes).
pub struct Visit {
    pub sampler: Py<PyAny>,
    pub size: [usize; 3],
    pub per_volume: usize,
    pub max_length: usize,
    /// The sampler's class name, which keys its draws; `UniformSampler` draws corners.
    pub kind: String,
}

impl Visit {
    pub fn new(sampler: &Bound<'_, PyAny>, per_volume: usize, max_length: usize) -> PyResult<Self> {
        let kind = sampler.get_type().name()?.to_string();
        if !matches!(
            kind.as_str(),
            "UniformSampler" | "WeightedSampler" | "LabelSampler"
        ) {
            return Err(PyValueError::new_err(format!("no Rust visit for a {kind}")));
        }
        Ok(Visit {
            size: sampler.call_method0("_size")?.extract()?,
            sampler: sampler.clone().unbind(),
            per_volume,
            max_length,
            kind,
        })
    }
}

/// The patches of the visit of sample `index`, whose chain `host` has just run under `ctx`.
pub fn patches(
    v: &Visit,
    host: &mut PyHost<'_>,
    ctx: &mut StageCtx,
    key: std::result::Result<DrawKey, Missing>,
    threads: usize,
) -> PyResult<Py<PyAny>> {
    let (base, count, draws, cdf) = Python::attach(|py| -> PyResult<_> {
        host.settle(py, ctx)?;
        let work = host.work.bind(py);
        let getattr = py.import("builtins")?.getattr("getattr")?;
        let count: usize = getattr
            .call1((work, "num_samples", v.per_volume))?
            .extract()?;
        if count > v.max_length {
            return Err(PyValueError::new_err(format!(
                "Queue max_length={} cannot hold the {count} patches sampled from one volume: \
                 raise max_length or lower samples_per_volume",
                v.max_length
            )));
        }
        // The sampler's checks run when it is called; the generator it returns is not used.
        let sampler = v.sampler.bind(py);
        sampler.call1((work,))?;
        // As the owner's generator, the map is read only when a patch is drawn.
        let cdf = if v.kind != "UniformSampler" && count > 0 {
            let map = sampler.call_method1("_map", (work,))?;
            let name = sampler.getattr("probability_map_name")?.str()?.to_string();
            Some(weighted_cdf(&map, v.size, &name)?)
        } else {
            None
        };
        let draws = work.cast::<SubjectCore>()?.get().draws();
        Ok((Lifted::new(work)?, count, draws, cdf))
    })?;
    let mut pctx = StageCtx::new(key, draws, threads);
    // A pool worker holds no GIL here.
    let d = Draw {
        kind: &v.kind,
        size: v.size,
    };
    let crop = |bounds| Crop {
        bounds,
        select: Select::default(),
    };
    let cut = crops(&d, &base.subject, count, cdf.as_deref(), &mut pctx, crop).map_err(err)?;
    Python::attach(|py| {
        let work = host.work.bind(py);
        let out = PyList::empty(py);
        for p in cut {
            let patch = work.call_method1("_plane_copy", (false,))?;
            base.derive(p.subject)
                .hand_back(&patch, p.draws, &[], &|_, _| {
                    unreachable!("a crop records nothing")
                })?;
            patch.call_method0("_plane_materialize")?;
            let location = torch(py)?.call_method1("tensor", (p.location.to_vec(),))?;
            patch.set_item("location", location)?;
            patch.call_method0("update_attributes")?;
            out.append(patch)?;
        }
        Ok(out.into_any().unbind())
    })
}
