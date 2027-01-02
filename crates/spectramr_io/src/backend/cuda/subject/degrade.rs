//! The body of `Degrade` (`transforms::device::degrade`): one call per item (`degrade_items`), on
//! its slices or on its volume.

use super::degrade_items::{self, Item, Kernel, dims};
use super::{Buffers, Dev, SizeCtx};
use crate::core::error::{Error, Result};
use crate::core::scoped_par;
use crate::transforms::device::degrade::image_of;
use crate::transforms::device::sim2rank::affine_spacing;
use crate::transforms::device::{Call, Plan, build_with};
use crate::transforms::project::degrade::{Degrade, Job, TAG, Theta, degrade_pool};

/// The call of item `k`.
fn job(call: &Call, k: usize, st: &Degrade) -> Result<Job> {
    let (dims, _) = image_of(call)?;
    let (Theta::Given(theta), Some(seed)) = (&st.theta, &st.seed) else {
        return Err(Error::Value(format!(
            "{TAG}: a device call takes the theta and seed the host drew (ChainCursor)"
        )));
    };
    let held = st.image_arrays.as_deref().unwrap_or_default();
    if held.len() != st.images.len() {
        return Err(Error::Unsupported(format!(
            "{TAG}: {} plans from the values of {:?} on the host, and the device call has no host \
             copy of them; give them as arrays in inputs=...",
            st.axis,
            st.images.iter().map(|(_, i)| i).collect::<Vec<_>>()
        )));
    }
    let threads = scoped_par::threads().map_err(|e| Error::Value(e.0))?;
    let maps = st.images.iter().zip(held);
    let maps = maps
        .map(|(m, a)| st.map(m, a, dims, threads))
        .collect::<Result<_>>()?;
    let draw = (theta.get(call.image)?, seed.get(call.image)?);
    st.job(call.image, draw, affine_spacing(call, k, call.image)?, maps)
}

/// Each item's stage and call, made once per call: its inputs are whole host arrays.
fn jobs<'a>(call: &'a Call) -> Result<&'a Vec<(Degrade, Job)>> {
    let none = Vec::new();
    let one = |(k, o): (usize, &Vec<_>)| {
        let st = build_with::<Degrade>(o.clone(), call.res.get(k).unwrap_or(&none))?;
        job(call, k, &st).map(|j| (st, j))
    };
    call.prepared
        .once(|| call.items.iter().enumerate().map(one).collect())
}

fn items<'a>(call: &Call, jobs: &'a [(Degrade, Job)]) -> Result<Vec<Item<'a>>> {
    let ([_, c, w, h, d], _) = dims(call)?;
    let one = |(st, job): &'a (Degrade, Job)| {
        let shape = st.layout().shape([c, w, h, d]);
        let kernel = match &job.geometry {
            None => Kernel::Slices(st.slice_call(job, shape, degrade_pool(st)?, 1)),
            Some(g) => Kernel::Volume(st.volume_call(job, g, shape, 1)),
        };
        Ok(Item {
            kernel,
            options: &st.options,
            inputs: &job.inputs,
        })
    };
    jobs.iter().map(one).collect()
}

pub(super) fn bytes(_: &Plan, call: &Call, ctx: &SizeCtx) -> Result<usize> {
    let jobs = jobs(call)?;
    degrade_items::bytes(call, &items(call, jobs)?, ctx.ordinal)
}

pub(super) fn run(dev: &Dev, _: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    let jobs = jobs(call)?;
    let layout = match jobs.first() {
        Some((first, _)) if jobs.iter().all(|(s, _)| s.layout() == first.layout()) => {
            first.layout()
        }
        _ => {
            return Err(Error::Unsupported(format!(
                "{}: the items of one device call must share the phase-encode axis and the mode",
                call.name
            )));
        }
    };
    degrade_items::run(dev, call, bufs, layout, &items(call, jobs)?)
}
