//! The body of `Degrade` (`transforms::device::degrade`): one call per item (`degrade_items`), on
//! its slices or on its volume.

use super::degrade_items::{self, Item, Kernel, dims};
use super::{Buffers, Dev, SizeCtx};
use crate::core::error::{Error, Result};
use crate::transforms::device::degrade::{job, stages};
use crate::transforms::device::{Call, Plan};
use crate::transforms::project::degrade::{Degrade, Job, degrade_pool};

fn jobs(call: &Call) -> Result<Vec<(Degrade, Job)>> {
    let all = stages(call)?.into_iter().enumerate();
    all.map(|(k, st)| job(call, k, &st).map(|j| (st, j)))
        .collect()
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
    degrade_items::bytes(call, &items(call, &jobs)?, ctx.ordinal)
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
    degrade_items::run(dev, call, bufs, layout, &items(call, &jobs)?)
}
