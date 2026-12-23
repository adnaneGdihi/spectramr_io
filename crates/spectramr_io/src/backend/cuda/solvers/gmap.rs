//! The device half of `grappa_gfactor`, over `gmap.cu`.

use super::kspace::DevIndices;
use super::{Arg, CudaSpace, DevVector, Module, same, u};
use crate::core::error::Result;
use crate::kernels::linalg::C64;
use crate::solvers::kspace::grappa_gfactor::{Gmap, Ops};
use crate::solvers::space::C32;
use std::ops::Range;

pub(super) static MODULE: Module = Module {
    name: "solvers_gmap.cu",
    source: concat!(
        include_str!("common.cuh"),
        include_str!("lattice.cuh"),
        include_str!("gmap.cu")
    ),
    kernels: &["gm_psi", "gm_map"],
};

impl Ops for CudaSpace {
    fn covariance(&self, v: &DevVector) -> Result<Option<Vec<C64>>> {
        let Some(l) = &self.l else {
            return Ok(None);
        };
        let read: Vec<C32> = l.read(v.ptr, v.len)?;
        let wide = |z: &C32| C64::new(z.re.into(), z.im.into());
        Ok(Some(read.iter().map(wide).collect()))
    }

    fn psi(&self, given: Option<&DevVector>, coils: usize, out: &mut DevVector) -> Result<()> {
        same("covariance copies", out.len, self.items * coils * coils)?;
        if let Some(v) = given {
            same("covariance", v.len, coils * coils)?;
        }
        let mut a = [
            Arg::P(given.map_or(0, |v| v.ptr)),
            Arg::P(out.ptr),
            u(coils),
            u(self.items),
        ];
        self.run_in(&MODULE, "gm_psi", (coils * coils, self.items), &mut a)
    }

    fn gmap(
        &self,
        job: &Gmap<DevIndices>,
        items: Range<usize>,
        weights: &DevVector,
        sens: &DevVector,
        psi: &DevVector,
        out: &mut DevVector,
    ) -> Result<()> {
        let (coils, (h, w)) = (job.coils, job.plane);
        let hw = h * w;
        same("sensitivities", sens.len, job.lead * coils * hw)?;
        same("g-factor", out.len, self.items * hw)?;
        let mut a = [
            Arg::P(weights.ptr),
            Arg::L(self.per_item(weights.len)? as u64),
            Arg::P(job.ids.start.ptr),
            Arg::P(job.ids.sources.ptr),
            u(job.sys.count()),
            u(coils),
            u(h),
            u(w),
            u(job.window.0),
            u(job.window.1),
            Arg::D(job.fraction),
            u(job.lead),
            Arg::P(sens.ptr),
            Arg::P(psi.ptr),
            Arg::P(out.ptr),
            u(items.start),
            u(items.len()),
        ];
        self.run_in(&MODULE, "gm_map", (hw, items.len()), &mut a)
    }
}
