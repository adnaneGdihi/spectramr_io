//! The device half of `solvers/kspace/epi_ghost` over `ghost.cu`.

use super::fit::DevTable;
use super::{Arg, CudaSpace, DevVector, Module, same, u};
use crate::core::error::Result;
use crate::solvers::kspace::epi_ghost::{Ghost, Ops};
use crate::solvers::space::Space;

pub(crate) static MODULE: Module = Module {
    name: "solvers_ghost.cu",
    source: concat!(
        include_str!("../runtime/fconst.cuh"),
        include_str!("../runtime/reduce.cuh"),
        include_str!("../runtime/cplx.cuh"),
        include_str!("common.cuh"),
        include_str!("ghost.cu")
    ),
    kernels: &["gh_take", "gh_cross_padded", "gh_fit", "gh_apply"],
};

impl Ops for CudaSpace {
    fn ghost_reference(&self, job: &Ghost, x: &DevVector, out: &mut DevVector) -> Result<()> {
        let n = job.reference();
        same("reference", x.len, job.lead * n)?;
        same("reference copies", out.len, self.items() * n)?;
        let mut a = [
            Arg::P(x.ptr),
            Arg::P(out.ptr),
            u(job.lead),
            Arg::L(n as u64),
            u(self.items()),
        ];
        self.run_in(&MODULE, "gh_take", (n, self.items()), &mut a)
    }

    fn ghost_cross(
        &self,
        job: &Ghost,
        table: &DevTable,
        reference: &DevVector,
        z: &mut DevVector,
    ) -> Result<()> {
        let fits = self.items() * job.fits();
        same("table", table.len, job.table_len())?;
        same("reference", reference.len, self.items() * job.reference())?;
        same("padded z", z.len, fits * job.padded())?;
        let mut a = [
            Arg::P(reference.ptr),
            Arg::P(table.ptr),
            Arg::P(z.ptr),
            u(job.h),
            u(job.fits()),
            u(job.lines),
            u(job.w),
            u(job.padded()),
            u(self.items()),
        ];
        self.run_in(&MODULE, "gh_cross_padded", (fits, 1), &mut a)
    }

    fn ghost_fit(
        &self,
        job: &Ghost,
        table: &DevTable,
        reference: &DevVector,
        spectrum: &DevVector,
        phasor: &mut DevVector,
        maps: &mut [DevVector],
        dead: &mut DevVector,
    ) -> Result<()> {
        let fits = self.items() * job.fits();
        same("table", table.len, job.table_len())?;
        same("reference", reference.len, self.items() * job.reference())?;
        same("phasor", phasor.len, fits * job.w)?;
        let [offset, slope, residual, valid] = maps else {
            return Err(crate::core::error::Error::Runtime(
                "epi_ghost: 4 maps".into(),
            ));
        };
        for map in [&*offset, &*slope, &*residual, &*valid] {
            same("ghost maps", map.len, fits)?;
        }
        same("spectrum", spectrum.len, fits * job.padded())?;
        same("dead segments", dead.len, fits)?;
        let mut a = [
            Arg::P(reference.ptr),
            Arg::P(table.ptr),
            Arg::P(spectrum.ptr),
            Arg::P(phasor.ptr),
            Arg::P(offset.ptr),
            Arg::P(slope.ptr),
            Arg::P(residual.ptr),
            Arg::P(valid.ptr),
            Arg::P(dead.ptr),
            u(job.h),
            u(job.fits()),
            u(job.coils),
            u(job.lines),
            u(job.w),
            u(job.padded()),
            u(self.items()),
        ];
        // One thread per fit.
        self.run_in(&MODULE, "gh_fit", (fits, 1), &mut a)
    }

    fn ghost_apply(
        &self,
        job: &Ghost,
        table: &DevTable,
        phasor: &DevVector,
        y: &mut DevVector,
    ) -> Result<()> {
        let n = job.coils * job.h * job.w;
        same("phasor", phasor.len, self.items() * job.fits() * job.w)?;
        same("coil data", y.len, self.items() * n)?;
        let mut a = [
            Arg::P(y.ptr),
            Arg::P(table.ptr),
            Arg::P(phasor.ptr),
            u(job.h),
            u(job.segments),
            u(job.coils),
            u(job.w),
            u(self.items()),
        ];
        self.run_in(&MODULE, "gh_apply", (n, self.items()), &mut a)
    }
}
