//! [`Mirror`] on CUDA (`lowrank_mirror.cu`).

use super::dense::DevMat;
use super::{Arg, CudaSpace, DevScalars, DevVector, Module, same, u};
use crate::core::error::Result;
use crate::solvers::kspace::geometry::Block;
use crate::solvers::lowrank::dense::Hankel;
use crate::solvers::lowrank::{Centre, Mirror};

pub(crate) static MODULE: Module = Module {
    name: "solvers_lowrank_mirror.cu",
    source: concat!(
        include_str!("../runtime/fconst.cuh"),
        include_str!("../runtime/reduce.cuh"),
        include_str!("common.cuh"),
        include_str!("lowrank_mirror.cu")
    ),
    kernels: &["mr_peak", "mr_seed", "mr_stack", "mr_fold"],
};

impl Mirror for CudaSpace {
    fn seed_basis(&self, u: &mut DevMat) -> Result<()> {
        let n = u.count * u.size();
        let mut a = [Arg::P(u.ptr), Arg::L(u.size() as u64), Arg::L(n as u64)];
        self.run_in(&MODULE, "mr_seed", (n, 1), &mut a)
    }

    fn peak(
        &self,
        g: &Hankel,
        x: &DevVector,
        item: usize,
        b: Block,
        (row, col): Centre<DevScalars>,
    ) -> Result<()> {
        let from = (item * (x.len / self.items)) as u64;
        let at = item as u64 * 8;
        let mut a = [
            Arg::P(x.ptr + from * 8),
            u(g.coils),
            u(g.h),
            u(g.w),
            u(b.top),
            u(b.left),
            u(b.height),
            u(b.width),
            Arg::P(row.ptr + at),
            Arg::P(col.ptr + at),
        ];
        self.run_in(&MODULE, "mr_peak", (1, 1), &mut a)
    }

    fn stack(
        &self,
        g: &Hankel,
        (row, col): Centre<DevScalars>,
        x: &DevVector,
        latent: &DevVector,
        xs: &mut DevVector,
    ) -> Result<()> {
        same("mirrored k-space", xs.len, 2 * self.items * g.samples())?;
        let mut a = [
            Arg::P(x.ptr),
            Arg::L((x.len / self.items) as u64),
            Arg::P(latent.ptr),
            Arg::P(row.ptr),
            Arg::P(col.ptr),
            u(g.h),
            u(g.w),
            Arg::L(g.samples() as u64),
            u(self.items),
            Arg::P(xs.ptr),
        ];
        self.run_in(&MODULE, "mr_stack", (xs.len, 1), &mut a)
    }

    fn fold(
        &self,
        g: &Hankel,
        (row, col): Centre<DevScalars>,
        zs: &DevVector,
        out: &mut DevVector,
    ) -> Result<()> {
        same("mirrored k-space", zs.len, 2 * self.items * g.samples())?;
        let mut a = [
            Arg::P(zs.ptr),
            Arg::P(row.ptr),
            Arg::P(col.ptr),
            u(g.h),
            u(g.w),
            u(g.kernel.0),
            u(g.kernel.1),
            Arg::L(g.samples() as u64),
            Arg::L((out.len / self.items) as u64),
            u(self.items),
            Arg::P(out.ptr),
        ];
        self.run_in(&MODULE, "mr_fold", (out.len, 1), &mut a)
    }
}
