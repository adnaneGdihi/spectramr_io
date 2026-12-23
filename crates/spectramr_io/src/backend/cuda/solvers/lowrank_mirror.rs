//! [`Mirror`] on CUDA (`lowrank_mirror.cu`).

use super::dense::DevMat;
use super::{Arg, CudaSpace, DevVector, Module, same, u};
use crate::core::error::Result;
use crate::solvers::lowrank::Mirror;
use crate::solvers::lowrank::dense::Hankel;

pub(crate) static MODULE: Module = Module {
    name: "solvers_lowrank_mirror.cu",
    source: concat!(
        include_str!("../runtime/fconst.cuh"),
        include_str!("../runtime/reduce.cuh"),
        include_str!("common.cuh"),
        include_str!("lowrank_mirror.cu")
    ),
    kernels: &["mr_seed", "mr_stack", "mr_symmetrize", "mr_fold"],
};

impl Mirror for CudaSpace {
    fn seed_basis(&self, u: &mut DevMat) -> Result<()> {
        let n = u.count * u.size();
        let mut a = [Arg::P(u.ptr), Arg::L(u.size() as u64), Arg::L(n as u64)];
        self.run_in(&MODULE, "mr_seed", (n, 1), &mut a)
    }

    fn stack(&self, g: &Hankel, x: &DevVector, xs: &mut DevVector) -> Result<()> {
        same("mirrored k-space", xs.len, 2 * x.len)?;
        let mut a = [
            Arg::P(x.ptr),
            u(g.h),
            u(g.w),
            Arg::L(g.samples() as u64),
            u(self.items),
            Arg::P(xs.ptr),
        ];
        self.run_in(&MODULE, "mr_stack", (xs.len, 1), &mut a)
    }

    fn symmetrize(&self, gram: &mut DevMat) -> Result<()> {
        let n = gram.side();
        let mut a = [Arg::P(gram.ptr), u(n), u(self.items)];
        self.run_in(
            &MODULE,
            "mr_symmetrize",
            (n / 2 * n * self.items, 1),
            &mut a,
        )
    }

    fn fold(&self, g: &Hankel, zs: &DevVector, x: &mut DevVector) -> Result<()> {
        same("folded k-space", zs.len, 2 * x.len)?;
        let mut a = [
            Arg::P(zs.ptr),
            u(g.h),
            u(g.w),
            u(g.kernel.0),
            u(g.kernel.1),
            Arg::L(g.samples() as u64),
            u(self.items),
            Arg::P(x.ptr),
        ];
        self.run_in(&MODULE, "mr_fold", (x.len, 1), &mut a)
    }
}
