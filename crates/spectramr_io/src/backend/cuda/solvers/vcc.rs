//! The device half of `solvers/kspace/augment` over `vcc.cu`.

use super::{Arg, CudaSpace, DevVector, Module, u};
use crate::core::error::Result;
use crate::solvers::kspace::augment::{Ops, PHASE_FLOOR};
use crate::solvers::space::Space;

pub(crate) static MODULE: Module = Module {
    name: "solvers_vcc.cu",
    source: concat!(
        include_str!("../runtime/fconst.cuh"),
        include_str!("../runtime/hypot.cu"),
        include_str!("../runtime/reduce.cuh"),
        include_str!("common.cuh"),
        include_str!("vcc.cu")
    ),
    kernels: &["vc_conjugate", "vc_unit", "vc_imaginary"],
};

impl CudaSpace {
    /// One elementwise kernel from `x` to `out`.
    fn pointwise(&self, kernel: &'static str, x: &DevVector, out: &mut DevVector) -> Result<()> {
        super::same("image", x.len, out.len)?;
        let n = self.per_item(x.len)?;
        let mut a = [
            Arg::P(x.ptr),
            Arg::P(out.ptr),
            Arg::L(n as u64),
            u(self.items()),
        ];
        self.run_in(&MODULE, kernel, (n, self.items()), &mut a)
    }
}

impl Ops for CudaSpace {
    fn conjugate_coils(
        &self,
        coils: usize,
        (h, w): (usize, usize),
        mirror: bool,
        x: &DevVector,
        out: &mut DevVector,
    ) -> Result<()> {
        super::same("coil data", x.len, self.items() * coils * h * w)?;
        super::same("doubled coil data", out.len, 2 * x.len)?;
        let mut a = [
            Arg::P(x.ptr),
            Arg::P(out.ptr),
            u(coils),
            u(h),
            u(w),
            u(usize::from(mirror)),
            u(self.items()),
        ];
        let doubled = 2 * coils * h * w;
        self.run_in(&MODULE, "vc_conjugate", (doubled, self.items()), &mut a)
    }

    fn unit(&self, plane: usize, x: &DevVector, out: &mut DevVector) -> Result<()> {
        super::same("image", x.len, out.len)?;
        let planes = x.len / plane.max(1);
        super::same("image planes", x.len, planes * plane)?;
        let mut a = [
            Arg::P(x.ptr),
            Arg::P(out.ptr),
            Arg::F(PHASE_FLOOR),
            Arg::L(plane as u64),
            u(planes),
        ];
        // One block per plane, as the grid's second axis.
        self.run_in(&MODULE, "vc_unit", (1, planes), &mut a)
    }

    fn imaginary(&self, x: &DevVector, out: &mut DevVector) -> Result<()> {
        self.pointwise("vc_imaginary", x, out)
    }
}
