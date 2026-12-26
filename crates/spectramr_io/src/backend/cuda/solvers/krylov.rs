//! The device half of `solvers/krylov`: its Krylov operations and their kernel module. The sums
//! `V^H w` and the subtraction `w -= V c` are the nonlinear lane's kernels.

use super::nonlinear::NONLINEAR;
use super::{Arg, CudaSpace, DevScalars, DevVector, Module, same, u};
use crate::core::error::Result;
use crate::solvers::krylov::{Ops, Ratio};
use crate::solvers::nonlinear::Ops as _;
use crate::solvers::space::Space;

static KRYLOV: Module = Module {
    name: "solvers_krylov.cu",
    source: concat!(
        include_str!("../runtime/fconst.cuh"),
        include_str!("../runtime/reduce.cuh"),
        include_str!("common.cuh"),
        include_str!("complex.cuh"),
        include_str!("krylov.cu")
    ),
    kernels: &[
        "kr_ratio",
        "kr_axpy",
        "kr_clear",
        "kr_column",
        "kr_least",
        "kr_gather",
    ],
};

/// `len` float64 values per item.
pub struct DevSmall {
    pub(super) ptr: u64,
    pub(super) len: usize,
}

impl CudaSpace {
    /// `c = V^H r` over the first `k` vectors of `basis`, `k` complex numbers per item from `out`.
    fn inner(&self, (basis, k): (&DevVector, usize), r: &DevVector, out: u64) -> Result<()> {
        let (n, each) = (self.per_item(r.len)?, self.per_item(basis.len)?);
        same("inner", (k * n).max(each), each)?;
        let args = [
            Arg::P(basis.ptr),
            Arg::P(r.ptr),
            Arg::L(each as u64),
            Arg::L(n as u64),
            u(k),
            u(self.items),
        ];
        let groups = (k * self.items, 2 * k * self.items);
        let out = DevScalars::at(out);
        self.reduce_groups((&NONLINEAR, "nl_dots"), n, groups, &args, false, &out)
    }

    /// `y = y + k c x`, or `y = x + c y`.
    fn complex_axpy(
        &self,
        (k, c): (f64, &DevSmall),
        turn: bool,
        x: &DevVector,
        y: &mut DevVector,
    ) -> Result<()> {
        same("complex axpy", x.len, y.len)?;
        let n = self.per_item(x.len)?;
        let mut a = [
            Arg::P(c.ptr),
            Arg::D(k),
            Arg::U(turn.into()),
            Arg::P(x.ptr),
            Arg::P(y.ptr),
            Arg::L(n as u64),
            u(self.items),
        ];
        self.run_in(&KRYLOV, "kr_axpy", (n, self.items), &mut a)
    }
}

impl Ops for CudaSpace {
    type Small = DevSmall;

    fn small(&self, len: usize) -> Result<DevSmall> {
        let mut v = DevSmall {
            ptr: self.take(8 * len * self.items)?,
            len,
        };
        self.clear(&mut v)?;
        Ok(v)
    }

    fn clear(&self, h: &mut DevSmall) -> Result<()> {
        let n = h.len * self.items;
        let mut a = [Arg::P(h.ptr), Arg::L(n as u64)];
        self.run_in(&KRYLOV, "kr_clear", (n, 1), &mut a)
    }

    fn cdot(&self, x: &DevVector, y: &DevVector, out: &mut DevSmall) -> Result<()> {
        same("cdot", x.len, y.len)?;
        self.inner((x, 1), y, out.ptr)
    }

    fn ratio(
        &self,
        op: Ratio,
        (a, b): (&DevSmall, &DevSmall),
        gate: &DevScalars,
        out: &mut DevSmall,
    ) -> Result<()> {
        let mut a = [
            Arg::P(a.ptr),
            Arg::P(b.ptr),
            Arg::P(gate.ptr),
            Arg::P(out.ptr),
            Arg::U(op as u32),
            u(self.items),
        ];
        self.run_in(&KRYLOV, "kr_ratio", (1, self.items), &mut a)
    }

    fn add_times(&self, c: (f64, &DevSmall), x: &DevVector, y: &mut DevVector) -> Result<()> {
        self.complex_axpy(c, false, x, y)
    }

    fn follow(&self, c: &DevSmall, x: &DevVector, y: &mut DevVector) -> Result<()> {
        self.complex_axpy((1.0, c), true, x, y)
    }

    fn orthogonalise(
        &self,
        (basis, k): (&mut DevVector, usize),
        m: usize,
        w: &mut DevVector,
        (h, spare): (&mut DevSmall, &mut DevSmall),
        (active, norm2): (&DevScalars, &DevScalars),
    ) -> Result<()> {
        let (n, each) = (self.per_item(w.len)?, self.per_item(basis.len)?);
        same("Arnoldi spare", spare.len.max(2 * k), spare.len)?;
        same("Hessenberg", h.len, 2 * m * (m + 1))?;
        for pass in 0..2 {
            self.inner((basis, k), w, spare.ptr)?;
            let mut a = [
                Arg::P(basis.ptr),
                Arg::P(spare.ptr),
                Arg::P(active.ptr),
                Arg::P(w.ptr),
                Arg::L(each as u64),
                Arg::L(n as u64),
                u(k),
                u(self.items),
            ];
            self.run_in(&NONLINEAR, "nl_remove", (n, self.items), &mut a)?;
            let last = pass == 1;
            if last {
                self.dot(w, w, norm2)?;
            }
            let mut a = [
                Arg::P(spare.ptr),
                Arg::P(if last { norm2.ptr } else { 0 }),
                Arg::P(h.ptr),
                u(k),
                u(m),
                u(self.items),
            ];
            self.run_in(&KRYLOV, "kr_column", (1, self.items), &mut a)?;
        }
        self.keep(w, norm2, (basis, k))
    }

    fn least_squares(
        &self,
        m: usize,
        (norm2, active): (&DevScalars, &DevScalars),
        h: &mut DevSmall,
        y: &mut DevSmall,
    ) -> Result<()> {
        same("least squares", y.len, 2 * (m + 1))?;
        let mut a = [
            Arg::P(norm2.ptr),
            Arg::P(active.ptr),
            Arg::P(h.ptr),
            Arg::P(y.ptr),
            u(m),
            u(self.items),
        ];
        self.run_in(&KRYLOV, "kr_least", (1, self.items), &mut a)
    }

    fn accumulate(
        &self,
        (basis, m): (&DevVector, usize),
        y: &DevSmall,
        active: &DevScalars,
        x: &mut DevVector,
    ) -> Result<()> {
        let (n, each) = (self.per_item(x.len)?, self.per_item(basis.len)?);
        same("accumulate", y.len, 2 * (m + 1))?;
        let mut a = [
            Arg::P(basis.ptr),
            Arg::P(y.ptr),
            Arg::P(active.ptr),
            Arg::P(x.ptr),
            Arg::L(each as u64),
            Arg::L(n as u64),
            u(m),
            u(self.items),
        ];
        self.run_in(&KRYLOV, "kr_gather", (n, self.items), &mut a)
    }
}

/// Every `Module` of this file, for the compile gate.
#[cfg(test)]
pub(super) const MODULES: &[&super::Module] = &[&KRYLOV, &super::krylov_bands::BANDS];

/// How close each method of the lane is to the host, with the test that holds it there.
#[cfg(test)]
pub(super) const PRECISION: &[super::Row] = &[
    held("solver:lsmr_sense"),
    held("solver:minres_sense"),
    held("solver:chebyshev_sense"),
    held("solver:gmres_spirit"),
    held("solver:bicgstab_spirit"),
    held("solver:gmres_sense_b0"),
    held("solver:bicgstab_sense_b0"),
    held("solver:kaczmarz_sense"),
    held("solver:spdhg_tv_sense"),
    held("solver:os_l1_wavelet"),
    held("solver:lbfgs"),
    held("solver:prox_newton_l1_wavelet_tv"),
    held("solver:vdamp"),
];

#[cfg(test)]
const fn held(name: &'static str) -> super::Row {
    use crate::backend::cuda::precision_tests::Class::RelPeak;
    (name, RelPeak(1e-4), "test_solvers_krylov_cuda.py")
}
