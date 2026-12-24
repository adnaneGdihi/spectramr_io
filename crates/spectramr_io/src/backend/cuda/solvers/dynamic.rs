//! The device half of `solvers/dynamic`: the weights of an iteration and their product
//! (`dynamic.cu`).

use super::{Arg, CudaSpace, DevScalars, DevVector, Module, coef, same, u};
use crate::core::error::Result;
use crate::solvers::dynamic::{Ops, Smooth, packed};
use crate::solvers::space::{C32, Coef, Corner, Space};

pub(crate) static MODULE: Module = Module {
    name: "solvers_dynamic.cu",
    source: concat!(
        include_str!("../runtime/fconst.cuh"),
        include_str!("../runtime/reduce.cuh"),
        include_str!("common.cuh"),
        include_str!("dynamic.cu")
    ),
    kernels: &["dy_power", "dy_weigh", "dy_seed", "dy_smooth", "dy_roll"],
};

impl Ops for CudaSpace {
    fn power_weights(
        &self,
        p: f64,
        scale: &DevScalars,
        x: &DevVector,
        w: &mut DevVector,
        q: &mut DevVector,
    ) -> Result<()> {
        let n = self.per_item(x.len)?;
        same("weighted", q.len, x.len)?;
        same("weights", w.len, self.items * packed(n))?;
        let mut a = [
            Arg::D(p),
            Arg::P(scale.ptr),
            Arg::P(x.ptr),
            Arg::P(w.ptr),
            Arg::P(q.ptr),
            Arg::L(n as u64),
            u(self.items),
        ];
        self.run_in(&MODULE, "dy_power", (n, self.items), &mut a)
    }

    fn weigh_add(
        &self,
        w: &DevVector,
        x: &DevVector,
        k: Coef<DevScalars>,
        z: &DevVector,
        y: &mut DevVector,
    ) -> Result<()> {
        let n = self.per_item(x.len)?;
        same("weighted", y.len, x.len)?;
        same("weighted", z.len, x.len)?;
        same("weights", w.len, self.items * packed(n))?;
        let [s, k] = coef(k);
        let (w, x, z, y) = (Arg::P(w.ptr), Arg::P(x.ptr), Arg::P(z.ptr), Arg::P(y.ptr));
        let mut a = [w, x, s, k, z, y, Arg::L(n as u64), u(self.items)];
        self.run_in(&MODULE, "dy_weigh", (n, self.items), &mut a)
    }

    fn smooth_power(
        &self,
        kind: Smooth,
        eps: &DevScalars,
        (h, w): (usize, usize),
        corner: Corner,
        x: &DevVector,
        out: &mut DevVector,
    ) -> Result<()> {
        let n = self.per_item(x.len)?;
        same("weights", out.len, self.items * packed(n))?;
        let mut a = [
            Arg::U(kind as u32),
            Arg::P(eps.ptr),
            u(h),
            u(w),
            u(corner.0),
            u(corner.1),
            Arg::P(x.ptr),
            Arg::P(out.ptr),
            Arg::L(n as u64),
            u(self.items),
        ];
        self.run_in(&MODULE, "dy_smooth", (n, self.items), &mut a)
    }

    fn roll(
        &self,
        (h, w): (usize, usize),
        by: (usize, usize),
        x: &DevVector,
        y: &mut DevVector,
    ) -> Result<()> {
        let n = self.per_item(x.len)?;
        same("rolled", y.len, x.len)?;
        same("planes", n % (h * w).max(1), 0)?;
        let mut a = [
            Arg::P(x.ptr),
            Arg::P(y.ptr),
            u(h),
            u(w),
            u(by.0 % h),
            u(by.1 % w),
            Arg::L(n as u64),
            u(self.items),
        ];
        self.run_in(&MODULE, "dy_roll", (n, self.items), &mut a)
    }

    fn matrix(&self, m: &DevVector, len: usize) -> Result<Option<Vec<C32>>> {
        same("matrix", m.len, len)?;
        match &self.l {
            Some(l) => l.read(m.ptr, len).map(Some),
            None => Ok(None),
        }
    }

    fn seed(&self, limit: &DevScalars, z: &DevVector, x: &mut DevVector) -> Result<()> {
        let n = self.per_item(x.len)?;
        same("seeded", z.len, x.len)?;
        let (limit, z, x) = (Arg::P(limit.ptr), Arg::P(z.ptr), Arg::P(x.ptr));
        let mut a = [limit, z, x, Arg::L(n as u64), u(self.items)];
        self.run_in(&MODULE, "dy_seed", (n, self.items), &mut a)
    }

    fn share(&self, x: &DevVector, y: &mut DevVector) -> Result<()> {
        let n = self.per_item(y.len)?;
        if x.len != n {
            return self.copy(x, y);
        }
        let Some(l) = &self.l else {
            return Ok(());
        };
        (0..self.items).try_for_each(|i| l.copy(y.ptr + (8 * n * i) as u64, x.ptr, 8 * n))
    }
}

/// Every `Module` of this file, for the compile gate.
#[cfg(test)]
pub(super) const MODULES: &[&super::Module] = &[&MODULE];

/// How close each method of the lane is to the host, with the test that holds it there.
#[cfg(test)]
pub(super) const PRECISION: &[super::Row] = {
    use crate::backend::cuda::precision_tests::Class::RelPeak;
    const T: &str = "test_solvers_dynamic_cuda.py";
    const P: &str = "test_solvers_priors_cuda.py";
    &[
        ("solver:complex_difference", RelPeak(1e-4), T),
        ("solver:constrained_sense", RelPeak(1e-4), P),
        ("solver:grasp", RelPeak(1e-4), T),
        // A hard threshold is discontinuous: the bound holds on data whose coefficients keep a
        // distance from it, which the test states and checks.
        ("solver:iht", RelPeak(1e-4), P),
        ("solver:irls", RelPeak(1e-4), T),
        ("solver:kt_blast", RelPeak(1e-4), T),
        ("solver:kt_focuss", RelPeak(1e-4), T),
        ("solver:kt_pca", RelPeak(1e-4), "test_solvers_kt_pca.py"),
        ("solver:kt_slr", RelPeak(1e-4), T),
        ("solver:nlcg", RelPeak(1e-4), P),
        ("solver:storm", RelPeak(1e-4), P),
        ("solver:storm_nufft", RelPeak(1e-4), P),
        ("solver:xd_grasp", RelPeak(1e-4), T),
    ]
};
