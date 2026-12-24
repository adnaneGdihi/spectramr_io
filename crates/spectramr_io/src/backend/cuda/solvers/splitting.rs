//! The device half of `solvers/splitting`: its backend operations and their kernel module, one
//! `static MODULE` over `common.cuh` and the lane's own `.cu`, launched by `CudaSpace::run_in` and
//! `CudaSpace::reduce_in`.

use super::{Arg, CudaSpace, DevVector, DevWeights, Module, coef, u};
use crate::core::error::{Error, Result};
use crate::solvers::space::{Coef, Corner, Lead};
use crate::solvers::splitting::{Group, Lines, Ops, Set, Stencil};

pub(crate) static SPLITTING: Module = Module {
    name: "solvers_splitting.cu",
    source: concat!(
        include_str!("../runtime/fconst.cuh"),
        include_str!("../runtime/reduce.cuh"),
        include_str!("common.cuh"),
        include_str!("splitting.cu")
    ),
    kernels: &[
        "sp_stencil",
        "sp_group",
        "sp_project",
        "sp_floor",
        "sp_lines",
        "sp_laplacian",
    ],
};

impl Ops for CudaSpace {
    fn stencil(
        &self,
        (h, w): (usize, usize),
        m: usize,
        op: Stencil,
        (k, add): (f64, bool),
        (x, cx): (&DevVector, usize),
        (y, cy): (&mut DevVector, usize),
    ) -> Result<()> {
        let (nx, ny) = (self.per_item(x.len)?, self.per_item(y.len)?);
        if !m.is_multiple_of((h * w).max(1)) || (cx + 1) * m > nx || (cy + 1) * m > ny {
            return Err(Error::Value(format!(
                "stencil: blocks {cx} and {cy} of {m} elements in items of {nx} and {ny}"
            )));
        }
        let at = |p: u64, c: usize| Arg::P(p + (8 * c * m) as u64);
        let mut a = [
            at(x.ptr, cx),
            at(y.ptr, cy),
            u(h),
            u(w),
            Arg::U(op.along as u32),
            Arg::U(op.adjoint.into()),
            Arg::U(op.neumann.into()),
            Arg::F(k as f32),
            Arg::U(add.into()),
            Arg::L(m as u64),
            Arg::L(nx as u64),
            Arg::L(ny as u64),
            u(self.items),
        ];
        self.run_in(&SPLITTING, "sp_stencil", (m, self.items), &mut a)
    }

    fn laplacian(
        &self,
        (h, w): (usize, usize),
        neumann: bool,
        a: Coef<super::DevScalars>,
        x: &DevVector,
        out: &mut DevVector,
    ) -> Result<()> {
        let n = self.per_item(x.len)?;
        if out.len != x.len || !n.is_multiple_of((h * w).max(1)) {
            return Err(Error::Value("laplacian: not two vectors of planes".into()));
        }
        let [scalars, k] = coef(a);
        let mut a = [
            scalars,
            k,
            Arg::P(x.ptr),
            Arg::P(out.ptr),
            u(h),
            u(w),
            Arg::U(neumann.into()),
            Arg::L(n as u64),
            u(self.items),
        ];
        self.run_in(&SPLITTING, "sp_laplacian", (n, self.items), &mut a)
    }

    fn group(
        &self,
        r: Coef<super::DevScalars>,
        comps: usize,
        op: Group,
        (h, w): (usize, usize),
        corner: Corner,
        x: &mut DevVector,
    ) -> Result<()> {
        let n = self.per_item(x.len)?;
        if comps == 0 || n % comps != 0 || !(n / comps).is_multiple_of((h * w).max(1)) {
            return Err(Error::Value(format!(
                "{n} elements are not {comps} blocks of planes {:?}",
                (h, w)
            )));
        }
        let m = n / comps;
        let [s, k] = coef(r);
        let mut a = [
            s,
            k,
            Arg::P(x.ptr),
            u(comps),
            Arg::U(op as u32),
            u(h),
            u(w),
            u(corner.0),
            u(corner.1),
            Arg::L(m as u64),
            u(self.items),
        ];
        self.run_in(&SPLITTING, "sp_group", (m, self.items), &mut a)
    }

    fn line_weights(
        &self,
        (mask, lead): (&DevWeights, Lead),
        (h, w): (usize, usize),
        along_h: bool,
        kind: Lines,
    ) -> Result<DevWeights> {
        let planes = lead.items * lead.frames;
        if mask.len != planes * h * w {
            return Err(Error::Value("line weights: not one plane per lead".into()));
        }
        let out = self.weights_of(mask.len)?;
        let mut a = [
            Arg::P(mask.ptr),
            Arg::P(out.ptr),
            u(h),
            u(w),
            Arg::U(along_h.into()),
            Arg::U(kind as u32),
            u(planes),
        ];
        self.run_in(&SPLITTING, "sp_lines", (h * w, planes), &mut a)?;
        Ok(out)
    }

    fn floored_phasors(&self, floor: f64, (h, w): (usize, usize), x: &mut DevVector) -> Result<()> {
        let n = self.per_item(x.len)?;
        if !n.is_multiple_of((h * w).max(1)) {
            return Err(Error::Value(
                "floored phasors: not a vector of planes".into(),
            ));
        }
        let planes = x.len / (h * w).max(1);
        let mut a = [
            Arg::P(x.ptr),
            Arg::D(floor),
            Arg::L((h * w) as u64),
            u(planes),
        ];
        // One block per plane, which reduces its own peak.
        self.run_in(&SPLITTING, "sp_floor", (1, planes), &mut a)
    }

    fn project(&self, set: Set, p: Option<&DevVector>, x: &mut DevVector) -> Result<()> {
        let n = self.per_item(x.len)?;
        if p.is_some_and(|p| p.len != x.len) {
            return Err(Error::Value("project: the phasors differ in length".into()));
        }
        if p.is_none() && matches!(set, Set::Phase | Set::Modulus | Set::Demodulated) {
            return Err(Error::Value(format!("project: {set:?} needs phasors")));
        }
        let mut a = [
            Arg::P(p.map_or(0, |p| p.ptr)),
            Arg::P(x.ptr),
            Arg::U(set as u32),
            Arg::L(n as u64),
            u(self.items),
        ];
        self.run_in(&SPLITTING, "sp_project", (n, self.items), &mut a)
    }
}

/// Every `Module` of this file, for the compile gate.
#[cfg(test)]
pub(super) const MODULES: &[&super::Module] = &[&SPLITTING];

/// How close each method of the lane is to the host, with the test that holds it there.
#[cfg(test)]
pub(super) const PRECISION: &[super::Row] = &[
    held("solver:condat_vu_tv"),
    held("solver:homodyne"),
    held("solver:joint_l1_wavelet"),
    held("solver:lsqr_sense"),
    (
        "solver:pc_cd_sparse",
        crate::backend::cuda::precision_tests::Class::RelPeak(1e-3),
        "test_solvers_phase2.py",
    ),
    held("solver:pcg_sense"),
    held("solver:pocs_pf"),
    held("solver:pogm_l1_wavelet"),
    held("solver:split_bregman_tv"),
    held("solver:tgv_sense_pdhg"),
    held("solver:tv_sense_admm"),
    held("solver:tv_sense_pdhg"),
];

#[cfg(test)]
const fn held(name: &'static str) -> super::Row {
    use crate::backend::cuda::precision_tests::Class::RelPeak;
    (name, RelPeak(1e-4), "test_solvers_cuda.py")
}
