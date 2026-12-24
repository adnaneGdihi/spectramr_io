//! The device half of `solvers/sparsity`: patches, their pursuit (`sparsity.cu`) and the products
//! of the lifted matrices.

use super::lowrank::dense::{DevMat, DevWork};
use super::{Arg, CudaSpace, DevScalars, DevVector, Module, same, u};
use crate::core::error::Result;
use crate::solvers::lowrank::dense::{Dense, h, n};
use crate::solvers::space::C32;
use crate::solvers::sparsity::{Fitted, Ops, Patches};

pub(crate) static MODULE: Module = Module {
    name: "solvers_sparsity.cu",
    source: concat!(
        include_str!("../runtime/fconst.cuh"),
        include_str!("../runtime/reduce.cuh"),
        include_str!("common.cuh"),
        include_str!("complex.cuh"),
        include_str!("sparsity.cu")
    ),
    kernels: &[
        "sp_patches",
        "sp_overlap",
        "sp_widen",
        "sp_atoms",
        "sp_pursue",
    ],
};

impl Ops for CudaSpace {
    fn shared(&self, values: &[C32]) -> Result<DevVector> {
        let v = DevVector {
            ptr: self.take(8 * values.len())?,
            len: values.len(),
        };
        (self.l.as_ref()).map_or(Ok(()), |l| l.upload(v.ptr, values))?;
        Ok(v)
    }

    fn patches(&self, g: &Patches, x: &DevVector, y: &mut DevVector) -> Result<()> {
        same("images", x.len, self.items * g.count())?;
        same("patches", y.len, x.len * g.pixels())?;
        self.per_plane("sp_patches", g, g.pixels(), [x.ptr, y.ptr])
    }

    fn overlap(&self, g: &Patches, y: &DevVector, x: &mut DevVector) -> Result<()> {
        same("images", x.len, self.items * g.count())?;
        same("patches", y.len, x.len * g.pixels())?;
        self.per_plane("sp_overlap", g, 1, [y.ptr, x.ptr])
    }

    fn cross_work(&self, points: usize, rows: usize, cols: usize) -> usize {
        2 * points * (rows + cols)
    }

    fn cross(
        &self,
        points: usize,
        (a, rows): (&DevVector, usize),
        (b, cols): (&DevVector, usize),
        (work, wide): (&DevWork, &mut DevVector),
        out: &mut DevMat,
    ) -> Result<()> {
        same("summed planes", a.len, self.items * rows * points)?;
        same("summed planes", b.len, self.items * cols * points)?;
        let need = self.items * self.cross_work(points, rows, cols);
        super::same("widened planes", wide.len.min(need), need)?;
        let mat = |ptr, rows| DevMat {
            ptr,
            count: self.items,
            rows,
            cols: points,
        };
        let left = mat(wide.ptr, rows);
        let right = mat(wide.ptr + (16 * self.items * rows * points) as u64, cols);
        // A Gram has one operand.
        let one = a.ptr == b.ptr && rows == cols;
        self.widen(a, &left)?;
        if !one {
            self.widen(b, &right)?;
        }
        let right = if one { &left } else { &right };
        (0..self.items).try_for_each(|i| {
            let to = (&mut *out, i);
            self.gemm(work, 1.0, n(&left, i), h(right, i), 0.0, to)
        })
    }

    fn atoms(
        &self,
        g: &Patches,
        new: Option<Fitted<DevMat, DevScalars>>,
        d: &mut DevVector,
        wide: &mut DevMat,
    ) -> Result<()> {
        let size = g.pixels() * g.atoms;
        same("dictionary", d.len, self.items * size)?;
        same("dictionary", wide.size(), size)?;
        let (fresh, top, e) = new.map_or((0, 0, 0.0), |m| (m.atoms.ptr, m.shift.0.ptr, m.shift.1));
        let mut a = [
            Arg::P(fresh),
            Arg::P(top),
            Arg::D(e),
            Arg::P(d.ptr),
            Arg::P(wide.ptr),
            u(g.pixels()),
            u(g.atoms),
            u(self.items),
        ];
        self.run_in(&MODULE, "sp_atoms", (size, self.items), &mut a)
    }

    fn pursue(
        &self,
        g: &Patches,
        (sparsity, floor): (usize, &DevScalars),
        y: &DevVector,
        (corr, gram): (&DevVector, &DevMat),
        codes: &mut DevVector,
    ) -> Result<()> {
        same("patches", y.len, self.items * g.count() * g.pixels())?;
        same("codes", codes.len, self.items * g.count() * g.atoms)?;
        same("correlations", corr.len, codes.len)?;
        same("Gram", gram.size(), g.atoms * g.atoms)?;
        let mut a = [
            Arg::P(y.ptr),
            Arg::P(corr.ptr),
            Arg::P(gram.ptr),
            Arg::P(floor.ptr),
            u(sparsity),
            u(g.pixels()),
            u(g.atoms),
            Arg::L(g.count() as u64),
            u(self.items),
            Arg::P(codes.ptr),
        ];
        self.run_in(&MODULE, "sp_pursue", (g.count(), self.items), &mut a)
    }
}

impl CudaSpace {
    /// `name` over the pixels of `per` planes an item.
    fn per_plane(&self, name: &str, g: &Patches, per: usize, at: [u64; 2]) -> Result<()> {
        let planes = self.items * per;
        let mut a = [
            Arg::P(at[0]),
            Arg::P(at[1]),
            u(g.plane.0),
            u(g.plane.1),
            u(g.side),
            u(planes),
        ];
        self.run_in(&MODULE, name, (g.count(), planes), &mut a)
    }

    fn widen(&self, x: &DevVector, to: &DevMat) -> Result<()> {
        let rows = to.count * to.rows;
        let mut a = [
            Arg::P(x.ptr),
            Arg::P(to.ptr),
            Arg::L(to.cols as u64),
            u(rows),
        ];
        self.run_in(&MODULE, "sp_widen", (to.cols, rows), &mut a)
    }
}

/// Every `Module` of this file, for the compile gate.
#[cfg(test)]
pub(super) const MODULES: &[&super::Module] = &[&MODULE];

/// How close each method of the lane is to the host, with the test that holds it there.
#[cfg(test)]
pub(super) const PRECISION: &[super::Row] = {
    use crate::backend::cuda::precision_tests::Class::RelPeak;
    const T: &str = "test_solvers_sparsity_cuda.py";
    &[
        // The choice of an atom is discontinuous: the bound holds where rounding flips none, which
        // the test checks; on a scan of 65536 patches some flip.
        ("solver:dlmri", RelPeak(1e-4), T),
        ("solver:shearlet_sense_admm", RelPeak(1e-4), T),
        ("solver:shearlet_sense_pdhg", RelPeak(1e-4), T),
        ("solver:uwt_sense_admm", RelPeak(1e-4), T),
        ("solver:uwt_sense_pdhg", RelPeak(1e-4), T),
    ]
};
