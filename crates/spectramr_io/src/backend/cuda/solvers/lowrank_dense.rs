//! [`Dense`] on CUDA: cuBLAS products in complex128, the batched eigh and `lowrank_dense.cu`.

use super::{Arg, CudaSpace, DevScalars, DevVector, Module, same, u};
use crate::backend::cuda::eigh_large;
use crate::backend::cuda::runtime::cublas;
use crate::core::error::{Error, Result};
use crate::kernels::linalg::C64;
use crate::solvers::lowrank::dense::{Dense, Hankel, Keep, Op};
use crate::solvers::space::{C32, Space};

pub(crate) static MODULE: Module = Module {
    name: "solvers_lowrank_dense.cu",
    source: concat!(
        include_str!("../runtime/fconst.cuh"),
        include_str!("../runtime/reduce.cuh"),
        include_str!("common.cuh"),
        include_str!("lowrank_dense.cu")
    ),
    kernels: &[
        "ds_take_top",
        "ds_scale",
        "ds_orth",
        "ds_entry",
        "ds_gains",
        "ds_tail",
        "ds_square",
        "ds_lift",
        "ds_unlift",
    ],
};

/// `DS_MAX_K` of the kernels.
const MAX_K: usize = 2048;

pub struct DevMat {
    pub(in crate::backend::cuda::solvers) ptr: u64,
    pub(in crate::backend::cuda::solvers) count: usize,
    pub(in crate::backend::cuda::solvers) rows: usize,
    pub(in crate::backend::cuda::solvers) cols: usize,
}

impl DevMat {
    pub(in crate::backend::cuda::solvers) fn size(&self) -> usize {
        self.rows * self.cols
    }

    fn at(&self, at: usize) -> u64 {
        self.ptr + (16 * at * self.size()) as u64
    }
}

pub struct DevReals {
    pub(in crate::backend::cuda::solvers) ptr: u64,
    pub(in crate::backend::cuda::solvers) len: usize,
}

/// The work areas of the eigh and of cuBLAS.
pub struct DevWork {
    eigh: u64,
    blas: u64,
}

impl CudaSpace {
    /// One thread per element of `n` elements, `rows` rows of blocks.
    fn elements(&self, name: &str, n: usize, rows: usize, args: &mut [Arg]) -> Result<()> {
        self.run_in(&MODULE, name, (n, rows), args)
    }
}

impl Dense for CudaSpace {
    type Mat = DevMat;
    type Real = DevReals;
    type Work = DevWork;
    const TIGHT: bool = true;

    fn fetch(&self, a: &DevMat) -> Result<Option<Vec<C64>>> {
        let n = a.count * a.size();
        self.l.as_ref().map(|l| l.read(a.ptr, n)).transpose()
    }

    fn host_threads(&self) -> usize {
        1
    }

    fn fetch_vector(&self, x: &DevVector) -> Result<Option<Vec<C32>>> {
        self.l.as_ref().map(|l| l.read(x.ptr, x.len)).transpose()
    }

    fn store(&self, values: &[C32], x: &mut DevVector) -> Result<()> {
        same("stored vector", values.len(), x.len)?;
        self.l.as_ref().map_or(Ok(()), |l| l.upload(x.ptr, values))
    }

    fn mat(&self, count: usize, rows: usize, cols: usize) -> Result<DevMat> {
        Ok(DevMat {
            ptr: self.take(16 * count * rows * cols)?,
            count,
            rows,
            cols,
        })
    }

    fn reals(&self, count: usize, len: usize) -> Result<DevReals> {
        Ok(DevReals {
            ptr: self.take(8 * count * len)?,
            len,
        })
    }

    fn work(&self, count: usize, n: usize) -> Result<DevWork> {
        Ok(DevWork {
            eigh: self.take(eigh_large::scratch_bytes(count, n))?,
            blas: self.take(cublas::WORK_BYTES)?,
        })
    }

    fn gemm(
        &self,
        work: &DevWork,
        alpha: f64,
        a: Op<DevMat>,
        b: Op<DevMat>,
        beta: f64,
        (c, at): (&mut DevMat, usize),
    ) -> Result<()> {
        let shape = |o: &Op<DevMat>| match o.adjoint {
            false => (o.m.rows, o.m.cols),
            true => (o.m.cols, o.m.rows),
        };
        let ((m, k), (k2, n)) = (shape(&a), shape(&b));
        same("gemm inner", k, k2)?;
        same("gemm output", c.size(), m * n)?;
        let Some(l) = &self.l else {
            return Ok(());
        };
        // A row-major matrix is its transpose column-major, so C^T = op(B)^T op(A)^T.
        let operand = |o: &Op<DevMat>| (o.m.at(o.at), o.m.cols, o.adjoint);
        cublas::zgemm(
            (l, self.ordinal),
            (n, m, k),
            (alpha, beta),
            operand(&b),
            operand(&a),
            (c.at(at), n),
            work.blas,
        )
    }

    fn eigh(
        &self,
        work: &DevWork,
        a: &DevMat,
        w: &mut DevReals,
        v: &mut DevMat,
        flags: Option<&DevScalars>,
    ) -> Result<()> {
        let Some(l) = &self.l else {
            return Ok(());
        };
        let at = (self.ordinal, l.stream());
        let buffers = [a.ptr, w.ptr, v.ptr, work.eigh];
        let flags = flags.map_or(0, |f| f.ptr);
        eigh_large::eigh_any(true, at, buffers, flags, a.count, a.rows)
    }

    fn take_top(
        &self,
        w: &DevReals,
        v: &DevMat,
        flags: &DevScalars,
        theta: &mut DevReals,
        u_: &mut DevMat,
    ) -> Result<()> {
        let (rows, cols, k) = (v.rows, v.cols, u_.cols);
        let mut a = [
            Arg::P(w.ptr),
            Arg::P(v.ptr),
            Arg::P(flags.ptr),
            u(rows),
            u(cols),
            u(k),
            Arg::P(theta.ptr),
            Arg::P(u_.ptr),
        ];
        self.elements("ds_take_top", rows * k, self.items, &mut a)
    }

    fn copy_mat(&self, a: &DevMat, out: &mut DevMat) -> Result<()> {
        let n = a.count * a.size();
        same("copied matrices", out.count * out.size(), n)?;
        let mut args = [
            Arg::D(1.0),
            Arg::P(a.ptr),
            Arg::P(0),
            Arg::D(0.0),
            Arg::L(a.size() as u64),
            u(a.cols),
            u(0),
            u(a.count),
            Arg::P(out.ptr),
        ];
        self.elements("ds_scale", a.size(), a.count, &mut args)
    }

    fn scale_cols(
        &self,
        alpha: f64,
        a: &DevMat,
        d: Option<&DevReals>,
        beta: f64,
        out: &mut DevMat,
    ) -> Result<()> {
        same("scaled columns", out.size(), a.size())?;
        let mut args = [
            Arg::D(alpha),
            Arg::P(a.ptr),
            Arg::P(d.map_or(0, |d| d.ptr)),
            Arg::D(beta),
            Arg::L(a.size() as u64),
            u(a.cols),
            u(d.map_or(0, |d| d.len)),
            u(self.items),
            Arg::P(out.ptr),
        ];
        self.elements("ds_scale", a.size(), self.items, &mut args)
    }

    fn orthonormalize(&self, gram: &mut DevMat, y: &mut DevMat) -> Result<()> {
        if y.cols > MAX_K {
            return Err(Error::Unsupported(format!(
                "{} vectors exceed the orthonormalisation's {MAX_K}",
                y.cols
            )));
        }
        let mut a = [Arg::P(gram.ptr), Arg::P(y.ptr), u(y.rows), u(y.cols)];
        self.lane(&MODULE, "ds_orth", (self.items, 1), 256, &mut a)
    }

    fn entry(&self, d: &DevReals, j: usize, out: &DevScalars) -> Result<()> {
        let mut a = [
            Arg::P(d.ptr),
            u(d.len),
            u(j),
            Arg::P(out.ptr),
            u(self.items),
        ];
        self.elements("ds_entry", self.items, 1, &mut a)
    }

    fn gains(&self, theta: &DevReals, keep: Keep, g: &mut DevReals) -> Result<()> {
        let (rank, cut) = match keep {
            Keep::Rank(r) => (r, 0.0),
            Keep::Threshold(c) => (0, c),
        };
        let mut a = [
            Arg::P(theta.ptr),
            u(theta.len),
            u(rank),
            Arg::D(cut),
            Arg::P(g.ptr),
            u(self.items),
        ];
        self.elements("ds_gains", theta.len * self.items, 1, &mut a)
    }

    fn tail(&self, a: &DevMat, theta: &DevReals, g: &DevReals, out: &DevScalars) -> Result<()> {
        let mut args = [
            Arg::P(a.ptr),
            Arg::P(theta.ptr),
            Arg::P(g.ptr),
            u(a.rows),
            u(theta.len),
            Arg::P(out.ptr),
        ];
        self.lane(&MODULE, "ds_tail", (self.items, 1), 1, &mut args)
    }

    fn frobenius(&self, a: &DevMat, from: usize, out: &DevScalars) -> Result<()> {
        let n = a.size();
        let args = [
            Arg::P(a.ptr),
            Arg::L(n as u64),
            u(a.cols),
            u(from),
            u(self.items),
        ];
        self.reduce_in(&MODULE, "ds_square", n, false, &args, out)?;
        self.map(
            crate::solvers::space::Op::Sqrt,
            crate::solvers::space::per(out),
            crate::solvers::space::num(0.0),
            out,
        )
    }

    fn lift(&self, g: &Hankel, x: &DevVector, item: usize, lifted: &mut DevMat) -> Result<()> {
        same("lift", x.len, self.items * g.samples())?;
        same("lifted", lifted.size(), g.rows() * g.cols())?;
        let mut a = [
            Arg::P(x.ptr + (8 * item * g.samples()) as u64),
            u(g.h),
            u(g.w),
            u(g.kernel.0),
            u(g.kernel.1),
            u(g.coils),
            Arg::P(lifted.ptr),
        ];
        self.elements("ds_lift", lifted.size(), 1, &mut a)
    }

    fn unlift(&self, g: &Hankel, lifted: &DevMat, item: usize, x: &mut DevVector) -> Result<()> {
        same("unlift", x.len, self.items * g.samples())?;
        let mut a = [
            Arg::P(lifted.ptr),
            u(g.h),
            u(g.w),
            u(g.kernel.0),
            u(g.kernel.1),
            u(g.coils),
            Arg::P(x.ptr + (8 * item * g.samples()) as u64),
        ];
        self.elements("ds_unlift", g.samples(), 1, &mut a)
    }
}
