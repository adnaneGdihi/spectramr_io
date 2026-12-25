//! [`Ops`] on host slices: the copies and sums. The pursuit is in `host_coding.rs`.

use super::{Fitted, Ops, Patches, host_coding};
use crate::core::error::{Error, Result};
use crate::core::scoped_par::{threads_for, try_for_each_run};
use crate::kernels::linalg::C64;
use crate::solvers::lowrank::HostMat;
use crate::solvers::space::C32;
use crate::solvers::space_cpu::{CpuScalars, CpuSpace, CpuVector, same};
use multiversion::multiversion;

/// A least-squares atom no longer than this, over the factor it carries, belongs to no patch.
const UNUSED: f64 = 1e-10;
/// Elements of a row summed before the next pair of rows, so that both stay in the cache.
const BLOCK: usize = 1024;

pub(super) fn widen(z: C32) -> C64 {
    C64::new(z.re.into(), z.im.into())
}

/// `sum a conj(b)` over at most [`BLOCK`] elements.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn inner(a: &[C32], b: &[C32]) -> C64 {
    let mut re = [0f64; 8];
    let mut im = [0f64; 8];
    let mut add = |k: usize, a: &C32, b: &C32| {
        let (a, b) = (
            (f64::from(a.re), f64::from(a.im)),
            (f64::from(b.re), f64::from(b.im)),
        );
        re[k] += a.0 * b.0 + a.1 * b.1;
        im[k] += a.1 * b.0 - a.0 * b.1;
    };
    let ((a, a_end), (b, b_end)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    for (a, b) in a.iter().zip(b) {
        (0..8).for_each(|k| add(k, &a[k], &b[k]));
    }
    (a_end.iter().zip(b_end).enumerate()).for_each(|(k, (a, b))| add(k, a, b));
    C64::new(re.iter().sum(), im.iter().sum())
}

/// Calls `f(from, to, len)` for the runs of a row of `w` whose element `q` reads `(q + by) % w`.
fn wrapped(w: usize, by: usize, mut f: impl FnMut(usize, usize, usize)) {
    let by = by % w;
    f(by, 0, w - by);
    f(0, w - by, by);
}

impl Ops for CpuSpace<'_> {
    fn shared(&self, values: &[C32]) -> Result<Self::Vector> {
        Ok(CpuVector::Own(values.to_vec()))
    }

    fn patches(&self, g: &Patches, x: &CpuVector, y: &mut CpuVector) -> Result<()> {
        let ((h, w), n) = (g.plane, g.count());
        let x = x.get();
        same("patches", y.get().len(), x.len() * g.pixels())?;
        let t = threads_for(16 * y.get().len(), self.threads());
        try_for_each_run(y.get_mut()?, w, t, |first, run| {
            for (row, out) in (first..).zip(run.chunks_mut(w)) {
                let (item, p, r) = (row / h / g.pixels(), row / h % g.pixels(), row % h);
                let from = &x[item * n + (r + p / g.side) % h * w..][..w];
                wrapped(w, p % g.side, |src, to, len| {
                    out[to..to + len].copy_from_slice(&from[src..src + len]);
                });
            }
            Ok(())
        })
    }

    fn overlap(&self, g: &Patches, y: &CpuVector, x: &mut CpuVector) -> Result<()> {
        let ((h, w), n, m) = (g.plane, g.count(), g.pixels());
        let y = y.get();
        same("patches", y.len(), x.get().len() * m)?;
        let t = threads_for(16 * y.len(), self.threads());
        try_for_each_run(x.get_mut()?, w, t, |first, run| {
            let mut sum = vec![C64::default(); w];
            for (row, out) in (first..).zip(run.chunks_mut(w)) {
                let (item, r) = (row / h, row % h);
                sum.fill(C64::default());
                for p in 0..m {
                    let (down, right) = ((r + h - p / g.side) % h, p % g.side);
                    let from = &y[(item * m + p) * n + down * w..][..w];
                    wrapped(w, w - right, |src, to, len| {
                        let pairs = sum[to..to + len].iter_mut().zip(&from[src..src + len]);
                        pairs.for_each(|(s, v)| *s += widen(*v));
                    });
                }
                for (o, s) in out.iter_mut().zip(&sum) {
                    let mean = s / m as f64;
                    *o = C32::new(mean.re as f32, mean.im as f32);
                }
            }
            Ok(())
        })
    }

    fn cross_work(&self, _: usize, _: usize, _: usize) -> usize {
        0
    }

    fn cross(
        &self,
        points: usize,
        (a, rows): (&CpuVector, usize),
        (b, cols): (&CpuVector, usize),
        _: (&(), &mut CpuVector),
        out: &mut HostMat,
    ) -> Result<()> {
        let (a, b, items) = (a.get(), b.get(), out.data.len() / (rows * cols));
        same("summed planes", a.len(), items * rows * points)?;
        same("summed planes", b.len(), items * cols * points)?;
        let t = threads_for(16 * items * rows * cols * points, self.threads());
        // A Gram is Hermitian to the last bit, so the lower triangle is copied.
        let gram = rows == cols && std::ptr::eq(a, b);
        // One thread sums an entry whole: the result does not depend on their number.
        try_for_each_run(&mut out.data, cols, t, |first, run| {
            run.fill(C64::default());
            for from in (0..points).step_by(BLOCK) {
                let len = BLOCK.min(points - from);
                for (row, run) in (first..).zip(run.chunks_mut(cols)) {
                    let (item, a) = (row / rows, &a[row * points + from..][..len]);
                    let skip = if gram { row % rows } else { 0 };
                    for (c, v) in run.iter_mut().enumerate().skip(skip) {
                        *v += inner(a, &b[(item * cols + c) * points + from..][..len]);
                    }
                }
            }
            Ok::<_, Error>(())
        })?;
        if gram {
            for m in out.data.chunks_mut(rows * cols) {
                for e in (0..rows * cols).filter(|e| e % cols < e / cols) {
                    m[e] = m[e % cols * cols + e / cols].conj();
                }
            }
        }
        Ok(())
    }

    fn atoms(
        &self,
        g: &Patches,
        new: Option<Fitted<HostMat, CpuScalars>>,
        d: &mut CpuVector,
        wide: &mut HostMat,
    ) -> Result<()> {
        let (k, size) = (g.atoms, g.pixels() * g.atoms);
        let d = d.get_mut()?;
        same("dictionary", d.len(), wide.data.len())?;
        let items = new.iter().flat_map(|m| {
            let least = |i| UNUSED * m.shift.1 * m.shift.0.at(i);
            (m.atoms.data.chunks(size).enumerate()).map(move |(i, m)| (m, least(i)))
        });
        for (d, (new, least)) in d.chunks_mut(size).zip(items) {
            for j in 0..k {
                let column = || new.iter().skip(j).step_by(k);
                let norm = column().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
                if norm > least && norm.is_finite() {
                    for (d, z) in d.iter_mut().skip(j).step_by(k).zip(column()) {
                        let z = z / norm;
                        *d = C32::new(z.re as f32, z.im as f32);
                    }
                }
            }
        }
        (wide.data.iter_mut().zip(d)).for_each(|(w, d)| *w = widen(*d));
        Ok(())
    }

    fn pursue(
        &self,
        g: &Patches,
        (sparsity, floor): (usize, &CpuScalars),
        y: &CpuVector,
        (corr, gram): (&CpuVector, &HostMat),
        codes: &mut CpuVector,
    ) -> Result<()> {
        let (n, k, m) = (g.count(), g.atoms, g.pixels());
        let items = codes.get().len() / (n * k);
        same("patches", y.get().len(), items * n * m)?;
        same("correlations", corr.get().len(), items * n * k)?;
        for (i, codes) in codes.get_mut()?.chunks_mut(n * k).enumerate() {
            let given = host_coding::Given {
                y: &y.get()[i * n * m..][..n * m],
                corr: &corr.get()[i * n * k..][..n * k],
                gram: &gram.data[i * k * k..][..k * k],
                floor: floor.at(i),
                sparsity,
            };
            host_coding::run(g, &given, self.threads(), codes)?;
        }
        Ok(())
    }
}
