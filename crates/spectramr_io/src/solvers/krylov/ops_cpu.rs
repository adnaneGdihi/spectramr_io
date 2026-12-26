//! The host half of the lane's Krylov operations.

use super::small::{Entry, at, solve};
use super::{Ops, Ratio};
use crate::core::error::Result;
use crate::solvers::nonlinear::Ops as _;
use crate::solvers::nonlinear::ops_cpu::{coefficients, subtract};
use crate::solvers::space::{C32, Space};
use crate::solvers::space_cpu::{CpuScalars, CpuSpace, CpuVector, same};

impl<'a> Ops for CpuSpace<'a> {
    type Small = Vec<f64>;

    fn small(&self, len: usize) -> Result<Vec<f64>> {
        Ok(vec![0.0; len * self.items()])
    }

    fn cdot(&self, x: &CpuVector<'a>, y: &CpuVector<'a>, out: &mut Vec<f64>) -> Result<()> {
        same("cdot", x.get().len(), y.get().len())?;
        let n = self.per_item(x.get().len())?.max(1);
        let items = x.get().chunks(n).zip(y.get().chunks(n));
        for (out, (x, y)) in out.chunks_mut(2).zip(items) {
            (out[0], out[1]) = coefficients(x, y, self.threads())[0];
        }
        Ok(())
    }

    fn ratio(
        &self,
        op: Ratio,
        (a, b): (&Vec<f64>, &Vec<f64>),
        gate: &CpuScalars,
        out: &mut Vec<f64>,
    ) -> Result<()> {
        for i in 0..self.items() {
            let v = op.apply(at(a, i), at(b, i), gate.at(i));
            (out[2 * i], out[2 * i + 1]) = (v.re, v.im);
        }
        Ok(())
    }

    fn add_times(
        &self,
        (k, c): (f64, &Vec<f64>),
        x: &CpuVector<'a>,
        y: &mut CpuVector<'a>,
    ) -> Result<()> {
        same("add_times", x.get().len(), y.get().len())?;
        let x = x.get();
        self.each(y.get_mut()?, |i, from, chunk| {
            let c = single(at(c, i) * k);
            for (y, x) in chunk.iter_mut().zip(&x[from..]) {
                *y = C32::new(
                    y.re + (c.re * x.re - c.im * x.im),
                    y.im + (c.re * x.im + c.im * x.re),
                );
            }
        })
    }

    fn follow(&self, c: &Vec<f64>, x: &CpuVector<'a>, y: &mut CpuVector<'a>) -> Result<()> {
        same("turn", x.get().len(), y.get().len())?;
        let x = x.get();
        self.each(y.get_mut()?, |i, from, chunk| {
            let c = single(at(c, i));
            for (y, x) in chunk.iter_mut().zip(&x[from..]) {
                *y = C32::new(
                    x.re + (c.re * y.re - c.im * y.im),
                    x.im + (c.re * y.im + c.im * y.re),
                );
            }
        })
    }

    fn orthogonalise(
        &self,
        (basis, k): (&mut CpuVector<'a>, usize),
        m: usize,
        w: &mut CpuVector<'a>,
        (h, _): (&mut Vec<f64>, &mut Vec<f64>),
        (active, norm2): (&CpuScalars, &CpuScalars),
    ) -> Result<()> {
        let n = self.per_item(w.get().len())?;
        let each = self.per_item(basis.get().len())?;
        let len = self.per_item(h.len())?;
        for _ in 0..2 {
            let kept = basis.get();
            let coef: Vec<_> = (w.get().chunks(n.max(1)).enumerate())
                .map(|(i, w)| match active.at(i) == 0.0 {
                    true => Vec::new(),
                    false => coefficients(&kept[i * each..][..k * n], w, self.threads()),
                })
                .collect();
            for (h, c) in h.chunks_mut(len).zip(&coef) {
                for (row, c) in c.iter().enumerate() {
                    let e = Entry(m).at(row, k - 1);
                    (h[e], h[e + 1]) = (h[e] + c.0, h[e + 1] + c.1);
                }
            }
            subtract(self, kept, &coef, w.get_mut()?)?;
        }
        self.dot(w, w, norm2)?;
        for (i, h) in h.chunks_mut(len).enumerate() {
            let e = Entry(m).at(k, k - 1);
            (h[e], h[e + 1]) = (norm2.at(i).sqrt(), 0.0);
        }
        self.keep(w, norm2, (basis, k))
    }

    fn least_squares(
        &self,
        m: usize,
        (norm2, active): (&CpuScalars, &CpuScalars),
        h: &mut Vec<f64>,
        y: &mut Vec<f64>,
    ) -> Result<()> {
        let (len, short) = (self.per_item(h.len())?, self.per_item(y.len())?);
        for (i, (h, y)) in (h.chunks_mut(len).zip(y.chunks_mut(short))).enumerate() {
            solve(m, norm2.at(i).sqrt(), active.at(i) != 0.0, h, y);
        }
        Ok(())
    }

    fn accumulate(
        &self,
        (basis, m): (&CpuVector<'a>, usize),
        y: &Vec<f64>,
        active: &CpuScalars,
        x: &mut CpuVector<'a>,
    ) -> Result<()> {
        let short = self.per_item(y.len())?;
        let coef: Vec<Vec<(f64, f64)>> = (y.chunks(short).enumerate())
            .map(|(i, y)| match active.at(i) == 0.0 {
                true => Vec::new(),
                false => y.chunks(2).take(m).map(|v| (-v[0], -v[1])).collect(),
            })
            .collect();
        subtract(self, basis.get(), &coef, x.get_mut()?)
    }

    fn clear(&self, h: &mut Vec<f64>) -> Result<()> {
        h.fill(0.0);
        Ok(())
    }
}

fn single(c: num_complex::Complex<f64>) -> C32 {
    C32::new(c.re as f32, c.im as f32)
}
