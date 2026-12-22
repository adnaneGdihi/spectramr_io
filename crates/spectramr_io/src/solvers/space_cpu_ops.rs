//! The operations of the CPU space over `space_cpu.rs`'s chunks and `cpu_loops.rs`.

use super::super::cpu_loops as lp;
use super::super::space::{C32, Coef, Coils, Corner, Lead, Norm, Op, Space};
use super::{CpuScalars, CpuSpace, CpuVector, CpuWeights, same};
use crate::core::error::Result;
use crate::core::scoped_par::{threads_for, try_for_each_run};
use crate::kernels::fft::{Conv, Dir, UnitPlan, fft2c};
use crate::kernels::wavelet::Bank;
use crate::rng::Stream;
use std::ops::Range;

type Fold = fn(f64, f64) -> f64;
type S<'a> = Coef<'a, CpuScalars>;

fn maps_fit(c: &Coils, maps: &CpuVector) -> Result<()> {
    same("coil maps", maps.get().len(), c.maps_len())
}

fn weights_fit(w: &CpuWeights, lead: Lead, plane: usize) -> Result<()> {
    same("weights", w.get().len(), lead.items * lead.frames * plane)
}

impl<'a> Space for CpuSpace<'a> {
    type Vector = CpuVector<'a>;
    type Scalars = CpuScalars;
    type Weights = CpuWeights<'a>;

    const HOST: bool = true;

    fn items(&self) -> usize {
        self.items
    }

    fn vector(&self, n: usize) -> Result<CpuVector<'a>> {
        Ok(CpuVector::Own(vec![C32::default(); self.items * n]))
    }

    fn scalars(&self, v: f64) -> Result<CpuScalars> {
        Ok(CpuScalars::filled(self.items, v))
    }

    fn weights(&self, values: &[f32]) -> Result<CpuWeights<'a>> {
        Ok(CpuWeights::Own(values.to_vec()))
    }

    fn zero(&self, x: &mut CpuVector) -> Result<()> {
        self.each(x.get_mut()?, |_, _, c| c.fill(C32::default()))
    }

    fn copy(&self, x: &CpuVector, y: &mut CpuVector) -> Result<()> {
        same("copy", x.get().len(), y.get().len())?;
        let x = x.get();
        self.each(y.get_mut()?, |_, at, c| {
            c.copy_from_slice(&x[at..at + c.len()]);
        })
    }

    fn axpby(&self, a: S, x: &CpuVector, b: S, y: &mut CpuVector) -> Result<()> {
        same("axpby", x.get().len(), y.get().len())?;
        let x = x.get();
        self.each(y.get_mut()?, |i, at, c| {
            let (a, b) = (a.at(i) as f32, b.at(i) as f32);
            if a != 0.0 || b != 1.0 {
                lp::axpby(a, &x[at..at + c.len()], b, c);
            }
        })
    }

    fn scale(&self, a: S, x: &mut CpuVector) -> Result<()> {
        self.each(x.get_mut()?, |i, _, c| {
            let a = a.at(i) as f32;
            if a != 1.0 {
                lp::scale(a, c);
            }
        })
    }

    fn extrapolate(
        &self,
        new: &CpuVector,
        old: &CpuVector,
        m: S,
        out: &mut CpuVector,
    ) -> Result<()> {
        same("extrapolate", new.get().len(), out.get().len())?;
        same("extrapolate", old.get().len(), out.get().len())?;
        let (n, p) = (new.get(), old.get());
        self.each(out.get_mut()?, |i, at, c| {
            let r = at..at + c.len();
            lp::extrapolate(&n[r.clone()], &p[r], m.at(i) as f32, c);
        })
    }

    fn hold(&self, active: &CpuScalars, old: &CpuVector, x: &mut CpuVector) -> Result<()> {
        same("hold", old.get().len(), x.get().len())?;
        let old = old.get();
        self.each(x.get_mut()?, |i, at, c| {
            if active.at(i) == 0.0 {
                c.copy_from_slice(&old[at..at + c.len()]);
            }
        })
    }

    fn soft(&self, t: S, plane: (usize, usize), corner: Corner, x: &mut CpuVector) -> Result<()> {
        self.outside(plane, corner, x.get_mut()?, |i, row| lp::soft(row, t.at(i)))
    }

    fn clip(&self, r: S, plane: (usize, usize), corner: Corner, x: &mut CpuVector) -> Result<()> {
        self.outside(plane, corner, x.get_mut()?, |i, row| lp::clip(row, r.at(i)))?;
        self.corner(plane, corner, x.get_mut()?)
    }

    fn noise(&self, seed: u64, x: &mut CpuVector) -> Result<()> {
        let n = self.per_item(x.get().len())?;
        let mut draw = vec![0f32; 2 * n];
        Stream::from_owner_seed(seed).fill_normal_f32(0, &mut draw)?;
        for v in x.get_mut()?.chunks_mut(n.max(1)) {
            for (z, d) in v.iter_mut().zip(draw.as_chunks::<2>().0) {
                *z = C32::new(d[0], d[1]);
            }
        }
        Ok(())
    }

    fn dot(&self, x: &CpuVector, y: &CpuVector, out: &CpuScalars) -> Result<()> {
        let (x, y) = (x.get(), y.get());
        same("dot", x.len(), y.len())?;
        self.reduce(x.len(), out, |r| lp::dot(&x[r.clone()], &y[r]))
    }

    fn dot_diff(
        &self,
        (a, b): (&CpuVector, &CpuVector),
        (c, d): (&CpuVector, &CpuVector),
        out: &CpuScalars,
    ) -> Result<()> {
        let (a, b, c, d) = (a.get(), b.get(), c.get(), d.get());
        for v in [b, c, d] {
            same("dot_diff", a.len(), v.len())?;
        }
        let f = |r: Range<usize>| lp::dot_diff(&a[r.clone()], &b[r.clone()], &c[r.clone()], &d[r]);
        self.reduce(a.len(), out, f)
    }

    fn measure(
        &self,
        norm: Norm,
        (h, w): (usize, usize),
        (ch, cw): Corner,
        x: &CpuVector,
        out: &CpuScalars,
    ) -> Result<()> {
        let x = x.get();
        same("planes", x.len() % (h * w).max(1), 0)?;
        let (f, fold): (fn(&[C32]) -> f64, Fold) = match norm {
            Norm::One => (lp::sum_abs, |a, b| a + b),
            Norm::Peak => (lp::peak, lp::larger),
        };
        self.reduce_by(x.len(), w, out, fold, |r| {
            let from = if r.start / w % h < ch { cw } else { 0 };
            f(&x[r.start + from..r.end])
        })
    }

    fn map(&self, op: Op, a: S, b: S, out: &CpuScalars) -> Result<()> {
        for i in 0..self.items {
            out.put(i, op.apply(a.at(i), b.at(i)));
        }
        Ok(())
    }

    fn read(&self, s: &CpuScalars) -> Result<Option<Vec<f64>>> {
        Ok(Some(s.get()))
    }

    fn fft2c(
        &self,
        (h, w): (usize, usize),
        inverse: bool,
        x: &mut CpuVector,
        _: &mut CpuVector,
    ) -> Result<()> {
        let dir = if inverse { Dir::Inverse } else { Dir::Forward };
        fft2c(x.get_mut()?, (h, w, 1), dir, self.threads)
    }

    fn filter(&self, c: &Coils, (w, lead): (&CpuWeights, Lead), y: &mut CpuVector) -> Result<()> {
        weights_fit(w, lead, c.grid.plane())?;
        let y = y.get_mut()?;
        same("coil data", y.len(), self.items * c.data())?;
        let (shape, n) = ([c.grid.h, c.grid.w], c.grid.plane());
        let plan = |dir| UnitPlan::<f32>::new(&shape, &[0, 1], dir, Conv::Plain);
        let (fwd, inv) = (plan(Dir::Forward), plan(Dir::Inverse));
        let t = threads_for(4 * std::mem::size_of_val(y), self.threads);
        try_for_each_run(y, n, t, |first, run| {
            let (mut sf, mut si) = (fwd.scratch(), inv.scratch());
            for (k, p) in run.chunks_mut(n).enumerate() {
                let q = (first + k) / c.coils;
                let at = n * lead.at(q / c.grid.frames, q % c.grid.frames);
                fwd.run(None, p, &mut sf);
                lp::weigh(p, &w.get()[at..at + n]);
                inv.run(None, p, &mut si);
            }
            Ok(())
        })
    }

    fn dft_order(
        &self,
        (w, lead): (&CpuWeights, Lead),
        (h, wd): (usize, usize),
        square: bool,
    ) -> Result<CpuWeights<'a>> {
        weights_fit(w, lead, h * wd)?;
        let mut out = Vec::with_capacity(w.get().len());
        for p in w.get().chunks((h * wd).max(1)) {
            for i in 0..h {
                for j in 0..wd {
                    let v = p[(i + h / 2) % h * wd + (j + wd / 2) % wd];
                    out.push(if square { v * v } else { v });
                }
            }
        }
        Ok(CpuWeights::Own(out))
    }

    fn weigh(&self, c: &Coils, (w, lead): (&CpuWeights, Lead), y: &mut CpuVector) -> Result<()> {
        let n = c.grid.plane();
        weights_fit(w, lead, n)?;
        self.coil_planes(c, y.get_mut()?, |(i, f, _), p| {
            let at = n * lead.at(i, f);
            lp::weigh(p, &w.get()[at..at + n]);
        })
    }

    fn expand(&self, c: &Coils, maps: &CpuVector, x: &CpuVector, y: &mut CpuVector) -> Result<()> {
        maps_fit(c, maps)?;
        same("image", x.get().len(), self.items * c.image())?;
        let (n, maps, x) = (c.grid.plane(), maps.get(), x.get());
        self.coil_planes(c, y.get_mut()?, |(i, f, coil), p| {
            let (lead, frame) = (c.maps.at(i, f), i * c.grid.frames + f);
            for m in 0..c.sets {
                let s = n * ((lead * c.sets + m) * c.coils + coil);
                let q = n * (frame * c.sets + m);
                let (s, x) = (&maps[s..s + n], &x[q..q + n]);
                if m == 0 {
                    lp::times(s, x, p);
                } else {
                    lp::add_times(s, x, p);
                }
            }
        })
    }

    fn combine(&self, c: &Coils, maps: &CpuVector, y: &CpuVector, x: &mut CpuVector) -> Result<()> {
        maps_fit(c, maps)?;
        same("coil data", y.get().len(), self.items * c.data())?;
        same("image", x.get().len(), self.items * c.image())?;
        let (n, w, maps, y) = (c.grid.plane(), c.grid.w, maps.get(), y.get());
        let t = threads_for(2 * std::mem::size_of_val(y), self.threads);
        try_for_each_run(x.get_mut()?, w, t, |first, run| {
            for (k, row) in run.chunks_mut(w).enumerate() {
                let (q, r) = ((first + k) / c.grid.h, (first + k) % c.grid.h);
                let (q, m) = (q / c.sets, q % c.sets);
                let lead = c.maps.at(q / c.grid.frames, q % c.grid.frames);
                row.fill(C32::default());
                for coil in 0..c.coils {
                    let s = ((lead * c.sets + m) * c.coils + coil) * n + r * w;
                    let q = (q * c.coils + coil) * n + r * w;
                    lp::add_conj(&maps[s..s + w], &y[q..q + w], row);
                }
            }
            Ok(())
        })
    }

    fn map_power(&self, c: &Coils, maps: &CpuVector, out: &CpuScalars) -> Result<()> {
        maps_fit(c, maps)?;
        let (n, w, maps) = (c.grid.plane(), c.grid.w, maps.get());
        self.reduce_by(self.items * c.grid.n(), w, out, lp::larger, |r| {
            let q = r.start / n;
            let s = c.maps.at(q / c.grid.frames, q % c.grid.frames);
            let at = |m: usize, k: usize, p: usize| {
                let z = maps[((s * c.sets + m) * c.coils + k) * n + p % n];
                (f64::from(z.re), f64::from(z.im))
            };
            r.fold(0.0, |peak, p| {
                let (mut power, mut first, mut cross) = (0.0, 0.0, (0.0, 0.0));
                for m in 0..c.sets {
                    for k in 0..c.coils {
                        let (a, b) = at(m, k, p);
                        power += a * a + b * b;
                        if m == 1 {
                            let (u, v) = at(0, k, p);
                            cross = (cross.0 + (u * a + v * b), cross.1 + (u * b - v * a));
                        }
                    }
                    if m == 0 {
                        first = power;
                    }
                }
                lp::larger(peak, lp::largest_root(c.sets, power, first, cross))
            })
        })
    }

    fn weight_peak(
        &self,
        (w, lead): (&CpuWeights, Lead),
        (h, wd): (usize, usize),
        out: &CpuScalars,
    ) -> Result<()> {
        weights_fit(w, lead, h * wd)?;
        let per = (lead.frames * h * wd).max(1);
        for i in 0..self.items {
            let at = (i % lead.items) * per;
            let vals = w.get()[at..at + per].iter();
            out.put(i, vals.fold(0.0, |m, &v| lp::larger(m, f64::from(v).abs())));
        }
        Ok(())
    }

    fn wavelet(
        &self,
        bank: &Bank,
        _: &CpuWeights,
        (h, w): (usize, usize),
        inverse: bool,
        x: &mut CpuVector,
        tmp: &mut CpuVector,
    ) -> Result<()> {
        bank.coarse(h, w)?;
        same("wavelet", x.get().len(), tmp.get().len())?;
        same("planes", x.get().len() % (h * w), 0)?;
        self.pairs(h * w, x.get_mut()?, tmp.get_mut()?, |x, tmp| {
            bank.plane(x, (h, w), inverse, tmp);
        })
    }
}
