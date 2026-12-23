//! The nonlinear trait holds a signal model composed with an encoding operator.

use super::super::ops::{NonlinOp, Operator, sense::Sense};
use super::super::space::{C32, Space};
use super::super::space_cpu::{CpuSpace, CpuVector, CpuWeights};
use super::{Problem, draw, inner};
use crate::core::error::Result;

/// `A(rho exp(-t_f r))`: unknowns `(rho, r)` with `r` real, `A` SENSE over the frames `f`.
struct Decay<'a> {
    a: Sense<CpuSpace<'a>>,
    te: [f32; 3],
    n: usize,
    at: Vec<C32>,
    images: CpuVector<'a>,
}

impl Decay<'_> {
    /// `(frame, pixel, exp(-t r), t)` over the images.
    fn each(&self, x: &[C32]) -> Vec<(usize, f32, f32)> {
        let n = self.n;
        (0..3 * n)
            .map(|e| {
                (
                    e % n,
                    (-self.te[e / n] * x[n + e % n].re).exp(),
                    self.te[e / n],
                )
            })
            .collect()
    }
}

impl<'a> NonlinOp<CpuSpace<'a>> for Decay<'a> {
    fn unknowns_len(&self) -> usize {
        2 * self.n
    }
    fn data_len(&self) -> usize {
        self.a.data_len()
    }
    fn apply(&mut self, s: &CpuSpace<'a>, x: &CpuVector<'a>, y: &mut CpuVector<'a>) -> Result<()> {
        let v = self
            .each(x.get())
            .into_iter()
            .map(|(p, e, _)| x.get()[p] * e);
        self.images = CpuVector::Own(v.collect());
        self.a.forward(s, &self.images, y)
    }
    fn linearise(&mut self, _: &CpuSpace<'a>, x: &CpuVector<'a>) -> Result<()> {
        self.at = x.get().to_vec();
        Ok(())
    }
    fn jvp(&mut self, s: &CpuSpace<'a>, d: &CpuVector<'a>, y: &mut CpuVector<'a>) -> Result<()> {
        let (d, x, n) = (d.get(), &self.at, self.n);
        let v = (self.each(x).into_iter()).map(|(p, e, t)| d[p] * e - x[p] * (e * t * d[n + p].re));
        self.images = CpuVector::Own(v.collect());
        self.a.forward(s, &self.images, y)
    }
    fn vjp(&mut self, s: &CpuSpace<'a>, r: &CpuVector<'a>, out: &mut CpuVector<'a>) -> Result<()> {
        self.a.adjoint(s, r, &mut self.images)?;
        let each = self.each(&self.at);
        let out = out.get_mut()?;
        out.fill(C32::default());
        for ((p, e, t), g) in each.into_iter().zip(self.images.get()) {
            out[p] += g * e;
            out[self.n + p].re -= (self.at[p].conj() * g).re * e * t;
        }
        Ok(())
    }
    fn normal(&mut self, s: &CpuSpace<'a>, d: &CpuVector<'a>, x: &mut CpuVector<'a>) -> Result<()> {
        let mut y = s.vector(self.data_len())?;
        self.jvp(s, d, &mut y)?;
        self.vjp(s, &y, x)
    }
}

#[test]
fn a_signal_model_composes_with_the_encoding_and_its_jacobian_is_adjoint() {
    let mut p = Problem::new((1, 3, 1), (8, 6));
    p.c.grid.frames = 3;
    let (s, n) = (CpuSpace::new(1, 1), 48);
    let mask = (CpuWeights::In(&p.mask), p.lead);
    let mut g = Decay {
        a: Sense::new(&s, p.c, Some(CpuVector::In(&p.maps)), mask).unwrap(),
        te: [0.1, 0.4, 0.9],
        n,
        at: vec![],
        images: s.vector(3 * n).unwrap(),
    };
    assert_eq!((g.unknowns_len(), g.data_len()), (2 * n, 3 * 3 * n));
    let own = |v: Vec<C32>| CpuVector::Own(v);
    let real = |mut v: Vec<C32>| {
        v[n..].iter_mut().for_each(|z| z.im = 0.0);
        v
    };
    let (x, d) = (real(draw(1, 2 * n)), real(draw(2, 2 * n)));
    let r = own(draw(3, 9 * n));
    let mut jd = s.vector(9 * n).unwrap();
    let mut jr = s.vector(2 * n).unwrap();
    g.linearise(&s, &own(x.clone())).unwrap();
    g.jvp(&s, &own(d.clone()), &mut jd).unwrap();
    g.vjp(&s, &r, &mut jr).unwrap();
    let (a, b) = (inner(jd.get(), r.get()).re, inner(&d, jr.get()).re);
    assert!((a - b).abs() < 1e-4 * a.abs().max(1.0), "{a} against {b}");
    // The central difference of G along d.
    let mut at = |h: f32| {
        let v = x.iter().zip(&d).map(|(x, d)| x + d * h).collect();
        let mut y = s.vector(9 * n).unwrap();
        g.apply(&s, &own(v), &mut y).unwrap();
        y.get().to_vec()
    };
    let (up, down) = (at(1e-2), at(-1e-2));
    let slope: Vec<C32> = up.iter().zip(&down).map(|(u, d)| (u - d) / 2e-2).collect();
    assert!(super::off(&slope, jd.get()) < 2e-3);
}
