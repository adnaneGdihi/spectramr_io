//! The orthonormal DFT along the frames as a matrix, and `lam ||F x||_1` on it.

use super::Ops;
use crate::core::error::Result;
use crate::solvers::reg::{Pair, Prox};
use crate::solvers::space::{Norm, Op, per};

pub const PAIR: Pair = Pair {
    g: "l1",
    transform: "temporal_fft",
    exact_prox: true,
    quadratic: false,
};

/// `(rows, cols)` complex numbers as float32 pairs, row by row, from `entry(r, c) = (re, im)`.
pub fn matrix(rows: usize, cols: usize, entry: impl Fn(usize, usize) -> (f64, f64)) -> Vec<f32> {
    let mut m = Vec::with_capacity(2 * rows * cols);
    for r in 0..rows {
        for c in 0..cols {
            let (re, im) = entry(r, c);
            m.extend([re as f32, im as f32]);
        }
    }
    m
}

/// `F[k][e] = exp(-2 pi i k e / n) / sqrt(n)`, or its adjoint.
pub fn dft(n: usize, inverse: bool) -> Vec<f32> {
    let sign = if inverse { 1.0 } else { -1.0 };
    matrix(n, n, |k, e| {
        let turn = ((k * e) % n) as f64 / n as f64;
        let (s, c) = (sign * std::f64::consts::TAU * turn).sin_cos();
        (c / (n as f64).sqrt(), s / (n as f64).sqrt())
    })
}

/// `F`, the orthonormal DFT along the frames of every pixel.
pub struct Frames<S: Ops> {
    forward: S::Weights,
    back: S::Weights,
    frames: usize,
    plane: (usize, usize),
}

impl<S: Ops> Frames<S> {
    pub fn new(s: &S, frames: usize, plane: (usize, usize)) -> Result<Self> {
        Ok(Frames {
            forward: s.weights(&dft(frames, false))?,
            back: s.weights(&dft(frames, true))?,
            frames,
            plane,
        })
    }

    /// The coefficients of an item.
    pub fn len(&self) -> usize {
        self.frames * self.plane.0 * self.plane.1
    }

    /// `c = F x`.
    pub fn analyse(&self, s: &S, x: &S::Vector, c: &mut S::Vector) -> Result<()> {
        s.mix_frames(&self.forward, (self.frames, self.frames), self.plane, x, c)
    }

    /// `x = F^H c`.
    pub fn synthesise(&self, s: &S, c: &S::Vector, x: &mut S::Vector) -> Result<()> {
        s.mix_frames(&self.back, (self.frames, self.frames), self.plane, c, x)
    }
}

pub struct TemporalL1<S: Ops> {
    lam: S::Scalars,
    t: S::Scalars,
    f: Frames<S>,
    coef: S::Vector,
}

impl<S: Ops> TemporalL1<S> {
    pub fn new(s: &S, lam: S::Scalars, frames: usize, plane: (usize, usize)) -> Result<Self> {
        Ok(TemporalL1 {
            t: s.scalars(0.0)?,
            f: Frames::new(s, frames, plane)?,
            coef: s.vector(frames * plane.0 * plane.1)?,
            lam,
        })
    }
}

impl<S: Ops> Prox<S> for TemporalL1<S> {
    fn value(&mut self, s: &S, x: &S::Vector, out: &S::Scalars) -> Result<()> {
        self.f.analyse(s, x, &mut self.coef)?;
        s.measure(Norm::One, self.f.plane, (0, 0), &self.coef, out)?;
        s.map(Op::Mul, per(out), per(&self.lam), out)
    }

    fn prox(&mut self, s: &S, step: &S::Scalars, x: &mut S::Vector) -> Result<()> {
        self.f.analyse(s, x, &mut self.coef)?;
        s.map(Op::Mul, per(step), per(&self.lam), &self.t)?;
        s.soft(per(&self.t), self.f.plane, (0, 0), &mut self.coef)?;
        self.f.synthesise(s, &self.coef, x)
    }
}
