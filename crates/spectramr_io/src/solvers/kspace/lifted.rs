//! The penalty of `giraf` ([`super::giraf`]): a weighted norm of the block-Toeplitz matrix `T(x)` of
//! k-space windows that wrap at the edges, through the DFT and without forming the matrix.

use super::super::space::{Coils, Grid, Lead, num};
use super::calib::Calib;
use super::geometry::Block;
use super::nullspace::Ops;
use super::poles;
use super::spirit_op::kernel_coils;
use crate::core::error::Result;
use crate::solvers::lowrank::dense::{h, n};

/// Bytes the two stacks of [`Penalty`] may take, beyond one matrix per item.
const STACK: usize = 512 << 20;

/// The `(e_j, w_j)` with `sum_j w_j e_j (G + e_j I)^-1 = ((G + e I) / e)^-q` for eigenvalues of `G`
/// up to 10 (the first iterate's are at most 1).
pub(super) fn shifts(e: f64, q: f64) -> Vec<(f64, f64)> {
    if q == 1.0 {
        return vec![(e, 1.0)];
    }
    (poles::power(q, 1.0 + 10.0 / e).into_iter())
        .map(|(s, w)| (e * (1.0 + s), w / (1.0 + s)))
        .collect()
}

/// `R(x) = tr(H T(x)^H T(x)) = sum_i ||H^(1/2) windows of w_i x||^2` and what makes `H`.
pub(super) struct Penalty<S: Ops> {
    /// `sets` and `coils` are both the data's coils, the "maps" the kernels.
    c: Coils,
    calib: Calib,
    /// `w_i`, real weights of the plane; `None` for 1.
    lifts: Vec<Option<S::Weights>>,
    pub kernels: S::Vector,
    wide: S::Vector,
    held: S::Vector,
    tmp: S::Vector,
    sum: S::Vector,
    pub gram: S::Mat,
    v: S::Mat,
    scaled: S::Mat,
    pub weights: S::Mat,
    pub values: S::Real,
    gains: S::Real,
    work: S::Work,
    narrow: S::Vector,
    top: S::Scalars,
    /// The matrices and roots of [`Ops::shifted_inverses`] where a power is a sum of them.
    stacks: Option<(S::Mat, S::Mat)>,
}

impl<S: Ops> Penalty<S> {
    /// `power`: whether [`Penalty::reweigh`] is to be called with `q < 1`.
    pub fn new(s: &S, data: Coils, kernel: usize, gradient: bool, power: bool) -> Result<Self> {
        let (g, coils) = (data.grid, data.coils);
        let calib = Calib {
            coils,
            plane: (g.h, g.w),
            window: (kernel, kernel),
            block: Block {
                top: 0,
                left: 0,
                height: g.h,
                width: g.w,
            },
        };
        let (u, all) = (calib.unknowns(), coils * coils * g.plane());
        let frequency = |along_w: bool| -> Vec<f32> {
            let of = |at: usize, n: usize| (at as f64 - (n / 2) as f64) / n as f64;
            (0..g.plane())
                .map(|e| match along_w {
                    true => of(e % g.w, g.w) as f32,
                    false => of(e / g.w, g.h) as f32,
                })
                .collect()
        };
        let lifts = match gradient {
            false => vec![None],
            true => vec![
                Some(s.weights(&frequency(false))?),
                Some(s.weights(&frequency(true))?),
            ],
        };
        let stacks = if power && S::PARALLEL_INVERSES {
            let side_by_side = (STACK / (32 * u * u * g.items)).clamp(1, poles::POLES);
            let count = g.items * side_by_side;
            Some((s.mat(count, u, u)?, s.mat(count, u, u)?))
        } else {
            None
        };
        Ok(Penalty {
            stacks,
            c: kernel_coils(data),
            kernels: s.vector(all)?,
            wide: s.vector(all)?,
            held: s.vector(data.data())?,
            tmp: s.vector(data.data())?,
            sum: s.vector(if gradient { data.data() } else { 0 })?,
            gram: s.mat(g.items, u, u)?,
            v: s.mat(g.items, u, u)?,
            scaled: s.mat(g.items, u, u)?,
            weights: s.mat(g.items, u, u)?,
            values: s.reals(g.items, u)?,
            gains: s.reals(g.items, u)?,
            work: s.work(g.items, u)?,
            narrow: s.vector(u * u)?,
            top: s.scalars(0.0)?,
            calib,
            lifts,
        })
    }

    /// `held` = the coil images of `w_i x`.
    fn load(&mut self, s: &S, i: usize, x: &S::Vector) -> Result<()> {
        s.copy(x, &mut self.held)?;
        if let Some(w) = &self.lifts[i] {
            s.weigh(&self.c, (w, Lead::ONE), &mut self.held)?;
        }
        s.fft2c(self.calib.plane, true, &mut self.held, &mut self.tmp)
    }

    /// `gram = T(x)^H T(x)`. The kernels are overwritten.
    pub fn lift(&mut self, s: &S, x: &S::Vector) -> Result<()> {
        // Coil `b` as a frame and `a` as a map set: the plane `(b, a)` is `conj(x_a) x_b`.
        let pairs = Coils {
            grid: Grid {
                frames: self.c.coils,
                ..self.c.grid
            },
            coils: 1,
            ..self.c
        };
        let plane = self.calib.plane;
        let scale = ((plane.0 * plane.1) as f64).sqrt();
        for i in 0..self.lifts.len() {
            self.load(s, i, x)?;
            s.combine(&pairs, &self.held, &self.held, &mut self.kernels)?;
            s.fft2c(plane, false, &mut self.kernels, &mut self.wide)?;
            s.circulant_gram(&self.calib, scale, &self.kernels, i > 0, &mut self.gram)?;
        }
        Ok(())
    }

    /// The kernels of `H = ((G + e top) / (e top))^-q` of [`Penalty::lift`]'s Gram matrix `G`,
    /// `top` the largest eigenvalue of the first one.
    pub fn reweigh(&mut self, s: &S, first: bool, e: f64, q: f64) -> Result<()> {
        let Penalty {
            gram,
            v,
            values,
            scaled,
            stacks,
            ..
        } = self;
        if first || (q != 1.0 && stacks.is_none()) {
            s.eigh(&self.work, gram, values, v, None)?;
            if first {
                s.entry(values, self.calib.unknowns() - 1, &self.top)?;
            }
            s.power_gains(values, &self.top, e, 0.5 * q, &mut self.gains)?;
            s.scale_cols(1.0, v, Some(&self.gains), 0.0, scaled)?;
            for at in 0..self.c.grid.items {
                let to = (&mut self.weights, at);
                s.gemm(&self.work, 1.0, n(scaled, at), h(scaled, at), 0.0, to)?;
            }
        } else {
            // Inverses, a fraction of the cost of the decomposition.
            let shifts = shifts(e, q);
            let scratch = match stacks {
                Some((shifted, roots)) => (shifted, roots),
                None => (scaled, v),
            };
            let (work, out) = (&self.work, &mut self.weights);
            s.shifted_inverses(work, gram, &self.top, &shifts, scratch, out)?;
        }
        let (c, out) = (&self.calib, &mut self.kernels);
        s.difference_kernels(c, &self.weights, &mut self.narrow, out)?;
        // ifft2c is orthonormal and the matrix carries no 1 / sqrt(hw).
        s.fft2c(c.plane, true, out, &mut self.wide)?;
        s.scale(num(((c.plane.0 * c.plane.1) as f64).sqrt()), out)
    }

    /// `out = 1/2` the gradient of `R` at `x`.
    pub fn gradient(&mut self, s: &S, x: &S::Vector, out: &mut S::Vector) -> Result<()> {
        for i in 0..self.lifts.len() {
            self.load(s, i, x)?;
            let to = if i == 0 { &mut *out } else { &mut self.sum };
            s.combine(&self.c, &self.kernels, &self.held, to)?;
            s.fft2c(self.calib.plane, false, to, &mut self.tmp)?;
            if let Some(w) = &self.lifts[i] {
                s.weigh(&self.c, (w, Lead::ONE), to)?;
            }
            if i > 0 {
                s.axpby(num(1.0), &self.sum, num(1.0), out)?;
            }
        }
        Ok(())
    }
}
