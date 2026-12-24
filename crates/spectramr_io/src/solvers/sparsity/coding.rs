//! A dictionary learned from the patches it codes: orthogonal matching pursuit (Pati et al. 1993)
//! and the method of optimal directions (Engan et al. 1999), `D = Y A^H (A A^H)^-1` with its columns
//! normalised. K-SVD updates one atom together with its codes instead, which US 8,165,215 claims.

use super::{Fitted, Patches};
use crate::core::error::Result;
use crate::solvers::Backend;
use crate::solvers::lowrank::dense::{Dense, h, n};
use crate::solvers::space::C32;

/// The ridge of `A A^H`, relative to its trace: a guard for atoms always used together.
const RIDGE: f64 = 1e-10;

/// The 2-D cosine dictionary, `side^2` pixels by `atoms`: `cos(pi (p + 1/2) k / m)` along each axis
/// for `m = sqrt(atoms)` frequencies, without its mean but for `k = 0`, normalised. With as many
/// atoms as pixels it is the orthonormal DCT.
pub fn cosines(side: usize, atoms: usize) -> Vec<f64> {
    let m = atoms.isqrt();
    let line = |k: usize| -> Vec<f64> {
        let turn = |p: usize| std::f64::consts::PI * (p as f64 + 0.5) * k as f64 / m as f64;
        let mut v: Vec<f64> = (0..side).map(|p| turn(p).cos()).collect();
        let mean = v.iter().sum::<f64>() / side as f64;
        if k > 0 {
            v.iter_mut().for_each(|v| *v -= mean);
        }
        let size = v.iter().map(|v| v * v).sum::<f64>().sqrt();
        v.iter().map(|v| v / size).collect()
    };
    let lines: Vec<Vec<f64>> = (0..m).map(line).collect();
    let mut d = vec![0.0; side * side * atoms];
    for (e, v) in d.iter_mut().enumerate() {
        let (p, k) = (e / atoms, e % atoms);
        *v = lines[k / m][p / side] * lines[k % m][p % side];
    }
    d
}

/// The dictionary, the codes of every patch and the buffers of both updates.
pub struct Dictionary<S: Backend> {
    pub g: Patches,
    pub atoms: S::Vector,
    pub codes: S::Vector,
    corr: S::Vector,
    sums: S::Vector,
    wide: S::Mat,
    new: S::Mat,
    cross: S::Mat,
    gram: S::Mat,
    shifted: S::Mat,
    root: S::Mat,
    inverse: S::Mat,
    work: S::Work,
    trace: S::Scalars,
}

impl<S: Backend> Dictionary<S> {
    /// The cosine dictionary, one per item.
    pub fn new(s: &S, g: Patches) -> Result<Self> {
        let (pixels, k, items) = (g.pixels(), g.atoms, s.items());
        let start: Vec<C32> = (cosines(g.side, k).iter())
            .map(|v| C32::new(*v as f32, 0.0))
            .collect();
        let mut atoms = s.vector(pixels * k)?;
        Dense::store(s, &start.repeat(items), &mut atoms)?;
        let mut wide = s.mat(items, pixels, k)?;
        s.atoms(&g, None, &mut atoms, &mut wide)?;
        let square = || s.mat(items, k, k);
        Ok(Dictionary {
            atoms,
            wide,
            codes: s.vector(k * g.count())?,
            corr: s.vector(k * g.count())?,
            sums: s.vector(s.cross_work(g.count(), pixels.max(k), k))?,
            new: s.mat(items, pixels, k)?,
            cross: s.mat(items, pixels, k)?,
            gram: square()?,
            shifted: square()?,
            root: square()?,
            inverse: square()?,
            work: s.work(items, k)?,
            trace: s.scalars(0.0)?,
            g,
        })
    }

    /// The codes of the patches `y` with at most `stop.0` atoms each.
    pub fn code(&mut self, s: &S, y: &S::Vector, stop: (usize, &S::Scalars)) -> Result<()> {
        let (g, k) = (&self.g, self.g.atoms);
        s.mix_basis(
            &self.atoms,
            (k, g.pixels()),
            true,
            g.plane,
            y,
            &mut self.corr,
        )?;
        for i in 0..s.items() {
            let (d, to) = (&self.wide, (&mut self.gram, i));
            s.gemm(&self.work, 1.0, h(d, i), n(d, i), 0.0, to)?;
        }
        s.pursue(g, stop, y, (&self.corr, &self.gram), &mut self.codes)
    }

    /// The atoms that fit the patches `y` best with these codes; one no patch uses stays.
    pub fn learn(&mut self, s: &S, y: &S::Vector) -> Result<()> {
        let (g, k, points) = (self.g, self.g.atoms, self.g.count());
        let codes = (&self.codes, k);
        let y = (y, g.pixels());
        s.cross(
            points,
            y,
            codes,
            (&self.work, &mut self.sums),
            &mut self.cross,
        )?;
        s.cross(
            points,
            codes,
            codes,
            (&self.work, &mut self.sums),
            &mut self.gram,
        )?;
        s.dot(&self.codes, &self.codes, &self.trace)?;
        let scratch = (&mut self.shifted, &mut self.root);
        let shift = (&self.trace, RIDGE);
        let one = [(RIDGE, 1.0)];
        s.shifted_inverses(
            &self.work,
            &self.gram,
            &self.trace,
            &one,
            scratch,
            &mut self.inverse,
        )?;
        for i in 0..s.items() {
            let (p, q) = (n(&self.cross, i), n(&self.inverse, i));
            s.gemm(&self.work, 1.0, p, q, 0.0, (&mut self.new, i))?;
        }
        // The inverse carries the shift as a factor, and with it the energy of the image.
        s.atoms(
            &g,
            Some(Fitted {
                atoms: &self.new,
                shift,
            }),
            &mut self.atoms,
            &mut self.wide,
        )
    }

    /// `y = D A`, the patches as coded.
    pub fn decode(&self, s: &S, y: &mut S::Vector) -> Result<()> {
        let g = &self.g;
        let shape = (g.pixels(), g.atoms);
        s.mix_basis(&self.atoms, shape, false, g.plane, &self.codes, y)
    }
}
