//! The temporal transforms of the weighted systems: the DFT along the frames, or the principal
//! components of a series.

use super::Ops;
use crate::core::error::Result;
use crate::kernels::linalg::{C64, eigh::Eigh};
use crate::solvers::kspace::calib::{Calib, Ops as Calibrate};
use crate::solvers::kspace::geometry::Block;
use crate::solvers::lowrank::temporal::Frames;
use crate::solvers::space::{C32, Grid};

pub enum Along<S: Ops> {
    Dft(Frames<S>),
    Components(Components<S>),
}

impl<S: Ops> Along<S> {
    /// The coefficients of an item.
    pub fn len(&self) -> usize {
        match self {
            Along::Dft(f) => f.len(),
            Along::Components(c) => c.k * c.plane.0 * c.plane.1,
        }
    }

    /// `c = F x`.
    pub fn analyse(&self, s: &S, x: &S::Vector, c: &mut S::Vector) -> Result<()> {
        match self {
            Along::Dft(f) => f.analyse(s, x, c),
            Along::Components(b) => s.mix_basis(&b.phi, (b.k, b.frames), true, b.plane, x, c),
        }
    }

    /// `x = F^H c`.
    pub fn synthesise(&self, s: &S, c: &S::Vector, x: &mut S::Vector) -> Result<()> {
        match self {
            Along::Dft(f) => f.synthesise(s, c, x),
            Along::Components(b) => s.mix_basis(&b.phi, (b.frames, b.k), false, b.plane, c, x),
        }
    }
}

/// `F = Phi^H`, the columns of `Phi` the leading principal components of each item's series.
pub struct Components<S: Ops> {
    /// `(frames, k)` per item.
    phi: S::Vector,
    frames: usize,
    k: usize,
    plane: (usize, usize),
}

impl<S: Ops + Calibrate> Components<S> {
    /// The first `k` components of the series `x`, by the energy they hold, no mean removed. The
    /// eigenvectors of its `frames x frames` Gram matrix are found on the host: one read, in setup.
    pub fn of(s: &S, x: &S::Vector, g: Grid, k: usize) -> Result<Self> {
        let e = g.frames;
        let block = Block {
            top: 0,
            left: 0,
            height: g.h,
            width: g.w,
        };
        // A window of one sample over the frames as coils: the normal matrix of the series.
        let calib = Calib {
            coils: e,
            plane: (g.h, g.w),
            window: (1, 1),
            block,
        };
        let (mut gram, mut scratch) = (s.wide(e * e)?, s.gram_scratch(&[calib])?);
        s.calib_gram(&calib, 0..g.items, x, &mut scratch, &mut gram)?;
        let mut phi = s.vector(e * k)?;
        if let Some(gram) = s.read_wide(&gram)? {
            let mut all = Vec::with_capacity(g.items * e * k);
            let mut eigh = Eigh::new(e);
            let (mut w, mut v) = (vec![0.0; e], vec![C64::default(); e * e]);
            for gram in gram.chunks_exact(e * e) {
                eigh.run(gram, &mut w, &mut v)?;
                // `gram = conj(X X^H)`, so its eigenvectors are the conjugate components.
                all.extend((0..e * k).map(|at| {
                    let z = v[at / k * e + e - 1 - at % k];
                    C32::new(z.re as f32, -z.im as f32)
                }));
            }
            s.store(&all, &mut phi)?;
        }
        Ok(Components {
            phi,
            frames: e,
            k,
            plane: (g.h, g.w),
        })
    }
}
