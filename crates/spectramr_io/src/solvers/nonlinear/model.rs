//! The NLINV forward model (Uecker 2008), `G(rho, c^)_j = M F (rho c_j)` with smooth
//! coils `c_j = F^H (w c^_j)`, `w(k) = (1 + s |k|^2)^(-l/2)`, `F = fft2c`, `|k|` in cycles per
//! field of view over the matrix size. An item's unknowns are `(rho, c^)`: one plane, then `C`.
//! BART's `src/noir` has the same weights and unitary transforms.

use super::super::ops::NonlinOp;
use super::super::space::{Coils, Grid, Lead, num};
use super::Ops;
use crate::core::error::Result;

/// The Sobolev weights, centred.
pub fn sobolev(g: &Grid, s: f64, l: f64) -> Vec<f32> {
    let k = |i: usize, n: usize| (i as f64 - (n / 2) as f64) / n as f64;
    (0..g.plane())
        .map(|e| {
            let k2 = k(e / g.w, g.h).powi(2) + k(e % g.w, g.w).powi(2);
            (1.0 + s * k2).powf(-l / 2.0) as f32
        })
        .collect()
}

pub struct Nlinv<S: Ops> {
    /// One frame and one set.
    pub dims: Coils,
    mask: S::Weights,
    lead: Lead,
    sobolev: S::Weights,
    /// The mask squared for [`Space::gram`] on the coil planes, each an image of its own.
    twice: S::Weights,
    planes: Coils,
    /// The point of the linearisation: `rho`, the coil images and `conj(rho)`.
    rho: S::Vector,
    conj: S::Vector,
    pub c: S::Vector,
    /// Coil images of a step, `S x C` planes.
    dc: S::Vector,
    img: S::Vector,
    coil: S::Vector,
    more: S::Vector,
    /// The scratch of every transform.
    work: S::Vector,
}

impl<S: Ops> Nlinv<S> {
    pub fn new(s: &S, dims: Coils, (mask, lead): (S::Weights, Lead), w: &[f32]) -> Result<Self> {
        let (hw, maps) = (dims.grid.plane(), dims.data());
        let (g, one) = (dims.grid, Lead::ONE);
        let planes = Coils {
            grid: Grid {
                frames: dims.coils,
                ..g
            },
            sets: 1,
            coils: 1,
            maps: one,
        };
        Ok(Nlinv {
            twice: s.dft_order((&mask, lead), (g.h, g.w), true)?,
            planes,
            sobolev: s.weights(w)?,
            rho: s.vector(hw)?,
            conj: s.vector(hw)?,
            c: s.vector(maps)?,
            dc: s.vector(maps)?,
            img: s.vector(hw)?,
            coil: s.vector(maps)?,
            more: s.vector(maps)?,
            work: s.vector(maps)?,
            dims,
            mask,
            lead,
        })
    }

    fn plane(&self) -> (usize, usize) {
        (self.dims.grid.h, self.dims.grid.w)
    }

    /// The coil images `F^H (w c^)` of `u` into `dc`.
    pub fn coil_images(&mut self, s: &S, u: &S::Vector) -> Result<()> {
        let (dims, plane) = (self.dims, self.plane());
        s.part((u, dims.grid.plane()), (&mut self.dc, 0), dims.data())?;
        s.weigh(&dims, (&self.sobolev, Lead::ONE), &mut self.dc)?;
        s.fft2c(plane, true, &mut self.dc, &mut self.work)
    }

    /// The coil images of the last [`Nlinv::coil_images`].
    pub fn maps(&self) -> &S::Vector {
        &self.dc
    }

    /// The coil images of `J d` into `coil`.
    fn turn(&mut self, s: &S, d: &S::Vector) -> Result<()> {
        let c = self.dims;
        self.coil_images(s, d)?;
        s.expand(&c, &self.dc, &self.rho, &mut self.more)?;
        s.part((d, 0), (&mut self.img, 0), c.grid.plane())?;
        s.expand(&c, &self.c, &self.img, &mut self.coil)?;
        s.axpby(num(1.0), &self.more, num(1.0), &mut self.coil)
    }

    /// The adjoint of [`Nlinv::turn`] on `coil`.
    fn turn_back(&mut self, s: &S, x: &mut S::Vector) -> Result<()> {
        let (c, plane) = (self.dims, self.plane());
        let hw = c.grid.plane();
        s.combine(&c, &self.c, &self.coil, &mut self.img)?;
        s.part((&self.img, 0), (x, 0), hw)?;
        // conj(rho) z_j: the expansion of one image plane by the planes z.
        s.expand(&c, &self.coil, &self.conj, &mut self.dc)?;
        s.fft2c(plane, false, &mut self.dc, &mut self.work)?;
        s.weigh(&c, (&self.sobolev, Lead::ONE), &mut self.dc)?;
        s.part((&self.dc, 0), (x, hw), c.data())
    }

    /// `M F` of `self.coil` into `y`.
    fn measure(&mut self, s: &S, y: &mut S::Vector) -> Result<()> {
        let plane = self.plane();
        s.copy(&self.coil, y)?;
        s.fft2c(plane, false, y, &mut self.work)?;
        s.weigh(&self.dims, (&self.mask, self.lead), y)
    }
}

impl<S: Ops> NonlinOp<S> for Nlinv<S> {
    fn unknowns_len(&self) -> usize {
        self.dims.grid.plane() + self.dims.data()
    }

    fn data_len(&self) -> usize {
        self.dims.data()
    }

    fn apply(&mut self, s: &S, x: &S::Vector, y: &mut S::Vector) -> Result<()> {
        let dims = self.dims;
        self.coil_images(s, x)?;
        s.part((x, 0), (&mut self.img, 0), dims.grid.plane())?;
        s.expand(&dims, &self.dc, &self.img, &mut self.coil)?;
        self.measure(s, y)
    }

    fn linearise(&mut self, s: &S, x: &S::Vector) -> Result<()> {
        let hw = self.dims.grid.plane();
        self.coil_images(s, x)?;
        s.copy(&self.dc, &mut self.c)?;
        s.part((x, 0), (&mut self.rho, 0), hw)?;
        s.conj(&self.rho, &mut self.conj)
    }

    /// The coil images of `x` are computed once for both.
    fn linearise_apply(&mut self, s: &S, x: &S::Vector, y: &mut S::Vector) -> Result<()> {
        self.linearise(s, x)?;
        s.expand(&self.dims, &self.c, &self.rho, &mut self.coil)?;
        self.measure(s, y)
    }

    fn jvp(&mut self, s: &S, d: &S::Vector, y: &mut S::Vector) -> Result<()> {
        self.turn(s, d)?;
        self.measure(s, y)
    }

    fn vjp(&mut self, s: &S, r: &S::Vector, x: &mut S::Vector) -> Result<()> {
        let (c, plane) = (self.dims, self.plane());
        s.copy(r, &mut self.coil)?;
        s.weigh(&c, (&self.mask, self.lead), &mut self.coil)?;
        s.fft2c(plane, true, &mut self.coil, &mut self.work)?;
        self.turn_back(s, x)
    }

    /// The transforms over the mask are one [`Space::gram`], which needs no centring.
    fn normal(&mut self, s: &S, d: &S::Vector, _: &mut S::Vector, x: &mut S::Vector) -> Result<()> {
        self.turn(s, d)?;
        let (w, scratch) = ((&self.twice, self.lead), (&mut self.more, &mut self.work));
        s.gram(&self.planes, None, w, &self.coil, scratch)?;
        std::mem::swap(&mut self.coil, &mut self.work);
        self.turn_back(s, x)
    }
}
