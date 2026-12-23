//! The NLINV forward model (Uecker 2008), `G(rho, c^)_j = M F (sum_m rho_m c_mj)` with smooth
//! coils `c_mj = F^H (w c^_mj)`, `w(k) = (1 + s |k|^2)^(-l/2)`, `F = fft2c`, `|k|` in cycles per
//! field of view over the matrix size. BART's `src/noir` has the same weights and unitary transforms. The unknowns of `S` map sets are
//! `S` planes of `rho`, then `S x C` of `c^`.

use super::super::ops::NonlinOp;
use super::super::space::{Coils, Grid, Lead, num};
use super::Ops;
use crate::core::error::{Error, Result};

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

/// The sampling mask, and its square in the order of [`Space::gram`]; made together, so neither
/// outlives the other.
struct Mask<S: Ops> {
    once: S::Weights,
    twice: S::Weights,
    lead: Lead,
}

impl<S: Ops> Mask<S> {
    fn new(s: &S, plane: (usize, usize), (once, lead): (S::Weights, Lead)) -> Result<Self> {
        Ok(Mask {
            twice: s.dft_order((&once, lead), plane, true)?,
            once,
            lead,
        })
    }
}

pub struct Nlinv<S: Ops> {
    /// One frame and `dims.sets` map sets.
    pub dims: Coils,
    /// The same without the sets: the coil data's layout.
    one: Coils,
    mask: Mask<S>,
    sobolev: S::Weights,
    /// The coil planes, each an image of its own, for [`Space::gram`].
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
    plane: S::Vector,
    /// The scratch of every transform.
    work: S::Vector,
}

impl<S: Ops> Nlinv<S> {
    pub fn new(s: &S, dims: Coils, mask: (S::Weights, Lead), w: &[f32]) -> Result<Self> {
        if dims.grid.frames != 1 {
            return Err(Error::Runtime("the NLINV model has one frame".into()));
        }
        let (images, data) = (dims.image(), dims.data());
        let maps = dims.sets * data;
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
            mask: Mask::new(s, (g.h, g.w), mask)?,
            planes,
            sobolev: s.weights(w)?,
            rho: s.vector(images)?,
            conj: s.vector(images)?,
            c: s.vector(maps)?,
            dc: s.vector(maps)?,
            img: s.vector(images)?,
            coil: s.vector(data)?,
            more: s.vector(data)?,
            work: s.vector(maps)?,
            plane: s.vector(dims.grid.plane())?,
            one: Coils { sets: 1, ..dims },
            dims,
        })
    }

    /// Every coil plane of every set, for the point-wise products.
    fn all(&self) -> Coils {
        Coils {
            sets: 1,
            coils: self.dims.sets * self.dims.coils,
            ..self.dims
        }
    }

    /// Another mask at the same point.
    pub fn set_mask(&mut self, s: &S, mask: (S::Weights, Lead)) -> Result<()> {
        self.mask = Mask::new(s, self.plane(), mask)?;
        Ok(())
    }

    fn plane(&self) -> (usize, usize) {
        (self.dims.grid.h, self.dims.grid.w)
    }

    /// The coil images `F^H (w c^)` of `u` into `dc`.
    pub fn coil_images(&mut self, s: &S, u: &S::Vector) -> Result<()> {
        let (all, plane) = (self.all(), self.plane());
        s.part((u, self.dims.image()), (&mut self.dc, 0), all.data())?;
        s.weigh(&all, (&self.sobolev, Lead::ONE), &mut self.dc)?;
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
        s.part((d, 0), (&mut self.img, 0), c.image())?;
        s.expand(&c, &self.c, &self.img, &mut self.coil)?;
        s.axpby(num(1.0), &self.more, num(1.0), &mut self.coil)
    }

    /// The adjoint of [`Nlinv::turn`] on `coil`.
    fn turn_back(&mut self, s: &S, x: &mut S::Vector) -> Result<()> {
        let (c, one, plane) = (self.dims, self.one, self.plane());
        let (hw, data) = (c.grid.plane(), c.data());
        s.combine(&c, &self.c, &self.coil, &mut self.img)?;
        s.part((&self.img, 0), (x, 0), c.image())?;
        // conj(rho_m) z_j: the expansion of one image plane by the planes z.
        if c.sets == 1 {
            s.expand(&one, &self.coil, &self.conj, &mut self.dc)?;
        } else {
            for m in 0..c.sets {
                s.part((&self.conj, m * hw), (&mut self.plane, 0), hw)?;
                s.expand(&one, &self.coil, &self.plane, &mut self.more)?;
                s.part((&self.more, 0), (&mut self.dc, m * data), data)?;
            }
        }
        let all = self.all();
        s.fft2c(plane, false, &mut self.dc, &mut self.work)?;
        s.weigh(&all, (&self.sobolev, Lead::ONE), &mut self.dc)?;
        s.part((&self.dc, 0), (x, c.image()), all.data())
    }

    /// `M F` of `self.coil` into `y`.
    fn measure(&mut self, s: &S, y: &mut S::Vector) -> Result<()> {
        let plane = self.plane();
        s.copy(&self.coil, y)?;
        s.fft2c(plane, false, y, &mut self.work)?;
        s.weigh(&self.one, (&self.mask.once, self.mask.lead), y)
    }
}

impl<S: Ops> NonlinOp<S> for Nlinv<S> {
    fn unknowns_len(&self) -> usize {
        self.dims.image() + self.dims.sets * self.dims.data()
    }

    fn data_len(&self) -> usize {
        self.dims.data()
    }

    fn apply(&mut self, s: &S, x: &S::Vector, y: &mut S::Vector) -> Result<()> {
        let dims = self.dims;
        self.coil_images(s, x)?;
        s.part((x, 0), (&mut self.img, 0), dims.image())?;
        s.expand(&dims, &self.dc, &self.img, &mut self.coil)?;
        self.measure(s, y)
    }

    fn linearise(&mut self, s: &S, x: &S::Vector) -> Result<()> {
        self.coil_images(s, x)?;
        s.copy(&self.dc, &mut self.c)?;
        s.part((x, 0), (&mut self.rho, 0), self.dims.image())?;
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
        let plane = self.plane();
        s.copy(r, &mut self.coil)?;
        s.weigh(&self.one, (&self.mask.once, self.mask.lead), &mut self.coil)?;
        s.fft2c(plane, true, &mut self.coil, &mut self.work)?;
        self.turn_back(s, x)
    }

    /// With one set the transforms over the mask are one [`Space::gram`], which needs no
    /// centring.
    fn normal(
        &mut self,
        s: &S,
        d: &S::Vector,
        x: &mut S::Vector,
        between: &mut S::Vector,
    ) -> Result<()> {
        if self.dims.sets > 1 {
            self.jvp(s, d, between)?;
            return self.vjp(s, between, x);
        }
        self.turn(s, d)?;
        let w = (&self.mask.twice, self.mask.lead);
        let scratch = (&mut self.more, &mut self.work);
        s.gram(&self.planes, None, w, &self.coil, scratch)?;
        std::mem::swap(&mut self.coil, &mut self.work);
        self.turn_back(s, x)
    }
}
