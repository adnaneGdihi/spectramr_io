//! The NLINV forward model (Uecker 2008), `G(rho, c^)_j = M F (sum_m rho_m c_mj)` with smooth
//! coils `c_mj = F^H (w c^_mj)`, `w(k) = (1 + s |k|^2)^(-l/2)`, `F = fft2c`, `|k|` in cycles per
//! field of view over the matrix size. An item's unknowns are `(rho, c^)`: `S` planes, then
//! `S x C`. BART's `src/noir` has the same weights and unitary transforms.

use super::super::ops::NonlinOp;
use super::super::space::{Coils, Grid, Lead, num};
use super::Ops;
use crate::core::error::Result;

const ONE: Lead = Lead {
    items: 1,
    frames: 1,
};

/// The planes of one call: `sets` map sets of `coils` coils on `(h, w)`.
#[derive(Clone, Copy)]
pub struct Planes {
    pub items: usize,
    pub sets: usize,
    pub coils: usize,
    pub h: usize,
    pub w: usize,
}

impl Planes {
    pub fn hw(&self) -> usize {
        self.h * self.w
    }

    pub fn coils_of(&self, sets: usize, coils: usize) -> Coils {
        Coils {
            grid: Grid {
                items: self.items,
                frames: 1,
                h: self.h,
                w: self.w,
            },
            sets,
            coils,
            maps: Lead {
                items: self.items,
                frames: 1,
            },
        }
    }

    pub fn image(&self) -> usize {
        self.sets * self.hw()
    }

    pub fn maps(&self) -> usize {
        self.sets * self.coils * self.hw()
    }

    /// The Sobolev weights, centred.
    pub fn sobolev(&self, s: f64, l: f64) -> Vec<f32> {
        let k = |i: usize, n: usize| (i as f64 - (n / 2) as f64) / n as f64;
        (0..self.hw())
            .map(|e| {
                let k2 = k(e / self.w, self.h).powi(2) + k(e % self.w, self.w).powi(2);
                (1.0 + s * k2).powf(-l / 2.0) as f32
            })
            .collect()
    }
}

pub struct Nlinv<S: Ops> {
    pub p: Planes,
    mask: S::Weights,
    lead: Lead,
    sobolev: S::Weights,
    /// The point of the linearisation: `rho`, the coil images and `conj(rho)`.
    rho: S::Vector,
    conj: S::Vector,
    pub c: S::Vector,
    /// Coil images of a step, `S x C` planes.
    dc: S::Vector,
    plane: S::Vector,
    img: S::Vector,
    coil: S::Vector,
    more: S::Vector,
    tmp: S::Vector,
    wide: S::Vector,
}

impl<S: Ops> Nlinv<S> {
    pub fn new(s: &S, p: Planes, (mask, lead): (S::Weights, Lead), w: &[f32]) -> Result<Self> {
        Ok(Nlinv {
            sobolev: s.weights(w)?,
            rho: s.vector(p.image())?,
            conj: s.vector(p.image())?,
            c: s.vector(p.maps())?,
            dc: s.vector(p.maps())?,
            plane: s.vector(p.hw())?,
            img: s.vector(p.image())?,
            coil: s.vector(p.coils * p.hw())?,
            more: s.vector(p.coils * p.hw())?,
            tmp: s.vector(p.coils * p.hw())?,
            wide: s.vector(p.maps())?,
            p,
            mask,
            lead,
        })
    }

    fn plane(&self) -> (usize, usize) {
        (self.p.h, self.p.w)
    }

    /// The coil images `F^H (w c^)` of `u` into `dc`.
    pub fn coil_images(&mut self, s: &S, u: &S::Vector) -> Result<()> {
        let (p, plane) = (self.p, self.plane());
        s.part((u, p.image()), (&mut self.dc, 0), p.maps())?;
        s.weigh(
            &p.coils_of(1, p.sets * p.coils),
            (&self.sobolev, ONE),
            &mut self.dc,
        )?;
        s.fft2c(plane, true, &mut self.dc, &mut self.wide)
    }

    /// The coil images of map set `m` of the last [`Nlinv::coil_images`] into `out`.
    pub fn set_maps(&self, s: &S, m: usize, out: &mut S::Vector) -> Result<()> {
        let n = self.p.coils * self.p.hw();
        s.part((&self.dc, m * n), (out, 0), n)
    }

    /// `M F` of `self.coil` into `y`.
    fn measure(&mut self, s: &S, y: &mut S::Vector) -> Result<()> {
        let plane = self.plane();
        s.copy(&self.coil, y)?;
        s.fft2c(plane, false, y, &mut self.tmp)?;
        let c = self.p.coils_of(1, self.p.coils);
        s.weigh(&c, (&self.mask, self.lead), y)
    }
}

impl<S: Ops> NonlinOp<S> for Nlinv<S> {
    fn unknowns_len(&self) -> usize {
        self.p.image() + self.p.maps()
    }

    fn data_len(&self) -> usize {
        self.p.coils * self.p.hw()
    }

    fn apply(&mut self, s: &S, x: &S::Vector, y: &mut S::Vector) -> Result<()> {
        let p = self.p;
        self.coil_images(s, x)?;
        s.part((x, 0), (&mut self.img, 0), p.image())?;
        s.expand(
            &p.coils_of(p.sets, p.coils),
            &self.dc,
            &self.img,
            &mut self.coil,
        )?;
        self.measure(s, y)
    }

    fn linearise(&mut self, s: &S, x: &S::Vector) -> Result<()> {
        let p = self.p;
        self.coil_images(s, x)?;
        s.copy(&self.dc, &mut self.c)?;
        s.part((x, 0), (&mut self.rho, 0), p.image())?;
        s.turn(true, &self.rho, &mut self.conj)
    }

    fn jvp(&mut self, s: &S, d: &S::Vector, y: &mut S::Vector) -> Result<()> {
        let p = self.p;
        let c = p.coils_of(p.sets, p.coils);
        self.coil_images(s, d)?;
        s.expand(&c, &self.dc, &self.rho, &mut self.more)?;
        s.part((d, 0), (&mut self.img, 0), p.image())?;
        s.expand(&c, &self.c, &self.img, &mut self.coil)?;
        s.axpby(num(1.0), &self.more, num(1.0), &mut self.coil)?;
        self.measure(s, y)
    }

    fn vjp(&mut self, s: &S, r: &S::Vector, x: &mut S::Vector) -> Result<()> {
        let (p, plane, hw) = (self.p, self.plane(), self.p.hw());
        let one = p.coils_of(1, p.coils);
        s.copy(r, &mut self.coil)?;
        s.weigh(&one, (&self.mask, self.lead), &mut self.coil)?;
        s.fft2c(plane, true, &mut self.coil, &mut self.tmp)?;
        s.combine(
            &p.coils_of(p.sets, p.coils),
            &self.c,
            &self.coil,
            &mut self.img,
        )?;
        s.part((&self.img, 0), (x, 0), p.image())?;
        // conj(rho_m) z_j: the expansion of one image plane by the planes z.
        for m in 0..p.sets {
            s.part((&self.conj, m * hw), (&mut self.plane, 0), hw)?;
            s.expand(&one, &self.coil, &self.plane, &mut self.more)?;
            let at = m * p.coils * hw;
            s.part((&self.more, 0), (&mut self.dc, at), p.coils * hw)?;
        }
        s.fft2c(plane, false, &mut self.dc, &mut self.wide)?;
        s.weigh(
            &p.coils_of(1, p.sets * p.coils),
            (&self.sobolev, ONE),
            &mut self.dc,
        )?;
        s.part((&self.dc, 0), (x, p.image()), p.maps())
    }
}
