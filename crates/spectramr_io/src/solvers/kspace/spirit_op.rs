//! The operator of `spirit`, `(G - I) P` on coil k-space, and the fit of its kernels: `G` is a
//! pixelwise coil matrix between two DFTs. `pruno` applies its own such matrix through it.

use super::super::ops::Operator;
use super::super::space::{Coils, Grid, Lead, Space, num};
use super::calib::{Calib, Ops, Systems, upload};
use super::geometry::{block_about, centre as sampled_centre};
use crate::core::error::{Error, Result};
use std::ops::Range;

/// `A = (G - I) P` on coil k-space, `P` the weights of the free points when there are any.
pub struct Spirit<S: Space> {
    /// `sets` and `coils` are both the data's coils; the "maps" are `ghat - I`, one per item.
    c: Coils,
    kernels: S::Vector,
    /// `(ghat - I)^H (ghat - I)` per pixel, laid out as the kernels; for [`Spirit::gram`].
    square: Option<S::Vector>,
    free: Option<(S::Weights, Lead)>,
    held: S::Vector,
    tmp: S::Vector,
}

impl<S: Space> Spirit<S> {
    pub fn new(
        s: &S,
        data: Coils,
        kernels: S::Vector,
        free: Option<(S::Weights, Lead)>,
    ) -> Result<Self> {
        let c = kernel_coils(data);
        Ok(Spirit {
            square: None,
            held: s.vector(c.data())?,
            tmp: s.vector(c.data())?,
            c,
            kernels,
            free,
        })
    }

    /// With the matrix of [`Spirit::gram`], as large as the kernels.
    pub fn squared(mut self, s: &S) -> Result<Self> {
        let c = self.c;
        // Each source's kernels are one frame of coil data.
        let sources = Coils {
            grid: Grid {
                frames: c.coils,
                ..c.grid
            },
            ..c
        };
        let mut square = s.vector(sources.data())?;
        s.combine(&sources, &self.kernels, &self.kernels, &mut square)?;
        self.square = Some(square);
        Ok(self)
    }

    fn restrict(&self, s: &S, x: &mut S::Vector) -> Result<()> {
        match &self.free {
            Some((w, lead)) => s.weigh(&self.c, (w, *lead), x),
            None => Ok(()),
        }
    }

    /// `held = F^H x`, or `F^H P x`.
    fn load(&mut self, s: &S, x: &S::Vector, free: bool) -> Result<()> {
        s.copy(x, &mut self.held)?;
        if let (true, Some((w, lead))) = (free, &self.free) {
            s.weigh(&self.c, (w, *lead), &mut self.held)?;
        }
        let plane = (self.c.grid.h, self.c.grid.w);
        s.fft2c(plane, true, &mut self.held, &mut self.tmp)
    }

    /// `x = P F x`.
    fn store(&mut self, s: &S, x: &mut S::Vector) -> Result<()> {
        let plane = (self.c.grid.h, self.c.grid.w);
        s.fft2c(plane, false, x, &mut self.tmp)?;
        self.restrict(s, x)
    }

    /// `y = (G - I) x`, or of `P x`.
    pub(super) fn consistency(
        &mut self,
        s: &S,
        x: &S::Vector,
        free: bool,
        y: &mut S::Vector,
    ) -> Result<()> {
        self.load(s, x, free)?;
        s.expand(&self.c, &self.kernels, &self.held, y)?;
        s.fft2c((self.c.grid.h, self.c.grid.w), false, y, &mut self.tmp)
    }

    /// `out = P M x`, or `P M P x`, for kernels that are a normal matrix `M` itself (`pruno`);
    /// with `whole` the output is not restricted.
    pub(super) fn normal_matrix(
        &mut self,
        s: &S,
        x: &S::Vector,
        (free, whole): (bool, bool),
        out: &mut S::Vector,
    ) -> Result<()> {
        self.load(s, x, free)?;
        s.combine(&self.c, &self.kernels, &self.held, out)?;
        let plane = (self.c.grid.h, self.c.grid.w);
        s.fft2c(plane, false, out, &mut self.tmp)?;
        match whole {
            true => Ok(()),
            false => self.restrict(s, out),
        }
    }

    /// `out = P (G - I)^H (G - I) x`, or of `P x`: the transform between the two cancels.
    pub(super) fn gram(
        &mut self,
        s: &S,
        x: &S::Vector,
        free: bool,
        out: &mut S::Vector,
    ) -> Result<()> {
        self.load(s, x, free)?;
        let Some(square) = &self.square else {
            return Err(Error::Runtime("SPIRiT without its squared kernels".into()));
        };
        s.expand(&self.c, square, &self.held, out)?;
        self.store(s, out)
    }
}

impl<S: Space> Operator<S> for Spirit<S> {
    fn image_len(&self) -> usize {
        self.c.data()
    }

    fn data_len(&self) -> usize {
        self.c.data()
    }

    fn forward(&mut self, s: &S, x: &S::Vector, y: &mut S::Vector) -> Result<()> {
        self.consistency(s, x, true, y)
    }

    fn adjoint(&mut self, s: &S, y: &S::Vector, x: &mut S::Vector) -> Result<()> {
        s.copy(y, &mut self.held)?;
        let plane = (self.c.grid.h, self.c.grid.w);
        s.fft2c(plane, true, &mut self.held, &mut self.tmp)?;
        s.combine(&self.c, &self.kernels, &self.held, x)?;
        self.store(s, x)
    }

    fn normal(&mut self, s: &S, x: &S::Vector, out: &mut S::Vector) -> Result<()> {
        self.gram(s, x, true, out)
    }

    fn misfit(
        &mut self,
        s: &S,
        x: Option<&S::Vector>,
        y: &S::Vector,
        out: &S::Scalars,
    ) -> Result<()> {
        match x {
            Some(x) => {
                let mut r = s.vector(self.c.data())?;
                self.forward(s, x, &mut r)?;
                s.axpby(num(-1.0), y, num(1.0), &mut r)?;
                s.dot(&r, &r, out)
            }
            None => s.dot(y, y, out),
        }
    }

    fn bound(&mut self, _: &S, _: &S::Scalars) -> Result<bool> {
        Ok(false)
    }
}

/// The layout of the kernels and of their application: the data's coils as both map sets and coils.
fn kernel_coils(c: Coils) -> Coils {
    Coils {
        sets: c.coils,
        maps: Lead {
            items: c.grid.items,
            frames: 1,
        },
        ..c
    }
}

/// One kernel per coil over the whole window of all coils, but its own centre.
fn systems(c: &Calib) -> Systems {
    let mut sys = Systems::new(1);
    let u = c.unknowns() as u32;
    for coil in 0..c.coils {
        let own = c.column(c.centre(), coil);
        sys.push((0..u).filter(|&k| k != own), std::iter::once(own));
    }
    sys
}

/// Where a tap's weight lies in the plane whose inverse DFT is its share of `ghat`: at minus the
/// tap's offset from the centre `(h/2, w/2)`.
fn positions(c: &Calib) -> Vec<u32> {
    let ((h, w), (wh, ww)) = (c.plane, c.window);
    (0..wh * ww)
        .map(|t| {
            let i = (h / 2 + h + wh / 2 - t / ww) % h;
            let j = (w / 2 + w + ww / 2 - t % ww) % w;
            (i * w + j) as u32
        })
        .collect()
}

/// The calibration of every mask's block, refused where its windows number under `need`.
pub(super) fn calibrations(
    name: &str,
    coils: Coils,
    (geometry, masks): (&[f32], usize),
    window: (usize, usize),
    need: impl Fn(&Calib) -> usize,
) -> Result<Vec<Calib>> {
    let centres = vec![(coils.grid.h / 2, coils.grid.w / 2); masks];
    calibrations_about(name, coils, (geometry, &centres), window, need)
}

/// [`calibrations`] with the block of every mask around its own sample of `centres`.
pub(super) fn calibrations_about(
    name: &str,
    coils: Coils,
    (geometry, centres): (&[f32], &[(usize, usize)]),
    window: (usize, usize),
    need: impl Fn(&Calib) -> usize,
) -> Result<Vec<Calib>> {
    let plane = (coils.grid.h, coils.grid.w);
    let each = geometry.chunks(plane.0 * plane.1).zip(centres);
    each.map(|(mask, &(ci, cj))| {
        if mask[ci * plane.1 + cj] == 0.0 {
            sampled_centre(name, mask, plane)?;
        }
        let block = block_about(mask, plane, window, (ci, cj));
        let calib = Calib {
            coils: coils.coils,
            plane,
            window,
            block,
        };
        let need = need(&calib);
        if block.height < window.0 || block.width < window.1 || calib.equations() < need {
            return Err(Error::Value(format!(
                "{name}: the fully sampled centre block is {} x {} and holds {} windows of {} x \
                 {}; {need} unknowns need as many",
                block.height,
                block.width,
                calib.equations(),
                window.0,
                window.1
            )));
        }
        Ok(calib)
    })
    .collect()
}

/// `ghat - I` of every item, `(source, target, h, w)`, fitted on the block of its mask.
pub fn kernels<S: Ops>(
    name: &str,
    s: &S,
    coils: Coils,
    y: &S::Vector,
    (geometry, masks): (&[f32], usize),
    window: (usize, usize),
    lam: f64,
) -> Result<S::Vector> {
    let (h, w) = (coils.grid.h, coils.grid.w);
    let (hw, items) = (h * w, coils.grid.items);
    let mut fit = None;
    let per_item = coils.coils * coils.coils * hw;
    let mut out = s.vector(per_item)?;
    // All coils over the window but the target's own centre.
    let need = |c: &Calib| c.unknowns() - 1;
    let calibs = calibrations(name, coils, (geometry, masks), window, need)?;
    // Every mask has systems of one size; only the windows of its block differ.
    for (m, calib) in calibs.iter().enumerate() {
        let range: Range<usize> = if masks == 1 { 0..items } else { m..m + 1 };
        let (sys, u) = (systems(calib), calib.unknowns());
        if fit.is_none() {
            fit = Some((
                upload(s, &sys)?,
                s.wide(u * u)?,
                s.solve_scratch(std::slice::from_ref(&sys))?,
                s.vector(sys.weights())?,
                s.indices(&positions(calib))?,
                s.gram_scratch(&calibs)?,
            ));
        }
        let Some((ids, gram, scratch, weights, at, windows)) = fit.as_mut() else {
            continue;
        };
        s.calib_gram(calib, range.clone(), y, windows, gram)?;
        s.ridge_solve((&sys, ids), (u, lam), range.clone(), gram, scratch, weights)?;
        let centre = h / 2 * w + w / 2;
        s.scatter(
            (&sys, ids),
            (coils.coils, hw, centre),
            at,
            range,
            weights,
            &mut out,
        )?;
    }
    // ifft2c is orthonormal and the transfer function carries no 1 / sqrt(hw).
    let mut tmp = s.vector(per_item)?;
    s.fft2c((h, w), true, &mut out, &mut tmp)?;
    s.scale(num((hw as f64).sqrt()), &mut out)?;
    Ok(out)
}
