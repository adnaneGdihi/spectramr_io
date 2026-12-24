//! `NufftAdjointRecon`: the density-compensated adjoint NUFFT of a source's non-Cartesian
//! k-space, per coil, as a head stage: the one adjoint stage of the plane's non-Cartesian
//! sources. It is `IsmrmrdKspaceDataset._nufft_recon` (`data/datasets/ismrmrd_dataset.py`) and
//! `BartKspaceDataset._noncartesian_recon` up to the RSS, which is the coil stage's
//! (`CoilCombineTransform` at its head mount, `rss_image`), mounted after this one. Its options and
//! build are `nufft_recon_spec`.
//!
//! Reads `kspace_key` and the coordinates as `nufft_recon_input` states (`kspace_layout`,
//! `trajectory`, `trajectory_key`, and `trajectory_scale` or the source's `axes_key`). The geometry is explicit: grid
//! `grid_factor * [H, W]` and a Kaiser-Bessel window of `kernel_width` cells and `kbwidth`.
//! Density compensation: `none`; `radial`, the owners' `RadialDCF(A, S)`
//! (`masks::traj::ramp_dcf`); `iterative`, Pipe-Menon on that grid (`kernels::nufft::
//! pipe_dcf_into`, `dcf_iterations` rounds, weights unnormalised). The ISMRMRD owner's
//! `IterativeDCF` is a dense pairwise iteration that cannot run on real spiral items; replacing it
//! is an owner-approved value change (2026-12-09). The adjoint (`kernels::nufft::adjoint_into`,
//! the weights applied per sample) lands as complex64 `(C, H, W, 1)` on each of `keys`, each its
//! own copy (the owner's `target` is a `clone`). The image size is `im_size`, or the `[H, W]` a
//! source hands over in metadata `size_key`, removed once read so it never reaches the item.
//!
//! Precision: the NUFFT is float32 only, so a plan holding float64 (`precision: double`) is
//! refused at build, naming the stage, rather than narrowed, as is `precision: half` (float16
//! channels); float64 k-space reaching `apply` is refused the same way. A scaled coordinate past +-pi is refused by the NUFFT plan, where
//! `torchkbnufft` wraps it. Bytes do not depend on the thread count (Pipe-Menon is serial).
//! Peak memory: the complex samples `8 C A S`, the coordinates `8 A S`, the NUFFT plan and grid
//! (and Pipe-Menon's, `kernels::nufft`), and the outputs `8 C H W` per key.

use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::nufft::{Geometry, Plan, Window, adjoint_into, pipe_dcf_into};
use super::super::super::masks::traj::{Trajectory, ramp_dcf};
use super::super::super::sample::subject::Entry;
use super::super::super::sample::{Array, Domain, Image, Kind, Subject};
use super::super::stage::{Stage, StageCtx};
use super::nufft_recon_input::{Coords, budget, from_array, golden_angle, samples};
pub use super::nufft_recon_input::{Layout, NAME, Scaling, Source};
pub use super::nufft_recon_spec::refuse_double;
pub(crate) use super::nufft_recon_spec::size_of;
use num_complex::Complex;

type C32 = Complex<f32>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dcf {
    None,
    Iterative,
    Radial,
}

impl Dcf {
    pub fn parse(s: &str) -> Result<Dcf> {
        match s {
            "none" => Ok(Dcf::None),
            "iterative" => Ok(Dcf::Iterative),
            "radial" => Ok(Dcf::Radial),
            _ => Err(Error::Value(format!(
                "{NAME} density_compensation {s:?}: one of 'none', 'iterative', 'radial'"
            ))),
        }
    }
}

/// Where the image size comes from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Size {
    Fixed(usize, usize),
    Handed(String),
}

pub struct NufftRecon {
    pub kspace_key: String,
    pub layout: Layout,
    pub coordinates: Source,
    pub keys: Vec<String>,
    pub size: Size,
    pub dcf: Dcf,
    pub scaling: Scaling,
    pub iterations: usize,
    pub grid_factor: usize,
    pub window: Window,
}

impl NufftRecon {
    fn size(&self, s: &mut Subject<'_>) -> Result<(usize, usize)> {
        match &self.size {
            Size::Fixed(h, w) => Ok((*h, *w)),
            Size::Handed(key) => match s.remove(key)? {
                Entry::Meta(m) => size_of(&m).ok_or_else(|| {
                    Error::Value(format!("{NAME}: {key} holds no [H, W] image size: {m:?}"))
                }),
                _ => Err(Error::Value(format!("{NAME}: {key} is not metadata"))),
            },
        }
    }

    /// The geometry of an `(h, w)` image: grid `grid_factor` times it, the stage's window.
    pub fn geometry(&self, (h, w): (usize, usize)) -> Result<Geometry> {
        let g = |n: usize| {
            n.checked_mul(self.grid_factor)
                .ok_or_else(|| Error::Value(format!("{NAME}: image side {n} overflows the grid")))
        };
        Geometry::new((h, w), (g(h)?, g(w)?), self.window)
    }

    fn coordinates(&self, s: &mut Subject<'_>, shape: (usize, usize)) -> Result<Coords> {
        let axes = self.scaling.take(s)?;
        match &self.coordinates {
            Source::GoldenAngle => golden_angle(shape, axes.1[0]),
            Source::Key(key) => {
                let traj = s
                    .array(key)
                    .ok_or_else(|| Error::Key(format!("{NAME}: no trajectory array {key:?}")))?;
                from_array(traj.0, shape.0 * shape.1, axes)
            }
        }
    }

    pub(crate) fn weights(
        &self,
        plan: &Plan,
        (k0, k1): (&[f32], &[f32]),
        (a, s): (usize, usize),
    ) -> Result<Option<Vec<f32>>> {
        match self.dcf {
            Dcf::None => Ok(None),
            Dcf::Iterative => {
                let mut w = vec![0.0f32; k0.len()];
                pipe_dcf_into(plan, k0, k1, self.iterations, &mut w)?;
                Ok(Some(w))
            }
            Dcf::Radial => {
                if a < 1 {
                    return Err(Error::Value(format!("num_spokes must be >= 1, got {a}")));
                }
                if s < 2 {
                    return Err(Error::Value(format!(
                        "samples_per_spoke must be >= 2, got {s}"
                    )));
                }
                let traj = Trajectory {
                    kx: k0.to_vec(),
                    ky: k1.to_vec(),
                };
                Ok(Some(ramp_dcf(&traj, a)))
            }
        }
    }
}

impl Stage for NufftRecon {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        let size = self.size(s)?;
        let (z, coils, shape) = samples(s.image(&self.kspace_key)?.data(), self.layout)?;
        budget(coils, size, self.keys.len(), self.grid_factor)?;
        let (k0, k1) = self.coordinates(s, shape)?;
        let t = ctx.threads.max(1);
        let plan = Plan::new(self.geometry(size)?, &k0, &k1, t)?;
        let w = self.weights(&plan, (&k0, &k1), shape)?;
        let mut img = vec![C32::new(0.0, 0.0); coils * size.0 * size.1];
        adjoint_into(&plan, &z, w.as_deref(), &mut img, t)?;
        drop(z);
        let out_shape = [coils, size.0, size.1, 1];
        for key in &self.keys {
            let out = Array::owned(&out_shape, img.clone())?;
            let image = Image::new(out, None, Kind::Scalar, Domain::Image)?;
            s.insert(key.clone(), Entry::Image(image));
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "tests_nufft_recon.rs"]
mod tests;
