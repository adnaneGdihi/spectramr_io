//! `MRFSpiralTrajectorySimulation` (`data/transforms/spiral_trajectory_sim.py:101`): `input`
//! `(C, H, W, D)` becomes `|A^H D A x| s`, `A` the NUFFT of the parent spiral arm (`masks::traj`,
//! `max(H, W) / (2 n_interleaves)` turns) rotated by each window angle, `D` its Pipe-Menon DCF
//! (`dcf_iterations`), `s` the reciprocal of `|A^H D A 1|` at the image centre; `target` is a copy
//! of the original `input` when absent. The window angles are the owner's schedule, computed by
//! its `rotation_angles` in the shell (the `random` schedule's torch generator included).
//!
//! `A^H D A` is a Toeplitz convolution, as the owner's (`torchkbnufft.ToepNufft`):
//! `kernels::nufft::Toeplitz`, whose kernel is the weighted adjoint of the one NUFFT. Equivalence:
//! allclose, `native/README.md` row 31 states the tolerance and the measured differences. Inputs as
//! the owner's `.float()`: complex by `|z|`, float64 and integers in float32. No draws. The kernel
//! and scale are built once per image size and cached on the shell's core (the plan and DCF only
//! while it is built). Peak memory: the cached kernel `8 (2H)(2W)` bytes, the complex images
//! `8 D C H W` bytes twice, one `(2H, 2W)` grid and the DFT's scratch.

use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::math::permute::permute_threads;
use super::super::super::kernels::nufft::{Geometry, Plan, Toeplitz, pipe_dcf_into};
use super::super::super::masks::traj;
use super::super::super::sample::array::Array;
use super::super::super::sample::subject::{Entry, Subject};
use super::super::stage::{Stage, StageCtx};
use super::non_cartesian::magnitude;
use num_complex::Complex;
use std::sync::{Arc, Mutex};

const NAME: &str = "MRFSpiralTrajectorySimulation";
type C32 = Complex<f32>;

/// One image size's operator: the Toeplitz `A^H D A` and the flat-image scale.
pub struct SpiralWindow {
    size: (usize, usize),
    op: Toeplitz,
    scale: f32,
}

/// A shell's knobs and its one cached operator, shared by the stages built from it.
pub struct SpiralWindows {
    pub angles: Vec<f32>,
    pub n_interleaves: usize,
    pub dcf_iterations: usize,
    cache: Mutex<Option<Arc<SpiralWindow>>>,
}

impl SpiralWindows {
    pub fn new(angles: Vec<f32>, n_interleaves: usize, dcf_iterations: usize) -> Self {
        SpiralWindows {
            angles,
            n_interleaves,
            dcf_iterations,
            cache: Mutex::new(None),
        }
    }

    fn build(&self, h: usize, w: usize, t: usize) -> Result<SpiralWindow> {
        let n = h.max(w);
        let turns = n as f64 / (2.0 * self.n_interleaves as f64);
        let parent = traj::spiral(1, turns, 2 * n, false);
        let (mut k0, mut k1) = (Vec::new(), Vec::new());
        for &a in &self.angles {
            let (c, s) = (a.cos(), a.sin());
            k0.extend(
                parent
                    .kx
                    .iter()
                    .zip(&parent.ky)
                    .map(|(&x, &y)| c * x + -s * y),
            );
            k1.extend(
                parent
                    .kx
                    .iter()
                    .zip(&parent.ky)
                    .map(|(&x, &y)| s * x + c * y),
            );
        }
        let geo = Geometry::owner_default(h, w)?;
        let plan = Plan::new(geo, &k0, &k1, t)?;
        let mut dcf = vec![0f32; plan.samples()];
        pipe_dcf_into(&plan, &k0, &k1, self.dcf_iterations, &mut dcf)?;
        drop(plan);
        let mut win = SpiralWindow {
            size: (h, w),
            op: Toeplitz::new(geo, &k0, &k1, Some(&dcf), t)?,
            scale: 1.0,
        };
        let flat = win.normal(&vec![C32::new(1.0, 0.0); h * w], t)?;
        let centre = flat[(h / 2) * w + w / 2].norm();
        win.scale = 1.0 / centre.max(1e-12);
        Ok(win)
    }

    fn get(&self, h: usize, w: usize, t: usize) -> Result<Arc<SpiralWindow>> {
        let mut slot = self
            .cache
            .lock()
            .map_err(|_| Error::Runtime(format!("{NAME}: the operator cache is poisoned")))?;
        if let Some(a) = slot.as_ref().filter(|a| a.size == (h, w)) {
            return Ok(Arc::clone(a));
        }
        let a = Arc::new(self.build(h, w, t)?);
        *slot = Some(Arc::clone(&a));
        Ok(a)
    }
}

impl SpiralWindow {
    /// `A^H D A x` for every `(H, W)` item of `x`.
    fn normal(&self, x: &[C32], t: usize) -> Result<Vec<C32>> {
        let mut out = vec![C32::new(0.0, 0.0); x.len()];
        self.op.apply_into(x, &mut out, t)?;
        Ok(out)
    }
}

pub struct MrfSpiral {
    pub windows: Arc<SpiralWindows>,
}

impl Stage for MrfSpiral {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        let img = s.image("input")?;
        let [c, h, w, d] = img.shape();
        let original = (!s.contains("target")).then(|| img.clone());
        let x = magnitude(img.data())?;
        let t = ctx.threads;
        let win = self.windows.get(h, w, t)?;
        let mut batch = vec![0f32; x.len()];
        permute_threads(&x, &[c, h, w, d], &[3, 0, 1, 2], &mut batch, t)?;
        let batch: Vec<C32> = batch.into_iter().map(|v| C32::new(v, 0.0)).collect();
        let y = win.normal(&batch, t)?;
        let mag: Vec<f32> = y.iter().map(|z| (z * win.scale).norm()).collect();
        let mut out = vec![0f32; mag.len()];
        permute_threads(&mag, &[d, c, h, w], &[1, 2, 3, 0], &mut out, t)?;
        if let Some(o) = original {
            s.insert("target".into(), Entry::Image(o));
        }
        s.image_mut("input")?
            .replace_data(Array::owned(&[c, h, w, d], out)?)?;
        Ok(())
    }
}
