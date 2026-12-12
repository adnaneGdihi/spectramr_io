//! The arithmetic of `MetaLearningDataset._fetch_and_process_batch`
//! (`data/datasets/meta_learning_dataset.py:156`) as a stage in slot `acquire`: the task's
//! acceleration `R` becomes the ladder rung `int(clamp((R - 1) / 63, 0, 1) * 999)`, the rung a
//! sampling fraction `1 / max(1, 1 + 63 t / 999)`, and `task_input` is `|ifft2c(mask * fft2c(x))|`
//! for the `LinearKSpaceAccelerator` mask (`masks::points::linear`, centre fraction 0.0325).
//! The owner's permutation is `torch.randperm` under seed 99999 (`rng::torch_perm`), reproduced
//! bitwise, so the mask is the owner's. `x` is the first present of `hr`, `target`, `kspace`;
//! `task_target` is a copy of it. Without an acceleration `task_input` is a copy, as the owner's.
//!
//! The owner masks the last two axes of a `(C, H, W)` tensor; a plane image is `(C, H, W, D)`, so
//! the mask is on `H` and `W` (the owner's `(W, D)` of a 4-D image is a defect fixed on `dev`).
//! Parity is pinned for `D = 1` and an odd `C`: the owner's `fft2c` reads an even channel count as
//! re/im pairs, which the plane does not. Only float32 and float64 images are served; complex or
//! integer ones are refused by name. Peak memory: one complex copy of `x` and the two outputs.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::fft::{Dir, FftReal, fft2c};
use super::super::super::kernels::math::Real;
use super::super::super::kernels::math::elementwise::magnitude_threads;
use super::super::super::masks::family_draw::free_count;
use super::super::super::masks::points::linear;
use super::super::super::rng::torch_perm::torch_randperm;
use super::super::super::sample::array::{Array, PlaneElem};
use super::super::super::sample::pyrepr;
use super::super::super::sample::subject::{Entry, Subject};
use super::super::super::sample::{Domain, Image, Kind};
use super::super::stage::{Stage, StageCtx};
use num_complex::Complex;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// The sources the owner reads, in its priority order.
pub const SOURCE_KEYS: [&str; 3] = ["hr", "target", "kspace"];
pub const INPUT_KEY: &str = "task_input";
pub const TARGET_KEY: &str = "task_target";
/// `MASK_LADDER_STEPS`, the accelerator's `max_acceleration` and `center_fraction`, and the
/// permutation seed of `LinearKSpaceAccelerator` (0 + 99999).
pub const LADDER_STEPS: u32 = 1000;
pub const MAX_ACCELERATION: f64 = 64.0;
pub const CENTER_FRACTION: f64 = 0.0325;
pub const PERM_SEED: u32 = 99_999;

/// `_get_timestep_for_acceleration`.
pub fn timestep(acceleration: f64) -> u32 {
    let ratio = ((acceleration - 1.0) / (MAX_ACCELERATION - 1.0)).clamp(0.0, 1.0);
    (ratio * f64::from(LADDER_STEPS - 1)) as u32
}

/// `_target_sampling_fraction`: `1 / max(1, base + t / (T - 1) * span)`.
pub fn fraction(step: u32) -> f64 {
    let ratio = f64::from(step) / f64::from(LADDER_STEPS - 1);
    let factor = 1.0 + ratio * (MAX_ACCELERATION - 1.0).max(0.0);
    1.0 / factor.max(1.0)
}

type PermCache = HashMap<(usize, usize), Arc<Vec<i64>>>;

pub struct MetaTaskUndersample {
    acceleration: Option<f64>,
    /// `randperm` of the bins the centre patch leaves free, per plane shape (fixed seed).
    perms: Mutex<PermCache>,
}

impl MetaTaskUndersample {
    pub fn new(acceleration: Option<f64>) -> Result<Self> {
        if acceleration.is_some_and(|a| !a.is_finite()) {
            return Err(Error::Value(format!(
                "MetaTaskUndersample acceleration must be finite, got {acceleration:?}"
            )));
        }
        Ok(Self {
            acceleration,
            perms: Mutex::new(HashMap::new()),
        })
    }

    fn perm(&self, h: usize, w: usize) -> Result<Arc<Vec<i64>>> {
        let mut perms = self.perms.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(p) = perms.get(&(h, w)) {
            return Ok(p.clone());
        }
        let p = Arc::new(torch_randperm(
            PERM_SEED,
            free_count(h, w, CENTER_FRACTION)?,
        )?);
        perms.insert((h, w), p.clone());
        Ok(p)
    }

    fn mask(&self, h: usize, w: usize, acceleration: f64) -> Result<Vec<u8>> {
        let mut m = vec![0u8; h * w];
        let f = fraction(timestep(acceleration));
        linear(h, w, CENTER_FRACTION, f, &self.perm(h, w)?, &mut m)?;
        Ok(m)
    }

    /// The task's k-space mask over `(H, W)`, or None without an acceleration (the device
    /// description's reading).
    pub fn task_mask(&self, h: usize, w: usize) -> Result<Option<Vec<u8>>> {
        self.acceleration.map(|r| self.mask(h, w, r)).transpose()
    }

    fn run<T: Real + FftReal + PlaneElem>(
        &self,
        x: &Array<'_>,
        t: usize,
    ) -> Result<(Array<'static>, Array<'static>)> {
        let (src, sh) = (x.view::<T>()?, x.shape());
        let target = Array::owned(sh, src.to_vec())?;
        let Some(r) = self.acceleration else {
            return Ok((Array::owned(sh, src.to_vec())?, target));
        };
        let (h, w, d) = (sh[1], sh[2], sh[3]);
        let mask = self.mask(h, w, r)?;
        let mut k: Vec<Complex<T>> = src.iter().map(|&v| Complex::new(v, T::ZERO)).collect();
        fft2c(&mut k, (h, w, d), Dir::Forward, t)?;
        for (i, z) in k.iter_mut().enumerate() {
            if mask[i / d % (h * w)] == 0 {
                *z = Complex::new(T::ZERO, T::ZERO);
            }
        }
        fft2c(&mut k, (h, w, d), Dir::Inverse, t)?;
        let mut mag = vec![T::ZERO; k.len()];
        magnitude_threads(&k, &mut mag, t)?;
        let mut mag = Array::owned(sh, mag)?;
        mag.canonical_nan();
        Ok((mag, target))
    }
}

impl Stage for MetaTaskUndersample {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        for key in [INPUT_KEY, TARGET_KEY] {
            if s.contains(key) {
                return Err(Error::Key(format!(
                    "MetaTaskUndersample: the subject already holds '{key}'"
                )));
            }
        }
        let Some(key) = SOURCE_KEYS.iter().find(|k| s.contains(k)) else {
            let keys: Vec<String> = s.sorted_keys().into_iter().map(str::to_string).collect();
            return Err(Error::Key(format!(
                "MetaTaskUndersample: the subject has none of {} (keys: {})",
                pyrepr::list(&SOURCE_KEYS),
                pyrepr::list(&keys)
            )));
        };
        let img = s.image(key)?;
        let (x, affine) = (img.data(), *img.affine());
        if x.shape()[1] == 0 || x.shape()[2] == 0 {
            return Err(Error::Value(format!(
                "MetaTaskUndersample needs a non-empty (H, W) plane, got {:?}",
                x.shape()
            )));
        }
        let (input, target) = match x.dtype() {
            DType::F32 => self.run::<f32>(x, ctx.threads)?,
            DType::F64 => self.run::<f64>(x, ctx.threads)?,
            d => {
                return Err(Error::Type(format!(
                    "MetaTaskUndersample on the plane reads a float32 or float64 image, not {}",
                    d.name()
                )));
            }
        };
        for (name, data) in [(INPUT_KEY, input), (TARGET_KEY, target)] {
            let image = Image::held(data, affine, Kind::Scalar, Domain::Image)?;
            s.insert(name.to_string(), Entry::Image(image));
        }
        Ok(())
    }
}
