//! `NonCartesianSimulationTransform` (`data/transforms/non_cartesian.py:41`): `input` `(C, H, W, D)`
//! becomes the magnitude of the density-compensated adjoint NUFFT of its forward NUFFT on a
//! radial, golden-angle radial, spiral or EPI trajectory (`masks::traj`, its analytic DCF), with
//! optional complex Gaussian noise on the samples; `measured_kspace` `(D, C, M)` complex64,
//! `trajectory` `(2, M)` and `dcf` `(M,)` are stored, and `target` is a copy of the original
//! `input` when absent. The NUFFT is `kernels::nufft` with the owner's `torchkbnufft` defaults.
//!
//! Equivalence: allclose; `native/README.md` row 30 states the tolerance and the measured error
//! against the owner and against the exact non-uniform DFT. The trajectory and DCF agree with the
//! owner's to float32 ulps (libm against SLEEF `sin`/`cos`, a float64 DCF sum). Inputs as the
//! owner's `.float()`: complex by `|z|`, float64 and integers computed in float32. Noise: the
//! owner adds `randn_like * s + 1j randn_like * s` from torch's global generator (std `s` per
//! component); here two float32 normal fields of the sample's stream (`StageCtx::stream`), equal in
//! distribution only, drawn only when `enable_noise` and `noise_level > 0`; `given` injects the
//! owner's noise. The trajectory, DCF and taps are built once per image size and cached.
//! Peak memory: the cached plan (`kernels::nufft::Plan::bytes`), the complex images and samples
//! `8 (D C H W + D C M)` bytes, the NUFFT grid `8 (2H)(2W)` and its scratch, the magnitude.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::math::permute::permute_threads;
use super::super::super::kernels::nufft::{Geometry, Plan, adjoint_into, forward_into};
use super::super::super::masks::traj::{self, Trajectory};
use super::super::super::sample::array::Array;
use super::super::super::sample::subject::{Entry, Subject};
use super::super::promote::{Work, working};
use super::super::stage::{Stage, StageCtx};
use num_complex::Complex;
use std::sync::{Arc, Mutex};

pub const NAME: &str = "NonCartesianSimulationTransform";
type C32 = Complex<f32>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pattern {
    Radial,
    GoldenAngle,
    Spiral,
    Epi,
}

/// One image size's trajectory, DCF and NUFFT taps.
pub struct Acquisition {
    size: (usize, usize),
    pub k: Trajectory,
    pub dcf: Vec<f32>,
    pub plan: Plan,
}

impl Acquisition {
    /// `get_trajectory(pattern, (h, w), **_density_kwargs)` at `acceleration`.
    pub fn new(
        pattern: Pattern,
        acceleration: f64,
        h: usize,
        w: usize,
        threads: usize,
    ) -> Result<Self> {
        if acceleration == 0.0 || !acceleration.is_finite() {
            return Err(Error::Value(format!(
                "{NAME}: acceleration must be a finite non-zero number, got {acceleration}"
            )));
        }
        let n = h.max(w);
        // Python's int() of the owner's float quotients.
        let trunc = |x: f64| x.trunc() as i64;
        let (k, dcf) = match pattern {
            Pattern::Radial | Pattern::GoldenAngle => {
                let spokes = usize::try_from(trunc(n as f64 / acceleration)).unwrap_or(0);
                if spokes == 0 {
                    return Err(Error::Value(format!(
                        "{NAME}: acceleration {acceleration} leaves no radial spokes on a {h}x{w} grid"
                    )));
                }
                let golden = pattern == Pattern::GoldenAngle;
                (
                    traj::radial(n, spokes, golden),
                    traj::radial_dcf(n, spokes)?,
                )
            }
            Pattern::Spiral => {
                let arms = trunc(48.0 / acceleration).max(1) as usize;
                let per_arm = 2 * n;
                (
                    traj::spiral(arms, 4.0, per_arm, false),
                    traj::spiral_dcf(arms, per_arm),
                )
            }
            Pattern::Epi => {
                let r = trunc(acceleration).max(1) as usize;
                let k = traj::epi(h, w, r);
                let ones = vec![1.0; k.kx.len()];
                (k, ones)
            }
        };
        if k.kx.is_empty() {
            return Err(Error::Value(format!(
                "{NAME}: acceleration {acceleration} leaves no {} samples on a {h}x{w} grid",
                pattern.name()
            )));
        }
        let plan = Plan::new(Geometry::owner_default(h, w)?, &k.kx, &k.ky, threads)?;
        Ok(Acquisition {
            size: (h, w),
            k,
            dcf,
            plan,
        })
    }
}

/// A shell's trajectory knobs and its one cached acquisition (the owner's per-instance cache,
/// keyed by image size), shared by the stages built from that shell.
pub struct Acquisitions {
    pub pattern: Pattern,
    pub acceleration: f64,
    cache: Mutex<Option<Arc<Acquisition>>>,
}

impl Acquisitions {
    pub fn new(pattern: Pattern, acceleration: f64) -> Self {
        Acquisitions {
            pattern,
            acceleration,
            cache: Mutex::new(None),
        }
    }

    pub fn get(&self, h: usize, w: usize, threads: usize) -> Result<Arc<Acquisition>> {
        let mut slot = self
            .cache
            .lock()
            .map_err(|_| Error::Runtime(format!("{NAME}: the trajectory cache is poisoned")))?;
        if let Some(a) = slot.as_ref().filter(|a| a.size == (h, w)) {
            return Ok(Arc::clone(a));
        }
        let a = Arc::new(Acquisition::new(
            self.pattern,
            self.acceleration,
            h,
            w,
            threads,
        )?);
        *slot = Some(Arc::clone(&a));
        Ok(a)
    }
}

impl Pattern {
    /// The owner's names; anything else raises the owner's `_density_kwargs` error.
    pub fn parse(name: &str) -> Result<Self> {
        Ok(match name {
            "radial" => Pattern::Radial,
            "golden_angle" => Pattern::GoldenAngle,
            "spiral" => Pattern::Spiral,
            "epi" => Pattern::Epi,
            _ => {
                return Err(Error::Value(format!(
                    "Unknown pattern: {name}. Expected one of ('radial', 'golden_angle', \
                     'spiral', 'epi')."
                )));
            }
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Pattern::Radial => "radial",
            Pattern::GoldenAngle => "golden_angle",
            Pattern::Spiral => "spiral",
            Pattern::Epi => "epi",
        }
    }
}

pub struct NonCartesian {
    pub acquisitions: Arc<Acquisitions>,
    pub im_size: Option<(i64, i64)>,
    pub enable_noise: bool,
    pub noise_level: f64,
    /// The owner's noise (parity): real and imaginary parts, `(D, C, M)` each.
    pub given: Option<(Vec<f32>, Vec<f32>)>,
}

/// `input`'s values as the owner's `.float()` (complex by `|z|`).
pub fn magnitude(a: &Array<'_>) -> Result<Vec<f32>> {
    Ok(match a.dtype() {
        DType::C64 => a.view::<C32>()?.iter().map(|z| z.re.hypot(z.im)).collect(),
        DType::C128 => (a.view::<Complex<f64>>()?.iter())
            .map(|z| z.re.hypot(z.im) as f32)
            .collect(),
        dt => match working(dt, a.bytes(), false)? {
            Work::F32(v) => v.into_owned(),
            Work::F64(v) => v.iter().map(|&x| x as f32).collect(),
        },
    })
}

impl NonCartesian {
    /// The noise of `n` samples: the owner's, or two normal fields scaled by `noise_level`.
    fn noise(&self, n: usize, ctx: &mut StageCtx) -> Result<Option<(Vec<f32>, Vec<f32>)>> {
        if !(self.enable_noise && self.noise_level > 0.0) {
            return Ok(None);
        }
        if let Some((re, im)) = &self.given {
            if re.len() != n || im.len() != n {
                return Err(Error::Value(format!(
                    "{NAME}: given noise of {} + {} values, want {n} each",
                    re.len(),
                    im.len()
                )));
            }
            return Ok(Some((re.clone(), im.clone())));
        }
        let st = ctx.stream(NAME)?;
        let (mut re, mut im) = (vec![0f32; n], vec![0f32; n]);
        st.fill_normal_f32(0, &mut re)?;
        st.fill_normal_f32(n as u64, &mut im)?;
        let s = self.noise_level as f32;
        re.iter_mut().chain(im.iter_mut()).for_each(|v| *v *= s);
        Ok(Some((re, im)))
    }
}

impl Stage for NonCartesian {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        if !s.contains("input") {
            return Ok(());
        }
        let img = s.image("input")?;
        let [c, h, w, d] = img.shape();
        if let Some((a, b)) = self.im_size
            && (a, b) != (h as i64, w as i64)
        {
            return Err(Error::Value(format!(
                "{NAME} im_size=({a}, {b}) does not match the image grid ({h}, {w}); the \
                 trajectory follows the image, so the knob would be ignored."
            )));
        }
        let original = (!s.contains("target")).then(|| img.clone());
        let x = magnitude(img.data())?;
        let acq = self.acquisitions.get(h, w, ctx.threads)?;
        let (t, m, hw) = (ctx.threads, acq.plan.samples(), h * w);
        let mut batch = vec![0f32; x.len()];
        permute_threads(&x, &[c, h, w, d], &[3, 0, 1, 2], &mut batch, t)?;
        let batch: Vec<C32> = batch.into_iter().map(|v| C32::new(v, 0.0)).collect();
        let mut k = vec![C32::new(0.0, 0.0); d * c * m];
        forward_into(&acq.plan, &batch, &mut k, t)?;
        if let Some((re, im)) = self.noise(k.len(), ctx)? {
            for ((v, a), b) in k.iter_mut().zip(re).zip(im) {
                *v += C32::new(a, b);
            }
        }
        let mut back = vec![C32::new(0.0, 0.0); d * c * hw];
        adjoint_into(&acq.plan, &k, Some(&acq.dcf), &mut back, t)?;
        let mag: Vec<f32> = back.iter().map(|z| z.re.hypot(z.im)).collect();
        let mut out = vec![0f32; mag.len()];
        permute_threads(&mag, &[d, c, h, w], &[1, 2, 3, 0], &mut out, t)?;
        if let Some(o) = original {
            s.insert("target".into(), Entry::Image(o));
        }
        s.image_mut("input")?
            .replace_data(Array::owned(&[c, h, w, d], out)?)?;
        let mut kk = acq.k.kx.clone();
        kk.extend_from_slice(&acq.k.ky);
        s.insert_array("measured_kspace", Array::owned(&[d, c, m], k)?, false);
        s.insert_array("trajectory", Array::owned(&[2, m], kk)?, false);
        s.insert_array("dcf", Array::owned(&[m], acq.dcf.clone())?, false);
        s.request_sync();
        Ok(())
    }
}
