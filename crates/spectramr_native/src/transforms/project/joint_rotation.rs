//! `JointKSpaceImageRotation` (`data/transforms/joint_rotation.py:144`): one group element per
//! sample, an angle `u 2π` (`u` uniform) and for `SE2` an integer shift `(dy, dx)` uniform in
//! `[-max_shift_px, max_shift_px]`, applied to every subject image named in `include_keys`
//! (labels too, bilinearly, as the owner). Each `(C, H, W, D)` image is rotated in its `(H, W)`
//! planes (TorchIO dims 1 and 2, no phase-encode axis) about the centre: `affine_grid` of the
//! rotation (`degrade::rotation_grid`) and `grid_sample` bilinear, zeros padding,
//! `align_corners=False` (`kernels::interp::grid_sample_2d`), then `torch.roll` by the shift
//! (`kernels::math::pad::roll_maps` through the byte gather). The owner's class never takes an
//! FFT (`rotate_kspace` is a helper nobody calls), so none is ported.
//!
//! Equivalence: float32 and complex64 at the grid's rounding (the owner's `bmm` against
//! `x c + y (-s)`, and libm `cos`/`sin` against torch's), bound and measured error in the parity
//! test; the roll bitwise. float64 and complex128 are computed in float32 and widened (the owner
//! computes them in float64). Integer and bool images raise the owner's `affine_grid` error;
//! float16 and bfloat16 are refused by name (the owner samples on a half-precision grid, which is
//! not reproduced). Draws: Philox streams keyed as the owner's `per_sample_generator`
//! `(run_seed, file_id, slice_index, seed)`, equal in distribution only; `given` injects the
//! owner's `(angle, dy, dx)`. The owner records no draw, and neither does the stage.
//! Peak memory: per image, the permuted input and the sampled output beside the original, plus
//! a float32 copy of a float64 image; the grid `2 H W` float32.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::degrade::rotation_grid;
use super::super::super::kernels::interp::grid_sample::{F32Parts, Padding, grid_sample_2d};
use super::super::super::kernels::math::pad::roll_maps;
use super::super::super::kernels::math::permute::permute_threads;
use super::super::super::sample::array::{Array, PlaneElem};
use super::super::super::sample::subject::Subject;
use super::super::stage::crop_pad::gathered;
use super::super::stage::{Stage, StageCtx, put};
use num_complex::Complex;

const OP: &str = "joint_rotation";

/// The owner's draw: the angle (a float32 value as a Python float) and the `(dy, dx)` shift.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Element {
    pub angle: f64,
    pub shift: (i64, i64),
}

pub struct JointRotation {
    /// `group == "SE2"` (else `SO2`, rotation only).
    pub se2: bool,
    pub max_shift_px: i64,
    pub seed: Option<i64>,
    pub run_seed: Option<i64>,
    pub include_keys: Vec<String>,
    /// The owner's element (parity).
    pub given: Option<Element>,
}

impl JointRotation {
    /// The stage for the owner's options; an unknown distribution or group raises by name.
    pub fn parse(group: &str, angle_distribution: &str) -> Result<bool> {
        if angle_distribution != "uniform" {
            return Err(Error::Value(format!(
                "Unsupported angle_distribution '{angle_distribution}'. Only 'uniform' is \
                 implemented."
            )));
        }
        match group {
            "SO2" => Ok(false),
            "SE2" => Ok(true),
            g => Err(Error::Value(format!(
                "Unsupported group '{g}'. Expected one of ('SO2', 'SE2')."
            ))),
        }
    }

    /// The sample's element: given, else drawn after the owner's `file_id` and shift checks.
    fn element(&self, s: &Subject<'_>, ctx: &StageCtx) -> Result<Element> {
        let salt = self.seed.map(|v| v.to_string());
        let st = StageCtx::per_sample_stream(s, OP, self.run_seed, salt.as_deref())?;
        let m = self.max_shift_px;
        if self.se2 && m < 0 {
            return Err(Error::Runtime(format!(
                "random_ expects 'from' to be less than 'to', but got from={} >= to={}",
                -m,
                m + 1
            )));
        }
        if let Some(g) = self.given {
            return Ok(g);
        }
        ctx.open("JointKSpaceImageRotation")?;
        let mut u = [0f32; 1];
        st.fill_uniform_f32(0, &mut u)?;
        let angle = f64::from(u[0] * std::f64::consts::TAU as f32);
        let mut shift = (0, 0);
        if self.se2 {
            let mut k = [0u64; 2];
            st.fill_below((2 * m + 1) as u64, 1, &mut k)?;
            shift = (k[0] as i64 - m, k[1] as i64 - m);
        }
        Ok(Element { angle, shift })
    }
}

/// `x` `(C, H, W, D)` rotated per `(H, W)` plane by the grid `g` (`[H, W, 2]`).
fn rotate<T: F32Parts + Copy + Default>(
    x: &[T],
    [c, h, w, d]: [usize; 4],
    g: &[f32],
    t: usize,
) -> Result<Vec<T>> {
    let mut planes = vec![T::default(); x.len()];
    permute_threads(x, &[c, h, w, d], &[0, 3, 1, 2], &mut planes, t)?;
    let mut out = vec![T::default(); x.len()];
    let dims = [1, c * d, h, w];
    grid_sample_2d(&planes, dims, g, [h, w], &mut out, Padding::Zeros, false, t)?;
    permute_threads(&out, &[c, d, h, w], &[0, 2, 3, 1], &mut planes, t)?;
    Ok(planes)
}

/// The rotated image in its own dtype; float64 and complex128 through float32.
fn rotated(x: &Array<'_>, el: Element, t: usize) -> Result<Array<'static>> {
    let sh = x.shape().to_vec();
    let dims = [sh[0], sh[1], sh[2], sh[3]];
    let a = el.angle as f32;
    let g = rotation_grid(dims[1], dims[2], a.cos(), a.sin());
    fn widen<S: Copy, D: PlaneElem>(
        sh: &[usize],
        v: Vec<S>,
        f: fn(S) -> D,
    ) -> Result<Array<'static>> {
        Array::owned(sh, v.into_iter().map(f).collect::<Vec<D>>())
    }
    match x.dtype() {
        DType::F32 => Array::owned(&sh, rotate(x.view::<f32>()?, dims, &g, t)?),
        DType::C64 => Array::owned(&sh, rotate(x.view::<Complex<f32>>()?, dims, &g, t)?),
        DType::F64 => {
            let v: Vec<f32> = x.view::<f64>()?.iter().map(|&v| v as f32).collect();
            widen(&sh, rotate(&v, dims, &g, t)?, f64::from)
        }
        DType::C128 => {
            let v: Vec<Complex<f32>> = (x.view::<Complex<f64>>()?.iter())
                .map(|z| Complex::new(z.re as f32, z.im as f32))
                .collect();
            let f = |z: Complex<f32>| Complex::new(f64::from(z.re), f64::from(z.im));
            widen(&sh, rotate(&v, dims, &g, t)?, f)
        }
        DType::F16 | DType::BF16 => Err(Error::Type(format!(
            "JointKSpaceImageRotation on the plane rotates float32/64 and complex images, not \
             torch.{} (the owner samples on a half-precision grid)",
            x.dtype().name()
        ))),
        dt => Err(Error::Value(format!(
            "Expected theta to have floating point type, but got torch.{}",
            dt.name()
        ))),
    }
}

impl Stage for JointRotation {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        let el = self.element(s, ctx)?;
        let names: Vec<String> = (s.images(false).iter())
            .map(|(n, _)| n.to_string())
            .filter(|n| self.include_keys.contains(n))
            .collect();
        for name in names {
            let x = s.image(&name)?.data();
            if x.is_empty() {
                continue;
            }
            let mut out = rotated(x, el, ctx.threads)?;
            if el.shift != (0, 0) {
                let maps = roll_maps(out.shape(), &[0, el.shift.0, el.shift.1, 0])?;
                out = gathered(&out, maps, &vec![0u8; out.itemsize()], ctx.threads)?;
            }
            put(s, &name, out)?;
        }
        Ok(())
    }
}
