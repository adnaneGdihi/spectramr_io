//! `RandomMotionBlur` (`data/transforms/intensity_augmentation.py:135`, through
//! `realistic_degradations.py::MotionBlur3D`): every selected scalar image `(C, W, H, D)` is
//! correlated with one normalised `k x k x k` kernel `exp(-a (g . u)^2)`, `g` the
//! `linspace(-1, 1, k)` grid and `u` the unit motion direction, zero padded by `k / 2`
//! (`F.conv3d(.., padding=k // 2, groups=C)` on `(C, D, H, W)`; here the kernel is transposed
//! to the plane's `(W, H, D)` axes instead of permuting the image).
//!
//! The kernel is the owner's float32 arithmetic (grid by torch's `linspace` rule, the projection
//! summed in order, `exp`, the sum, the division) except that `exp` is libm's (torch: SLEEF) and
//! the sum is float64 rounded once (torch: float32 cascade); the correlation is
//! `kernels::conv::dense` (float64 sums). Equivalence: allclose within `2 (K + 2) eps32 max|x|`,
//! `K = k^3`: `K eps32 max|x|` for the owner's float32 sum of the `K` products (non-negative
//! weights summing to 1), `(K + 2) eps32` relative on each weight (its float32 sum, `exp`, the
//! division) giving at most as much again. Draws: the direction is drawn once per instance, as
//! the owner's `__init__` (`torch.randn(3)`); here from the run's root and the instance's key
//! (`instance`, fixed at Python construction): fixed for every sample, pass and worker of the run,
//! different between instances (off the counter), or the owner's replayed as
//! `RandomMotionBlur.direction` (parity). Errors as the
//! owner's, except `blur_kernel_size = 0`, refused by name (torch's error there depends on the
//! input: its shape check or a oneDNN descriptor failure). SIMD: the correlation's row update is `multiversion` (`kernels::conv::dense`); the `k^3`
//! kernel build is not dense work. Peak memory: the output plus one float64 `(H, D)` plane per thread.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::refusal::Refusal;
use super::super::super::kernels::conv::dense::correlate3_zero_threads;
use super::super::super::kernels::math::axis::linspace_f32;
use super::super::super::rng::Stream;
use super::super::super::sample::args::{Args, Opt, Spec, Ty};
use super::super::super::sample::array::Array;
use super::super::super::sample::pyrepr;
use super::super::super::sample::subject::Subject;
use super::super::stage::{
    Drawn, ItemDesc, Planned, SELECT_OPTIONS, Select, Stage, StageCtx, StageSpec, put, select_of,
};
use super::intensity_aug::torch_int_name;

pub struct MotionBlur {
    pub intensity: f64,
    pub kernel_size: i64,
    pub select: Select,
    /// The instance's key, fixed at construction: two instances draw two directions.
    pub instance: String,
}

const OP: &str = "RandomMotionBlur";

const OPTIONS: [Opt; 5] = [
    Opt::required("motion_intensity", Ty::Number),
    Opt::required("blur_kernel_size", Ty::Int),
    Opt::required("instance_key", Ty::Text),
    SELECT_OPTIONS[0],
    SELECT_OPTIONS[1],
];

impl StageSpec for MotionBlur {
    const SPEC: Spec = Spec {
        name: OP,
        options: &OPTIONS,
    };

    fn build(a: &Args<'_>) -> std::result::Result<Self, Refusal> {
        Ok(MotionBlur {
            intensity: a.number("motion_intensity")?,
            kernel_size: a.int("blur_kernel_size")?,
            select: select_of(a)?,
            instance: a.text("instance_key")?.to_owned(),
        })
    }
}

/// The owner's normalised kernel `[d, h, w]` transposed to `[w, h, d]`, as float64 values.
pub fn kernel(k: usize, a: f64, u: [f32; 3]) -> Vec<f64> {
    let g = linspace_f32(-1.0, 1.0, k);
    let na = -(a as f32);
    let mut w = vec![0f32; k * k * k];
    for (i, &gd) in g.iter().enumerate() {
        for (j, &gh) in g.iter().enumerate() {
            for (l, &gw) in g.iter().enumerate() {
                let p = gd * u[0] + gh * u[1] + gw * u[2];
                w[(l * k + j) * k + i] = (na * (p * p)).exp();
            }
        }
    }
    let sum = w.iter().map(|&v| f64::from(v)).sum::<f64>() as f32;
    w.iter().map(|&v| f64::from(v / sum)).collect()
}

/// A unit direction from three normals (`F.normalize`: `v / max(|v|, 1e-12)`).
pub fn unit(v: [f64; 3]) -> [f32; 3] {
    let n = v.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
    [(v[0] / n) as f32, (v[1] / n) as f32, (v[2] / n) as f32]
}

impl MotionBlur {
    fn stream(&self, ctx: &StageCtx) -> Result<Stream> {
        ctx.instance_stream(OP, "direction", &self.instance)
    }

    fn direction(&self, ctx: &mut StageCtx) -> Result<[f32; 3]> {
        if let Some(u) = ctx.replayed_as::<Vec<f32>>(OP, "direction", 0)? {
            return <[f32; 3]>::try_from(u.as_slice()).map_err(|_| {
                Error::Value(format!(
                    "{OP}: a replayed direction of {} values, not 3",
                    u.len()
                ))
            });
        }
        let mut v = [0f64; 3];
        self.stream(ctx)?.fill_normal_f64(0, &mut v)?;
        Ok(unit(v))
    }
}

impl Stage for MotionBlur {
    fn planned(&self) -> Planned {
        Planned::Draws
    }

    fn draw(&self, item: &ItemDesc<'_>, ctx: &mut StageCtx) -> Result<Drawn> {
        let mut seeds = Vec::new();
        for image in item.selected(&self.select, true) {
            // The voxels' type is not described; the device call refuses all but float32.
            checks(DType::F32, self.kernel_size, &image.shape, self.intensity)?;
            if self.intensity != 0.0 {
                seeds.push((image.name.to_owned(), self.stream(ctx)?.seed()));
            }
        }
        Ok(if seeds.is_empty() {
            Drawn::Skip
        } else {
            Drawn::Seeds(seeds)
        })
    }

    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        let names = self.select.names(s, true);
        let mut weights: Option<Vec<f64>> = None;
        for name in names {
            let x = s.image(&name)?.data();
            let sh = x.shape().to_vec();
            if sh.len() != 4 {
                return Err(Error::Value(format!(
                    "RandomMotionBlur reads (C, W, H, D) images; {name:?} has shape {}",
                    pyrepr::shape(&sh)
                )));
            }
            checks(x.dtype(), self.kernel_size, &sh, self.intensity)?;
            if self.intensity == 0.0 {
                continue;
            }
            let k = self.kernel_size as usize;
            let w = match &weights {
                Some(w) => w,
                None => weights.insert(kernel(k, self.intensity, self.direction(ctx)?)),
            };
            let mut out = Array::zeros_of(DType::F32, &sh)?;
            let dims = [sh[0], sh[1], sh[2], sh[3]];
            let dst = out.view_mut::<f32>()?;
            correlate3_zero_threads(x.view::<f32>()?, dims, w, [k; 3], dst, ctx.threads)?;
            put(s, &name, out)?;
        }
        Ok(())
    }
}

/// The owner's checks on a `(C, W, H, D)` image, in its order: the size check, then (for a
/// non-zero intensity, which the owner otherwise skips) its errors.
pub(crate) fn checks(d: DType, k: i64, sh: &[usize], intensity: f64) -> Result<()> {
    if sh[1..].iter().any(|&n| (n as i64) < k) {
        return Err(Error::Value(format!(
            "RandomMotionBlur needs every spatial axis to be at least blur_kernel_size={k} \
             voxels, but this image is {} (TorchIO [W, H, D]). A kernel wider than the \
             volume is dominated by zero padding and would silently darken the image. \
             Either raise the patch depth, lower blur_kernel_size, or set \
             data.augmentation.enable_motion_blur: false.",
            pyrepr::shape(&sh[1..])
        )));
    }
    if intensity == 0.0 {
        return Ok(());
    }
    owner_errors(d, k, sh)
}

/// The owner's errors in its order (`linspace`, `conv3d`'s shape then dtype checks, the `view`
/// of an even kernel's one-voxel-larger output), raised before any work.
fn owner_errors(d: DType, k: i64, sh: &[usize]) -> Result<()> {
    let fail = |m: String| Err(Error::Runtime(m));
    if k < 0 {
        return fail("number of steps must be non-negative".into());
    }
    if k == 0 {
        // torch's own error here depends on the input (its shape check or oneDNN's).
        return Err(Error::Value(
            "RandomMotionBlur on the plane needs blur_kernel_size >= 1, got 0".into(),
        ));
    }
    let scalar = match d {
        DType::F32 => None,
        DType::F64 => Some("Double"),
        DType::F16 => Some("Half"),
        DType::BF16 => Some("BFloat16"),
        DType::C64 | DType::C128 => {
            let c = if d == DType::C64 { "Float" } else { "Double" };
            return fail(format!(
                "Input type (CPUComplex{c}Type) and weight type (torch.FloatTensor) should be the \
                 same"
            ));
        }
        d => Some(torch_int_name(d).unwrap_or("?")),
    };
    if let Some(s) = scalar {
        return fail(format!("expected scalar type {s} but found Float"));
    }
    if k % 2 == 0 {
        let (c, w, h, z) = (sh[0], sh[1], sh[2], sh[3]);
        return fail(format!(
            "shape '[1, {c}, {z}, {h}, {w}]' is invalid for input of size {}",
            c * (z + 1) * (h + 1) * (w + 1)
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::super::super::rng::Stream;
    use super::*;

    #[test]
    fn native_directions_are_uniform_on_the_sphere() {
        let n = 4000;
        let (mut m, mut sq) = ([0f64; 3], [0f64; 3]);
        for seed in 0..n {
            let mut v = [0f64; 3];
            Stream::from_seed(seed).fill_normal_f64(0, &mut v).unwrap();
            let u = unit(v);
            for a in 0..3 {
                m[a] += f64::from(u[a]) / n as f64;
                sq[a] += f64::from(u[a]).powi(2) / n as f64;
            }
        }
        // Mean 0 and E[u_a^2] = 1/3; the bounds are about 4.5 standard errors.
        assert!(m.iter().all(|x| x.abs() < 0.04), "{m:?}");
        assert!(sq.iter().all(|x| (x - 1.0 / 3.0).abs() < 0.02), "{sq:?}");
    }

    #[test]
    fn the_direction_differs_per_instance_and_is_fixed_across_samples_and_passes() {
        use super::super::super::stage::DrawKey;
        let blur = |instance: &str| MotionBlur {
            intensity: 0.5,
            kernel_size: 3,
            select: Select::default(),
            instance: instance.into(),
        };
        let dir = |m: &MotionBlur, sample: &str, pass: i64| {
            let key = DrawKey {
                root: "7".into(),
                pass,
                sample: sample.into(),
            };
            m.direction(&mut StageCtx::new(Ok(key), 0, 1)).unwrap()
        };
        let (a, b) = (blur("0"), blur("1"));
        assert_ne!(dir(&a, "s", 0), dir(&b, "s", 0));
        assert_eq!(dir(&a, "s", 0), dir(&a, "t", 1));
    }

    #[test]
    fn the_kernel_is_normalised_and_point_symmetric() {
        let w = kernel(5, 1.3, unit([0.3, -1.0, 0.7]));
        assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-6);
        assert!(
            w.iter()
                .zip(w.iter().rev())
                .all(|(a, b)| (a - b).abs() < 1e-9)
        );
    }
}
