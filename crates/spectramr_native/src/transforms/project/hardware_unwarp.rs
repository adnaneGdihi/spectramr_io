//! `HardwareUnwarp` (`data/transforms/hardware_unwarp.py:59`): `image_key` `(C, I, J, K)` read at
//! the observed position `x` solving `x + v(x) = r` for every voxel's world position `r` (RAS mm
//! about the artefact's `center_mm`), `v` the calibrated harmonic warp (`hardware_field`), through
//! `kernels::interp::grid_sample_3d` (trilinear, border, `align_corners=True`) with the voxel
//! offset `A^-1 (x - r)` on the float32 grid, times `1 / det(I + grad v(x))` under
//! `apply_jacobian`; the offset `x - r` (mm) is added as the `(3, I, J, K)` scalar image
//! `displacement_key` with the image's affine and its real dtype. The artefact is JSON, read,
//! validated and turned into the basis at construction by the owner's code (`load_artifact`,
//! `HarmonicGradientBasis`); the stage receives the blocks, the coefficients and the centre.
//!
//! Equivalence: the field and offsets in float64 to a few ulps (the owner's `matmul`/`inv`/`det`
//! order), the grid rounded to float32 as the owner's `.to(real.dtype)`, the sampler torch's
//! scalar 3-D rule: float32 and complex64 within the grid's rounding (parity test). float64 and
//! complex128 are sampled in float32 and widened (the owner samples in float64); float16 and
//! bfloat16 are refused by name (the owner samples on a half-precision grid); integer and bool
//! images raise the owner's `grid_sample` error. `chunk_size` is the unit of work (voxels per
//! evaluation run), so the result does not depend on it or on the thread count.
//! Peak memory: the field (`3 n` float64), the Jacobian (`n` float64), the grid (`3 n` float32)
//! and the sampled output beside the input, plus a float32 copy of a float64 image.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::scoped_par::map_runs;
use super::super::super::kernels::interp::grid_sample::{F32Parts, Padding, grid_sample_3d};
use super::super::super::sample::Kind;
use super::super::super::sample::array::Array;
use super::super::super::sample::pyrepr;
use super::super::super::sample::subject::Subject;
use super::super::stage::{Stage, StageCtx, image_like, put};
use super::hardware_field::{Block, Scratch, Tables, inv3, jacobian_det, observed};
use super::intensity_aug::torch_int_name;
use num_complex::Complex;

pub struct HardwareUnwarp {
    pub image_key: String,
    pub apply_jacobian: bool,
    pub displacement_key: String,
    pub chunk_size: i64,
    pub blocks: Vec<Block>,
    pub center: [f64; 3],
}

/// One voxel's offset `x - r` (mm), Jacobian factor and `(x, y, z)` grid point.
type Voxel = ([f64; 3], f64, [f32; 3]);

impl HardwareUnwarp {
    /// Every voxel of `[I, J, K]` under `affine`, in chunks of `chunk` voxels over `threads`.
    fn voxels(
        &self,
        [ni, nj, nk]: [usize; 3],
        a: &[[f64; 4]; 4],
        chunk: usize,
        threads: usize,
    ) -> Result<Vec<Voxel>> {
        let lin = [0, 1, 2].map(|r| [a[r][0], a[r][1], a[r][2]]);
        let inv = inv3(&lin).ok_or_else(|| {
            Error::Value("linalg.inv: the image affine's linear part is singular".into())
        })?;
        let tables = Tables::new(&self.blocks);
        let n = ni * nj * nk;
        let ext = [ni, nj, nk].map(|m| (m - 1) as f64);
        let starts: Vec<usize> = (0..n).step_by(chunk).collect();
        let one = |v: usize, vals: &mut Scratch| -> Voxel {
            let idx = [
                (v / (nj * nk)) as f64,
                ((v / nk) % nj) as f64,
                (v % nk) as f64,
            ];
            let r = [0, 1, 2].map(|q| {
                idx[0] * lin[q][0] + idx[1] * lin[q][1] + idx[2] * lin[q][2] + a[q][3]
                    - self.center[q]
            });
            let x = observed(&self.blocks, &tables, r, vals);
            let f = [x[0] - r[0], x[1] - r[1], x[2] - r[2]];
            let det = if self.apply_jacobian {
                1.0 / jacobian_det(&self.blocks, &tables, x, vals)
            } else {
                1.0
            };
            let g = [0, 1, 2].map(|q| {
                let off = f[0] * inv[q][0] + f[1] * inv[q][1] + f[2] * inv[q][2];
                (2.0 * (idx[q] + off) / ext[q] - 1.0) as f32
            });
            (f, det, [g[2], g[1], g[0]])
        };
        let runs = map_runs(&starts, threads, |run| {
            let mut vals = Scratch::default();
            let mut out = Vec::new();
            for &s0 in run {
                out.extend((s0..(s0 + chunk).min(n)).map(|v| one(v, &mut vals)));
            }
            out
        });
        Ok(runs.into_iter().flatten().collect())
    }
}

/// `x` `(C, I, J, K)` sampled at `grid` (`[I, J, K, 3]`).
fn sample<T: F32Parts + Copy + Default>(
    x: &[T],
    sh: &[usize],
    grid: &[f32],
    t: usize,
) -> Result<Vec<T>> {
    let mut out = vec![T::default(); x.len()];
    let dims = [1, sh[0], sh[1], sh[2], sh[3]];
    grid_sample_3d(
        x,
        dims,
        grid,
        [sh[1], sh[2], sh[3]],
        &mut out,
        Padding::Border,
        true,
        t,
    )?;
    Ok(out)
}

/// The pulled-back image in its own dtype, each value times its voxel's factor `det` (if any).
fn pulled(x: &Array<'_>, grid: &[f32], det: Option<&[f64]>, t: usize) -> Result<Array<'static>> {
    let sh = x.shape().to_vec();
    let n = sh[1] * sh[2] * sh[3];
    let at = |i: usize| det.map_or(1.0, |d| d[i % n]);
    let narrow = |z: &Complex<f64>| Complex::new(z.re as f32, z.im as f32);
    match x.dtype() {
        DType::F32 => {
            let mut o = sample(x.view::<f32>()?, &sh, grid, t)?;
            if det.is_some() {
                o.iter_mut()
                    .enumerate()
                    .for_each(|(i, v)| *v *= at(i) as f32);
            }
            Array::owned(&sh, o)
        }
        DType::C64 => {
            let mut o = sample(x.view::<Complex<f32>>()?, &sh, grid, t)?;
            if det.is_some() {
                o.iter_mut()
                    .enumerate()
                    .for_each(|(i, v)| *v *= at(i) as f32);
            }
            Array::owned(&sh, o)
        }
        DType::F64 => {
            let v: Vec<f32> = x.view::<f64>()?.iter().map(|&v| v as f32).collect();
            let o = sample(&v, &sh, grid, t)?;
            Array::owned(
                &sh,
                (o.iter().enumerate())
                    .map(|(i, &v)| f64::from(v) * at(i))
                    .collect::<Vec<f64>>(),
            )
        }
        DType::C128 => {
            let v: Vec<Complex<f32>> = x.view::<Complex<f64>>()?.iter().map(narrow).collect();
            let o = sample(&v, &sh, grid, t)?;
            let w = |(i, z): (usize, &Complex<f32>)| {
                Complex::new(f64::from(z.re), f64::from(z.im)) * at(i)
            };
            Array::owned(&sh, o.iter().enumerate().map(w).collect::<Vec<_>>())
        }
        DType::F16 | DType::BF16 => Err(Error::Type(format!(
            "HardwareUnwarp on the plane samples float32/64 and complex images, not torch.{} \
             (the owner samples on a half-precision grid)",
            x.dtype().name()
        ))),
        d => Err(Error::Unsupported(format!(
            "\"grid_sampler3d_cpu\" not implemented for '{}'",
            torch_int_name(d).unwrap_or(d.name())
        ))),
    }
}

impl Stage for HardwareUnwarp {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        let chunk = usize::try_from(self.chunk_size)
            .ok()
            .filter(|&c| c >= 1)
            .ok_or_else(|| {
                Error::Value(format!("chunk_size must be >= 1, got {}", self.chunk_size))
            })?;
        if !s.contains(&self.image_key) {
            return Err(Error::Key(format!(
                "hardware_unwarp: subject has no {} image; keys are {}",
                pyrepr::string(&self.image_key),
                pyrepr::list(&s.sorted_keys())
            )));
        }
        let img = s.image(&self.image_key)?;
        let sh = img.data().shape().to_vec();
        if sh.len() != 4 || sh[1..].iter().any(|&n| n < 2) {
            return Err(Error::Value(format!(
                "hardware_unwarp is a 3-D resampling and needs (C, I, J, K) with every spatial \
                 extent >= 2, got {}; apply it before slicing",
                pyrepr::shape(&sh)
            )));
        }
        let spatial = [sh[1], sh[2], sh[3]];
        let vox = self.voxels(spatial, img.affine(), chunk, ctx.threads)?;
        let grid: Vec<f32> = vox.iter().flat_map(|v| v.2).collect();
        let det: Option<Vec<f64>> = self
            .apply_jacobian
            .then(|| vox.iter().map(|v| v.1).collect());
        let out = pulled(img.data(), &grid, det.as_deref(), ctx.threads)?;
        let n = vox.len();
        let field = |q: usize| vox.iter().map(move |v| v.0[q]);
        let disp = match img.data().dtype() {
            DType::F64 | DType::C128 => Array::owned(
                &[3, sh[1], sh[2], sh[3]],
                (0..3).flat_map(field).collect::<Vec<f64>>(),
            )?,
            _ => {
                let v: Vec<f32> = (0..3).flat_map(field).map(|f| f as f32).collect();
                Array::owned(&[3, sh[1], sh[2], sh[3]], v)?
            }
        };
        debug_assert_eq!(disp.len(), 3 * n);
        let entry = image_like(disp, img, Kind::Scalar)?;
        put(s, &self.image_key, out)?;
        s.insert(self.displacement_key.clone(), entry);
        s.request_sync();
        Ok(())
    }
}
