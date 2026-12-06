//! `RandomB0Distortion` (`data/transforms/realistic_degradations.py:72`): one smooth field per
//! subject, `B0MapSimulator.generate_smooth_b0((H, W))` (standard normals on a
//! `max(2, int(n / 8))` grid, torch's bicubic upsampling, `(b - mean) / (std + 1e-8) * 100`) times
//! one strength `(2 u - 1) max_displacement`, read as a displacement in voxels along W (owner:
//! a field in Hz used as pixels, so shifts reach tens of voxels, `realistic_degradations.py:96-109`;
//! reproduced), the same for every depth slice. Each selected image (labels too, as the owner's
//! `intensity_only=False`) is pulled back through it: `grid_sample` trilinear, `border`,
//! `align_corners=True`, on the grid `linspace(-1, 1) + 2 d / (W - 1)`
//! (`volume_warp.py::warp_volume`), a complex image as its real and imaginary channels.
//!
//! Every step is the owner's float32 arithmetic on `kernels::interp::{bicubic, grid_sample_3d}`
//! (both bitwise against torch's AVX2/AVX-512 kernels) except the field's mean and standard
//! deviation, accumulated in float64 and rounded once (torch: a float32 cascade and its own
//! accumulator). Equivalence: given the owner's field, bitwise; given its draws, the field to that
//! rounding and the image within the derived bound in the parity test. float32 and complex64
//! images; other dtypes as the owner's errors or refused by name. Draws: the owner's (`given`,
//! parity) else the stage stream: the normals and one uniform per subject, by distribution.
//! SIMD: none at run time; the field and grid fills are `H W` and `3 D H W` scalar passes and the
//! sampler is torch's scalar 3-D rule (`grid_sample_3d`), reproduced as written. Peak memory: the
//! field and grid (`3 D H W` float32) plus two image copies beside the input (permuted, sampled;
//! then sampled and the output), three for a complex image (its interleaved pairs live throughout).

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::interp::bicubic::bicubic;
use super::super::super::kernels::interp::grid_sample::{Padding, grid_sample_3d};
use super::super::super::kernels::math::permute::permute_threads;
use super::super::super::masks::traj::linspace_f32;
use super::super::super::sample::array::Array;
use super::super::super::sample::layout::{join_pairs, split_pairs};
use super::super::super::sample::pyrepr;
use super::super::super::sample::subject::Subject;
use super::super::stage::{Select, Stage, StageCtx, put};
use super::intensity_aug::torch_int_name;
use num_complex::Complex;

const OP: &str = "RandomB0Distortion";

/// The owner's draws or field, for parity.
pub enum Given {
    /// The low-resolution normals (`max(2, int(H / 8)) x max(2, int(W / 8))`) and `u`.
    Draws(Vec<f32>, f32),
    /// `b0_weighted` itself, `(H, W)`.
    Field(Vec<f32>),
}

pub struct B0Distortion {
    pub max_displacement: f64,
    pub select: Select,
    pub given: Option<Given>,
}

fn small(n: usize) -> usize {
    // `max(2, int(n / 8.0))`
    ((n as f64 / 8.0) as usize).max(2)
}

/// `generate_smooth_b0((h, w)) * strength` in float32, `(h, w)`.
pub fn field(noise: &[f32], u: f32, md: f64, [h, w]: [usize; 2], t: usize) -> Result<Vec<f32>> {
    let (sh, sw) = (small(h), small(w));
    let mut b = vec![0f32; h * w];
    bicubic(noise, [1, sh, sw], [h, w], &mut b, false, t)?;
    let n = b.len() as f64;
    let mean = (b.iter().map(|&v| f64::from(v)).sum::<f64>() / n) as f32;
    let m64 = b.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let var = b.iter().map(|&v| (f64::from(v) - m64).powi(2)).sum::<f64>() / (n - 1.0);
    let den = var.sqrt() as f32 + 1e-8f32;
    let strength = (u * 2.0 - 1.0) * md as f32;
    Ok(b.iter()
        .map(|&v| (v - mean) / den * 100.0 * strength)
        .collect())
}

/// The `[D, H, W, 3]` `(x, y, z)` sampling grid of a W displacement `d` `(H, W)`.
fn grid(d: &[f32], [dd, h, w]: [usize; 3]) -> Vec<f32> {
    let (lz, ly, lx) = (
        linspace_f32(-1.0, 1.0, dd),
        linspace_f32(-1.0, 1.0, h),
        linspace_f32(-1.0, 1.0, w),
    );
    let step = |n: usize| (n.max(2) - 1) as f32;
    let moves = |n: usize| if n > 1 { 1f32 } else { 0f32 };
    let (sx, mx, sy, my, sz, mz) = (step(w), moves(w), step(h), moves(h), step(dd), moves(dd));
    let mut g = Vec::with_capacity(dd * h * w * 3);
    for &z in &lz {
        for (yi, &y) in ly.iter().enumerate() {
            for (xi, &x) in lx.iter().enumerate() {
                g.push(x + 2.0 * d[yi * w + xi] / sx * mx);
                g.push(y + 2.0 * 0.0 / sy * my);
                g.push(z + 2.0 * 0.0 / sz * mz);
            }
        }
    }
    g
}

/// `x` `(C, W, H, D)` float32 values (`parts` = 2 for a complex image's interleaved pairs) warped.
fn warp(v: &[f32], sh: &[usize], parts: usize, g: &[f32], t: usize) -> Result<Vec<f32>> {
    let (c, w, h, d) = (sh[0], sh[1], sh[2], sh[3]);
    let mut src = vec![0f32; v.len()];
    permute_threads(v, &[c, w, h, d, parts], &[0, 4, 3, 2, 1], &mut src, t)?;
    let mut dst = vec![0f32; v.len()];
    let dims = [1, c * parts, d, h, w];
    grid_sample_3d(&src, dims, g, [d, h, w], &mut dst, Padding::Border, true, t)?;
    drop(src);
    let mut out = vec![0f32; v.len()];
    permute_threads(&dst, &[c, parts, d, h, w], &[0, 4, 3, 2, 1], &mut out, t)?;
    Ok(out)
}

impl Stage for B0Distortion {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        let names = self.select.names(s, false);
        let Some(first) = names.first() else {
            return Ok(());
        };
        let sh0 = s.image(first)?.data().shape().to_vec();
        let (w, h) = (sh0[1], sh0[2]);
        if h == 0 || w == 0 {
            return Err(Error::Runtime(format!(
                "Input and output sizes should be greater than 0, but got input (H: {}, W: {}) \
                 output (H: {h}, W: {w})",
                small(h),
                small(w)
            )));
        }
        let f = match &self.given {
            Some(Given::Field(f)) => f.clone(),
            Some(Given::Draws(noise, u)) => {
                field(noise, *u, self.max_displacement, [h, w], ctx.threads)?
            }
            None => {
                let st = ctx.stream(OP)?;
                let mut noise = vec![0f32; small(h) * small(w)];
                st.fill_normal_f32(0, &mut noise)?;
                let mut u = [0f32; 1];
                st.fill_uniform_f32(noise.len() as u64, &mut u)?;
                field(&noise, u[0], self.max_displacement, [h, w], ctx.threads)?
            }
        };
        if f.len() != h * w {
            return Err(Error::Value(format!(
                "{OP}: a field of {} for ({h}, {w})",
                f.len()
            )));
        }
        for name in names {
            let x = s.image(&name)?.data();
            let sh = x.shape().to_vec();
            if sh[1] != w || sh[2] != h {
                return Err(Error::Value(format!(
                    "{OP} on the plane warps images sharing the first image's (W, H) = ({w}, \
                     {h}); {name:?} has shape {}",
                    pyrepr::shape(&sh)
                )));
            }
            let g = grid(&f, [sh[3], h, w]);
            let out = match x.dtype() {
                DType::F32 => Array::owned(&sh, warp(x.view::<f32>()?, &sh, 1, &g, ctx.threads)?)?,
                DType::C64 => {
                    let v = x.view::<Complex<f32>>()?;
                    let mut flat = vec![0f32; 2 * v.len()];
                    split_pairs(v, 1, &mut flat, |a| a);
                    let o = warp(&flat, &sh, 2, &g, ctx.threads)?;
                    let mut z = vec![Complex::<f32>::default(); v.len()];
                    join_pairs(&o, 1, &mut z, |a| a);
                    Array::owned(&sh, z)?
                }
                d => match torch_int_name(d)
                    .filter(|_| matches!(d, DType::I8 | DType::I16 | DType::I32 | DType::I64))
                {
                    // The owner's `linspace(-1, 1)` overflows an unsigned dtype first; refused.
                    Some(n) => {
                        return Err(Error::Unsupported(format!(
                            "\"grid_sampler3d_cpu\" not implemented for '{n}'"
                        )));
                    }
                    None => {
                        return Err(Error::Type(format!(
                            "{OP} on the plane warps float32 or complex64 images (torch's \
                             float32 grid_sample), not torch.{} ({name:?})",
                            d.name()
                        )));
                    }
                },
            };
            put(s, &name, out)?;
        }
        Ok(())
    }
}
