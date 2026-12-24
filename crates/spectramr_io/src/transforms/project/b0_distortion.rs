//! `RandomB0Distortion` (`data/transforms/realistic_degradations.py:72`): one smooth field per
//! subject, the shape of `B0MapSimulator.generate_smooth_b0((H, W))` (standard normals on a
//! `max(2, int(n / 8))` grid, torch's bicubic upsampling, centred and divided by its peak `|.|`,
//! so `|shape| <= 1`) times one strength `(2 u - 1) max_displacement`: a displacement in voxels
//! along W with `|d| <= max_displacement` everywhere. The owner scaled a `std = 100` "Hz" field and
//! used it as voxels, so its shifts reached tens of voxels (`realistic_degradations.py:101-109`);
//! that unit error is not reproduced. The same for every depth slice. Each selected image (labels too, as the owner's
//! `intensity_only=False`) is pulled back through it: `grid_sample` trilinear, `border`,
//! `align_corners=True`, on the grid `linspace(-1, 1) + 2 d / (W - 1)`
//! (`volume_warp.py::warp_volume`), a complex image as its real and imaginary channels.
//!
//! Every step is the owner's float32 arithmetic on `kernels::interp::{bicubic, grid_sample_3d}`
//! (both bitwise against torch's AVX2/AVX-512 kernels); the field's mean is accumulated in float64
//! and rounded once. Equivalence: given the owner's field, bitwise; given its draws, the field
//! differs from the owner's by the unit fix above (REPIN.md). float32 and complex64
//! images; other dtypes as the owner's errors or refused by name. Draws: the stage stream (one
//! counter draw: the normals and one uniform per subject, by distribution), or for parity the
//! owner's replayed as `RandomB0Distortion.field`, or `.noise` with `.u`.
//! SIMD: none at run time; the field and grid fills are `H W` and `3 D H W` scalar passes and the
//! sampler is torch's scalar 3-D rule (`grid_sample_3d`), reproduced as written. Peak memory: the
//! field and grid (`3 D H W` float32) plus two image copies beside the input (permuted, sampled;
//! then sampled and the output), three for a complex image (its interleaved pairs live throughout).

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::refusal::Refusal;
use super::super::super::kernels::interp::bicubic::bicubic;
use super::super::super::kernels::interp::grid_sample::{Padding, grid_sample_3d};
use super::super::super::kernels::math::axis::linspace_f32;
use super::super::super::kernels::math::permute::permute_threads;
use super::super::super::sample::args::{Args, Opt, Spec, Ty};
use super::super::super::sample::array::Array;
use super::super::super::sample::layout::{join_pairs, split_pairs};
use super::super::super::sample::pyrepr;
use super::super::super::sample::subject::Subject;
use super::super::stage::{
    Drawn, ItemDesc, Planned, SELECT_OPTIONS, Select, Stage, StageCtx, StageSpec, put, select_of,
};
use super::intensity_aug::torch_int_name;
use num_complex::Complex;

const OP: &str = "RandomB0Distortion";

pub struct B0Distortion {
    pub max_displacement: f64,
    pub select: Select,
}

const OPTIONS: [Opt; 3] = [
    Opt::required("max_displacement", Ty::Number),
    SELECT_OPTIONS[0],
    SELECT_OPTIONS[1],
];

impl StageSpec for B0Distortion {
    const SPEC: Spec = Spec {
        name: OP,
        options: &OPTIONS,
    };

    fn build(a: &Args<'_>) -> std::result::Result<Self, Refusal> {
        Ok(B0Distortion {
            max_displacement: a.number("max_displacement")?,
            select: select_of(a)?,
        })
    }
}

impl B0Distortion {
    /// The replayed field `(H, W)`, else the field of the replayed normals and `u`, else the
    /// field of the stage stream. Each replay stands for the stream's one counter draw.
    fn field_of(&self, ctx: &mut StageCtx, [h, w]: [usize; 2]) -> Result<Vec<f32>> {
        if let Some(f) = ctx.replayed_as::<Vec<f32>>(OP, "field", 1)? {
            return Ok(f);
        }
        let noise = ctx.replayed_as::<Vec<f32>>(OP, "noise", 1)?;
        let u = ctx.replayed_as::<f32>(OP, "u", 0)?;
        match (noise, u) {
            (Some(noise), Some(u)) => {
                if noise.len() != small(h) * small(w) {
                    return Err(Error::Value(format!(
                        "{OP}: {} replayed normals for a ({}, {}) grid",
                        noise.len(),
                        small(h),
                        small(w)
                    )));
                }
                field(&noise, u, self.max_displacement, [h, w], ctx.threads)
            }
            (Some(_), None) => Err(Error::Value("given noise needs its uniform u".into())),
            (None, Some(_)) => Err(Error::Value("given u needs its noise".into())),
            (None, None) => {
                let st = ctx.stream(OP)?;
                let mut noise = vec![0f32; small(h) * small(w)];
                st.fill_normal_f32(0, &mut noise)?;
                let mut u = [0f32; 1];
                st.fill_uniform_f32(noise.len() as u64, &mut u)?;
                field(&noise, u[0], self.max_displacement, [h, w], ctx.threads)
            }
        }
    }
}

pub(crate) fn small(n: usize) -> usize {
    // `max(2, int(n / 8.0))`
    ((n as f64 / 8.0) as usize).max(2)
}

/// The smooth shape `(b - mean) / max |b - mean|` times `strength = (2 u - 1) md`, float32 `(h, w)`:
/// a W displacement in voxels with `|d| <= md` (a constant upsampled field is all zeros).
pub fn field(noise: &[f32], u: f32, md: f64, [h, w]: [usize; 2], t: usize) -> Result<Vec<f32>> {
    let (sh, sw) = (small(h), small(w));
    let mut b = vec![0f32; h * w];
    bicubic(noise, [1, sh, sw], [h, w], &mut b, false, t)?;
    let mean = (b.iter().map(|&v| f64::from(v)).sum::<f64>() / b.len() as f64) as f32;
    let peak = b.iter().fold(0f32, |m, &v| m.max((v - mean).abs()));
    let strength = (u * 2.0 - 1.0) * md as f32;
    let scale = if peak > 0.0 { strength / peak } else { 0.0 };
    // Clamped so float32 rounding of `(v - mean) * scale` never steps past the bound.
    let bound = strength.abs();
    Ok(b.iter()
        .map(|&v| ((v - mean) * scale).clamp(-bound, bound))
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
    fn planned(&self) -> Planned {
        Planned::Draws
    }

    fn draw(&self, item: &ItemDesc<'_>, ctx: &mut StageCtx) -> Result<Drawn> {
        Ok(if item.names(&self.select, false).is_empty() {
            Drawn::Skip
        } else {
            Drawn::Seed(ctx.seed(OP)?)
        })
    }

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
        let f = self.field_of(ctx, [h, w])?;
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
