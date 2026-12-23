//! `vsharp`: variable-radius spherical-mean-value background removal (Li 2011, Wu 2012). Every
//! voxel takes `field - mean` over the largest sphere around it that lies inside the mask. No
//! truncated deconvolution. gan_mri's `vsharp_background_removal` differs: it tests each sphere
//! against what the larger radii have left, which leaves holes.

use super::qsm::{VOXEL, voxel_sizes};
use super::*;
use crate::kernels::fft::{Conv, Dir, transform_inplace};
use crate::sample::args::Ty;
use crate::solvers::params::{Default, Must, ParamSpec, Params};
use crate::solvers::space::C32;

const RADII: [usize; 4] = [12, 9, 6, 3];
/// The pad of an axis, voxels, at most.
const PAD: usize = 64;

pub static META: SolverMeta = SolverMeta {
    name: "vsharp",
    doc: "Background field removal by spherical mean values: each voxel of the mask takes field - \
          mean over the largest of the radii (mm) whose sphere lies inside the mask and the \
          volume; 0 where none does (eroded_mask 0). No truncated deconvolution.",
    citation: "Li et al., NeuroImage 55:1645 (2011)",
    outputs: &[
        volume("local_field", "as_input"),
        volume("eroded_mask", "ratio"),
    ],
    params: &[
        VOXEL,
        &[ParamSpec {
            name: "radii",
            ty: Ty::Maybe(&Ty::Ints),
            default: Default::None,
            must: Must::Any,
            doc: "Sphere radii in whole mm, none below the largest voxel size; None: 12, 9, 6, 3.",
        }],
    ],
    refuse: |s, p| {
        if s.coils.grid.frames < 2 {
            return Err(Error::Value(
                "vsharp: needs a volume (..., D, H, W) with D >= 2".into(),
            ));
        }
        radii(p).map(|_| ())
    },
    ..FIELD
};

/// The radii of a call, largest first.
fn radii(p: &Params) -> Result<Vec<usize>> {
    let voxel = voxel_sizes(p)?;
    let given = match p.ints("radii")? {
        Some(r) => r,
        None => RADII.iter().map(|&r| r as i64).collect(),
    };
    let coarse = voxel.iter().fold(0.0f64, |a, &b| a.max(b));
    let fine = voxel.iter().fold(f64::INFINITY, |a, &b| a.min(b));
    let fits = |&r: &i64| r as f64 >= coarse && (r as f64 / fine) <= PAD as f64;
    if given.is_empty() || !given.iter().all(fits) {
        return Err(Error::Value(format!(
            "vsharp: radii must be at least the largest voxel size ({coarse} mm) and at most \
             {PAD} times the smallest ({fine} mm), got {given:?}"
        )));
    }
    let mut r: Vec<usize> = given.iter().map(|&r| r as usize).collect();
    r.sort_unstable_by(|a, b| b.cmp(a));
    r.dedup();
    Ok(r)
}

/// The voxels of each axis that a radius of `r` mm spans on one side.
fn reach(r: usize, voxel: [f64; 3]) -> Dims {
    voxel.map(|v| (r as f64 / v + 1e-6) as usize)
}

/// The DFT of the normalised ball of radius `r` mm centred at the origin of a periodic volume
/// (real, for the ball is even) and the number of its voxels.
fn members(d: Dims, voxel: [f64; 3], r: usize) -> Vec<usize> {
    let at = |o: i64, n: usize| o.rem_euclid(n as i64) as usize;
    let q = reach(r, voxel).map(|q| q as i64);
    let limit = (r * r) as f64 + 1e-6;
    let mut members = Vec::new();
    for z in -q[0]..=q[0] {
        for y in -q[1]..=q[1] {
            for x in -q[2]..=q[2] {
                let o = [z, y, x];
                let r2: f64 = (0..3).map(|a| (o[a] as f64 * voxel[a]).powi(2)).sum();
                if r2 <= limit {
                    members.push((at(z, d[0]) * d[1] + at(y, d[1])) * d[2] + at(x, d[2]));
                }
            }
        }
    }
    members
}

fn ball(d: Dims, members: &[usize]) -> Result<Vec<f32>> {
    let mut k = vec![C32::default(); voxels(d)];
    let value = (1.0 / members.len() as f64) as f32;
    members.iter().for_each(|&i| k[i].re = value);
    transform_inplace(&mut k, &d, &[0, 1, 2], Dir::Forward, Conv::Plain)?;
    Ok(k.iter().map(|v| v.re).collect())
}

/// The least share of a ball inside the mask that counts as all of it: one voxel of `n` below 1,
/// down to the noise of the float32 transform.
fn whole(n: usize) -> f64 {
    1.0 - (0.5 / n as f64).max(2e-5)
}

pub fn run<S: crate::solvers::Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let d = dims(i.coils.grid);
    let n = voxels(d);
    let voxel = voxel_sizes(p)?;
    let radii = radii(p)?;
    let pad = reach(radii[0], voxel);
    let wide = [0, 1, 2].map(|a| d[a] + 2 * pad[a]);
    let field = real_field(s, "vsharp", &i)?;
    let mut left = s.vector(n)?;
    s.pixel(Pixel::Set(num(1.0)), i.y.kspace()?, &mut left)?;
    s.weigh(&channel(i.coils.grid), (&i.mask.0, i.mask.1), &mut left)?;
    let mut local = s.vector(n)?;
    let (mut packed, mut conv) = (s.vector(n)?, s.vector(n)?);
    // Both convolved with the mask itself, whatever has been taken.
    s.pack(&field, &left, &mut packed)?;
    let mut padded = s.vector(voxels(wide))?;
    let balls: Vec<(S::Weights, usize)> = (radii.iter())
        .map(|&r| {
            let members = members(wide, voxel, r);
            let kernel = values(s, voxels(wide), |_| ball(wide, &members))?;
            Ok((s.weights(&kernel)?, members.len()))
        })
        .collect::<Result<_>>()?;
    s.remap(Remap::Pad(pad), d, wide, &packed, &mut padded)?;
    s.spectrum(wide, &mut padded)?;
    let mut ball_sum = s.vector(voxels(wide))?;
    for (kernel, members) in &balls {
        s.copy(&padded, &mut ball_sum)?;
        s.weigh_back(wide, kernel, &mut ball_sum)?;
        s.remap(Remap::Crop(pad), wide, d, &ball_sum, &mut conv)?;
        s.vsharp_step(&conv, &field, &mut left, &mut local, whole(*members))?;
    }
    s.pixel(Pixel::Real, &local, &mut out[0])?;
    s.pixel(Pixel::Imag, &local, &mut out[1])?;
    let taken = total(s, i.coils.grid, &out[1])?;
    refuse_zero(
        s,
        "vsharp",
        "no voxel whose sphere lies inside its mask",
        &taken,
    )?;
    done(s, rec)
}
