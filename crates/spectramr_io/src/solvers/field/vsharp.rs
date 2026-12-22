//! `vsharp`: variable-radius spherical-mean-value background removal, as gan_mri's
//! `qsm.vsharp_background_removal`: from the largest radius, the voxels whose sphere lies inside
//! what is left of the mask take `field - mean` and leave it. No deconvolution, unlike Li 2011.

use super::*;
use crate::kernels::fft::{Conv, Dir, transform_inplace};
use crate::sample::args::Ty;
use crate::solvers::params::{Default, Must, ParamSpec, Params};
use crate::solvers::space::C32;

const RADII: [usize; 4] = [12, 9, 6, 3];
/// The pad of the volume, and so the largest radius.
const LARGEST: i64 = 64;

pub static META: SolverMeta = SolverMeta {
    name: "vsharp",
    doc: "Background field removal by spherical mean values at decreasing radii (voxels), edges \
          replicated: each voxel takes field - mean at the largest radius whose sphere lies inside \
          the part of the mask not yet taken; 0 where none does (eroded_mask 0). The gan_mri \
          variant: no truncated deconvolution and voxel radii whatever the voxel size.",
    citation: "Li et al., NeuroImage 55:1645 (2011)",
    outputs: &[
        volume("local_field", "as_input"),
        volume("eroded_mask", "ratio"),
    ],
    params: &[&[ParamSpec {
        name: "radii",
        ty: Ty::Maybe(&Ty::Ints),
        default: Default::None,
        must: Must::Any,
        doc: "Sphere radii in voxels, each in 1..=64; None: 12, 9, 6, 3.",
    }]],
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
    let Some(given) = p.ints("radii")? else {
        return Ok(RADII.to_vec());
    };
    if given.is_empty() || given.iter().any(|r| !(1..=LARGEST).contains(r)) {
        return Err(Error::Value(format!(
            "vsharp: radii must be a list of 1..={LARGEST}, got {given:?}"
        )));
    }
    let mut r: Vec<usize> = given.iter().map(|&r| r as usize).collect();
    r.sort_unstable_by(|a, b| b.cmp(a));
    r.dedup();
    Ok(r)
}

/// The DFT of the normalised ball of radius `r` centred at the origin of a periodic volume: real,
/// for the ball is even.
fn ball(d: Dims, r: usize) -> Result<Vec<f32>> {
    let mut k = vec![C32::default(); voxels(d)];
    let at = |o: i64, n: usize| o.rem_euclid(n as i64) as usize;
    let r = r as i64;
    let mut members = Vec::new();
    for z in -r..=r {
        for y in -r..=r {
            for x in -r..=r {
                if z * z + y * y + x * x <= r * r {
                    members.push((at(z, d[0]) * d[1] + at(y, d[1])) * d[2] + at(x, d[2]));
                }
            }
        }
    }
    let value = (1.0 / members.len() as f64) as f32;
    members.iter().for_each(|&i| k[i].re = value);
    transform_inplace(&mut k, &d, &[0, 1, 2], Dir::Forward, Conv::Plain)?;
    Ok(k.iter().map(|v| v.re).collect())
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
    let radii = radii(p)?;
    let pad = [radii[0]; 3];
    let wide = d.map(|v| v + 2 * radii[0]);
    real_field(s, "vsharp", &i)?;
    let mut field = s.vector(n)?;
    s.pixel(Pixel::Real, i.y.kspace()?, &mut field)?;
    let mut left = s.vector(n)?;
    s.pixel(Pixel::Set(num(1.0)), i.y.kspace()?, &mut left)?;
    s.weigh(&channel(i.coils.grid), (&i.mask.0, i.mask.1), &mut left)?;
    let mut local = s.vector(n)?;
    let (mut packed, mut conv) = (s.vector(n)?, s.vector(n)?);
    let mut padded = s.vector(voxels(wide))?;
    let balls: Vec<S::Weights> = (radii.iter())
        .map(|&r| s.weights(&ball(wide, r)?))
        .collect::<Result<_>>()?;
    for kernel in &balls {
        s.pack(&field, &left, &mut packed)?;
        s.remap(Remap::Replicate(pad), d, wide, &packed, &mut padded)?;
        s.vfilter(wide, kernel, &mut padded)?;
        s.remap(Remap::Crop(pad), wide, d, &padded, &mut conv)?;
        s.vsharp_step(&conv, &field, &mut left, &mut local)?;
    }
    s.pixel(Pixel::Real, &local, &mut out[0])?;
    s.pixel(Pixel::Imag, &local, &mut out[1])?;
    done(s, rec)
}
