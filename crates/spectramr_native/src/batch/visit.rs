//! A queue visit's patches (one subject's, `Queue`), drawn and cropped without the GIL: patch `k`'s
//! corner is the `k`-th draw of the stream keyed by the sampler's class name, from the counter
//! the subject's chain left. `UniformSampler` draws each axis uniformly; a weighted sampler draws
//! a centre from its map's cumulative weights and the corner is the centre less half the patch.
//! A patch is a copy of the subject with every image cropped by the stage `crop` builds from the
//! crop bounds (the binding's `Crop`), its `location`, and the counter after its draw.

use super::super::core::error::{Error, Result};
use super::super::core::shape::unravel;
use super::super::sample::subject::Subject;
use super::super::transforms::stage::{Stage, StageCtx};

/// The sampler of a visit: its class name keys the draws; `size` is the patch size.
pub struct Draw<'a> {
    pub kind: &'a str,
    pub size: [usize; 3],
}

/// One cropped patch, its `(ini, fin)` location and the draw counter after it.
pub struct Patch {
    pub subject: Subject<'static>,
    pub location: [i64; 6],
    pub draws: u64,
}

/// Patch `k`'s first voxel: a uniform corner, or a centre drawn from `cdf` less half the patch.
pub fn corner(
    d: &Draw<'_>,
    shape: [usize; 3],
    cdf: Option<&[f64]>,
    ctx: &mut StageCtx,
) -> Result<[usize; 3]> {
    let stream = ctx.stream(d.kind)?;
    let Some(cdf) = cdf else {
        let mut ini = [0u64; 3];
        for a in 0..3 {
            let valid = (shape[a] - d.size[a]) as u64;
            stream.fill_below(valid + 1, a as u64, &mut ini[a..=a])?;
        }
        return Ok(ini.map(|x| x as usize));
    };
    let c = unravel(stream.sample_cdf(0, cdf)?, &shape);
    let mut ini = [0usize; 3];
    for a in 0..3 {
        ini[a] = c[a]
            .checked_sub(d.size[a] / 2)
            .filter(|i| i + d.size[a] <= shape[a])
            .ok_or_else(|| Error::Value(format!("centre {c:?} leaves the image")))?;
    }
    Ok(ini)
}

/// Corners and crops of `count` patches of `base`, in draw order. `crop` builds the stage that
/// crops `(lo_x, hi_x, lo_y, hi_y, lo_z, hi_z)` voxels off each side.
pub fn crops<C: Stage>(
    d: &Draw<'_>,
    base: &Subject<'static>,
    count: usize,
    cdf: Option<&[f64]>,
    ctx: &mut StageCtx,
    crop: impl Fn([usize; 6]) -> C,
) -> Result<Vec<Patch>> {
    let shape = base.spatial_shape()?;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let ini = corner(d, shape, cdf, ctx)?;
        let mut bounds = [0usize; 6];
        for a in 0..3 {
            bounds[2 * a] = ini[a];
            bounds[2 * a + 1] = shape[a] - ini[a] - d.size[a];
        }
        let mut subject = base.clone();
        crop(bounds).apply(&mut subject, ctx)?;
        let location = [0, 1, 2, 0, 1, 2]
            .iter()
            .enumerate()
            .map(|(k, &a)| (ini[a] + if k < 3 { 0 } else { d.size[a] }) as i64)
            .collect::<Vec<_>>()
            .try_into()
            .expect("six coordinates");
        out.push(Patch {
            subject,
            location,
            draws: ctx.draws,
        });
    }
    Ok(out)
}
