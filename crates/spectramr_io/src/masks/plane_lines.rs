//! `blocks/kspace_masks_3d.py::cartesian_mask_3d`: the `(kz, ky)` line masks of a 3-D
//! acquisition, `[samples, D, H]` in 0/1 float32: the centred ACS block plus the outer budget,
//! drawn without replacement from the rest of the plane, uniformly or by weight.

use super::super::core::error::{Error, Result};
use super::super::kernels::math::axis::centred;
use super::super::rng::Stream;
use super::band_lines::outer_count;

/// The plane to sample: `target` lines in all (the ACS block counts), `weight` per `(kz, ky)`
/// line for the weighted draw.
pub struct Plane<'a> {
    pub samples: usize,
    pub shape: (usize, usize),
    pub center_fraction: f64,
    pub target: i64,
    pub weight: Option<&'a [f64]>,
}

/// One mask per sample. `given(name)` is the injected draw, `perm` (positions in the free pool,
/// uniform) or `lines` (line indices, weighted); without it sample `s` draws from `stream`.
pub fn line_mask<'a>(
    p: &Plane,
    given: impl FnOnce(&str) -> Option<&'a [f32]>,
    stream: impl Fn() -> Result<Stream>,
) -> Result<Vec<f32>> {
    let (d, h) = p.shape;
    let acs = |n: usize| ((n as f64 * p.center_fraction) as usize).max(1);
    let (az, ay) = (acs(d), acs(h));
    let columns = centred(h, ay);
    let mut block = vec![0f32; d * h];
    for k in centred(d, az) {
        block[k * h + columns.start..k * h + columns.end].fill(1.0);
    }
    let free: Vec<usize> = (0..d * h).filter(|&i| block[i] == 0.0).collect();
    let n_outer = outer_count(az * ay, p.target);
    let mut mask = block.repeat(p.samples);
    if n_outer == 0 {
        return Ok(mask);
    }
    let (name, per) = match p.weight {
        None => ("perm", free.len()),
        Some(_) => ("lines", n_outer),
    };
    let given = given(name);
    if given.is_some_and(|g| g.len() != p.samples * per) {
        return Err(Error::Value(format!(
            "draw {name:?} needs {} x {per} values",
            p.samples
        )));
    }
    let weights: Vec<f64> = p
        .weight
        .map_or_else(Vec::new, |w| free.iter().map(|&i| w[i]).collect());
    for (s, m) in mask.chunks_mut(d * h).enumerate() {
        // Line indices: the owner's picks (`lines`), or positions in the free pool mapped to them.
        let line = |i: usize| free.get(i).copied().unwrap_or(d * h);
        let picks: Vec<usize> = match (given, p.weight) {
            (Some(g), w) => {
                let g = g[s * per..(s + 1) * per].iter().map(|&x| x as usize);
                match w {
                    None => g.map(line).collect(),
                    Some(_) => g.collect(),
                }
            }
            (None, w) => {
                let mut o = vec![0u64; per];
                let stream = stream()?;
                match w {
                    None => stream.permutation_into(s as u64, &mut o)?,
                    Some(_) => stream.sample_weighted_into(s as u64, &weights, &mut o)?,
                }
                o.iter().map(|&x| line(x as usize)).collect()
            }
        };
        for &l in picks.iter().take(n_outer) {
            match m.get_mut(l).filter(|v| **v == 0.0) {
                Some(v) => *v = 1.0,
                None => {
                    return Err(Error::Value(format!(
                        "draw {name:?} must pick {n_outer} distinct lines outside the ACS block"
                    )));
                }
            }
        }
    }
    Ok(mask)
}
