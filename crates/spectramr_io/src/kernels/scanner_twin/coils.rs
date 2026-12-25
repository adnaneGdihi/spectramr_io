//! Coil sensitivities of the scanner: the seeded smooth maps of `coils/maps_seeded.rs`, sampled
//! at object cells or pixel centres, or uniform maps when no seed is given. Unit RSS either way.

use super::{C32, Plan};
use crate::coils::maps_seeded::seeded_smooth_csm;
use crate::core::error::{Error, Result};
use crate::rng::Stream;

/// Largest coil count of one scan.
const MAX_COILS: usize = 64;

/// `(coil, h, w)` maps at the object cells (`fine`) or the acquired pixel centres.
pub fn coil_maps(
    p: &Plan,
    n_coils: usize,
    seed: Option<u64>,
    fine: bool,
    threads: usize,
) -> Result<Vec<C32>> {
    if !(1..=MAX_COILS).contains(&n_coils) {
        return Err(Error::Value(format!(
            "n_coils must be 1..={MAX_COILS}, got {n_coils}"
        )));
    }
    let (ny, nx) = p.matrix;
    let (h, w) = if fine { p.g.cells } else { p.matrix };
    let Some(seed) = seed else {
        let v = (1.0 / n_coils as f64).sqrt() as f32;
        return Ok(vec![C32::new(v, 0.0); n_coils * h * w]);
    };
    // Positions scaled to [-1, 1] across the field of view.
    let axis = |len: usize, n: usize| -> Vec<f32> {
        (0..len)
            .map(|j| {
                let pos = if fine {
                    p.position(j, n)
                } else {
                    (j as f64 - (n / 2) as f64) / n as f64
                };
                (2.0 * pos) as f32
            })
            .collect()
    };
    let mut u = vec![0f32; 8 * n_coils];
    Stream::from_owner_seed(seed).fill_uniform_f32(0, &mut u)?;
    seeded_smooth_csm(&u, &axis(h, ny), &axis(w, nx), threads)
}
