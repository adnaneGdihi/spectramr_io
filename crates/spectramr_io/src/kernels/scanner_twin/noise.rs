//! Receiver noise: independent `N(0, noise_std^2)` on the real and imaginary part of every coil
//! sample. A draw is addressed by `(pass, coil, ky row, sample)`, so an undersampled file gets the
//! noise of the matching rows of the full scan, and the CUDA path draws the same values.

use super::{C32, Plan};
use crate::core::error::Result;
use crate::core::scoped_par;
use crate::rng::Stream;

/// Adds the noise of `seed` to `kspace` `(coil, line, nx)`.
pub fn add_noise(p: &Plan, kspace: &mut [C32], seed: u64, threads: usize) -> Result<()> {
    let (ny, nx) = p.matrix;
    let nl = p.lines.len();
    let nc = kspace.len() / (nl * nx);
    let stream = Stream::from_owner_seed(seed);
    let std = p.noise_std as f32;
    scoped_par::try_for_each_run(kspace, nx, threads, |first, run| -> Result<()> {
        let mut z = vec![0f32; 2 * nx];
        for (k, out) in run.chunks_mut(nx).enumerate() {
            let at = first + k;
            let (c, l) = (at / nl, at % nl);
            let start = ((p.passes[l] as usize * nc + c) * ny + p.rows[l] as usize) * nx;
            stream.fill_normal_f32(2 * start as u64, &mut z)?;
            for (v, z) in out.iter_mut().zip(z.as_chunks::<2>().0) {
                v.re += std * z[0];
                v.im += std * z[1];
            }
        }
        Ok(())
    })
}
