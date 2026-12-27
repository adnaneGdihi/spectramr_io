//! k-space undersampling masks of the data layer, as pure kernels on `u8` buffers (1 sampled).
//!
//! Owners ported: the accelerator families of `infrastructure/physics/sampling/accelerators/`
//! (`family.rs`, `points.rs`, `lines.rs`), the static `MaskGenerator` line, trajectory and SLE
//! masks (`line_sets.rs`, `traj.rs`, `sle.rs`), the loader's `PhysicsInformedMasking` lines
//! (`line_sets.rs`), the repetition pair of `complementary_rep_masking` (`rep.rs`) and the
//! cold-diffusion first-drop map (`rank.rs`) and the 4D-flow k-t mask (`kt.rs`). Poisson-disc
//! masks are `poisson`.
//!
//! Equivalence: every geometry is bitwise the owner's given the owner's random draws, which the
//! callers inject (rankings, permutations, trajectory coordinates). The draws made here from a
//! `rng::Stream` match the owners in distribution only (Philox, not torch's or NumPy's MT19937),
//! and where torch sorts with ties (`argsort(descending=True)` leaves the tie order unspecified)
//! the Rust draw breaks ties by index. Budgets, ACS widths and achieved accelerations follow the
//! owners' rounding exactly (`rules.rs`: Python's half-to-even `round`, `int` truncation, slicing).
//! Layout: a plane is row-major `(h, w)`; `rows = true` (the owners' `line_axis="y"`) puts lines
//! along dim -2. `schedule.rs` resolves `timestep -> fraction` and `timestep.rs` batches a family
//! over `(timestep, draw)`; the use of a mask inside `q_sample` stays in torch.
//!
//! Peak memory per plane: the output, an `int64` ranking of the bins (8 bytes per bin), a float32
//! radius grid and, for weighted draws, the `16 bytes`-per-candidate key table. A batch runs one
//! plane per item on scoped threads; item `b` draws index `first + b`, so a batch is bitwise the
//! same at any thread count.

pub mod band_lines;
pub mod bernoulli;
pub mod budget;
pub mod device_family;
pub mod family;
pub mod family_draw;
pub mod family_table;
pub mod generator;
pub mod kt;
pub mod lattice;
pub mod learned;
pub mod line_draw;
pub mod line_sets;
pub mod lines;
pub mod loader;
pub mod names;
pub mod plane_lines;
pub mod points;
pub mod poisson;
pub mod poisson_disk;
pub mod rank;
pub mod rep;
pub mod rep_draw;
pub mod rep_partial;
pub mod rules;
pub mod schedule;
pub mod sle;
pub mod spec;
pub mod spoke_cover;
pub mod timestep;
pub mod traj;
pub mod traj_family;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_budget;
#[cfg(test)]
mod tests_device_family;
#[cfg(test)]
mod tests_dist;
#[cfg(test)]
mod tests_families;
#[cfg(test)]
mod tests_kt;
#[cfg(test)]
mod tests_learned;
#[cfg(test)]
mod tests_pf;
#[cfg(test)]
mod tests_spoke_cover;
#[cfg(test)]
mod tests_t;
#[cfg(test)]
mod tests_t_plant;
#[cfg(test)]
mod tests_traj_sincos;

use super::core::error::{Error, Result};
use super::core::scoped_par;
use super::rng::Stream;
use family::Family;

/// `out` `(b, h, w)`: item `k` is `family`'s mask for draw `first + k` of `stream`.
pub fn batch_into(
    family: &Family,
    h: usize,
    w: usize,
    stream: &Stream,
    first: u64,
    out: &mut [u8],
    threads: usize,
) -> Result<()> {
    let plane = h * w;
    if plane == 0 || !out.len().is_multiple_of(plane) {
        return Err(Error::Value(format!(
            "{} mask bins are not whole {h}x{w} planes",
            out.len()
        )));
    }
    scoped_par::try_for_each_run(out, plane, threads, |start, run| -> Result<()> {
        for (k, m) in run.chunks_exact_mut(plane).enumerate() {
            let d = family.draw(h, w, stream, first + (start + k) as u64)?;
            family.mask_into(h, w, &d, m)?;
        }
        Ok(())
    })
}
