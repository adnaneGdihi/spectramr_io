//! Variable-density Poisson-disc masks, batched. Port of `variable_density_poisson_disc`
//! (`infrastructure/physics/sampling/mask_generator/poisson.py`) and of the per-item draw
//! `_draw_poisson` (`data/transforms/rep_mask_patterns.py`). `src/` calls `poisson_disc` (batch 1,
//! inline) under `SPECTRAMR_POISSON_MASK_BACKEND=native_philox`; default `python`. A batch runs
//! on scoped threads (`scoped_par`, sized by `RAYON_NUM_THREADS`), never the global rayon pool:
//! masks are drawn in DataLoader workers, and a pool inherited across `fork` has no threads.
//! Contract kept from Python:
//! - Inputs: `(H, W)` bool grids; masks are `(H, W)` bool, one per sample.
//! - Density: `rho = min(1, hypot((y - H//2)/(H/2), (x - W//2)/(W/2)))`; each bin carries the
//!   quarter-bin radius `q = round_half_even(4 * radius * (1 + slope * rho))`, so the exclusion
//!   radius grows from `radius` at DC to `radius * (1 + slope)` at the edge, density ~ `1/r^2`.
//! - Distance rule (random sequential adsorption to saturation): bins are visited once in a
//!   uniform random order; a bin is kept unless it lies inside the disc `16 d^2 < q_j^2` of an
//!   earlier kept bin `j`. Order-free consequence: every kept pair has `16 d^2 >= min(q_i, q_j)^2`.
//! - Acceleration and centre: `allowed = support & !calib`, `need = count - |calib|`; the
//!   saturated set is trimmed to a uniform `need`-subset or, when short, topped up uniformly
//!   from `allowed` (top-up bins ignore the discs), then `calib` is added. So `|mask| == count`
//!   exactly, `calib` is fully sampled and the achieved R is `|support| / count`.
//! - `radius` is the caller's; [`bisect_radius`] is Python's bisection on a fixed Philox stream.
//!
//! Where this differs: the RNG is Philox4x32-10 keyed by `(seed, sample_index)`, not torch, so
//! masks match Python in distribution only. Python validates nothing; here a bad radius or slope,
//! `calib` outside `support`, `count <= |calib|` and `count > |support|` raise.

mod batch;
mod mask;
mod radius;
mod sampler;

pub use batch::{draw_batch_into, saturate_batch_into};
pub use mask::MaskProblem;
pub use radius::bisect_radius;
#[cfg(test)]
use sampler::half_width;
pub use sampler::{Geometry, check_params, quantised_radius};

#[cfg(test)]
#[path = "poisson_tests.rs"]
mod tests;
