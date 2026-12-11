//! Patch sampling and grid aggregation of the plane (`data/volumes/{samplers,weighted_samplers,
//! grid,aggregator}.py`), pure Rust on slices.
//!
//! - `weighted`: the admissible-centre box, the cleared cumulative weights the weighted samplers
//!   draw from (`rng::Stream::sample_cdf`) and `LabelSampler`'s label probabilities.
//! - `grid`: `GridSampler`'s patch locations.
//! - `aggregate`: `GridAggregator`'s crop-mode paste and average/Hann accumulation.
//!
//! Equivalence with the owner: the admissible box, the grid locations, the crop boxes and every
//! pasted or accumulated voxel are bitwise (float32 multiply then add, patches in order, no fused
//! multiply-add). Cumulative weights are a sequential float64 sum where NumPy sums pairwise, so
//! they agree to rounding; which voxel a draw picks is distribution-only (Philox, not torch).
//! Peak memory: `weighted::cumulative` writes a caller-owned `8 * X * Y * Z`-byte table;
//! `label_probability` returns `4 * X * Y * Z` bytes; the aggregator writes into the caller's output.

pub mod aggregate;
pub mod grid;
pub mod weighted;

#[cfg(test)]
mod tests;
