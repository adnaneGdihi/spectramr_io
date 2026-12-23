//! The 2-D non-uniform FFT of the data plane (gridding with a Kaiser-Bessel window), the one
//! NUFFT for `NonCartesianSimulationTransform`, `MRFSpiralTrajectorySimulation` and, later, the
//! `offres_blur_noncartesian` degradation and the ISMRMRD non-Cartesian reconstruction.
//!
//! Operator (the owners' `torchkbnufft` `KbNufft` / `KbNufftAdjoint`, `norm=None`): for a
//! trajectory `k_j` in radians per voxel (`(2, M)`, row 0 on image axis 0),
//! `y_j = sum_n x_n exp(-i k_j . (n - N / 2))` and its exact adjoint. Algorithm: divide by the
//! window's Fourier transform (apodisation), place the image centred on a `2 N` grid, unnormalised
//! DFT (`kernels::fft`, `Conv::Plain`), interpolate each sample from its `J x J` neighbourhood
//! with the window `psi` (`window`); the adjoint runs the transposes in reverse, its inverse DFT
//! being the forward DFT of the conjugate. The owners' parameters: `J = 6`, grid `2 N`,
//! `kbwidth = 2.34` (`alpha = 14.04`), order 0. The window is evaluated directly once per
//! trajectory (`plan`), not read from a table. Pipe-Menon density compensation iterates
//! `w /= |G G^H w|` on the grid without a DFT, with the phase the owners' tables carry
//! (`dcf`).
//!
//! Equivalence: allclose. Against the exact non-uniform DFT the error is the window's truncation
//! (and float32 rounding); against `torchkbnufft`, which interpolates a 1024x oversampled table
//! and has its own apodisation, the difference is bounded by the two operators' errors against
//! the exact DFT; `native/README.md` states the measured numbers. float32 / complex64 only:
//! callers narrow float64 first, as the owners' `.float()` / `complex64` do.
//!
//! Parallel scheme: the forward gather is split over fixed runs of samples; the adjoint scatter
//! over fixed bands of grid rows, each band visiting the samples that reach it in the plan's
//! fixed order (first row, then index), so every grid cell sums in one order and the bytes do not
//! depend on the thread count; the DFT is `kernels::fft`'s, bitwise at any count. Scoped threads
//! only (fork-safe); one item runs on all threads, items one after another; small calls inline.
//! SIMD: none of our own; the gather and scatter address wrapped, data-dependent cells and the
//! DFT uses rustfft's run-time dispatch.
//!
//! Peak memory: `output + grid + fft scratch + plan` with grid `= 8 K0 K1` bytes, scratch `<= 8
//! K0 K1` (the column pass's copy when threaded), plan `= M (12 + 8 J) + 4 (K0 + N0 + N1)` bytes
//! (`Plan::bytes`), and while it is built the per-run taps and their joined copy coexist, `M (8 +
//! 8 J)` more. Density compensation adds `16 M J + 8 K0 K1` (complex taps and its own grid).
//! The Toeplitz normal operator (`toeplitz`) holds `8 (2 N0)(2 N1)` bytes; its build and apply
//! costs are in its module doc.

pub mod dcf;
pub mod ops;
pub mod plan;
pub mod spread;
pub mod toeplitz;
mod toeplitz_mix;
pub mod toeplitz_tiles;
pub mod window;

pub use dcf::{Prefixes, pipe_dcf_into, pipe_dcf_prefixes_into};
pub use ops::{adjoint_into, forward_into, image_to_grid};
pub use plan::{Geometry, Plan};
pub use spread::interp_at;
pub use toeplitz::{Toeplitz, apply_khat_into};
pub use window::Window;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_dcf;
#[cfg(test)]
mod tests_toeplitz;
