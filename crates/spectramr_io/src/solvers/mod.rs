//! Gradient-free reconstruction: named methods composed of an algorithm, a linear operator and a
//! regulariser, each written once over a vector backend ([`space::Space`]) and so the same on the
//! host ([`space_cpu`]) and on CUDA (`backend/cuda/solvers`).
//!
//! The objective is `1/2 ||A x - y||^2 + R(x)` per item, complex64 vectors, float64 sums and
//! scalars. Every scalar is per item, so an item's result does not depend on its batch.
//!
//! # Layout
//! A vector is `(items, n)`. An item's image is `(frames, sets, h, w)` and its data
//! `(frames, coils, h, w)`: `items` are separate problems, `frames` (time, contrast) one problem.
//! A per-image method runs with `frames = 1` and every leading dim an item. A method that couples
//! time or contrast (low rank, temporal differences) declares `extra_axis: Coupled`: Python then
//! passes its last leading dim as `frames`, and its regulariser reads the vector as
//! `(frames, h, w)`. No trait changes.
//!
//! # Adding a part
//! | part | new file | shared files, one line appended to each |
//! |---|---|---|
//! | operator | `ops/<name>.rs`: [`ops::Operator`] | `ops/mod.rs` |
//! | regulariser | `reg/<name>.rs`: [`reg::Prox`], [`reg::Split`] or both | `reg/mod.rs` |
//! | algorithm | `algo/<name>.rs`: a state with `start` and `advance`, stopping by [`algo::stop::Gate`] | `algo/mod.rs` |
//! | method | `methods/<name>.rs`: `META` and `run` | the list in `methods/mod.rs`; a `solver:<name>` row in `backend/cuda/precision_table.rs` |
//! | backend operation | none: a method at the end of [`space::Space`] and of its two implementations, a kernel at the end of `mri.cu` or `vec.cu` | those, the kernel list in `backend/cuda/solvers/mod.rs`, `cubins.txt` (blessed) |
//! | scalar operation | none: the next number of [`space::Op`] | `types.rs`, `sv_map` in `vec.cu` |
//!
//! Python, the coverage table and the bindings need no edit for a new method: they read the
//! registry. A new input array is a field of [`methods::Inputs`], a [`meta::Input`] and a name in
//! `py/solvers.rs` and `solvers/call.py`.
//!
//! # Rules of a method
//! It takes every buffer before its loop (the CUDA workspace is measured by running the method on a
//! space where only allocation happens), never branches on a value it computed (`space.read` is for
//! an early exit), and reports through [`methods::Record`].
pub mod algo;
pub mod check;
mod cpu_loops;
pub mod meta;
pub mod methods;
pub mod ops;
pub mod params;
pub mod reg;
pub mod run_cpu;
pub mod space;
pub mod space_cpu;
mod types;

#[cfg(test)]
mod tests;
