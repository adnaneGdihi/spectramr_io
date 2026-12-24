//! Seeds and random streams of the data plane (SPEC-DATA-PLANE-001 §6).
//!
//! `seed`: the one seed derivation, byte-identical to `spectramr.core.seeding._hash`.
//! `stream`: a named counter-based Philox stream and its bulk distributions.
//! `draw`: bounded integers, permutations and weighted sampling without replacement.
//! `scope`: the draw key and the seeds a sample's draws take from it.
//! `id`: the one spelling of every draw's key (`DrawId`); nothing outside `rng` derives a seed.
//! `torch_perm`: torch's seeded CPU `randperm`, bitwise, for owners that fix a torch seed.
//! `pyrandom`: CPython's seeded `random.Random` shuffle, bitwise, for owners that shuffle by it.
//! `torch_normal`: torch's seeded CPU complex `randn`, bitwise, on the same engine.
//!
//! Equivalence: `derive_seed` is bitwise to Python. The draws are distribution-only against
//! torch/NumPy generators; their own layout is fixed (documented in `stream.rs`, pinned by tests).
//! Nothing here allocates per draw except weighted sampling (one key table per call) and nothing
//! starts a thread: callers parallelise by splitting the draw range, which cannot change a value.

pub mod draw;
pub mod id;
mod mt19937;
pub mod normal;
pub mod normal64;
pub mod pyrandom;
pub mod replay;
mod replay_shapes;
mod replayable;
pub mod scope;
pub mod seed;
pub mod stream;
pub mod torch_normal;
pub mod torch_perm;

pub use id::DrawId;
pub use seed::{Item, derive_seed};
pub use stream::Stream;

#[cfg(test)]
mod seed_golden_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_dist;
#[cfg(test)]
mod tests_domains;
#[cfg(test)]
mod tests_draw;
#[cfg(test)]
mod tests_pyrandom;
#[cfg(test)]
mod tests_replay;
#[cfg(test)]
mod tests_tokens;
#[cfg(test)]
mod tests_torch_normal;
