//! Iterative algorithms, each ONE generic function over [`Space`](super::space::Space), an operator
//! and a regulariser. Nothing here knows which backend runs.
//!
//! A lane adds an algorithm as one file here plus its `mod` line. The file takes its buffers from
//! the space before the loop, drives stopping through [`stop::Gate`] and keeps the solution in the
//! caller's `x`.

pub mod cg;
pub mod fista;
pub mod power;
pub mod stop;
