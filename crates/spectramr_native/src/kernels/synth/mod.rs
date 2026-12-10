//! The arithmetic of the synthetic generators (RULING.md section 2.1: a generator is a source that
//! may sequence kernels because no measured data exists; the kernels live here): the analytic
//! 4D-flow phantom, the Gaussian random fields and the Burgers and Darcy solves. Each keeps its
//! owner's operation order and dtypes; the equivalence is stated per module.

pub mod burgers;
pub mod darcy;
pub mod flow_phantom;
pub mod grf;
