//! Lane: priors on one image beyond the convex L1 rows: hard thresholding ([`iht`]), constraint
//! sets ([`constrained_sense`]), smoothed L1 by nonlinear conjugate gradients ([`nlcg`], over [`smoothed`]) and the
//! random shifts of a wavelet penalty ([`cycled`]). Their backend operations belong to the
//! `splitting` and `dynamic` lanes.

mod constrained_sense;
pub mod cycled;
mod iht;
mod nlcg;
pub(super) mod smoothed;

super::methods::methods! {constrained_sense, iht, nlcg}

#[cfg(test)]
mod tests;
