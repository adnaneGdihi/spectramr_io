//! Lane: priors on one image beyond the convex L1 rows: hard thresholding ([`iht`]), constraint
//! sets ([`constrained_sense`]), smoothed L1 by nonlinear conjugate gradients ([`nlcg`]) and the
//! random shifts of a wavelet penalty ([`cycled`]). Their backend operations belong to the
//! `splitting` and `dynamic` lanes.

mod iht;

super::methods::methods! {iht}
