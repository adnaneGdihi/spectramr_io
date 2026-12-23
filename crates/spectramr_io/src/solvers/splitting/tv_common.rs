//! The parameters every TV method declares and the term they build.

use super::super::params::{Default, Must, ParamSpec, Params};
use super::tv::Tv;
use crate::core::error::{Error, Result};
use crate::sample::args::Ty;
use crate::solvers::space::Space;

pub const TV: &[ParamSpec] = &[
    ParamSpec {
        name: "tv",
        ty: Ty::Text,
        default: Default::Text("isotropic"),
        must: Must::OneOf(&["isotropic", "anisotropic"]),
        doc: "isotropic: sum sqrt(|D_h x|^2 + |D_w x|^2); anisotropic: sum |D_h x| + |D_w x|.",
    },
    ParamSpec {
        name: "boundary",
        ty: Ty::Text,
        default: Default::Text("periodic"),
        must: Must::OneOf(&["periodic", "neumann"]),
        doc: "The difference at the last row and column: around to the first, or 0.",
    },
];

/// The term of a call, on images of `n` elements in `plane`.
pub fn tv<S: Space>(p: &Params, lam: S::Scalars, plane: (usize, usize), n: usize) -> Result<Tv<S>> {
    let isotropic = match p.text("tv")? {
        "isotropic" => true,
        "anisotropic" => false,
        other => return Err(Error::Value(format!("unknown tv {other:?}"))),
    };
    let neumann = match p.text("boundary")? {
        "periodic" => false,
        "neumann" => true,
        other => return Err(Error::Value(format!("unknown boundary {other:?}"))),
    };
    Ok(Tv::new(lam, plane, n, (isotropic, neumann)))
}
