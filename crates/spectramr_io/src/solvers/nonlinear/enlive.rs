//! `enlive`: nlinv with two or three image and map sets (Holme 2019). The sets' images start
//! different (1, then ramps), so which part of the object each takes does not hang on rounding;
//! after every Newton step each set's `c^` is made orthogonal to the earlier ones, as in BART.

use super::super::meta::*;
use super::super::methods::{Inputs, Record};
use super::super::params::{Default, Must, ParamSpec, Params};
use super::super::space::{Coils, Lead};
use super::nlinv::{self, EXIT, NEWTON, no_maps};
use crate::core::error::{Error, Result};
use crate::sample::args::Ty;

const SETS: &[ParamSpec] = &[ParamSpec {
    name: "sets",
    ty: Ty::Int,
    default: Default::Int(2),
    must: Must::AtLeast(2.0),
    doc: "Image and coil map sets solved together, 2 or 3.",
}];

const IMAGES: OutputSpec = OutputSpec {
    dims: &[Dim::Count("sets"), Dim::Plane],
    ..IMAGE
};

const MAPS: OutputSpec = OutputSpec {
    name: "maps",
    real: false,
    unit: "",
    dims: &[Dim::Count("sets"), Dim::Coils, Dim::Plane],
};

/// The fit `sum_j rho_j c_jc` over the sets, root-sum-of-squares over coils, as BART combines.
const COMBINED: OutputSpec = OutputSpec {
    name: "coil_rss",
    real: true,
    dims: &[Dim::Plane],
    ..IMAGE
};

pub static META: SolverMeta = SolverMeta {
    name: "enlive",
    doc: "ENLIVE: nlinv with several image and map sets, for data one map per coil cannot \
          explain. Prefer nlinv otherwise: the sets start at fixed images, and what the later \
          starts leave behind made it worse on single-map data (error 0.090 against 0.055 on a \
          phantom; 0.133 against 0.080 on an M4Raw slice at 11 steps, level at the default 8).",
    citation: "Holme et al., Sci Rep 9:3034 (2019)",
    tier: 3,
    outputs: &[IMAGES, MAPS, COMBINED],
    params: &[NEWTON, SETS, EXIT],
    refuse: |s, p| {
        no_maps("enlive", s.maps)?;
        let sets = p.count("sets")?;
        if sets > 3 {
            return Err(Error::Value(format!(
                "enlive: sets must be 2 or 3, got {sets}"
            )));
        }
        Ok(())
    },
    ..nlinv::META
};

pub fn run<S: super::super::Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let sets = p.count("sets")?;
    let (hw, data) = (i.coils.grid.plane(), i.coils.data());
    let images = sets * hw;
    let mut basis = s.vector((sets - 1) * data)?;
    let mut coef = s.vector(2 * (sets - 1))?;
    let mut coils = s.vector(data)?;
    let size2 = s.scalars(0.0)?;
    let active = s.scalars(1.0)?;
    let mut orthogonal = |s: &S, u: &mut S::Vector| {
        for m in 1..sets {
            s.part((u, images + (m - 1) * data), (&mut coils, 0), data)?;
            s.dot(&coils, &coils, &size2)?;
            s.keep(&coils, &size2, (&mut basis, m - 1))?;
            s.part((u, images + m * data), (&mut coils, 0), data)?;
            s.remove((&basis, m), &active, &mut coils, &mut coef)?;
            s.part((&coils, 0), (u, images + m * data), data)?;
        }
        Ok(())
    };
    let coils_of = i.coils;
    nlinv::invert(s, i, p, sets, &mut orthogonal, out, rec)?;
    let dims = Coils {
        sets,
        maps: Lead {
            items: coils_of.grid.items,
            frames: 1,
        },
        ..coils_of
    };
    let single = Coils { sets: 1, ..dims };
    let (mut fit, mut power) = (s.vector(data)?, s.vector(hw)?);
    let [image, maps, combined] = out else {
        return Err(Error::Runtime("enlive takes three outputs".into()));
    };
    s.expand(&dims, maps, image, &mut fit)?;
    s.combine(&single, &fit, &fit, &mut power)?;
    s.fill(1.0, combined)?;
    s.rss(&power, false, combined)
}
