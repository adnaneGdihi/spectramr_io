//! `mrf_match_svd`: the matching of `mrf_match` in the leading singular subspace.

use super::mrf_match::{ARRAYS, CHUNK, check, matching};
use super::*;
use crate::sample::args::Ty;
use crate::solvers::check::Shape;
use crate::solvers::params::{Default, Must, ParamSpec, Params};

pub static META: SolverMeta = SolverMeta {
    name: "mrf_match_svd",
    needs_phase: PhaseNeed::AsModel,
    doc: "mrf_match after projecting atoms and voxels on the leading right singular vectors of \
          the dictionary. Exactly one of rank and energy; short fingerprints compress poorly.",
    citation: "McGivney et al., IEEE Trans Med Imaging 33:2311 (2014)",
    family: Family::Dictionary,
    workflows: &[Workflow::Fingerprinting],
    coupled: &["transient"],
    arrays: ARRAYS,
    outputs: &[
        OutputSpec {
            name: "parameters",
            real: true,
            unit: "as_table",
            dims: &[Dim::Of("table", 1), Dim::Plane],
        },
        OutputSpec {
            name: "m0",
            real: false,
            unit: "as_input",
            dims: &[Dim::Plane],
        },
        map("match", "ratio"),
        VALID,
        map("energy_kept", "ratio"),
    ],
    params: &[&[
        CHUNK,
        ParamSpec {
            name: "rank",
            ty: Ty::Maybe(&Ty::Int),
            default: Default::None,
            must: Must::AtLeast(2.0),
            doc: "Singular vectors kept, 2 to T; with one every atom ties.",
        },
        ParamSpec {
            name: "energy",
            ty: Ty::Maybe(&Ty::Number),
            default: Default::None,
            must: Must::Above(0.0),
            doc: "Keep the fewest singular vectors with this share of the energy, at most 1.",
        },
    ]],
    refuse,
    ..FIT
};

fn rule(p: &Params) -> Result<Compress> {
    let (rank, energy) = (p.maybe("rank")?, p.maybe("energy")?);
    match (rank, energy) {
        (Some(k), None) => Ok(Compress::Rank(k as usize)),
        (None, Some(e)) if e <= 1.0 => Ok(Compress::Energy(e)),
        _ => Err(Error::Value(format!(
            "mrf_match_svd: give exactly one of rank and energy (energy <= 1); got rank = \
             {rank:?}, energy = {energy:?}"
        ))),
    }
}

fn refuse(s: &Shape, p: &Params) -> Result<()> {
    check("mrf_match_svd", s, p)?;
    let t = s.coils.grid.frames;
    match rule(p)? {
        Compress::Rank(k) if k > t => Err(Error::Value(format!(
            "mrf_match_svd: rank = {k} exceeds the {t} samples"
        ))),
        _ => Ok(()),
    }
}

pub fn run<S: crate::solvers::Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    matching(s, &i, (p, rule(p)?), out)?;
    rec.done(s)
}
