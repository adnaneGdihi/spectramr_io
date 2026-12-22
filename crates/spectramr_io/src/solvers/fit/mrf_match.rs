//! `mrf_match` and `mrf_match_svd`: dictionary matching by the maximum normalised inner product.

use super::*;
use crate::sample::args::Ty;
use crate::solvers::check::Shape;
use crate::solvers::params::{Default, Must, ParamSpec, Params};

pub(super) const CHUNK: ParamSpec = ParamSpec {
    name: "chunk",
    ty: Ty::Int,
    default: Default::Int(4096),
    must: Must::AtLeast(1.0),
    doc: "Atoms of one matrix product, at most 65536; sets the device workspace.",
};

pub(super) const ARRAYS: &[ArraySpec] = &[
    ArraySpec {
        name: "dictionary",
        real: false,
        rank: 2,
        unit: "",
        required: true,
        doc: "The atoms (N, T).",
    },
    ArraySpec {
        name: "table",
        real: true,
        rank: 2,
        unit: "as the columns are given",
        required: true,
        doc: "The parameters (N, P) of the atoms.",
    },
];

pub(super) const OUTPUTS: &[OutputSpec] = &[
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
];

pub static META: SolverMeta = SolverMeta {
    name: "mrf_match",
    doc: "The atom of the largest |<d, x>| / ||d|| along the transient axis, ties to the lowest \
          index; parameters are its row of the table, m0 = <d, x> / ||d||^2, match = |<d, x>| / \
          (||d|| ||x||).",
    citation: "Ma et al., Nature 495:187 (2013)",
    family: Family::Dictionary,
    workflows: &[Workflow::Fingerprinting, Workflow::Quantitative],
    coupled: &["transient"],
    arrays: ARRAYS,
    outputs: OUTPUTS,
    params: &[&[CHUNK]],
    refuse,
    ..FIT
};

fn refuse(s: &Shape, p: &Params) -> Result<()> {
    check("mrf_match", s, p)
}

pub(super) fn check(method: &str, s: &Shape, p: &Params) -> Result<()> {
    let t = s.coils.grid.frames;
    let (d, table) = (s.array("dictionary"), s.array("table"));
    let fits = d.zip(table).is_some_and(|(d, q)| d[1] == t && d[0] == q[0]);
    if !fits || s.coils.coils != 1 || t > MAX_T || p.count("chunk")? > 65536 {
        return Err(Error::Value(format!(
            "{method}: needs an image series (..., T, H, W) with T <= {MAX_T}, a dictionary (N, \
             T), a table (N, P) and chunk <= 65536; got T = {t}, {} coil(s), dictionary {d:?}, \
             table {table:?}",
            s.coils.coils
        )));
    }
    Ok(())
}

pub(super) fn matching<S: Ops>(
    s: &S,
    i: &Inputs<S>,
    (p, compress): (&Params, Compress),
    out: &mut [S::Vector],
) -> Result<()> {
    let missing = || Error::Value("matching requires a dictionary and a table".into());
    let (dictionary, d) = i.complex("dictionary").ok_or_else(missing)?;
    let (table, q) = i.real("table").ok_or_else(missing)?;
    let g = i.coils.grid;
    let job = Match {
        samples: g.frames,
        atoms: d[0],
        columns: q[1],
        h_w: g.plane(),
        chunk: p.count("chunk")?.min(d[0]),
        compress,
    };
    let mut planes = s.vector(job.planes() * g.plane())?;
    s.dict_match(&job, (dictionary, table), i.y, &mut planes)?;
    s.unstack(g.plane(), &planes, out)
}

pub fn run<S: crate::solvers::Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    matching(s, &i, (p, Compress::None), out)?;
    done(s, rec)
}
