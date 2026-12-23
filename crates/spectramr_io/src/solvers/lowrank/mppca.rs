//! `mppca`: patch denoising of an image series, keeping the principal components that rise above
//! the Marchenko-Pastur edge of the noise.

use super::Ops;
use super::shared::{FRAME, MULTI_FRAME, frames};
use super::tiles::Tiling;
use crate::core::error::Result;
use crate::sample::args::Ty;
use crate::solvers::algo::{Algorithm, Takes};
use crate::solvers::meta::*;
use crate::solvers::methods::{Inputs, Record};
use crate::solvers::params::{Default, Must, ParamSpec, Params};
use crate::solvers::space::{num, per};

const DIRECT: Algorithm = Algorithm {
    name: "direct",
    takes: Takes::Nothing,
};

const PARAMS: &[ParamSpec] = &[
    ParamSpec {
        name: "block",
        ty: Ty::Int,
        default: Default::Int(5),
        must: Must::AtLeast(2.0),
        doc: "Side of the square patches, cut down to the plane.",
    },
    ParamSpec {
        name: "shifts",
        ty: Ty::Text,
        default: Default::Text("all"),
        must: Must::OneOf(&["all", "none"]),
        doc: "all: the mean over every shift of the tiling (block^2 passes), which for sides that \
              are multiples of block is the sliding window. none: one pass.",
    },
];

const SERIES: OutputSpec = OutputSpec {
    name: "image",
    real: false,
    unit: "as_input",
    dims: &[Dim::Coupled, Dim::Plane],
};
const SIGMA: OutputSpec = OutputSpec {
    name: "sigma",
    real: true,
    unit: "as_input",
    dims: &[Dim::Plane],
};
const RANK: OutputSpec = OutputSpec {
    name: "rank",
    real: true,
    unit: "count",
    dims: &[Dim::Plane],
};

pub static META: SolverMeta = SolverMeta {
    name: "mppca",
    doc: "Marchenko-Pastur PCA denoising of an image series (..., E, H, W). sigma is the standard \
          deviation of the complex noise, rank the components kept, both averaged over the \
          patches that hold the pixel.",
    citation: "Veraart et al., NeuroImage 142:394 (2016)",
    family: Family::Direct,
    algorithm: DIRECT,
    operator: "identity",
    regularisers: &[],
    tier: 3,
    input_domain: Domain::Image,
    solve_domain: Domain::Image,
    output_domain: Domain::Image,
    trajectory: Trajectory::Cartesian,
    sampling: Sampling::Any,
    accel_limit: "none: the series is fully sampled",
    workflows: MULTI_FRAME,
    task: Task::Reconstruction,
    signal_model: None,
    voxelwise: false,
    coupled: FRAME,
    map_sets: Axis::One,
    required: &[],
    optional: &[],
    arrays: &[],
    outputs: &[SERIES, SIGMA, RANK],
    quality: &[],
    linear: false,
    convergence: Convergence::Direct,
    exact_prox: false,
    draws: false,
    params: &[PARAMS],
    refuse: |s, _| {
        frames("mppca", s)?;
        if s.coils.coils != 1 {
            return Err(crate::core::error::Error::Value(format!(
                "mppca: takes images (..., E, H, W), got {} coils",
                s.coils.coils
            )));
        }
        Ok(())
    },
};

pub fn run<S: Ops>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let (x, maps) = out.split_at_mut(1);
    let (sigma, rank) = maps.split_at_mut(1);
    let (x, sigma, rank) = (&mut x[0], &mut sigma[0], &mut rank[0]);
    let (g, y) = (i.coils.grid, i.y.kspace()?);
    let b = p.count("block")?;
    let tiles = Tiling::new(g.frames, (g.h, g.w), (b, b));
    let (down, across) = match p.text("shifts")? {
        "all" => tiles.block,
        _ => (1, 1),
    };
    let mut work = s.vector(s.svt_work(&tiles))?;
    let mut pass = s.vector(g.n())?;
    // The outputs may hold anything: zeroed, not scaled by 0.
    let none = s.scalars(0.0)?;
    for v in [&mut *x, &mut *sigma, &mut *rank] {
        s.blank(&none, v)?;
    }
    for shift in (0..down).flat_map(|r| (0..across).map(move |c| (r, c))) {
        let tiles = Tiling { shift, ..tiles };
        s.copy(y, &mut pass)?;
        s.mppca(&tiles, &mut work, &mut pass, (&mut *sigma, &mut *rank))?;
        s.axpby(num(1.0), &pass, num(1.0), x)?;
    }
    let mean = s.scalars(1.0 / (down * across) as f64)?;
    for v in [x, sigma, rank] {
        s.scale(per(&mean), v)?;
    }
    rec.done(s)
}
