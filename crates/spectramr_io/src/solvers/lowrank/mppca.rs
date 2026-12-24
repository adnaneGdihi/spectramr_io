//! `mppca`: patch denoising of an image series, keeping the principal components that rise above
//! the Marchenko-Pastur edge of the noise.

use super::MAX_FRAMES;
use super::Ops;
use super::host::pixels;
use super::shared::{FRAME, MULTI_FRAME};
use super::tiles::Tiling;
use crate::core::error::{Error, Result};
use crate::sample::args::Ty;
use crate::solvers::algo::{Algorithm, Takes};
use crate::solvers::check::Shape;
use crate::solvers::meta::*;
use crate::solvers::methods::{Inputs, Record};
use crate::solvers::params::{Default, Must, ParamSpec, Params};
use crate::solvers::space::{Coils, Grid, Lead, num, per};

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
        doc: "Side of the square patches, cut down to the plane. Where a side is not a multiple of \
              it, the last patch of that side moves inward and the overlap is averaged.",
    },
    ParamSpec {
        name: "shifts",
        ty: Ty::Text,
        default: Default::Text("all"),
        must: Must::OneOf(&["all", "none"]),
        doc: "all: the mean over the shifts of the tiling, ceil(block / stride)^2 passes, which at \
              stride 1 and sides that are multiples of block is the sliding window. none: one pass.",
    },
    ParamSpec {
        name: "stride",
        ty: Ty::Int,
        default: Default::Int(1),
        must: Must::AtLeast(1.0),
        doc: "The step between the shifts of shifts=all, in pixels.",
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
    needs_phase: PhaseNeed::None,
    magnitude_when: None,
    voxelwise: false,
    blank_items: false,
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
    refuse,
};

/// Each patch decomposes its smaller side, which the block eigen-solver takes up to
/// [`MAX_FRAMES`]; 1024 frames are what one launch of the flipped Gram sums.
fn refuse(s: &Shape, p: &Params) -> Result<()> {
    let (g, b) = (s.coils.grid, p.count("block")?);
    let side = Tiling::new(g.frames, (g.h, g.w), (b, b)).side();
    if s.coils.coils != 1 {
        return Err(Error::Value(format!(
            "mppca: takes images (..., E, H, W), got {} coils",
            s.coils.coils
        )));
    }
    if !(2..=1024).contains(&g.frames) || side > MAX_FRAMES {
        return Err(Error::Value(format!(
            "mppca: takes 2 to 1024 images, and the smaller of their number and block^2 must be at \
             most {MAX_FRAMES}; got {} images and block {b}",
            g.frames
        )));
    }
    if g.h * g.w == 1 {
        return Err(Error::Value(
            "mppca: a 1 x 1 plane leaves patches of one pixel, whose one component cannot be \
             told from noise"
                .into(),
        ));
    }
    Ok(())
}

/// One over the number of blocks, of every shift and layer, that hold each pixel.
fn shares(shifted: &[Vec<Tiling>], plane: usize) -> Vec<f32> {
    let mut held = vec![0u32; plane];
    for t in shifted.iter().flatten() {
        let (down, across) = t.grid();
        for b in 0..down * across {
            pixels(t, (b / across, b % across)).for_each(|p| held[p] += 1);
        }
    }
    held.iter().map(|&n| 1.0 / n as f32).collect()
}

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
    let (down, across, stride) = match p.text("shifts")? {
        "all" => (tiles.block.0, tiles.block.1, p.count("stride")?),
        _ => (1, 1, 1),
    };
    let shifts: Vec<(usize, usize)> = (0..down)
        .step_by(stride)
        .flat_map(|r| (0..across).step_by(stride).map(move |c| (r, c)))
        .collect();
    let shifted: Vec<Vec<Tiling>> = (shifts.iter())
        .map(|&shift| Tiling { shift, ..tiles }.layers())
        .collect();
    let layered = shifted[0].len() > 1;
    // One work vector per layer: the layers have their own numbers of blocks.
    let side = tiles.side();
    let mut works = (shifted[0].iter())
        .map(|&layer| {
            s.vector(s.svt_work(&Tiling {
                frames: side,
                ..layer
            }))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut pass = s.vector(g.n())?;
    // The outputs may hold anything: zeroed, not scaled by 0.
    let none = s.scalars(0.0)?;
    for v in [&mut *x, &mut *sigma, &mut *rank] {
        s.blank(&none, v)?;
    }
    for layers in &shifted {
        for (layer, work) in layers.iter().zip(&mut works) {
            s.copy(y, &mut pass)?;
            s.mppca(layer, work, &mut pass, (&mut *sigma, &mut *rank))?;
            s.axpby(num(1.0), &pass, num(1.0), x)?;
            // What no block of the layer holds is still y: the sum of the changes leaves it out.
            if layered {
                s.axpby(num(-1.0), y, num(1.0), x)?;
            }
        }
    }
    if layered {
        let per_pixel = s.weights(&shares(&shifted, g.h * g.w))?;
        let c = i.coils;
        let maps = Coils {
            grid: Grid { frames: 1, ..g },
            ..c
        };
        s.weigh(&c, (&per_pixel, Lead::ONE), x)?;
        s.axpby(num(1.0), y, num(1.0), x)?;
        for v in [sigma, rank] {
            s.weigh(&maps, (&per_pixel, Lead::ONE), v)?;
        }
    } else {
        let mean = s.scalars(1.0 / shifts.len() as f64)?;
        for v in [x, sigma, rank] {
            s.scale(per(&mean), v)?;
        }
    }
    rec.done(s)
}
