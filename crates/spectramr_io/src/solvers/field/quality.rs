//! Quality-guided phase unwrapping: whole turns added along the maximum spanning forest of the
//! voxels, strongest pairs first, which is where sequential region growing from any seed ends.

use super::unwrap::{RESIDUES, count};
use super::*;
use crate::sample::args::Ty;
use crate::solvers::params::{Default, Must, ParamSpec, Params};
use crate::solvers::space::per;

const REGIONS: OutputSpec = OutputSpec {
    name: "regions",
    ..RESIDUES
};

const BREAKS: OutputSpec = OutputSpec {
    name: "breaks",
    ..RESIDUES
};

const DOC: &str = "arg(data) plus whole turns: neighbours along the axes are joined strongest pair \
     first (the sum of their reliabilities), each pair less than half a turn apart, which leaves a \
     maximum spanning forest and so no order or seed to choose. Voxels where the mask or the data \
     is 0 are not read and come out 0. Each connected region is moved by whole turns to the mean \
     closest to 0: **the turns between two of the regions counted in regions are not known**. \
     Right only where neighbours on the path differ by less than half a turn; residues counts the \
     faces inside the mask whose wrapped differences do not close, and breaks the pairs of \
     neighbours the result leaves more than half a turn apart. The result is free of the \
     reliabilities only where breaks is 0: a loop around a hole of the mask has no face to count.";

const ROW: SolverMeta = SolverMeta {
    needs_phase: PhaseNeed::Complex,
    doc: DOC,
    algorithm: Algorithm {
        name: "maximum_spanning_forest",
        takes: Takes::Nothing,
    },
    required: &[],
    optional: &[Input::Mask],
    workflows: &[Workflow::Quantitative, Workflow::Flow],
    outputs: &[volume("phase", "rad"), RESIDUES, REGIONS, BREAKS],
    linear: false,
    params: &[&[ParamSpec {
        name: "reliability",
        ty: Ty::Text,
        default: Default::Text("second_difference"),
        must: Must::OneOf(&["second_difference", "magnitude"]),
        doc: "second_difference: 1 / the root mean square of the wrapped second differences \
              through the voxel. magnitude: |data|.",
    }]],
    ..FIELD
};

fn grow<S: crate::solvers::Backend>(
    s: &S,
    name: &str,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    one_channel(name, &i.coils)?;
    let g = i.coils.grid;
    let (d, z, root) = (dims(g), i.y.kspace()?, (&i.mask.0, i.mask.1));
    let n = voxels(d);
    if n > u32::MAX as usize / 3 {
        return Err(Error::Unsupported(format!(
            "{name}: {n} voxels, at most 2^32 / 3 in one volume"
        )));
    }
    let rule = match p.text("reliability")? {
        "magnitude" => Trust::Magnitude,
        _ => Trust::SecondDifference,
    };
    let (mut phi, mut trust, mut forest) = (s.vector(n)?, s.vector(n)?, s.vector(n)?);
    let mut pair = [s.vector(n)?, s.vector(n)?];
    s.wrapped_arg(z, &mut phi)?;
    s.trust(d, rule, (z, &mut phi), root, &mut trust)?;
    s.phase_forest(d, (&trust, &phi), &mut pair, &mut forest)?;
    let [a, b] = pair;
    let mut sums = [a, b, s.vector(n)?];
    s.turn(d, (&trust, &phi, &forest), &mut sums, &mut out[0])?;
    count(s, d, (z, &phi), root, g, &mut out[1])?;
    for k in 0..2 {
        let sum = total(s, g, &sums[k])?;
        s.pixel(Pixel::Set(per(&sum)), z, &mut out[2 + k])?;
    }
    rec.done(s)
}

pub mod unwrap_quality {
    use super::*;

    pub static META: SolverMeta = SolverMeta {
        name: "unwrap_quality",
        citation: "Herraez et al., Appl Opt 41:7437 (2002)",
        coupled: &[],
        blank_items: true,
        outputs: &[
            OutputSpec {
                name: "phase",
                real: true,
                unit: "rad",
                dims: &[Dim::Plane],
            },
            RESIDUES,
            REGIONS,
            BREAKS,
        ],
        ..ROW
    };

    pub fn run<S: crate::solvers::Backend>(
        s: &S,
        i: Inputs<S>,
        p: &Params,
        out: &mut [S::Vector],
        rec: &Record<S>,
    ) -> Result<()> {
        grow(s, "unwrap_quality", i, p, out, rec)
    }
}

pub mod unwrap_quality_3d {
    use super::*;

    pub static META: SolverMeta = SolverMeta {
        name: "unwrap_quality_3d",
        citation: "Abdul-Rahman et al., Appl Opt 46:6623 (2007)",
        ..ROW
    };

    pub fn run<S: crate::solvers::Backend>(
        s: &S,
        i: Inputs<S>,
        p: &Params,
        out: &mut [S::Vector],
        rec: &Record<S>,
    ) -> Result<()> {
        grow(s, "unwrap_quality_3d", i, p, out, rec)
    }
}
