//! `sense_unfold`: Cartesian SENSE on a uniform lattice. The zero-filled image is `R` shifted copies
//! of every coil image, so each set of `R` pixels is one small weighted least-squares problem, and
//! the same matrix gives its g-factor.

use super::super::algo::Algorithm;
use super::super::meta::*;
use super::super::params::Params;
use super::super::space::{Space, num, status};
use crate::core::error::{Error, Result};
use crate::solvers::methods::{Inputs, Record, Stat};
use std::ops::Range;

/// The most coils and the highest acceleration of the fixed-size device kernel.
pub const MAX_COILS: usize = 32;
pub const MAX_R: usize = 8;

/// The lattice of one mask: every `r`-th line from the residue `q` of the frequency.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lattice {
    pub coils: usize,
    pub plane: (usize, usize),
    pub r: usize,
    /// The sampled frequencies are `q` modulo `r`.
    pub q: usize,
    /// Lines are rows (undersampled along `h`), otherwise columns.
    pub rows: bool,
}

/// The backend's part: from the coil images of the zero-filled data, the image and the g-factor.
pub trait Ops: Space {
    #[allow(clippy::too_many_arguments)]
    fn unfold(
        &self,
        lattice: &Lattice,
        items: Range<usize>,
        maps: (&Self::Vector, usize),
        aliased: &Self::Vector,
        image: &mut Self::Vector,
        g: &mut Self::Vector,
    ) -> Result<()>;
}

/// The lattice of a `(h, w)` mask, or why it is none.
fn lattice(mask: &[f32], (h, w): (usize, usize), coils: usize) -> Result<Lattice> {
    let refused = |why: String| Err(Error::Value(format!("sense_unfold: {why}")));
    if mask.iter().any(|&v| v != 0.0 && v != 1.0) {
        return refused("the mask must be 0 or 1".into());
    }
    let columns = mask.chunks(w).all(|row| row == &mask[..w]);
    let rows = mask.chunks(w).all(|row| row.iter().all(|&v| v == row[0]));
    if !columns && !rows {
        return refused("the mask is not whole lines; use cg_sense".into());
    }
    // A full plane is both: R = 1 either way.
    let along_rows = !columns;
    let n = if along_rows { h } else { w };
    let at = |k: usize| mask[if along_rows { k * w } else { k }] != 0.0;
    let count = (0..n).filter(|&k| at(k)).count();
    let Some(first) = (0..n).find(|&k| at(k)) else {
        return refused("the mask samples nothing".into());
    };
    let r = n / count;
    if count * r != n || (0..n).any(|k| at(k) != (k % r == first % r)) {
        return refused(format!(
            "needs every R-th of {n} lines and no others, with R dividing {n}; calibration lines \
             or an irregular mask need cg_sense"
        ));
    }
    if r > coils || r > MAX_R || coils > MAX_COILS {
        return refused(format!(
            "R = {r} with {coils} coils; needs R <= coils <= {MAX_COILS} and R <= {MAX_R}"
        ));
    }
    Ok(Lattice {
        coils,
        plane: (h, w),
        r,
        q: (first + r * n - n / 2) % r,
        rows: along_rows,
    })
}

pub static META: SolverMeta = SolverMeta {
    name: "sense_unfold",
    doc: "Cartesian SENSE: unfolds the aliased coil images of a uniform lattice, a small weighted \
          least-squares solve per set of pixels, and returns the g-factor map of the same matrices. \
          Every R-th line and no others; a set without a map is 0.",
    citation: "Pruessmann et al., Magn Reson Med 42:952 (1999)",
    family: Family::Direct,
    algorithm: Algorithm::ADJOINT,
    operator: "sense_alias_sets",
    regularisers: &[],
    tier: 3,
    input_domain: Domain::Kspace,
    solve_domain: Domain::Image,
    output_domain: Domain::Image,
    trajectory: Trajectory::Cartesian,
    sampling: Sampling::Uniform,
    accel_limit: "R <= coils, at most 8",
    workflows: RECONSTRUCTED,
    task: Task::Reconstruction,
    signal_model: None,
    voxelwise: false,
    coupled: &[],
    map_sets: Axis::One,
    required: &[Input::Mask, Input::Maps],
    optional: &[],
    arrays: &[],
    outputs: &[
        OutputSpec {
            name: "image",
            real: false,
            unit: "as_input",
            dims: &[Dim::Plane],
        },
        OutputSpec {
            name: "gfactor",
            real: true,
            unit: "1",
            dims: &[Dim::Plane],
        },
    ],
    quality: &[],
    linear: true,
    convergence: Convergence::Direct,
    exact_prox: true,
    draws: false,
    params: &[],
    refuse,
};

fn refuse(s: &crate::solvers::check::Shape, _: &Params) -> Result<()> {
    if !s.maps {
        return Err(Error::Value("sense_unfold: requires maps".into()));
    }
    Ok(())
}

pub fn run<S: Ops>(
    s: &S,
    i: Inputs<S>,
    _: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let [image, g] = out else {
        return Err(Error::Runtime("sense_unfold: two outputs".into()));
    };
    let c = i.coils;
    let (hw, items) = (c.grid.plane(), c.grid.items);
    let plane = (c.grid.h, c.grid.w);
    let maps = i
        .maps
        .as_ref()
        .ok_or_else(|| Error::Value("sense_unfold: requires maps".into()))?;
    let masks = i.mask.1.items * i.mask.1.frames;
    let lattices: Vec<Lattice> = (i.geometry.chunks(hw).take(masks))
        .map(|mask| lattice(mask, plane, c.coils))
        .collect::<Result<_>>()?;
    let mut y = s.vector(c.data())?;
    s.copy(i.y.kspace()?, &mut y)?;
    s.weigh(&c, (&i.mask.0, i.mask.1), &mut y)?;
    let mut tmp = s.vector(c.data())?;
    s.fft2c(plane, true, &mut y, &mut tmp)?;
    for (m, l) in lattices.iter().enumerate() {
        let range = if masks == 1 { 0..items } else { m..m + 1 };
        s.unfold(l, range, (maps, c.maps.items), &y, image, g)?;
    }
    rec.put(s, Stat::Status, num(status::CONVERGED))?;
    rec.put(s, Stat::Iterations, num(0.0))
}
