//! `pars`: each missing sample from the samples within a k-space radius of it, with weights computed
//! from the coil maps instead of fitted on calibration lines. For the encoding `E` of the
//! neighbours and `e` of the missing sample of one coil, `w = e E^H (E E^H + lam)^-1`.

use super::KSPACE;
use super::Ops;
use super::noise::REDUCTION;
use super::stencil::{Plan, Room, grouped, map_gram, wrap};
use crate::core::error::{Error, Result};
use crate::solvers::algo::Algorithm;
use crate::solvers::check::Shape;
use crate::solvers::meta::*;
use crate::solvers::methods::{Inputs, Record, Stat};
use crate::solvers::params::{Default, Must, ParamSpec, Params, value};
use crate::solvers::space::{num, per, status};

use crate::sample::args::Ty;

pub(super) const LAM: ParamSpec = ParamSpec {
    name: "lam",
    ty: Ty::Number,
    default: Default::Number(0.01),
    must: Must::AtLeast(0.0),
    doc: "The ridge of each kernel's solve, lam ||G||_F / unknowns.",
};

const PARAMS: &[ParamSpec] = &[
    value(
        "kspace_radius",
        Default::Number(4.0),
        "The distance, in grid samples, within which a sample is a neighbour of a missing one.",
    ),
    LAM,
];

pub static META: SolverMeta = SolverMeta {
    name: "pars",
    doc: "Parallel MRI with a k-space radius: every missing sample of every coil is the \
          regularised least-squares combination of the samples of all coils within kspace_radius of \
          it, the weights computed from the coil maps. Any Cartesian mask, no calibration lines. \
          Sampled points are unchanged.",
    citation: "Yeh et al., Magn Reson Med 53:1383 (2005)",
    family: Family::KspaceInterp,
    algorithm: Algorithm::ADJOINT,
    operator: "kspace_radius_interpolation",
    regularisers: &[],
    tier: 3,
    input_domain: Domain::Kspace,
    solve_domain: Domain::Kspace,
    output_domain: Domain::Kspace,
    trajectory: Trajectory::Cartesian,
    sampling: Sampling::Any,
    accel_limit: "R <= coils; the radius must reach a sample from every missing point",
    workflows: RECONSTRUCTED,
    task: Task::Reconstruction,
    signal_model: None,
    needs_phase: PhaseNeed::Complex,
    magnitude_when: None,
    voxelwise: false,
    blank_items: false,
    coupled: &[],
    map_sets: Axis::One,
    required: &[Input::Mask, Input::Maps],
    optional: &[],
    arrays: &[],
    outputs: &[KSPACE],
    quality: &[
        REDUCTION,
        QualityReq::new("holes_without_sources", Limit::AtMost(0.0), holes),
    ],
    linear: true,
    convergence: Convergence::Direct,
    exact_prox: true,
    draws: false,
    params: &[PARAMS],
    refuse,
};

fn refuse(s: &Shape, p: &Params) -> Result<()> {
    if !s.maps {
        return Err(Error::Value("pars: requires maps".into()));
    }
    let (r, g) = (p.number("kspace_radius")?, s.coils.grid);
    if r < 1.0 || 2 * r as usize + 1 > g.h.min(g.w) {
        return Err(Error::Value(format!(
            "pars: kspace_radius must be at least 1 and its disc, {} samples wide, fit the {} x {} \
             plane, got {r}",
            2 * r as usize + 1,
            g.h,
            g.w
        )));
    }
    Ok(())
}

/// The offsets `(row, column)` within `radius` of a point, the point itself last.
fn disc(radius: f64) -> Vec<(isize, isize)> {
    let r = radius as isize;
    let near =
        |v: &(isize, isize)| *v != (0, 0) && ((v.0 * v.0 + v.1 * v.1) as f64) <= radius * radius;
    let all = (-r..=r).flat_map(|i| (-r..=r).map(move |j| (i, j)));
    all.filter(near).chain([(0, 0)]).collect()
}

/// The missing points of `mask` by which taps of `at` they see.
fn seen(
    mask: &[f32],
    (h, w): (usize, usize),
    at: &[(isize, isize)],
) -> Vec<(Vec<usize>, Vec<usize>)> {
    let missing = (0..h * w).filter(|&p| mask[p] == 0.0);
    grouped(missing.map(|p| {
        let (i, j) = ((p / w) as isize, (p % w) as isize);
        let on = |t: &usize| {
            let (y, x) = (i + at[*t].0, j + at[*t].1);
            let inside = (0..h as isize).contains(&y) && (0..w as isize).contains(&x);
            inside && mask[y as usize * w + x as usize] != 0.0
        };
        ((0..at.len() - 1).filter(on).collect(), p)
    }))
}

fn holes(l: &Look) -> f64 {
    let Ok(r) = l.params.number("kspace_radius") else {
        return f64::NAN;
    };
    let found = seen(l.mask, l.plane, &disc(r));
    let empty = found.iter().filter(|v| v.0.is_empty());
    empty.map(|v| v.1.len()).sum::<usize>() as f64
}

pub fn run<S: Ops>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let (x, c) = (&mut out[0], i.coils);
    let (plane, hw) = ((c.grid.h, c.grid.w), c.grid.plane());
    let (y, lam) = (i.y.kspace()?, p.number("lam")?);
    let maps = (i.maps.as_ref()).ok_or_else(|| Error::Value("pars: requires maps".into()))?;
    s.copy(y, x)?;
    s.weigh(&c, (&i.mask.0, i.mask.1), x)?;
    // The channels are the coils and a uniform one, which nothing here reads.
    let (at, n) = (disc(p.number("kspace_radius")?), c.coils + 1);
    let place = |k: usize| (k * hw) as isize;
    let columns: Vec<u32> = (at.iter())
        .flat_map(|v| (0..n).map(move |k| wrap(v.0 * plane.1 as isize + v.1 + place(k))))
        .collect();
    let masks = i.mask.1.items;
    let mut plans = Vec::with_capacity(masks);
    for mask in i.geometry.chunks(hw).take(masks) {
        let outs = (0..c.coils).map(|k| wrap(place(k))).collect();
        let mut plan = Plan::new(columns.clone(), outs);
        for (taps, points) in seen(mask, plane, &at) {
            if !taps.is_empty() {
                let sources = (taps.iter()).flat_map(|t| (0..c.coils).map(move |k| t * n + k));
                let targets = (0..c.coils).map(|k| (at.len() - 1) * n + k);
                plan.push(sources, targets, points.into_iter());
            }
        }
        plans.push(plan);
    }
    let state = s.scalars(status::CONVERGED)?;
    let mut room = Room::new(s, &plans.iter().collect::<Vec<_>>())?;
    map_gram(s, (n, plane), &at, (maps, c.maps.items), &mut room.gram)?;
    for (m, plan) in plans.iter().enumerate().filter(|v| v.1.sys.count() > 0) {
        let items = if masks == 1 {
            0..c.grid.items
        } else {
            m..m + 1
        };
        room.fill(s, plan, items, (y, lam), x, &state)?;
    }
    rec.put(s, Stat::Status, per(&state))?;
    rec.put(s, Stat::Iterations, num(0.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_disc_is_round_and_ends_at_its_centre() {
        assert_eq!(disc(1.0).len(), 5);
        assert_eq!(disc(1.5).len(), 9);
        assert_eq!(disc(2.0).len(), 13);
        assert_eq!(disc(2.0).last(), Some(&(0, 0)));
    }

    #[test]
    fn points_are_grouped_by_the_samples_they_see() {
        let mask: Vec<f32> = (0..48)
            .map(|e| f32::from(u8::from(e % 8 % 2 == 0)))
            .collect();
        let at = disc(1.0);
        let found = seen(&mask, (6, 8), &at);
        // Both neighbours, or the left one alone in the last column.
        assert_eq!(found.len(), 2);
        assert_eq!(found[0].1.len() + found[1].1.len(), 24);
        let left = found[1].0.iter().map(|&t| at[t]).collect::<Vec<_>>();
        assert_eq!((left, found[1].1.len()), (vec![(0, -1)], 6));
    }
}
