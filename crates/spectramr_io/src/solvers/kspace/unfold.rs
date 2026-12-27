//! `unfold`: a series whose frames sample a shifting lattice of lines puts each alias of the object
//! at its own temporal frequency, where a filter removes it. In k-space that filter interpolates
//! every line over the frames, coil by coil, so one coil is enough.

use super::KSPACE;
use super::Ops;
use super::raster::{Raster, lattice};
use crate::core::error::{Error, Result};
use crate::sample::args::Ty;
use crate::solvers::algo::Algorithm;
use crate::solvers::check::Shape;
use crate::solvers::lowrank::Ops as Mix;
use crate::solvers::lowrank::shared::{FRAME, MULTI_FRAME, frames};
use crate::solvers::lowrank::temporal::matrix;
use crate::solvers::meta::*;
use crate::solvers::methods::{Inputs, Record};
use crate::solvers::params::{Default, Must, ParamSpec, Params, value};
use std::f64::consts::{PI, TAU};

const PARAMS: &[ParamSpec] = &[
    value(
        "stopband",
        Default::Number(0.1),
        "The full width, in cycles per frame, of the band removed about each alias's temporal \
         frequency. The object's own changes at those frequencies are lost with it.",
    ),
    ParamSpec {
        name: "transition",
        ty: Ty::Number,
        default: Default::Number(0.05),
        must: Must::AtLeast(0.0),
        doc: "The width, in cycles per frame, over which the filter rises to 1 on either side.",
    },
];

pub static META: SolverMeta = SolverMeta {
    name: "unfold",
    doc: "UNFOLD: every frame samples each R-th line from an offset that moves over the frames, \
          which turns the R - 1 aliases into signals at known temporal frequencies; a temporal \
          filter removes those bands. Works with one coil and reads no maps. The object must \
          change slowly at those frequencies. Returns coil k-space of every frame.",
    citation: "Madore et al., Magn Reson Med 42:813 (1999)",
    family: Family::Direct,
    algorithm: Algorithm::ADJOINT,
    operator: "temporal_filter",
    regularisers: &[],
    tier: 3,
    input_domain: Domain::Kspace,
    solve_domain: Domain::Kspace,
    output_domain: Domain::Kspace,
    trajectory: Trajectory::Cartesian,
    sampling: Sampling::Uniform,
    accel_limit: "the object's temporal bandwidth: the R bands of 1/R cycles per frame must not \
                  overlap",
    workflows: MULTI_FRAME,
    task: Task::Reconstruction,
    signal_model: None,
    needs_phase: PhaseNeed::Complex,
    magnitude_when: None,
    voxelwise: false,
    blank_items: false,
    coupled: FRAME,
    map_sets: Axis::One,
    required: &[Input::Mask],
    optional: &[],
    arrays: &[],
    outputs: &[KSPACE],
    quality: &[],
    linear: true,
    convergence: Convergence::Direct,
    exact_prox: true,
    draws: false,
    params: &[PARAMS],
    refuse,
};

fn refuse(s: &Shape, _: &Params) -> Result<()> {
    frames("unfold", s)?;
    if s.mask.frames == 1 {
        return Err(Error::Value(
            "unfold: needs a mask for each frame, its lines moving over the frames; one mask in \
             all frames leaves the aliases at rest"
                .into(),
        ));
    }
    Ok(())
}

/// Which of the `offsets.len()` temporal frequencies the aliases of an `r`-fold lattice occupy: the
/// `a`-th alias of frame `t` is turned by `exp(-2 pi i a offsets[t] / r)`.
fn occupied(offsets: &[usize], r: usize) -> Vec<bool> {
    let n = offsets.len();
    let energy = |a: usize, k: usize| {
        let (mut re, mut im) = (0.0, 0.0);
        for (t, q) in offsets.iter().enumerate() {
            let turn = (a * q % r) as f64 / r as f64 + (k * t % n) as f64 / n as f64;
            let (b, a) = (TAU * turn).sin_cos();
            (re, im) = (re + a, im - b);
        }
        (re * re + im * im) / (n * n) as f64
    };
    (0..n)
        .map(|k| (1..r).any(|a| energy(a, k) > 1e-18))
        .collect()
}

/// The filter at every temporal frequency: 0 within half the stopband of an occupied one, then a
/// raised cosine to 1.
fn response(occupied: &[bool], stop: f64, rise: f64) -> Vec<f64> {
    let n = occupied.len();
    let apart = |a: usize, b: usize| {
        let d = a.abs_diff(b);
        d.min(n - d) as f64 / n as f64
    };
    (0..n)
        .map(|k| {
            let near = (0..n).filter(|&a| occupied[a]).map(|a| apart(a, k));
            // The slack keeps a frequency on the edge of the band inside it.
            let past = near.fold(f64::INFINITY, f64::min) - stop / 2.0 - 1e-9;
            match past {
                p if p <= 0.0 => 0.0,
                p if p >= rise => 1.0,
                p => 0.5 - 0.5 * (PI * p / rise).cos(),
            }
        })
        .collect()
}

/// `r F^H diag(H) F` over the frames, as the pairs [`Mix::mix_frames`] takes.
fn filter(mask: &[f32], plane: (usize, usize), p: &Params) -> Result<Vec<f32>> {
    let raster = Raster::of("unfold", mask, plane)?;
    let n = raster.frames();
    let found: Option<Vec<(usize, usize)>> =
        (0..n).map(|f| lattice(raster.frame(f), &(0..0))).collect();
    let one = |v: &Vec<(usize, usize)>| v.iter().all(|f| f.0 == v[0].0 && f.0 <= raster.lines / 2);
    let Some(found) = found.filter(one) else {
        return Err(Error::Value(
            "unfold: every frame must sample each R-th line and no others, with one R; leave \
             calibration lines out of the mask"
                .into(),
        ));
    };
    let r = found[0].0;
    let offsets: Vec<usize> = found.iter().map(|f| f.1).collect();
    let aliases = occupied(&offsets, r);
    let h = response(&aliases, p.number("stopband")?, p.number("transition")?);
    if r > 1 && h[0] < 1.0 {
        let why = if aliases[0] {
            format!(
                "the offsets {offsets:?} at R = {r} leave part of an alias at rest; every offset \
                 must come equally often, over whole periods of the interleaving"
            )
        } else {
            "stopband and transition reach the frequency 0 of the object at rest".into()
        };
        return Err(Error::Value(format!("unfold: {why}")));
    }
    Ok(matrix(n, n, |to, from| {
        let (mut re, mut im) = (0.0, 0.0);
        for (k, h) in h.iter().enumerate() {
            let turn = (k * ((n + to - from) % n) % n) as f64 / n as f64;
            let (b, a) = (TAU * turn).sin_cos();
            (re, im) = (re + h * a, im + h * b);
        }
        let scale = r as f64 / n as f64;
        (re * scale, im * scale)
    }))
}

pub fn run<S: Ops + Mix>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let (c, x) = (i.coils, &mut out[0]);
    let n = c.grid.frames;
    let masks: Vec<Vec<f32>> = (i.geometry.chunks(c.grid.n()).take(i.mask.1.items))
        .map(|m| filter(m, (c.grid.h, c.grid.w), p))
        .collect::<Result<_>>()?;
    let mut y = s.vector(c.data())?;
    s.copy(i.y.kspace()?, &mut y)?;
    s.weigh(&c, (&i.mask.0, i.mask.1), &mut y)?;
    if masks.iter().any(|m| m != &masks[0]) {
        return Err(Error::Value(
            "unfold: the masks of one call must interleave alike; solve the others apart".into(),
        ));
    }
    let m = s.weights(&masks[0])?;
    s.mix_frames(&m, (n, n), (c.coils * c.grid.h, c.grid.w), &y, x)?;
    rec.done(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_fold_interleaving_puts_the_alias_at_nyquist() {
        let on = occupied(&[0, 1, 0, 1, 0, 1, 0, 1], 2);
        assert_eq!((0..8).filter(|&k| on[k]).collect::<Vec<_>>(), vec![4]);
        // Three-fold: one third and two thirds of a cycle per frame.
        let on = occupied(&[0, 1, 2, 0, 1, 2], 3);
        assert_eq!((0..6).filter(|&k| on[k]).collect::<Vec<_>>(), [2, 4]);
        assert!(occupied(&[0, 1, 0], 2)[0], "an odd number of frames");
        assert!(occupied(&[1; 6], 2)[0], "no interleaving");
    }

    #[test]
    fn the_filter_is_zero_at_the_alias_and_one_at_rest() {
        let h = response(&occupied(&[0, 1].repeat(8), 2), 0.13, 0.1);
        assert_eq!((h[0], h[8], h[7], h[9]), (1.0, 0.0, 0.0, 0.0));
        assert!(h[6] > 0.0 && h[6] < 1.0 && h[6] == h[10]);
    }
}
