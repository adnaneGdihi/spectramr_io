//! `pils`: partially parallel imaging with localized sensitivities. A coil that sees only a part of
//! the field of view no wider than the distance between its aliases has one copy of the object
//! there, so cutting the aliased image of each coil to the box about its centre separates them.

use super::Ops;
use super::raster::{Raster, lattice};
use crate::core::error::{Error, Result};
use crate::solvers::algo::Algorithm;
use crate::solvers::check::Shape;
use crate::solvers::lowrank::dense::Dense;
use crate::solvers::meta::*;
use crate::solvers::methods::{Inputs, Record, Stat};
use crate::solvers::params::Params;
use crate::solvers::space::{C32, Coils, Grid, Lead, per};
use std::f64::consts::TAU;

const CENTRES: ArraySpec = ArraySpec::real(
    "centres",
    1,
    "(C,): the pixel, from 0 to one less than the lines, on the undersampled axis about which each \
     coil sees the object. \
     Without it each coil's box is where the image of its calibration lines has the most energy.",
)
.in_unit("px")
.optional()
.on_host();

pub static META: SolverMeta = SolverMeta {
    name: "pils",
    doc: "Partially parallel imaging with localized sensitivities: the aliased image of each coil \
          on a lattice of every R-th line, cut to the box of 1/R of the field of view about the \
          coil's centre. For arrays whose coils each see no more than that box; info[\"residual\"] is \
          the share of the calibration lines' energy outside the boxes. Returns one image per coil.",
    citation: "Griswold et al., Magn Reson Med 44:602 (2000)",
    family: Family::Direct,
    algorithm: Algorithm::ADJOINT,
    operator: "localized_sensitivities",
    regularisers: &[],
    tier: 3,
    input_domain: Domain::Kspace,
    solve_domain: Domain::Image,
    output_domain: Domain::CoilImages,
    trajectory: Trajectory::Cartesian,
    sampling: Sampling::LatticeWithCalibration,
    accel_limit: "the field of view over the width one coil sees",
    workflows: RECONSTRUCTED,
    task: Task::Reconstruction,
    signal_model: None,
    needs_phase: PhaseNeed::Complex,
    magnitude_when: None,
    voxelwise: false,
    blank_items: false,
    coupled: &[],
    map_sets: Axis::One,
    required: &[Input::Mask],
    optional: &[],
    arrays: &[CENTRES],
    outputs: &[OutputSpec {
        name: "coil_images",
        real: false,
        unit: "as_input",
        dims: &[Dim::Coils, Dim::Plane],
    }],
    quality: &[super::noise::REDUCTION],
    linear: false,
    convergence: Convergence::Direct,
    exact_prox: true,
    draws: false,
    params: &[],
    refuse,
};

fn refuse(s: &Shape, _: &Params) -> Result<()> {
    match s.array(CENTRES.name) {
        Some(d) if d != [s.coils.coils] => Err(Error::Value(format!(
            "pils: centres must hold one pixel for each of {} coils, got {d:?}",
            s.coils.coils
        ))),
        _ => Ok(()),
    }
}

/// The first pixel of the circular run of `width` with the most energy, the earliest of equals.
fn brightest(energy: &[f64], width: usize) -> usize {
    let n = energy.len();
    let sum = |from: usize| (0..width).map(|k| energy[(from + k) % n]).sum::<f64>();
    let mut best = (0, f64::NEG_INFINITY);
    for from in 0..n {
        let v = sum(from);
        if v > best.1 {
            best = (from, v);
        }
    }
    best.0
}

/// The energy at every pixel of the undersampled axis of one coil's image of its calibration lines
/// `band` of `y`: the transform of the lines' products `sum_s y(l + d, s) conj(y(l, s))`, so no
/// pixel of the image is formed.
fn energies(r: &Raster, band: &std::ops::Range<usize>, y: &[C32]) -> Vec<f64> {
    let n = r.lines;
    let lags = (0..band.len()).map(|d| {
        let (mut re, mut im) = (0.0, 0.0);
        for (l, s) in (band.start..band.end - d).flat_map(|l| (0..r.along).map(move |s| (l, s))) {
            let (a, b) = (y[r.at(l + d, s)], y[r.at(l, s)]);
            let (ar, ai) = (f64::from(a.re), f64::from(a.im));
            let (br, bi) = (f64::from(b.re), f64::from(b.im));
            re += ar * br + ai * bi;
            im += ai * br - ar * bi;
        }
        // The products of the lag -d are the conjugates of those of d.
        let twice = if d == 0 { 1.0 } else { 2.0 };
        (twice * re, twice * im)
    });
    let lags: Vec<(f64, f64)> = lags.collect();
    let turns: Vec<(f64, f64)> = (0..n)
        .map(|k| (TAU * k as f64 / n as f64).sin_cos())
        .collect();
    let energy = |p: usize| {
        let from = p + n - n / 2;
        let at = |(d, (re, im)): (usize, &(f64, f64))| {
            let (sin, cos) = turns[d * from % n];
            re * cos - im * sin
        };
        lags.iter().enumerate().map(at).sum::<f64>()
    };
    (0..n).map(energy).collect()
}

/// Whether `band` calibration lines tell where a coil sees at the spacing `step`.
fn located(step: usize, band: usize) -> bool {
    step == 1 || band > step
}

/// The first pixel of the box of `width` of `lines` pixels about the pixel `centre`.
fn about(centre: f64, width: usize, lines: usize) -> usize {
    let first = (centre - (width as f64 - 1.0) / 2.0 + 0.5).floor();
    first.rem_euclid(lines as f64) as usize
}

/// The lattice of a mask: its lines, their spacing and the first of them.
fn spacing(mask: &[f32], plane: (usize, usize), centred: bool) -> Result<(Raster, usize, usize)> {
    let r = Raster::of("pils", mask, plane)?;
    let band = r.band();
    let Some((step, first)) = lattice(r.frame(0), &band) else {
        return Err(Error::Value(
            "pils: needs every R-th line, with at most one run of calibration lines about the \
             centre"
                .into(),
        ));
    };
    if !r.lines.is_multiple_of(step) {
        return Err(Error::Value(format!(
            "pils: the spacing R = {step} must divide the {} lines",
            r.lines
        )));
    }
    if !centred && !located(step, band.len()) {
        return Err(Error::Value(format!(
            "pils: {} calibration lines about the centre do not tell where a coil sees at R = \
             {step}; needs {} or the array centres",
            band.len(),
            step + 1
        )));
    }
    Ok((r, step, first))
}

pub fn run<S: Ops + Dense>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let (c, x) = (i.coils, &mut out[0]);
    let (plane, hw, y) = ((c.grid.h, c.grid.w), c.grid.plane(), i.y.kspace()?);
    let centres = i.real(CENTRES.name).map(|_| p.host(CENTRES.name));
    let centres = centres.transpose()?;
    let found: Vec<(Raster, usize, usize)> = (i.geometry.chunks(hw).take(i.mask.1.items))
        .map(|m| spacing(m, plane, centres.is_some()))
        .collect::<Result<_>>()?;
    // The aliased images of the lattice alone, R times the zero-filled ones.
    let mut lines = vec![0.0f32; found.len() * hw];
    for ((r, step, first), lines) in found.iter().zip(lines.chunks_mut(hw)) {
        for l in (*first..r.lines).step_by(*step) {
            (0..r.along).for_each(|a| lines[r.at(l, a)] = *step as f32);
        }
    }
    let lead = Lead {
        items: found.len(),
        frames: 1,
    };
    s.copy(y, x)?;
    s.weigh(&c, (&s.weights(&lines)?, lead), x)?;
    let mut tmp = s.vector(c.data())?;
    s.fft2c(plane, true, x, &mut tmp)?;
    let mut boxes = vec![0.0f32; c.grid.items * c.data()];
    let lines = found.iter().map(|f| f.0.lines).min().unwrap_or(1);
    let off = |v: &&f32| !(0.0..=(lines - 1) as f32).contains(*v);
    if let Some(v) = centres.iter().copied().flatten().find(off) {
        return Err(Error::Value(format!(
            "pils: centres are pixels from 0 to {}, got {v}",
            lines - 1
        )));
    }
    // One read of the data on CUDA, in setup; nothing to read while measuring.
    let told = |f: &(Raster, usize, usize)| f.1 > 1 && located(f.1, f.0.band().len());
    let data = if found.iter().any(told) {
        s.fetch_vector(y)?
    } else {
        None
    };
    // The energy of an item's calibration lines, and the part of it outside the boxes.
    let mut seen = vec![(0.0, 0.0); c.grid.items];
    for (k, plane) in boxes.chunks_mut(hw).enumerate() {
        let of = &found[k / c.coils % found.len()];
        let (r, step, _) = of;
        let width = r.lines / step;
        let given = (centres.as_ref()).map(|at| about(f64::from(at[k % c.coils]), width, r.lines));
        let mut from = given.unwrap_or(0);
        if let Some(y) = data.as_ref().filter(|_| told(of)) {
            let energy = energies(r, &r.band(), &y[k * hw..][..hw]);
            from = given.unwrap_or_else(|| brightest(&energy, width));
            let outside = (width..r.lines).map(|v| energy[(from + v) % r.lines]);
            let item = &mut seen[k / c.coils];
            item.0 += energy.iter().sum::<f64>();
            item.1 += outside.sum::<f64>();
        }
        for l in (0..width).map(|v| (from + v) % r.lines) {
            (0..r.along).for_each(|a| plane[r.at(l, a)] = 1.0);
        }
    }
    // One box per coil: the coils stand in the frames' place.
    let grid = Grid {
        frames: c.coils,
        ..c.grid
    };
    let each = Coils {
        grid,
        coils: 1,
        ..c
    };
    let lead = Lead {
        items: c.grid.items,
        frames: c.coils,
    };
    s.weigh(&each, (&s.weights(&boxes)?, lead), x)?;
    let missed: Vec<f64> = seen.iter().map(|v| v.1.max(0.0) / v.0).collect();
    let share = s.scalars(0.0)?;
    s.fill_scalars(&share, &missed)?;
    rec.put(s, Stat::Residual, per(&share))?;
    rec.done(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_box_may_wrap_around_the_field_of_view() {
        let mut e = vec![0.0; 12];
        (e[11], e[0], e[1]) = (1.0, 3.0, 1.0);
        assert_eq!(brightest(&e, 3), 11);
        assert_eq!(brightest(&[1.0; 12], 4), 0);
    }

    /// Half a pixel goes one way on both sides of 0, so that boxes a pixel apart stay so.
    #[test]
    fn boxes_move_with_their_centres() {
        let first: Vec<usize> = (0..6).map(|c| about(f64::from(c), 6, 24)).collect();
        assert_eq!(first, [22, 23, 0, 1, 2, 3]);
        assert_eq!(about(6.5, 8, 32), 3);
    }

    /// A point at pixel 5 of 16 lines has its calibration energy about pixel 5, not about 11.
    #[test]
    fn a_coil_is_found_where_it_sees() {
        let mask = [1.0f32; 32];
        let r = Raster::new(&mask, (2, 16)).unwrap();
        let y: Vec<C32> = (0..32)
            .map(|e| {
                let turn = -TAU * ((e % 16) as f64 - 8.0) * (5.0 - 8.0) / 16.0;
                C32::new(turn.cos() as f32, turn.sin() as f32)
            })
            .collect();
        assert_eq!(brightest(&energies(&r, &(5..12), &y), 3), 4);
    }
}
