//! `dixon_two_point`: water and fat of two echoes at any two echo times (Eggers).
//!
//! `S_n = (W + c_n F) P_n`, `W, F >= 0`, `c_n = sum_p a_p exp(i 2 pi df_p t_n)`. The magnitudes
//! give two pairs `(W, F)`, so two phasors `P_2 conj(P_1)`. Neighbours whose phasors only agree under
//! one pairing of their candidates join into a region, strongest pairs first, so one choice is left
//! per region: the one closer to phase 0, then to the regions around it. Then `S_1` and `S_2`
//! without the phasor are two complex equations in `W P_1` and `F P_1`.

use super::b1::{NOISE_SIGMA, SIGNIFICANCE, tail};
use super::cpu_dixon;
use super::maps::{Dixon, Near};
use crate::core::error::{Error, Result};
use crate::solvers::Backend;
use crate::solvers::check::Shape;
use crate::solvers::fit::{FIT, VALID, axis_array, axis_values, map};
use crate::solvers::meta::*;
use crate::solvers::methods::{Inputs, Record};
use crate::solvers::params::{Default, Must, ParamSpec, Params, int, value};
use std::cmp::Ordering;
use std::f64::consts::{PI, TAU};

const NAME: &str = "dixon_two_point";
const MAX_WINDOW: usize = 256;
/// How often a choice looks at the last one around it.
const PASSES: usize = 2;

pub static META: SolverMeta = SolverMeta {
    name: NAME,
    needs_phase: PhaseNeed::Complex,
    doc: "s_n = (W + F sum_p a_p exp(i 2 pi df_p t_n)) P_n, sum_p a_p = 1, of two echoes at any two times: the \
          magnitudes leave two candidates of P_2 conj(P_1); the choice spreads over a connected \
          object from neighbour to neighbour, whatever its field spans, and one is left per region: \
          the phase closer to 0 on average. water and fat keep the phase of image 0. **A region \
          whose mean b0 lies further from 0 than swap_limit, or whose b0 spans more than 2 \
          alias_limit, can come out swapped and valid**; near these limits it is not valid.",
    citation: "Eggers et al., Magn Reson Med 65:96 (2011)",
    signal_model: Some("water_fat"),
    voxelwise: false,
    workflows: &[Workflow::Quantitative, Workflow::Structural],
    arrays: &[
        axis_array("te", "ms", "The two echo times, in the data's order."),
        axis_array(
            "fat_frequency",
            "Hz",
            "Offsets of the fat peaks from water, negative below it.",
        ),
        axis_array(
            "fat_amplitude",
            "ratio",
            "Relative amplitude of each peak, >= 0; divided by their sum.",
        ),
    ],
    outputs: &[
        complex("water"),
        complex("fat"),
        map("fat_fraction", "ratio"),
        map("b0", "Hz"),
        VALID,
        limit("alias_limit"),
        limit("swap_limit"),
    ],
    params: &[&[
        int(
            "window",
            32,
            0.0,
            "Half width of the window over which a region follows those around it, pixels, at most \
             256; 0: each region by its own phase.",
        ),
        int(
            "smooth",
            2,
            0.0,
            "Half width of the window over which the chosen phasors are averaged, at most 256.",
        ),
        ParamSpec {
            name: "r2star",
            ty: crate::sample::args::Ty::Number,
            default: Default::Number(0.0),
            must: Must::AtLeast(0.0),
            doc: "R2* in 1/ms, common to water and fat, by which the echoes are scaled back to t = 0.",
        },
        value(
            "max_residual",
            Default::Number(0.3),
            "A voxel is valid only when its phasor lies within this of its neighbourhood's.",
        ),
        NOISE_SIGMA,
        SIGNIFICANCE,
    ]],
    refuse,
    ..FIT
};

const fn complex(name: &'static str) -> OutputSpec {
    OutputSpec {
        name,
        real: false,
        unit: "as_input",
        dims: &[Dim::Plane],
    }
}

const fn limit(name: &'static str) -> OutputSpec {
    OutputSpec {
        name,
        real: true,
        unit: "Hz",
        dims: &[],
    }
}

fn refuse(s: &Shape, p: &Params) -> Result<()> {
    let (frames, coils, te) = (s.coils.grid.frames, s.coils.coils, s.array("te"));
    let peaks = (s.array("fat_frequency"), s.array("fat_amplitude"));
    let paired = matches!(peaks, (Some(f), Some(a)) if f == a && f[0] >= 1);
    let small = p.count("window")? <= MAX_WINDOW && p.count("smooth")? <= MAX_WINDOW;
    if frames != 2 || coils != 1 || te != Some(&[2]) || !paired || !small {
        return Err(Error::Value(format!(
            "{NAME}: needs an image series (..., 2, H, W), two echo times, one amplitude per fat \
             frequency and window, smooth <= {MAX_WINDOW}; got {frames} echoes, {coils} coil(s), \
             te {te:?} and peaks {peaks:?} (three and more echoes: ideal)"
        )));
    }
    if p.number("significance")? >= 1.0 {
        return Err(Error::Value(format!("{NAME}: needs significance < 1")));
    }
    Ok(())
}

/// The table of [`Dixon::TABLE`].
fn table(te: &[f64], peaks: (&[f64], &[f64]), r2star: f64) -> Result<[f64; Dixon::TABLE]> {
    let size: f64 = peaks.1.iter().sum();
    if peaks.1.iter().any(|a| *a < 0.0) || size.partial_cmp(&0.0) != Some(Ordering::Greater) {
        return Err(Error::Value(format!(
            "{NAME}: fat_amplitude must be >= 0 with a sum above 0; got {:?}",
            peaks.1
        )));
    }
    let fat = |t: f64| {
        peaks.0.iter().zip(peaks.1).fold([0.0; 2], |c, (f, a)| {
            let (a, (sin, cos)) = (a / size, (TAU * f * t * 1e-3).sin_cos());
            [c[0] + a * cos, c[1] + a * sin]
        })
    };
    let (c1, c2) = (fat(te[0]), fat(te[1]));
    // The magnitudes do not determine W and F when the real parts agree.
    let apart = (c1[0] - c2[0]).abs();
    if apart.partial_cmp(&1e-2) != Some(Ordering::Greater) {
        return Err(Error::Value(format!(
            "{NAME}: fat has the same in-phase part at both echoes ({:.4}, {:.4}), so the \
             magnitudes cannot tell water from fat; choose other echo times",
            c1[0], c2[0]
        )));
    }
    let gain = |t: f64| (r2star * t).exp();
    let per_radian = 1.0 / (TAU * (te[1] - te[0]) * 1e-3);
    let (g1, g2) = (gain(te[0]), gain(te[1]));
    Ok([c1[0], c1[1], c2[0], c2[1], g1, g2, per_radian])
}

pub fn run<S: Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let g = i.coils.grid;
    let (plane, hw) = ((g.h, g.w), g.plane());
    let te = axis_values(s, &i, (NAME, "te"), (2, 0.0))?;
    let peaks = |name| match i.real(name) {
        Some(w) => s.host(w.0),
        None => Err(Error::Value(format!("{NAME}: requires the array {name}"))),
    };
    let (frequency, amplitude) = (peaks("fat_frequency")?, peaks("fat_amplitude")?);
    let values = match (&te, &frequency, &amplitude) {
        (Some(te), Some(f), Some(a)) => Some(table(te, (f, a), p.number("r2star")?)?),
        _ => None,
    };
    let table = s.table(Dixon::TABLE, values.as_ref().map(|v| &v[..]))?;
    let sigma = p.number("noise_sigma")?;
    let job = Dixon {
        h: g.h,
        w: g.w,
        power_min: 2.0 * tail(2, p.number("significance")?) * sigma * sigma,
        limit: p.number("max_residual")?.powi(2),
    };
    let y = i.y.kspace()?;
    let (mut both, mut sizes) = (s.vector(2 * hw)?, s.vector(hw)?);
    let (mut regions, mut chosen) = (s.vector(hw)?, s.vector(hw)?);
    let mut rows = s.vector(hw)?;
    let mut scratch = [s.vector(hw)?, s.vector(hw)?];
    s.dixon_phasors(&job, &table, y, &mut both, &mut sizes)?;
    s.dixon_regions(plane, &both, &mut scratch, &mut regions)?;
    s.dixon_decide(plane, None, (&both, &regions), &mut scratch, &mut chosen)?;
    let r = p.count("window")?;
    if r > 0 {
        let mut totals = s.vector(hw)?;
        s.row_sums(plane, r, &sizes, &mut totals)?;
        for _ in 0..PASSES {
            s.row_sums(plane, r, &chosen, &mut rows)?;
            let near = Near {
                r,
                rows: &rows,
                totals: &totals,
            };
            let data = (&both, &regions);
            s.dixon_decide(plane, Some(near), data, &mut scratch, &mut chosen)?;
        }
    }
    let r = p.count("smooth")?;
    for _ in 0..PASSES {
        s.row_sums(plane, r.max(1), &chosen, &mut rows)?;
        s.dixon_choose(plane, r.max(1), &both, &rows, &mut chosen)?;
    }
    s.row_sums(plane, r, &chosen, &mut rows)?;
    let mut planes = s.vector(Dixon::PLANES * hw)?;
    s.dixon_separate(&job, &table, r, (y, &chosen, &rows), &mut planes)?;
    let (maps, limits) = out.split_at_mut(Dixon::PLANES);
    s.unstack(hw, &planes, maps)?;
    let per_radian = values.map_or(0.0, |v| v[6].abs());
    s.fill(per_radian * PI, &mut limits[0])?;
    let apart = values.map_or(0.0, |v| cpu_dixon::apart(&v));
    s.fill(per_radian * 0.5 * apart, &mut limits[1])?;
    rec.valid_share(s, &maps[4], hw)?;
    rec.done(s)
}
