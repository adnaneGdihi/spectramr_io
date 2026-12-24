//! `ideal_smooth`: water and fat of multi-echo data with one smooth field per connected object.
//!
//! The field minimises the fit of water and fat over the whole object plus a gradient penalty
//! (Funai 2008; Lin and Fessler 2020). It starts from the one frequency that fits the object best
//! and from a penalty as stiff as the object, which is then relaxed by 4 at a time: the field
//! bends only as far as the data of a whole neighbourhood asks, so no voxel ever chooses between
//! candidates of its own.

use super::b1::{NOISE_SIGMA, SIGNIFICANCE, tail};
use super::smooth::{Echoes, Part};
use crate::core::error::{Error, Result};
use crate::solvers::Backend;
use crate::solvers::algo::cg::{CG, Cg};
use crate::solvers::algo::stop::{Gate, Rule};
use crate::solvers::check::Shape;
use crate::solvers::fit::ideal::{complex, model};
use crate::solvers::fit::spectral::{Spectral, tables};
use crate::solvers::fit::{FIT, RESIDUAL, VALID, axis_array, axis_values, map};
use crate::solvers::meta::*;
use crate::solvers::methods::{Inputs, Record, Stat};
use crate::solvers::params::{Default, Must, ParamSpec, Params, int, stop, value};
use crate::solvers::space::{Norm, Op, num, per};

const NAME: &str = "ideal_smooth";
/// The factor between two penalties, and the steps at each but the last.
const RELAX: f64 = 4.0;
const STEPS: usize = 2;
/// The linear systems of one step.
const INNER: usize = 100;
const INNER_TOL: f64 = 0.03;
/// Below this sine squared between water and fat noise grows by more than 30.
const APART: f64 = 1e-3;
/// The largest `r2star` times the range of the echo times: the last echo is then 1e-6 of the first.
const MAX_DECAY: f64 = 14.0;

/// `tol` is in Hz, and every step is tested.
const STOP: [ParamSpec; 4] = {
    let mut s = stop(30, 0.05, 1e-6);
    s[1].doc = "Stop when the next step, a mean over the region weighted by the curvature, is below \
                this many Hz; 0 runs max_iter.";
    s[2].default = Default::Int(1);
    s[3].default = Default::Bool(true);
    s[3].doc = "Leave the loops, those of the linear systems too, once every item has stopped. On \
                CUDA each test waits for the device, which costs less than the steps it saves.";
    s
};

pub static META: SolverMeta = SolverMeta {
    name: NAME,
    needs_phase: PhaseNeed::Complex,
    doc: "s_e = (W + F sum_p a_p exp(i 2 pi df_p t_e)) exp((i 2 pi f - R2*) t_e) of 3 to 16 echoes: \
          f minimises || s - model ||^2 over the best W and F plus lam / 2 || grad f ||^2 over the \
          voxels above noise, from the one frequency that fits each connected object best and a \
          stiff penalty that is relaxed to lam. b0 is not wrapped. **One object has one start: an \
          object of water or fat alone fits two fields nearly equally, and of these the one closer \
          to 0 is taken; a jump of the field inside an object is smoothed over; with 3 echoes a \
          wrong r2star can exchange water and fat of a whole object.** None of these is marked \
          in valid, which only tells signal from noise: a field in the wrong place leaves a \
          residual (the root of the sum of squares over the echoes) well above \
          noise_sigma sqrt(2 E - 5) over whole regions; an exchange that fits as well leaves none.",
    citation: "Funai et al., IEEE Trans Med Imaging 27:1484 (2008); Lin and Fessler, IEEE Trans \
               Comput Imaging 6:1451 (2020)",
    algorithm: CG,
    signal_model: Some("water_fat"),
    voxelwise: false,
    convergence: Convergence::Conditional,
    arrays: &[
        axis_array("te", "ms", "Echo times."),
        axis_array(
            "fat_frequency",
            "Hz",
            "Offsets of the fat peaks from water, negative below it.",
        ),
        axis_array("fat_amplitude", "ratio", "Relative amplitude of each peak."),
    ],
    outputs: &[
        complex("water"),
        complex("fat"),
        map("fat_fraction", "ratio"),
        map("b0", "Hz"),
        map("r2star", "1/ms"),
        VALID,
        RESIDUAL,
    ],
    params: &[
        &[
            value(
                "lam",
                Default::Number(0.1),
                "The penalty over the mean curvature of the data: the field is smooth over about \
                 sqrt(lam) pixels, more where the signal is weak.",
            ),
            ParamSpec {
                name: "r2star",
                ty: crate::sample::args::Ty::Number,
                default: Default::Number(0.0),
                must: Must::AtLeast(0.0),
                doc: "R2* in 1/ms, common to water and fat, while the field is found.",
            },
            int(
                "newton",
                0,
                0.0,
                "Gauss-Newton steps on f and R2* of each voxel alone at the end, at most 64; 0 \
                 keeps the smooth field and r2star. A voxel that moves by over a quarter of the \
                 field's period is not valid.",
            ),
            NOISE_SIGMA,
            SIGNIFICANCE,
        ],
        &STOP,
    ],
    refuse,
    ..FIT
};

fn refuse(s: &Shape, p: &Params) -> Result<()> {
    let (e, coils, te) = (s.coils.grid.frames, s.coils.coils, s.array("te"));
    let peaks = (s.array("fat_frequency"), s.array("fat_amplitude"));
    let paired = matches!(peaks, (Some(f), Some(a)) if f == a && f[0] >= 1);
    if !(3..=Echoes::MAX).contains(&e) || coils != 1 || te != Some(&[e]) || !paired {
        return Err(Error::Value(format!(
            "{NAME}: needs an image series (..., E, H, W) of 3 to {} echoes, one echo time per E \
             and one amplitude per fat frequency; got {e} echoes, {coils} coil(s), te {te:?} and \
             peaks {peaks:?} (two echoes: dixon_two_point; more: ideal)",
            Echoes::MAX
        )));
    }
    if p.number("significance")? >= 1.0 || p.count("newton")? > 64 {
        return Err(Error::Value(format!(
            "{NAME}: needs significance < 1 and newton <= 64"
        )));
    }
    Ok(())
}

pub fn run<S: Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let g = i.coils.grid;
    let (hw, plane) = (g.plane(), (g.h, g.w));
    let te = axis_values(s, &i, (NAME, "te"), (3, 0.0))?;
    let peaks = |name| match i.real(name) {
        Some(w) => s.host(w.0),
        None => Err(Error::Value(format!("{NAME}: requires the array {name}"))),
    };
    let (frequency, amplitude) = (peaks("fat_frequency")?, peaks("fat_amplitude")?);
    let sigma = p.number("noise_sigma")?;
    let job = Echoes {
        e: g.frames,
        h: g.h,
        w: g.w,
        power_min: 2.0 * tail(g.frames, p.number("significance")?) * sigma * sigma,
    };
    let fit = Spectral {
        e: g.frames,
        coils: 1,
        h: g.h,
        w: g.w,
        grid: 1,
        k: 2,
        rates: 1,
        keep: 1,
        refine: 0,
        newton: p.count("newton")? as u32,
        fit_rate: p.count("newton")? > 0,
    };
    let (mut built, mut lagged, mut grid, mut limits) = (None, None, vec![0.0], [0.0; 2]);
    if let (Some(te), Some(f), Some(a)) = (te, frequency, amplitude) {
        let (t, a) = model(NAME, &te, &f, &a, APART)?;
        let ends = (te.iter()).fold([f64::MAX, 0.0], |[a, b], &t| [t.min(a), t.max(b)]);
        let (rate, fastest) = (p.number("r2star")?, MAX_DECAY / (ends[1] - ends[0]));
        if rate > fastest {
            return Err(Error::Value(format!(
                "{NAME}: with r2star {rate} 1/ms nothing is left at the last of the echoes {te:?} ms; \
                 r2star is in 1/ms, a thousandth of its value in 1/s"
            )));
        }
        let mut table = tables(&fit, &t, &[p.number("r2star")? * 1e3], &a);
        let bases = t.len() + 2 + 2 * t.len();
        let (l, frequencies) = job.lags(NAME, &t, &table[bases..][..4 * t.len()])?;
        // The field may pass any alias limit: `separate` wraps at this half range, Hz.
        table[t.len()] = 1e9;
        // A quarter of the period: past it a voxel is in the basin of another field.
        limits = [
            0.5 * frequencies.iter().fold(0.0, |m: f64, f| m.max(*f)),
            fastest,
        ];
        (built, lagged, grid) = (Some(table), Some(l), frequencies);
    }
    let modulation = s.table(fit.table_len(), built.as_deref())?;
    let table = s.table(job.table_len(), lagged.as_deref())?;
    let y = i.y.kspace()?;

    // The lags, in units of the mean curvature of the region's voxels.
    let mut lag = s.vector(job.pairs() * hw)?;
    let (mut field, mut trust, mut forest) = (s.vector(hw)?, s.vector(hw)?, s.vector(hw)?);
    let mut scratch = [s.vector(hw)?, s.vector(hw)?];
    let (unit, count, scale) = (s.scalars(0.0)?, s.scalars(0.0)?, s.scalars(0.0)?);
    s.measure(Norm::Peak, plane, (0, 0), y, &unit)?;
    s.lag_sums(&job, &table, (y, &unit), &mut lag, (&mut field, &mut trust))?;
    s.dot(&field, &field, &count)?;
    s.measure(Norm::One, plane, (0, 0), &lag, &scale)?;
    s.map(Op::Div, per(&count), per(&scale), &scale)?;
    s.scale(per(&scale), &mut lag)?;

    // One frequency per connected object; voxels without a phase difference to count.
    let (mut curve, mut rhs, mut x) = (s.vector(hw)?, s.vector(hw)?, s.vector(hw)?);
    s.phase_forest([1, g.h, g.w], (&trust, &x), &mut scratch, &mut forest)?;
    s.start(
        &job,
        &table,
        &grid,
        (&lag, &forest),
        &mut scratch,
        &mut field,
    )?;

    let rule = p.rule(S::HOST)?;
    let inner = Rule {
        max_iter: INNER,
        tol: INNER_TOL,
        check_every: 5,
        early_exit: rule.early_exit,
    };
    let mut cg = Cg::idle(s, hw, inner)?;
    cg.unreported();
    let mut gate = Gate::new(s, rule)?;
    let last = p.number("lam")?;
    // One step from the parabolas of `curve` and `rhs`.
    let mut step = |s: &S, lam: f64, curve: &S::Vector, rhs: &S::Vector, field: &mut S::Vector| {
        let mut apply =
            |s: &S, v: &S::Vector, o: &mut S::Vector| s.curvature(&job, lam, curve, v, o);
        s.zero(&mut x)?;
        cg.restart(s, &mut apply, rhs, (&x, true))?;
        cg.advance(s, INNER, &mut apply, &mut x)?;
        s.advance(curve, &x, field)
    };
    let stiff = (g.h.max(g.w) as f64 / 4.0).powi(2);
    let levels = ((stiff / last).ln() / RELAX.ln()).ceil().max(0.0) as i32;
    for level in (1..=levels).rev() {
        let lam = last * RELAX.powi(level);
        for _ in 0..STEPS {
            s.surrogate(
                Part::Step,
                &job,
                &table,
                lam,
                (&lag, &field),
                (&mut curve, &mut rhs),
            )?;
            step(s, lam, &curve, &rhs, &mut field)?;
        }
    }
    s.surrogate(
        Part::Step,
        &job,
        &table,
        last,
        (&lag, &field),
        (&mut curve, &mut rhs),
    )?;
    // `rhs` is the step of a voxel alone times the root of its diagonal, `1 + 4 lam` on average.
    s.map(
        Op::Mul,
        num(1.0 + 4.0 * last),
        per(&count),
        &gate.reference2,
    )?;
    gate.judge(s, |s, g| s.dot(&rhs, &rhs, &g.size2))?;
    while !gate.done(s)? {
        s.blank(&gate.active, &mut rhs)?;
        step(s, last, &curve, &rhs, &mut field)?;
        s.surrogate(
            Part::Step,
            &job,
            &table,
            last,
            (&lag, &field),
            (&mut curve, &mut rhs),
        )?;
        if !gate.round(s, |s, g| s.dot(&rhs, &rhs, &g.size2))? {
            break;
        }
    }
    rec.gate(s, &gate)?;
    s.surrogate(
        Part::Value,
        &job,
        &table,
        last,
        (&lag, &field),
        (&mut curve, &mut rhs),
    )?;
    s.measure(Norm::One, plane, (0, 0), &rhs, rec.at(Stat::Objective))?;

    let (mut guess, mut planes) = (s.vector(2 * hw)?, s.vector(6 * hw)?);
    s.guess(hw, &field, &mut guess)?;
    s.separate(&fit, &modulation, &guess, y, &mut planes)?;
    let left = (&mut planes, &mut out[6]);
    s.settle(&job, &modulation, limits, (y, &guess), left)?;
    s.unstack(hw, &planes, &mut out[..6])?;
    rec.valid_share(s, &out[5], hw)
}
