//! The SMASH family: a missing line of the composite image's k-space is a combination of the coils'
//! samples on another line, with weights that make the coils' sensitivities a spatial harmonic. The
//! members differ in how those weights are found (`smash_lines.rs`); generalized SMASH solves for
//! every line at once with maps of a few harmonics, which is `cg_sense` on those maps.

use super::Ops;
use super::noise::REDUCTION;
use super::pars::LAM;
use super::raster::Raster;
use super::smash_lines::{Calibration, Lines, taps};
use super::stencil::{Plan, Room, map_gram};
use crate::core::error::{Error, Result};
use crate::sample::args::Ty;
use crate::solvers::algo::Algorithm;
use crate::solvers::check::Shape;
use crate::solvers::dynamic;
use crate::solvers::lowrank::Ops as Mix;
use crate::solvers::meta::*;
use crate::solvers::methods::cg_sense::{STOP, WEIGHT, cg_on};
use crate::solvers::methods::{Inputs, Record, Stat};
use crate::solvers::ops::sense::Sense;
use crate::solvers::params::{Default, Must, ParamSpec, Params, int};
use crate::solvers::space::{Coils, Lead, num, per, status};

const COMPOSITE: ArraySpec = ArraySpec::complex(
    "composite",
    1,
    "(C,): the weights n_c of the composite sum_c n_c y_c that auto and vd_auto reconstruct. \
     Without it each coil is turned by the phase of its k-space centre and all are added; coils \
     whose phases vary over the image then still cancel in places.",
)
.optional()
.per_item();

const PARAMS: &[ParamSpec] = &[
    ParamSpec {
        name: "calibration",
        ty: Ty::Text,
        default: Default::Text("maps"),
        must: Must::OneOf(Calibration::NAMES),
        doc: "maps: SMASH, the harmonics are fitted to the coil maps. auto: AUTO-SMASH, each on \
              one pair of sampled lines, on a lattice with a few lines about the centre. vd_auto: \
              VD-AUTO-SMASH, on every pair, and all sampled lines are kept. generalized: every \
              line at once by least squares, the maps cut to `harmonics`; it alone reads mu, \
              lambda_scale and the stopping rule and does not read lam.",
    },
    LAM,
    int(
        "harmonics",
        8,
        0.0,
        "generalized: the highest spatial harmonic kept of the maps along the undersampled axis.",
    ),
];

pub static META: SolverMeta = SolverMeta {
    name: "smash",
    doc: "Simultaneous acquisition of spatial harmonics: each missing line of one composite image \
          is a combination of the coils' samples on its nearest sampled line. The weights come \
          from coil maps, from calibration lines (AUTO-SMASH, VD-AUTO-SMASH) or, as generalized \
          SMASH, from a least-squares solve of all lines. Line masks only.",
    citation: "Sodickson and Manning, Magn Reson Med 38:591 (1997); Jakob et al., MAGMA 7:42 \
               (1998); Heidemann et al., Magn Reson Med 45:1066 (2001); Bydder et al., Magn Reson \
               Med 47:160 (2002)",
    family: Family::KspaceInterp,
    algorithm: Algorithm::ADJOINT,
    operator: "spatial_harmonics",
    regularisers: &[],
    tier: 3,
    input_domain: Domain::Kspace,
    solve_domain: Domain::Kspace,
    output_domain: Domain::Image,
    trajectory: Trajectory::Cartesian,
    sampling: Sampling::Any,
    accel_limit: "R <= coils along one axis, and the coils must be able to form R harmonics on it",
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
    optional: &[Input::Maps],
    arrays: &[COMPOSITE],
    outputs: &[IMAGE],
    quality: &[
        REDUCTION,
        QualityReq::new("lines_without_source", Limit::AtMost(0.0), left),
    ],
    linear: false,
    convergence: Convergence::Direct,
    exact_prox: true,
    draws: false,
    params: &[PARAMS, WEIGHT, STOP],
    refuse,
};

fn how(p: &Params) -> Result<Calibration> {
    Calibration::of(p.text("calibration")?)
}

fn refuse(s: &Shape, p: &Params) -> Result<()> {
    let (how, name) = (how(p)?, p.text("calibration")?);
    let fail = |why: String| Err(Error::Value(format!("smash: calibration={name:?} {why}")));
    let fits = matches!(how, Calibration::Auto | Calibration::VdAuto);
    match (fits, s.maps) {
        (true, true) => return fail("fits the sampled lines and does not read maps".into()),
        (false, false) => return fail("requires maps".into()),
        _ => {}
    }
    match s.array(COMPOSITE.name) {
        Some(_) if !fits => fail("does not read the array composite".into()),
        Some(d) if d[1] != s.coils.coils => fail(format!(
            "needs one composite weight for each of {} coils, got {}",
            s.coils.coils, d[1]
        )),
        _ => Ok(()),
    }
}

/// Lines at the border that stay zero.
fn left(l: &Look) -> f64 {
    let found = Raster::new(l.mask, l.plane).zip(how(l.params).ok());
    let lines = found.and_then(|(r, how)| match how {
        Calibration::Generalized => None,
        _ => Lines::of(&r, how).ok(),
    });
    lines.map_or(f64::NAN, |v| v.left as f64)
}

pub fn run<S: Ops + Mix + dynamic::Ops>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let (c, x) = (i.coils, &mut out[0]);
    let (plane, hw) = ((c.grid.h, c.grid.w), c.grid.plane());
    let rasters: Vec<Raster> = (i.geometry.chunks(hw).take(i.mask.1.items))
        .map(|m| Raster::of("smash", m, plane))
        .collect::<Result<_>>()?;
    let how = how(p)?;
    if how == Calibration::Generalized {
        return generalized(s, i, p, &rasters, x, rec);
    }
    let lines: Vec<Lines> = (rasters.iter())
        .map(|r| Lines::of(r, how))
        .collect::<Result<_>>()?;
    let (y, lam) = (i.y.kspace()?, p.number("lam")?);
    let state = s.scalars(status::CONVERGED)?;
    let items = |m: usize| match rasters.len() {
        1 => 0..c.grid.items,
        _ => m..m + 1,
    };
    if let Some(maps) = &i.maps {
        // The masks with lines along one axis share their taps and so one Gram matrix.
        let of = |step: usize| (lines.iter().zip(&rasters)).filter(move |v| v.1.line_step == step);
        let taps = |step: usize| taps(of(step).map(|v| v.0));
        let plans: Vec<_> = (lines.iter().zip(&rasters))
            .map(|(l, r)| l.mapped(r, c.coils, &taps(r.line_step)))
            .collect();
        let mut room = Room::new(s, &plans.iter().collect::<Vec<_>>())?;
        let mut held = None;
        let mut order: Vec<usize> = (0..plans.len()).collect();
        order.sort_by_key(|&m| rasters[m].line_step);
        for m in order {
            let r = &rasters[m];
            if held != Some(r.line_step) {
                let at: Vec<_> = taps(r.line_step).iter().map(|&t| r.lag(t)).collect();
                let channels = (c.coils + 1, plane);
                map_gram(s, channels, &at, (maps, c.maps.items), &mut room.gram)?;
                held = Some(r.line_step);
            }
            room.fill(s, &plans[m], items(m), (y, lam), x, &state)?;
        }
    } else {
        fitted(s, &i, (&rasters, &lines, how), lam, x, &state)?;
    }
    let mut tmp = s.vector(hw)?;
    s.fft2c(plane, true, x, &mut tmp)?;
    rec.put(s, Stat::Status, per(&state))?;
    rec.put(s, Stat::Iterations, num(0.0))
}

/// The composite's k-space from weights fitted on pairs of sampled lines.
fn fitted<S: Ops + Mix + dynamic::Ops>(
    s: &S,
    i: &Inputs<S>,
    (rasters, lines, how): (&[Raster], &[Lines], Calibration),
    lam: f64,
    x: &mut S::Vector,
    state: &S::Scalars,
) -> Result<()> {
    let (c, y) = (i.coils, i.y.kspace()?);
    let (plane, hw) = ((c.grid.h, c.grid.w), c.grid.plane());
    let n = c.coils + 1;
    let mut all = s.vector(n * hw)?;
    let mut given = None;
    if let Some((v, _, _)) = i.complex_lead(COMPOSITE.name) {
        let mut each = s.vector(c.coils)?;
        dynamic::Ops::share(s, v, &mut each)?;
        given = Some(each);
    } else if rasters.iter().any(|r| !r.frame(0)[r.lines / 2]) {
        return Err(Error::Value(
            "smash: the composite takes each coil's phase at the centre of k-space, whose line the \
             mask does not sample; give the array composite"
                .into(),
        ));
    }
    let centre = plane.0 / 2 * plane.1 + plane.1 / 2;
    s.compose((c.coils, centre), given.as_ref(), y, &mut all)?;
    // The composite is the last channel; its kept lines are the measured ones.
    let last: Vec<f32> = (0..n)
        .flat_map(|k| [f32::from(u8::from(k == c.coils)), 0.0])
        .collect();
    let last = s.weights(&last)?;
    s.mix_frames(&last, (1, n), plane, &all, x)?;
    let mut keep = Vec::with_capacity(rasters.len() * hw);
    for (r, l) in rasters.iter().zip(lines) {
        let from = keep.len();
        keep.resize(from + hw, 0.0f32);
        for &k in &l.kept {
            (0..r.along).for_each(|a| keep[from + r.at(k, a)] = 1.0);
        }
    }
    let (keep, one) = (s.weights(&keep)?, Coils { coils: 1, ..c });
    let lead = Lead {
        items: rasters.len(),
        frames: 1,
    };
    s.weigh(&one, (&keep, lead), x)?;
    let plans: Vec<(usize, Plan)> = (lines.iter().zip(rasters).enumerate())
        .flat_map(|(m, (l, r))| {
            let plans = l.fitted(r, c.coils, how).into_iter();
            plans.map(move |p| (m, p))
        })
        .collect();
    let mut room = Room::new(s, &plans.iter().map(|v| &v.1).collect::<Vec<_>>())?;
    for (m, plan) in &plans {
        plan.determined("smash", lam)?;
        let items = if rasters.len() == 1 {
            0..c.grid.items
        } else {
            *m..m + 1
        };
        room.fit(s, plan, items, (&all, lam), x, state)?;
    }
    Ok(())
}

/// Least squares over all lines, the maps cut to the lowest harmonics along the undersampled axis.
fn generalized<S: Ops + dynamic::Ops>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    rasters: &[Raster],
    x: &mut S::Vector,
    rec: &Record<S>,
) -> Result<()> {
    let (c, most) = (i.coils, p.count("harmonics")?);
    let plane = (c.grid.h, c.grid.w);
    let maps = (i.maps.as_ref())
        .ok_or_else(|| Error::Value("smash: calibration=\"generalized\" requires maps".into()))?;
    if rasters.iter().any(|r| r.line_step != rasters[0].line_step) {
        return Err(Error::Value(
            "smash: the masks of one call must have their lines along the same axis".into(),
        ));
    }
    let r = &rasters[0];
    let mut kept = vec![0.0f32; c.grid.plane()];
    for l in (0..r.lines).filter(|l| l.abs_diff(r.lines / 2) <= most) {
        (0..r.along).for_each(|a| kept[r.at(l, a)] = 1.0);
    }
    let kept = s.weights(&kept)?;
    let n = c.coils * c.grid.plane();
    let (mut own, mut tmp) = (s.vector(n)?, s.vector(n)?);
    dynamic::Ops::share(s, maps, &mut own)?;
    s.fft2c(plane, false, &mut own, &mut tmp)?;
    s.weigh(&c, (&kept, Lead::ONE), &mut own)?;
    s.fft2c(plane, true, &mut own, &mut tmp)?;
    let maps = Lead {
        items: c.grid.items,
        frames: 1,
    };
    let mut a = Sense::new(s, Coils { maps, ..c }, Some(own), i.mask)?;
    cg_on(s, &mut a, (i.y, None, None), p, x, rec)
}
