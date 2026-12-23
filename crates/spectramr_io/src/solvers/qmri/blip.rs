//! `blip`: projected Landweber on the dictionary's cone for fingerprinting from undersampled
//! Cartesian k-space.
//!
//! `x <- P(x + mu A^H (y - A x))`, `P` the voxelwise match `x_v <- m0 d_k`. `P` is the nearest
//! point of a union of lines, so a step with `mu ||A dx||^2 <= ||dx||^2` does not raise
//! `||A x - y||`: every step tries Davies's `N / M` and is halved per item until that holds, which
//! at `1 / L` it always does. A step size that only shrinks stops in a wrong fixed point.

use super::{Detect, Ops};
use crate::core::error::{Error, Result};
use crate::sample::args::Ty;
use crate::solvers::algo::stop::Gate;
use crate::solvers::algo::{Algorithm, Takes};
use crate::solvers::check::Shape;
use crate::solvers::fit::{ARRAYS, CHUNK, Compress, MAX_T, Match};
use crate::solvers::meta::*;
use crate::solvers::methods::{Array, Inputs, Record, Stat};
use crate::solvers::ops::{Operator, sense::Sense};
use crate::solvers::params::{Default, Must, ParamSpec, Params, stop};
use crate::solvers::space::{Norm, Op, num, per};

const IHT: Algorithm = Algorithm {
    name: "iht",
    takes: Takes::Nothing,
};

const STOP: &[ParamSpec] = &stop(100, 1e-4, 1e-7);
const SIGNIFICANCE: ParamSpec = ParamSpec {
    name: "significance",
    ty: Ty::Number,
    default: Default::Number(0.005),
    must: Must::Above(0.0),
    doc: "Level of the noise test behind valid: the chance that a voxel of pure noise passes.",
};

const MARGIN: ParamSpec = ParamSpec {
    name: "margin",
    ty: Ty::Number,
    default: Default::Number(2.0),
    must: Must::Above(0.0),
    doc: "valid needs the voxel's energy above margin times the largest one noise alone gives an \
          atom. The default is empirical: the iteration can amplify noise beyond that bound.",
};
/// A voxel under this share of `T max|x|^2`, which bounds the item's largest energy, is
/// rounding or an unconverged remnant, not signal.
const ROUNDING: f64 = 1e-8;
/// The atom indices travel in a float32 table.
const MAX_ATOMS: usize = 1 << 24;

pub static META: SolverMeta = SolverMeta {
    name: "blip",
    doc: "Projected Landweber for fingerprinting: x <- P_D(x + mu A^H(y - A x)) over the coupled \
          transient axis, P_D the dictionary match x = m0 d; each step tries mu = N/M and halves it \
          while the residual would rise, down to 1/L. image is the series x; match is |<x, z>| / (||x|| ||z||) with the \
          data-consistent z = x + A^H(y - A x) / L; valid needs the voxel's energy above what \
          noise of the residual's level gives (significance, margin) and its match above that of \
          noise; match is returned for every voxel. The rule is conservative: at a noise level \
          of 0.3 on unit maps only 1 to 34 % of the object is valid; through aliasing up to 5 % \
          of an empty background passes.",
    citation: "Davies et al., SIAM J Imaging Sci 7:2623 (2014)",
    family: Family::ModelBased,
    algorithm: IHT,
    operator: "sense_cartesian",
    regularisers: &[],
    tier: 3,
    input_domain: Domain::Kspace,
    solve_domain: Domain::Image,
    output_domain: Domain::Image,
    trajectory: Trajectory::Cartesian,
    sampling: Sampling::Incoherent,
    accel_limit: "none hard",
    workflows: &[Workflow::Fingerprinting],
    task: Task::ParameterMapping,
    signal_model: None,
    voxelwise: false,
    coupled: &["transient"],
    map_sets: Axis::One,
    required: &[Input::Mask, Input::Maps],
    optional: &[Input::Weights],
    arrays: ARRAYS,
    outputs: &[
        IMAGE,
        OutputSpec {
            name: "parameters",
            real: true,
            unit: "as_table",
            dims: &[Dim::Of("table", 1), Dim::Plane],
        },
        OutputSpec {
            name: "m0",
            real: false,
            unit: "as_input",
            dims: &[Dim::Plane],
        },
        OutputSpec {
            name: "match",
            real: true,
            unit: "ratio",
            dims: &[Dim::Plane],
        },
        OutputSpec {
            name: "valid",
            real: true,
            unit: "ratio",
            dims: &[Dim::Plane],
        },
    ],
    quality: &[],
    linear: false,
    convergence: Convergence::None,
    exact_prox: true,
    draws: false,
    params: &[STOP, &[SIGNIFICANCE, MARGIN, CHUNK]],
    refuse,
};

fn refuse(s: &Shape, p: &Params) -> Result<()> {
    let t = s.coils.grid.frames;
    let (d, table) = (s.array("dictionary"), s.array("table"));
    let fits = d
        .zip(table)
        .is_some_and(|(d, q)| d[1] == t && d[0] == q[0] && d[0] <= MAX_ATOMS);
    let alpha = p.number("significance")?;
    if !fits || !(3..=MAX_T).contains(&t) || p.count("chunk")? > 65536 || alpha > 1.0 {
        return Err(Error::Value(format!(
            "blip: needs k-space (..., T, C, H, W) with 3 <= T <= {MAX_T}, a dictionary (N, T) \
             with N <= {MAX_ATOMS}, a table (N, P), chunk <= 65536 and significance <= 1; got T = \
             {t}, dictionary {d:?}, table {table:?}, significance {alpha}"
        )));
    }
    Ok(())
}

/// The vectors of one iteration: the iterate, the candidate `P(x + mu (b - N x))` and `N` of both.
struct State<S: Ops> {
    x: S::Vector,
    nx: S::Vector,
    new: S::Vector,
    n_new: S::Vector,
    z: S::Vector,
    mu: S::Scalars,
    /// `||new - x||^2`.
    moved: S::Scalars,
}

pub fn run<S: crate::solvers::Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let Inputs {
        coils,
        y,
        maps,
        mask,
        arrays,
        ..
    } = i;
    let (mut dictionary, mut table) = (None, None);
    for x in &arrays {
        match &x.data {
            Array::Complex(v) if x.name == ARRAYS[0].name => dictionary = Some((v, &x.dims)),
            Array::Real(v) if x.name == ARRAYS[1].name => table = Some((v, &x.dims)),
            _ => {}
        }
    }
    let missing = || Error::Value("blip: requires a dictionary and a table".into());
    let (dictionary, d) = dictionary.ok_or_else(missing)?;
    let (table, q) = table.ok_or_else(missing)?;
    let (atoms, columns) = (d[0], q[1]);
    let (g, y) = (coils.grid, y.kspace()?);
    let job = Match {
        samples: g.frames,
        atoms,
        columns: 1,
        h_w: g.plane(),
        chunk: p.count("chunk")?.min(atoms),
        compress: Compress::None,
    };
    let full = Match { columns, ..job };
    // Matching against the atoms' own indices says which atom each voxel took.
    let index: Vec<f32> = (0..atoms).map(|k| k as f32).collect();
    let index = s.weights(&index)?;
    // One voxel of zeros: a zero atom is refused here, in setup, for both backends.
    let mut probe = s.vector(5)?;
    let silent = s.vector(g.frames)?;
    let one = Match { h_w: 1, ..job };
    s.dict_match(&one, (dictionary, &index), &silent, &mut probe)?;
    let held = s.atom_projector(&job, dictionary)?;
    let mut found = s.vector(job.planes() * g.plane())?;
    let mut all = s.vector(full.planes() * g.plane())?;

    // What the noise test needs of the sampling, before `Sense` takes the mask.
    let peak = s.scalars(0.0)?;
    s.weight_peak((&mask.0, mask.1), (g.h, g.w), &peak)?;
    s.map(Op::Mul, per(&peak), per(&peak), &peak)?;
    let mut a = Sense::new(s, coils, maps, mask)?;
    let n = a.image_len();
    let mut ones = s.vector(a.data_len())?;
    s.fill(1.0, &mut ones)?;
    let measured = s.scalars(0.0)?;
    a.misfit(s, None, &ones, &measured)?;

    let mut st = State::<S> {
        x: s.vector(n)?,
        nx: s.vector(n)?,
        new: s.vector(n)?,
        n_new: s.vector(n)?,
        z: s.vector(n)?,
        mu: s.scalars(0.0)?,
        moved: s.scalars(0.0)?,
    };
    let mut b = s.vector(n)?;
    a.rhs(s, y, &mut b)?;
    rec.norm2(s, &mut a, None)?;
    let lipschitz = rec.at(Stat::Lipschitz);
    let (low, above, scratch) = (s.scalars(0.0)?, s.scalars(0.0)?, s.scalars(0.0)?);
    let (change, keep) = (s.scalars(0.0)?, s.scalars(0.0)?);
    s.map(Op::Div, num(1.0), per(lipschitz), &low)?;
    s.map(Op::Mul, num(1.0 + 1e-6), per(&low), &above)?;
    // `mu = max(N / M, 1) / L`, `N / M` the elements of the data per unit of weight measured.
    let top = s.scalars(0.0)?;
    s.map(Op::Mul, num(a.data_len() as f64), per(&peak), &top)?;
    s.map(Op::Div, per(&top), per(&measured), &top)?;
    s.map(Op::Mul, per(&top), per(&low), &top)?;
    s.map(Op::Add, per(&top), num(0.0), &st.mu)?;

    let rule = p.rule(S::HOST)?;
    let mut gate = Gate::new(s, rule)?;
    s.zero(&mut st.x)?;
    s.zero(&mut st.nx)?;
    let mut candidate = |s: &S, a: &mut Sense<S>, st: &mut State<S>| {
        // `z = x + mu (b - N x)`.
        s.copy(&b, &mut st.z)?;
        s.axpby(num(-1.0), &st.nx, num(1.0), &mut st.z)?;
        s.axpby(num(1.0), &st.x, per(&st.mu), &mut st.z)?;
        s.project_atoms(&held, &job, (dictionary, &index), &st.z, &mut found)?;
        s.synthesize(g.plane(), dictionary, &found, &mut st.new)?;
        a.normal(s, &st.new, &mut st.n_new)?;
        s.dot_diff((&st.new, &st.x), (&st.new, &st.x), &st.moved)
    };
    candidate(s, &mut a, &mut st)?;
    for _ in 0..rule.max_iter {
        // Accept where `mu <Nd, d> <= ||d||^2`, or `mu` is already `1 / L`.
        s.dot_diff((&st.new, &st.x), (&st.n_new, &st.nx), &change)?;
        s.map(Op::Mul, per(&st.mu), per(&change), &change)?;
        s.map(Op::Sub, per(&change), per(&st.moved), &change)?;
        s.map(Op::Gt, per(&change), num(0.0), &change)?;
        s.map(Op::Gt, per(&st.mu), per(&above), &scratch)?;
        s.map(Op::Gate, per(&change), per(&scratch), &change)?;
        s.map(Op::Gate, per(&change), per(&gate.active), &change)?;
        s.map(Op::Sub, num(1.0), per(&change), &keep)?;
        s.map(Op::Gate, per(&keep), per(&gate.active), &keep)?;
        s.hold(&keep, &st.x, &mut st.new)?;
        s.hold(&keep, &st.nx, &mut st.n_new)?;
        std::mem::swap(&mut st.x, &mut st.new);
        std::mem::swap(&mut st.nx, &mut st.n_new);
        // A rejected item halves `mu`, never below `1 / L`; an accepted one tries `top` again.
        s.map(Op::Mul, num(0.5), per(&st.mu), &scratch)?;
        s.map(Op::Max, per(&scratch), per(&low), &scratch)?;
        s.map(Op::Sub, per(&scratch), per(&top), &scratch)?;
        s.map(Op::Mul, per(&scratch), per(&change), &scratch)?;
        s.map(Op::Add, per(&top), per(&scratch), &scratch)?;
        s.map(Op::Sub, per(&scratch), per(&st.mu), &scratch)?;
        s.map(Op::Mul, per(&scratch), per(&gate.active), &scratch)?;
        s.map(Op::Add, per(&st.mu), per(&scratch), &st.mu)?;
        candidate(s, &mut a, &mut st)?;
        gate.finite(s, &st.moved)?;
        let more = gate.round(s, |s, g| {
            s.map(Op::Add, per(&st.moved), num(0.0), &g.size2)?;
            s.dot(&st.new, &st.new, &g.reference2)
        })?;
        if !more {
            break;
        }
    }
    rec.gate(s, &gate)?;
    if rule.tol == 0.0 {
        let r = rec.at(Stat::Residual);
        s.dot(&st.new, &st.new, &scratch)?;
        s.map(Op::Div, per(&st.moved), per(&scratch), r)?;
        s.map(Op::Sqrt, per(r), num(0.0), r)?;
    }
    rec.put(s, Stat::Step, per(&st.mu))?;
    s.measure(Norm::Peak, (g.h, g.w), (0, 0), &b, &scratch)?;
    rec.put(s, Stat::DataScale, per(&scratch))?;
    rec.objective(s, &mut a, (&st.x, y), None)?;

    // `z = x + (b - N x) / L`, the data-consistent series of the last iterate.
    s.copy(&b, &mut st.z)?;
    s.axpby(num(-1.0), &st.nx, num(1.0), &mut st.z)?;
    s.axpby(num(1.0), &st.x, per(&low), &mut st.z)?;
    s.dict_match(&full, (dictionary, table), &st.x, &mut all)?;
    // `E_min = margin ln(N / alpha) sigma^2 / f`, `sigma^2 = 2 J / n` of the residual and `f`
    // the measured share.
    let tail = (atoms as f64 / p.number("significance")?).ln();
    let factor = 2.0 * p.number("margin")? * tail * a.data_len() as f64;
    let energy = &change;
    s.map(Op::Mul, num(factor), per(rec.at(Stat::Objective)), energy)?;
    s.map(Op::Mul, per(energy), per(&peak), energy)?;
    s.map(Op::Div, per(energy), per(&measured), energy)?;
    s.map(Op::Div, per(energy), per(&measured), energy)?;
    s.measure(Norm::Peak, (g.h, g.w), (0, 0), &st.x, &scratch)?;
    s.map(Op::Mul, per(&scratch), per(&scratch), &scratch)?;
    s.map(
        Op::Mul,
        num(ROUNDING * g.frames as f64),
        per(&scratch),
        &scratch,
    )?;
    s.map(Op::Max, per(energy), per(&scratch), energy)?;
    let alpha = p.number("significance")?;
    let noise = 1.0 - (alpha / atoms as f64).powf(1.0 / (g.frames - 1) as f64);
    let detect = Detect {
        frames: g.frames,
        h_w: g.plane(),
        coils: a.maps().map_or(0, |_| coils.coils),
        maps: (coils.maps.items, coils.maps.frames),
        columns,
        match_min: noise.sqrt(),
    };
    s.detect(&detect, &st.x, &st.z, a.maps(), energy, &mut all)?;
    s.copy(&st.x, &mut out[0])?;
    s.unstack(g.plane(), &all, &mut out[1..])
}
