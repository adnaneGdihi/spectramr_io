//! `vdamp`: variable density approximate message passing (Millard, Hess, Mailhe and Tanner,
//! arXiv:2003.02701, algorithm 2) for one coil and a mask drawn from a known density `p(k)`.
//!
//! From `r~ = 0`, with `Psi` an orthonormal wavelet and `P = diag(p)`:
//!
//! `z = M (y - F Psi^H r~)`, `r = r~ + Psi F^H P^-1 z`,
//! `tau_b = sum_k |F psi_b|^2(k) M(k) / p(k) ((1 / p(k) - 1) |z(k)|^2 + sigma^2)`,
//! `g = soft(r, t_b)` with `t_b` of least complex SURE, `alpha_b` the mean of its derivative and
//! `r~ = c_b (g - alpha_b r)`.
//!
//! `r` is the truth plus noise that is nearly Gaussian with the variance `tau_b` on each band, so
//! the thresholds need no tuning. The image is `Psi^H g + F^H M (y - F Psi^H g)`.
//!
//! There is no objective. The residual reported is the change of `r~`, `||r~_{k+1} - r~_k||`
//! relative to the first `||r||`. On small images and at high acceleration the iteration can leave
//! its solution: an item whose change exceeds the first `||r||` ends as `diverged`, with the
//! estimate of the smallest change.

use super::bands::{Band, Damp, GRID};
use crate::core::error::{Error, Result};
use crate::sample::args::Ty;
use crate::solvers::Backend;
use crate::solvers::algo::stop::Gate;
use crate::solvers::algo::{Algorithm, Takes};
use crate::solvers::check::Shape;
use crate::solvers::measure::INCOHERENCE;
use crate::solvers::meta::*;
use crate::solvers::methods::l1_wavelet::{WAVELET, bank, levels_fit};
use crate::solvers::methods::{Inputs, Record, Stat};
use crate::solvers::noncart::held;
use crate::solvers::params::{Default, Must, ParamSpec, Params, stop_each};
use crate::solvers::reg::Pair;
use crate::solvers::reg::wavelet::{self, Details};
use crate::solvers::space::{C32, Lead, Space, num};
use crate::solvers::space_cpu::CpuSpace;
use crate::solvers::splitting::pocs::Watch;

const VDAMP: Algorithm = Algorithm {
    name: "vdamp",
    takes: Takes::ExactProx,
};
const SOFT: Pair = Pair {
    g: "sure_soft_threshold",
    ..wavelet::PAIR
};
const PROBABILITY: ArraySpec = ArraySpec::real(
    "probability",
    2,
    "(H, W) per item or once for all: the chance p in (0, 1] with which the mask took each point, \
     independently of the others.",
)
.per_item();
const OPTIONS: &[ParamSpec] = &[
    ParamSpec {
        name: "noise_std",
        ty: Ty::Number,
        default: Default::Number(0.0),
        must: Must::AtLeast(0.0),
        doc: "sqrt(E |n|^2) of the complex noise of a k-space sample, in the data's units.",
    },
    ParamSpec {
        name: "onsager",
        ty: Ty::Text,
        default: Default::Text("fitted"),
        must: Must::OneOf(&["fitted", "alpha"]),
        doc: "c of the correction: fitted is <r, g - alpha r> / ||g - alpha r||^2 (VDAMP-S), alpha \
              is 1 / (1 - alpha).",
    },
];

/// Runs all iterations by default: the fixed point is a statement about large images, not a minimum.
const STOP: &[ParamSpec] = &stop_each(20, 0.0, 1e-6);

pub static META: SolverMeta = SolverMeta {
    name: "vdamp",
    doc: "Parameter-free compressed sensing of one coil: approximate message passing for \
          variable-density masks, whose wavelet thresholds follow from the known sampling density \
          and SURE. The mask must have been drawn point by point from that density; fully sampled \
          lines, equispaced masks and several coils are outside its theory. It can diverge on small \
          images, which the status diverged reports.",
    citation: "Millard, Hess, Mailhe and Tanner, arXiv:2003.02701 (2020)",
    family: Family::Proximal,
    algorithm: VDAMP,
    operator: "fourier_masked",
    regularisers: &[SOFT],
    tier: 3,
    input_domain: Domain::Kspace,
    solve_domain: Domain::Image,
    output_domain: Domain::Image,
    trajectory: Trajectory::Cartesian,
    sampling: Sampling::Incoherent,
    accel_limit: "none hard",
    workflows: &[Workflow::Structural],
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
    arrays: &[PROBABILITY],
    outputs: &[IMAGE],
    quality: &[INCOHERENCE],
    linear: false,
    convergence: Convergence::None,
    exact_prox: true,
    draws: false,
    params: &[OPTIONS, WAVELET, STOP],
    refuse,
};

fn refuse(s: &Shape, p: &Params) -> Result<()> {
    let g = s.coils.grid;
    if s.coils.coils != 1 {
        return Err(Error::Value(format!(
            "vdamp: solves for one coil, got {}; its theory does not cover coil sensitivities",
            s.coils.coils
        )));
    }
    if !matches!(s.array("probability"), Some([_, h, w]) if (*h, *w) == (g.h, g.w)) {
        return Err(Error::Value(format!(
            "vdamp: probability must be ({}, {}) per item, got {:?}",
            g.h,
            g.w,
            s.array("probability")
        )));
    }
    if g.h.max(g.w) >> p.count("levels")? < 2 {
        return Err(Error::Value(
            "vdamp: a band of one coefficient has no statistics".into(),
        ));
    }
    levels_fit(s, p)
}

/// `|F psi_b|^2` of every band, `(bands, h, w)`: by orthonormality the spectrum of any one of its
/// functions, so one near the middle.
fn spectra(p: &Params, plane: (usize, usize), bands: &[Band]) -> Result<Vec<f32>> {
    let n = plane.0 * plane.1;
    let s = CpuSpace::new(1, 1);
    let mut psi = Details::new(&s, bank(p)?, plane, n, true)?;
    let mut tmp = s.vector(n)?;
    let mut all = Vec::with_capacity(bands.len() * n);
    for b in bands {
        let mut x = s.vector(n)?;
        let at = (b.at.0 + b.size.0 / 2) * plane.1 + b.at.1 + b.size.1 / 2;
        x.get_mut()?[at] = C32::new(1.0, 0.0);
        psi.apply(&s, true, &mut x)?;
        s.fft2c(plane, false, &mut x, &mut tmp)?;
        all.extend(x.get().iter().map(|z| z.norm_sqr()));
    }
    Ok(all)
}

/// `M / p`, `M (1 / p - 1) / p` and `sigma^2 M / p` per point and the items they hold.
struct Density<S: Space> {
    inverse: S::Weights,
    a: S::Weights,
    c: S::Weights,
    lead: Lead,
}

fn density<S: Backend>(
    s: &S,
    i: &Inputs<S>,
    sigma: f64,
    n: usize,
    items: usize,
) -> Result<Density<S>> {
    let (p, own, _) = held(META.name, &i.arrays, "probability")?;
    let of = i.mask.1.items.max(own);
    let mut all = [vec![0f32; of * n], vec![0f32; of * n], vec![0f32; of * n]];
    if let (Some(m), Some(p)) = (s.host(&i.mask.0)?, s.host(p)?) {
        for e in 0..of * n {
            let at = |v: &[f64]| v[e % v.len()];
            let (m, p) = (at(&m), at(&p));
            if m == 0.0 {
                continue;
            }
            if !(p > 0.0 && p <= 1.0) {
                return Err(Error::Value(format!(
                    "vdamp: probability must lie in (0, 1] where the mask samples, got {p}"
                )));
            }
            all[0][e] = (1.0 / p) as f32;
            all[1][e] = ((1.0 / p - 1.0) / p) as f32;
            all[2][e] = (sigma * sigma / p) as f32;
        }
    }
    debug_assert!(of == 1 || of == items);
    Ok(Density {
        inverse: s.weights(&all[0])?,
        a: s.weights(&all[1])?,
        c: s.weights(&all[2])?,
        lead: Lead {
            items: of,
            frames: 1,
        },
    })
}

pub fn run<S: Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let (x, y, c) = (&mut out[0], i.y.kspace()?, i.coils);
    let (plane, n) = ((c.grid.h, c.grid.w), c.grid.n());
    let bands = Band::all(plane, p.count("levels")?);
    let power = s.weights(&spectra(p, plane, &bands)?)?;
    let of = density(s, &i, p.number("noise_std")?, n, c.grid.items)?;
    let mask = (&i.mask.0, i.mask.1);
    let mut psi = Details::new(s, bank(p)?, plane, n, true)?;
    let vector = || s.vector(n);
    let (mut z, mut r, mut g) = (vector()?, vector()?, vector()?);
    let (mut next, mut tmp) = (vector()?, vector()?);
    let (mut tau, mut t) = (s.small(bands.len())?, s.small(bands.len())?);
    let mut work = s.small(GRID)?;
    let fitted = p.text("onsager")? == "fitted";
    let (mut old, mut last) = (vector()?, vector()?);
    let (size, spare) = (s.scalars(0.0)?, s.scalars(0.0)?);
    let rule = p.rule(S::HOST)?;
    let mut gate = Gate::new(s, rule)?;
    let mut watch = Watch::new(s, n, &g)?;
    for k in 0..gate.left(rule.max_iter) {
        // z = M (y - F Psi^H r~).
        s.copy(&next, &mut z)?;
        psi.apply(s, true, &mut z)?;
        s.fft2c(plane, false, &mut z, &mut tmp)?;
        s.axpby(num(1.0), y, num(-1.0), &mut z)?;
        s.weigh(&c, mask, &mut z)?;
        s.spread(&power, (&of.a, &of.c, of.lead.items), &z, &mut tau)?;
        s.weigh(&c, (&of.inverse, of.lead), &mut z)?;
        s.fft2c(plane, true, &mut z, &mut tmp)?;
        psi.apply(s, false, &mut z)?;
        s.axpbz(num(1.0), &next, num(1.0), &z, &mut r)?;
        if k == 0 {
            s.dot(&r, &r, &gate.reference2)?;
        }
        s.copy(&next, &mut old)?;
        s.copy(&g, &mut last)?;
        for (b, &band) in bands.iter().enumerate() {
            let job = Damp {
                width: plane.1,
                index: (b, bands.len()),
                band,
                fitted,
            };
            s.damp(&job, (&r, &tau), &mut t, &mut work, (&mut g, &mut next))?;
        }
        s.dot_diff((&next, &old), (&next, &old), &size)?;
        gate.sized(s, &size, &spare)?;
        s.hold(&gate.active, &old, &mut next)?;
        s.hold(&gate.active, &last, &mut g)?;
        watch.keep(s, &gate, &g)?;
        watch.exceeded(s, &gate)?;
        if !gate.round(s, |_, _| Ok(()))? {
            break;
        }
    }
    watch.give_back(s, &gate, &mut g)?;
    // x = Psi^H g + F^H M (y - F Psi^H g).
    s.copy(&g, x)?;
    psi.apply(s, true, x)?;
    s.copy(x, &mut z)?;
    s.fft2c(plane, false, &mut z, &mut tmp)?;
    s.axpby(num(1.0), y, num(-1.0), &mut z)?;
    s.weigh(&c, mask, &mut z)?;
    s.dot(&z, &z, rec.at(Stat::DataResidual))?;
    s.fft2c(plane, true, &mut z, &mut tmp)?;
    s.axpby(num(1.0), &z, num(1.0), x)?;
    rec.gate(s, &gate)
}
