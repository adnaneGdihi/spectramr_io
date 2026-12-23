//! `iht`: iterative hard thresholding of the wavelet detail coefficients.

use crate::core::error::Result;
use crate::kernels::wavelet::Bank;
use crate::sample::args::Ty;
use crate::solvers::Backend;
use crate::solvers::algo::fista::FISTA;
use crate::solvers::measure::INCOHERENCE;
use crate::solvers::meta::*;
use crate::solvers::methods::l1_wavelet::{WAVELET, bank, levels_fit};
use crate::solvers::methods::sparse::{LIPSCHITZ, STOP, solve};
use crate::solvers::methods::{Inputs, Record, Stat};
use crate::solvers::params::{Default, Must, ParamSpec, Params, SCALE};
use crate::solvers::reg::{Pair, Prox};
use crate::solvers::space::{Coef, Corner, Norm, Op, per};
use crate::solvers::splitting::Group;

const WEIGHT: &[ParamSpec] = &[
    ParamSpec {
        name: "lam",
        ty: Ty::Number,
        default: Default::Required,
        must: Must::AtLeast(0.0),
        doc: "The threshold is lam / L, L the bound of ||A||^2, as in l1_wavelet, with lam relative \
              to the item's max |A^H y|. The best value depends on the data; try 0.005 to 0.1.",
    },
    SCALE,
];

pub static META: SolverMeta = SolverMeta {
    name: "iht",
    doc: "Compressed-sensing SENSE with a count instead of an L1 norm: a local minimum of \
          1/2 ||A x - y||^2 + lam^2 / (2 L) ||D Psi x||_0, by x = H(x - A^H (A x - y) / L), H \
          keeping the wavelet details above lam / L. No shrinkage bias, but no guarantee either: \
          the result depends on the start, and x_init from l1_wavelet is a good one. A coefficient \
          at the threshold is kept or removed by its last bit, so two devices agree to rounding \
          only where none is. The objective counts the details above half the threshold, which \
          at max_iter=0, before any was removed, leaves out the smaller ones.",
    citation: "Blumensath and Davies, Appl Comput Harmon Anal 27:265 (2009); J Fourier Anal Appl \
               14:629 (2008)",
    family: Family::Proximal,
    algorithm: FISTA,
    operator: "sense_cartesian",
    regularisers: &[Pair {
        g: "l0_of_details",
        transform: "orthonormal_wavelet",
        exact_prox: true,
        quadratic: false,
    }],
    tier: 3,
    input_domain: Domain::Kspace,
    solve_domain: Domain::Image,
    output_domain: Domain::Image,
    trajectory: Trajectory::Cartesian,
    sampling: Sampling::Incoherent,
    accel_limit: "none hard",
    workflows: RECONSTRUCTED,
    task: Task::Reconstruction,
    signal_model: None,
    voxelwise: false,
    coupled: &[],
    map_sets: Axis::One,
    required: &[Input::Mask, Input::Maps],
    optional: &[Input::Weights, Input::InitialImage, Input::Adjoint],
    arrays: &[],
    outputs: &[IMAGE],
    quality: &[INCOHERENCE],
    linear: false,
    convergence: Convergence::Conditional,
    exact_prox: true,
    draws: false,
    params: &[WEIGHT, WAVELET, &[LIPSCHITZ], STOP],
    refuse: levels_fit,
};

/// `step lam^2 / 2` times the number of details above `step lam`, for the one step the iteration
/// takes.
struct Count<S: Backend> {
    lam: S::Scalars,
    /// `step lam`.
    t: S::Scalars,
    bank: Bank,
    taps: S::Weights,
    plane: (usize, usize),
    free: Corner,
    coef: S::Vector,
    tmp: S::Vector,
}

impl<S: Backend> Prox<S> for Count<S> {
    fn value(&mut self, s: &S, x: &S::Vector, out: &S::Scalars) -> Result<()> {
        s.copy(x, &mut self.coef)?;
        let (plane, c) = (self.plane, &mut self.coef);
        s.wavelet(&self.bank, &self.taps, plane, false, c, &mut self.tmp)?;
        // A kept coefficient is above the threshold and a removed one is rounding.
        let half = |t| Coef { k: 0.5, s: Some(t) };
        s.group(half(&self.t), 1, Group::Count, plane, self.free, c)?;
        s.measure(Norm::One, plane, self.free, c, out)?;
        s.map(Op::Mul, per(out), half(&self.t), out)?;
        s.map(Op::Mul, per(out), per(&self.lam), out)
    }

    fn prox(&mut self, s: &S, _: &S::Scalars, x: &mut S::Vector) -> Result<()> {
        let (b, t, plane) = (&self.bank, &self.taps, self.plane);
        s.wavelet(b, t, plane, false, x, &mut self.tmp)?;
        s.group(per(&self.t), 1, Group::Hard, plane, self.free, x)?;
        s.wavelet(b, t, plane, true, x, &mut self.tmp)
    }
}

pub fn run<S: Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let g = i.coils.grid;
    solve(s, i, p, &mut out[0], rec, |s, lam| {
        let bank = bank(p)?;
        let t = s.scalars(0.0)?;
        s.map(Op::Mul, per(rec.at(Stat::Step)), per(&lam), &t)?;
        Ok(Count {
            t,
            lam,
            taps: s.weights(&bank.taps())?,
            free: bank.coarse(g.h, g.w)?,
            plane: (g.h, g.w),
            coef: s.vector(g.n())?,
            tmp: s.vector(g.n())?,
            bank,
        })
    })
}
