//! `constrained_sense`: least squares over a set of images, by accelerated projected gradients.

use crate::core::error::{Error, Result};
use crate::sample::args::Ty;
use crate::solvers::Backend;
use crate::solvers::algo::fista::FISTA;
use crate::solvers::dynamic::Ops;
use crate::solvers::meta::*;
use crate::solvers::methods::sparse::{OPTIONS, STOP, Start, descend};
use crate::solvers::methods::{Array, Inputs, Record};
use crate::solvers::ops::sense::Sense;
use crate::solvers::params::{Default, Must, ParamSpec, Params};
use crate::solvers::reg::{Pair, Prox};
use crate::solvers::space::{Coils, Lead, Op, num};
use crate::solvers::splitting::Set;

const SETS: &[ParamSpec] = &[
    ParamSpec {
        name: "values",
        ty: Ty::Text,
        default: Default::Text("real"),
        must: Must::OneOf(&["real", "nonneg", "phase", "complex"]),
        doc: "What a pixel may be: real; nonneg, real and not negative; phase, a real multiple of \
              exp(i angle(phase)) with the array phase, so also its negative; complex, anything. The first three need \
              coil maps that carry the receive phase, so that the image has none of its own.",
    },
    ParamSpec {
        name: "upper",
        ty: Ty::Maybe(&Ty::Number),
        default: Default::None,
        must: Must::Above(0.0),
        doc: "The largest |x|, in the units of the image.",
    },
];

const SUPPORT: ArraySpec = ArraySpec::real(
    "support",
    2,
    "(H, W) per item or once for all: 1 where the image may be nonzero, 0 elsewhere; no other \
     value.",
)
.per_item()
.optional();
const PHASE: ArraySpec = ArraySpec::complex(
    "phase",
    2,
    "(H, W) per item or once for all: an image whose phase the result has, such as a low-resolution \
     one; its magnitude is not read, and where it is 0 the phase is taken as 0. For values=\"phase\".",
)
.per_item()
.optional();

pub static META: SolverMeta = SolverMeta {
    name: "constrained_sense",
    doc: "SENSE over a convex set: argmin 1/2 ||A x - y||^2 subject to x real, not negative or of \
          a known phase, inside a known support and |x| <= upper, any of them together.",
    citation: "Beck and Teboulle, SIAM J Imaging Sci 2:183 (2009); Samsonov et al., Magn Reson Med \
               52:1397 (2004)",
    family: Family::Proximal,
    algorithm: FISTA,
    operator: "sense_cartesian",
    regularisers: &[Pair {
        g: "indicator",
        transform: "identity",
        exact_prox: true,
        quadratic: false,
    }],
    tier: 2,
    input_domain: Domain::Kspace,
    solve_domain: Domain::Image,
    output_domain: Domain::Image,
    trajectory: Trajectory::Cartesian,
    sampling: Sampling::Any,
    accel_limit: "none hard; a constraint removes unknowns, not noise",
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
    optional: &[Input::Weights, Input::InitialImage, Input::Adjoint],
    arrays: &[SUPPORT, PHASE],
    outputs: &[IMAGE],
    quality: &[],
    linear: false,
    convergence: Convergence::Convex,
    exact_prox: true,
    draws: false,
    params: &[SETS, OPTIONS, STOP],
    refuse: |s, p| {
        let grid = [s.coils.grid.h, s.coils.grid.w];
        for name in ["support", "phase"] {
            match s.array(name) {
                Some(d) if !d.ends_with(&grid) => {
                    return Err(Error::Value(format!(
                        "constrained_sense: {name} must be {grid:?}, got {d:?}"
                    )));
                }
                _ => {}
            }
        }
        let phase = p.text("values")? == "phase";
        if phase != s.array("phase").is_some() {
            return Err(Error::Value(
                "constrained_sense: values=\"phase\" and the array phase go together".into(),
            ));
        }
        if p.text("values")? == "complex"
            && s.array("support").is_none()
            && p.maybe("upper")?.is_none()
        {
            return Err(Error::Value(
                "constrained_sense: values=\"complex\" without support and upper constrains \
                 nothing: cg_sense solves it"
                    .into(),
            ));
        }
        Ok(())
    },
};

/// The projection on the intersection. The support and the disc hold 0 and act on a pixel alone,
/// and the other sets are lines and half-lines from 0: one projection after the other is the
/// projection on all.
struct Within<'a, S: Backend> {
    set: Option<Set>,
    phase: Option<S::Vector>,
    support: Option<(&'a S::Weights, Lead)>,
    upper: Option<f64>,
    image: Coils,
}

impl<S: Backend> Prox<S> for Within<'_, S> {
    /// 0: an iterate is a projection.
    fn value(&mut self, s: &S, _: &S::Vector, out: &S::Scalars) -> Result<()> {
        s.map(Op::Add, num(0.0), num(0.0), out)
    }

    fn prox(&mut self, s: &S, _: &S::Scalars, x: &mut S::Vector) -> Result<()> {
        if let Some(set) = self.set {
            s.project(set, self.phase.as_ref(), x)?;
        }
        if let Some(w) = self.support {
            s.weigh(&self.image, w, x)?;
        }
        match self.upper {
            Some(r) => s.clip(num(r), (self.image.grid.h, self.image.grid.w), (0, 0), x),
            None => Ok(()),
        }
    }
}

/// Values of the support other than 0 and 1, by which the product is no projection. One read, in
/// setup; `once` is overwritten.
fn refuse_support<S: Backend>(
    s: &S,
    image: &Coils,
    w: (&S::Weights, Lead),
    once: &mut S::Vector,
) -> Result<()> {
    let mut twice = s.vector(image.grid.n())?;
    // The phasors of 0 are 1, so `once` is w and `twice` w^2.
    s.zero(once)?;
    s.project(Set::Phasor, None, once)?;
    s.weigh(image, w, once)?;
    s.copy(once, &mut twice)?;
    s.weigh(image, w, &mut twice)?;
    let off = s.scalars(0.0)?;
    s.dot_diff((&twice, once), (&twice, once), &off)?;
    match (s.read(&off)?).and_then(|v| v.iter().position(|v| *v != 0.0)) {
        Some(e) => Err(Error::Value(format!(
            "constrained_sense: the values of support must be 0 or 1, those of item {e} are not"
        ))),
        None => Ok(()),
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
    let image = Coils {
        sets: 1,
        coils: 1,
        maps: Lead::ONE,
        ..i.coils
    };
    let phase = match i.complex(PHASE.name) {
        Some((given, _)) => {
            let mut own = s.vector(g.n())?;
            Ops::share(s, given, &mut own)?;
            s.project(Set::Phasor, None, &mut own)?;
            Some(own)
        }
        None => None,
    };
    let support = i.arrays.iter().find_map(|a| match &a.data {
        Array::Real(v) if a.name == SUPPORT.name => Some((
            v,
            Lead {
                items: a.items,
                frames: 1,
            },
        )),
        _ => None,
    });
    if let Some(w) = support {
        refuse_support(s, &image, w, &mut out[0])?;
    }
    let set = match p.text("values")? {
        "real" => Some(Set::Real),
        "nonneg" => Some(Set::NonNeg),
        "phase" => Some(Set::Phase),
        "complex" => None,
        other => return Err(Error::Value(format!("unknown values {other:?}"))),
    };
    let r = Within {
        set,
        phase,
        support,
        upper: p.maybe("upper")?,
        image,
    };
    let from = Start {
        y: i.y,
        x_init: i.x_init,
        plane: (g.h, g.w),
    };
    let mut a = Sense::new(s, i.coils, i.maps, i.mask)?;
    descend(s, &mut a, from, p, &mut out[0], rec, |_| Ok(r))
}
