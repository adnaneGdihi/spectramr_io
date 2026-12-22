//! `nlinv` and `enlive`: image and coil maps together from undersampled Cartesian data, by the
//! iteratively regularised Gauss-Newton method on [`Nlinv`]. The image is
//! `rho_m sqrt(sum_j |c_mj|^2)` and the maps `c_mj` over that root: the product `rho c` is all the
//! data fixes, so a global phase of each map set is free.

use super::super::algo::irgnm::{IRGNM, Options, irgnm};
use super::super::algo::stop::Rule;
use super::super::meta::*;
use super::super::methods::{Inputs, Record, Stat};
use super::super::ops::NonlinOp;
use super::super::params::{Default, Must, ParamSpec, Params};
use super::super::space::{Op, neg, num, per, status};
use super::Ops;
use super::model::{Nlinv, Planes};
use crate::core::error::{Error, Result};
use crate::sample::args::Ty;

const NEWTON: &[ParamSpec] = &[
    ParamSpec {
        name: "newton_steps",
        ty: Ty::Int,
        default: Default::Int(8),
        must: Must::AtLeast(1.0),
        doc: "Gauss-Newton steps: the regularisation. More fit more noise.",
    },
    ParamSpec {
        name: "alpha0",
        ty: Ty::Number,
        default: Default::Number(1.0),
        must: Must::Above(0.0),
        doc: "The first regularisation weight, on data scaled to norm 100.",
    },
    ParamSpec {
        name: "q",
        ty: Ty::Number,
        default: Default::Number(0.5),
        must: Must::Above(0.0),
        doc: "alpha is multiplied by q after each step.",
    },
    ParamSpec {
        name: "sobolev_s",
        ty: Ty::Number,
        default: Default::Number(220.0),
        must: Must::AtLeast(0.0),
        doc: "s of the coil weight (1 + s |k|^2)^(-l/2).",
    },
    ParamSpec {
        name: "sobolev_l",
        ty: Ty::Number,
        default: Default::Number(32.0),
        must: Must::AtLeast(0.0),
        doc: "l of the coil weight.",
    },
    ParamSpec {
        name: "cg_iter",
        ty: Ty::Int,
        default: Default::Int(30),
        must: Must::AtLeast(1.0),
        doc: "Most CG iterations of one Newton step.",
    },
    ParamSpec {
        name: "cg_tol",
        ty: Ty::Number,
        default: Default::Number(0.1),
        must: Must::AtLeast(0.0),
        doc: "A step's CG ends at this residual relative to its right-hand side.",
    },
];

const MAP_SETS: &[ParamSpec] = &[ParamSpec {
    name: "map_sets",
    ty: Ty::Int,
    default: Default::Int(2),
    must: Must::AtLeast(1.0),
    doc: "Image and coil map sets solved together (ENLIVE).",
}];

/// The fraction of the central 8 x 8 block that is sampled.
fn centre(l: &Look) -> f64 {
    let (h, w) = l.plane;
    let (rows, cols) = (8.min(h), 8.min(w));
    let at = |r: usize, c: usize| l.mask[(h / 2 - rows / 2 + r) * w + w / 2 - cols / 2 + c];
    let seen: f32 = (0..rows)
        .flat_map(|r| (0..cols).map(move |c| at(r, c)))
        .sum();
    f64::from(seen) / (rows * cols) as f64
}

const CENTRE: QualityReq = QualityReq::new("centre_sampled", Limit::AtLeast(1.0), centre);

const MAPS: OutputSpec = OutputSpec {
    name: "maps",
    real: false,
    unit: "",
    dims: &[Dim::Sets, Dim::Coils, Dim::Plane],
};

const ENLIVE_IMAGE: OutputSpec = OutputSpec {
    dims: &[Dim::Count("map_sets"), Dim::Plane],
    ..IMAGE
};

const ENLIVE_MAPS: OutputSpec = OutputSpec {
    dims: &[Dim::Count("map_sets"), Dim::Coils, Dim::Plane],
    ..MAPS
};

fn no_maps(name: &str, maps: bool) -> Result<()> {
    if maps {
        return Err(Error::Value(format!(
            "{name} estimates the coil maps itself and does not read maps"
        )));
    }
    Ok(())
}

const fn row(
    name: &'static str,
    doc: &'static str,
    citation: &'static str,
    params: &'static [&'static [ParamSpec]],
    outputs: &'static [OutputSpec],
    refuse: fn(&super::super::check::Shape, &Params) -> Result<()>,
) -> SolverMeta {
    SolverMeta {
        name,
        doc,
        citation,
        family: Family::Nonlinear,
        algorithm: IRGNM,
        operator: "nlinv",
        regularisers: &[],
        tier: 2,
        input_domain: Domain::Kspace,
        solve_domain: Domain::ImageAndCoils,
        output_domain: Domain::ImageAndCoils,
        trajectory: Trajectory::Cartesian,
        sampling: Sampling::Any,
        accel_limit: "needs a sampled centre; no calibration region",
        workflows: RECONSTRUCTED,
        task: Task::Reconstruction,
        signal_model: None,
        voxelwise: false,
        coupled: &[],
        map_sets: Axis::One,
        required: &[Input::Mask],
        optional: &[Input::Weights],
        arrays: &[],
        outputs,
        quality: &[CENTRE],
        linear: false,
        convergence: Convergence::None,
        exact_prox: true,
        draws: false,
        params,
        refuse,
    }
}

pub static NLINV: SolverMeta = row(
    "nlinv",
    "Nonlinear inversion: image and Sobolev-smooth coil maps together, regularised by the number \
     of Gauss-Newton steps.",
    "Uecker et al., Magn Reson Med 60:674 (2008)",
    &[NEWTON],
    &[IMAGE, MAPS],
    |s, _| no_maps("nlinv", s.maps),
);

pub static ENLIVE: SolverMeta = row(
    "enlive",
    "ENLIVE: nlinv with several image and map sets, for data one map per coil cannot explain.",
    "Holme et al., Sci Rep 9:3034 (2019)",
    &[NEWTON, MAP_SETS],
    &[ENLIVE_IMAGE, ENLIVE_MAPS],
    |s, _| no_maps("enlive", s.maps),
);

/// Gram-Schmidt of the map sets' `c^` in turn, over all coils and pixels of an item (BART's
/// `noir2_orthogonalize`): equal starts would otherwise stay equal.
struct Orthogonal<S: Ops> {
    prev: S::Vector,
    cur: S::Vector,
    turned: S::Vector,
    size: S::Scalars,
    re: S::Scalars,
    im: S::Scalars,
}

impl<S: Ops> Orthogonal<S> {
    fn run(&mut self, s: &S, p: Planes, u: &mut S::Vector) -> Result<()> {
        let n = p.coils * p.hw();
        let at = |m: usize| p.image() + m * n;
        for m in 1..p.sets {
            s.part((u, at(m)), (&mut self.cur, 0), n)?;
            for k in 0..m {
                s.part((u, at(k)), (&mut self.prev, 0), n)?;
                s.turn(false, &self.prev, &mut self.turned)?;
                s.dot(&self.prev, &self.prev, &self.size)?;
                // <prev, cur> = Re<prev, cur> + i Re<i prev, cur>.
                for (v, out) in [(&self.prev, &self.re), (&self.turned, &self.im)] {
                    s.dot(v, &self.cur, out)?;
                    s.map(Op::Div, per(out), per(&self.size), out)?;
                }
                for (v, c) in [(&self.prev, &self.re), (&self.turned, &self.im)] {
                    s.axpby(neg(c), v, num(1.0), &mut self.cur)?;
                }
            }
            s.part((&self.cur, 0), (u, at(m)), n)?;
        }
        Ok(())
    }
}

pub fn run<S: Ops + super::super::noncart::Ops>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
    sets: usize,
) -> Result<()> {
    let g = i.coils.grid;
    let planes = Planes {
        items: g.items,
        sets,
        coils: i.coils.coils,
        h: g.h,
        w: g.w,
    };
    let w = planes.sobolev(p.number("sobolev_s")?, p.number("sobolev_l")?);
    let data = planes.coils * planes.hw();
    let coil_data = planes.coils_of(1, planes.coils);
    let (mask, lead) = i.mask;
    // Data of norm 100, as alpha0 expects.
    let mut y = s.vector(data)?;
    s.copy(i.y.kspace()?, &mut y)?;
    s.weigh(&coil_data, (&mask, lead), &mut y)?;
    let scale = s.scalars(0.0)?;
    s.dot(&y, &y, &scale)?;
    s.map(Op::Sqrt, per(&scale), num(0.0), &scale)?;
    s.map(Op::Div, num(100.0), per(&scale), &scale)?;
    s.scale(per(&scale), &mut y)?;

    let mut model = Nlinv::new(s, planes, (mask, lead), &w)?;
    let n = model.unknowns_len();
    let (mut u0, mut u) = (s.vector(n)?, s.vector(n)?);
    // u_0 = (rho = 1, c^ = 0).
    let mut ones = s.vector(planes.image())?;
    super::super::noncart::Ops::ones(s, &mut ones)?;
    s.part((&ones, 0), (&mut u0, 0), planes.image())?;
    s.copy(&u0, &mut u)?;
    let part = planes.coils * planes.hw();
    let mut orth = Orthogonal {
        prev: s.vector(part)?,
        cur: s.vector(part)?,
        turned: s.vector(part)?,
        size: s.scalars(0.0)?,
        re: s.scalars(0.0)?,
        im: s.scalars(0.0)?,
    };
    let o = Options {
        steps: p.count("newton_steps")?,
        alpha: p.number("alpha0")?,
        q: p.number("q")?,
        rule: Rule {
            max_iter: p.count("cg_iter")?,
            tol: p.number("cg_tol")?,
            check_every: 1,
            early_exit: S::HOST,
        }
        .checked()?,
    };
    irgnm(s, &mut model, (&y, &u0), o, &mut u, |s, u| {
        orth.run(s, planes, u)
    })?;

    // The data residual, then the outputs.
    let mut r = s.vector(data)?;
    model.apply(s, &u, &mut r)?;
    s.axpby(num(-1.0), &y, num(1.0), &mut r)?;
    let res = rec.at(Stat::DataResidual);
    s.dot(&r, &r, res)?;
    s.map(Op::Sqrt, per(res), num(0.0), res)?;
    s.map(Op::Mul, per(res), num(0.01), res)?;

    let (image, maps) = out.split_at_mut(1);
    let (image, maps) = (&mut image[0], &mut maps[0]);
    model.coil_images(s, &u)?;
    s.part((&u, 0), (image, 0), planes.image())?;
    let back = s.scalars(0.0)?;
    s.map(Op::Div, num(1.0), per(&scale), &back)?;
    s.scale(per(&back), image)?;
    let (mut c, mut power, mut rho) = (
        s.vector(part)?,
        s.vector(planes.hw())?,
        s.vector(planes.hw())?,
    );
    let one = planes.coils_of(1, planes.coils);
    for m in 0..sets {
        model.set_maps(s, m, &mut c)?;
        s.combine(&one, &c, &c, &mut power)?;
        s.part((image, m * planes.hw()), (&mut rho, 0), planes.hw())?;
        s.rss(&power, false, &mut rho)?;
        s.part((&rho, 0), (image, m * planes.hw()), planes.hw())?;
        s.rss(&power, true, &mut c)?;
        s.part((&c, 0), (maps, m * part), part)?;
    }
    // An item without data has no scale: breakdown, not a finished solve.
    let dead = s.scalars(0.0)?;
    s.map(Op::IsZero, per(&scale), num(0.0), &dead)?;
    let st = rec.at(Stat::Status);
    s.map(
        Op::Mul,
        per(&dead),
        num(status::BREAKDOWN - status::MAX_ITER),
        st,
    )?;
    rec.put(s, Stat::Iterations, num(o.steps as f64))
}
