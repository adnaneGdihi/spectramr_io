//! `sms_sense`: SENSE of one collapsed simultaneous multi-slice plane. `A x = M sum_s P_s F S_s x_s`
//! with `P_s` the CAIPI phase of slice `s` (`super::sms`), solved by CG.

use super::super::algo::cg::CG;
use super::super::check::Shape;
use super::super::lowrank;
use super::super::meta::*;
use super::super::ops::Operator;
use super::super::params::{Default, Must, ParamSpec, Params};
use super::super::reg::l2;
use super::super::space::{Coils, Grid, Lead, Op, Space, num, per};
use super::sms::{Ops, Sms};
use crate::core::error::{Error, Result};
use crate::sample::args::Ty;
use crate::solvers::methods::cg_sense::{STOP, WEIGHT, cg_on};
use crate::solvers::methods::{Array, Inputs, Record};

/// `A` with one coil image per slice and coil in the scratch.
struct SmsSense<'a, S: Space> {
    /// The data: one plane per coil.
    c: Coils,
    /// The slices as frames, each with its own maps.
    each: Coils,
    m: Sms,
    maps: S::Vector,
    /// The shifts, and their negatives: [`Ops::unshift`] applies `conj(P)`.
    shifts: &'a S::Weights,
    back: S::Weights,
    /// `S` complex ones.
    ones: S::Weights,
    mask: (S::Weights, Lead),
    y: S::Vector,
    z: S::Vector,
    tmp: S::Vector,
}

impl<S: Ops + lowrank::Ops> SmsSense<'_, S> {
    fn plane(&self) -> (usize, usize) {
        (self.c.grid.h, self.c.grid.w)
    }

    /// The coil data as one plane, whose frames are the slices.
    fn coil_planes(&self) -> (usize, usize) {
        (self.c.coils * self.c.grid.h, self.c.grid.w)
    }

    /// `y = M^power sum_s P_s F S_s x_s`.
    fn model(&mut self, s: &S, x: &S::Vector, power: usize, y: &mut S::Vector) -> Result<()> {
        s.expand(&self.each, &self.maps, x, &mut self.z)?;
        s.fft2c(self.plane(), false, &mut self.z, &mut self.tmp)?;
        s.unshift(&self.back, self.m, self.plane(), &mut self.z)?;
        let shape = (1, self.m.slices);
        s.mix_frames(&self.ones, shape, self.coil_planes(), &self.z, y)?;
        self.weigh(s, power, y)
    }

    fn weigh(&self, s: &S, power: usize, y: &mut S::Vector) -> Result<()> {
        (0..power).try_for_each(|_| s.weigh(&self.c, (&self.mask.0, self.mask.1), y))
    }

    /// `x_s = S_s^H F^H conj(P_s) y`.
    fn split(&mut self, s: &S, y: &S::Vector, x: &mut S::Vector) -> Result<()> {
        let shape = (self.m.slices, 1);
        s.mix_frames(&self.ones, shape, self.coil_planes(), y, &mut self.z)?;
        s.unshift(self.shifts, self.m, self.plane(), &mut self.z)?;
        s.fft2c(self.plane(), true, &mut self.z, &mut self.tmp)?;
        s.combine(&self.each, &self.maps, &self.z, x)
    }

    /// `f` with the coil data of the scratch out of `self`.
    fn with_data(
        &mut self,
        s: &S,
        f: impl FnOnce(&mut Self, &mut S::Vector) -> Result<()>,
    ) -> Result<()> {
        let mut y = std::mem::replace(&mut self.y, s.vector(0)?);
        let done = f(self, &mut y);
        self.y = y;
        done
    }
}

impl<S: Ops + lowrank::Ops> Operator<S> for SmsSense<'_, S> {
    fn image_len(&self) -> usize {
        self.c.image()
    }

    fn data_len(&self) -> usize {
        self.c.data()
    }

    fn forward(&mut self, s: &S, x: &S::Vector, y: &mut S::Vector) -> Result<()> {
        self.model(s, x, 1, y)
    }

    fn adjoint(&mut self, s: &S, y: &S::Vector, x: &mut S::Vector) -> Result<()> {
        self.with_data(s, |a, d| {
            s.copy(y, d)?;
            a.weigh(s, 1, d)?;
            a.split(s, d, x)
        })
    }

    fn rhs(&mut self, s: &S, y: &S::Vector, x: &mut S::Vector) -> Result<()> {
        self.with_data(s, |a, d| {
            s.copy(y, d)?;
            a.weigh(s, 2, d)?;
            a.split(s, d, x)
        })
    }

    fn normal(&mut self, s: &S, x: &S::Vector, out: &mut S::Vector) -> Result<()> {
        self.with_data(s, |a, d| {
            a.model(s, x, 2, d)?;
            a.split(s, d, out)
        })
    }

    fn misfit(
        &mut self,
        s: &S,
        x: Option<&S::Vector>,
        y: &S::Vector,
        out: &S::Scalars,
    ) -> Result<()> {
        self.with_data(s, |a, d| {
            match x {
                Some(x) => {
                    a.model(s, x, 0, d)?;
                    s.axpby(num(-1.0), y, num(1.0), d)?;
                }
                None => s.copy(y, d)?,
            }
            a.weigh(s, 1, d)?;
            s.dot(d, d, out)
        })
    }

    /// `S max_s ||S_s||^2 max |M|^2`: `||sum_s A_s x_s|| <= max_s ||A_s|| sum_s ||x_s||`.
    fn bound(&mut self, s: &S, out: &S::Scalars) -> Result<bool> {
        let peak = s.scalars(1.0)?;
        s.weight_peak((&self.mask.0, self.mask.1), self.plane(), &peak)?;
        s.map_power(&self.each, &self.maps, out)?;
        s.map(Op::Mul, per(out), per(&peak), out)?;
        s.map(Op::Mul, per(out), per(&peak), out)?;
        s.map(Op::Mul, per(out), num(self.m.slices as f64), out)?;
        Ok(true)
    }
}

const PARAMS: &[ParamSpec] = &[ParamSpec {
    name: "pe_axis",
    ty: Ty::Text,
    default: Default::Text("w"),
    must: Must::OneOf(&["w", "h"]),
    doc: "The plane axis the CAIPI shifts are along.",
}];

pub static META: SolverMeta = SolverMeta {
    name: "sms_sense",
    doc: "SENSE of a simultaneous multi-slice plane: argmin 1/2 ||M sum_s P_s F S_s x_s - y||^2 + \
          mu/2 ||x - x_ref||^2 by CG, P_s the CAIPI phase of slice s. Returns the slices at their \
          own positions. maps (S, C, H, W) with map_sets=True.",
    citation: "Setsompop et al., Magn Reson Med 67:1210 (2012)",
    family: Family::LinearLs,
    algorithm: CG,
    operator: "sms_sense",
    regularisers: &[l2::PAIR],
    tier: 2,
    input_domain: Domain::Kspace,
    solve_domain: Domain::Image,
    output_domain: Domain::Image,
    trajectory: Trajectory::Cartesian,
    sampling: Sampling::Any,
    accel_limit: "none hard; slices times the in-plane factor under the coil count to unfold",
    workflows: RECONSTRUCTED,
    task: Task::Reconstruction,
    signal_model: None,
    voxelwise: false,
    coupled: &[],
    map_sets: Axis::Independent,
    required: &[Input::Mask, Input::Maps],
    optional: &[Input::Weights, Input::ReferenceImage, Input::InitialImage],
    arrays: &[ArraySpec::real(
        "shifts",
        1,
        "(S,): each slice's CAIPI shift as a fraction of the field of view",
    )],
    outputs: &[IMAGE],
    quality: &[],
    linear: true,
    convergence: Convergence::LinearSystem,
    exact_prox: true,
    draws: false,
    params: &[PARAMS, WEIGHT, STOP],
    refuse,
};

fn refuse(s: &Shape, _: &Params) -> Result<()> {
    let slices = s.coils.sets;
    match s.array("shifts") {
        Some(&[n]) if s.maps && n == slices => Ok(()),
        got => Err(Error::Value(format!(
            "sms_sense: needs maps (S, C, H, W) with map_sets=True and shifts (S,); got {slices} \
             map sets and shifts {got:?}"
        ))),
    }
}

pub fn run<S: Ops + lowrank::Ops>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let missing = |what: &str| Error::Value(format!("sms_sense: requires {what}"));
    let Inputs {
        coils: c,
        y,
        maps,
        mask,
        x_init,
        x_ref,
        arrays,
        ..
    } = i;
    let Some(Array::Real(shifts)) = arrays.first().map(|a| &a.data) else {
        return Err(missing("the array shifts"));
    };
    let m = Sms {
        slices: c.sets,
        coils: c.coils,
        along_w: p.text("pe_axis")? == "w",
    };
    let each = Coils {
        grid: Grid {
            frames: c.sets,
            ..c.grid
        },
        sets: 1,
        coils: c.coils,
        maps: Lead {
            items: c.maps.items,
            frames: c.sets,
        },
    };
    let back = (s.on_host(shifts)?).unwrap_or_else(|| vec![0.0; m.slices]);
    let back: Vec<f32> = back.iter().map(|d| -d).collect();
    let all = c.sets * c.data();
    let mut a = SmsSense {
        c,
        each,
        m,
        maps: maps.ok_or_else(|| missing("maps"))?,
        shifts,
        back: s.weights(&back)?,
        ones: s.weights(&[1.0, 0.0].repeat(m.slices))?,
        mask,
        y: s.vector(c.data())?,
        z: s.vector(all)?,
        tmp: s.vector(all)?,
    };
    cg_on(s, &mut a, (y, x_init, x_ref), p, &mut out[0], rec)
}
