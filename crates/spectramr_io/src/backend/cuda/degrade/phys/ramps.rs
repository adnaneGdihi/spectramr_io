//! The physics-field ops that are k-space multiplier plans (`degrade::kplan`): the op's host
//! `*_plan` is the one owner of its checks, draws and factors, and the stage's device multiplier
//! (`cuda::kplan::run`) applies it on the lifted complex batch. `gradient_scaling_drift` is a
//! pose plan (`degrade::poses`), applied by the stage's pose path (`cuda::kpose::run`).

use crate::core::error::Result;
use crate::degrade::op::{OpSpec, bind};
use crate::degrade::{Ctx, drift, gradwarp, phase, sar};

use super::super::kplan::run;
use super::super::{Dev, Outcome, Run, no_extra};
use super::{Extra, Opts};

macro_rules! plans {
    ($( $f:ident($t:ty) = $plan:path ),* $(,)?) => {$(
        fn $f(dev: &Dev, ctx: &Ctx, opts: Opts, io: (u64, u64)) -> Result<Outcome> {
            let o = bind(&<$t>::SPEC, opts, <$t>::read)?;
            run(dev, $plan(&o, ctx)?, io)
        }
    )*};
}

fn gradient_scaling_drift(dev: &Dev, ctx: &Ctx, opts: Opts, io: (u64, u64)) -> Result<Outcome> {
    let t = &gradwarp::GradientScalingDrift::SPEC;
    let o = bind(t, opts, gradwarp::GradientScalingDrift::read)?;
    super::super::kpose::run(dev, gradwarp::drift_plan(&o, ctx)?, io)
}

plans!(
    b0_drift(drift::B0Drift) = drift::b0_drift_plan,
    eddy(phase::Eddy) = phase::eddy_plan,
    sar_limited_flip(sar::SarLimitedFlip) = sar::sar_limited_flip_plan,
);

pub(in super::super) const LIFTED: &[(&str, Run, Extra)] = &[
    ("b0_drift", b0_drift, no_extra),
    ("eddy", eddy, no_extra),
    ("sar_limited_flip", sar_limited_flip, no_extra),
    ("chemical_shift", super::chem::run, super::chem::extra),
    ("flow_ghosts", super::flow::ghosts, super::flow::extra),
    (
        "gradient_scaling_drift",
        gradient_scaling_drift,
        super::super::kpose::extra,
    ),
];
