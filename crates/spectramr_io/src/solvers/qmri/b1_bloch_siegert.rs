//! `b1_bloch_siegert`: the peak transmit field from the phase an off-resonant pulse adds.
//!
//! The pulse at `+w` adds `K_BS B1^2`, at `-w` its negative, to first order in `B1^2 / w`, so two
//! images differ by `2 K_BS B1^2` and every phase they share, receive and B0 phase included, drops
//! out.

use super::b1::{B1, NOISE_SIGMA, SIGNIFICANCE, positive, tail};
use super::maps::Siegert;
use crate::core::error::{Error, Result};
use crate::solvers::Backend;
use crate::solvers::check::Shape;
use crate::solvers::fit::{VALID, map};
use crate::solvers::meta::*;
use crate::solvers::methods::{Inputs, Record};
use crate::solvers::params::{Default, Params, value};
use std::f64::consts::{PI, TAU};

const NAME: &str = "b1_bloch_siegert";
const PLANES: usize = 4;

pub static META: SolverMeta = SolverMeta {
    name: NAME,
    needs_phase: PhaseNeed::Complex,
    doc: "Peak transmit field from two images (..., 2, C, H, W) with the off-resonant pulse at \
          opposite offsets: phase = angle(sum_c s_0c conj(s_1c)) = 2 k_bs b1_peak^2, b1 = b1_peak / \
          b1_nominal. Image 0 is the one whose phase the pulse raises; the wrong order gives \
          a negative phase, which is not valid, or at phase_max = 2 pi the wrong field 2 pi - phase, \
          valid. A phase past phase_max reads negative up to 2 pi and is not valid; past 2 pi it \
          wraps unseen. Where most voxels of a weak field are invalid the others read high.",
    citation: "Sacolick et al., Magn Reson Med 63:1315 (2010)",
    input_domain: Domain::CoilImages,
    coupled: &["offset"],
    outputs: &[
        map("b1", "ratio"),
        map("b1_peak", "G"),
        map("phase", "rad"),
        VALID,
    ],
    params: &[&[
        positive(
            "k_bs",
            "Phase of one pulse per squared peak field, rad/G^2: the integral of \
             (gamma B1(t) / B1_peak)^2 / (2 w(t)) over the pulse, gamma in rad/s/G, w in rad/s.",
        ),
        positive(
            "b1_nominal",
            "The peak field the pulse was prescribed at, G.",
        ),
        value(
            "phase_max",
            Default::Number(PI),
            "The largest phase difference of the scan, rad, from pi to 2 pi; a larger one is \
             read as negative and is not valid.",
        ),
        NOISE_SIGMA,
        SIGNIFICANCE,
    ]],
    refuse,
    ..B1
};

fn refuse(s: &Shape, p: &Params) -> Result<()> {
    let (frames, top) = (s.coils.grid.frames, p.number("phase_max")?);
    let alpha = p.number("significance")?;
    if frames != 2 || !(PI - 1e-6..=TAU + 1e-6).contains(&top) || alpha >= 1.0 {
        return Err(Error::Value(format!(
            "{NAME}: needs two coil images (..., 2, C, H, W), phase_max from pi to 2 pi and \
             significance < 1; got {frames} image(s), phase_max {top}, significance {alpha}"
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
    let hw = i.coils.grid.plane();
    let (sigma, alpha) = (p.number("noise_sigma")?, p.number("significance")?);
    let job = Siegert {
        h_w: hw,
        coils: i.coils.coils,
        k_bs: p.number("k_bs")?,
        nominal: p.number("b1_nominal")?,
        phase_max: p.number("phase_max")?,
        power_min: 2.0 * tail(i.coils.coils, alpha) * sigma * sigma,
        spread: 2.0 * (1.0 / alpha).ln() * sigma * sigma,
    };
    let mut planes = s.vector(PLANES * hw)?;
    s.bloch_siegert(&job, i.y.kspace()?, &mut planes)?;
    s.unstack(hw, &planes, out)?;
    rec.valid_share(s, &out[3], hw)?;
    rec.done(s)
}
