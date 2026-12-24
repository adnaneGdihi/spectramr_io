//! `b0_two_echo`: the off-resonance map of two echoes, `s(TE) = rho exp(+i 2 pi f TE)`.

use super::*;
use crate::solvers::check::Shape;
use crate::solvers::params::Params;

pub static META: SolverMeta = SolverMeta {
    name: "b0_two_echo",
    doc: "f = angle(sum_c s_c(TE2) conj(s_c(TE1))) / (2 pi (TE2 - TE1)) in Hz, phase growing as \
          +2 pi f t, of coil images (..., 2, C, H, W). No unwrapping, no smoothing: |f| below \
          alias_limit only.",
    citation: "Skinner & Glover, Magn Reson Med 37:628 (1997)",
    input_domain: Domain::CoilImages,
    workflows: &[
        Workflow::Quantitative,
        Workflow::Functional,
        Workflow::Structural,
    ],
    signal_model: Some("offres_phase"),
    needs_phase: PhaseNeed::Complex,
    magnitude_when: None,
    arrays: &[axis_array(
        "te",
        "ms",
        "The two echo times, in the data's order.",
    )],
    outputs: &[
        map("b0", "Hz"),
        VALID,
        OutputSpec {
            name: "alias_limit",
            real: true,
            unit: "Hz",
            dims: &[],
        },
    ],
    refuse,
    ..FIT
};

fn refuse(s: &Shape, _: &Params) -> Result<()> {
    let (frames, te) = (s.coils.grid.frames, s.array("te"));
    if frames != 2 || te != Some(&[2]) {
        return Err(Error::Value(format!(
            "b0_two_echo: needs exactly 2 echoes and 2 echo times; got {frames} and te {te:?}"
        )));
    }
    Ok(())
}

pub fn run<S: crate::solvers::Backend>(
    s: &S,
    i: Inputs<S>,
    _: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let g = i.coils.grid;
    let te = axis_values(s, &i, ("b0_two_echo", "te"), (2, 0.0))?;
    let gap = te.map(|te| (te[1] - te[0]) * 1e-3);
    let turn = 2.0 * std::f64::consts::PI;
    let job = Phase {
        directions: 1,
        coils: i.coils.coils,
        h_w: g.plane(),
    };
    let scale = s.table(1, gap.map(|d| [1.0 / (turn * d)]).as_ref().map(|v| &v[..]))?;
    let mut planes = s.vector(job.planes() * g.plane())?;
    s.phase(&job, &scale, i.y.kspace()?, &mut planes)?;
    let (maps, limit) = out.split_at_mut(2);
    s.unstack(g.plane(), &planes, maps)?;
    s.fill(gap.map_or(0.0, |d| 0.5 / d.abs()), &mut limit[0])?;
    rec.done(s)
}
