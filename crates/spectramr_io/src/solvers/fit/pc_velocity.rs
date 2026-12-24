//! `pc_velocity`: phase-difference velocity, the reference encoding first.

use super::*;
use crate::sample::args::Ty;
use crate::solvers::check::Shape;
use crate::solvers::params::{Default, Must, ParamSpec, Params};

pub static META: SolverMeta = SolverMeta {
    name: "pc_velocity",
    doc: "v_d = venc_d / pi angle(sum_c x_d,c conj(x_ref,c)) of coil images (..., E, C, H, W), \
          the reference first; not unwrapped. magnitude is the reference's root sum of squares.",
    citation: "Bernstein et al., Magn Reson Med 32:330 (1994)",
    input_domain: Domain::CoilImages,
    workflows: &[Workflow::Flow],
    signal_model: Some("phase_contrast"),
    needs_phase: PhaseNeed::Complex,
    magnitude_when: None,
    coupled: &["velocity_encoding"],
    arrays: &[axis_array(
        "venc",
        "as_venc",
        "Encoding velocity of each direction, > 0; velocities come out in its unit.",
    )],
    outputs: &[
        OutputSpec {
            name: "velocity",
            real: true,
            unit: "as_venc",
            dims: &[Dim::Of("venc", 0), Dim::Plane],
        },
        VALID,
        map("magnitude", "as_input"),
        map("speed", "as_venc"),
    ],
    params: &[&[ParamSpec {
        name: "scheme",
        ty: Ty::Text,
        default: Default::Required,
        must: Must::OneOf(&["two_point", "four_point_reference"]),
        doc: "two_point: reference and one direction; four_point_reference: and three.",
    }]],
    refuse,
    ..FIT
};

fn refuse(s: &Shape, p: &Params) -> Result<()> {
    let n = if p.text("scheme")? == "two_point" {
        1
    } else {
        3
    };
    let (frames, venc) = (s.coils.grid.frames, s.array("venc"));
    if frames != n + 1 || venc != Some(&[n]) {
        return Err(Error::Value(format!(
            "pc_velocity: this scheme needs {} encodings and {n} venc value(s); got {frames} and \
             venc {venc:?}",
            n + 1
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
    let n = g.frames - 1;
    let venc = axis_values(s, &i, ("pc_velocity", "venc"), (1, f64::MIN_POSITIVE))?;
    let scale = venc.map(|v| {
        v.iter()
            .map(|v| v / std::f64::consts::PI)
            .collect::<Vec<_>>()
    });
    let job = Phase {
        directions: n,
        coils: i.coils.coils,
        h_w: g.plane(),
    };
    let scale = s.table(n, scale.as_deref())?;
    let mut planes = s.vector(job.planes() * g.plane())?;
    s.phase(&job, &scale, i.y.kspace()?, &mut planes)?;
    s.unstack(g.plane(), &planes, out)?;
    rec.done(s)
}
