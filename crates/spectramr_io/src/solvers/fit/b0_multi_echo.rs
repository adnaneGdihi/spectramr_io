//! `b0_multi_echo`: the off-resonance map of `E` echoes, `s(t) = rho exp((i 2 pi f - R2*) t)`.

use super::spectral::{Spectral, tables};
use super::*;
use crate::sample::args::Ty;
use crate::solvers::check::Shape;
use crate::solvers::params::{Default, Must, ParamSpec, Params};

pub(super) const GRID: ParamSpec = ParamSpec {
    name: "grid",
    ty: Ty::Int,
    default: Default::Int(256),
    must: Must::AtLeast(8.0),
    doc: "Frequencies scored over one period, at most 4096.",
};

pub static META: SolverMeta = SolverMeta {
    name: "b0_multi_echo",
    doc: "f = argmax_f sum_c |sum_e exp(-R2* t_e) s_ce exp(-i 2 pi f t_e)|^2 in Hz, phase growing \
          as +2 pi f t, of coil images (..., E, C, H, W): a grid over [-alias_limit, alias_limit), \
          alias_limit = 1 / (2 min spacing), then golden sections. No unwrapping or smoothing.",
    citation: "Funai et al., IEEE Trans Med Imaging 27:1484 (2008)",
    input_domain: Domain::CoilImages,
    workflows: &[
        Workflow::Quantitative,
        Workflow::Functional,
        Workflow::Structural,
    ],
    signal_model: Some("offres_phase"),
    needs_phase: PhaseNeed::Complex,
    magnitude_when: None,
    arrays: &[axis_array("te", "ms", "Echo times.")],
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
    params: &[&[
        ParamSpec {
            name: "r2star",
            ty: Ty::Number,
            default: Default::Number(0.0),
            must: Must::AtLeast(0.0),
            doc: "R2* in 1/ms by which the echoes are weighted.",
        },
        GRID,
        ParamSpec {
            name: "refine",
            ty: Ty::Int,
            default: Default::Int(24),
            must: Must::AtLeast(0.0),
            doc: "Golden-section steps around the best grid frequency, at most 64; 0 keeps the grid's.",
        },
    ]],
    refuse,
    ..FIT
};

/// `2 <= E <= 64` with one time each.
pub(super) fn echoes(method: &str, s: &Shape, p: &Params, least: usize) -> Result<()> {
    let (frames, grid) = (s.coils.grid.frames, p.count("grid")?);
    let got = s.array("te").map(|d| d[0]);
    if got != Some(frames) || frames < least || frames > MAX_E || grid > 4096 {
        return Err(Error::Value(format!(
            "{method}: needs {least} <= E <= {MAX_E} echoes with one te each and grid <= 4096; got \
             E = {frames}, te of length {got:?} and grid = {grid}"
        )));
    }
    Ok(())
}

fn refuse(s: &Shape, p: &Params) -> Result<()> {
    echoes("b0_multi_echo", s, p, 2)?;
    if p.count("refine")? > 64 {
        return Err(Error::Value("b0_multi_echo: needs refine <= 64".into()));
    }
    Ok(())
}

pub fn run<S: crate::solvers::Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let g = i.coils.grid;
    let times = axis_values(s, &i, ("b0_multi_echo", "te"), (2, 0.0))?;
    let job = Spectral {
        e: g.frames,
        coils: i.coils.coils,
        h: g.h,
        w: g.w,
        grid: p.count("grid")?,
        k: 1,
        rates: 1,
        keep: 1,
        refine: p.count("refine")? as u32,
        newton: 0,
        fit_rate: false,
    };
    let rate = [p.number("r2star")? * 1e3];
    let built = times.map(|te| {
        let t: Vec<f64> = te.iter().map(|te| te * 1e-3).collect();
        tables(&job, &t, &rate, &vec![[0.0; 2]; job.e])
    });
    let table = s.table(job.table_len(), built.as_deref())?;
    let mut planes = s.vector(job.planes() * job.h_w())?;
    s.search(&job, &table, i.y.kspace()?, &mut planes)?;
    let (maps, limit) = out.split_at_mut(2);
    s.unstack(job.h_w(), &planes, maps)?;
    s.fill(built.map_or(0.0, |t| t[job.e]), &mut limit[0])?;
    rec.valid_share(s, &maps[1], job.h_w())?;
    rec.done(s)
}
