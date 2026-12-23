//! `nlinv_temporal`: `nlinv` on a series, frame after frame, each started at `temporal_damping`
//! times the frame before and penalised about it (Uecker 2010). The first frame is `nlinv`'s.

use super::super::algo::irgnm::Irgnm;
use super::super::lowrank::shared::{FRAME, MULTI_FRAME};
use super::super::meta::*;
use super::super::methods::{Inputs, Record, Stat};
use super::super::ops::NonlinOp;
use super::super::params::{Default, Must, ParamSpec, Params};
use super::super::space::{Coils, Grid, Lead, Op, num, per, status};
use super::model::{Nlinv, sobolev};
use super::nlinv::{self, EXIT, NEWTON, Split, no_maps, options, orthogonal};
use crate::core::error::Result;
use crate::sample::args::Ty;

const DAMPING: &[ParamSpec] = &[ParamSpec {
    name: "temporal_damping",
    ty: Ty::Number,
    default: Default::Number(0.9),
    must: Must::AtLeast(0.0),
    doc: "A frame starts at, and is penalised about, this times the frame before. 0 solves each \
          frame on its own.",
}];

pub static META: SolverMeta = SolverMeta {
    name: "nlinv_temporal",
    doc: "Real-time nonlinear inversion: nlinv frame after frame, regularised towards the frame \
          before. kspace (..., T, C, H, W), a mask per frame.",
    citation: "Uecker, Zhang, Voit, Karaus, Merboldt and Frahm, NMR Biomed 23:986 (2010)",
    accel_limit: "needs a sampled centre in every frame and a slowly changing object",
    workflows: MULTI_FRAME,
    coupled: FRAME,
    outputs: &[SERIES, MAPS],
    params: &[NEWTON, DAMPING, EXIT],
    refuse: |s, _| no_maps("nlinv_temporal", s.maps),
    ..nlinv::META
};

const SERIES: OutputSpec = OutputSpec {
    dims: &[Dim::Coupled, Dim::Plane],
    ..IMAGE
};

const MAPS: OutputSpec = OutputSpec {
    name: "maps",
    real: false,
    unit: "",
    dims: &[Dim::Coupled, Dim::Coils, Dim::Plane],
};

/// The mask of each frame, `(mask items, h, w)`; ones while measuring.
fn masks<S: super::super::Backend>(
    s: &S,
    mask: &S::Weights,
    lead: Lead,
    g: Grid,
) -> Result<Vec<S::Weights>> {
    let (hw, items) = (g.plane(), lead.items);
    let host = s.host(mask)?;
    (0..g.frames)
        .map(|t| {
            let values: Vec<f32> = (0..items)
                .flat_map(|i| {
                    let from = lead.at(i, t) * hw;
                    let host = host.as_deref();
                    (from..from + hw).map(move |e| host.map_or(1.0, |v| v[e] as f32))
                })
                .collect();
            s.weights(&values)
        })
        .collect()
}

pub fn run<S: super::super::Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let g = i.coils.grid;
    let dims = Coils {
        sets: 1,
        maps: Lead {
            items: g.items,
            frames: 1,
        },
        grid: Grid { frames: 1, ..g },
        ..i.coils
    };
    let w = sobolev(&g, p.number("sobolev_s")?, p.number("sobolev_l")?);
    let (hw, data, frames) = (g.plane(), dims.data(), g.frames);
    let (mask, lead) = i.mask;
    // One scale for the series, so that a frame and its reference share it: the root mean square
    // norm of a frame is 100.
    let mut y = s.vector(frames * data)?;
    s.copy(i.y.kspace()?, &mut y)?;
    s.weigh(&i.coils, (&mask, lead), &mut y)?;
    let scale = s.scalars(0.0)?;
    s.dot(&y, &y, &scale)?;
    s.map(Op::Sqrt, per(&scale), num(0.0), &scale)?;
    let target = 100.0 * (frames as f64).sqrt();
    s.map(Op::Div, num(target), per(&scale), &scale)?;
    s.scale(per(&scale), &mut y)?;
    let back = s.scalars(0.0)?;
    s.map(Op::Div, num(1.0), per(&scale), &back)?;

    let masks = masks(s, &mask, lead, g)?;
    let lead = Lead {
        items: lead.items,
        frames: 1,
    };
    // Each frame sets its own mask before its solve.
    let open = s.weights(&vec![1.0; lead.items * hw])?;
    let mut model = Nlinv::new(s, dims, (open, lead), &w)?;
    let o = options(p, S::HOST)?;
    let damping = p.number("temporal_damping")?;
    let mut solver = Irgnm::new(s, &model, o.rule, Some(orthogonal::<S>()))?;
    let n = model.unknowns_len();
    let (mut u, mut about) = (s.vector(n)?, s.vector(n)?);
    let mut ones = s.vector(hw)?;
    s.fill(1.0, &mut ones)?;
    let (mut yt, mut r) = (s.vector(data)?, s.vector(data)?);
    let (mut image, mut maps) = (s.vector(hw)?, s.vector(data)?);
    let mut split = Split::new(s, &dims)?;
    let (total, part) = (s.scalars(0.0)?, s.scalars(0.0)?);
    let (series, coils) = out.split_at_mut(1);
    for (t, own) in masks.into_iter().enumerate() {
        model.set_mask(s, (own, lead))?;
        s.part((&y, t * data), (&mut yt, 0), data)?;
        // A damping of 0 has no reference: 0 is a saddle point, so each frame starts afresh.
        let held = t > 0 && damping > 0.0;
        if held {
            s.scale(num(damping), &mut u)?;
            s.copy(&u, &mut about)?;
        } else {
            s.zero(&mut u)?;
            s.part((&ones, 0), (&mut u, 0), hw)?;
        }
        let about = held.then_some(&about);
        solver.run(s, &mut model, &yt, o, &mut u, about, &mut |_, _| Ok(()))?;
        model.apply(s, &u, &mut r)?;
        s.axpby(num(-1.0), &yt, num(1.0), &mut r)?;
        s.dot(&r, &r, &part)?;
        s.map(Op::Add, per(&total), per(&part), &total)?;
        split.run(s, &mut model, &u, &back, (&mut image, &mut maps))?;
        s.part((&image, 0), (&mut series[0], t * hw), hw)?;
        s.part((&maps, 0), (&mut coils[0], t * data), data)?;
    }
    let res = rec.at(Stat::DataResidual);
    s.map(Op::Sqrt, per(&total), num(0.0), res)?;
    s.map(Op::Div, per(res), num(target), res)?;
    rec.put(s, Stat::Status, num(status::MAX_ITER))?;
    rec.put(s, Stat::Iterations, num(o.steps as f64))
}
