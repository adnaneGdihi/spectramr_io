//! `slice_grappa`: the slices of a simultaneous multi-slice plane from their sum, one kernel per
//! slice and coil, fitted on single-slice calibration data; `split` also asks each kernel to give
//! nothing for the other slices.

use super::super::algo::Algorithm;
use super::super::check::Shape;
use super::super::meta::*;
use super::super::params::{Default, Must, ParamSpec, Params};
use super::super::space::{Norm, Op, num, per};
use super::calib::{Calib, Systems, upload};
use super::geometry::Block;
use super::grappa::offsets;
use super::sms::{NONE, Ops, Sms};
use super::spirit::window;
use crate::core::error::{Error, Result};
use crate::sample::args::Ty;
use crate::solvers::methods::{Inputs, Record, Stat};

/// Points synthesised in one dense product: what bounds the scratch.
const CHUNK: usize = 8192;

const PARAMS: &[ParamSpec] = &[
    window("window_h", "Odd kernel height in grid samples."),
    window("window_w", "Odd kernel width in grid samples."),
    ParamSpec {
        name: "split",
        ty: Ty::Bool,
        default: Default::Bool(false),
        must: Must::Any,
        doc: "Split slice-GRAPPA: fit each kernel on every slice alone, to give the slice for its \
              own and nothing for the others. It does not lower the leakage on every data set.",
    },
    ParamSpec {
        name: "lam",
        ty: Ty::Number,
        default: Default::Number(0.001),
        must: Must::AtLeast(0.0),
        doc: "The ridge of the fit, lam ||A^H A||_F / unknowns.",
    },
    ParamSpec {
        name: "pe_axis",
        ty: Ty::Text,
        default: Default::Text("w"),
        must: Must::OneOf(&["w", "h"]),
        doc: "The plane axis the CAIPI shifts are along.",
    },
];

/// The separated slices.
const SLICES: OutputSpec = OutputSpec {
    name: "kspace",
    real: false,
    unit: "as_input",
    dims: &[Dim::Of("calibration", 0), Dim::Coils, Dim::Plane],
};

pub static META: SolverMeta = SolverMeta {
    name: "slice_grappa",
    doc: "Separates a simultaneous multi-slice plane, fully sampled in plane, with one k-space \
          kernel per slice and coil fitted on single-slice calibration data, slices shifted by \
          CAIPI. Returns each slice's coil k-space without its shift.",
    citation: "Setsompop et al., Magn Reson Med 67:1210 (2012); Cauley et al., Magn Reson Med \
               72:93 (2014)",
    family: Family::KspaceInterp,
    algorithm: Algorithm::ADJOINT,
    operator: "slice_grappa_kernels",
    regularisers: &[],
    tier: 3,
    input_domain: Domain::Kspace,
    solve_domain: Domain::Kspace,
    output_domain: Domain::Kspace,
    trajectory: Trajectory::Cartesian,
    sampling: Sampling::WithCalibration,
    accel_limit: "at most as many slices as coils; fully sampled in plane",
    workflows: RECONSTRUCTED,
    task: Task::Reconstruction,
    signal_model: None,
    needs_phase: PhaseNeed::Complex,
    magnitude_when: None,
    voxelwise: false,
    blank_items: false,
    coupled: &[],
    map_sets: Axis::One,
    required: &[],
    optional: &[],
    arrays: &[
        ArraySpec::complex(
            "calibration",
            4,
            "(S, C, h, w): the centred crop of each slice's own k-space",
        )
        .per_item(),
        ArraySpec::real(
            "shifts",
            1,
            "(S,): each slice's CAIPI shift as a fraction of the field of view, towards increasing \
             index",
        )
        .on_host(),
    ],
    outputs: &[SLICES],
    quality: &[],
    linear: true,
    convergence: Convergence::Direct,
    exact_prox: true,
    draws: false,
    params: &[PARAMS],
    refuse,
};

fn refuse(s: &Shape, p: &Params) -> Result<()> {
    let fail = |what: String| Err(Error::Value(format!("slice_grappa: {what}")));
    let window = (p.count("window_h")?, p.count("window_w")?);
    if window.0 % 2 == 0 || window.1 % 2 == 0 {
        return fail(format!("window_h and window_w must be odd, got {window:?}"));
    }
    let Some(&[_, slices, coils, h, w]) = s.array("calibration") else {
        return fail("requires the calibration array (S, C, h, w)".into());
    };
    let shifts = s.array("shifts").unwrap_or_default();
    if shifts != [slices] {
        return fail(format!(
            "shifts must have one value for each of the {slices} slices, got {shifts:?}"
        ));
    }
    if coils != s.coils.coils {
        return fail(format!(
            "the calibration has {coils} coils, the data {}",
            s.coils.coils
        ));
    }
    if slices > coils {
        return fail(format!(
            "{slices} slices cannot be separated with {coils} coils"
        ));
    }
    if h < window.0 || w < window.1 {
        return fail(format!(
            "the calibration is {h} x {w}, smaller than the window {} x {}",
            window.0, window.1
        ));
    }
    let equations =
        (h - window.0 + 1) * (w - window.1 + 1) * if p.flag("split")? { slices } else { 1 };
    let unknowns = window.0 * window.1 * coils;
    if p.number("lam")? == 0.0 && equations < unknowns {
        return fail(format!(
            "{equations} calibration windows for {unknowns} unknowns need lam > 0"
        ));
    }
    Ok(())
}

/// Where each row of the normal equations comes from in the Gram matrix of the channels (the
/// collapsed data, then each slice): the sources, then the centre tap of every slice. One part of
/// the collapsed channel, or with `split` one part per slice, summed.
fn table(c: &Calib, m: Sms, split: bool) -> (Vec<u32>, usize) {
    let taps = c.window.0 * c.window.1;
    let parts = if split { m.slices } else { 1 };
    let at = |t: usize, channel: usize, coil: usize| c.column(t, channel * m.coils + coil);
    let mut out = Vec::new();
    for p in 0..parts {
        let source = if split { p + 1 } else { 0 };
        for t in 0..taps {
            out.extend((0..m.coils).map(|k| at(t, source, k)));
        }
        for s in 0..m.slices {
            let here = !split || s == p;
            let target = |k| if here { at(c.centre(), s + 1, k) } else { NONE };
            out.extend((0..m.coils).map(target));
        }
    }
    (out, parts)
}

pub fn run<S: Ops>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let x = &mut out[0];
    let c = i.coils;
    let (h, w) = (c.grid.h, c.grid.w);
    let items = c.grid.items;
    let missing = |what| Error::Value(format!("slice_grappa: requires the array {what}"));
    let (calibration, dims, lead) = i
        .complex_lead("calibration")
        .ok_or_else(|| missing("calibration"))?;
    let (shifts, _) = i.real("shifts").ok_or_else(|| missing("shifts"))?;
    let &[slices, coils, ch, cw] = dims else {
        return Err(missing("calibration"));
    };
    let m = Sms {
        slices,
        coils,
        along_w: p.text("pe_axis")? == "w",
    };
    super::sms::shifts("slice_grappa", p, slices)?;
    let window = (p.count("window_h")?, p.count("window_w")?);
    let (lam, split) = (p.number("lam")?, p.flag("split")?);
    let channels = Calib {
        coils: (slices + 1) * coils,
        plane: (ch, cw),
        window,
        block: Block {
            top: 0,
            left: 0,
            height: ch,
            width: cw,
        },
    };
    let (taps, targets) = (window.0 * window.1, slices * coils);
    let (u, big) = (taps * coils, channels.unknowns());
    let n = u + targets;
    let mut sys = Systems::new(targets);
    sys.push(0..u as u32, u as u32..n as u32);
    let ids = upload(s, &sys)?;
    // A shared calibration is fitted once, on the first item.
    let fitted = 0..if lead == 1 { items.min(1) } else { items };
    let mut normal = s.wide(n * n)?;
    {
        let mut stack = s.vector(channels.coils * ch * cw)?;
        s.slice_channels(shifts, m, (ch, cw), lead, calibration, &mut stack)?;
        let mut gram = s.wide(big * big)?;
        let mut windows = s.gram_scratch(std::slice::from_ref(&channels))?;
        s.calib_gram(&channels, fitted.clone(), &stack, &mut windows, &mut gram)?;
        let (map, parts) = table(&channels, m, split);
        let map = s.indices(&map)?;
        s.assemble(&map, (parts, n, big), fitted.clone(), &gram, &mut normal)?;
    }
    let mut scratch = s.solve_scratch(std::slice::from_ref(&sys))?;
    let mut weights = s.vector(sys.weights())?;
    s.ridge_solve(
        (&sys, &ids),
        (n, lam),
        fitted,
        &normal,
        &mut scratch,
        &mut weights,
    )?;
    if lead == 1 {
        s.share(&mut weights)?;
    }
    let peak = s.scalars(0.0)?;
    s.measure(Norm::Peak, (1, 1), (0, 0), &weights, &peak)?;
    let state = s.scalars(0.0)?;
    s.map(Op::Within, per(&peak), num(f64::MAX), &state)?;
    // Beyond the grid counts as zero: apply on planes padded by half a window.
    let at = (window.0 / 2, window.1 / 2);
    let outer = (h + window.0 - 1, w + window.1 - 1);
    let hw = outer.0 * outer.1;
    let mut padded = s.vector(coils * hw)?;
    s.pad(coils, (h, w), outer, at, i.y.kspace()?, &mut padded)?;
    let flat: Vec<u32> = (0..h * w)
        .map(|q| ((at.0 + q / w) * outer.1 + at.1 + q % w) as u32)
        .collect();
    let tap = offsets(window, outer.1);
    let tap = s.indices(&tap)?;
    let mut values = s.apply_scratch(CHUNK.min(h * w) * (u + targets))?;
    let places: Vec<u32> = (0..(h * w) as u32).collect();
    for (points, places) in flat.chunks(CHUNK).zip(places.chunks(CHUNK)) {
        let count = points.len();
        let (points, places) = (s.indices(points)?, s.indices(places)?);
        s.interpolate(
            (coils, hw, targets),
            (&tap, taps),
            (&points, count),
            (&places, h * w),
            (&weights, 0),
            0..items,
            &padded,
            &mut values,
            x,
        )?;
    }
    s.unshift(shifts, m, (h, w), x)?;
    rec.put(s, Stat::Status, per(&state))?;
    rec.put(s, Stat::Iterations, num(0.0))
}
