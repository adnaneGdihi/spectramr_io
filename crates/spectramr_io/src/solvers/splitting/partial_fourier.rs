//! What `homodyne` and `pocs_pf` share. The data is a line mask along `pe_axis` whose sampled
//! lines `[c - lo, c + hi]` are one run of more than `n / 2` lines through `c = n / 2` with `lo != hi`; `w =
//! min(lo, hi)` is the half-width of the symmetric band, from whose Hann-windowed image the phase
//! is taken (Noll, Nishimura and Macovski 1991).

use super::super::check::Shape;
use super::super::meta::{Limit, Look, QualityReq, Workflow};
use super::super::methods::Inputs;
use super::super::params::{Default, Must, ParamSpec, Params};
use super::super::space::{Coils, Norm, Op, num, per};
use super::{Lines, Set};
use crate::core::error::{Error, Result};
use crate::sample::args::Ty;
use crate::solvers::Backend;

pub const WORKFLOWS: &[Workflow] = &[
    Workflow::Structural,
    Workflow::DiffusionWeighted,
    Workflow::Functional,
];

pub const AXIS: &[ParamSpec] = &[
    ParamSpec {
        name: "pe_axis",
        ty: Ty::Text,
        default: Default::Required,
        must: Must::OneOf(&["h", "w"]),
        doc: "The axis of the plane along which the mask leaves lines out: h or w.",
    },
    ParamSpec {
        name: "output_phase",
        ty: Ty::Text,
        default: Default::Text("restored"),
        must: Must::OneOf(&["restored", "demodulated"]),
        doc: "restored keeps the estimated phase; demodulated returns the real image.",
    },
];

/// These methods return one image per coil, so maps would go unread.
pub fn no_maps(s: &Shape, _: &Params) -> Result<()> {
    if s.maps {
        return Err(Error::Value(
            "a partial-Fourier method does not read maps, which were given".into(),
        ));
    }
    Ok(())
}

fn axis_is_h(p: &Params) -> Result<bool> {
    match p.text("pe_axis")? {
        "h" => Ok(true),
        "w" => Ok(false),
        other => Err(Error::Value(format!("unknown pe_axis {other:?}"))),
    }
}

/// `(lo, hi)` of a line mask along the axis whose lines are one run through the centre.
fn run_of(mask: &[f32], (h, w): (usize, usize), along_h: bool) -> Option<(usize, usize)> {
    let n = if along_h { h } else { w };
    let at = |e: usize| if along_h { mask[e * w] } else { mask[e] };
    let lines = (0..h * w).all(|e| mask[e] == at(if along_h { e / w } else { e % w }));
    let c = n / 2;
    if !lines || at(c) == 0.0 {
        return None;
    }
    let lo = (0..c).rev().take_while(|&j| at(j) != 0.0).count();
    let hi = (c + 1..n).take_while(|&j| at(j) != 0.0).count();
    let sampled = (0..n).filter(|&j| at(j) != 0.0).count();
    (sampled == lo + hi + 1).then_some((lo, hi))
}

fn measure(l: &Look, of: fn((usize, usize), usize) -> f64) -> f64 {
    let along_h = matches!(l.params.text("pe_axis"), Ok("h"));
    let planes = l.mask.chunks(l.plane.0 * l.plane.1);
    let n = if along_h { l.plane.0 } else { l.plane.1 };
    let each = planes.map(|m| run_of(m, l.plane, along_h).map_or(0.0, |r| of(r, n)));
    each.fold(f64::INFINITY, f64::min)
}

pub const QUALITY: &[QualityReq] = &[
    // One run along pe_axis of more than n / 2 lines, longer on one side by more than a line.
    QualityReq::new("partial_fourier_support", Limit::AtLeast(1.0), |l| {
        measure(l, |(lo, hi), n| {
            f64::from(u8::from(lo.abs_diff(hi) > 1 && lo + hi + 1 > n / 2))
        })
    })
    .raises(),
    QualityReq::new("lowres_lines", Limit::AtLeast(8.0), |l| {
        measure(l, |(lo, hi), _| lo.min(hi) as f64)
    }),
];

/// The coil data weighed by the lines `kind` of the mask, in image space.
pub fn weighed<S: Backend>(
    s: &S,
    c: &Coils,
    (y, mask): (&S::Vector, &(S::Weights, super::super::space::Lead)),
    p: &Params,
    kind: Lines,
    tmp: &mut S::Vector,
) -> Result<S::Vector> {
    let plane = (c.grid.h, c.grid.w);
    let lines = s.line_weights((&mask.0, mask.1), plane, axis_is_h(p)?, kind)?;
    let mut x = s.vector(c.data())?;
    s.copy(y, &mut x)?;
    s.weigh(c, (&lines, mask.1), &mut x)?;
    s.fft2c(plane, true, &mut x, tmp)?;
    Ok(x)
}

/// Below this part of its item's peak the FFT rounding, not the data, sets the low-resolution angle.
const FLOOR: f64 = 1.0 / 16384.0;

/// `low / max(|low|, FLOOR peak)` of each coil's low-resolution image: its unit phasors, going to
/// 0 where it vanishes, so that the backends' FFT rounding does not choose the angle there.
pub fn phase<S: Backend>(
    s: &S,
    i: &Inputs<S>,
    p: &Params,
    tmp: &mut S::Vector,
) -> Result<S::Vector> {
    let mut low = weighed(s, &i.coils, (i.y.kspace()?, &i.mask), p, Lines::Hann, tmp)?;
    let (peak, inverse) = (s.scalars(0.0)?, s.scalars(0.0)?);
    let plane = (i.coils.grid.h, i.coils.grid.w);
    s.measure(Norm::Peak, plane, (0, 0), &low, &peak)?;
    s.map(Op::Div, num(1.0 / FLOOR), per(&peak), &inverse)?;
    s.scale(per(&inverse), &mut low)?;
    s.project(Set::Bounded, None, &mut low)?;
    Ok(low)
}

/// Turns coil images into what `output_phase` asks for.
pub fn finish<S: Backend>(s: &S, p: &Params, phase: &S::Vector, x: &mut S::Vector) -> Result<()> {
    match p.text("output_phase")? {
        "restored" => Ok(()),
        "demodulated" => s.project(Set::Demodulated, Some(phase), x),
        other => Err(Error::Value(format!("unknown output_phase {other:?}"))),
    }
}
