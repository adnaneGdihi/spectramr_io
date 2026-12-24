//! `epi_ghost`: EPI Nyquist ghost correction from reference lines.
//!
//! Lines read with one gradient polarity carry the phase `phi(x) = a + b x` against the others,
//! `x` the column from the image centre. The reference lines, acquired without phase encoding,
//! give `z(x) = conj(P+(x)) P-(x)` in the hybrid space; `a` and `b` are its phase fitted with
//! weights `|z|`, and every line of negative polarity is turned back by all of it.

use super::KSPACE;
use super::ghost_lines::line_weights;
use crate::core::error::{Error, Result};
use crate::solvers::algo::{Algorithm, Takes};
use crate::solvers::check::Shape;
use crate::solvers::fit::Ops as Tables;
use crate::solvers::meta::*;
use crate::solvers::methods::{Inputs, Record, Stat};
use crate::solvers::params::Params;
use crate::solvers::space::{Coils, Grid, Lead, Norm, Op, Space, Status, num, per};

/// The shapes of one call.
#[derive(Clone, Copy, Debug)]
pub struct Ghost {
    pub coils: usize,
    pub segments: usize,
    /// Reference lines per segment.
    pub lines: usize,
    /// The plane of the data.
    pub h: usize,
    pub w: usize,
    /// The items the reference was given for: 1 or all.
    pub lead: usize,
}

impl Ghost {
    /// The values of one item's reference.
    pub fn reference(&self) -> usize {
        self.segments * self.coils * self.lines * self.w
    }

    /// The fits of one item, and the values of each of its float32 outputs.
    pub fn fits(&self) -> usize {
        self.segments * self.coils
    }

    /// The length of the zero-padded `z` whose spectrum starts a fit.
    pub fn padded(&self) -> usize {
        8 * self.w
    }

    /// The length of the table: polarity and segment of every line of the data, then the polarity
    /// of every reference line.
    pub fn table_len(&self) -> usize {
        2 * self.h + self.lines
    }
}

/// What the method needs from a backend.
pub trait Ops: Space + Tables {
    /// Every item's copy of the reference, `(items, S, C, L, w)`, from one of `lead` items.
    fn ghost_reference(&self, job: &Ghost, x: &Self::Vector, out: &mut Self::Vector) -> Result<()>;
    /// From the reference in the hybrid space: `z = conj(P+) P-` of every fit, over its largest
    /// magnitude, centred in `job.padded()` zeros, `(items, S, C, padded)`.
    fn ghost_cross(
        &self,
        job: &Ghost,
        table: &Self::Table,
        reference: &Self::Vector,
        z: &mut Self::Vector,
    ) -> Result<()>;
    /// The phasor `exp(-i phi(x))`, `(items, S, C, w)`, 1 where the fit is not determined, and the
    /// maps `offset`, `slope`, `residual` and `valid`, each `(items, S, C)`. The peak of
    /// `spectrum`, the centred DFT of [`Ops::ghost_cross`], starts the fit.
    fn ghost_fit(
        &self,
        job: &Ghost,
        table: &Self::Table,
        reference: &Self::Vector,
        spectrum: &Self::Vector,
        phasor: &mut Self::Vector,
        maps: &mut [Self::Vector],
    ) -> Result<()>;
    /// Every line of negative polarity of the hybrid data `(items, C, h, w)` times the phasor of
    /// its segment; positive lines are left as they are.
    fn ghost_apply(
        &self,
        job: &Ghost,
        table: &Self::Table,
        phasor: &Self::Vector,
        y: &mut Self::Vector,
    ) -> Result<()>;
}

const fn per_coil(name: &'static str, unit: &'static str) -> OutputSpec {
    OutputSpec {
        name,
        real: true,
        unit,
        dims: &[Dim::Of("reference", 0), Dim::Coils],
    }
}

pub static META: SolverMeta = SolverMeta {
    name: "epi_ghost",
    doc: "Removes the EPI Nyquist ghost of Cartesian k-space (..., C, H, W), readout W, by the \
          constant and linear phase between the two readout polarities, fitted per segment and \
          coil on reference lines. Lines are gridded and already flipped to one direction. Lines of \
          negative polarity are turned by the whole phase, so the image keeps the positive \
          lines' own phase. A segment without a valid coil is left as it is: \
          breakdown, or no_signal and zeros when no segment has one. With 2 reference lines \
          off-resonance between them reads as a ghost; 3 or more, alternating, are balanced. \
          Navigator-free methods are out of scope.",
    citation: "Heid, Proc ISMRM 5:2014 (1997), reference lines; Ahn & Cho, IEEE Trans Med \
               Imaging 6:32 (1987), the reference-free estimate",
    family: Family::Direct,
    algorithm: Algorithm {
        name: "reference_phase_fit",
        takes: Takes::Nothing,
    },
    operator: "none",
    regularisers: &[],
    tier: 3,
    input_domain: Domain::Kspace,
    solve_domain: Domain::Kspace,
    output_domain: Domain::Kspace,
    trajectory: Trajectory::Cartesian,
    sampling: Sampling::Any,
    accel_limit: "none",
    workflows: &[Workflow::Functional, Workflow::DiffusionWeighted],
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
            "reference",
            4,
            "(S, C, L, W): per segment L >= 2 readouts without phase encoding, of both \
             polarities, flipped like the data",
        )
        .per_item(),
        ArraySpec::real(
            "polarity",
            1,
            "(H,): +1 or -1, the readout polarity of every line; alternating from +1 if absent",
        )
        .optional(),
        ArraySpec::real(
            "reference_polarity",
            1,
            "(L,): the same for the reference lines; alternating from +1 if absent",
        )
        .optional(),
        ArraySpec::real(
            "segment",
            1,
            "(H,): the segment, 0 to S - 1, of every line; required when S > 1",
        )
        .optional(),
    ],
    outputs: &[
        KSPACE,
        per_coil("phase_offset", "rad"),
        per_coil("phase_slope", "rad/pixel"),
        per_coil("residual", "rad"),
        per_coil("valid", "ratio"),
    ],
    quality: &[],
    linear: true,
    convergence: Convergence::Direct,
    exact_prox: true,
    draws: false,
    params: &[],
    refuse,
};

fn refuse(s: &Shape, _: &Params) -> Result<()> {
    let fail = |what: String| Err(Error::Value(format!("epi_ghost: {what}")));
    let Some(&[_, segments, coils, lines, w]) = s.array("reference") else {
        return fail("requires the array reference (S, C, L, W)".into());
    };
    let (h, width) = (s.coils.grid.h, s.coils.grid.w);
    if coils != s.coils.coils || w != width {
        return fail(format!(
            "the reference has {coils} coils of width {w}, the data {} of width {width}",
            s.coils.coils
        ));
    }
    if lines < 2 || w < 2 {
        return fail(format!(
            "needs at least 2 reference lines and 2 columns, got {lines} x {w}"
        ));
    }
    for (name, n) in [
        ("polarity", h),
        ("reference_polarity", lines),
        ("segment", h),
    ] {
        if s.array(name).is_some_and(|d| d != [n]) {
            return fail(format!("{name} must have {n} values"));
        }
    }
    if segments > 1 && s.array("segment").is_none() {
        return fail(format!("{segments} segments need the array segment"));
    }
    Ok(())
}

/// The array `name` on the host, or `default` for every index when it was not given. `None` while
/// measuring.
fn line_values<S: Ops>(
    s: &S,
    i: &Inputs<S>,
    name: &str,
    (n, default): (usize, fn(usize) -> f64),
    allowed: impl Fn(f64) -> bool,
) -> Result<Option<Vec<f64>>> {
    let Some((w, _)) = i.real(name) else {
        return Ok(Some((0..n).map(default).collect()));
    };
    let v = s.host(w)?;
    match v.iter().flatten().find(|&&x| !allowed(x)) {
        Some(x) => Err(Error::Value(format!("epi_ghost: {name} holds {x}"))),
        None => Ok(v),
    }
}

fn alternating(k: usize) -> f64 {
    if k.is_multiple_of(2) { 1.0 } else { -1.0 }
}

pub fn run<S: crate::solvers::Backend>(
    s: &S,
    i: Inputs<S>,
    _: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let c = i.coils;
    let missing = || Error::Value("epi_ghost: requires the array reference".into());
    let (reference, dims, lead) = i.complex_lead("reference").ok_or_else(missing)?;
    let &[segments, coils, lines, w] = dims else {
        return Err(missing());
    };
    let job = Ghost {
        coils,
        segments,
        lines,
        h: c.grid.h,
        w,
        lead,
    };
    let sign = |v: f64| v == 1.0 || v == -1.0;
    let whole = |v: f64| v >= 0.0 && v < segments as f64 && v.fract() == 0.0;
    let pol = line_values(s, &i, "polarity", (job.h, alternating), sign)?;
    let seg = line_values(s, &i, "segment", (job.h, |_| 0.0), whole)?;
    let ref_pol = line_values(s, &i, "reference_polarity", (lines, alternating), sign)?;
    if let Some(p) = &ref_pol
        && !(p.contains(&1.0) && p.contains(&-1.0))
    {
        return Err(Error::Value(
            "epi_ghost: reference_polarity needs a line of each polarity".into(),
        ));
    }
    let ref_pol = ref_pol.map(line_weights).transpose()?;
    let values = pol
        .zip(seg)
        .zip(ref_pol)
        .map(|((p, s), r)| [p, s, r].concat());
    let table = s.table(job.table_len(), values.as_deref())?;

    let mut hybrid = s.vector(job.reference())?;
    let mut tmp = s.vector(job.reference())?;
    s.ghost_reference(&job, reference, &mut hybrid)?;
    s.fft2c((1, w), true, &mut hybrid, &mut tmp)?;
    let padded = job.padded();
    let mut spectrum = s.vector(job.fits() * padded)?;
    let mut tmp = s.vector(job.fits() * padded)?;
    s.ghost_cross(&job, &table, &hybrid, &mut spectrum)?;
    s.fft2c((1, padded), false, &mut spectrum, &mut tmp)?;
    let mut phasor = s.vector(job.fits() * w)?;
    let (kspace, maps) = out.split_at_mut(1);
    s.ghost_fit(&job, &table, &hybrid, &spectrum, &mut phasor, maps)?;

    let data = &mut kspace[0];
    let mut tmp = s.vector(c.data())?;
    s.copy(i.y.kspace()?, data)?;
    s.fft2c((1, w), true, data, &mut tmp)?;
    s.ghost_apply(&job, &table, &phasor, data)?;
    s.fft2c((1, w), false, data, &mut tmp)?;
    rec.done(s)?;
    // An item none of whose coils could be fitted was not corrected: no signal, zero output. One
    // with a segment left uncorrected among others is a breakdown. `valid` is 0 or 1, so its
    // squares summed over the coils count the fits of a segment.
    let valid = &maps[3];
    let per_segment = Coils {
        grid: Grid {
            items: s.items(),
            frames: segments,
            h: 1,
            w: 1,
        },
        sets: 1,
        coils,
        maps: Lead {
            items: s.items(),
            frames: segments,
        },
    };
    let mut live = s.vector(segments)?;
    s.combine(&per_segment, valid, valid, &mut live)?;
    s.clip(num(1.0), (1, segments), (0, 0), &mut live)?;
    let (any, none) = (s.scalars(0.0)?, s.scalars(0.0)?);
    let (broken, mark) = (s.scalars(0.0)?, s.scalars(0.0)?);
    let keep = s.scalars(0.0)?;
    let status = rec.at(Stat::Status);
    s.measure(Norm::One, (1, segments), (0, 0), &live, &broken)?;
    s.map(Op::Gt, num(segments as f64 - 0.5), per(&broken), &broken)?;
    s.map(Op::Mul, per(&broken), num(Status::Breakdown.code()), &mark)?;
    s.map(Op::First, per(&mark), per(status), status)?;
    s.measure(Norm::Peak, (1, job.fits()), (0, 0), valid, &any)?;
    s.map(Op::IsZero, per(&any), num(0.0), &none)?;
    s.map(Op::Mul, per(&none), num(Status::NoSignal.code()), &mark)?;
    s.map(Op::First, per(&mark), per(status), status)?;
    s.map(Op::IsZero, per(&none), num(0.0), &keep)?;
    s.blank(&keep, data)
}
