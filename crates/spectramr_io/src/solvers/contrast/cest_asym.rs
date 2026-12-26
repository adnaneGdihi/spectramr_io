//! `cest_asym`: the magnetisation transfer asymmetry of a Z-spectrum, shifted to the water line.

use super::super::fit::{VALID, axis_array, axis_len, map};
use super::*;
use crate::core::error::Error;
use crate::solvers::check::Shape;
use crate::solvers::fit::FIT;
use crate::solvers::meta::*;
use crate::solvers::methods::{Inputs, Record};
use crate::solvers::params::{Default, Params, value};

/// The offsets `(E,)` of a Z-spectrum split into the references `S0` (at least `ref_ppm` from
/// water) and the spectrum, its indices by ascending offset.
pub(super) fn split(method: &str, offsets: &[f64], ref_ppm: f64) -> Result<(Vec<f64>, Vec<f64>)> {
    let e = offsets.len();
    let references: Vec<f64> = (0..e)
        .filter(|&k| offsets[k].abs() >= ref_ppm)
        .map(|k| k as f64)
        .collect();
    let mut spectrum: Vec<usize> = (0..e).filter(|&k| offsets[k].abs() < ref_ppm).collect();
    spectrum.sort_by(|&a, &b| offsets[a].total_cmp(&offsets[b]));
    let repeated = spectrum.windows(2).any(|w| offsets[w[0]] == offsets[w[1]]);
    if references.is_empty() || spectrum.len() < 3 || repeated {
        return Err(Error::Value(format!(
            "{method}: needs a reference S0 at |offset| >= {ref_ppm} ppm and at least 3 distinct \
             offsets below it; got {offsets:?}"
        )));
    }
    Ok((references, spectrum.into_iter().map(|k| k as f64).collect()))
}

pub(super) const OFFSETS: ArraySpec = axis_array(
    "offsets",
    "ppm",
    "Saturation offset of every image; those at |offset| >= ref_ppm are the S0 references.",
);

pub static META: SolverMeta = SolverMeta {
    name: "cest_asym",
    needs_phase: PhaseNeed::Sign,
    doc: "MTR asymmetry Z(-d) - Z(+d), Z = S / S0, of an image series (..., E, H, W) at the offset \
          d from water: Z is interpolated linearly at +-d + shift, shift (H, W) the water line of \
          the voxel in ppm (wassr gives it). A voxel outside the measured offsets is invalid.",
    citation: "Zhou et al., Nat Med 9:1085 (2003); Kim et al. (WASSR), Magn Reson Med 61:1441 (2009)",
    workflows: &[Workflow::Quantitative],
    coupled: &["offset"],
    arrays: &[
        OFFSETS,
        ArraySpec::real("shift", 2, "Water line of each voxel, (H, W); 0 if absent.")
            .in_unit("ppm")
            .optional()
            .per_item(),
    ],
    outputs: &[
        map("mtr_asym", "ratio"),
        map("z_positive", "ratio"),
        map("z_negative", "ratio"),
        VALID,
    ],
    params: &[&[
        value("offset", Default::Required, "The offset d from water, ppm."),
        value(
            "ref_ppm",
            Default::Number(100.0),
            "Images at least this far from water are S0 references, ppm.",
        ),
    ]],
    refuse,
    ..FIT
};

fn refuse(s: &Shape, _: &Params) -> Result<()> {
    axis_len("cest_asym", s, "offsets", 4)?;
    let g = s.coils.grid;
    let shift = s.array("shift").map(|d| &d[d.len() - 2..]);
    if shift.is_some_and(|d| d != [g.h, g.w]) {
        return Err(Error::Value(format!(
            "cest_asym: needs shift of ({}, {}); got {shift:?}",
            g.h, g.w
        )));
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
    let e = g.frames;
    let offsets = i
        .real("offsets")
        .ok_or_else(|| Error::Value("cest_asym: requires the array offsets".into()))?;
    let offsets = s.host(offsets.0)?;
    let table = offsets
        .map(|o| -> Result<Vec<f64>> {
            let (refs, spectrum) = split("cest_asym", &o, p.number("ref_ppm")?)?;
            let d = p.number("offset")?;
            let mut t = vec![refs.len() as f64, spectrum.len() as f64];
            let sorted: Vec<f64> = spectrum.iter().map(|&k| o[k as usize]).collect();
            t.extend(refs);
            t.extend(spectrum);
            t.extend(sorted);
            t.push(d);
            t.resize(3 + 2 * o.len(), 0.0);
            Ok(t)
        })
        .transpose()?;
    let job = Formula {
        rule: Rule::Asym,
        e,
        coils: 1,
        h_w: g.plane(),
        scale: 1.0,
        per_voxel: false,
        magnitude: false,
        len: 3 + 2 * e,
    };
    let table = s.table(job.len, table.as_deref())?;
    let mut planes = s.vector(job.planes() * g.plane())?;
    let aux = i.real("shift").map(|b| b.0);
    s.formula(&job, &table, aux, i.y.kspace()?, &mut planes)?;
    s.unstack(g.plane(), &planes, out)?;
    rec.done(s)
}
