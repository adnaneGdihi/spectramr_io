//! `ideal`: water and fat of multi-echo data with a multi-peak fat spectrum, field map and R2*.

use super::b0_multi_echo::{GRID, echoes};
use super::spectral::{KEEP, Spectral, tables};
use super::*;
use crate::sample::args::Ty;
use crate::solvers::check::Shape;
use crate::solvers::params::{Default, Must, ParamSpec, Params, int};
use crate::solvers::splitting::copy_block;
use std::f64::consts::TAU;

pub static META: SolverMeta = SolverMeta {
    name: "ideal",
    needs_phase: PhaseNeed::Complex,
    doc: "s_e = (W + F sum_p a_p exp(i 2 pi df_p t_e)) exp((i 2 pi f - R2*) t_e): the frequency by \
          variable projection over a grid (with rates of R2*), then n_smooth Jacobi sweeps in the \
          plane that replace a voxel's local optimum by the one closest to its neighbours' median \
          (against water-fat swaps), then Gauss-Newton on (f, R2*). fat_frequency is df_p in Hz at \
          the scanner's field, negative below water; fat_amplitude the relative a_p.",
    citation: "Reeder et al., Magn Reson Med 54:636 (2005); Hernando et al., Magn Reson Med 63:79 \
               (2010)",
    signal_model: Some("water_fat"),
    voxelwise: false,
    arrays: &[
        axis_array("te", "ms", "Echo times."),
        axis_array(
            "fat_frequency",
            "Hz",
            "Offsets of the fat peaks from water.",
        ),
        axis_array("fat_amplitude", "ratio", "Relative amplitude of each peak."),
    ],
    outputs: &[
        complex("water"),
        complex("fat"),
        map("fat_fraction", "ratio"),
        map("b0", "Hz"),
        map("r2star", "1/ms"),
        VALID,
    ],
    params: &[&[
        GRID,
        int(
            "n_smooth",
            10,
            0.0,
            "Smoothing sweeps over the plane, at most 200.",
        ),
        int(
            "newton",
            8,
            0.0,
            "Gauss-Newton steps at the end, at most 64.",
        ),
        ParamSpec {
            name: "fit_r2star",
            ty: Ty::Bool,
            default: Default::Bool(true),
            must: Must::Any,
            doc: "Fit R2*; off, it is 0.",
        },
        ParamSpec {
            name: "r2star_max",
            ty: Ty::Number,
            default: Default::Number(0.3),
            must: Must::Above(0.0),
            doc: "Largest rate of the search grid, 1/ms (the Gauss-Newton steps may pass it).",
        },
        int(
            "r2star_grid",
            8,
            2.0,
            "Rates of the search grid from 0, 2 to 64.",
        ),
    ]],
    refuse,
    ..FIT
};

pub(in crate::solvers) const fn complex(name: &'static str) -> OutputSpec {
    OutputSpec {
        name,
        real: false,
        unit: "as_input",
        dims: &[Dim::Plane],
    }
}

fn refuse(s: &Shape, p: &Params) -> Result<()> {
    echoes("ideal", s, p, 3)?;
    let peaks = (s.array("fat_frequency"), s.array("fat_amplitude"));
    let ok = matches!(peaks, (Some(f), Some(a)) if f == a && f[0] >= 1);
    if !ok || s.coils.coils != 1 {
        return Err(Error::Value(format!(
            "ideal: needs one amplitude per fat frequency and one value per voxel (combine the \
             coils first); got peaks {peaks:?} and {} coil(s)",
            s.coils.coils
        )));
    }
    if p.count("n_smooth")? > 200 || p.count("newton")? > 64 || p.count("r2star_grid")? > 64 {
        return Err(Error::Value(
            "ideal: needs n_smooth <= 200, newton <= 64 and 2 <= r2star_grid <= 64".into(),
        ));
    }
    Ok(())
}

/// The table's inputs from the arrays: `t` (s) and `a(t) = sum_p a_p exp(i 2 pi df_p t)`, whose angle
/// to a constant must have a sine squared above `apart`.
pub(in crate::solvers) fn model(
    method: &str,
    te: &[f64],
    frequency: &[f64],
    amplitude: &[f64],
    apart: f64,
) -> Result<(Vec<f64>, Vec<[f64; 2]>)> {
    let t: Vec<f64> = te.iter().map(|te| te * 1e-3).collect();
    let a: Vec<[f64; 2]> = t
        .iter()
        .map(|t| {
            frequency.iter().zip(amplitude).fold([0.0; 2], |s, (f, a)| {
                let (sin, cos) = (TAU * f * t).sin_cos();
                [s[0] + a * cos, s[1] + a * sin]
            })
        })
        .collect();
    let power: f64 = a.iter().map(|a| a[0] * a[0] + a[1] * a[1]).sum();
    let sum = a.iter().fold([0.0; 2], |s, a| [s[0] + a[0], s[1] + a[1]]);
    // The Gram of the columns [1, a] is singular when `a` is the same at every echo.
    let along = sum[0] * sum[0] + sum[1] * sum[1];
    let limit = (1.0 - apart) * t.len() as f64 * power;
    if along.partial_cmp(&limit) != Some(std::cmp::Ordering::Less) {
        return Err(Error::Value(format!(
            "{method}: the fat modulation is the same at every echo (or 0), so water and fat \
             cannot be told apart; choose other echo times or peaks"
        )));
    }
    Ok((t, a))
}

pub fn run<S: crate::solvers::Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let g = i.coils.grid;
    let te = axis_values(s, &i, ("ideal", "te"), (3, 0.0))?;
    let peaks = |name| -> Result<Option<Vec<f64>>> {
        match i.real(name) {
            Some(w) => s.host(w.0),
            None => Err(Error::Value(format!("ideal: requires the array {name}"))),
        }
    };
    let (frequency, amplitude) = (peaks("fat_frequency")?, peaks("fat_amplitude")?);
    let fit_rate = p.flag("fit_r2star")?;
    let job = Spectral {
        e: g.frames,
        coils: 1,
        h: g.h,
        w: g.w,
        grid: p.count("grid")?,
        k: 2,
        rates: if fit_rate { p.count("r2star_grid")? } else { 1 },
        keep: KEEP,
        refine: 0,
        newton: p.count("newton")? as u32,
        fit_rate,
    };
    let top = p.number("r2star_max")? * 1e3;
    let rates: Vec<f64> = (0..job.rates)
        .map(|r| top * r as f64 / (job.rates.max(2) - 1) as f64)
        .collect();
    let built = match (te, frequency, amplitude) {
        (Some(te), Some(f), Some(a)) => {
            let (t, a) = model("ideal", &te, &f, &a, 1e-6)?;
            Some(tables(&job, &t, &rates, &a))
        }
        _ => None,
    };
    let table = s.table(job.table_len(), built.as_deref())?;
    let hw = job.h_w();
    let y = i.y.kspace()?;
    let mut candidates = s.vector(job.planes() * hw)?;
    s.search(&job, &table, y, &mut candidates)?;
    // The global optimum of every voxel: the first frequency and rate.
    let (mut cur, mut next) = (s.vector(2 * hw)?, s.vector(2 * hw)?);
    // `f` is block 0 of the candidates, its rate block keep + 1.
    for (plane, block) in [(0, 0), (1, job.keep + 1)] {
        copy_block(s, (g.h, g.w), hw, (&candidates, block), (&mut cur, plane))?;
    }
    for _ in 0..p.count("n_smooth")? {
        s.smooth(&job, &table, &candidates, &cur, &mut next)?;
        std::mem::swap(&mut cur, &mut next);
    }
    let mut planes = s.vector(6 * hw)?;
    s.separate(&job, &table, &cur, y, &mut planes)?;
    s.unstack(hw, &planes, out)?;
    rec.valid_share(s, &out[5], hw)?;
    rec.done(s)
}
