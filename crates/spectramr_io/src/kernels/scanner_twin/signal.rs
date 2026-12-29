//! `S_l` per object cell: the longitudinal magnetisation carried over every repetition, then the
//! echo weighting of each acquired line.

use super::{Object, Plan};
use crate::core::error::{Error, Result};
use crate::core::scoped_par;

/// Cells handed to one thread at a time.
const UNIT: usize = 1024;

pub(crate) fn check(o: &Object<'_>, i: usize) -> Result<bool> {
    let v = [
        o.t1_ms[i], o.t2_ms[i], o.pd[i], o.adc[i], o.ppm[i], o.b0_hz[i], o.b1[i],
    ];
    if v.iter().any(|x| !x.is_finite()) || o.pd[i] < 0.0 {
        return Err(Error::Value(format!(
            "scan: cell {i} holds a non-finite value or a negative pd: {v:?}"
        )));
    }
    if o.pd[i] > 0.0 && !(o.t1_ms[i] > 0.0 && o.t2_ms[i] > 0.0) {
        return Err(Error::Value(format!(
            "scan: cell {i} has pd > 0 but t1_ms or t2_ms <= 0"
        )));
    }
    if let Some(d) = o.tensor
        && (0..6).any(|q| !d[q * o.pd.len() + i].is_finite())
    {
        return Err(Error::Value(format!(
            "scan: cell {i} holds a non-finite diffusion tensor"
        )));
    }
    Ok(o.pd[i] > 0.0)
}

/// Writes `S_l` of one cell into `out` (one value per line).
fn cell(p: &Plan, o: &Object<'_>, i: usize, out: &mut [f32]) {
    let (t1, t2) = (f64::from(o.t1_ms[i]) * 1e-3, f64::from(o.t2_ms[i]) * 1e-3);
    let b1 = f64::from(o.b1[i]);
    let e_te = (-p.te_s / t2).exp();
    let mut mz = 1.0f64;
    let mut line = 0;
    let mut timing = [f64::NAN; 2];
    let (mut e_a, mut e_b) = (0.0, 0.0);
    for (rep, &[a, r, tau, tr]) in p.reps.iter().enumerate() {
        let a = (a * b1).to_radians();
        let r = (r * b1).to_radians();
        if timing != [tau, tr] {
            timing = [tau, tr];
            e_a = (-tau / t1).exp();
            e_b = (-(tr - tau) / t1).exp();
        }
        while line < p.lines.len() && p.lines[line][0] as usize == rep {
            let half = (0.5 * r).sin();
            let b = if let Some(d) = o.tensor {
                let along = |q: usize| p.b_lines[line][q] * f64::from(d[q * o.pd.len() + i]);
                (0..6).map(along).sum()
            } else if p.g.adc_known {
                p.lines[line][1] * f64::from(o.adc[i])
            } else {
                0.0
            };
            let s = f64::from(o.pd[i]) * (mz * a.sin()).abs() * half * half * e_te * (-b).exp();
            out[line] = s as f32;
            line += 1;
        }
        mz *= a.cos();
        mz = 1.0 + (mz - 1.0) * e_a;
        mz *= r.cos();
        mz = 1.0 + (mz - 1.0) * e_b;
    }
}

/// `(S, spread)`: `S` is `(cell, line)`, `spread` the largest `(max - min) / max` over cells.
pub fn signal(p: &Plan, o: &Object<'_>, threads: usize) -> Result<(Vec<f32>, f32)> {
    let n = p.lines.len();
    let mut s = vec![0f32; p.g.cells() * n];
    let t = scoped_par::threads_for(s.len() * 8, threads);
    scoped_par::try_for_each_run(&mut s, n * UNIT, t, |first, run| -> Result<()> {
        for (j, out) in run.chunks_mut(n).enumerate() {
            let i = first * UNIT + j;
            if check(o, i)? {
                cell(p, o, i, out);
            }
        }
        Ok(())
    })?;
    let spread = s.chunks(n).fold(0f32, |acc, c| {
        let (lo, hi) = c
            .iter()
            .fold((f32::INFINITY, 0f32), |(lo, hi), &v| (lo.min(v), hi.max(v)));
        if hi > 0.0 {
            acc.max((hi - lo) / hi)
        } else {
            acc
        }
    });
    Ok((s, spread))
}

/// Refuses a spread that is not `(3, cells)`, finite and not negative.
pub(crate) fn check_spread(spread: Option<&[f32]>, cells: usize) -> Result<()> {
    match spread {
        Some(s) if s.len() != 3 * cells => Err(Error::Value(format!(
            "b0_spread_hz must hold 3 x {cells} values, got {}",
            s.len()
        ))),
        Some(s) if s.iter().any(|v| !(v.is_finite() && *v >= 0.0)) => Err(Error::Value(
            "b0_spread_hz must be finite and not negative".into(),
        )),
        _ => Ok(()),
    }
}

/// The share of a cell's signal left at net dephasing time `tau` (s): the mean phase factor over
/// uniform off-resonance spreads of `hz` along three axes, `prod sinc(hz tau)`.
pub(crate) fn dephased(hz: [f64; 3], tau: f64) -> f64 {
    hz.iter().fold(1.0, |acc, &w| {
        let x = std::f64::consts::PI * w * tau;
        if x.abs() < 1e-9 {
            acc
        } else {
            acc * x.sin() / x
        }
    })
}
