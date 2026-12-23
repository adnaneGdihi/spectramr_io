//! `dsc_svd`: perfusion from a bolus passage by deconvolution with a truncated SVD.

use super::tofts_linear::{ARRAYS, arterial, frames, uniform};
use super::*;
use crate::kernels::linalg::eigh::{C64, Eigh};
use crate::sample::args::Ty;
use crate::solvers::check::Shape;
use crate::solvers::params::{Default, Must, ParamSpec, Params};

pub static META: SolverMeta = SolverMeta {
    name: "dsc_svd",
    doc: "The residue function r of C = CBF dt (AIF conv r) by the pseudo-inverse of the \
          convolution matrix, its singular values below threshold times the largest removed; \
          block-circulant by default, which an arrival delay does not bias. cbf = max r in 1/s \
          (scale by the haematocrit and density constants for ml/100g/min), cbv = int C / int \
          AIF, mtt = cbv / cbf, tmax = the lag of max r.",
    citation: "Ostergaard et al., Magn Reson Med 36:715 (1996); Wu et al., Magn Reson Med \
               50:164 (2003)",
    workflows: &[Workflow::Perfusion],
    signal_model: Some("dsc_residue"),
    coupled: &["temporal"],
    arrays: ARRAYS,
    outputs: &[
        map("cbf", "1/s"),
        map("cbv", "ratio"),
        map("mtt", "s"),
        map("tmax", "s"),
        VALID,
    ],
    params: &[&[
        ParamSpec {
            name: "threshold",
            ty: Ty::Number,
            default: Default::Number(0.2),
            must: Must::Above(0.0),
            doc: "Singular values at most this times the largest are removed; below 1.",
        },
        ParamSpec {
            name: "circulant",
            ty: Ty::Bool,
            default: Default::Bool(true),
            must: Must::Any,
            doc: "Block-circulant system of twice the frames (Wu), else causal (Ostergaard).",
        },
    ]],
    linear: false,
    refuse,
    ..FIT
};

fn refuse(s: &Shape, p: &Params) -> Result<()> {
    frames("dsc_svd", s, 8, MAX_DSC)?;
    let t = p.number("threshold")?;
    if t >= 1.0 {
        return Err(Error::Value(format!(
            "dsc_svd: needs threshold < 1; got {t}"
        )));
    }
    Ok(())
}

/// `(lags, E)`: the first `E` columns of the truncated pseudo-inverse of `dt A`, the other
/// columns meeting the zero padding of the data. `A_ij = a_(i - j)`, cyclic with `lags = 2 E`,
/// with Ostergaard's weights `a_k = (cp_(k-1) + 4 cp_k + cp_(k+1)) / 6`.
fn pseudo_inverse(cp: &[f64], lags: usize, dt: f64, threshold: f64) -> Result<Vec<f64>> {
    let e = cp.len();
    let at = |k: usize| if k < e { cp[k] } else { 0.0 };
    let a: Vec<f64> = (0..lags)
        .map(|k| (at((k + lags - 1) % lags) + 4.0 * at(k) + at((k + 1) % lags)) / 6.0)
        .collect();
    // The causal matrix is the leading block of the lags, its diagonal and below.
    let entry = |i: usize, j: usize| match (lags == e, i >= j) {
        (true, false) => 0.0,
        _ => a[(i + lags - j) % lags],
    };
    let n = lags;
    let m: Vec<f64> = (0..n * n).map(|x| entry(x / n, x % n)).collect();
    let mut gram = vec![C64::default(); n * n];
    for row in m.chunks(n) {
        for j in 0..n {
            for l in 0..n {
                gram[j * n + l].re += row[j] * row[l];
            }
        }
    }
    let (mut lam, mut v) = (vec![0.0; n], vec![C64::default(); n * n]);
    Eigh::new(n).run(&gram, &mut lam, &mut v)?;
    let cut = threshold * threshold * lam[n - 1];
    let mut out = vec![0.0; n * e];
    for (col, &l) in lam.iter().enumerate().filter(|&(_, &l)| l > cut) {
        // `u^H A^T` of this eigenvector over the kept columns.
        let mut row = vec![C64::default(); e];
        for (i, row) in row.iter_mut().enumerate() {
            for j in 0..n {
                let z = v[j * n + col];
                row.re += z.re * m[i * n + j];
                row.im -= z.im * m[i * n + j];
            }
        }
        for j in 0..n {
            let z = v[j * n + col];
            for (i, r) in row.iter().enumerate() {
                out[j * e + i] += (z.re * r.re - z.im * r.im) / (l * dt);
            }
        }
    }
    Ok(out)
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
    let lags = if p.flag("circulant")? { 2 * e } else { e };
    let time = uniform(s, &i, "dsc_svd")?;
    let cp = arterial(s, &i, "dsc_svd")?;
    let dt = time.map_or(1.0, |(_, dt)| dt);
    let job = Dsc {
        e,
        lags,
        h_w: g.plane(),
        dt,
    };
    let table = match cp {
        Some(cp) => {
            let mut t = pseudo_inverse(&cp, lags, dt, p.number("threshold")?)?;
            t.extend(cp);
            Some(t)
        }
        None => None,
    };
    let table = s.table(job.table_len(), table.as_deref())?;
    let mut planes = s.vector(Dsc::PLANES * g.plane())?;
    s.deconvolve(&job, &table, i.y.kspace()?, &mut planes)?;
    s.unstack(g.plane(), &planes, out)?;
    rec.done(s)
}
