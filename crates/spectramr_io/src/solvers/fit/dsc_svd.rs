//! `dsc_svd`: perfusion from a bolus passage by deconvolution with a truncated SVD.

use super::tofts_linear::{ARRAYS, arterial, frames, uniform};
use super::*;
use crate::kernels::linalg::eigh::{C64, Eigh};
use crate::sample::args::Ty;
use crate::solvers::check::Shape;
use crate::solvers::params::{Default, Must, ParamSpec, Params};

pub static META: SolverMeta = SolverMeta {
    name: "dsc_svd",
    needs_phase: PhaseNeed::Sign,
    doc: "The residue function r of C = CBF dt (AIF conv r) by the pseudo-inverse of the \
          convolution matrix, its singular values below threshold times the largest removed; \
          block-circulant by default, which an arrival delay does not bias but which needs curves \
          back at baseline by the last frame. Truncation underestimates cbf at short transit \
          times. cbf = max r in 1/s \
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
            name: "min_snr",
            ty: Ty::Number,
            default: Default::Number(3.0),
            must: Must::AtLeast(0.0),
            doc: "A voxel is valid only if the peak of its 3-frame mean stands this many noise \
                  deviations above its median, the noise taken from second differences; 0 is off.",
        },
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
/// with Ostergaard's weights `a_k = (cp_(k-1) + 4 cp_k + cp_(k+1)) / 6`, `cp` 0 outside `0..E`.
fn pseudo_inverse(cp: &[f64], lags: usize, dt: f64, threshold: f64) -> Result<Vec<f64>> {
    let e = cp.len();
    let at = |k: usize| if k < e { cp[k] } else { 0.0 };
    let a: Vec<f64> = (0..lags)
        .map(|k| {
            // Only the circulant system wraps; `at` is already 0 before the first frame.
            let next = if lags == e { k + 1 } else { (k + 1) % lags };
            (k.checked_sub(1).map_or(0.0, at) + 4.0 * at(k) + at(next)) / 6.0
        })
        .collect();
    if lags > e {
        Ok(circulant(&a, e, dt, threshold))
    } else {
        causal(&a, dt, threshold)
    }
}

/// A circulant matrix is diagonal in the DFT, its singular values `|A_f|`: the pseudo-inverse is
/// circulant too, with no decomposition to compute.
fn circulant(a: &[f64], e: usize, dt: f64, threshold: f64) -> Vec<f64> {
    let n = a.len();
    let turn: Vec<(f64, f64)> = (0..n)
        .map(|k| (std::f64::consts::TAU * k as f64 / n as f64).sin_cos())
        .collect();
    let spectrum: Vec<(f64, f64)> = (0..n)
        .map(|f| {
            a.iter().enumerate().fold((0.0, 0.0), |(re, im), (k, &v)| {
                let (sin, cos) = turn[f * k % n];
                (re + v * cos, im - v * sin)
            })
        })
        .collect();
    let power = |&(re, im): &(f64, f64)| re * re + im * im;
    let cut = threshold * threshold * spectrum.iter().map(power).fold(0.0, f64::max);
    let mut first = vec![0.0; n];
    for (f, z) in spectrum.iter().enumerate().filter(|(_, z)| power(z) > cut) {
        let scale = 1.0 / (power(z) * n as f64 * dt);
        for (m, out) in first.iter_mut().enumerate() {
            let (sin, cos) = turn[f * m % n];
            *out += (z.0 * cos + z.1 * sin) * scale;
        }
    }
    (0..n * e).map(|x| first[(x / e + n - x % e) % n]).collect()
}

/// The causal matrix, lower triangular, by the eigendecomposition of its Gram.
fn causal(a: &[f64], dt: f64, threshold: f64) -> Result<Vec<f64>> {
    let n = a.len();
    let m: Vec<f64> = (0..n * n)
        .map(|x| (x / n).checked_sub(x % n).map_or(0.0, |k| a[k]))
        .collect();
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
    let mut out = vec![0.0; n * n];
    for (col, &l) in lam.iter().enumerate().filter(|&(_, &l)| l > cut) {
        // `u^H A^T` of this eigenvector.
        let mut row = vec![C64::default(); n];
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
                out[j * n + i] += (z.re * r.re - z.im * r.im) / (l * dt);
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
        min_snr: p.number("min_snr")?,
    };
    let table = match cp {
        Some(cp) => {
            let by_lag = pseudo_inverse(&cp, lags, dt, p.number("threshold")?)?;
            // Stored (E, lags), so that the lags of one frame are contiguous.
            let mut t: Vec<f64> = (0..e * lags)
                .map(|x| by_lag[x % lags * e + x / lags])
                .collect();
            t.extend(cp);
            Some(t)
        }
        None => None,
    };
    let table = s.table(job.table_len(), table.as_deref())?;
    let mut planes = s.vector(Dsc::PLANES * g.plane())?;
    s.deconvolve(&job, &table, i.y.kspace()?, &mut planes)?;
    s.unstack(g.plane(), &planes, out)?;
    rec.valid_share(s, &out[4], g.plane())?;
    rec.done(s)
}
