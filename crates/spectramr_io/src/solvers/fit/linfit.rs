//! `linfit`: the least-squares fit of a design matrix shared by all voxels.

use super::*;
use crate::solvers::check::Shape;
use crate::solvers::params::Params;

pub static META: SolverMeta = SolverMeta {
    name: "linfit",
    doc: "min_c ||design c - y||^2 per voxel along the coupled axis, real design (E, P), P <= 8; \
          real and imaginary parts share the design.",
    citation: "normal equations",
    linear: true,
    coupled: &["echo"],
    arrays: &[ArraySpec {
        name: "design",
        real: true,
        rank: 2,
        unit: "",
        required: true,
        doc: "The design matrix (E, P).",
    }],
    outputs: &[
        OutputSpec {
            name: "coefficients",
            real: false,
            unit: "arbitrary",
            dims: &[Dim::Of("design", 1), Dim::Plane],
        },
        RESIDUAL,
        VALID,
    ],
    refuse,
    ..FIT
};

fn refuse(s: &Shape, _: &Params) -> Result<()> {
    let (e, got) = (s.coils.grid.frames, s.array("design"));
    let fits = got.is_some_and(|d| d[0] == e && d[1] <= MAX_P && d[1] <= e);
    if !fits || s.coils.coils != 1 {
        return Err(Error::Value(format!(
            "linfit: needs an image series (..., E, H, W) and a design (E, P) with P <= E and \
             P <= {MAX_P}; got E = {e}, {} coil(s), design {got:?}",
            s.coils.coils
        )));
    }
    Ok(())
}

/// Raises naming the first column that is a combination of those before it.
fn full_rank(x: &[f64], e: usize, p: usize) -> Result<()> {
    let mut q: Vec<Vec<f64>> = Vec::new();
    for j in 0..p {
        let mut v: Vec<f64> = (0..e).map(|k| x[k * p + j]).collect();
        let size = v.iter().map(|v| v * v).sum::<f64>();
        for u in &q {
            let d: f64 = u.iter().zip(&v).map(|(u, v)| u * v).sum();
            v.iter_mut().zip(u).for_each(|(v, u)| *v -= d * u);
        }
        let left = v.iter().map(|v| v * v).sum::<f64>();
        if left.is_nan() || left <= 1e-10 * size {
            return Err(Error::Value(format!(
                "linfit: column {j} of the design is zero or depends on the earlier ones"
            )));
        }
        v.iter_mut().for_each(|v| *v /= left.sqrt());
        q.push(v);
    }
    Ok(())
}

pub fn run<S: crate::solvers::Backend>(
    s: &S,
    i: Inputs<S>,
    _: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let g = i.coils.grid;
    let (design, dims) = i
        .real("design")
        .ok_or_else(|| Error::Value("linfit: requires the array design".into()))?;
    let (e, p) = (dims[0], dims[1]);
    let host = s.host(design)?;
    if let Some(x) = &host {
        full_rank(x, e, p)?;
    }
    let job = Linfit {
        e,
        p,
        h_w: g.plane(),
        rule: Rule::Coefficients,
        signal_weights: false,
        reweight: 0,
        eps_abs: 0.0,
        eps_rel: 0.0,
        floor: 0.0,
    };
    let x = s.table(e * p, host.as_deref())?;
    let mut planes = s.vector(job.planes() * g.plane())?;
    s.linfit(&job, &x, i.y, &mut planes)?;
    s.unstack(g.plane(), &planes, out)?;
    done(s, rec)
}
