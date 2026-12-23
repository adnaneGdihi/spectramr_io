//! `dti_wls`: the diffusion tensor by the weighted log-linear fit of the linfit engine.

use super::*;
use crate::sample::args::Ty;
use crate::solvers::check::Shape;
use crate::solvers::params::{Default, Must, ParamSpec, Params};
use Dim::{Fixed, Plane};

const fn volume(name: &'static str, unit: &'static str, n: usize) -> OutputSpec {
    let dims: &[Dim] = match n {
        3 => &[Fixed(3), Plane],
        _ => &[Fixed(6), Plane],
    };
    OutputSpec {
        name,
        real: true,
        unit,
        dims,
    }
}

pub static META: SolverMeta = SolverMeta {
    name: "dti_wls",
    doc: "ln S = ln S0 - b g^T D g by least squares weighted by the fitted S^2, then the \
          eigen-decomposition of D. A voxel with a floored sample or a negative eigenvalue is NaN \
          in every map with valid 0.",
    citation: "Basser, Mattiello & LeBihan, J Magn Reson B 103:247 (1994)",
    workflows: &[Workflow::DiffusionWeighted],
    signal_model: Some("dti"),
    coupled: &["diffusion_encoding"],
    arrays: &[
        axis_array(
            "b_values",
            "s/mm^2",
            "One per volume, >= 0, one of them at most 1 % of the largest.",
        ),
        ArraySpec::real(
            "directions",
            2,
            "(E, 3) unit gradient directions; anything where b is at most 1 % of the largest.",
        ),
    ],
    outputs: &[
        map("md", "mm^2/s"),
        map("fa", "ratio"),
        map("ad", "mm^2/s"),
        map("rd", "mm^2/s"),
        volume("eigenvalues", "mm^2/s", 3),
        volume("direction", "ratio", 3),
        volume("tensor", "mm^2/s", 6),
        map("s0", "as_input"),
        RESIDUAL,
        VALID,
    ],
    params: &[&[
        ParamSpec {
            name: "reweight",
            ty: Ty::Int,
            default: Default::Int(1),
            must: Must::AtLeast(0.0),
            doc: "Re-solves with the weights of the fitted signal, at most 8.",
        },
        ParamSpec {
            name: "eps",
            ty: Ty::Number,
            default: Default::Number(1e-6),
            must: Must::Above(0.0),
            doc: "A sample at most eps times the voxel's peak is floored and sets valid 0.",
        },
    ]],
    refuse,
    ..FIT
};

fn refuse(s: &Shape, p: &Params) -> Result<()> {
    axis_len("dti_wls", s, "b_values", 7)?;
    let e = s.coils.grid.frames;
    let got = s.array("directions");
    if got != Some(&[e, 3]) || e > 1024 || p.count("reweight")? > 8 {
        return Err(Error::Value(format!(
            "dti_wls: needs directions of ({e}, 3), E <= 1024 and reweight <= 8; got {got:?}, E = {e}"
        )));
    }
    Ok(())
}

/// The design `(E, 7)`: `1, -b gx^2, -b gy^2, -b gz^2, -2b gx gy, -2b gx gz, -2b gy gz`. Refuses
/// a table that does not determine it.
fn design(b: &[f64], g: &[f64]) -> Result<Vec<f64>> {
    let top = b.iter().fold(0.0f64, |m, &b| m.max(b));
    if !b.iter().any(|&b| b <= 0.01 * top) {
        return Err(Error::Value(
            "dti_wls: needs one volume with b at most 1 % of the largest".into(),
        ));
    }
    let mut x = Vec::with_capacity(7 * b.len());
    for (e, (&b, g)) in b.iter().zip(g.as_chunks::<3>().0).enumerate() {
        let size = g.iter().map(|g| g * g).sum::<f64>().sqrt();
        if b > 0.01 * top && (size - 1.0).abs() > 1e-3 {
            return Err(Error::Value(format!(
                "dti_wls: direction {e} has length {size}, not 1"
            )));
        }
        let [u, v, w] = match size > 0.0 {
            true => [g[0] / size, g[1] / size, g[2] / size],
            false => [0.0; 3],
        };
        x.extend([1.0, -b * u * u, -b * v * v, -b * w * w]);
        x.extend([-2.0 * b * u * v, -2.0 * b * u * w, -2.0 * b * v * w]);
    }
    // Rank by the pivots of the equilibrated normal matrix.
    let mut n = [[0.0; 7]; 7];
    for row in x.as_chunks::<7>().0 {
        for j in 0..7 {
            for k in 0..7 {
                n[j][k] += row[j] * row[k];
            }
        }
    }
    let d: [f64; 7] = std::array::from_fn(|j| n[j][j].sqrt());
    for j in 0..7 {
        for k in 0..7 {
            n[j][k] /= d[j] * d[k];
        }
    }
    for j in 0..7 {
        if n[j][j].is_nan() || n[j][j] <= 1e-8 {
            return Err(Error::Value(
                "dti_wls: the gradient table does not determine the tensor: it needs at least 6 \
                 non-collinear directions"
                    .into(),
            ));
        }
        for i in j + 1..7 {
            let f = n[i][j] / n[j][j];
            for k in j..7 {
                n[i][k] -= f * n[j][k];
            }
        }
    }
    Ok(x)
}

pub fn run<S: crate::solvers::Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let g = i.coils.grid;
    let b = axis_values(s, &i, ("dti_wls", "b_values"), (2, 0.0))?;
    let dirs = i
        .real("directions")
        .ok_or_else(|| Error::Value("dti_wls: requires the array directions".into()))?;
    let top = (b.iter().flatten()).fold(0.0f64, |m, &v| m.max(v));
    let x = match (b, s.host(dirs.0)?) {
        (Some(b), Some(dirs)) => Some(design(&b, &dirs)?),
        _ => None,
    };
    let job = Linfit {
        e: g.frames,
        p: 7,
        h_w: g.plane(),
        rule: Rule::LogCoefficients,
        signal_weights: true,
        reweight: p.count("reweight")? as u32,
        eps_abs: 0.0,
        eps_rel: p.number("eps")?,
        floor: 0.0,
    };
    let x = s.table(7 * g.frames, x.as_deref())?;
    let mut planes = s.vector(job.planes() * g.plane())?;
    s.linfit(&job, &x, i.y.kspace()?, &mut planes)?;
    let mut tensor = s.vector(Tensor::PLANES * g.plane())?;
    // An attenuation below float32 rounding at the largest b is none.
    let job = Tensor {
        h_w: g.plane(),
        floor: (1e-6 / top.max(f64::MIN_POSITIVE)).powi(2),
    };
    s.tensor(&job, &planes, &mut tensor)?;
    s.unstack(g.plane(), &tensor, out)?;
    done(s, rec)
}
