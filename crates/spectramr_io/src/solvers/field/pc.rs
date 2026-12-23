//! `pc_background`: the smooth phase offset of phase-contrast maps, fitted on static tissue by a
//! polynomial and subtracted everywhere (Walker 1993), as gan_mri's `fit_background_phase`: the
//! same basis on `[-1, 1]` and ridge, the normal equations solved per item by Cholesky on the host.

use super::*;
use crate::sample::args::Ty;
use crate::solvers::check::Shape;
use crate::solvers::params::{Default, Must, ParamSpec, Params};
use crate::solvers::space::per;

/// Relative to the mean diagonal of the normal equations.
const RIDGE: f64 = 1e-12;
/// The least a pivot may be of its diagonal for the mask to determine the term.
const PIVOT: f64 = 1e-8;
const ORDER: &[ParamSpec] = &[ParamSpec {
    name: "order",
    ty: Ty::Int,
    default: Default::Int(1),
    must: Must::AtLeast(0.0),
    doc: "The total degree of the polynomial, at most 3.",
}];

fn refuse(_: &Shape, p: &Params) -> Result<()> {
    match p.count("order")? {
        0..=3 => Ok(()),
        o => Err(Error::Value(format!(
            "pc_background: order must be 0 to 3, got {o}"
        ))),
    }
}

/// The monomials of total degree at most `order` in the last `rank` of `(z, y, x)`, in the order
/// of gan_mri's `itertools.product`.
pub fn basis(rank: usize, order: u32) -> Vec<Exps> {
    let top = |used: bool| if used { order } else { 0 };
    let mut out = Vec::new();
    for z in 0..=top(rank == 3) {
        for y in 0..=order {
            for x in 0..=order {
                if z + y + x <= order {
                    out.push([z, y, x]);
                }
            }
        }
    }
    out
}

/// Solves `g x = c` for the symmetric positive definite `g`, lower rows `g[i][..=i]`, in place in
/// `c`. Returns the smallest pivot relative to its diagonal; a NaN pivot stays the smallest.
fn cholesky(g: &mut [Vec<f64>], c: &mut [f64]) -> f64 {
    let n = c.len();
    let mut smallest = 1.0f64;
    for j in 0..n {
        let diagonal = g[j][j];
        for k in 0..j {
            g[j][j] -= g[j][k] * g[j][k];
        }
        let ratio = g[j][j] / diagonal;
        if ratio.is_nan() || ratio < smallest {
            smallest = ratio;
        }
        g[j][j] = g[j][j].sqrt();
        for i in j + 1..n {
            for k in 0..j {
                g[i][j] -= g[i][k] * g[j][k];
            }
            g[i][j] /= g[j][j];
        }
    }
    for i in 0..n {
        for k in 0..i {
            c[i] -= g[i][k] * c[k];
        }
        c[i] /= g[i][i];
    }
    for i in (0..n).rev() {
        for k in i + 1..n {
            c[i] -= g[k][i] * c[k];
        }
        c[i] /= g[i][i];
    }
    smallest
}

/// The normal equations on the host, ridged and solved per item, the coefficients back into `c`.
/// The read waits for the device; while measuring there is nothing to read.
fn solve<S: Ops>(s: &S, name: &str, g: &[Vec<S::Scalars>], c: &[S::Scalars]) -> Result<()> {
    let read = |v: &S::Scalars| s.read(v);
    let mut rows = Vec::with_capacity(g.len());
    for row in g {
        rows.push(row.iter().map(read).collect::<Result<Option<Vec<_>>>>()?);
    }
    let rhs: Option<Vec<_>> = c.iter().map(read).collect::<Result<Option<_>>>()?;
    let (Some(rows), Some(rhs)) = (rows.into_iter().collect::<Option<Vec<_>>>(), rhs) else {
        return Ok(());
    };
    let n = c.len();
    let mut x = vec![vec![0.0; s.items()]; n];
    for item in 0..s.items() {
        let mut g: Vec<Vec<f64>> = (rows.iter())
            .map(|row| row.iter().map(|v| v[item]).collect())
            .collect();
        let trace = (0..n).fold(0.0, |a, i| a + g[i][i]);
        let ridge = trace / n as f64 * RIDGE;
        g.iter_mut()
            .enumerate()
            .for_each(|(i, row)| row[i] += ridge);
        let mut v: Vec<f64> = rhs.iter().map(|r| r[item]).collect();
        let smallest = cholesky(&mut g, &mut v) - PIVOT;
        if smallest.is_nan() || smallest <= 0.0 {
            return Err(Error::Value(format!(
                "{name}: item {item} has a mask of static tissue that does not determine the \
                 polynomial; lower order"
            )));
        }
        x.iter_mut().zip(v).for_each(|(x, v)| x[item] = v);
    }
    c.iter().zip(&x).try_for_each(|(c, x)| s.put(x, c))
}

fn fit<S: Ops>(
    s: &S,
    name: &str,
    rank: usize,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    one_channel(name, &i.coils)?;
    real_part_only(s, name, &i)?;
    let d = dims(i.coils.grid);
    let n = voxels(d);
    let root = (&i.mask.0, i.mask.1);
    let terms = basis(rank, p.count("order")? as u32);
    let mut field = s.vector(n)?;
    s.pixel(Pixel::Real, i.y.kspace()?, &mut field)?;
    // The voxels of the mask: all of them less those outside.
    let missing = outside_count(s, i.coils.grid, i.y.kspace()?, root)?;
    let count = s.scalars(n as f64)?;
    s.map(Op::Sub, per(&count), per(&missing), &count)?;
    let need = (10 * terms.len()) as f64;
    if s.read(&count)?.is_some_and(|v| v.iter().any(|&v| v < need)) {
        return Err(Error::Value(format!(
            "{name}: needs at least {need} voxels of static tissue in the mask of every item"
        )));
    }
    let scalar = || s.scalars(0.0);
    let g: Vec<Vec<S::Scalars>> = (0..terms.len())
        .map(|i| (0..=i).map(|_| scalar()).collect::<Result<_>>())
        .collect::<Result<_>>()?;
    let c: Vec<S::Scalars> = terms.iter().map(|_| scalar()).collect::<Result<_>>()?;
    for (i, &row) in terms.iter().enumerate() {
        for (j, &col) in terms.iter().take(i + 1).enumerate() {
            s.moment(d, (row, col), root, None, &g[i][j])?;
        }
        s.moment(d, (row, [0; 3]), root, Some(&field), &c[i])?;
    }
    solve(s, name, &g, &c)?;
    let [corrected, background] = out else {
        return Err(Error::Runtime(format!("{name}: two outputs")));
    };
    s.zero(background)?;
    for (&e, v) in terms.iter().zip(&c) {
        s.add_monomial(d, e, per(v), background)?;
    }
    s.copy(&field, corrected)?;
    s.axpby(num(-1.0), background, num(1.0), corrected)?;
    done(s, rec)
}

const PC: SolverMeta = SolverMeta {
    doc: "Subtracts the polynomial fitted to the data on the mask (static tissue) from all of it; \
          weights weigh the fit. The difference is not wrapped again.",
    citation: "Walker et al., J Magn Reson Imaging 3:521 (1993)",
    workflows: &[Workflow::Flow],
    signal_model: Some("phase_contrast"),
    optional: &[Input::Weights],
    params: &[ORDER],
    refuse,
    ..FIELD
};

const fn plane(name: &'static str) -> OutputSpec {
    OutputSpec {
        name,
        real: true,
        unit: "as_input",
        dims: &[Dim::Plane],
    }
}

pub mod pc_background {
    use super::*;

    pub static META: SolverMeta = SolverMeta {
        name: "pc_background",
        coupled: &[],
        outputs: &[plane("corrected"), plane("background")],
        ..PC
    };

    pub fn run<S: crate::solvers::Backend>(
        s: &S,
        i: Inputs<S>,
        p: &Params,
        out: &mut [S::Vector],
        rec: &Record<S>,
    ) -> Result<()> {
        super::fit(s, "pc_background", 2, i, p, out, rec)
    }
}

pub mod pc_background_3d {
    use super::*;

    pub static META: SolverMeta = SolverMeta {
        name: "pc_background_3d",
        outputs: &[
            volume("corrected", "as_input"),
            volume("background", "as_input"),
        ],
        ..PC
    };

    pub fn run<S: crate::solvers::Backend>(
        s: &S,
        i: Inputs<S>,
        p: &Params,
        out: &mut [S::Vector],
        rec: &Record<S>,
    ) -> Result<()> {
        super::fit(s, "pc_background_3d", 3, i, p, out, rec)
    }
}
