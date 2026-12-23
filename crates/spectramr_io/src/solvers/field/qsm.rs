//! Dipole inversion: truncated k-space division and the gradient-regularised closed form.

use super::dipole::Dipole;
use super::kernels::{differences, dipole};
use super::*;
use crate::sample::args::Ty;
use crate::solvers::check::Shape;
use crate::solvers::params::{Default, Must, ParamSpec, Params};
use crate::solvers::splitting::{self, Set};

const fn voxel(name: &'static str, doc: &'static str) -> ParamSpec {
    ParamSpec {
        name,
        ty: Ty::Number,
        default: Default::Required,
        must: Must::Above(0.0),
        doc,
    }
}

const fn direction(name: &'static str, v: f64) -> ParamSpec {
    ParamSpec {
        name,
        ty: Ty::Number,
        default: Default::Number(v),
        must: Must::Any,
        doc: "A component of the unit field direction on (slice, row, column); the default is the \
              slice axis.",
    }
}

pub const VOXEL: &[ParamSpec] = &[
    voxel("voxel_z", "Voxel size along the slice axis, mm."),
    voxel("voxel_y", "Voxel size along the rows, mm."),
    voxel("voxel_x", "Voxel size along the columns, mm."),
];

/// The field direction of the dipole methods.
pub const B0: &[ParamSpec] = &[
    direction("b0_z", 1.0),
    direction("b0_y", 0.0),
    direction("b0_x", 0.0),
];

fn b0(p: &Params) -> Result<[f64; 3]> {
    Ok([p.number("b0_z")?, p.number("b0_y")?, p.number("b0_x")?])
}

pub fn voxel_sizes(p: &Params) -> Result<[f64; 3]> {
    Ok([
        p.number("voxel_z")?,
        p.number("voxel_y")?,
        p.number("voxel_x")?,
    ])
}

/// The kernel of a call.
pub fn kernel<S: Ops>(s: &S, d: Dims, p: &Params) -> Result<Vec<f64>> {
    let (voxel, b) = (voxel_sizes(p)?, b0(p)?);
    values(s, voxels(d), |threads| dipole(d, voxel, b, threads))
}

/// A volume of at least two slices and a field direction of unit norm.
pub fn refuse(method: &str, s: &Shape, p: &Params) -> Result<()> {
    let b = b0(p)?;
    let norm = b.iter().map(|v| v * v).sum::<f64>().sqrt();
    if (norm - 1.0).abs() > 1e-3 {
        return Err(Error::Value(format!(
            "{method}: the field direction (b0_z, b0_y, b0_x) must have unit norm, got {b:?}"
        )));
    }
    if s.coils.grid.frames < 2 {
        return Err(Error::Value(format!(
            "{method}: needs a volume (..., D, H, W) with D >= 2"
        )));
    }
    Ok(())
}

const QSM: SolverMeta = SolverMeta {
    operator: "dipole",
    required: &[Input::Mask],
    outputs: &[volume("chi", "as_input")],
    signal_model: Some("dipole"),
    ..FIELD
};

/// `chi = M F^-1( F(M phi) f(D) )` for the real filter `f`.
fn invert<S: Ops + splitting::Ops>(
    s: &S,
    name: &str,
    i: &Inputs<S>,
    filter: &[f32],
    chi: &mut S::Vector,
) -> Result<S::Vector> {
    let field = real_field(s, name, i)?;
    let d = dims(i.coils.grid);
    let weights = s.weights(filter)?;
    s.copy(&field, chi)?;
    s.vfilter(d, &weights, chi)?;
    s.project(Set::Real, None, chi)?;
    s.weigh(&channel(i.coils.grid), (&i.mask.0, i.mask.1), chi)?;
    Ok(field)
}

/// The data residual `||M (D chi - M phi)|| / ||M phi||` and `1/2 ||.||^2`.
fn residual<S: Ops>(
    s: &S,
    i: &Inputs<S>,
    kernel: &[f64],
    (chi, field): (&S::Vector, &S::Vector),
    rec: &Record<S>,
) -> Result<()> {
    let mut a = Dipole::new(s, i.coils.grid, kernel, (&i.mask.0, i.mask.1), false)?;
    rec.objective(s, &mut a, (chi, field), None)
}

pub mod qsm_tkd {
    use super::*;

    pub static META: SolverMeta = SolverMeta {
        name: "qsm_tkd",
        doc: "Truncated k-space division of a local field by the dipole kernel D, inside the mask \
              before and after: chi = M F^-1( F(M phi) / D_t ). truncation=zero drops the \
              frequencies with |D| < threshold (gan_mri tkd_dipole_inversion); clip divides them by \
              sign(D) threshold (Shmueli 2009). D(0) = 0 either way. chi is in the unit of phi: \
              divide by gamma B0 beforehand for ppm.",
        citation: "Shmueli et al., Magn Reson Med 62:1510 (2009)",
        params: &[
            VOXEL,
            B0,
            &[
                ParamSpec {
                    name: "threshold",
                    ty: Ty::Number,
                    default: Default::Number(0.1),
                    must: Must::Above(0.0),
                    doc: "The smallest |D| divided by.",
                },
                ParamSpec {
                    name: "truncation",
                    ty: Ty::Text,
                    default: Default::Text("zero"),
                    must: Must::OneOf(&["zero", "clip"]),
                    doc: "What happens below the threshold.",
                },
            ],
        ],
        refuse: |s, p| super::refuse("qsm_tkd", s, p),
        ..QSM
    };

    pub fn run<S: crate::solvers::Backend>(
        s: &S,
        i: Inputs<S>,
        p: &Params,
        out: &mut [S::Vector],
        rec: &Record<S>,
    ) -> Result<()> {
        let k = super::kernel(s, dims(i.coils.grid), p)?;
        let t = p.number("threshold")?;
        let clip = p.text("truncation")? == "clip";
        let filter: Vec<f32> = k
            .iter()
            .map(|&d| {
                if d.abs() >= t {
                    (1.0 / d) as f32
                } else if clip && d != 0.0 {
                    (d.signum() / t) as f32
                } else {
                    0.0
                }
            })
            .collect();
        let field = invert(s, "qsm_tkd", &i, &filter, &mut out[0])?;
        residual(s, &i, &k, (&out[0], &field), rec)?;
        done(s, rec)
    }
}

pub mod qsm_l2 {
    use super::*;

    pub static META: SolverMeta = SolverMeta {
        name: "qsm_l2",
        doc: "Closed-form dipole inversion with a gradient penalty: chi = M F^-1( D F(M phi) / \
              (D^2 + beta |E|^2) ), E the periodic forward differences in index units, the zero \
              frequency 0. chi is in the unit of phi.",
        citation: "Bilgic et al., J Magn Reson Imaging 40:181 (2014)",
        params: &[
            VOXEL,
            B0,
            &[ParamSpec {
                name: "beta",
                ty: Ty::Number,
                default: Default::Required,
                must: Must::Above(0.0),
                doc: "The weight of the gradient penalty; try 0.001 to 0.1.",
            }],
        ],
        refuse: |s, p| super::refuse("qsm_l2", s, p),
        ..QSM
    };

    pub fn run<S: crate::solvers::Backend>(
        s: &S,
        i: Inputs<S>,
        p: &Params,
        out: &mut [S::Vector],
        rec: &Record<S>,
    ) -> Result<()> {
        let d = dims(i.coils.grid);
        let k = super::kernel(s, d, p)?;
        let beta = p.number("beta")?;
        let filter = values(s, voxels(d), |threads| {
            let weigh = |(&dk, e): (&f64, f32)| {
                let den = dk * dk + beta * f64::from(e);
                if den > 0.0 { (dk / den) as f32 } else { 0.0 }
            };
            Ok(k.iter().zip(differences(d, threads)?).map(weigh).collect())
        })?;
        invert(s, "qsm_l2", &i, &filter, &mut out[0])?;
        done(s, rec)
    }
}
