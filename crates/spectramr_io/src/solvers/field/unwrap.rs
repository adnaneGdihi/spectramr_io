//! Least-squares phase unwrapping of `arg z`. `gradient`: `D^T D theta = D^T wrap(D arg z)` with
//! Neumann ends, solved by a cosine transform (the DFT of the even extension). `laplacian`:
//! Schofield and Zhu's `Lap theta = Im(conj(e) Lap e)`, `e = exp(i arg z)`, periodic, as gan_mri's
//! `qsm.laplacian_phase_unwrap`. Neither is `arg z + 2 pi k` unless `congruent` rounds it to it.

use super::kernels::{differences, inverse_differences};
use super::*;
use crate::sample::args::Ty;
use crate::solvers::params::{Default, Must, ParamSpec, Params};
use crate::solvers::space::per;
use crate::solvers::splitting::{self, Set};

const fn congruent(v: bool) -> ParamSpec {
    ParamSpec {
        name: "congruent",
        ty: Ty::Bool,
        default: Default::Bool(v),
        must: Must::Any,
        doc: "Return the wrapped phase plus the multiple of 2 pi nearest the smooth estimate.",
    }
}

const fn rhs(v: &'static str) -> ParamSpec {
    ParamSpec {
        name: "rhs",
        ty: Ty::Text,
        default: Default::Text(v),
        must: Must::OneOf(&["gradient", "laplacian"]),
        doc: "gradient: wrapped differences, Neumann ends. laplacian: the phasor's Laplacian, \
              periodic (gan_mri).",
    }
}

const RESIDUES: OutputSpec = OutputSpec {
    name: "residues",
    real: true,
    unit: "count",
    dims: &[],
};

/// `theta` for the phasors `z`, zero mean unless `congruent`.
fn unwrap<S: Ops + splitting::Ops>(
    s: &S,
    d: Dims,
    (z, phi): (&S::Vector, &S::Vector),
    (periodic, congruent): (bool, bool),
    root: (&S::Weights, Lead),
    grid: Grid,
    theta: &mut S::Vector,
) -> Result<()> {
    let n = voxels(d);
    let mut source = s.vector(n)?;
    if periodic {
        let mut unit = s.vector(n)?;
        s.mismatch(z, &source, &mut unit)?;
        let negated = |v: Vec<f32>| v.into_iter().map(|v| -v).collect();
        let lap: Vec<f32> = values(s, n, |t| Ok(negated(differences(d, t)?)))?;
        let inverse: Vec<f32> = values(s, n, |t| Ok(negated(inverse_differences(d, t)?)))?;
        let (lap, inverse) = (s.weights(&lap)?, s.weights(&inverse)?);
        s.copy(&unit, &mut source)?;
        s.vfilter(d, &lap, &mut source)?;
        s.lap_phase(&unit, &source, theta)?;
        s.vfilter(d, &inverse, theta)?;
    } else {
        s.wrapped_div(d, phi, &mut source)?;
        let even = d.map(|n| if n > 1 { 2 * n } else { 1 });
        let inverse = values(s, voxels(even), |t| inverse_differences(even, t))?;
        let inverse = s.weights(&inverse)?;
        let mut extended = s.vector(voxels(even))?;
        s.remap(Remap::Mirror, d, even, &source, &mut extended)?;
        s.vfilter(even, &inverse, &mut extended)?;
        s.remap(Remap::Crop([0; 3]), even, d, &extended, theta)?;
    }
    s.project(Set::Real, None, theta)?;
    if congruent {
        // The estimate has no mean of its own: the circular mean of the mismatch supplies it.
        let mut off = s.vector(n)?;
        s.mismatch(z, theta, &mut off)?;
        s.weigh(&channel(grid), root, &mut off)?;
        // The source is free here: it holds ones, then the imaginary parts.
        s.pixel(Pixel::Set(num(1.0)), z, &mut source)?;
        let (re, im) = (s.scalars(0.0)?, s.scalars(0.0)?);
        s.dot(&source, &off, &re)?;
        s.pixel(Pixel::Imag, &off, &mut source)?;
        s.pixel(Pixel::Set(num(1.0)), z, &mut off)?;
        s.dot(&off, &source, &im)?;
        s.congruent(z, (&re, &im), theta)?;
    }
    s.weigh(&channel(grid), root, theta)
}

/// The number of residues per item inside the mask, into `out` (one element per item).
fn count<S: Ops>(
    s: &S,
    d: Dims,
    (z, phi): (&S::Vector, &S::Vector),
    root: (&S::Weights, Lead),
    grid: Grid,
    out: &mut S::Vector,
) -> Result<()> {
    let mut r = s.vector(voxels(d))?;
    s.residues(d, phi, &mut r)?;
    s.weigh(&channel(grid), root, &mut r)?;
    let total = s.scalars(0.0)?;
    s.measure(Norm::One, (d[1], d[2]), (0, 0), &r, &total)?;
    s.pixel(Pixel::Set(per(&total)), z, out)
}

/// The solve reads every voxel, so data zeroed outside a mask would corrupt the inside of it.
fn refuse_masked<S: Ops>(s: &S, name: &str, i: &Inputs<S>) -> Result<()> {
    let n = voxels(dims(i.coils.grid));
    let mut zero = s.vector(n)?;
    s.pixel(Pixel::Zero, i.y.kspace()?, &mut zero)?;
    let zeros = total(s, i.coils.grid, &zero)?;
    // Positive unless some but not all of an item is 0; an item all 0 has no signal.
    let ok = s.scalars(0.0)?;
    s.map(Op::Sub, num(n as f64), per(&zeros), &ok)?;
    s.map(Op::Mul, per(&zeros), per(&ok), &ok)?;
    s.map(Op::IsZero, per(&ok), num(0.0), &ok)?;
    let what = "voxels that are exactly 0: the unwrapping reads every voxel and the mask only crops, so pass data that was not masked; crop zero padding off first";
    refuse_zero(s, name, what, &ok)
}

fn phase<S: Ops + splitting::Ops>(
    s: &S,
    name: &str,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    one_channel(name, &i.coils)?;
    let d = dims(i.coils.grid);
    refuse_masked(s, name, &i)?;
    let root = (&i.mask.0, i.mask.1);
    let options = (p.text("rhs")? == "laplacian", p.flag("congruent")?);
    let (theta, residues) = out.split_at_mut(1);
    let z = i.y.kspace()?;
    let mut phi = s.vector(voxels(d))?;
    s.wrapped_arg(z, &mut phi)?;
    unwrap(s, d, (z, &phi), options, root, i.coils.grid, &mut theta[0])?;
    count(s, d, (z, &phi), root, i.coils.grid, &mut residues[0])?;
    done(s, rec)
}

const UNWRAP: SolverMeta = SolverMeta {
    required: &[],
    optional: &[Input::Mask],
    workflows: &[Workflow::Quantitative, Workflow::Flow],
    outputs: &[volume("phase", "rad"), RESIDUES],
    linear: false,
    params: &[&[rhs("gradient"), congruent(false)]],
    ..FIELD
};

const UNWRAP_DOC: &str = "Least-squares unwrapping of arg(data): a smooth estimate with zero mean, \
     or with congruent=true the wrapped phase plus multiples of 2 pi; times the mask. residues \
     counts the lattice faces inside the mask whose wrapped differences do not close, 0 when the \
     data there has a consistent unwrapping. The solve reads the whole volume, so noise outside the \
     mask corrupts the result inside it.";

pub mod unwrap_ls {
    use super::*;

    pub static META: SolverMeta = SolverMeta {
        name: "unwrap_ls",
        doc: UNWRAP_DOC,
        citation: "Ghiglia and Romero, J Opt Soc Am A 11:107 (1994); Schofield and Zhu, Opt Lett \
                   28:1194 (2003)",
        coupled: &[],
        outputs: &[
            OutputSpec {
                name: "phase",
                real: true,
                unit: "rad",
                dims: &[Dim::Plane],
            },
            RESIDUES,
        ],
        ..UNWRAP
    };

    pub fn run<S: crate::solvers::Backend>(
        s: &S,
        i: Inputs<S>,
        p: &Params,
        out: &mut [S::Vector],
        rec: &Record<S>,
    ) -> Result<()> {
        super::phase(s, "unwrap_ls", i, p, out, rec)
    }
}

pub mod unwrap_ls_3d {
    use super::*;

    pub static META: SolverMeta = SolverMeta {
        name: "unwrap_ls_3d",
        doc: UNWRAP_DOC,
        citation: "Ghiglia and Romero, J Opt Soc Am A 11:107 (1994); Schofield and Zhu, Opt Lett \
                   28:1194 (2003)",
        ..UNWRAP
    };

    pub fn run<S: crate::solvers::Backend>(
        s: &S,
        i: Inputs<S>,
        p: &Params,
        out: &mut [S::Vector],
        rec: &Record<S>,
    ) -> Result<()> {
        super::phase(s, "unwrap_ls_3d", i, p, out, rec)
    }
}

pub mod pc_unwrap {
    use super::*;

    pub static META: SolverMeta = SolverMeta {
        name: "pc_unwrap",
        doc: "Velocity unwrapping by the phase Laplacian over (cardiac phase, rows, columns), \
              periodic: phi = pi v / venc, unwrapped, and back. With congruent (the default) each \
              voxel moves by a multiple of 2 venc.",
        citation: "Loecher et al., J Magn Reson Imaging 43:833 (2016)",
        coupled: &["cardiac_phase"],
        workflows: &[Workflow::Flow],
        signal_model: Some("phase_contrast"),
        required: &[],
        optional: &[Input::Mask],
        outputs: &[volume("velocity", "as_venc"), RESIDUES],
        linear: false,
        params: &[&[
            ParamSpec {
                name: "venc",
                ty: Ty::Number,
                default: Default::Required,
                must: Must::Above(0.0),
                doc: "The encoding velocity, in the unit of the data.",
            },
            rhs("laplacian"),
            congruent(true),
        ]],
        ..FIELD
    };

    pub fn run<S: crate::solvers::Backend>(
        s: &S,
        i: Inputs<S>,
        p: &Params,
        out: &mut [S::Vector],
        rec: &Record<S>,
    ) -> Result<()> {
        // A still item is a velocity field like another, so only the imaginary part is refused.
        one_channel("pc_unwrap", &i.coils)?;
        let d = dims(i.coils.grid);
        let n = voxels(d);
        real_part_only(s, "pc_unwrap", &i)?;
        let venc = p.number("venc")?;
        let mut z = s.vector(n)?;
        s.pixel(
            Pixel::Phasor(std::f64::consts::PI / venc),
            i.y.kspace()?,
            &mut z,
        )?;
        let options = (p.text("rhs")? == "laplacian", p.flag("congruent")?);
        let root = (&i.mask.0, i.mask.1);
        let (v, residues) = out.split_at_mut(1);
        let mut phi = s.vector(n)?;
        s.wrapped_arg(&z, &mut phi)?;
        unwrap(s, d, (&z, &phi), options, root, i.coils.grid, &mut v[0])?;
        s.scale(num(venc / std::f64::consts::PI), &mut v[0])?;
        count(s, d, (&z, &phi), root, i.coils.grid, &mut residues[0])?;
        done(s, rec)
    }
}
