//! Lane: field maps. A method maps one or two real or complex volumes to another with a spatial
//! operator: phase unwrapping, dipole inversion, background removal. An item is one plane
//! (`(h, w)`), or one volume where the row couples `slice` (`(d, h, w)`).
//!
//! The data is complex64, as every solver's. A method of a real field reads the real part and
//! refuses a nonzero imaginary one; unwrapping reads the argument. The region of interest is the
//! `mask` input.

use super::algo::{Algorithm, Takes};
use super::meta::*;
use super::methods::{Inputs, Record};
use super::space::{Coef, Coils, Grid, Lead, Norm, Op, Space, num};
use crate::core::error::{Error, Result};

mod b0_tikhonov;
mod cpu;
mod dipole;
mod kernels;
mod medi;
mod pc;
mod pdf;
mod qsm;
mod qsm_tv;
mod tv3;
mod unwrap;
mod vsharp;

/// `(d, h, w)`.
pub type Dims = [usize; 3];

/// Which element of the source a destination element `q` of one axis reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Remap {
    /// Even extension about the half sample: `q < n ? q : 2 n - 1 - q`.
    Mirror,
    /// The source shifted by `pad`, zeros around it.
    Pad(Dims),
    /// The window of the source that starts at `pad`.
    Crop(Dims),
}

/// An elementwise map `y = f(x)`.
#[derive(Clone, Copy)]
pub enum Pixel<'a, S: Space> {
    Real,
    Imag,
    /// `exp(i k Re x)`.
    Phasor(f64),
    /// `x` where the weights are 0, else 0: the complement of a region.
    Outside(&'a S::Weights, Lead, usize),
    /// 1 where `x` is exactly 0, else 0.
    Zero,
    /// The same value in every element, from each item's scalar.
    Set(Coef<'a, S::Scalars>),
}

/// The monomial `z^a y^b x^c` on coordinates `linspace(-1, 1, n)` of each axis.
pub type Exps = [u32; 3];

/// What this lane needs from a backend beyond [`Space`].
pub trait Ops: Space {
    /// `y[q] = x[p(q)]` for volumes of `from` and `to` in every item.
    fn remap(
        &self,
        mode: Remap,
        from: Dims,
        to: Dims,
        x: &Self::Vector,
        y: &mut Self::Vector,
    ) -> Result<()>;
    fn pixel(&self, op: Pixel<Self>, x: &Self::Vector, y: &mut Self::Vector) -> Result<()>
    where
        Self: Sized;
    /// The host threads that build filter values; None while measuring, when only sizes count.
    fn host_threads(&self) -> Option<usize>;
    /// `x = DFT x` over every volume, unnormalised.
    fn spectrum(&self, dims: Dims, x: &mut Self::Vector) -> Result<()>;
    /// `x = IDFT(w x)` over every volume, normalised: the second half of [`Ops::vfilter`].
    fn weigh_back(&self, dims: Dims, w: &Self::Weights, x: &mut Self::Vector) -> Result<()>;
    /// `x = IDFT(w DFT x)` over every volume, `w` in the DFT's order.
    fn vfilter(&self, dims: Dims, w: &Self::Weights, x: &mut Self::Vector) -> Result<()> {
        self.spectrum(dims, x)?;
        self.weigh_back(dims, w, x)
    }
    /// `arg z` wrapped to `[-pi, pi)`, an f64 held in each complex64 element of `phi`.
    fn wrapped_arg(&self, z: &Self::Vector, phi: &mut Self::Vector) -> Result<()>;
    /// `y = D^T d`, `d` the wrapped forward differences of [`Ops::wrapped_arg`]'s `phi`, zero past
    /// the last sample of an axis.
    fn wrapped_div(&self, dims: Dims, phi: &Self::Vector, y: &mut Self::Vector) -> Result<()>;
    /// The number of faces of the lattice with a residue whose lowest corner each voxel is.
    fn residues(&self, dims: Dims, phi: &Self::Vector, y: &mut Self::Vector) -> Result<()>;
    /// `y = Im(l conj(z / |z|))`: the Laplacian of the phase from that of the phasor.
    fn lap_phase(&self, z: &Self::Vector, l: &Self::Vector, y: &mut Self::Vector) -> Result<()>;
    /// `y = exp(i (arg z - Re theta))`.
    fn mismatch(&self, z: &Self::Vector, theta: &Self::Vector, y: &mut Self::Vector) -> Result<()>;
    /// `theta = arg z + 2 pi round((theta + atan2(im, re) - arg z) / 2 pi)`.
    fn congruent(
        &self,
        z: &Self::Vector,
        offset: (&Self::Scalars, &Self::Scalars),
        theta: &mut Self::Vector,
    ) -> Result<()>;
    /// `y = field.re left.re + i left.re`.
    fn pack(&self, field: &Self::Vector, left: &Self::Vector, y: &mut Self::Vector) -> Result<()>;
    /// One radius of V-SHARP: `conv` holds `smv(field m) + i smv(m)`, `m` the mask. Where the
    /// sphere lies inside it (`smv(m) > inside`), a voxel still in `left` takes
    /// `field - smv(field m) / smv(m)` and leaves. `local` holds the values in its real part and 1
    /// where set in its imaginary one.
    fn vsharp_step(
        &self,
        conv: &Self::Vector,
        field: &Self::Vector,
        left: &mut Self::Vector,
        local: &mut Self::Vector,
        inside: f64,
    ) -> Result<()>;
    /// `out = sum root^2 m_p m_q v` per item, `v` the real part of `x`, or 1 without it.
    fn moment(
        &self,
        dims: Dims,
        exps: (Exps, Exps),
        root: (&Self::Weights, Lead),
        x: Option<&Self::Vector>,
        out: &Self::Scalars,
    ) -> Result<()>;
    /// Every scalar's items, one after another, by a single read; None while measuring.
    fn gather(&self, scalars: &[&Self::Scalars]) -> Result<Option<Vec<f64>>>;
    /// One value per item into `out`; nothing while measuring.
    fn put(&self, values: &[f64], out: &Self::Scalars) -> Result<()>;
    /// `x += c m_p`.
    fn add_monomial(
        &self,
        dims: Dims,
        exps: Exps,
        c: Coef<Self::Scalars>,
        x: &mut Self::Vector,
    ) -> Result<()>;
}

const DIRECT: Algorithm = Algorithm {
    name: "direct",
    takes: Takes::Nothing,
};

/// What the rows of the lane share.
const FIELD: SolverMeta = SolverMeta {
    name: "",
    doc: "",
    citation: "",
    family: Family::Field,
    algorithm: DIRECT,
    operator: "none",
    regularisers: &[],
    tier: 2,
    input_domain: Domain::Image,
    solve_domain: Domain::Image,
    output_domain: Domain::Image,
    trajectory: Trajectory::Cartesian,
    sampling: Sampling::Any,
    accel_limit: "none",
    workflows: &[Workflow::Quantitative],
    task: Task::ParameterMapping,
    signal_model: None,
    voxelwise: false,
    coupled: &["slice"],
    map_sets: Axis::One,
    required: &[Input::Mask],
    optional: &[],
    arrays: &[],
    outputs: &[],
    quality: &[],
    linear: true,
    convergence: Convergence::Direct,
    exact_prox: true,
    draws: false,
    params: &[],
    refuse: nothing,
};

/// A float32 output volume.
const fn volume(name: &'static str, unit: &'static str) -> OutputSpec {
    OutputSpec {
        name,
        real: true,
        unit,
        dims: &[Dim::Coupled, Dim::Plane],
    }
}

/// The volumes of one call.
fn dims(g: Grid) -> Dims {
    [g.frames, g.h, g.w]
}

fn voxels(d: Dims) -> usize {
    d[0] * d[1] * d[2]
}

/// The data is `(..., [d,] 1, h, w)`: one value per voxel.
fn one_channel(name: &str, c: &Coils) -> Result<()> {
    if c.coils != 1 {
        return Err(Error::Value(format!(
            "{name}: takes one value per voxel, got {} coils; combine them first",
            c.coils
        )));
    }
    Ok(())
}

/// A single channel of coil data, so that [`Space::weigh`] applies a mask to a volume.
fn channel(g: Grid) -> Coils {
    Coils {
        grid: g,
        sets: 1,
        coils: 1,
        maps: Lead::ONE,
    }
}

/// `build(threads)`, or `n` zeros while measuring.
fn values<S: Ops, T: Clone + std::default::Default>(
    s: &S,
    n: usize,
    build: impl FnOnce(usize) -> Result<Vec<T>>,
) -> Result<Vec<T>> {
    match s.host_threads() {
        Some(threads) => build(threads),
        None => Ok(vec![T::default(); n]),
    }
}

/// Raises for the items whose `out` is not above 0 (a sync on CUDA, in setup).
fn refuse_zero<S: Space>(s: &S, name: &str, what: &str, out: &S::Scalars) -> Result<()> {
    match s
        .read(out)?
        .and_then(|v| v.iter().position(|v| v.is_nan() || *v <= 0.0))
    {
        Some(item) => Err(Error::Value(format!("{name}: item {item} has {what}"))),
        None => Ok(()),
    }
}

/// Refuses data with an imaginary part: the method reads a real field.
fn real_part_only<S: Ops>(s: &S, name: &str, i: &Inputs<S>) -> Result<()> {
    let peak = imaginary_peak(s, i)?;
    refuse_imaginary(name, s.read(&peak)?.as_deref())
}

/// The largest imaginary part of the data per item.
fn imaginary_peak<S: Ops>(s: &S, i: &Inputs<S>) -> Result<S::Scalars> {
    let mut x = s.vector(voxels(dims(i.coils.grid)))?;
    s.pixel(Pixel::Imag, i.y.kspace()?, &mut x)?;
    let peak = s.scalars(0.0)?;
    let plane = (i.coils.grid.h, i.coils.grid.w);
    s.measure(Norm::Peak, plane, (0, 0), &x, &peak)?;
    Ok(peak)
}

fn refuse_imaginary(name: &str, peak: Option<&[f64]>) -> Result<()> {
    if peak.is_some_and(|v| v.iter().any(|v| *v != 0.0)) {
        return Err(Error::Value(format!(
            "{name}: the data is a real field held as complex64; its imaginary part must be 0"
        )));
    }
    Ok(())
}

/// The real part of the one channel of the data, refusing an imaginary one.
fn real_data<S: Ops>(s: &S, name: &str, i: &Inputs<S>) -> Result<S::Vector> {
    one_channel(name, &i.coils)?;
    real_part_only(s, name, i)?;
    let mut x = s.vector(voxels(dims(i.coils.grid)))?;
    s.pixel(Pixel::Real, i.y.kspace()?, &mut x)?;
    Ok(x)
}

/// The real part of the data times the mask.
fn real_field<S: Ops>(s: &S, name: &str, i: &Inputs<S>) -> Result<S::Vector> {
    let mut x = real_data(s, name, i)?;
    s.weigh(&channel(i.coils.grid), (&i.mask.0, i.mask.1), &mut x)?;
    Ok(x)
}

/// The number of voxels per item where the real or imaginary part of `x` is not 0, from 0 and 1.
fn total<S: Ops>(s: &S, g: Grid, x: &S::Vector) -> Result<S::Scalars> {
    let out = s.scalars(0.0)?;
    s.measure(Norm::One, (g.h, g.w), (0, 0), x, &out)?;
    Ok(out)
}

/// The voxels per item outside the region; `like` gives the length.
fn outside_count<S: Ops>(
    s: &S,
    g: Grid,
    like: &S::Vector,
    root: (&S::Weights, Lead),
) -> Result<S::Scalars> {
    let n = voxels(dims(g));
    let (mut ones, mut outside) = (s.vector(n)?, s.vector(n)?);
    s.pixel(Pixel::Set(num(1.0)), like, &mut ones)?;
    s.pixel(
        Pixel::Outside(root.0, root.1, g.h * g.w),
        &ones,
        &mut outside,
    )?;
    total(s, g, &outside)
}

super::methods::methods! {
    qsm_tkd,
    qsm_l2,
    qsm_tv,
    medi,
    b0_tikhonov,
    unwrap_ls,
    unwrap_ls_3d,
    pc_unwrap,
    pdf,
    vsharp,
    pc_background,
    pc_background_3d,
}

use pc::{pc_background, pc_background_3d};
use qsm::{qsm_l2, qsm_tkd};
use unwrap::{pc_unwrap, unwrap_ls, unwrap_ls_3d};

#[cfg(test)]
mod tests;
