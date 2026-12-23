//! `grappa_gfactor`: the noise amplification of GRAPPA at every pixel (Breuer 2009).
//!
//! On a lattice the interpolation of every class of missing points is one convolution, so in image
//! space the combined image is `x(r) = sum_c a_c(r) f_c(r)` of the zero-filled coil images `f_c`,
//! with `a(r) = p(r)^T (I + sum_classes sum_taps W e^(-2 pi i d r))`, `d` the tap's offset. For
//! k-space noise of coil covariance `Psi` on the share `F` of the plane the lattice covers,
//! `g = sqrt(F a Psi a^H / p Psi p^H / R)` with `R = 1 / F`, that is `F sqrt(a Psi a^H / p Psi p^H)`.

use super::super::algo::Algorithm;
use super::super::meta::*;
use super::super::params::Params;
use super::super::space::{Coils, num, per, status};
use super::calib::{Calib, Ops as Calibrate, Systems, upload};
use super::geometry::Geometry;
use super::grappa::{PARAMS, irregular, odd_windows};
use super::lattice::{Buffers, Unfit, geometries, kernels, lattice_of, watch};
use super::noise::REDUCTION;
use crate::core::error::{Error, Result};
use crate::kernels::linalg::C64;
use crate::kernels::linalg::chol::cholesky_herm;
use crate::solvers::methods::{Inputs, Record, Stat};
use std::sync::Arc;

/// Coils a kernel thread holds.
pub const MAX_COILS: usize = 128;

/// One mask's map.
pub struct Gmap<'a, I> {
    pub coils: usize,
    pub plane: (usize, usize),
    pub window: (usize, usize),
    /// One system per class of missing points, its targets all coils.
    pub sys: &'a Systems,
    pub ids: &'a super::calib::Uploaded<I>,
    /// The share of the plane on the lattice.
    pub fraction: f64,
    /// The items of the sensitivities: 1 or all.
    pub lead: usize,
}

/// What the method needs from a backend.
pub trait Ops: Calibrate {
    /// A `(C, C)` array on the host: a sync on CUDA, `None` while measuring.
    fn covariance(&self, v: &Self::Vector) -> Result<Option<Vec<C64>>>;
    /// Every item's `(C, C)` of `out`: `given`, or the identity.
    fn psi(&self, given: Option<&Self::Vector>, coils: usize, out: &mut Self::Vector)
    -> Result<()>;
    /// `out[item]`, `(h, w)`: the g-factor of `weights` with the coil combination
    /// `p = conj(sens)`, `sens` `(lead, C, h, w)`; NaN where `p Psi p^H` is not positive.
    #[allow(clippy::too_many_arguments)]
    fn gmap(
        &self,
        job: &Gmap<Self::Indices>,
        items: std::ops::Range<usize>,
        weights: &Self::Vector,
        sens: &Self::Vector,
        psi: &Self::Vector,
        out: &mut Self::Vector,
    ) -> Result<()>;
}

pub static META: SolverMeta = SolverMeta {
    name: "grappa_gfactor",
    doc: "The g-factor (Breuer) of the lattice kernels of this mask, for the coil combination \
          conj(maps) (without maps: conj of the low-resolution coil images of the calibration \
          block) and the noise covariance of the coils (identity if absent). It is neither an \
          upper nor a lower bound for the noise of grappa's image, which keeps the calibration \
          lines and fits other kernels beside them and at the edges: over 800 noise draws at \
          R = 2 and 3 the map was 0.26 to 1.36 times grappa's own g-factor, pixel by pixel. 0 \
          where the maps are zero.",
    citation: "Breuer et al., Magn Reson Med 62:739 (2009)",
    family: Family::Direct,
    algorithm: Algorithm::ADJOINT,
    operator: "grappa_interpolation",
    regularisers: &[],
    tier: 3,
    input_domain: Domain::Kspace,
    solve_domain: Domain::Image,
    output_domain: Domain::Image,
    trajectory: Trajectory::Cartesian,
    sampling: Sampling::LatticeWithCalibration,
    accel_limit: "a lattice with at most 128 coils",
    workflows: RECONSTRUCTED,
    task: Task::ParameterMapping,
    signal_model: None,
    voxelwise: false,
    blank_items: false,
    coupled: &[],
    map_sets: Axis::One,
    required: &[Input::Mask],
    optional: &[Input::Maps],
    arrays: &[ArraySpec::complex(
        "noise_covariance",
        2,
        "(C, C): the Hermitian positive-definite covariance of the coils' noise",
    )
    .optional()],
    outputs: &[OutputSpec {
        name: "g_factor",
        real: true,
        unit: "ratio",
        dims: &[Dim::Plane],
    }],
    quality: &[
        REDUCTION,
        QualityReq::new("off_lattice", Limit::AtMost(0.0), irregular).raises(),
    ],
    linear: false,
    convergence: Convergence::Direct,
    exact_prox: true,
    draws: false,
    params: &[PARAMS],
    refuse,
};

fn fail<T>(what: String) -> Result<T> {
    Err(Error::Value(format!("grappa_gfactor: {what}")))
}

/// The refusal of a mask without lattice kernels.
fn unfit<T>(why: Unfit, (wh, ww): (usize, usize)) -> Result<T> {
    fail(match why {
        Unfit::Block => "the fully sampled centre block is smaller than the window".into(),
        Unfit::Lattice => "the mask follows no lattice".into(),
        Unfit::Border => "the mask leaves lines of its lattice unacquired at a border (partial \
                          Fourier or an unacquired edge): the reconstruction there is not the \
                          lattice kernel's, so its g-factor does not describe the image"
            .into(),
        Unfit::Sources => format!(
            "a class of missing points has no sample in the {wh} x {ww} window; widen window_h \
             or window_w"
        ),
        Unfit::Ridge {
            equations,
            unknowns,
        } => format!("{equations} calibration windows for {unknowns} unknowns need lam > 0"),
    })
}

fn refuse(_: &crate::solvers::check::Shape, p: &Params) -> Result<()> {
    odd_windows("grappa_gfactor", p)
}

/// `Psi` in a vector, checked Hermitian positive definite.
fn covariance<S: Ops>(s: &S, i: &Inputs<S>, coils: usize) -> Result<S::Vector> {
    let mut psi = s.vector(coils * coils)?;
    let Some((given, dims)) = i.complex("noise_covariance") else {
        s.psi(None, coils, &mut psi)?;
        return Ok(psi);
    };
    if dims != [coils, coils] {
        return fail(format!(
            "noise_covariance must be ({coils}, {coils}), got {dims:?}"
        ));
    }
    if let Some(v) = s.covariance(given)? {
        let off = |a: usize, b: usize| (v[a * coils + b] - v[b * coils + a].conj()).norm();
        let size = v.iter().map(|z| z.norm()).fold(0.0, f64::max);
        let skew = (0..coils * coils).any(|k| off(k / coils, k % coils) > 1e-5 * size);
        if skew || cholesky_herm(&v, coils).is_err() {
            return fail("noise_covariance is not Hermitian positive definite".into());
        }
    }
    s.psi(Some(given), coils, &mut psi)?;
    Ok(psi)
}

/// The low-resolution coil images of each mask's block.
fn low_resolution<S: Ops>(
    s: &S,
    c: &Coils,
    geos: &[Arc<Geometry>],
    y: &S::Vector,
) -> Result<S::Vector> {
    let (h, w) = (c.grid.h, c.grid.w);
    let mut inside = vec![0.0f32; geos.len() * h * w];
    for (mask, g) in inside.chunks_mut(h * w).zip(geos) {
        for row in g.block.top..g.block.top + g.block.height {
            mask[row * w + g.block.left..][..g.block.width].fill(1.0);
        }
    }
    let inside = s.weights(&inside)?;
    let lead = crate::solvers::space::Lead {
        items: geos.len(),
        frames: 1,
    };
    let mut images = s.vector(c.data())?;
    let mut tmp = s.vector(c.data())?;
    s.copy(y, &mut images)?;
    s.weigh(c, (&inside, lead), &mut images)?;
    s.fft2c((h, w), true, &mut images, &mut tmp)?;
    Ok(images)
}

pub fn run<S: crate::solvers::Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let c = i.coils;
    let plane = (c.grid.h, c.grid.w);
    let (hw, items) = (c.grid.plane(), c.grid.items);
    if c.coils > MAX_COILS {
        return fail(format!("at most {MAX_COILS} coils, got {}", c.coils));
    }
    let lam = p.number("lam")?;
    let y = i.y.kspace()?;
    let masks = i.mask.1.items * i.mask.1.frames;
    let geos = geometries("grappa_gfactor", i.geometry, masks, plane, p)?;
    let mut fits = Vec::with_capacity(masks);
    for (g, mask) in geos.iter().zip(i.geometry.chunks(hw)) {
        let found = lattice_of(mask, plane, g).and_then(|l| {
            let (calib, sys) = if g.patterns.is_empty() {
                let calib = Calib {
                    coils: c.coils,
                    plane,
                    window: g.window,
                    block: g.block,
                };
                (calib, Systems::new(c.coils))
            } else {
                kernels(c.coils, plane, g, lam)?
            };
            Ok((calib, sys, l))
        });
        fits.push(found.or_else(|why| unfit(why, g.window))?);
    }
    let psi = covariance(s, &i, c.coils)?;
    let low;
    let (sens, lead) = match &i.maps {
        Some(maps) => (maps, c.maps.items),
        None => {
            low = low_resolution(s, &c, &geos, y)?;
            (&low, items)
        }
    };
    let calibs: Vec<Calib> = fits.iter().map(|f| f.0).collect();
    let syses: Vec<Systems> = fits.iter().map(|f| f.1.clone()).collect();
    let mut fit = Buffers::new(s, &calibs, &syses)?;
    let state = s.scalars(status::CONVERGED)?;
    for (m, (calib, sys, lattice)) in fits.iter().enumerate() {
        let range = if masks == 1 { 0..items } else { m..m + 1 };
        let ids = upload(s, sys)?;
        if sys.count() > 0 {
            fit.solve(s, calib, (sys, &ids), range.clone(), y, lam)?;
            watch(s, &fit.weights, &state)?;
        }
        let job = Gmap {
            coils: c.coils,
            plane,
            window: calib.window,
            sys,
            ids: &ids,
            fraction: lattice.fraction,
            lead,
        };
        s.gmap(&job, range, &fit.weights, sens, &psi, &mut out[0])?;
    }
    rec.put(s, Stat::Status, per(&state))?;
    rec.put(s, Stat::Iterations, num(0.0))
}
