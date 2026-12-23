//! `grappa_gfactor`: the noise amplification of GRAPPA at every pixel (Breuer 2009).
//!
//! On a lattice the interpolation of every class of missing points is one convolution, so in image
//! space the combined image is `x(r) = sum_c a_c(r) f_c(r)` of the zero-filled coil images `f_c`,
//! with `a(r) = p(r)^T (I + sum_classes sum_taps W e^(-2 pi i d r))`, `d` the tap's offset. For
//! k-space noise of coil covariance `Psi` and acceleration `R`,
//! `g = sqrt(a Psi a^H / p Psi p^H) / R`.

use super::super::algo::Algorithm;
use super::super::meta::*;
use super::super::params::Params;
use super::super::space::Coils;
use super::calib::{Calib, Ops as Calibrate, Systems, upload};
use super::geometry::{Geometry, centre};
use super::grappa::{PARAMS, geometry_of, irregular, refuse};
use super::noise::{classes, systems};
use crate::core::error::{Error, Result};
use crate::kernels::linalg::C64;
use crate::kernels::linalg::chol::cholesky_herm;
use crate::solvers::methods::{Inputs, Record};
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
    /// The classes plus 1.
    pub acceleration: usize,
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
    doc: "The g-factor map of the GRAPPA kernels that `grappa` fits for this mask, for the coil \
          combination conj(maps) (without maps: conj of the low-resolution coil images of the \
          calibration block) and the noise covariance of the coils (identity if absent). It is the \
          amplification of the lattice; the calibration lines `grappa` also keeps lower the noise \
          of its image further.",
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
    quality: &[QualityReq::new("off_lattice", Limit::AtMost(0.0), irregular).raises()],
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
    let mut geos = Vec::with_capacity(masks);
    for mask in i.geometry.chunks(hw).take(masks) {
        centre("grappa_gfactor", mask, plane)?;
        let geo = geometry_of(mask, plane, p)?;
        let (window, block) = (geo.window, geo.block);
        if block.height < window.0 || block.width < window.1 {
            return fail(format!(
                "the fully sampled centre block is {} x {}, smaller than the window {} x {}",
                block.height, block.width, window.0, window.1
            ));
        }
        geos.push(geo);
    }
    let fits: Vec<(Calib, Systems)> = (geos.iter())
        .map(|g| {
            let calib = Calib {
                coils: c.coils,
                plane,
                window: g.window,
                block: g.block,
            };
            let found = if g.patterns.is_empty() {
                Vec::new()
            } else if let Some(found) = classes(g) {
                found
            } else {
                return fail("the mask follows no lattice".into());
            };
            let sys = systems(&calib, &found);
            if lam == 0.0 && calib.equations() < sys.largest() {
                return fail(format!(
                    "{} calibration windows for {} unknowns need lam > 0",
                    calib.equations(),
                    sys.largest()
                ));
            }
            Ok((calib, sys))
        })
        .collect::<Result<_>>()?;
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
    let most = |of: fn(&(Calib, Systems)) -> usize| fits.iter().map(of).max().unwrap_or(0);
    let mut gram = s.wide(most(|f| f.0.unknowns() * f.0.unknowns()))?;
    let mut scratch = s.solve_scratch(&syses)?;
    let mut windows = s.gram_scratch(&calibs)?;
    let mut weights = s.vector(most(|f| f.1.weights()))?;
    for (m, (calib, sys)) in fits.iter().enumerate() {
        let range = if masks == 1 { 0..items } else { m..m + 1 };
        let ids = upload(s, sys)?;
        if sys.count() > 0 {
            let u = calib.unknowns();
            s.calib_gram(calib, range.clone(), y, &mut windows, &mut gram)?;
            s.ridge_solve(
                (sys, &ids),
                (u, lam),
                range.clone(),
                &gram,
                &mut scratch,
                &mut weights,
            )?;
        }
        let job = Gmap {
            coils: c.coils,
            plane,
            window: calib.window,
            sys,
            ids: &ids,
            acceleration: sys.count() + 1,
            lead,
        };
        s.gmap(&job, range, &weights, sens, &psi, &mut out[0])?;
    }
    rec.done(s)
}
