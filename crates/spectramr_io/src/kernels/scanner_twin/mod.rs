//! Scanner twin: a played spin-echo `.seq` through tissue maps. Hard pulses at the RF centres
//! with B1-scaled flip angles, ideal crushers, no transverse magnetisation left at the next
//! excitation. For line `l` with excitation `a` and refocusing `r`:
//!
//! ```text
//! S_l = PD |Mz_l sin a| sin^2(r/2) exp(-TE/T2) exp(-b_l ADC)      or exp(-B_l : D) with a tensor
//! s_c(l,t) = sum_r C_c S_l exp(-(t-TE)/T2) exp(-2 pi i f (t-TE)) exp(-2 pi i k(t).r)
//! ```
//!
//! `Mz` starts at 1, is tipped by `cos a`, relaxes over TE/2, is tipped by `cos r` and relaxes
//! over TR - TE/2. k-space is scaled by `1 / (os^2 sqrt(ny nx))`, so a noise-free scan of a
//! uniform unit object is 1 under the orthonormal centred `ifft2c` with unit-RSS coil maps.
//! Not modelled: slice profile, motion, T2*, eddy currents, gradient delay, concomitant fields,
//! magnetisation transfer, exchange, perfusion, flow, coil coupling.

mod coils;
mod kspace;
mod noise;
mod plan;
mod signal;

#[cfg(test)]
mod tests;

pub use coils::{coil_maps, seeded};
pub use noise::add_noise;
pub(crate) use plan::position;
pub use plan::{Geometry, Plan, plan, snr_gain};
pub use signal::signal;
pub(crate) use signal::{check, check_spread, dephased};

use crate::core::error::{Error, Result};
use num_complex::Complex;

type C32 = Complex<f32>;

/// Largest relative spread of `S_l` between lines at which `auto` uses the separable sum.
pub const SEPARABLE_SPREAD: f32 = 1e-4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    Auto,
    Direct,
    Separable,
}

impl Method {
    pub fn from_name(name: &str) -> Result<Self> {
        match name {
            "auto" => Ok(Method::Auto),
            "direct" => Ok(Method::Direct),
            "separable" => Ok(Method::Separable),
            other => Err(Error::Value(format!(
                "scan method must be 'auto', 'direct' or 'separable', got {other:?}"
            ))),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Method::Auto => "auto",
            Method::Direct => "direct",
            Method::Separable => "separable",
        }
    }

    /// The method that runs, given the measured spread.
    pub fn resolve(self, spread: f32) -> Method {
        match self {
            Method::Auto if spread < SEPARABLE_SPREAD => Method::Separable,
            Method::Auto => Method::Direct,
            m => m,
        }
    }
}

/// The object on the `(ny os, nx os)` grid: `(y, x)`, x the readout axis.
#[derive(Clone, Copy)]
pub struct Object<'a> {
    pub t1_ms: &'a [f32],
    pub t2_ms: &'a [f32],
    pub pd: &'a [f32],
    pub adc: &'a [f32],
    pub ppm: &'a [f32],
    pub b0_hz: &'a [f32],
    pub b1: &'a [f32],
    /// `(3, cell)`: the spread of the off-resonance across a voxel along x, y and z, Hz.
    pub spread: Option<&'a [f32]>,
    /// `(6, cell)`: `xx, yy, zz, xy, xz, yz` of a diffusion tensor in place of `adc`, mm^2/s.
    pub tensor: Option<&'a [f32]>,
}

#[derive(Debug)]
pub struct Signal {
    /// `(coil, line, nx)`.
    pub kspace: Vec<C32>,
    /// The method that ran.
    pub method: Method,
}

/// The noise-free k-space of `object` through coil maps on the object grid.
pub fn simulate(
    p: &Plan,
    object: &Object<'_>,
    coils: &[C32],
    method: Method,
    threads: usize,
) -> Result<Signal> {
    let cells = p.g.cells();
    for (name, a) in [
        ("t1_ms", object.t1_ms),
        ("t2_ms", object.t2_ms),
        ("pd", object.pd),
        ("adc", object.adc),
        ("ppm", object.ppm),
        ("b0_hz", object.b0_hz),
        ("b1_scale", object.b1),
    ] {
        if a.len() != cells {
            return Err(Error::Value(format!(
                "{name} must hold {cells} cells, got {}",
                a.len()
            )));
        }
    }
    check_spread(object.spread, cells)?;
    if let Some(d) = object.tensor
        && d.len() != 6 * cells
    {
        return Err(Error::Value(format!(
            "the diffusion tensor must hold 6 x {cells} values, got {}",
            d.len()
        )));
    }
    if coils.is_empty() || !coils.len().is_multiple_of(cells) {
        return Err(Error::Value(
            "coil maps must be (coil, ny os, nx os)".into(),
        ));
    }
    let (s, spread) = signal(p, object, threads)?;
    let method = method.resolve(spread);
    let kspace = kspace::kspace(p, object, coils, &s, method, threads)?;
    Ok(Signal { kspace, method })
}
