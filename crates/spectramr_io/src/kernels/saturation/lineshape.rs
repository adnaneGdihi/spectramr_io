//! Absorption lineshapes of the bound pool. The RF saturation rate is `pi w1^2 g`, `g` in seconds
//! and of unit area over the angular frequency (Henkelman et al. 1993, doi:10.1002/mrm.1910290607).
//!
//! `g / T2` is a function `G` of `x = offset T2` alone. The super-Lorentzian (Morrison et al. 1995,
//! doi:10.1006/jmrb.1995.1111) is
//! `G(x) = int_0^1 sqrt(2/pi) / |3u^2-1| exp(-2 (2 pi x / (3u^2-1))^2) du`,
//! which diverges at the line centre. Within [`CUT_HZ`] of it the parabola in the offset takes over
//! that continues value and slope: a convention, not a measurement.

use crate::core::error::Result;
use crate::core::names::{List, Names};
use std::f64::consts::{LN_2, PI};
use std::sync::OnceLock;

/// Offset below which the super-Lorentzian is continued by a parabola, Hz.
pub const CUT_HZ: f64 = 1000.0;
/// Nodes of `ln G` over `ln x`, equally spaced from [`FIRST`] to [`LAST`].
pub const TABLE: usize = 4096;
const FIRST: f64 = 1e-4;
const LAST: f64 = 3.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lineshape {
    SuperLorentzian = 0,
    Gaussian = 1,
    Lorentzian = 2,
}

impl Lineshape {
    pub fn from_name(name: &str) -> Result<Self> {
        const NAMES: Names<Lineshape> = Names::pairs(
            &[
                ("super_lorentzian", Lineshape::SuperLorentzian),
                ("gaussian", Lineshape::Gaussian),
                ("lorentzian", Lineshape::Lorentzian),
            ],
            "unknown lineshape {name:?}; known: super_lorentzian, gaussian, lorentzian",
            List::Plain,
        );
        Ok(NAMES.parse(name)?)
    }

    /// `g` in seconds at `offset_hz` for a pool of `t2_s`.
    pub fn g(self, offset_hz: f64, t2_s: f64) -> f64 {
        let w = 2.0 * PI * offset_hz * t2_s;
        match self {
            Lineshape::Lorentzian => t2_s / PI / (1.0 + w * w),
            Lineshape::Gaussian => t2_s / (2.0 * PI).sqrt() * (-0.5 * w * w).exp(),
            Lineshape::SuperLorentzian => {
                let (x, cut) = (offset_hz.abs() * t2_s, CUT_HZ * t2_s);
                if x >= cut {
                    return t2_s * tabulated(x).0;
                }
                let (g, slope) = tabulated(cut);
                // a + b x^2 with the value and the slope at the cut; slope is x G'(x).
                t2_s * (g - 0.5 * slope * (1.0 - (x / cut) * (x / cut)))
            }
        }
    }
}

/// `(G(x), x G'(x))` between the nodes: linear in `ln G` over `ln x`, 0 beyond the last.
fn tabulated(x: f64) -> (f64, f64) {
    if x >= LAST {
        return (0.0, 0.0);
    }
    let step = (LAST / FIRST).ln() / (TABLE - 1) as f64;
    let at = ((x / FIRST).ln() / step).max(0.0);
    let i = (at as usize).min(TABLE - 2);
    let t = table();
    let rise = t[i + 1] - t[i];
    let g = (t[i] + (at - i as f64) * rise).exp();
    (g, g * rise / step)
}

/// `ln G` of the super-Lorentzian at the nodes.
pub fn table() -> &'static [f64] {
    static T: OnceLock<Vec<f64>> = OnceLock::new();
    T.get_or_init(|| {
        let step = (LAST / FIRST).ln() / (TABLE - 1) as f64;
        (0..TABLE)
            .map(|i| super_lorentzian(FIRST * (i as f64 * step).exp()).ln())
            .collect()
    })
}

/// Composite Simpson rule over `n` (even) intervals.
fn simpson(a: f64, b: f64, n: usize, f: impl Fn(f64) -> f64) -> f64 {
    let h = (b - a) / n as f64;
    let inner = (1..n).map(|i| f(a + i as f64 * h) * if i % 2 == 1 { 4.0 } else { 2.0 });
    h / 3.0 * (f(a) + f(b) + inner.sum::<f64>())
}

/// `G(x)`. Around the magic angle `v = 3u^2 - 1` spans decades, so there `ln |v|` is the variable.
fn super_lorentzian(x: f64) -> f64 {
    let c = 2.0 * (2.0 * PI * x) * (2.0 * PI * x);
    let e = |v: f64| (-c / (v * v)).exp();
    // The integrand is below 1e-300 where c / v^2 > 700.
    let least = (c / 700.0).sqrt();
    // The part from u = 0 to the angle where v = -1/2.
    let edge = -0.5f64;
    let flat = simpson(0.0, ((1.0 + edge) / 3.0).sqrt(), 128, |u| {
        let v = 3.0 * u * u - 1.0;
        e(v) / v.abs()
    });
    let side = |sign: f64, top: f64| {
        if least >= top.exp() {
            return 0.0;
        }
        simpson(least.ln(), top, 512, |w| {
            let v = w.exp();
            e(v) / (6.0 * ((1.0 + sign * v) / 3.0).sqrt())
        })
    };
    (2.0 / PI).sqrt() * (flat + side(-1.0, -LN_2) + side(1.0, LN_2))
}
