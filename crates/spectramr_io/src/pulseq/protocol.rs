//! The writer's protocol, its option checks and refusals.

use super::GAMMA_HZ_PER_T;
use super::design::{Limits, RASTER_US};
use crate::core::error::{Error, Result};

/// The pulses are written with one sample per us.
const MAX_RF_US: i64 = 100_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axis {
    X,
    Y,
    Z,
}

impl Axis {
    pub fn from_name(name: &str) -> Result<Self> {
        match name {
            "x" => Ok(Axis::X),
            "y" => Ok(Axis::Y),
            "z" => Ok(Axis::Z),
            other => Err(Error::Value(format!(
                "b_axis must be 'x', 'y' or 'z', got {other:?}"
            ))),
        }
    }
}

#[derive(Clone, Debug)]
pub struct SpinEchoProtocol {
    pub tr_ms: f64,
    pub te_ms: f64,
    /// `(ny, nx)`.
    pub matrix: (usize, usize),
    /// `(fy, fx)`.
    pub fov_mm: (f64, f64),
    pub slice_mm: f64,
    pub dwell_us: f64,
    /// Phase-encode rows in play order; row `ny/2` is ky = 0.
    pub lines: Vec<usize>,
    pub dummies: usize,
    /// s/mm^2.
    pub b_value: f64,
    pub b_axis: Axis,
    pub max_grad_mt_m: f64,
    pub max_slew_t_m_s: f64,
    /// Length of both pulses.
    pub pulse_ms: f64,
}

pub(super) fn refuse(msg: impl Into<String>) -> Error {
    Error::Value(format!("write_spin_echo: {}", msg.into()))
}

pub(super) fn whole(name: &str, v: f64, step: i64) -> Result<i64> {
    let r = (v / step as f64).round();
    if (v / step as f64 - r).abs() > 1e-6 || r <= 0.0 || r > 1e9 {
        return Err(refuse(format!(
            "{name} must be a positive multiple of {step} us, got {v} us"
        )));
    }
    Ok(r as i64 * step)
}

impl SpinEchoProtocol {
    pub(super) fn check(&self) -> Result<()> {
        let (ny, nx) = self.matrix;
        if ny < 2 || nx < 2 || ny % 2 != 0 || nx % 2 != 0 || ny > 4096 || nx > 4096 {
            return Err(refuse(format!(
                "matrix must be even and within 2..=4096, got {:?}",
                self.matrix
            )));
        }
        for (name, v) in [
            ("fov_mm[0]", self.fov_mm.0),
            ("fov_mm[1]", self.fov_mm.1),
            ("slice_mm", self.slice_mm),
            ("tr_ms", self.tr_ms),
            ("te_ms", self.te_ms),
            ("dwell_us", self.dwell_us),
            ("max_grad_mt_m", self.max_grad_mt_m),
            ("max_slew_t_m_s", self.max_slew_t_m_s),
            ("pulse_ms", self.pulse_ms),
        ] {
            crate::core::error::positive(name, v)?;
        }
        if !(self.b_value.is_finite() && self.b_value >= 0.0) {
            return Err(refuse(format!(
                "b_value must be >= 0, got {}",
                self.b_value
            )));
        }
        if self.lines.is_empty() {
            return Err(refuse("lines is empty"));
        }
        if let Some(l) = self.lines.iter().find(|&&l| l >= ny) {
            return Err(refuse(format!("line {l} is outside 0..{ny}")));
        }
        if self.dummies > 1024 {
            return Err(refuse("dummies must be at most 1024"));
        }
        Ok(())
    }

    /// The pulses in us, their centre on the raster.
    pub(super) fn rf_us(&self) -> Result<i64> {
        let us = whole("pulse_ms", self.pulse_ms * 1e3, 2 * RASTER_US)?;
        if us > MAX_RF_US {
            return Err(refuse(format!(
                "pulse_ms must be at most {}",
                MAX_RF_US / 1000
            )));
        }
        Ok(us)
    }

    pub(super) fn limits(&self) -> Limits {
        Limits {
            grad: self.max_grad_mt_m * 1e-3 * GAMMA_HZ_PER_T,
            slew: self.max_slew_t_m_s * GAMMA_HZ_PER_T,
        }
    }
}
