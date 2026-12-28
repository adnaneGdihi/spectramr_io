//! Longitudinal magnetisation of tissue water under off-resonance saturation: the Bloch-McConnell
//! equations of water, up to [`MAX_SOLUTES`] exchanging solute pools (three components each) and
//! one bound pool (longitudinal, RF absorption by a [`Lineshape`]), piecewise constant in time. A
//! train of shaped pulses acts on the state (`series`, `action`); others are matrix exponentials
//! (`cell`, `matrix`).
//!
//! One cycle of an image is excitation, recovery, saturation train, spoiler, delay. The transverse
//! magnetisation is taken as spoiled before every train and before every excitation. The result
//! is the water magnetisation just before the excitation, over what the sequence engine
//! (`kernels/sequence`) has there for a single pool: 1 at the first excitation of a single shot
//! ([`Spec::steady`] false) or the Ernst steady state of the repetition. Scaling the proton density
//! by it makes the engine play the saturated scan.
//!
//! Units: ppm from the water line, positive downfield as the maps' `ppm`; microtesla; `gamma` is
//! the engine's `GAMMA_MHZ_T`. `t1_ms` and `t2_ms` are the observed values of the tissue: the water
//! pool's own R1 is the one that makes the slowest rate of the exchanging system `1 / t1_ms`.
//! Not modelled: a dipolar reservoir, exchange between solutes, saturation of the bound pool by the
//! excitation pulse.

mod action;
mod cell;
mod lineshape;
mod matrix;
mod series;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_action;
#[cfg(test)]
mod tests_lineshape;

pub use cell::Cell;
pub use lineshape::{CUT_HZ, Lineshape, TABLE};
pub use series::ORDERS;

use crate::core::error::{Error, Result, positive};
use crate::core::scoped_par;

/// MHz/T, as the sequence engine's.
pub use crate::kernels::GAMMA_MHZ_T as GAMMA;
/// Lines, not substances: the Overhauser pool alone has five.
pub const MAX_SOLUTES: usize = 8;
/// Rows of the pool maps before the solutes': bound ratio, bound rate (1/s), bound T2 (us) and the
/// centre of its line, ppm from water.
pub const BOUND_ROWS: usize = 4;

/// A pool of protons in exchange with water; its size and rate are maps.
#[derive(Clone, Copy, Debug)]
pub struct Solute {
    pub ppm: f64,
    pub t1_s: f64,
    pub t2_s: f64,
}

#[derive(Clone, Debug)]
pub struct Spec {
    pub field_t: f64,
    pub solutes: Vec<Solute>,
    pub bound_t1_s: f64,
    pub lineshape: Lineshape,
    /// One pulse as equal steps of `step_s`, relative amplitudes.
    pub pulse: Vec<f64>,
    pub step_s: f64,
    pub pulses: usize,
    pub gap_s: f64,
    /// From the end of the train to the excitation.
    pub delay_s: f64,
    pub tr_s: f64,
    pub flip_deg: f64,
    /// Every image in its own steady state; else the images follow each other from equilibrium.
    pub steady: bool,
    /// `[offset ppm, amplitude uT]`; amplitude 0 leaves the train out.
    pub images: Vec<[f64; 2]>,
    /// The row of `b0_hz` and `b1` that each image lies in; empty: all in the first. The state goes on
    /// from one image to the next, whose fields may differ.
    pub fields: Vec<usize>,
}

/// Maps of one length, `b0_hz` and `b1` of [`Spec::field_rows`] times it; `pools` is `(BOUND_ROWS + 2 solutes, cell)`: ratio and rate per solute.
/// Ratios are protons of the pool per proton of water, rates are pool to water.
pub struct Maps<'a> {
    pub t1_ms: &'a [f32],
    pub t2_ms: &'a [f32],
    pub pd: &'a [f32],
    pub ppm: &'a [f32],
    pub b0_hz: &'a [f32],
    pub b1: &'a [f32],
    pub pools: &'a [f32],
}

impl Spec {
    pub fn train_s(&self) -> f64 {
        let n = self.pulses as f64;
        n * self.step_s * self.pulse.len() as f64 + (n - 1.0) * self.gap_s
    }

    /// Whether the pulse of more than one step reads the same backwards.
    pub fn mirrored(&self) -> bool {
        self.pulse.len() > 1 && self.pulse.iter().eq(self.pulse.iter().rev())
    }

    /// Whether the train acts on states (`action`) rather than being one matrix. The first grows with
    /// the pulses and, in the steady state, with the cycles that `steady` runs; the matrix hardly does.
    pub fn acts(&self, most: usize) -> bool {
        let cycles = if self.steady { 4 } else { 1 };
        self.pulse.len() > 1 && self.pulses * cycles <= most
    }

    /// The row of `b0_hz` and `b1` of image `e`.
    pub fn field(&self, e: usize) -> usize {
        self.fields.get(e).copied().unwrap_or(0)
    }

    pub fn field_rows(&self) -> usize {
        self.fields.iter().max().map_or(1, |v| v + 1)
    }

    pub fn rows(&self) -> usize {
        BOUND_ROWS + 2 * self.solutes.len()
    }

    pub fn check(&self) -> Result<()> {
        let bad = |what: String| Err(Error::Value(format!("saturation: {what}")));
        for (n, v) in [
            ("field_t", self.field_t),
            ("bound_t1", self.bound_t1_s),
            ("pulse step", self.step_s),
            ("tr", self.tr_s),
        ] {
            positive(n, v)?;
        }
        if self.solutes.len() > MAX_SOLUTES {
            return bad(format!("at most {MAX_SOLUTES} solutes"));
        }
        let broken = |s: &Solute| {
            let ok = s.ppm.is_finite() && s.t1_s.is_finite() && s.t2_s.is_finite();
            !ok || s.t1_s <= 0.0 || s.t2_s <= 0.0
        };
        if self.solutes.iter().any(broken) {
            return bad("a solute needs a finite ppm and positive T1 and T2".into());
        }
        if self.pulse.is_empty() || self.pulses == 0 || self.images.is_empty() {
            return bad("needs a pulse, a pulse count and an image".into());
        }
        let images = self.images.len();
        if !self.fields.is_empty()
            && (self.fields.len() != images || self.fields.iter().any(|f| *f >= images))
        {
            return bad(format!(
                "fields must be a row below {images} for each of the {images} images"
            ));
        }
        if self.pulse.iter().any(|v| !v.is_finite())
            || self
                .images
                .iter()
                .any(|v| !v[0].is_finite() || !(v[1].is_finite() && v[1] >= 0.0))
        {
            return bad("offsets must be finite and amplitudes finite and not negative".into());
        }
        if [self.gap_s, self.delay_s]
            .iter()
            .any(|v| !(v.is_finite() && *v >= 0.0))
            || !(self.flip_deg.is_finite() && (0.0..=180.0).contains(&self.flip_deg))
        {
            return bad("gap and delay must not be negative, flip within 0 to 180".into());
        }
        if self.recovery_s() < 0.0 {
            return bad(format!(
                "the train of {:.1} ms and its delay do not fit in a TR of {:.1} ms",
                self.train_s() * 1e3,
                self.tr_s * 1e3
            ));
        }
        Ok(())
    }

    /// From the excitation to the next train.
    pub fn recovery_s(&self) -> f64 {
        let r = self.tr_s - self.train_s() - self.delay_s;
        if r.abs() < 1e-12 { 0.0 } else { r }
    }

    /// Everything the device kernel reads, as float64: 16 scalars, `[ppm, T1, T2]` per solute,
    /// `[offset, amplitude, row of the fields]` per image, the pulse, the lineshape table.
    pub fn flat(&self) -> Vec<f64> {
        let mut out = vec![
            self.solutes.len() as f64,
            self.images.len() as f64,
            self.pulse.len() as f64,
            self.lineshape as usize as f64,
            f64::from(u8::from(self.steady)),
            self.pulses as f64,
            self.field_t,
            self.bound_t1_s,
            self.step_s,
            self.gap_s,
            self.delay_s,
            self.recovery_s(),
            self.train_s(),
            self.tr_s,
            self.flip_deg,
            f64::from(u8::from(self.mirrored())),
        ];
        out.extend(self.solutes.iter().flat_map(|s| [s.ppm, s.t1_s, s.t2_s]));
        for (e, [offset, amplitude]) in self.images.iter().enumerate() {
            out.extend([*offset, *amplitude, self.field(e) as f64]);
        }
        out.extend(&self.pulse);
        out.extend(lineshape::table());
        out
    }
}

/// What a cell that cannot be simulated holds; the bits are the device kernel's flags.
pub fn refusal(flags: u32) -> Error {
    let what = match flags {
        f if f & 1 != 0 => {
            "a non-finite value, a negative pd, pool size or rate, or pd > 0 with t1_ms, t2_ms or \
             the T2 of a bound pool <= 0"
        }
        _ => {
            "an observed T1 that its pools do not allow: no positive R1 of the water pool gives it"
        }
    };
    Error::Value(format!("saturation: a cell holds {what}"))
}

/// `(image, cell)`; 1 where a cell is empty.
pub fn prepare(spec: &Spec, maps: &Maps<'_>, threads: usize) -> Result<Vec<f32>> {
    spec.check()?;
    let n = maps.pd.len();
    let (same, fields) = ([maps.t1_ms, maps.t2_ms, maps.ppm], [maps.b0_hz, maps.b1]);
    if same.iter().any(|m| m.len() != n)
        || fields.iter().any(|m| m.len() != n * spec.field_rows())
        || maps.pools.len() != n * spec.rows()
    {
        return Err(Error::Value(format!(
            "saturation: every map must hold {n} cells, the fields {} rows, the pools {} rows",
            spec.field_rows(),
            spec.rows()
        )));
    }
    // Measured: from there on the matrices, whose cost grows with the cube of the lines, are faster.
    let most = if spec.solutes.len() < 4 { 4 } else { 16 };
    let (e, acts) = (spec.images.len(), spec.acts(most));
    let mut by_cell = vec![1f32; n * e];
    scoped_par::try_for_each_run(&mut by_cell, e, threads, |first, run| {
        for (i, out) in run.chunks_mut(e).enumerate() {
            match Cell::new(spec, maps, first + i) {
                Ok(Some(mut cell)) => cell.run(spec, maps, first + i, acts, out),
                Ok(None) => {}
                Err(flags) => return Err(refusal(flags)),
            }
        }
        Ok(())
    })?;
    let mut out = vec![0f32; n * e];
    for (i, cell) in by_cell.chunks(e).enumerate() {
        for (k, v) in cell.iter().enumerate() {
            out[k * n + i] = *v;
        }
    }
    Ok(out)
}
