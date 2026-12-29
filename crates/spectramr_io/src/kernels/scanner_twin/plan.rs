//! The host-side reading of a timeline: the checks that make a file a Cartesian spin echo on the
//! object's grid, and the per-repetition and per-line tables both backends use.

use crate::core::error::{Error, Result, positive};
use crate::pulseq::Timeline;

/// The object grid and the acquisition it must match.
#[derive(Clone, Copy, Debug)]
pub struct Geometry {
    /// `(ny os, nx os)`.
    pub cells: (usize, usize),
    /// `(fy, fx)`.
    pub fov_mm: (f64, f64),
    pub slice_mm: f64,
    pub field_t: f64,
    pub adc_known: bool,
    pub snr0: f64,
    /// The field at which coil and body noise are equal, T; 0 for body noise alone.
    pub noise_crossover_t: f64,
    /// The `FOV` definition `(x, y)` in metres, checked against `fov_mm` when the file states it.
    pub defined_fov_m: Option<(f64, f64)>,
}

impl Geometry {
    pub fn cells(&self) -> usize {
        self.cells.0 * self.cells.1
    }
}

#[derive(Debug)]
pub struct Plan {
    pub g: Geometry,
    /// Acquired matrix `(ny, nx)` and object cells per pixel.
    pub matrix: (usize, usize),
    pub os: usize,
    /// `[excitation deg, refocusing deg, TE/2 s, TR s]` per repetition.
    pub reps: Vec<[f64; 4]>,
    /// `[repetition, b s/mm^2]` per acquired line, in play order.
    pub lines: Vec<[f64; 2]>,
    /// `xx, yy, zz, 2 xy, 2 xz, 2 yz` of the b-tensor of each line, s/mm^2: its product with a
    /// diffusion tensor's `xx, yy, zz, xy, xz, yz` is the exponent of the decay.
    pub b_lines: Vec<[f64; 6]>,
    /// The phase-encode row of each line, and how often that row was already acquired.
    pub rows: Vec<i64>,
    pub passes: Vec<i64>,
    /// The line nearest ky = 0, whose signal the separable sum uses.
    pub reference: usize,
    pub te_s: f64,
    pub tr_s: f64,
    pub dwell_s: f64,
    pub b_tensor: [[f64; 3]; 3],
    pub noise_std: f64,
}

impl Plan {
    pub fn scale(&self) -> f64 {
        1.0 / ((self.os * self.os) as f64 * ((self.matrix.0 * self.matrix.1) as f64).sqrt())
    }

    /// Position of object cell `j` on an axis of `n` pixels and `fov`, in units of `fov`.
    pub fn position(&self, j: usize, n: usize) -> f64 {
        position(j, n, self.os)
    }
}

/// Position of object cell `j` on an axis of `n` pixels of `os` cells, in fields of view.
pub(crate) fn position(j: usize, n: usize, os: usize) -> f64 {
    ((j as f64 + 0.5) / os as f64 - (n / 2) as f64 - 0.5) / n as f64
}

/// SNR at `field` over that at 3 T: signal grows as `B^2`, body noise as `B`, coil noise as
/// `B^(1/4)`, with equal noise at `crossover`. So SNR goes as `B^(7/4)` below it and `B` above.
pub fn snr_gain(field: f64, crossover: f64) -> f64 {
    let snr = |b: f64| b / (1.0 + (crossover / b).powf(1.5)).sqrt();
    snr(field) / snr(3.0)
}

fn refuse(msg: impl Into<String>) -> Error {
    Error::Value(format!("scan: {}", msg.into()))
}

/// Smallest crusher or spoiler moment, cycles/m (3 cycles across 3 mm).
const MIN_CRUSH: f64 = 1000.0;

pub fn plan(t: &Timeline, g: Geometry) -> Result<Plan> {
    positive("snr0", g.snr0)?;
    if !(g.noise_crossover_t >= 0.0 && g.noise_crossover_t.is_finite()) {
        return Err(refuse("noise_crossover_t must be finite and not negative"));
    }
    positive("maps.slice_mm", g.slice_mm)?;
    positive("maps.field_t", g.field_t)?;
    positive("maps.fov_mm[0]", g.fov_mm.0)?;
    positive("maps.fov_mm[1]", g.fov_mm.1)?;
    let Some(first) = t.adcs.first() else {
        return Err(refuse("the sequence has no ADC"));
    };
    let nx = first.k.len();
    let (h, w) = g.cells;
    let os = w / nx.max(1);
    if nx < 2 || nx % 2 != 0 || os == 0 || w != nx * os || h % os != 0 || h / os % 2 != 0 {
        return Err(refuse(format!(
            "the object grid {h} x {w} does not match the played readout of {nx} samples (cells must be an even matrix times one oversampling)"
        )));
    }
    let ny = h / os;
    let (fy, fx) = (g.fov_mm.0 * 1e-3, g.fov_mm.1 * 1e-3);
    if let Some((dx, dy)) = g.defined_fov_m
        && ((dx - fx).abs() > 1e-6 || (dy - fy).abs() > 1e-6)
    {
        return Err(refuse(format!(
            "the object's field of view {:?} mm does not match the played one ({} x {} mm)",
            g.fov_mm,
            dy * 1e3,
            dx * 1e3
        )));
    }

    let first_imaging = first.excitation;
    let mut reps = Vec::with_capacity(t.excitations.len());
    for (i, e) in t.excitations.iter().enumerate() {
        let imaging_ok = if i < first_imaging {
            e.n_adc == 0
        } else {
            e.n_adc == 1
        };
        if e.n_refocus != 1 || e.n_other_rf != 0 || !imaging_ok {
            return Err(refuse(format!(
                "repetition {i} is not one excitation, one refocusing pulse and one ADC (dummies may only lead): {} refocusing, {} other RF, {} ADC",
                e.n_refocus, e.n_other_rf, e.n_adc
            )));
        }
        if e.crusher_m < MIN_CRUSH {
            return Err(refuse(format!(
                "repetition {i}: the crusher moment {:.0} cycles/m is below {MIN_CRUSH}",
                e.crusher_m
            )));
        }
        if e.n_adc == 1 && e.spoiler_m < MIN_CRUSH {
            return Err(refuse(format!(
                "repetition {i}: the spoiler moment {:.0} cycles/m is below {MIN_CRUSH}",
                e.spoiler_m
            )));
        }
        reps.push([e.flip_deg, e.refocus_deg, e.tau_s.unwrap_or(0.0), e.tr_s]);
    }

    let (te, dwell) = (first.te_s, first.dwell_s);
    let (mut lines, mut rows, mut passes) = (Vec::new(), Vec::new(), Vec::new());
    let mut b_lines = Vec::with_capacity(t.adcs.len());
    let mut seen = vec![0i64; ny];
    let mut reference = 0;
    for (l, a) in t.adcs.iter().enumerate() {
        if (a.te_s - te).abs() > 1e-9 {
            return Err(refuse(format!(
                "TE varies between lines ({} and {} s)",
                te, a.te_s
            )));
        }
        if a.k.len() != nx || (a.dwell_s - dwell).abs() > 1e-12 {
            return Err(refuse("the readouts differ in sample count or dwell"));
        }
        let m = (a.k[nx / 2][1] * fy).round();
        for (n, (k, ts)) in a.k.iter().zip(&a.t_s).enumerate() {
            let tau = (n as f64 - (nx / 2) as f64) * dwell;
            if (k[0] * fx - (n as f64 - (nx / 2) as f64)).abs() > 0.01
                || (k[1] * fy - m).abs() > 0.01
                || (k[2] * g.slice_mm * 1e-3).abs() > 0.01
                || (ts - te - tau).abs() > 1e-9
            {
                return Err(refuse(format!(
                    "line {l}, sample {n}: k = {k:?} cycles/m is not on the Cartesian grid of field of view {:?} mm with the echo at sample {}",
                    g.fov_mm,
                    nx / 2
                )));
            }
        }
        let row = m as i64 + (ny / 2) as i64;
        if !(0..ny as i64).contains(&row) {
            return Err(refuse(format!(
                "line {l}: ky index {m} is outside the matrix of {ny} rows"
            )));
        }
        lines.push([a.excitation as f64, a.b]);
        let b = &a.b_tensor;
        b_lines.push([
            b[0][0],
            b[1][1],
            b[2][2],
            b[0][1] + b[1][0],
            b[0][2] + b[2][0],
            b[1][2] + b[2][1],
        ]);
        rows.push(row);
        passes.push(seen[row as usize]);
        seen[row as usize] += 1;
        let off = |r: i64| (r - (ny / 2) as i64).abs();
        if off(row) < off(rows[reference]) {
            reference = l;
        }
    }
    let b_ref = lines[reference][1];
    if b_ref > 100.0 && !g.adc_known {
        return Err(refuse(format!(
            "b = {b_ref:.0} s/mm^2 needs an ADC map, and maps.adc_known is false"
        )));
    }
    let voxel = (g.fov_mm.0 / ny as f64) * (g.fov_mm.1 / nx as f64) * g.slice_mm;
    let t_acq = (ny * nx) as f64 * dwell;
    let noise_std =
        1.0 / (g.snr0 * snr_gain(g.field_t, g.noise_crossover_t) * voxel * t_acq.sqrt());
    Ok(Plan {
        g,
        matrix: (ny, nx),
        os,
        te_s: te,
        tr_s: reps[t.adcs[reference].excitation][3],
        dwell_s: dwell,
        b_tensor: t.adcs[reference].b_tensor,
        noise_std,
        reps,
        lines,
        b_lines,
        rows,
        passes,
        reference,
    })
}
