//! A block list rendered as a signed 1.5.0 text file.

use super::design::{Trap, sinc};
use super::md5::md5_hex;
use std::fmt::Write;

/// One block: its duration and at most one RF, three gradients and one ADC.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Block {
    pub dur: i64,
    /// `(flip in degrees, delay us, refocusing)`.
    pub rf: Option<(f64, i64, bool)>,
    pub grad: [Option<Trap>; 3],
    /// `(samples, dwell ns, delay us)`.
    pub adc: Option<(usize, i64, i64)>,
}

/// The 1-based id of `line` in `table`, appended when new.
fn id_of(table: &mut Vec<String>, line: String) -> usize {
    match table.iter().position(|l| *l == line) {
        Some(i) => i + 1,
        None => {
            table.push(line);
            table.len()
        }
    }
}

pub(super) fn render(
    blocks: &[Block],
    fov_mm: (f64, f64),
    slice_mm: f64,
    rf_us: i64,
) -> String {
    let (shape, integral) = sinc(rf_us);
    let (mut rf, mut trap, mut adc) = (Vec::new(), Vec::new(), Vec::new());
    let mut rows = String::new();
    let mut total = 0;
    for (i, b) in blocks.iter().enumerate() {
        total += b.dur;
        let r = b.rf.map_or(0, |(flip, delay, refocus)| {
            let amp = flip / 360.0 / integral;
            let use_ = if refocus { 'r' } else { 'e' };
            id_of(
                &mut rf,
                format!("{amp} 1 2 0 {} {delay} 0 0 0 0 {use_}", rf_us / 2),
            )
        });
        let g = b.grad.map(|g| {
            g.map_or(0, |t| {
                id_of(
                    &mut trap,
                    format!("{:.5e} {} {} {} 0", t.amp, t.rise, t.flat, t.rise),
                )
            })
        });
        let a = b.adc.map_or(0, |(n, dwell, delay)| {
            id_of(&mut adc, format!("{n} {dwell} {delay} 0 0 0 0 0"))
        });
        let dur = b.dur / super::design::RASTER_US;
        let _ = writeln!(rows, "{} {dur} {r} {} {} {} {a} 0", i + 1, g[0], g[1], g[2]);
    }
    let mut out = String::from("# Pulseq sequence file\n# Written by spectramr_io\n\n");
    out.push_str("[VERSION]\nmajor 1\nminor 5\nrevision 0\n\n[DEFINITIONS]\n");
    let _ = writeln!(
        out,
        "AdcRasterTime 1e-07\nBlockDurationRaster 1e-05\nFOV {} {} {}\nGradientRasterTime 1e-05\nName spin_echo\nRadiofrequencyRasterTime 1e-06\nTotalDuration {}\n",
        fov_mm.1 * 1e-3,
        fov_mm.0 * 1e-3,
        slice_mm * 1e-3,
        total as f64 * 1e-6
    );
    let _ = write!(out, "[BLOCKS]\n{rows}\n");
    for (name, table) in [("RF", &rf), ("TRAP", &trap), ("ADC", &adc)] {
        if table.is_empty() {
            continue;
        }
        let _ = writeln!(out, "[{name}]");
        for (i, l) in table.iter().enumerate() {
            let _ = writeln!(out, "{} {l}", i + 1);
        }
        out.push('\n');
    }
    out.push_str("[SHAPES]\n\n");
    let mag: Vec<f64> = shape.iter().map(|v| v.abs()).collect();
    let phase: Vec<f64> = shape
        .iter()
        .map(|&v| if v < 0.0 { 0.5 } else { 0.0 })
        .collect();
    for (id, s) in [mag, phase].iter().enumerate() {
        let _ = writeln!(out, "shape_id {}\nnum_samples {}", id + 1, s.len());
        for v in s {
            let _ = writeln!(out, "{v}");
        }
        out.push('\n');
    }
    let hash = md5_hex(out.as_bytes());
    let _ = write!(
        out,
        "\n[SIGNATURE]\n# md5 of the file above; the newline before [SIGNATURE] belongs to the signature\nType md5\nHash {hash}\n"
    );
    out
}
