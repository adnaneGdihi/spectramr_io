//! The arithmetic every mask owner shares: Python's rounding and slicing, the ACS band rules of
//! each owner, the centred patch, the centred radius grid and the sample budget.
//!
//! The ACS rules are not unified on purpose: each owner places its band differently and every
//! published mask depends on its own rule ([`AcsRule`] names them; `native/README.md` lists them as
//! open owner decisions).

use super::super::core::error::{Error, Result};
use std::ops::Range;

/// Python's `round(x)` (half to even), as an integer count.
pub fn py_round(x: f64) -> i64 {
    x.round_ties_even() as i64
}

/// The elements `a[start:end]` of a length-`n` Python sequence selects.
pub fn py_slice(start: i64, end: i64, n: usize) -> Range<usize> {
    let n = n as i64;
    let at = |i: i64| (if i < 0 { i + n } else { i }).clamp(0, n) as usize;
    let (s, e) = (at(start), at(end));
    s..e.max(s)
}

/// How an owner sizes and places a centred band of `n` lines for a fraction `f`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AcsRule {
    /// `k = max(min, round(n f))`, start `(n - k) // 2` (uniform_cartesian, vd_1d, partial_fourier,
    /// `kspace_undersample` at `f = 0.08`).
    RoundFromEdge { min: i64 },
    /// `k = max(min, round(n f))`, start `n // 2 - k // 2` (`normalization.acs_band_rows`).
    RoundOnDc { min: i64 },
    /// `k = int(n f)`, start `(n - k) // 2` (MaskGenerator equispaced, gaussian, random).
    TruncFromEdge,
    /// `k = int(n f)` made even, start `(n - k) // 2` (MaskGenerator cartesian_lines).
    TruncEven,
    /// `k = int(n f)`, start `n // 2 - k // 2` (MaskGenerator variable_density, digital twin).
    TruncOnDc,
    /// `k = int(n f)`, `[max(0, n//2 - k//2), min(n, n//2 + k//2))` (PhysicsInformedMasking).
    TruncSymmetric,
    /// `k = min(max(1, int(n f)), max(1, cap))`, start `n // 2 - k // 2` (`cartesian_undersamp`,
    /// `vd_cartesian`, `cs_recon_artifacts`: `cap = round(n / R)`).
    TruncCappedOnDc { cap: i64 },
}

/// The band `rule` places on `n` lines for fraction `f`, after Python's slice semantics.
pub fn acs_lines(n: usize, f: f64, rule: AcsRule) -> Range<usize> {
    let ni = n as i64;
    let trunc = (n as f64 * f) as i64;
    let (start, k) = match rule {
        AcsRule::RoundFromEdge { min } => {
            let k = min.max(py_round(n as f64 * f));
            ((ni - k).div_euclid(2), k)
        }
        AcsRule::RoundOnDc { min } => {
            let k = min.max(py_round(n as f64 * f));
            (ni / 2 - k.div_euclid(2), k)
        }
        AcsRule::TruncFromEdge => ((ni - trunc).div_euclid(2), trunc),
        AcsRule::TruncEven => {
            let k = trunc + (trunc % 2);
            ((ni - k).div_euclid(2), k)
        }
        AcsRule::TruncOnDc => (ni / 2 - trunc.div_euclid(2), trunc),
        AcsRule::TruncCappedOnDc { cap } => {
            let k = trunc.max(1).min(cap.max(1));
            (ni / 2 - k.div_euclid(2), k)
        }
        AcsRule::TruncSymmetric => {
            let (c, h) = (ni / 2, trunc.div_euclid(2));
            return (c - h).max(0) as usize..(c + h).min(ni).max(0) as usize;
        }
    };
    py_slice(start, start + k, n)
}

/// `(rows, cols)` of `normalization.acs_window`: the centred `m x m` window, `m = round(f w)`.
pub fn acs_window(h: usize, w: usize, f: f64) -> (Range<usize>, Range<usize>) {
    let m = py_round(w as f64 * f);
    let (r0, c0) = (
        h as i64 / 2 - m.div_euclid(2),
        w as i64 / 2 - m.div_euclid(2),
    );
    (
        py_slice(r0.max(0), r0 + m, h),
        py_slice(c0.max(0), c0 + m, w),
    )
}

/// `budget._apply_center_patch` on one `(h, w)` plane: the centred box of `fraction` of the
/// area (clamped to `[0, 0.5]`) plus the DC bin; returns the owner's count.
pub fn center_patch(mask: &mut [u8], h: usize, w: usize, fraction: f64) -> Result<usize> {
    plane(mask, h, w)?;
    let (cr, cc) = (h / 2, w / 2);
    // Python's max(0, min(f, 0.5)) turns NaN into 0.
    let fraction = if fraction.is_nan() {
        0.0
    } else {
        fraction.clamp(0.0, 0.5)
    };
    if fraction <= 0.0 {
        mask[cr * w + cc] = 1;
        return Ok(1);
    }
    let side = fraction.sqrt();
    let ch = (py_round(h as f64 * side).max(1) as usize).min(h);
    let cw = (py_round(w as f64 * side).max(1) as usize).min(w);
    let (sh, sw) = ((h - ch) / 2, (w - cw) / 2);
    let (eh, ew) = ((sh + ch).min(h), (sw + cw).min(w));
    for r in sh..eh {
        mask[r * w + sw..r * w + ew].fill(1);
    }
    let mut count = (eh - sh) * (ew - sw);
    if mask[cr * w + cc] == 0 {
        mask[cr * w + cc] = 1;
        count += 1;
    }
    Ok(count)
}

/// `sqrt(r^2 + c^2)` in float32 with `r = i - h // 2`, `c = j - w // 2`: the owners' radius grid.
pub fn radius_grid(h: usize, w: usize) -> Vec<f32> {
    let (hc, wc) = ((h / 2) as f32, (w / 2) as f32);
    let mut out = Vec::with_capacity(h * w);
    for i in 0..h {
        let r = i as f32 - hc;
        out.extend((0..w).map(|j| {
            let c = j as f32 - wc;
            (r * r + c * c).sqrt()
        }));
    }
    out
}

/// `max(1, round(total * fraction))`, capped at `total`: the accelerators' sample budget.
pub fn budget(total: usize, fraction: f64) -> usize {
    (py_round(total as f64 * fraction).max(1) as usize).min(total)
}

/// Refuses a mask buffer that is not one `(h, w)` plane.
pub fn plane(mask: &[u8], h: usize, w: usize) -> Result<()> {
    if h == 0 || w == 0 || h.checked_mul(w) != Some(mask.len()) {
        return Err(Error::Value(format!(
            "mask of {} bins for a {h}x{w} plane",
            mask.len()
        )));
    }
    Ok(())
}

/// The lines of `axis` (`true` for rows, the owners' `"y"`) and the bins per line.
pub fn lines_of(h: usize, w: usize, rows: bool) -> (usize, usize) {
    if rows { (h, w) } else { (w, h) }
}

/// Sets every bin of line `l` (a row when `rows`, else a column).
pub fn set_line(mask: &mut [u8], h: usize, w: usize, rows: bool, l: usize, v: u8) {
    if rows {
        mask[l * w..(l + 1) * w].fill(v);
    } else {
        (0..h).for_each(|r| mask[r * w + l] = v);
    }
}

/// `_expand_lines`: the `(h, w)` plane of the 0/1 `lines`, along rows (`rows`) or columns.
pub fn expand_lines(lines: &[u8], h: usize, w: usize, rows: bool) -> Vec<u8> {
    let mut m = vec![0u8; h * w];
    for (l, _) in lines.iter().enumerate().filter(|(_, v)| **v != 0) {
        set_line(&mut m, h, w, rows, l, 1);
    }
    m
}

/// Whether line `l` holds a sampled bin.
pub fn line_any(mask: &[u8], h: usize, w: usize, rows: bool, l: usize) -> bool {
    if rows {
        mask[l * w..(l + 1) * w].iter().any(|&v| v != 0)
    } else {
        (0..h).any(|r| mask[r * w + l] != 0)
    }
}
