//! The equispaced phase-encode lattice both loader masks sample: every `R`-th line of the whole
//! axis from line 0 plus a fully sampled band ([`LinePlan::equispaced`]'s rule), kept inside the
//! lines an item acquired. `PhysicsInformedMasking` (`masks::loader`) and
//! `ComplementaryRepMasking` (`masks::rep_draw`) differ in the k-space they mask, not in this.

use super::super::core::error::{Error, Result};
use super::line_sets::LinePlan;
use std::ops::Range;

pub const NAME: &str = "equispaced";

/// Refuses an acceleration that is not a whole line step.
pub fn check_step(r: f64) -> Result<()> {
    if r >= 1.0 && r.is_finite() && r.fract() == 0.0 {
        return Ok(());
    }
    Err(Error::Value(format!(
        "sampling pattern 'equispaced' keeps every R-th line and needs an integer acceleration \
         (base_acceleration) >= 1, got {r}"
    )))
}

/// The `(n,)` 0/1 lines of the lattice around `band`, the whole axis taken as acquired.
pub fn lines(n: usize, band: Range<usize>, r: f64) -> Result<Vec<u8>> {
    check_step(r)?;
    let mut out = vec![0u8; n];
    LinePlan::lattice(n, band, r).lines_into(&[], &mut out)?;
    Ok(out)
}

/// Why an item's acquired lines cannot carry the lattice; the numbers are the device's status.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LineFault {
    NoLine = 1,
    Gap = 2,
    Band = 3,
    Empty = 4,
    Block = 5,
}

impl LineFault {
    pub const ALL: [(LineFault, &'static str); 5] = [
        (Self::NoLine, "no phase-encode line was acquired (all zero)"),
        (
            Self::Gap,
            "the acquired lines have a gap, so this k-space is already undersampled and \
             no pattern of whole lines can be drawn from it",
        ),
        (
            Self::Band,
            "the center_fraction block reaches outside the acquired lines, so it cannot be \
             fully sampled",
        ),
        (
            Self::Empty,
            "no 'equispaced' line falls inside the acquired lines, so nothing would be sampled \
             (lower the acceleration or raise center_fraction)",
        ),
        (
            Self::Block,
            "the partial-Fourier block does not hold the centre line and the whole \
             center_fraction block (raise the fraction or lower center_fraction)",
        ),
    ];

    pub fn text(self) -> &'static str {
        Self::ALL[self as usize - 1].1
    }
}

/// The contiguous range of the acquired lines `on`, which must hold the whole `band` and at least
/// one of `lines` ([`lines`]).
pub fn acquired_window(
    on: &[bool],
    band: &Range<usize>,
    lines: &[u8],
) -> std::result::Result<Range<usize>, LineFault> {
    let start = on.iter().position(|&v| v).ok_or(LineFault::NoLine)?;
    let end = on.iter().rposition(|&v| v).map_or(start, |l| l + 1);
    if on[start..end].iter().any(|&v| !v) {
        return Err(LineFault::Gap);
    }
    if !band.is_empty() && (band.start < start || band.end > end) {
        return Err(LineFault::Band);
    }
    if lines[start..end].iter().all(|&v| v == 0) {
        return Err(LineFault::Empty);
    }
    Ok(start..end)
}
