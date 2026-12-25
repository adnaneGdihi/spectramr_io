//! The `partial_fourier` pattern of the repetition masks: one run of a slice's acquired lines from
//! one edge of k-space past its centre, by `lines::partial_fourier_lines`. It draws nothing and
//! takes no regular undersampling on top, since a partial-Fourier solve needs one run of lines.

use super::super::core::error::{Error, Result};
use super::lattice::LineFault;
use super::lines::{Side, check_pf_fraction, partial_fourier_lines};
use super::rep::{Mode, acquired_lines, line_fault, no_second_draw};
use super::rules::{AcsRule, acs_lines};

pub const NAME: &str = "partial_fourier";

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Partial {
    /// The share of the acquired lines that is sampled, in `[0.5, 1)`.
    pub fraction: f64,
    pub side: Side,
}

impl Partial {
    pub fn new(fraction: f64, side: &str) -> Result<Self> {
        check_pf_fraction(fraction)?;
        if fraction == 1.0 {
            return Err(Error::Value(
                "partial_fourier: fraction 1 leaves no line out; give a fraction in [0.5, 1)"
                    .into(),
            ));
        }
        let side = Side::NAMES.parse(side)?;
        Ok(Partial { fraction, side })
    }

    /// Refuses the options of the stage the block cannot serve.
    pub fn check(mode: Mode, r: f64) -> Result<()> {
        if mode == Mode::Independent {
            return Err(no_second_draw(NAME));
        }
        if r != 1.0 {
            return Err(Error::Value(format!(
                "complementary_rep_masking: pattern '{NAME}' samples every line of its block, so \
                 it takes acceleration 1; its fraction sets how much is left out."
            )));
        }
        Ok(())
    }

    /// `M1` on `support`, which must be one run of lines that holds the centre.
    pub fn m1(&self, support: &[u8], center_fraction: f64) -> Result<Vec<u8>> {
        let (n, dc) = (support.len(), support.len() / 2);
        let band = acs_lines(n, center_fraction, AcsRule::RoundOnDc { min: 0 });
        let acquired = acquired_lines(support, &band, support)?;
        if !acquired.contains(&dc) {
            return Err(line_fault(LineFault::Block));
        }
        let block = partial_fourier_lines(acquired, dc, self.fraction, self.side);
        if !band.is_empty() && (band.start < block.start || band.end > block.end) {
            return Err(line_fault(LineFault::Block));
        }
        Ok((0..n).map(|l| u8::from(block.contains(&l))).collect())
    }
}

#[cfg(test)]
#[path = "tests_rep_partial.rs"]
mod tests;
