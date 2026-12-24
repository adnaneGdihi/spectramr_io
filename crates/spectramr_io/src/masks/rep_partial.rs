//! The `partial_fourier` pattern of the repetition masks: one run of a slice's acquired lines from
//! one edge of k-space past its centre, by `lines::partial_fourier_lines`. It draws nothing and
//! takes no regular undersampling on top, since a partial-Fourier solve needs one run of lines.

use super::super::core::error::{Error, Result};
use super::lattice::LineFault;
use super::lines::{Side, check_pf_fraction, partial_fourier_lines};
use super::rep::{Mode, lattice_1d};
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
        let why = if mode == Mode::Independent {
            "draws no lines, so mode 'independent' has no second draw. Use same, complementary or \
             full_target"
        } else if r != 1.0 {
            "samples every line of its block, so it takes acceleration 1; its fraction sets how \
             much is left out"
        } else {
            return Ok(());
        };
        Err(Error::Value(format!(
            "complementary_rep_masking: pattern '{NAME}' {why}."
        )))
    }

    /// `M1` on `support`, which must be one run of lines that holds the centre.
    pub fn m1(&self, support: &[u8], center_fraction: f64) -> Result<Vec<u8>> {
        let n = support.len();
        let mut m1 = lattice_1d(support, center_fraction, 1.0)?;
        let start = m1.iter().take_while(|&&v| v == 0).count();
        let acquired = start..start + m1.iter().filter(|&&v| v != 0).count();
        let band = acs_lines(n, center_fraction, AcsRule::RoundOnDc { min: 0 });
        let block = acquired
            .contains(&(n / 2))
            .then(|| partial_fourier_lines(acquired, n / 2, self.fraction, self.side))
            .filter(|b| band.is_empty() || (b.start <= band.start && band.end <= b.end))
            .ok_or_else(|| {
                let why = LineFault::Block.text();
                Error::Value(format!("complementary_rep_masking: {why}."))
            })?;
        for (l, v) in m1.iter_mut().enumerate() {
            *v *= u8::from(block.contains(&l));
        }
        Ok(m1)
    }
}

#[cfg(test)]
#[path = "tests_rep_partial.rs"]
mod tests;
