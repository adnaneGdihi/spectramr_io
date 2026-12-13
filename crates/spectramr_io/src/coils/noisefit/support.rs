//! Which phase-encode columns the fit may use and the fraction it divides by:
//! `infrastructure/physics/pe_support.py` (`pe_band_fraction`, `acs_band`, `fit_support`).
//!
//! `band` refuses a support with a gap; `acs` fits a non-band support on its contiguous run
//! through the centre column and corrects by that run's fraction. A band is fitted whole under
//! either. Failures are `NonBandSupportError` (a `ValueError`), named in the message.

use super::super::super::core::error::{Error, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Policy {
    Band,
    Acs,
}

impl Policy {
    /// `VALID_SUPPORT_POLICIES`; any other spelling raises (no default).
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "band" => Ok(Self::Band),
            "acs" => Ok(Self::Acs),
            other => Err(Error::Value(format!(
                "support_policy={other:?}; valid: ['acs', 'band']."
            ))),
        }
    }
}

/// The columns to fit (as a 0/1 mask over the last axis), their fraction and whether the fit
/// was restricted to the ACS run.
#[derive(Clone, Debug, PartialEq)]
pub struct FitSupport {
    pub columns: Vec<bool>,
    pub fraction: f64,
    pub restricted: bool,
}

fn non_band(what: String) -> Error {
    Error::Value(format!("NonBandSupportError: {what}"))
}

/// The sampled fraction of a support that is one contiguous band, else the refusal.
fn band_fraction(support: &[bool]) -> Result<f64> {
    let n = support.iter().filter(|&&s| s).count();
    let Some(first) = support.iter().position(|&s| s) else {
        return Err(non_band("no phase-encode column is sampled.".into()));
    };
    let last = support.iter().rposition(|&s| s).unwrap_or(first);
    if last - first + 1 != n {
        return Err(non_band(format!(
            "{n} sampled phase-encode columns span [{first}, {last}] with gaps. The per-scan \
             calibration is exact for one contiguous band (partial phase FOV) and not for \
             scattered undersampling, where aliased signal enters the coil null space and the \
             fitted Sigma_n comes out high by an SNR-dependent factor (2-5x measured). \
             support_policy='acs' fits the central auto-calibration run instead."
        )));
    }
    Ok(n as f64 / support.len() as f64)
}

/// `[first, last]` of the sampled run through the centre column.
fn acs_band(support: &[bool]) -> Result<(usize, usize)> {
    let centre = support.len() / 2;
    if !support.get(centre).copied().unwrap_or(false) {
        return Err(non_band(format!(
            "the centre phase-encode column {centre} is not sampled, so the support has no \
             auto-calibration run to fit on."
        )));
    }
    let first = support[..centre]
        .iter()
        .rposition(|&s| !s)
        .map_or(0, |i| i + 1);
    let last = support[centre..]
        .iter()
        .position(|&s| !s)
        .map_or(support.len() - 1, |i| centre + i - 1);
    Ok((first, last))
}

/// `fit_support(support, policy, min_width=...)`: `min_width` is the narrowest central run `acs`
/// accepts (the ESPIRiT calibration window).
pub fn fit_support(support: &[bool], policy: Policy, min_width: usize) -> Result<FitSupport> {
    match band_fraction(support) {
        Ok(fraction) => {
            return Ok(FitSupport {
                columns: support.to_vec(),
                fraction,
                restricted: false,
            });
        }
        Err(e) if policy == Policy::Band => return Err(e),
        Err(_) => {}
    }
    let (first, last) = acs_band(support)?;
    let width = last - first + 1;
    if width < min_width {
        return Err(non_band(format!(
            "the central sampled run is {width} columns wide, narrower than the {min_width} \
             columns required (the ESPIRiT calibration window would reach zero-filled columns)."
        )));
    }
    let mut columns = vec![false; support.len()];
    columns[first..=last].fill(true);
    Ok(FitSupport {
        columns,
        fraction: width as f64 / support.len() as f64,
        restricted: true,
    })
}
