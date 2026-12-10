//! `HardwareUnwarp` built from the options its shell derives (`_plane_options`); the degree
//! blocks (built by `harmonic_basis.rs`) and centre are derived and not listed.
//! Equivalence: bitwise; only where the options come from changes, and the block-length refusal
//! keeps its text. Exponents from the caller are checked (`u32::try_from`), and a block above
//! `harmonic_basis::MAX_STABLE_DEGREE` is refused at plan time.
//! Peak memory: the basis values, once per build.

use super::super::super::core::refusal::{Class, Refusal};
use super::super::super::sample::args::{Args, Opt, Spec, Ty, numbers_of};
use super::super::super::sample::subject::Meta;
use super::super::stage::StageSpec;
use super::hardware_field::Block;
use super::hardware_unwarp::HardwareUnwarp;
use super::harmonic_basis::stable_degree;

fn items(v: &Meta) -> Option<&[Meta]> {
    match v {
        Meta::List(l) | Meta::Tuple(l) => Some(l),
        _ => None,
    }
}

/// One `[e0, e1, e2]` exponent triple.
fn exponent(m: &Meta) -> Option<[u32; 3]> {
    let e: Vec<u32> = items(m)?
        .iter()
        .map(|x| match x {
            Meta::Int(i) => u32::try_from(*i).ok(),
            _ => None,
        })
        .collect::<Option<_>>()?;
    e.try_into().ok()
}

/// One `(exponents, polynomial values, coefficients)` degree block.
fn block(a: &Args<'_>, m: &Meta) -> Result<Block, Refusal> {
    let Some([e, p, c]) = items(m) else {
        return Err(a.wrong_value("blocks"));
    };
    let exps = items(e)
        .and_then(|e| e.iter().map(exponent).collect::<Option<Vec<_>>>())
        .ok_or_else(|| a.wrong_value("blocks"))?;
    stable_degree(&exps).map_err(Refusal::of_error)?;
    let (Some(poly), Some(coeffs)) = (numbers_of(p), numbers_of(c)) else {
        return Err(a.wrong_value("blocks"));
    };
    if Some(poly.len()) != exps.len().checked_mul(coeffs.len()) {
        return Err(Refusal::owner(
            Class::Value,
            format!(
                "HardwareUnwarp block: {} polynomial values for {} fields of {} monomials",
                poly.len(),
                coeffs.len(),
                exps.len()
            ),
        ));
    }
    Ok(Block { exps, poly, coeffs })
}

impl StageSpec for HardwareUnwarp {
    const SPEC: Spec = Spec {
        name: "HardwareUnwarp",
        options: &[
            Opt::required("image_key", Ty::Text),
            Opt::required("apply_jacobian", Ty::Bool),
            Opt::required("displacement_key", Ty::Text),
            Opt::required("chunk_size", Ty::Int),
            Opt::required("blocks", Ty::Any),
            Opt::required("center", Ty::Any),
        ],
    };

    fn build(a: &Args<'_>) -> Result<Self, Refusal> {
        let blocks = items(a.value("blocks")?)
            .ok_or_else(|| a.wrong_value("blocks"))?
            .iter()
            .map(|m| block(a, m))
            .collect::<Result<Vec<_>, _>>()?;
        let center = numbers_of(a.value("center")?)
            .and_then(|c| <[f64; 3]>::try_from(c).ok())
            .ok_or_else(|| a.wrong_value("center"))?;
        Ok(HardwareUnwarp {
            image_key: a.text("image_key")?.to_owned(),
            apply_jacobian: a.flag("apply_jacobian")?,
            displacement_key: a.text("displacement_key")?.to_owned(),
            chunk_size: a.int("chunk_size")?,
            blocks,
            center,
        })
    }
}

#[cfg(test)]
#[path = "unwarp_spec_tests.rs"]
mod tests;
