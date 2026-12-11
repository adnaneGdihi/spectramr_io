//! The head mount's composable `combine x domain x channels` plan as one step program
//! (`project::coil_head_axes`); the parameter layout is `coil_head`'s.

use super::super::super::coils::kspace::Pairing;
use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::sample::precision::PrecisionPlan;
use super::super::project::coil_head_axes::{Axes, Channels, CombineIn};
use super::coil_head::{Step, held, real_of};

pub(super) fn axes(
    a: Axes,
    mut p: [f64; 12],
    (c, d): (usize, usize),
    kspace: bool,
    plan: &PrecisionPlan,
    tokspace: impl Fn(&mut [f64; 12], Pairing) -> Result<usize>,
) -> Result<Step> {
    let tr = real_of(p[1] == 1.0);
    let complex_in = p[0] < 4.0;
    let not_complex = || {
        Error::Value(format!(
            "expected a complex tensor, got torch.{}",
            tr.name()
        ))
    };
    let (mut ch, mut dd, mut is_complex) = (c, d, complex_in);
    match a.combine {
        CombineIn::Keep => {}
        CombineIn::Source | CombineIn::Image => {
            if a.combine == CombineIn::Image && kspace && !complex_in {
                return Err(Error::Unsupported(
                    "a coil plan's image-domain combine of real k-space (the owner reinterprets it)"
                        .into(),
                ));
            }
            p[3] = f64::from(u8::from(a.combine == CombineIn::Image && kspace));
            p[4] = 1.0;
            (ch, is_complex) = (1, false);
        }
        CombineIn::KSpace => {
            if kspace && !complex_in {
                return Err(Error::Unsupported(
                    "a coil plan's image-domain combine of real k-space (the owner reinterprets it)"
                        .into(),
                ));
            }
            p[3] = f64::from(u8::from(kspace));
            p[4] = 1.0;
            dd = tokspace(&mut p, a.pairing)?;
            (ch, is_complex) = (1, true);
        }
    }
    let x64 = |x: DType| f64::from(u8::from(x == DType::F64));
    let (emit, ch, dtype) = match (a.channels, is_complex) {
        (Channels::Complex, true) => (
            0.0,
            ch,
            if tr == DType::F64 {
                DType::C128
            } else {
                DType::C64
            },
        ),
        (Channels::Complex, false) => (2.0, ch, tr),
        (Channels::Magnitude, false) => (2.0, ch, held(plan, tr)?),
        (Channels::RealInterleaved, true) => (1.0, 2 * ch, held(plan, tr)?),
        (Channels::RealInterleaved, false) => return Err(not_complex()),
        (Channels::Magnitude, true) => {
            if p[4] == 0.0 {
                p[4] = 2.0;
            } else {
                p[8] = 1.0;
            }
            (2.0, ch, held(plan, tr)?)
        }
    };
    p[9] = emit;
    p[10] = x64(if dtype.is_complex() { tr } else { dtype });
    Ok(Step {
        p,
        ch,
        d: dd,
        dtype,
    })
}
