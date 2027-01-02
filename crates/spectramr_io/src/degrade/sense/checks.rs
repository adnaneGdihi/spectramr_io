//! The checks of `sense_setup`'s inputs: the acceleration pair, the given coil maps and the coil
//! covariance, each refused by name with the owner's text.

use super::super::super::core::error::{Error, Result};
use super::super::super::core::meta::Meta;
use super::super::super::core::shape::repr as tuple;
use super::super::super::kernels::linalg::C64;
use super::super::super::kernels::linalg::inv::invert;
use super::super::inputs::Input;
use super::super::op_read::{debug, retired_repr};

fn whole(r: &Meta, what: &str) -> Result<usize> {
    let v = match r {
        Meta::Float(v) => *v,
        Meta::Int(v) => *v as f64,
        Meta::Bool(b) => f64::from(u8::from(*b)),
        other => {
            return Err(Error::Type(format!(
                "{what} must be a number, got {}",
                debug(other)
            )));
        }
    };
    if v.fract() != 0.0 || !(1.0..=1e9).contains(&v) {
        return Err(Error::Value(format!(
            "{what} must be a whole number >= 1 to alias the FOV; got {}",
            retired_repr(r)
        )));
    }
    Ok(v as usize)
}

/// `(R_pe, R_slice)`: `acceleration`, default `(2, 1)`.
pub(super) fn acceleration(given: &Option<Meta>, name: &str) -> Result<(usize, usize)> {
    let what = format!("{name}: acceleration");
    let pair = match given {
        None => return Ok((2, 1)),
        Some(Meta::List(v) | Meta::Tuple(v)) if v.len() == 2 => v,
        Some(o @ (Meta::List(_) | Meta::Tuple(_))) => {
            return Err(Error::Value(format!(
                "{what} must hold (R_pe, R_slice); got {}",
                retired_repr(o)
            )));
        }
        Some(o) => {
            return Err(Error::Type(format!(
                "{what} must be a (R_pe, R_slice) pair, got {}",
                debug(o)
            )));
        }
    };
    Ok((whole(&pair[0], &what)?, whole(&pair[1], &what)?))
}

/// The CAIPI shift: `caipi_shift`, by default 1 when both axes are accelerated, else 0.
pub(super) fn caipi(given: &Option<Meta>, (r_pe, r_sl): (usize, usize), name: &str) -> Result<u64> {
    match given {
        None | Some(Meta::None) => Ok(u64::from(r_pe > 1 && r_sl > 1)),
        Some(Meta::Bool(v)) => Ok(u64::from(*v)),
        Some(Meta::Int(v)) if *v >= 0 => Ok(*v as u64),
        Some(o) => Err(Error::Value(format!(
            "{name}: caipi_shift must be an integer >= 0; got {}",
            retired_repr(o)
        ))),
    }
}

/// `(1|B, C, [D,] H, W)` complex maps, flattened, and their batch; `D` may be left out when 1.
pub(super) fn maps(
    m: &Input,
    name: &str,
    (b, c, [d, h, w]): (usize, usize, [usize; 3]),
) -> Result<(Vec<C64>, usize)> {
    let mut given = m.shape.clone();
    if given.len() == 4 && d == 1 {
        given.insert(2, 1);
    }
    if given.len() != 5 || (given[0] != 1 && given[0] != b) || given[1..] != [c, d, h, w] {
        return Err(Error::Value(format!(
            "{name}: coil_maps must be (1|B, {c}, [{d},] {h}, {w}); got {}",
            tuple(&given)
        )));
    }
    Ok((m.complex(), given[0]))
}

pub(super) fn psi_inverse(v: &[f64], shape: &[usize], n: usize, name: &str) -> Result<Vec<f64>> {
    if shape != [n, n] {
        return Err(Error::Value(format!(
            "{name}: coil_covariance must be {n} x {n}; got {}",
            tuple(shape)
        )));
    }
    let a: Vec<C64> = v.iter().map(|&x| C64::new(x, 0.0)).collect();
    let mut inv = vec![C64::new(0.0, 0.0); n * n];
    invert(&a, n, &mut inv)?;
    Ok(inv.iter().map(|z| z.re).collect())
}
