//! The checks of `sense_setup`'s inputs: the acceleration pair, the given coil maps and the coil
//! covariance, each refused by name with the owner's text.

use super::super::super::core::error::{Error, Result};
use super::super::super::core::meta::Meta;
use super::super::super::kernels::linalg::C64;
use super::super::super::kernels::linalg::inv::invert;
use super::super::inputs::Input;
use super::super::op_read::{debug, retired_repr};

fn tuple(shape: &[usize]) -> String {
    match shape {
        [one] => format!("({one},)"),
        _ => format!(
            "({})",
            shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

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

/// `(1|B, C, [1,] H, W)` complex maps, flattened, and their batch.
pub(super) fn maps(
    m: &Input,
    name: &str,
    (b, c, h, w): (usize, usize, usize, usize),
) -> Result<(Vec<C64>, usize)> {
    let five = match m.shape.as_slice() {
        [b0, c0, h0, w0] => [*b0, *c0, 1, *h0, *w0],
        [b0, c0, d0, h0, w0] => [*b0, *c0, *d0, *h0, *w0],
        _ => [usize::MAX; 5],
    };
    if (five[0] != 1 && five[0] != b) || five[1..] != [c, 1, h, w] {
        return Err(Error::Value(format!(
            "{name}: coil_maps must be (1|B, {c}, [1,] {h}, {w}); got {}",
            tuple(&five)
        )));
    }
    Ok((m.complex(), five[0]))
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
