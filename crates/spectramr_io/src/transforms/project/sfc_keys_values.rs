//! The values `SfcKeys` writes: the hash behind the ids, the linspace grid and the stimulus
//! regressor, the owner's `str()` and truth of a label, and `torch.full`'s float32 overflow check.
//! Peak memory: the grid, `B * 64 * 64 * 2` elements.

use super::super::super::core::error::{Error, Result};
use super::super::super::sample::array::{Array, PlaneElem};
use super::super::super::sample::pyrepr;
use super::super::super::sample::subject::Meta;

pub const MODULUS: u64 = 1000;
pub const GRID: usize = 64;

pub fn linspace_f64(steps: usize) -> Vec<f64> {
    let step = 2.0 / steps.saturating_sub(1) as f64;
    (0..steps)
        .map(|i| {
            if i < steps / 2 {
                step.mul_add(i as f64, -1.0)
            } else {
                (-step).mul_add((steps - i - 1) as f64, 1.0)
            }
        })
        .collect()
}

/// `(B, GRID, GRID, 2)` cells `(x_j, y_i)`.
pub fn grid_of<T: PlaneElem + Copy>(b: usize, axis: &[T]) -> Result<Array<'static>> {
    let cell = |i: usize, j: usize| [axis[j], axis[i]];
    let plane: Vec<T> = (0..GRID)
        .flat_map(|i| (0..GRID).flat_map(move |j| cell(i, j)))
        .collect();
    Array::owned(&[b, GRID, GRID, 2], plane.repeat(b))
}

/// `int.from_bytes(blake2b(label, digest_size=8).digest(), "big") % 1000`.
pub fn stable_id(label: &str) -> i64 {
    let h = blake2b_simd::Params::new()
        .hash_length(8)
        .hash(label.as_bytes());
    let mut b = [0u8; 8];
    b.copy_from_slice(h.as_bytes());
    (u64::from_be_bytes(b) % MODULUS) as i64
}

pub fn design_of<T: PlaneElem + Copy>(
    b: usize,
    n: usize,
    zero: T,
    one: T,
) -> Result<Array<'static>> {
    let row: Vec<T> = (0..n)
        .map(|t| if t.is_multiple_of(8) { one } else { zero })
        .collect();
    Array::owned(&[b, n], row.repeat(b))
}

/// Python truth of a plain value; arrays have no single truth value.
pub fn truthy(m: &Meta) -> Result<bool> {
    Ok(match m {
        Meta::None => false,
        Meta::Bool(b) => *b,
        Meta::Int(i) => *i != 0,
        Meta::Float(x) => *x != 0.0,
        Meta::Str(s) => !s.is_empty(),
        Meta::List(l) | Meta::Tuple(l) => !l.is_empty(),
        Meta::Map(d) => !d.is_empty(),
        Meta::Floats { .. } => {
            return Err(Error::Type("an array has no single truth value".into()));
        }
    })
}

/// `str(v)` of a label.
pub fn text_of(m: &Meta) -> Result<String> {
    match m {
        Meta::Str(s) => Ok(s.clone()),
        Meta::Int(i) => Ok(i.to_string()),
        Meta::Bool(b) => Ok(if *b { "True" } else { "False" }.into()),
        Meta::None => Ok("None".into()),
        Meta::Float(x) => Ok(pyrepr::float(*x)),
        other => Err(Error::Type(format!(
            "a label must be str, int, float, bool or None, got {other:?}"
        ))),
    }
}

pub fn number(m: &Meta) -> Result<f64> {
    match m {
        Meta::Int(i) => Ok(*i as f64),
        Meta::Float(x) => Ok(*x),
        Meta::Bool(b) => Ok(f64::from(u8::from(*b))),
        other => Err(Error::Type(format!(
            "a field strength must be a number, got {other:?}"
        ))),
    }
}

/// `torch.full((B,), x, dtype=float32)`, which refuses a finite value float32 cannot hold.
pub fn full_f32(b: usize, x: f64) -> Result<Array<'static>> {
    if x.is_finite() && x.abs() > f64::from(f32::MAX) {
        return Err(Error::Runtime(
            "value cannot be converted to type float without overflow".into(),
        ));
    }
    Array::owned(&[b], vec![x as f32; b])
}
