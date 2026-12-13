//! The values `SfcKeys` writes: the hash behind the ids, the linspace grid and the stimulus
//! regressor, the owner's `str()` and truth of a label, and `torch.full`'s float32 overflow check.
//! Peak memory: the grid, `B * 64 * 64 * 2` elements.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::math::axis::linspace_f32;
use super::super::super::sample::array::{Array, PlaneElem};
use super::super::super::sample::pyrepr;
use super::super::super::sample::subject::Meta;
use num_complex::Complex;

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
pub fn fill_f32(b: usize, x: f64) -> Result<Vec<f32>> {
    if x.is_finite() && x.abs() > f64::from(f32::MAX) {
        return Err(Error::Runtime(
            "value cannot be converted to type float without overflow".into(),
        ));
    }
    Ok(vec![x as f32; b])
}

/// A reference dtype the grid and the regressor are served in.
pub fn served(what: &str, dt: DType) -> Result<()> {
    match dt {
        DType::F32 | DType::F64 | DType::C64 | DType::C128 => Ok(()),
        d => Err(Error::Unsupported(format!(
            "{what} of a {} reference is not served",
            d.name()
        ))),
    }
}

fn cplx<T: Copy>(re: &[T], im: T) -> Vec<Complex<T>> {
    re.iter().map(|&r| Complex::new(r, im)).collect()
}

/// `cortex_flatten_grid` `(B, 64, 64, 2)` in the reference's dtype.
pub fn grid_for(b: usize, dtype: DType) -> Result<Array<'static>> {
    served("cortex_flatten_grid", dtype)?;
    match dtype {
        DType::F32 => grid_of(b, &linspace_f32(-1.0, 1.0, GRID)),
        DType::F64 => grid_of(b, &linspace_f64(GRID)),
        DType::C64 => grid_of(b, &cplx(&linspace_f32(-1.0, 1.0, GRID), 0f32)),
        _ => grid_of(b, &cplx(&linspace_f64(GRID), 0f64)),
    }
}

/// `design_matrix` `(B, n)` in the reference's dtype.
pub fn design_for(b: usize, n: usize, dtype: DType) -> Result<Array<'static>> {
    served("design_matrix", dtype)?;
    let (z32, o32) = (Complex::new(0f32, 0.0), Complex::new(1f32, 0.0));
    let (z64, o64) = (Complex::new(0f64, 0.0), Complex::new(1f64, 0.0));
    match dtype {
        DType::F32 => design_of(b, n, 0f32, 1f32),
        DType::F64 => design_of(b, n, 0f64, 1f64),
        DType::C64 => design_of(b, n, z32, o32),
        _ => design_of(b, n, z64, o64),
    }
}
