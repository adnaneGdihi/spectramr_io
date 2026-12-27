//! Array values to the 8- or 16-bit samples of a DICOM image. Integers that fit are stored as they
//! are. Floats are stored as `round(x / slope)`, with one slope for the volume and intercept 0, so
//! a zero stays exactly zero: unsigned when no value is negative (`slope = max / 65535`), signed
//! otherwise (`slope = max |x| / 32767`). The slope is first rounded up to what a DICOM decimal
//! string holds, and the samples are made with the rounded one, so a reader computes the same
//! product. No value moves by more than half a slope; the error is also measured on every value.

use super::cast_kernel::cast_bytes;
use super::convert::swap_in_place;
use super::dtype::DType;
use super::error::Error;
use super::half::{BF16, F16};
use super::scoped_par;
use super::strided::View;

type Res<T> = Result<T, Error>;

/// A borrowed (slice, row, col) or (row, col) array: its view, element type and whether it is
/// big-endian.
pub struct Pixels<'a> {
    pub view: View<'a>,
    pub dtype: DType,
    pub big: bool,
}

/// How samples are stored: `size` bytes each, and the slope of a quantised volume.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stored {
    pub size: usize,
    pub signed: bool,
    pub slope: Option<f64>,
}

/// The decimal string (VR DS, at most 16 characters) closest to `v`.
pub fn decimal(v: f64) -> String {
    let short = format!("{v}");
    if short.len() <= 16 {
        return short;
    }
    let forms = (0..=15).flat_map(|p| [format!("{v:.p$}"), format!("{v:.p$e}")]);
    let off = |s: &String| (s.parse::<f64>().unwrap_or(f64::INFINITY) - v).abs();
    let fits = forms.filter(|s| s.len() <= 16);
    fits.min_by(|a, b| off(a).total_cmp(&off(b)))
        .unwrap_or_default()
}

impl Pixels<'_> {
    /// The stored bytes of slice `k`.
    fn bytes(&self, k: usize) -> Vec<u8> {
        let n = self.pixels();
        let mut b = vec![0u8; n * self.dtype.size()];
        self.view.gather(k * n, &mut b);
        b
    }

    /// The values of slice `k`, as f64 (exact for every
    /// type but 64-bit integers beyond 2^53, which `plan` refuses).
    fn slice(&self, k: usize) -> Vec<f64> {
        let b = self.bytes(k);
        let mut out = vec![0f64; self.pixels()];
        super::super::by_src!(self.dtype, S => {
            cast_bytes::<S, f64>(&b, self.big, &mut out, (0, 0), None);
        }, _ => match self.dtype {
            DType::Bool => out.iter_mut().zip(&b).for_each(|(o, &v)| *o = f64::from(v)),
            half => for (o, c) in out.iter_mut().zip(b.as_chunks::<2>().0) {
                let v = if self.big { u16::from_be_bytes(*c) } else { u16::from_le_bytes(*c) };
                *o = match half {
                    DType::F16 => F16(v).to_f64(),
                    _ => f64::from(BF16(v).to_f32()),
                };
            },
        });
        out
    }

    fn pixels(&self) -> usize {
        self.view.shape().iter().rev().take(2).product()
    }

    fn slices(&self) -> usize {
        self.view.len() / self.pixels().max(1)
    }

    /// `(min, max)` over the volume; a NaN or infinity raises.
    fn range(&self) -> Res<(f64, f64)> {
        let start = (f64::INFINITY, f64::NEG_INFINITY);
        let all: Vec<usize> = (0..self.slices()).collect();
        let spans = scoped_par::try_map(&all, |&k| {
            self.slice(k).into_iter().try_fold(start, |r, v| {
                if !v.is_finite() {
                    return Err(Error::Value(format!(
                        "slice {k} holds {v}; a DICOM image stores finite values only"
                    )));
                }
                Ok((r.0.min(v), r.1.max(v)))
            })
        })?;
        Ok(spans
            .into_iter()
            .fold(start, |r, v| (r.0.min(v.0), r.1.max(v.1))))
    }

    /// How the volume is stored.
    pub fn plan(&self) -> Res<Stored> {
        let exact = |size, signed| Stored {
            size,
            signed,
            slope: None,
        };
        match self.dtype {
            DType::C64 | DType::C128 => Err(Error::Type(
                "a DICOM MR image holds real values; write the magnitude and phase, or the real \
                 and imaginary part, as two series"
                    .into(),
            )),
            DType::Bool | DType::U8 => Ok(exact(1, false)),
            DType::U16 => Ok(exact(2, false)),
            DType::I8 | DType::I16 => Ok(exact(2, true)),
            DType::I32 | DType::U32 | DType::I64 | DType::U64 => match self.range()? {
                (lo, hi) if lo >= 0.0 && hi <= 65535.0 => Ok(exact(2, false)),
                (lo, hi) if lo >= -32768.0 && hi <= 32767.0 => Ok(exact(2, true)),
                (lo, hi) => Err(Error::Value(format!(
                    "the integers span {lo} to {hi}, more than 16 bits; convert to float to \
                     store them with a slope"
                ))),
            },
            DType::F16 | DType::BF16 | DType::F32 | DType::F64 => {
                let (lo, hi) = self.range()?;
                let signed = lo < 0.0;
                let (most, top) = if signed {
                    (hi.max(-lo), 32767.0)
                } else {
                    (hi, 65535.0)
                };
                let slope = if most == 0.0 { 1.0 } else { slope(most, top)? };
                Ok(Stored {
                    slope: Some(slope),
                    ..exact(2, signed)
                })
            }
        }
    }

    /// Slice `k` as little-endian samples, and the largest error of a stored value.
    pub fn encode(&self, k: usize, s: Stored) -> (Vec<u8>, f64) {
        if s.slope.is_none() && self.dtype.size() == s.size {
            let mut b = self.bytes(k);
            if self.big && s.size > 1 {
                swap_in_place(&mut b, s.size);
            }
            return (b, 0.0);
        }
        let slope = s.slope.unwrap_or(1.0);
        let (lo, hi) = if s.signed {
            (-32768.0, 32767.0)
        } else {
            (0.0, 65535.0)
        };
        let v = self.slice(k);
        let mut out = Vec::with_capacity(v.len() * s.size);
        let mut worst = 0f64;
        for x in v {
            let q = (x / slope).round().clamp(lo, hi);
            worst = worst.max((q * slope - x).abs());
            out.extend_from_slice(&(q as i32).to_le_bytes()[..s.size]);
        }
        (out, worst)
    }
}

/// The smallest decimal string at or above `most / top`, as a number.
fn slope(most: f64, top: f64) -> Res<f64> {
    let exact = most / top;
    [0.0, 1e-9, 1e-8]
        .iter()
        .map(|up| decimal(exact * (1.0 + up)).parse().unwrap_or(0.0))
        .find(|s: &f64| s.is_normal() && s * top >= most)
        .ok_or_else(|| Error::Value(format!("values up to {most:e} have no usable slope")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decimal_strings_fit_and_are_the_closest() {
        for v in [
            0.1,
            -1.0 / 3.0,
            1e-7 / 3.0,
            -123456.789012345,
            2.5e300 / 7.0,
            0.0,
        ] {
            let s = decimal(v);
            let back: f64 = s.parse().unwrap();
            assert!(s.len() <= 16, "{s}");
            assert!((back - v).abs() <= 1e-8 * v.abs(), "{v} -> {s}");
        }
    }

    #[test]
    fn floats_keep_zero_and_stay_within_half_a_slope() {
        for x in [
            vec![0.0f32, 1.0 / 3.0, 2.7182817, 3.1],
            vec![-7.5e-9, 0.0, 1e-9, 3e-9],
            vec![0.0; 4],
            vec![-1e30, 0.0, 5e29, 1.0],
        ] {
            let p = Pixels {
                view: View::contiguous(super::super::dtype::as_bytes(&x), vec![1, 2, 2], 4)
                    .unwrap(),
                dtype: DType::F32,
                big: false,
            };
            let s = p.plan().unwrap();
            let (b, worst) = p.encode(0, s);
            let slope = s.slope.unwrap();
            assert!(worst <= slope * 0.5 * (1.0 + 1e-9), "{worst} {slope}");
            for (v, w) in x.iter().zip(b.as_chunks::<2>().0) {
                let q = if s.signed {
                    f64::from(i16::from_le_bytes(*w))
                } else {
                    f64::from(u16::from_le_bytes(*w))
                };
                assert!((q * slope - f64::from(*v)).abs() <= worst);
                assert!(*v != 0.0 || q == 0.0);
            }
        }
    }
}
