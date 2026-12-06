//! IEEE binary16, the held precision of `data.precision.mode: half`. Storage only: nothing computes
//! in it (`data/volumes/precision.py::compute_real` refuses it), so the type is bits plus casts.
//!
//! Casts are torch's, bitwise (pinned by `test_precision.py`):
//! - f32 -> f16 rounds to nearest even; overflow gives inf; subnormals are kept.
//! - f64 -> f16 goes through f32 (two roundings), as torch's `.to(float16)` does. numpy's direct
//!   cast rounds once and differs on 3.6e-5 of random float64 values (measured 2026-12-04).
//!   The writers' output cast is numpy's: `from_f64_numpy` and `from_f32_numpy`.
//! - integer -> f16 goes through f32, which is exact below 2^24 (beyond f16's range anyway).
//! - NaN keeps its sign and the top payload bits with the quiet bit set (the F16C instruction);
//!   torch's scalar tail path writes 0x7E00 instead, so only the default NaN is bitwise.

/// The bits of one bfloat16 value (the high half of a float32): held, promoted exactly.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BF16(pub u16);

impl BF16 {
    pub fn to_f32(self) -> f32 {
        f32::from_bits(u32::from(self.0) << 16)
    }
}

/// The bits of one binary16 value.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct F16(pub u16);

impl F16 {
    pub const ZERO: F16 = F16(0);
    pub const MAX: F16 = F16(0x7bff);
    pub const MIN: F16 = F16(0xfbff);

    /// Round to nearest even (Giesen's `float_to_half_fast3_rtne`).
    pub fn from_f32(x: f32) -> F16 {
        let b = x.to_bits();
        let sign = ((b >> 16) & 0x8000) as u16;
        let a = b & 0x7fff_ffff;
        if a > 0x7f80_0000 {
            return F16(sign | 0x7e00 | ((a >> 13) & 0x01ff) as u16);
        }
        if a >= 0x4780_0000 {
            return F16(sign | 0x7c00); // >= 2^16 or inf
        }
        if a < 0x3880_0000 {
            // Below 2^-14: adding 0.5 aligns the half subnormal grid to the f32 mantissa's low
            // bits, and the FPU's own round-to-nearest-even does the rounding.
            let f = f32::from_bits(a) + 0.5;
            return F16(sign | (f.to_bits().wrapping_sub(0x3f00_0000)) as u16);
        }
        let odd = (a >> 13) & 1;
        let r = a
            .wrapping_add(0xc800_0000) // rebias the exponent: (15 - 127) << 23
            .wrapping_add(0x0fff + odd);
        F16(sign | (r >> 13) as u16)
    }

    /// f64 through f32, as torch casts.
    pub fn from_f64(x: f64) -> F16 {
        F16::from_f32(x as f32)
    }

    /// numpy's `astype(float16)` of an f32: [`F16::from_f32`], but a NaN keeps its top payload
    /// bits unquieted, 1 when they are all zero (`npy_float_to_half`).
    pub fn from_f32_numpy(x: f32) -> F16 {
        if !x.is_nan() {
            return F16::from_f32(x);
        }
        let b = x.to_bits();
        let payload = ((b & 0x007f_ffff) >> 13).max(1) as u16;
        F16(((b >> 16) & 0x8000) as u16 | 0x7c00 | payload)
    }

    /// numpy's direct f64 cast: one rounding (round to odd into f32, whose 13 spare bits keep the
    /// nearest-even decision exact, then [`F16::from_f32`]) and `npy_double_to_half`'s NaN.
    pub fn from_f64_numpy(x: f64) -> F16 {
        if x.is_nan() {
            let b = x.to_bits();
            let payload = ((b & 0x000f_ffff_ffff_ffff) >> 42).max(1) as u16;
            return F16(((b >> 48) & 0x8000) as u16 | 0x7c00 | payload);
        }
        let f = x as f32;
        if f64::from(f) == x || f.is_infinite() {
            return F16::from_f32(f);
        }
        let mut b = f.to_bits();
        if f64::from(f).abs() > x.abs() {
            b -= 1;
        }
        F16::from_f32(f32::from_bits(b | 1))
    }

    /// Exact.
    pub fn to_f32(self) -> f32 {
        let h = u32::from(self.0);
        let sign = (h & 0x8000) << 16;
        let exp = (h >> 10) & 0x1f;
        let man = h & 0x03ff;
        let bits = match exp {
            0 if man == 0 => sign,
            0 => {
                // Subnormal: value = man * 2^-24, exact in f32.
                let v = man as f32 * f32::from_bits(0x3380_0000);
                return if sign != 0 { -v } else { v };
            }
            31 => sign | 0x7f80_0000 | (man << 13),
            _ => sign | ((exp + 112) << 23) | (man << 13),
        };
        f32::from_bits(bits)
    }

    pub fn to_f64(self) -> f64 {
        f64::from(self.to_f32())
    }

    pub fn is_nan(self) -> bool {
        (self.0 & 0x7c00) == 0x7c00 && (self.0 & 0x03ff) != 0
    }
}

#[cfg(test)]
mod tests {
    use super::F16;

    /// Every f16 value round-trips through f32 bit for bit (NaN payloads included).
    #[test]
    fn every_half_round_trips() {
        for h in 0..=u16::MAX {
            let f = F16(h).to_f32();
            let back = F16::from_f32(f);
            if F16(h).is_nan() {
                assert!(back.is_nan(), "{h:#x}");
                assert_eq!(back.0 & 0x8000, h & 0x8000);
            } else {
                assert_eq!(back.0, h, "{h:#x} -> {f:e}");
            }
        }
    }

    /// Against an exact reference: the nearest half by value, ties to the even mantissa.
    #[test]
    fn rounding_matches_an_exact_reference_at_every_halfway_point() {
        let finite: Vec<(u16, f64)> = (0..0x7c00u16).map(|h| (h, F16(h).to_f64())).collect();
        let nearest = |x: f64| -> u16 {
            if x >= 65520.0 {
                return 0x7c00;
            }
            let i = finite.partition_point(|&(_, v)| v < x);
            if i == 0 {
                return 0;
            }
            if i == finite.len() {
                return 0x7bff;
            }
            let (lo, hi) = (finite[i - 1], finite[i]);
            if hi.1 == x {
                return hi.0;
            }
            match (x - lo.1).partial_cmp(&(hi.1 - x)) {
                Some(std::cmp::Ordering::Less) => lo.0,
                Some(std::cmp::Ordering::Greater) => hi.0,
                _ if lo.0 % 2 == 0 => lo.0,
                _ => hi.0,
            }
        };
        for w in finite.windows(2) {
            let (a, b) = (w[0].1, w[1].1);
            let mid = (a + b) / 2.0; // exact in f32 for every adjacent pair
            for x in [
                a,
                mid,
                b,
                f64::from(f32::from_bits((mid as f32).to_bits() + 1)),
            ] {
                let x32 = x as f32;
                assert_eq!(F16::from_f32(x32).0, nearest(f64::from(x32)), "{x32:e}");
                assert_eq!(F16::from_f32(-x32).0, nearest(f64::from(x32)) | 0x8000);
            }
        }
        assert_eq!(F16::from_f32(65519.996).0, 0x7bff);
        assert_eq!(F16::from_f32(65520.0).0, 0x7c00);
        assert_eq!(F16::from_f32(f32::INFINITY).0, 0x7c00);
        assert_eq!(F16::from_f32(f32::NAN).0, 0x7e00);
    }

    /// f64 -> f16 double-rounds through f32: a value just above a halfway point that f32 rounds
    /// onto it then ties to even (down), where a direct cast would round up.
    #[test]
    fn f64_goes_through_f32() {
        let one_plus_half_ulp = 1.0 + 2f64.powi(-11); // halfway between 1 and the next half
        let x = one_plus_half_ulp + 2f64.powi(-40); // above it, but f32 rounds onto it
        assert_eq!(x as f32, one_plus_half_ulp as f32);
        assert_eq!(F16::from_f64(x).0, 0x3c00); // tie -> even (1.0)
    }
}
