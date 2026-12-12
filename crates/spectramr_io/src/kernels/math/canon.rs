//! The one NaN byte the plane writes: every op stores `f32::NAN` / `f64::NAN` (positive quiet,
//! no payload) wherever its output is NaN, on the host and on the device (`RT_NAN_F/D` in
//! `fconst.cuh`). NaN propagation keeps an operand's payload on x86 and writes a default NaN on
//! aarch64 and CUDA, so only positions plus one canonical byte are portable.
//!
//! [`canon`] / [`Elem::canon`] are the per-value form for an op's own final write;
//! [`canonical_nan`] is the epilogue for a cache-sized piece just written, or for an output an op
//! did not write lane by lane (a library FFT). A lane an op only moves keeps its bytes.

use num_complex::Complex;

use super::Real;
use super::elem::Elem;
use crate::core::half::{BF16, F16};

/// `f32::NAN` as binary16 and as bfloat16: the held halves' one NaN byte.
pub const F16_NAN: F16 = F16(0x7e00);
pub const BF16_NAN: BF16 = BF16(0x7fc0);

/// `x`, with any NaN replaced by the canonical one.
#[inline(always)]
pub fn canon<T: Real>(x: T) -> T {
    if x.is_nan() { T::NAN } else { x }
}

/// `z` with each NaN part canonical.
#[inline(always)]
pub fn canon_c<T: Real>(z: Complex<T>) -> Complex<T> {
    Complex::new(canon(z.re), canon(z.im))
}

/// `x`, a NaN replaced by [`F16_NAN`].
#[inline(always)]
pub fn canon_f16(x: F16) -> F16 {
    if x.is_nan() { F16_NAN } else { x }
}

/// `x`, a NaN replaced by [`BF16_NAN`].
#[inline(always)]
pub fn canon_bf16(x: BF16) -> BF16 {
    if x.to_f32().is_nan() { BF16_NAN } else { x }
}

/// Every NaN of `out` (each part of a complex one) replaced by the canonical one, in place.
pub fn canonical_nan<E: Elem>(out: &mut [E]) {
    for v in out {
        *v = v.canon();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_nan_becomes_the_rust_constant_and_nothing_else_moves() {
        let pats = [
            0x7fc1_2345u32,
            0xffc0_0001,
            0x7f80_0001,
            0xffc0_0000,
            0x7fc0_0000,
        ];
        let mut v: Vec<f32> = pats.iter().map(|&p| f32::from_bits(p)).collect();
        v.extend([0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY, 1e-45, -3.5]);
        let keep: Vec<u32> = v[5..].iter().map(|x| x.to_bits()).collect();
        canonical_nan(&mut v);
        assert!(v[..5].iter().all(|x| x.to_bits() == 0x7fc0_0000));
        assert_eq!(v[5..].iter().map(|x| x.to_bits()).collect::<Vec<_>>(), keep);
        let mut d = [
            f64::from_bits(0xfff8_0000_0000_0001),
            f64::from_bits(0x7ff0_0000_0000_0001),
        ];
        canonical_nan(&mut d);
        assert!(d.iter().all(|x| x.to_bits() == 0x7ff8_0000_0000_0000));
        let mut c = [Complex::new(f32::from_bits(0xffc0_0001), 2.0)];
        canonical_nan(&mut c);
        assert_eq!((c[0].re.to_bits(), c[0].im), (0x7fc0_0000, 2.0));
        assert_eq!(
            F16::from_f32(f32::NAN),
            F16_NAN,
            "F16_NAN is f32::NAN rounded"
        );
        assert_eq!(BF16_NAN.to_f32().to_bits(), f32::NAN.to_bits());
        for (h, want) in [
            (0x7c01, 0x7e00),
            (0xfe00, 0x7e00),
            (0x7c00, 0x7c00),
            (0x3c00, 0x3c00),
        ] {
            assert_eq!(canon_f16(F16(h)).0, want);
        }
        for (h, want) in [
            (0x7f81, 0x7fc0),
            (0xffc0, 0x7fc0),
            (0x7f80, 0x7f80),
            (0x3f80, 0x3f80),
        ] {
            assert_eq!(canon_bf16(BF16(h)).0, want);
        }
    }
}
