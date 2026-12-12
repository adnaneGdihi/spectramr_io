//! The one NaN byte the plane writes: every op stores `f32::NAN` / `f64::NAN` (positive quiet,
//! no payload) wherever its output is NaN, on the host and on the device (`RT_NAN_F/D` in
//! `fconst.cuh`). NaN propagation keeps an operand's payload on x86 and writes a default NaN on
//! aarch64 and CUDA, so only positions plus one canonical byte are portable.
//!
//! `Real::canon` is the per-value form for an op's own final write; `canonical_nan` is the
//! epilogue for an output an op did not write lane by lane (a library FFT, a bulk copy).

use num_complex::Complex;

use super::Real;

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

/// Every NaN of `out` replaced by the canonical one, in place.
pub fn canonical_nan<T: Real>(out: &mut [T]) {
    for v in out {
        *v = canon(*v);
    }
}

/// [`canonical_nan`] over the parts of a complex output.
pub fn canonical_nan_c<T: Real>(out: &mut [Complex<T>]) {
    for z in out {
        *z = canon_c(*z);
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
        canonical_nan_c(&mut c);
        assert_eq!((c[0].re.to_bits(), c[0].im), (0x7fc0_0000, 2.0));
    }
}
