//! The one `acos` owner: libm's FreeBSD port (`e_acos.c`), pure Rust, so the bytes do not depend
//! on the platform libm. Single precision rounds the double result once, which is far closer to
//! correctly rounded than the single-precision port. `backend/cuda/runtime/acos.cu` is its device
//! twin, the same IEEE operations in the same order (bitwise under the NVRTC flags).

/// `acos` in single precision: the double result rounded once.
#[inline]
pub fn acos_f32(x: f32) -> f32 {
    libm::acos(f64::from(x)) as f32
}

/// `acos` in double precision (< 1 ulp).
#[inline]
pub fn acos_f64(x: f64) -> f64 {
    libm::acos(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_ends_and_the_branches_are_libms() {
        assert_eq!(acos_f32(1.0).to_bits(), 0);
        assert_eq!(acos_f32(-1.0), std::f32::consts::PI);
        assert!(acos_f32(1.5).is_nan() && acos_f64(f64::NAN).is_nan());
        for x in [-0.9f32, -0.3, 0.0, 0.3, 0.9] {
            assert!((acos_f32(x) - x.acos()).abs() <= 2.0 * f32::EPSILON);
            let d = f64::from(x);
            assert!((acos_f64(d) - d.acos()).abs() <= 4.0 * f64::EPSILON);
        }
    }

    /// The move from the platform libm, printed for REPIN.md: every `SPECTRAMR_ACOS_STEP`-th f32
    /// in `[-1, 1]` (1 = all of them) and as many f64 draws.
    #[test]
    fn within_one_ulp_of_the_platform_libm() {
        let step: u32 = std::env::var("SPECTRAMR_ACOS_STEP")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(4099);
        let (mut n, mut moved, mut worst) = (0u64, 0u64, 0i64);
        let mut b = 0u32;
        while b <= 0x3f80_0000 {
            for sign in [0, 0x8000_0000] {
                let x = f32::from_bits(b | sign);
                let (o, p) = (acos_f32(x).to_bits(), x.acos().to_bits());
                n += 1;
                if o != p {
                    moved += 1;
                    let d = (i64::from(o) - i64::from(p)).abs();
                    worst = worst.max(d);
                    if d > 1 {
                        println!(
                            "ACOS f32 over 1 ulp: x={x:e} bits={:#010x} by {d}",
                            x.to_bits()
                        );
                    }
                }
            }
            b += step;
        }
        println!("ACOS f32 n={n} moved={moved} max_ulp={worst}");
        let (mut moved64, mut worst64, mut z) = (0u64, 0i64, 0x9e37_79b9_7f4a_7c15u64);
        let draws = (0x3f80_0000 / u64::from(step)).max(1);
        for _ in 0..draws {
            z = z
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let x = (z >> 11) as f64 / (1u64 << 52) as f64 - 1.0;
            let (o, p) = (acos_f64(x).to_bits() as i64, x.acos().to_bits() as i64);
            if o != p {
                moved64 += 1;
                worst64 = worst64.max((o - p).abs());
            }
        }
        println!("ACOS f64 n={draws} moved={moved64} max_ulp={worst64}");
        assert!(worst <= 1 && worst64 <= 1);
    }
}
