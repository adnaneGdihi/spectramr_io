//! The proof run for `cmag`: both SIMD paths against the scalar `hypotf`, bit for bit, over
//! (a) every float32 exponent of one operand (subnormals included) with dense mantissas against a
//! set of second operands, and (b) 10^8 random pairs mixing subnormals, values near FLT_MAX,
//! equal components, signed zeros and Inf/NaN payloads. Ignored by default (about a minute in
//! release); run with `cargo test --release -- --ignored cmag_stress` on each CPU family.

use super::cmag::{magnitude_blocks, magnitude_f32};
use super::exact::hypotf;
use num_complex::Complex;

type C32 = Complex<f32>;
type Path = (&'static str, fn(&[C32], &mut [f32]));

/// Every implementation of `magnitude_f32` this CPU can run, by name.
fn paths() -> Vec<Path> {
    let mut p: Vec<Path> = vec![("dispatch", magnitude_f32), ("blocks", magnitude_blocks)];
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: AVX2 and FMA were just detected.
        p.push(("avx2_rsqrt", |z, d| unsafe {
            super::cmag_avx2::magnitude(z, d)
        }));
        p.push(("avx2_sqrt", |z, d| unsafe {
            super::cmag_avx2::magnitude_sqrt(z, d)
        }));
    }
    p
}

/// Mismatching elements of every path against `hypotf` over `z`.
fn mismatches(z: &[C32], a: &mut [f32], _: &mut [f32]) -> usize {
    let want: Vec<u32> = z.iter().map(|z| hypotf(z.re, z.im).to_bits()).collect();
    let mut bad = 0;
    for (name, f) in paths() {
        f(z, a);
        let n = a
            .iter()
            .zip(&want)
            .filter(|(a, w)| a.to_bits() != **w)
            .count();
        if n > 0 {
            let k = a
                .iter()
                .zip(&want)
                .position(|(a, w)| a.to_bits() != *w)
                .unwrap_or(0);
            eprintln!(
                "{name}: {n} differ, first {:?} got {:e} want {:e}",
                z[k],
                a[k],
                f32::from_bits(want[k])
            );
        }
        bad += n;
    }
    bad
}

/// Median ns per element of each path on a 16 x 320 x 320 plane set of finite data.
#[test]
#[ignore = "proof run: cargo test --release -- --ignored cmag_stress"]
fn cmag_stress_timing() {
    let mut rng = Rng(7);
    let z: Vec<C32> = (0..16 * 320 * 320)
        .map(|_| {
            let mut u = || (rng.next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
            C32::new(u(), u())
        })
        .collect();
    let mut d = vec![0f32; z.len()];
    for (name, f) in paths() {
        let mut t: Vec<f64> = (0..15)
            .map(|_| {
                let s = std::time::Instant::now();
                f(&z, &mut d);
                s.elapsed().as_secs_f64()
            })
            .skip(3)
            .collect();
        t.sort_by(f64::total_cmp);
        eprintln!(
            "TIMING {name:12} {:.3} ms  {:.3} ns/elem",
            t[t.len() / 2] * 1e3,
            t[t.len() / 2] * 1e9 / z.len() as f64
        );
    }
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// A float32 drawn from a mix of shapes.
    fn part(&mut self) -> f32 {
        let r = self.next();
        let sign = ((r >> 63) as u32) << 31;
        let bits = (r >> 8) as u32;
        f32::from_bits(
            sign | match r % 16 {
                0 => bits & 0x007f_ffff,                 // subnormal (or zero)
                1 => 0x7f00_0000 | (bits & 0x007f_ffff), // near FLT_MAX
                2 => 0,                                  // signed zero
                3 => 0x7f80_0000,                        // infinity
                4 => 0x7f80_0001 | (bits & 0x007f_ffff), // NaN, any payload
                5 => 0x0080_0000 | (bits & 0x00ff_ffff), // just above the normal minimum
                _ => bits & 0x7fff_ffff,                 // any finite or not, uniform bits
            },
        )
    }
}

#[test]
#[ignore = "proof run: cargo test --release -- --ignored cmag_stress"]
fn cmag_stress_exponent_sweep() {
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    let others: Vec<f32> = [
        0.0,
        -0.0,
        1.0,
        1e-45,
        1e-38,
        3.4e38,
        f32::INFINITY,
        f32::NAN,
    ]
    .into_iter()
    .chain((0..8).map(|_| rng.part()))
    .collect();
    let (mut z, mut bad) = (Vec::with_capacity(1 << 20), 0);
    let (mut a, mut b) = (vec![0f32; 1 << 20], vec![0f32; 1 << 20]);
    for e in 0u32..255 {
        for m in (0u32..1 << 23)
            .step_by(1 << 11)
            .flat_map(|m| [m, m | 1, m | 0x7ff])
        {
            let x = f32::from_bits((e << 23) | m);
            for &y in &others {
                z.extend([
                    C32::new(x, y),
                    C32::new(-y, x),
                    C32::new(x, x),
                    C32::new(x, -x * 0.75),
                ]);
            }
            if z.len() >= (1 << 20) - 64 {
                bad += mismatches(&z, &mut a, &mut b);
                z.clear();
            }
        }
    }
    bad += mismatches(&z, &mut a, &mut b);
    assert_eq!(bad, 0, "exponent sweep: {bad} elements differ from hypotf");
}

#[test]
#[ignore = "proof run: cargo test --release -- --ignored cmag_stress"]
fn cmag_stress_random_pairs() {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let n = 1usize << 20;
    let (mut z, mut a, mut b) = (vec![C32::default(); n], vec![0f32; n], vec![0f32; n]);
    let mut bad = 0;
    for round in 0..96 {
        for v in z.iter_mut() {
            let re = rng.part();
            let im = if rng.next().is_multiple_of(8) {
                re
            } else {
                rng.part()
            };
            *v = C32::new(re, im);
        }
        bad += mismatches(&z, &mut a, &mut b);
        assert_eq!(bad, 0, "round {round}: {bad} elements differ from hypotf");
    }
}
