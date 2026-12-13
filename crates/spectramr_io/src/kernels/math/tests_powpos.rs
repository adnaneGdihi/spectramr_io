//! `powpos` against float64 `powf` rounded to float32 (correctly rounded but for a midpoint tie,
//! which float64 resolves): within 1 ulp everywhere, equal on all but a tiny share.

use super::powpos::pow_pos;

fn ulps(a: f32, b: f32) -> u32 {
    (a.to_bits() as i64 - b.to_bits() as i64).unsigned_abs() as u32
}

#[test]
fn pow_pos_is_within_one_ulp_of_the_rounded_double_power() {
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    let (mut differ, mut n) = (0, 0);
    for g in [0.6f32, 0.83, 1.0, 1.17, 1.4, 2.0, -0.5] {
        for _ in 0..200_000 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let m = f32::from_bits((s >> 33) as u32 & 0x7f7f_ffff).max(1e-6);
            let want = f64::from(m).powf(f64::from(g)) as f32;
            let got = pow_pos(m, f64::from(g));
            if want.is_finite() {
                assert!(ulps(got, want) <= 1, "m {m:e} g {g}: {got:e} vs {want:e}");
                differ += usize::from(got != want);
            } else {
                assert_eq!(got, want);
            }
            n += 1;
        }
    }
    assert!(differ * 100_000 < n, "{differ} of {n} differ");
}

#[test]
fn pow_pos_exact_cases() {
    assert_eq!(pow_pos(1.0, 1.4), 1.0);
    assert_eq!(pow_pos(4.0, 0.5), 2.0);
    assert_eq!(pow_pos(2.0, 10.0), 1024.0);
    assert_eq!(pow_pos(1e-6, 1.0), 1e-6);
}

#[test]
fn pow_row_is_pow_pos_on_its_domain_and_powf_off_it() {
    let nan = f32::from_bits(0x7fc0_4321);
    let edge = [
        0.0,
        -0.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        nan,
        -nan,
        -2.5,
        1e-45,
        1e-40,
        f32::MAX,
        f32::MIN_POSITIVE,
        1.0,
        0.37,
    ];
    for g in [0.7f32, 1.6, -1.3, 2.4, 1e4, -1e4, 0.0, f32::NAN] {
        let mut out = [0f32; 13];
        super::powpos::pow_row(&edge, g, &mut out);
        for (&x, &o) in edge.iter().zip(&out) {
            let inside =
                x > 0.0 && x.is_finite() && (f64::from(g) * super::powpos::ln_f32(x)).abs() < 700.0;
            let want = if inside {
                pow_pos(x, f64::from(g))
            } else {
                x.powf(g)
            };
            assert_eq!(o.to_bits(), want.to_bits(), "x {x:e} g {g}");
        }
    }
}

/// The gamma owner's move against `powf` (glibc), the REPIN row for transforms' gamma.
#[test]
fn pow_row_moves_at_most_one_ulp_from_powf() {
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let (mut moved, mut worst, mut n) = (0usize, 0u32, 0usize);
    for g in [0.25f32, 0.6, 0.8, 1.2, 1.5, 2.2, 3.7, -0.7] {
        let x: Vec<f32> = (0..1 << 18)
            .map(|_| f32::from_bits((next() as u32 & 0x7fff_ffff) % 0x7f80_0000).max(1e-30))
            .collect();
        let mut out = vec![0f32; x.len()];
        super::powpos::pow_row(&x, g, &mut out);
        for (&v, &o) in x.iter().zip(&out) {
            let u = ulps(o, v.powf(g));
            moved += usize::from(u > 0);
            worst = worst.max(u);
            n += 1;
        }
    }
    eprintln!("pow_row vs powf: {moved} of {n} moved, max {worst} ulp");
    assert!(worst <= 1, "max {worst} ulp");
}

/// Timing, not a check: `pow_row` against the per-element `powf` it replaced in transforms' gamma.
#[test]
#[ignore]
fn pow_row_timing() {
    let x: Vec<f32> = (0..1 << 20).map(|i| 1e-3 + (i as f32) * 1e-6).collect();
    let time = |f: &mut dyn FnMut()| {
        let mut t: Vec<f64> = (0..16)
            .map(|_| {
                let t0 = std::time::Instant::now();
                f();
                t0.elapsed().as_secs_f64() * 1e3
            })
            .skip(1)
            .collect();
        t.sort_by(f64::total_cmp);
        t[t.len() / 2]
    };
    let (mut o1, mut o2) = (vec![0f32; x.len()], vec![0f32; x.len()]);
    let a = time(&mut || super::powpos::pow_row(&x, 1.7, &mut o1));
    let b = time(&mut || o2.iter_mut().zip(&x).for_each(|(o, &v)| *o = v.powf(1.7)));
    let moved = o1
        .iter()
        .zip(&o2)
        .filter(|(p, q)| p.to_bits() != q.to_bits())
        .count();
    eprintln!(
        "pow_row {a:.3} ms, powf {b:.3} ms over 2^20, x{:.2}, {moved} moved",
        b / a
    );
}
