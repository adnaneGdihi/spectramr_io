//! The three-pass `log_rescale` against the former fused loop, kept here verbatim as the
//! definition: every element bitwise, over both layouts, both directions, pass-cut lengths, the
//! `eps` floor and thread counts, with planted one-rounding near misses that the comparison sees.

use super::super::math::Real;
use super::super::math::elementwise::clamp;
use super::map::log_rescale;

/// The fused loop `log_rescale` ran before the passes, one thread.
fn fused<T: Real>(x: &[T], out: &mut [T], post: usize, eps: f64, inverse: Option<f64>) {
    let e = T::from_f64(eps);
    let ceil = inverse.map(T::from_f64);
    let factor = |m: T| {
        let f = match ceil {
            Some(c) => clamp(m, None, Some(c)).exp_m1(),
            None => T::ln_1p(m),
        };
        f / clamp(m, Some(e), None)
    };
    let stride = post.max(1);
    for (g, o) in out.chunks_exact_mut(2 * stride).enumerate() {
        let s = &x[g * 2 * stride..(g + 1) * 2 * stride];
        for j in 0..stride {
            let (re, im) = (s[j], s[stride + j]);
            let m = if post == 0 {
                T::hypot(re, im)
            } else {
                (re * re + im * im + e).sqrt()
            };
            let k = factor(m);
            if post == 0 {
                // torch's complex-by-real product (`CStep::Mul`): inf * 0 reaches the partner part.
                o[0] = re * k - im * T::ZERO;
                o[1] = re * T::ZERO + im * k;
            } else {
                o[j] = re * k;
                o[stride + j] = im * k;
            }
        }
    }
}

/// Signed values over twelve decades, zeros and values under `eps`, from a fixed LCG.
fn data<T: Real>(n: usize) -> Vec<T> {
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    (0..n)
        .map(|i| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = (s >> 11) as f64 / (1u64 << 53) as f64;
            let v = 10f64.powf(12.0 * u - 6.0) * if s & 1 == 0 { 1.0 } else { -1.0 };
            T::from_f64(match i % 97 {
                0 => 0.0,
                1 => -0.0,
                2 => 3e-9,
                _ => v,
            })
        })
        .collect()
}

fn same_bits<T: Real>(a: &[T], b: &[T]) -> Option<usize> {
    let bits = |v: T| v.to_f64().to_bits();
    (a.len() != b.len())
        .then_some(0)
        .or_else(|| a.iter().zip(b).position(|(&p, &q)| bits(p) != bits(q)))
}

/// `(pre, post)` shapes: interleaved lengths and stacked strides around the pass length.
const SHAPES: [(usize, usize); 10] = [
    (1, 0),
    (255, 0),
    (257, 0),
    (1031, 0),
    (1, 1),
    (3, 7),
    (2, 255),
    (2, 256),
    (3, 257),
    (2, 3 * 256 + 5),
];

fn check<T: Real>() {
    for (pre, post) in SHAPES {
        let n = 2 * pre * post.max(1);
        let x = data::<T>(n);
        for eps in [1e-8, 1e-2] {
            for inv in [None, Some(30.0), Some(0.5)] {
                let mut want = vec![T::ZERO; n];
                fused(&x, &mut want, post, eps, inv);
                for t in [1, 3] {
                    let mut got = vec![T::NAN; n];
                    let p = if post == 0 { 0 } else { pre };
                    log_rescale(&x, &mut got, p, post, eps, inv, t).unwrap();
                    let at = same_bits(&got, &want);
                    assert_eq!(at, None, "({pre}, {post}) eps {eps} {inv:?} t {t}");
                }
            }
        }
    }
}

#[test]
fn passes_are_the_fused_loop_bitwise_in_f32_and_f64() {
    check::<f32>();
    check::<f64>();
}

#[test]
fn non_finite_pairs_give_nan_where_the_fused_loop_does() {
    let v = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.0,
        1.0,
        f32::MAX,
    ];
    let x: Vec<f32> = v
        .iter()
        .flat_map(|&a| v.iter().flat_map(move |&b| [a, b]))
        .collect();
    for (pre, post) in [(0, 0), (x.len() / 2, 1)] {
        for inv in [None, Some(30.0)] {
            let (mut want, mut got) = (vec![0f32; x.len()], vec![0f32; x.len()]);
            fused(&x, &mut want, post, 1e-8, inv);
            log_rescale(&x, &mut got, pre, post, 1e-8, inv, 1).unwrap();
            for (g, w) in got.iter().zip(&want) {
                // NaN sign and payload are unspecified for float arithmetic, so only the class is compared.
                assert!(
                    g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan()),
                    "{g} {w}"
                );
            }
        }
    }
}

#[test]
fn planted_one_rounding_differences_turn_the_comparison_red() {
    let (pre, post) = (2, 3 * 256 + 5);
    let x = data::<f32>(2 * pre * post);
    let mut got = vec![0f32; x.len()];
    log_rescale(&x, &mut got, pre, post, 1e-8, None, 1).unwrap();
    // Each plant changes one rounding: the magnitude without `eps`, or the factor as a reciprocal;
    // the unplanted control must match.
    for (no_eps, recip) in [(false, false), (true, false), (false, true)] {
        let mut planted = vec![0f32; x.len()];
        for (g, o) in planted.chunks_exact_mut(2 * post).enumerate() {
            let s = &x[g * 2 * post..(g + 1) * 2 * post];
            for j in 0..post {
                let (re, im) = (s[j], s[post + j]);
                let m = (re * re + im * im + if no_eps { 0.0 } else { 1e-8 }).sqrt();
                let d = m.max(1e-8);
                let f = <f32 as Real>::ln_1p(m);
                let k = if recip { f * (1.0 / d) } else { f / d };
                o[j] = re * k;
                o[post + j] = im * k;
            }
        }
        let planted_any = no_eps || recip;
        let differs = same_bits(&got, &planted).is_some();
        assert_eq!(differs, planted_any, "plant {no_eps} {recip}");
    }
    let mut ulp = got.clone();
    ulp[x.len() - 1] = f32::from_bits(ulp[x.len() - 1].to_bits() + 1);
    assert!(same_bits(&got, &ulp).is_some(), "one ulp in the tail pass");
}

/// Timing, not a check: ns/pair of the interleaved `log_rescale`, one thread, 16 x 256 x 256
/// complex64 (run on both revisions to compare them).
#[test]
#[ignore]
fn log_rescale_interleaved_timing() {
    let x: Vec<f32> = (0..2usize << 20)
        .map(|i| ((i * 7919) % 20011) as f32 * 1e-3 - 10.0)
        .collect();
    let mut out = vec![0f32; x.len()];
    for inv in [None, Some(30.0)] {
        let mut t: Vec<f64> = (0..16)
            .map(|_| {
                let t0 = std::time::Instant::now();
                log_rescale(&x, &mut out, 0, 0, 1e-8, inv, 1).unwrap();
                t0.elapsed().as_secs_f64() * 1e9 / (x.len() / 2) as f64
            })
            .skip(1)
            .collect();
        t.sort_by(f64::total_cmp);
        let (med, lo, hi) = (t[t.len() / 2], t[0], t[t.len() - 1]);
        eprintln!("inverse {inv:?}: {med:.2} ns/pair (min {lo:.2}, max {hi:.2})");
    }
}
