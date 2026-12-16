//! MKL `cgemm`/`zgemm` mixing against the hand-written tiles, at measured tolerances, and its
//! independence from threads, layout and buffer alignment.

use super::super::linalg::mix::{mix_threads as mix_dispatch, mix_threads_native};
use super::super::linalg::{Planes, PlanesMut};
use super::tests_eigh::data;
use num_complex::Complex;

type MixFn<T> = fn(
    &[Complex<T>],
    bool,
    Planes<'_, T>,
    (usize, usize, usize),
    usize,
    PlanesMut<'_, T>,
    usize,
) -> super::super::super::core::error::Result<()>;

/// The dispatching mix with the MKL backend forced on this thread.
fn mix_threads<T: super::super::math::Real>(
    m: &[Complex<T>],
    per_slice: bool,
    x: Planes<'_, T>,
    shape: (usize, usize, usize),
    k: usize,
    y: PlanesMut<'_, T>,
    threads: usize,
) -> super::super::super::core::error::Result<()> {
    super::super::backend::scoped(true, || mix_dispatch(m, per_slice, x, shape, k, y, threads))
}

/// `max |y_mkl - y| / max |y|`, complex64. Spike `cgemm`: 2.9e-7 (15 x 15), 2.5e-7 (8 x 16).
const MIX_RTOL_F32: f32 = 6e-7;
/// The same in complex128, measured in this PR at 1.6e-16 (the spike timed `cgemm` only).
const MIX_RTOL_F64: f64 = 4e-16;

fn to_pairs<T: Copy>(x: &[Complex<T>], post: usize) -> Vec<T> {
    x.chunks_exact(post)
        .flat_map(|r| {
            r.iter()
                .map(|z| z.re)
                .chain(r.iter().map(|z| z.im))
                .collect::<Vec<_>>()
        })
        .collect()
}

fn from_pairs<T: Copy>(y: &[T], post: usize) -> Vec<Complex<T>> {
    y.chunks_exact(2 * post)
        .flat_map(|r| {
            let (re, im) = r.split_at(post);
            re.iter()
                .zip(im)
                .map(|(&a, &b)| Complex::new(a, b))
                .collect::<Vec<_>>()
        })
        .collect()
}

fn bits32(y: &[Complex<f32>]) -> Vec<u32> {
    y.iter()
        .flat_map(|z| [z.re.to_bits(), z.im.to_bits()])
        .collect()
}

fn bits64(y: &[Complex<f64>]) -> Vec<u64> {
    y.iter()
        .flat_map(|z| [z.re.to_bits(), z.im.to_bits()])
        .collect()
}

fn run<T: Copy + Default>(
    f: MixFn<T>,
    m: &[Complex<T>],
    per: bool,
    x: &[Complex<T>],
    s: (usize, usize, usize),
    k: usize,
    t: usize,
) -> Vec<Complex<T>> {
    let mut y = vec![Complex::new(T::default(), T::default()); s.0 * k * s.2];
    f(
        m,
        per,
        Planes::Complex(x),
        s,
        k,
        PlanesMut::Complex(&mut y),
        t,
    )
    .unwrap();
    y
}

#[test]
fn mkl_mix_matches_the_hand_written_on_the_spike_shapes() {
    for (k, c, post, per, seed) in [
        (16, 16, 102_400, false, 1),
        (8, 16, 102_400, false, 2),
        (4, 4, 65_536, false, 3),
        (15, 15, 20_000, true, 4),
    ] {
        let pre = if per { 3 } else { 1 };
        let x = data(pre * c * post, seed);
        let m = data(if per { pre * k * c } else { k * c }, seed + 10);
        let want = run(mix_threads_native, &m, per, &x, (pre, c, post), k, 4);
        let got = run(mix_threads, &m, per, &x, (pre, c, post), k, 4);
        let s = want
            .iter()
            .map(|v| crate::kernels::math::exact::cabs(*v))
            .fold(0f32, f32::max);
        let r = want
            .iter()
            .zip(&got)
            .map(|(a, b)| crate::kernels::math::exact::cabs(a - b))
            .fold(0f32, f32::max)
            / s;
        eprintln!("mix {k}x{c} by {c}x{post} (pre {pre}): max rel {r:.3e}");
        assert!(r <= MIX_RTOL_F32, "{r:e}");
    }
}

/// complex64 at every 8-byte offset of input and output within a cache line, both layouts and
/// several thread counts: bitwise one result (MKL's non-strict CBWR does not promise it).
#[test]
fn mkl_mix_complex64_is_independent_of_alignment_layout_and_threads() {
    for (k, c) in [(16, 16), (4, 4), (15, 15)] {
        let (pre, post) = (2, 9000);
        let (n, ny) = (pre * c * post, pre * k * post);
        let s = (pre, c, post);
        let x = data(n, 21);
        let m = data(k * c, 22);
        let want = bits32(&run(mix_threads, &m, false, &x, s, k, 1));
        for off in 0..8 {
            let mut moved = vec![Complex::default(); n + 8];
            moved[off..off + n].copy_from_slice(&x);
            let mut y = vec![Complex::<f32>::default(); ny + 8];
            let t = [1, 2, 3, 8][off % 4];
            let (xo, yo) = (&moved[off..off + n], &mut y[7 - off..7 - off + ny]);
            mix_threads(
                &m,
                false,
                Planes::Complex(xo),
                s,
                k,
                PlanesMut::Complex(yo),
                t,
            )
            .unwrap();
            assert_eq!(
                bits32(&y[7 - off..7 - off + ny]),
                want,
                "{k}x{c} offset {off}"
            );
        }
        let mut yp = vec![0f32; 2 * ny];
        let xp = to_pairs(&x, post);
        mix_threads(
            &m,
            false,
            Planes::Pairs(&xp),
            s,
            k,
            PlanesMut::Pairs(&mut yp),
            3,
        )
        .unwrap();
        assert_eq!(bits32(&from_pairs(&yp, post)), want, "{k}x{c} pairs");
    }
}

#[test]
fn mkl_mix_float64_pairs_threads_and_alignment() {
    let (pre, c, k, post) = (2, 6, 5, 9000);
    let s = (pre, c, post);
    let wide = |v: Vec<Complex<f32>>| -> Vec<Complex<f64>> {
        v.iter()
            .map(|z| Complex::new(z.re.into(), z.im.into()))
            .collect()
    };
    let (x, m) = (wide(data(pre * c * post, 5)), wide(data(pre * k * c, 6)));
    let want = run(mix_threads_native, &m, true, &x, s, k, 2);
    let first = run(mix_threads, &m, true, &x, s, k, 1);
    let sc = want
        .iter()
        .map(|v| crate::kernels::math::exact::cabs(*v))
        .fold(0f64, f64::max);
    let r = want
        .iter()
        .zip(&first)
        .map(|(a, b)| crate::kernels::math::exact::cabs(a - b))
        .fold(0f64, f64::max)
        / sc;
    eprintln!("mix float64: max rel {r:.3e}");
    assert!(r <= MIX_RTOL_F64, "{r:e}");
    for t in [2, 3, 8] {
        assert_eq!(
            bits64(&run(mix_threads, &m, true, &x, s, k, t)),
            bits64(&first),
            "threads {t}"
        );
    }
    for off in 1..4 {
        let mut moved = vec![Complex::default(); x.len() + off];
        moved[off..].copy_from_slice(&x);
        let got = run(mix_threads, &m, true, &moved[off..], s, k, 3);
        assert_eq!(bits64(&got), bits64(&first), "offset {off}");
    }
    let mut yp = vec![0f64; 2 * pre * k * post];
    let xp = to_pairs(&x, post);
    mix_threads(
        &m,
        true,
        Planes::Pairs(&xp),
        s,
        k,
        PlanesMut::Pairs(&mut yp),
        3,
    )
    .unwrap();
    assert_eq!(bits64(&from_pairs(&yp, post)), bits64(&first));
}
