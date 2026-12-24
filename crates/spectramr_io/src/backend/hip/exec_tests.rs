//! Kernels run on the HIP runtime `SPECTRAMR_HIP` names, against values computed here. Skipped
//! without one. A chipStar build on a CPU OpenCL runtime (pocl) is enough, and its warp size (32 or
//! 64) picks which kind of wave is tested; it says nothing about a GPU's speed or its driver.

use super::opened_for_tests;
use crate::backend::cuda::eigh_jacobi::eigh;
use crate::backend::cuda::runtime::common::grid_1to1;
use crate::backend::cuda::runtime::driver::driver;
use crate::backend::cuda::runtime::rt::{Arg, Launch, Module};

static PROBE: Module = Module {
    name: "exec_probe.cu",
    source: concat!(
        include_str!("../cuda/runtime/fconst.cuh"),
        include_str!("../cuda/runtime/hypot64.cu"),
        include_str!("../cuda/runtime/warp.cu"),
        include_str!("exec_probe.cu")
    ),
    kernels: &[
        "probe_warp",
        "probe_atomics",
        "probe_barrier",
        "probe_hypot",
    ],
};

const THREADS: usize = 128;

fn probe() -> Option<Launch> {
    if !opened_for_tests() {
        eprintln!("SKIPPED: SPECTRAMR_HIP names no HIP runtime");
        return None;
    }
    Some(Launch::new(&PROBE, 0, 0).unwrap())
}

fn up<T: Copy>(l: &Launch, v: &[T]) -> u64 {
    let at = driver().allocate(std::mem::size_of_val(v)).unwrap();
    l.upload(at, v).unwrap();
    at
}

#[test]
fn a_wave_is_warps_of_32_lanes() {
    let Some(l) = probe() else { return };
    let out = up(&l, &[0u32; 16 * 2 * THREADS]);
    let block = THREADS as u32;
    l.run("probe_warp", (2, 1), block, &mut [Arg::P(out)])
        .unwrap();
    let got: Vec<u32> = l.read(out, 16 * 2 * THREADS).unwrap();
    for (i, r) in got.as_chunks::<16>().0.iter().enumerate() {
        let t = (i % THREADS) as u32;
        let (lane, base) = (t % 32, t - t % 32);
        let bits = |f: &dyn Fn(u32) -> bool| (0..32).filter(|&k| f(base + k)).map(|k| 1 << k).sum();
        let quad = t - t % 4;
        let next = |last: u32| 1000 + if t % (last + 1) == last { t } else { t + 1 };
        let want: [u32; 10] = [
            lane,
            u32::MAX,
            bits(&|k| k % 3 == 0),
            u32::from((quad..quad + 4).any(|k| k % 32 == 5)),
            u32::from(base < 32),
            1000 + base + 3,
            next(31),
            1000 + if lane == 0 { t } else { t - 1 },
            (base..base + 32).sum(),
            next(3),
        ];
        assert_eq!(r[1..11], want, "thread {t} on waves of {}", r[0]);
    }
    eprintln!("RAN on waves of {} lanes", got[0]);
}

#[test]
fn warp_combined_atomics_count_every_lane_once() {
    let Some(l) = probe() else { return };
    let mut init = [0u32; 9];
    init[1] = u32::MAX;
    let out = up(&l, &init);
    let n = 3 * THREADS as u32;
    l.run("probe_atomics", (3, 1), THREADS as u32, &mut [Arg::P(out)])
        .unwrap();
    let mut want = vec![n + 6, 7, (1 << 30) - 1, n.div_ceil(3)];
    want.extend((0..5).map(|k| (0..n).filter(|i| i % 5 == k && i % 2 == 0).count() as u32));
    assert_eq!(l.read::<u32>(out, 9).unwrap(), want);
}

#[test]
fn a_warp_barrier_orders_shared_memory() {
    let Some(l) = probe() else { return };
    let out = up(&l, &[0u32; THREADS]);
    l.run("probe_barrier", (1, 1), THREADS as u32, &mut [Arg::P(out)])
        .unwrap();
    let mut want: Vec<u32> = (0..THREADS as u32).collect();
    for k in 0..16 {
        let s: Vec<u32> = want.iter().map(|v| v.wrapping_mul(3) + 1).collect();
        let near = |t: usize| (t & !31) | ((t + 1) & 31);
        want = (0..THREADS).map(|t| s[near(t)].wrapping_add(k)).collect();
    }
    assert_eq!(l.read::<u32>(out, THREADS).unwrap(), want);
}

/// Correctly rounded on both sides, so the bits agree; half the pairs reach the 128-bit midpoint
/// comparison (`x = m 2^27`, `y` small, or Pythagorean ties).
#[test]
fn hypot_has_the_hosts_bits() {
    let Some(l) = probe() else { return };
    let mut a = vec![3.0, 0.0, f64::MAX, 5e-324, f64::INFINITY, 1e-310, 1.5];
    let mut b = vec![4.0, -2.0, f64::MAX, 5e-324, f64::NAN, 3e-311, 1.5];
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    let mut word = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    for k in 0..20_000u64 {
        let x = f64::from_bits((1023 << 52) | (word() >> 12));
        let y = f64::from_bits((1023 << 52) | (word() >> 12));
        // Subnormal results always take the exact path.
        let scale = if k % 2 == 0 { 2f64.powi(-1024) } else { 1.0 };
        a.push(x * scale);
        b.push(y * scale * 2f64.powi(-((k % 30) as i32)));
    }
    let n = a.len();
    let out = up(&l, &vec![0f64; n]);
    let args = &mut [Arg::P(up(&l, &a)), Arg::P(up(&l, &b)), Arg::P(out)];
    let mut args = args.to_vec();
    args.push(Arg::U(n as u32));
    l.run("probe_hypot", (grid_1to1(n), 1), 256, &mut args)
        .unwrap();
    let got: Vec<f64> = l.read(out, n).unwrap();
    for i in 0..n {
        let want = crate::kernels::math::exact::hypot(a[i], b[i]);
        let same = got[i].to_bits() == want.to_bits() || (got[i].is_nan() && want.is_nan());
        assert!(
            same,
            "hypot({:e}, {:e}) = {:e}, host {want:e}",
            a[i], b[i], got[i]
        );
    }
}

/// `eigh_jacobi.cu`, the kernel that needs a warp most (one matrix per 4 to 32 lanes): `A v = w v`
/// and `v` unitary, for each of its sizes. Each block is full of one matrix, so its lanes stay
/// together: OpenCL leaves a subgroup operation that some lanes skip undefined, and pocl breaks it.
#[test]
fn the_jacobi_eigh_diagonalises() {
    let Some(l) = probe() else { return };
    for (n, batch) in [(2usize, 32), (4, 32), (7, 16), (16, 4), (31, 2)] {
        let mut a = vec![[0f64; 2]; batch * n * n];
        for a in a.chunks_exact_mut(n * n) {
            for i in 0..n {
                for j in 0..=i {
                    let x = ((i * 31 + j * 17 + n) as f64).sin();
                    let y = ((i * 7 + j * 41 + n) as f64).cos();
                    a[i * n + j] = [x, if i == j { 0.0 } else { y }];
                    a[j * n + i] = [x, if i == j { 0.0 } else { -y }];
                }
            }
        }
        let (da, dw) = (up(&l, &a), up(&l, &vec![0f64; batch * n]));
        let dv = up(&l, &a);
        eigh(true, (0, 0), da, dw, dv, batch, n).unwrap();
        let w: Vec<f64> = l.read(dw, batch * n).unwrap();
        let v: Vec<[f64; 2]> = l.read(dv, batch * n * n).unwrap();
        let mut worst = 0f64;
        for m in 0..batch {
            let at = m * n * n;
            for (k, i) in (0..n).flat_map(|k| (0..n).map(move |i| (k, i))) {
                let (mut re, mut im) = (0.0, 0.0);
                let (mut ur, mut ui) = (if i == k { -1.0 } else { 0.0 }, 0.0);
                for j in 0..n {
                    let ([p, q], [x, y]) = (a[at + i * n + j], v[at + j * n + k]);
                    re += p * x - q * y;
                    im += p * y + q * x;
                    let [r, s] = v[at + j * n + i];
                    ur += r * x + s * y;
                    ui += r * y - s * x;
                }
                let [x, y] = v[at + i * n + k];
                let e = w[m * n + k];
                worst = worst.max((re - e * x).hypot(im - e * y)).max(ur.hypot(ui));
            }
            assert!(w[m * n..(m + 1) * n].is_sorted(), "n {n}: {w:?}");
        }
        assert!(worst < 1e-13 * n as f64, "n {n}: residual {worst:e}");
    }
}

#[test]
fn a_wrong_argument_list_is_refused() {
    let Some(l) = probe() else { return };
    let e = l.run("probe_warp", (1, 1), 32, &mut [Arg::U(1)]);
    let e = e.unwrap_err().to_string();
    assert!(
        e.contains("argument 0 is 4 bytes, the kernel declares 8"),
        "{e}"
    );
    let mut few = [Arg::P(0), Arg::P(0)];
    let e = l.run("probe_hypot", (1, 1), 32, &mut few);
    let e = e.unwrap_err().to_string();
    assert!(e.contains("takes 4 arguments, the launch passes 2"), "{e}");
}
