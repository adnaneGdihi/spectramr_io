//! `powpos`'s fast path: its tables are their definitions, and `pow_row` with it is bitwise the
//! exact per-lane definition (`pow_slow`) on a sweep, and exhaustively over every float32 `x`
//! for a handful of exponents (ignored: a CPU job, `-c 12`).

use super::powpos::{pow_fast, pow_fast_fma, pow_row, pow_row_with, pow_slow};
use super::powpos_tab::{PF_EXP2, PF_INV, PF_LNC};

fn round29(v: f64) -> f64 {
    let drop = 24;
    let (b, half, mask) = (v.to_bits(), 1u64 << (drop - 1), (1u64 << drop) - 1);
    let (low, mut kept) = (b & mask, b & !mask);
    if low > half || (low == half && (kept >> drop) & 1 == 1) {
        kept += 1 << drop;
    }
    f64::from_bits(kept)
}

#[test]
fn the_fast_tables_are_their_definitions() {
    for i in 0..128 {
        let inv = round29(1.0 / (1.0 + (i as f64 + 0.5) / 128.0));
        assert_eq!(PF_INV[i], inv.to_bits(), "inv {i}");
        assert_eq!(PF_LNC[i], (-inv.ln()).to_bits(), "lnc {i}");
    }
    for (j, &t) in PF_EXP2.iter().enumerate() {
        assert_eq!(t, 2f64.powf(j as f64 / 64.0).to_bits(), "exp2 {j}");
    }
    let cu = include_str!("../../backend/cuda/runtime/powpos_tab.cuh");
    let hex: Vec<u64> = cu
        .split("0x")
        .skip(1)
        .map(|h| u64::from_str_radix(&h[..16], 16).expect("hex"))
        .collect();
    let rs: Vec<u64> = PF_INV
        .iter()
        .chain(&PF_LNC)
        .chain(&PF_EXP2)
        .copied()
        .collect();
    assert_eq!(hex, rs, "powpos_tab.cuh is not powpos_tab.rs");
}

/// `(lanes that differ from pow_slow, lanes the fast path refused)` over `x`.
/// Lanes of `pow_row` (the fma clone on an fma CPU) and of the non-fma row that differ from the
/// exact definition, and lanes `pow_fast` declines.
fn sweep(x: &[f32], g: f32) -> (usize, usize) {
    let (mut out, mut plain) = (vec![0f32; x.len()], vec![0f32; x.len()]);
    pow_row(x, g, &mut out);
    pow_row_with::<false>(x, g, &mut plain);
    let mut bad = 0;
    let mut slow = 0;
    for ((&v, &o), &q) in x.iter().zip(&out).zip(&plain) {
        let want = pow_slow(v, g).to_bits();
        bad += usize::from(o.to_bits() != want) + usize::from(q.to_bits() != want);
        slow += usize::from(!(v > 0.0 && v < f32::INFINITY && pow_fast(v, f64::from(g)).1));
    }
    (bad, slow)
}

const GS: [f32; 8] = [0.7, 1.6, -1.3, 2.4, 0.37, -0.05, 9.0, 1e4];

/// The fma fast path, called directly (libm `fma` off an fma target), accepts only exact lanes.
#[test]
fn the_fma_fast_path_accepts_only_the_exact_rounding() {
    for g in GS {
        for b in (0x0080_0000u32..0x7f80_0000).step_by(4093) {
            let x = f32::from_bits(b);
            let (v, ok) = pow_fast_fma(x, f64::from(g));
            assert!(
                !ok || v.to_bits() == pow_slow(x, g).to_bits(),
                "g {g} x {x:e}"
            );
        }
    }
}

#[test]
fn pow_row_with_the_fast_path_is_the_exact_definition_on_a_sweep() {
    let mut s = 0x2545_f491_4f6c_dd1du64;
    let x: Vec<f32> = (0..1 << 18)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            f32::from_bits((s >> 32) as u32)
        })
        .collect();
    for g in GS {
        let (bad, slow) = sweep(&x, g);
        eprintln!("g {g}: {slow} of {} lanes slow", x.len());
        assert_eq!(bad, 0, "g {g}");
    }
}

/// Every float32 x (2^32 lanes) for each exponent, on all cores.
#[test]
#[ignore]
fn pow_row_with_the_fast_path_is_the_exact_definition_on_every_float32() {
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    for g in [0.7f32, 1.6, -1.3, 2.4, 0.37] {
        let parts: Vec<(usize, usize)> = std::thread::scope(|sc| {
            let span = (1u64 << 32).div_ceil(threads as u64);
            let hs: Vec<_> = (0..threads as u64)
                .map(|t| {
                    sc.spawn(move || {
                        let (lo, hi) = (t * span, ((t + 1) * span).min(1 << 32));
                        let mut tot = (0, 0);
                        let mut at = lo;
                        while at < hi {
                            let end = (at + (1 << 20)).min(hi);
                            let x: Vec<f32> = (at..end).map(|b| f32::from_bits(b as u32)).collect();
                            let (b, s) = sweep(&x, g);
                            tot = (tot.0 + b, tot.1 + s);
                            at = end;
                        }
                        tot
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().expect("worker")).collect()
        });
        let (bad, slow) = parts.iter().fold((0, 0), |a, p| (a.0 + p.0, a.1 + p.1));
        eprintln!("g {g}: every float32: {bad} differ, {slow} slow lanes (incl. non-positive)");
        assert_eq!(bad, 0, "g {g}");
    }
}

/// Timing, not a check: pow_row (fast path) against glibc's per-element powf at B = 1/8/32
/// volumes of 256x256x96, positive inputs as gamma sees them.
#[test]
#[ignore]
fn pow_row_fast_timing() {
    for b in [1usize, 8, 32] {
        let n = b * 256 * 256 * 96;
        let x: Vec<f32> = (0..n).map(|i| 0.05 + (i % 9973) as f32 * 1e-4).collect();
        let mut o = vec![0f32; n];
        let mut time = |f: &mut dyn FnMut(&mut [f32])| {
            let mut t: Vec<f64> = (0..8)
                .map(|_| {
                    let t0 = std::time::Instant::now();
                    f(&mut o);
                    t0.elapsed().as_secs_f64() * 1e3
                })
                .skip(1)
                .collect();
            t.sort_by(f64::total_cmp);
            t[t.len() / 2]
        };
        let fast = time(&mut |o| pow_row(&x, 0.7, o));
        let slow = time(&mut |o| {
            o.iter_mut()
                .zip(&x)
                .for_each(|(o, &v)| *o = pow_slow(v, 0.7))
        });
        let glibc = time(&mut |o| o.iter_mut().zip(&x).for_each(|(o, &v)| *o = v.powf(0.7)));
        eprintln!(
            "B={b}: pow_row {fast:.2} ms, exact per lane {slow:.2} ms, glibc powf {glibc:.2} ms"
        );
    }
}
