//! `powpos`'s fast path: its tables are their definitions, and `pow_row` with it is bitwise the
//! exact per-lane definition (`pow_slow`) on a sweep, and exhaustively over every float32 `x`
//! for a handful of exponents (ignored: a CPU job, `-c 12`).

use super::powpos::{pow_fast, pow_row, pow_slow};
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
fn sweep(x: &[f32], g: f32) -> (usize, usize) {
    let mut out = vec![0f32; x.len()];
    pow_row(x, g, &mut out);
    let mut bad = 0;
    let mut slow = 0;
    for (&v, &o) in x.iter().zip(&out) {
        bad += usize::from(o.to_bits() != pow_slow(v, g).to_bits());
        slow += usize::from(!(v > 0.0 && v < f32::INFINITY && pow_fast(v, f64::from(g)).1));
    }
    (bad, slow)
}

const GS: [f32; 8] = [0.7, 1.6, -1.3, 2.4, 0.37, -0.05, 9.0, 1e4];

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

/// `pow_row` before its 64-element blocks: one refused lane reruns the whole row.
#[multiversion::multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn pow_row_whole(src: &[f32], g: f32, dst: &mut [f32]) {
    let gd = f64::from(g);
    let mut hard = false;
    for (o, &x) in dst.iter_mut().zip(src) {
        let ok = x > 0.0 && x < f32::INFINITY;
        let (v, fast) = pow_fast(if ok { x } else { 1.0 }, gd);
        hard |= !(ok & fast);
        *o = v;
    }
    if hard {
        for (o, &x) in dst.iter_mut().zip(src) {
            if !(x > 0.0 && x < f32::INFINITY && pow_fast(x, gd).1) {
                *o = pow_slow(x, g);
            }
        }
    }
}

/// Lengths and refused-lane positions around the block length, against the whole-row pass.
#[test]
fn blocks_of_pow_row_are_the_whole_row_bitwise() {
    for n in [0usize, 1, 63, 64, 65, 128, 200, 16384] {
        for hard in [usize::MAX, 0, 63, 64, 127, n.wrapping_sub(1)] {
            for bad in [0.0f32, -2.0, f32::NAN, f32::INFINITY, 1e-42] {
                let mut x: Vec<f32> = (0..n).map(|i| 0.05 + (i % 997) as f32 * 1e-3).collect();
                if let Some(v) = x.get_mut(hard) {
                    *v = bad;
                }
                let (mut a, mut b) = (vec![9f32; n], vec![9f32; n]);
                pow_row(&x, 0.7, &mut a);
                pow_row_whole(&x, 0.7, &mut b);
                let same = a.iter().zip(&b).all(|(a, b)| a.to_bits() == b.to_bits());
                assert!(same, "n {n}, lane {hard} = {bad}");
            }
        }
    }
}

/// Timing, not a check: ns/element of `pow_row` on 16 Ki chunks (`elementwise::CHUNK`) against
/// the whole-row pass, the two interleaved, at four densities of zero lanes.
#[test]
#[ignore]
fn pow_row_hard_lane_timing() {
    const N: usize = 1 << 14;
    for (what, every) in [
        ("no zero lane", usize::MAX),
        ("one zero lane per chunk", N),
        ("one in 1024", 1024),
        ("half, in runs of 128", 0),
    ] {
        let x: Vec<f32> = (0..64 * N)
            .map(|i| {
                let zero = if every == 0 {
                    (i / 128) % 2 == 0
                } else {
                    i % every == every / 2
                };
                if zero {
                    0.0
                } else {
                    0.05 + (i % 9973) as f32 * 1e-4
                }
            })
            .collect();
        let mut o = vec![0f32; x.len()];
        let mut t = [Vec::new(), Vec::new()];
        for _ in 0..16 {
            for (t, f) in t.iter_mut().zip([pow_row_whole, pow_row]) {
                let t0 = std::time::Instant::now();
                o.chunks_mut(N)
                    .zip(x.chunks(N))
                    .for_each(|(o, x)| f(x, 0.7, o));
                t.push(t0.elapsed().as_secs_f64() * 1e9 / x.len() as f64);
            }
        }
        let [whole, blocks] = t.map(|t| {
            let mut t = t[1..].to_vec();
            t.sort_by(f64::total_cmp);
            (t[t.len() / 2], t[0], t[t.len() - 1])
        });
        eprintln!(
            "{what}: ns/element median (min, max): whole row {whole:.2?}, blocks {blocks:.2?}"
        );
    }
}
