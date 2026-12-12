//! Orthogonality of `Eigh::top_subspace`'s rows on the ESPIRiT bench's calibration Gram (random
//! complex k-space, kernel 5, ACS 24 for C <= 16 and 34 above): classical Gram-Schmidt (CGS2, the
//! production path) beside the modified Gram-Schmidt it replaced. Run with `--nocapture` to read
//! the numbers.

use super::super::super::rng::Stream;
use super::eigh::{C64, Eigh, MGS};

/// `A^H A / P` over every `k x k` patch of a `c x acs x acs` random complex window.
fn bench_gram(c: usize, acs: usize, k: usize, seed: u64) -> (Vec<C64>, usize) {
    let mut z = vec![0f64; 2 * c * acs * acs];
    Stream::from_seed(seed).fill_normal_f64(0, &mut z).unwrap();
    let x = |ch: usize, y: usize, w: usize| {
        let e = 2 * ((ch * acs + y) * acs + w);
        C64::new(z[e], z[e + 1])
    };
    let (n, side) = (k * k * c, acs + 1 - k);
    let mut a = vec![C64::default(); n * n];
    let mut row = vec![C64::default(); n];
    for py in 0..side {
        for px in 0..side {
            for (q, r) in row.iter_mut().enumerate() {
                let (ki, ch) = (q / c, q % c);
                *r = x(ch, py + ki / k, px + ki % k);
            }
            for i in 0..n {
                for j in 0..n {
                    a[i * n + j] += row[i].conj() * row[j];
                }
            }
        }
    }
    let p = (side * side) as f64;
    a.iter_mut().for_each(|v| *v /= p);
    (a, n)
}

/// `(max |Q Q^H - I|, ||Q Q^H - I||_F)` of the `keep` rows.
fn loss(rows: &[C64], keep: usize, n: usize) -> (f64, f64) {
    let (mut mx, mut fro) = (0f64, 0f64);
    for a in 0..keep {
        for b in 0..keep {
            let g: C64 = (0..n)
                .map(|i| rows[a * n + i] * rows[b * n + i].conj())
                .sum();
            let d = (g - C64::new(f64::from(u8::from(a == b)), 0.0)).norm();
            mx = mx.max(d);
            fro += d * d;
        }
    }
    (mx, fro.sqrt())
}

#[test]
fn top_subspace_rows_stay_orthonormal_under_cgs2_as_under_mgs() {
    for (c, acs) in [(8, 24), (16, 24), (32, 34)] {
        let (a, n) = bench_gram(c, acs, 5, c as u64);
        let mut got = Vec::new();
        for mgs in [false, true] {
            MGS.with(|m| m.set(mgs));
            let mut rows = Vec::new();
            let (_, keep) = Eigh::new(n).top_subspace(&a, 0.02, n, &mut rows).unwrap();
            let (mx, fro) = loss(&rows, keep, n);
            eprintln!(
                "C={c} n={n} keep={keep} {}: max |QQ^H-I| {mx:.3e}, ||QQ^H-I||_F {fro:.3e}",
                if mgs { "MGS " } else { "CGS2" }
            );
            got.push(fro);
        }
        MGS.with(|m| m.set(false));
        assert!(got.iter().all(|&f| f < 1e-11), "C={c}: {got:?}");
    }
}
