//! The radix `stats_at` and the read-only `stats_of` against a full sort, on arrays past its 4096-element cut-off: heavy ties,
//! both zeros, infinities, NaN, and every integer width.

use super::order::{Ordered, cmp, stats_at, stats_of};

fn lcg(n: usize, seed: u64) -> impl Iterator<Item = u64> {
    let mut s = seed;
    (0..n).map(move |_| {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        s >> 11
    })
}

fn check<T: Ordered + std::fmt::Debug>(x: Vec<T>) {
    let mut want = x.clone();
    want.sort_by(|a, b| cmp(*a, *b));
    let n = x.len();
    let ranks: Vec<usize> = [0, 1, n / 200, n / 200 + 1, n / 2, n - n / 200, n - 2, n - 1]
        .into_iter()
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    let mut buf = x.clone();
    let (mut got, mut read) = (vec![x[0]; ranks.len()], vec![x[0]; ranks.len()]);
    stats_at(&mut buf, &ranks, &mut got);
    stats_of(&x, &ranks, &mut read);
    for ((g, o), &r) in got.iter().zip(&read).zip(&ranks) {
        assert_eq!(cmp(*g, want[r]), std::cmp::Ordering::Equal, "rank {r}");
        assert_eq!(cmp(*o, want[r]), std::cmp::Ordering::Equal, "rank {r}");
    }
}

#[test]
fn radix_selection_equals_the_sorted_reference() {
    let n = 60_001;
    let specials = [0.0, -0.0, f64::INFINITY, f64::NEG_INFINITY, 1e-310, -1e-310];
    let f: Vec<f64> = lcg(n, 3)
        .map(|v| match v % 10 {
            0..=3 => 0.0,
            4 => specials[(v / 10 % 6) as usize],
            _ => ((v >> 20) % 2000) as f64 / 7.0 - 100.0,
        })
        .collect();
    check(f.clone());
    check(f.iter().map(|&v| v as f32).collect::<Vec<f32>>());
    let mut with_nan: Vec<f32> = f.iter().map(|&v| v as f32).collect();
    with_nan[17] = f32::NAN;
    with_nan[n - 5] = -f32::NAN;
    check(with_nan);
    check(lcg(n, 4).map(|v| v as i8).collect::<Vec<i8>>());
    check(lcg(n, 5).map(|v| v as u8).collect::<Vec<u8>>());
    check(
        lcg(n, 6)
            .map(|v| (v % 37) as i16 - 18)
            .collect::<Vec<i16>>(),
    );
    check(lcg(n, 7).map(|v| v as i32).collect::<Vec<i32>>());
    check(lcg(n, 8).map(|v| (v << 11) as i64).collect::<Vec<i64>>());
    check(lcg(n, 9).map(|v| v << 11).collect::<Vec<u64>>());
    check(vec![2.5f32; n]);
}
