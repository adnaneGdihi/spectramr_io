//! The device budget against the host's, bitwise: ranking, counts, the lines each sample keeps and
//! the dynamic lines. Skips when the machine has no GPU.

use super::budget::{self, MODULE as BUDGET};
use super::tests::{buf, gpu, up};
use crate::backend::cuda::runtime::rt::Launch;
use crate::masks::budget::{
    Ranking, acquired_budget, budget_lines, dynamic_lines, rank_bins, rank_lines,
};
use crate::rng::Stream;

fn cascade_of(seed: u64, t: usize, n: usize) -> Vec<u8> {
    let draw = Stream::from_owner_seed(seed);
    let mut order = vec![0u64; n];
    draw.permutation_into(0, &mut order).unwrap();
    let mut c = vec![0u8; t * n];
    for r in 0..t {
        for (i, &o) in order.iter().enumerate() {
            c[r * n + o as usize] = u8::from(i < n - r * (n / t.max(1)));
        }
    }
    c
}

#[test]
fn device_budget_is_the_hosts() {
    let Some(_g) = gpu() else { return };
    let l = Launch::new(&BUDGET, 0, 0).unwrap();
    let (t, n, b) = (5usize, 37usize, 6usize);
    let cas = cascade_of(3, t, n);
    let host_r = rank_lines(&cas, t, n, true).unwrap();
    let (order, kept, core) = (buf(8 * n), buf(8 * t), buf(n));
    budget::rank(
        &l,
        (up(&l, &cas), 0),
        (t, n, 1, false),
        (order, kept, core),
        buf(budget::rank_scratch(n)),
    )
    .unwrap();
    assert_eq!(l.read::<i64>(order, n).unwrap(), host_r.order);
    assert_eq!(l.read::<i64>(kept, t).unwrap(), host_r.kept);
    assert_eq!(l.read::<u8>(core, n).unwrap(), host_r.core);
    // bins
    let (h, w) = (7usize, 6usize);
    let bins = cascade_of(4, t, h * w);
    let hr = rank_bins(&bins, t, (h, w), None, false).unwrap();
    let (o2, k2, c2) = (buf(8 * h * w), buf(8 * t), buf(h * w));
    budget::rank(
        &l,
        (up(&l, &bins), 0),
        (t, h, w, true),
        (o2, k2, c2),
        buf(budget::rank_scratch(h * w)),
    )
    .unwrap();
    assert_eq!(l.read::<i64>(o2, h * w).unwrap(), hr.order);
    // counts and the lines each sample keeps
    let acq: Vec<u8> = (0..b * n)
        .map(|i| u8::from((i * 7 + i / 5) % 3 != 0))
        .collect();
    let steps: Vec<i64> = (0..b as i64).map(|s| s % t as i64).collect();
    let nacq: Vec<i64> = acq
        .chunks(n)
        .map(|r| r.iter().filter(|&&v| v != 0).count() as i64)
        .collect();
    let r = Ranking {
        order: host_r.order.clone(),
        kept: host_r.kept.clone(),
        core: host_r.core.clone(),
        strict: true,
    };
    let mut want = vec![0u8; b * n];
    budget_lines(&r, &steps, &acq, &mut want).unwrap();
    let (table, out, status, aux) = (buf(8 * b * t), buf(b * n), buf(4 * b), buf(16 * b));
    // The kernel writes a status only for a datum it refuses.
    l.zero(status, 4 * b).unwrap();
    let nq = buf(8 * b);
    budget::acquired(&l, up(&l, &acq), (n, b), nq).unwrap();
    budget::counts(&l, (up(&l, &host_r.kept), nq), (n, t, b), true, table).unwrap();
    assert_eq!(
        l.read::<i64>(table, b * t).unwrap(),
        acquired_budget(&host_r.kept, &nacq, n, true).unwrap()
    );
    let ptrs = (up(&l, &host_r.order), table, up(&l, &steps), up(&l, &acq));
    budget::take(
        &l,
        ptrs,
        (n, t, b),
        (out, status, aux),
        buf(budget::take_scratch(n, b)),
    )
    .unwrap();
    assert_eq!(l.read::<u8>(out, b * n).unwrap(), want);
    assert!(l.read::<i32>(status, b).unwrap().iter().all(|&c| c == 0));
    // dynamic lines
    let draws: Vec<u8> = (0..b * n).map(|i| u8::from(i % 4 == 1)).collect();
    let core: Vec<u8> = (0..n)
        .map(|i| u8::from(i == n / 2 || i == n / 2 + 1))
        .collect();
    let shuffle: Vec<i64> = (0..b * n).map(|i| ((i * 13 + 5) % n) as i64).collect();
    let budgets: Vec<i64> = (0..b as i64).map(|s| 3 + s * 2).collect();
    let mut dwant = vec![0u8; b * n];
    dynamic_lines(&draws, &acq, &core, &shuffle, &budgets, &mut dwant).unwrap();
    let dout = buf(b * n);
    let p = (
        up(&l, &draws),
        up(&l, &acq),
        up(&l, &core),
        up(&l, &shuffle),
        up(&l, &budgets),
    );
    budget::dynamic(&l, p, (n, b), dout, buf(budget::dynamic_scratch(n, b))).unwrap();
    assert_eq!(l.read::<u8>(dout, b * n).unwrap(), dwant);
}
