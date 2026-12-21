use super::shard::Shard;
use std::collections::BTreeSet;

fn order(n: u64) -> Vec<u64> {
    (0..n).map(|i| (i * 7 + 3) % n).collect() // a permutation for n coprime with 7
}

#[test]
fn invalid_rank_or_world_raises() {
    for (r, w) in [(0, 0), (-1, 2), (2, 2), (5, 3)] {
        assert!(Shard::new(r, w, true).is_err(), "rank {r} world {w}");
    }
}

#[test]
fn one_rank_is_the_order_itself() {
    let o = order(10);
    for pad in [true, false] {
        assert_eq!(Shard::new(0, 1, pad).unwrap().select(&o), o);
    }
}

#[test]
fn padded_shares_are_equal_disjoint_until_padding_and_cover_the_epoch() {
    for n in [1u64, 2, 9, 10, 11, 13] {
        let o = order(n);
        for w in 1..=5i64 {
            let shares: Vec<Vec<u64>> = (0..w)
                .map(|r| Shard::new(r, w, true).unwrap().select(&o))
                .collect();
            let per = (n as usize).div_ceil(w as usize);
            assert!(shares.iter().all(|s| s.len() == per), "n {n} w {w}");
            // Interleaved back, the shares are the order wrapped from its head.
            let joined: Vec<u64> = (0..per * w as usize)
                .map(|i| shares[i % w as usize][i / w as usize])
                .collect();
            let wrapped: Vec<u64> = (0..joined.len()).map(|i| o[i % n as usize]).collect();
            assert_eq!(joined, wrapped);
            let covered: BTreeSet<u64> = joined.iter().copied().collect();
            assert_eq!(covered.len(), n as usize);
            // The first n positions hold every item once: shares overlap only in the padding.
            let head: BTreeSet<u64> = joined[..n as usize].iter().copied().collect();
            assert_eq!(head.len(), n as usize);
        }
    }
}

#[test]
fn evaluation_shares_partition_the_epoch_without_padding() {
    for n in [0u64, 1, 9, 10, 11] {
        let o: Vec<u64> = (0..n).collect();
        for w in 1..=4i64 {
            let mut all = Vec::new();
            for r in 0..w {
                let s = Shard::new(r, w, false).unwrap();
                let share = s.select(&o);
                assert_eq!(share, (r as u64..n).step_by(w as usize).collect::<Vec<_>>());
                assert_eq!(share.len(), s.len(n as usize));
                all.extend(share);
            }
            all.sort_unstable();
            assert_eq!(all, o, "n {n} w {w}");
        }
    }
}

#[test]
fn a_new_epoch_order_reshuffles_every_share() {
    let a: Vec<u64> = order(11);
    let b: Vec<u64> = a.iter().rev().copied().collect();
    let s = Shard::new(1, 3, true).unwrap();
    assert_ne!(s.select(&a), s.select(&b));
    assert_eq!(s.select(&a), vec![a[1], a[4], a[7], a[10]]);
}

#[test]
fn an_empty_epoch_has_empty_shares() {
    assert!(Shard::new(1, 2, true).unwrap().select(&[]).is_empty());
}
