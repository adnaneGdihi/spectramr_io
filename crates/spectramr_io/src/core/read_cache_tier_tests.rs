//! Belady and LRU eviction of both tiers on planted schedules, byte accounting, staleness.

use super::read_cache_items::{Files, Found, Items, Value};
use super::read_cache_plan::{BELADY_WINDOW, Plan, Policy, belady_victims, rank};
use super::read_cache_store::{BlockKey, FileId, Inner};
use std::sync::Arc;

const IX: u128 = 7;

fn id(ino: u64) -> FileId {
    FileId {
        dev: 1,
        ino,
        size: 10,
        mtime_ns: 0,
        ctime_ns: 0,
    }
}

fn chunk(addr: u64) -> BlockKey {
    BlockKey::H5Chunk(id(1), Arc::from("/kspace"), addr)
}

fn val(v: u8) -> Value {
    Arc::new(vec![v; 4])
}

fn no_files() -> Files {
    Arc::new(Vec::new())
}

fn put(items: &mut Items, plan: &Plan, i: u32, tick: u64, policy: Policy) -> bool {
    let ok = items.admits((IX, i), 100, tick, 250, policy, plan);
    if ok {
        items.insert(
            (IX, i),
            val(i as u8),
            100,
            no_files(),
            (tick, 0),
            250,
            policy,
            plan,
        );
    }
    ok
}

#[test]
fn policy_names_parse_and_unknown_raises() {
    assert_eq!(Policy::parse("belady").unwrap(), Policy::Belady);
    assert_eq!(Policy::parse("lru").unwrap(), Policy::Lru);
    assert!(Policy::parse("lfu").is_err());
}

#[test]
fn next_use_follows_the_cursor_and_unknown_ranks_last() {
    let mut p = Plan::default();
    p.schedule(IX, &[0, 1, 2, 0, 1, 2]);
    assert_eq!(p.next_item((IX, 2)), Some(2));
    p.advance(IX, 3);
    assert_eq!(p.next_item((IX, 0)), Some(0));
    assert_eq!(p.next_item((IX, 2)), Some(2));
    p.advance(IX, 1); // the cursor never goes back
    assert_eq!(p.next_item((IX, 0)), Some(0));
    p.advance(IX, 6);
    assert_eq!(p.next_item((IX, 0)), None);
    assert!(rank(None, 10) > rank(Some(1_000_000), 0));
    // Equal next uses: the older tick ranks higher (goes first).
    assert!(rank(None, 3) > rank(None, 5));
}

#[test]
fn belady_without_a_schedule_evicts_exactly_as_lru() {
    let plan = Plan::default();
    let (mut b, mut l) = (Items::default(), Items::default());
    for (t, i) in [0u32, 1, 2, 3, 1, 4].iter().enumerate() {
        let t = t as u64 + 1;
        for (items, pol) in [(&mut b, Policy::Belady), (&mut l, Policy::Lru)] {
            if !matches!(items.get((IX, *i), t, 0), Found::Miss) {
                continue;
            }
            put(items, &plan, *i, t, pol);
        }
    }
    for i in 0..5 {
        assert_eq!(b.contains((IX, i)), l.contains((IX, i)), "item {i}");
    }
}

#[test]
fn cyclic_order_beats_lru_and_bypasses_the_furthest() {
    // Budget two items, cyclic order 0 1 2 0 1 2: LRU always misses; Belady keeps 0 or 1.
    let order = [0u32, 1, 2, 0, 1, 2, 0, 1, 2];
    let mut hits = [0u32; 2];
    for (k, pol) in [Policy::Lru, Policy::Belady].into_iter().enumerate() {
        let mut plan = Plan::default();
        plan.schedule(IX, &order);
        let mut items = Items::default();
        for (p, &i) in order.iter().enumerate() {
            plan.advance(IX, p as u32 + 1);
            let t = p as u64 + 1;
            match items.get((IX, i), t, 0) {
                Found::Miss => {
                    put(&mut items, &plan, i, t, pol);
                }
                _ => hits[k] += 1,
            }
            assert!(items.bytes <= 250);
        }
        if pol == Policy::Belady {
            assert!(items.stats.bypassed > 0, "the furthest item is turned away");
        }
    }
    assert_eq!(hits[0], 0, "LRU thrashes on a cycle longer than its budget");
    assert!(hits[1] >= 3, "Belady hits {}", hits[1]);
}

#[test]
fn block_tier_belady_keeps_the_block_its_items_read_next() {
    let mut i = Inner::new();
    i.plan.schedule(IX, &[0, 1, 2, 0]);
    for a in 0..3u32 {
        i.note_user(&chunk(u64::from(a)), (IX, a));
    }
    i.plan.advance(IX, 3);
    for a in 0..3u64 {
        i.insert(
            chunk(a),
            Arc::new(vec![a as u8; 100]),
            250,
            Policy::Belady,
            None,
        );
    }
    assert!(i.bytes <= 250);
    assert!(
        i.touch(&chunk(0)).is_some(),
        "block 0 is read next and stays"
    );
    assert_eq!(i.stats.inserts + i.stats.bypassed, 3);
}

#[test]
fn item_files_are_checked_once_per_generation_and_dropped_with_their_file() {
    let plan = Plan::default();
    let mut items = Items::default();
    let files: Files = Arc::new(vec![("/x".into(), Some(id(5)))]);
    items.insert((IX, 0), val(1), 100, files, (1, 3), 250, Policy::Lru, &plan);
    assert!(matches!(items.get((IX, 0), 2, 3), Found::Hit(_)));
    assert!(matches!(items.get((IX, 0), 3, 4), Found::Check(..)));
    items.confirm((IX, 0), 4);
    assert!(matches!(items.get((IX, 0), 4, 4), Found::Hit(_)));
    items.drop_file(id(5));
    assert!(matches!(items.get((IX, 0), 5, 4), Found::Miss));
    assert_eq!(items.bytes, 0);
}

#[test]
fn an_item_larger_than_the_budget_is_not_kept() {
    let plan = Plan::default();
    let mut items = Items::default();
    assert!(!items.admits((IX, 0), 251, 1, 250, Policy::Belady, &plan));
    assert_eq!(items.stats.oversize, 1);
    assert!(items.is_empty());
}

#[test]
fn belady_ranks_one_window_of_the_least_recent_at_a_time() {
    let keys: Vec<u32> = (0..200).collect();
    let lru = || keys.iter().enumerate().map(|(t, k)| (t as u64, k));
    // Key 150 is never read again, but it lies outside the first window.
    let next = |k: &u32| (*k != 150).then_some(u64::from(*k));
    let w = BELADY_WINDOW as u32;
    let v = belady_victims(lru(), next, |_| 10, 30, (0, 0)).unwrap();
    assert_eq!(
        v,
        vec![w - 1, w - 2, w - 3],
        "the worst of the first window"
    );
    let v = belady_victims(lru(), next, |_| 10, 10 * (u64::from(w) + 6), (0, 0)).unwrap();
    assert_eq!(
        v.len(),
        BELADY_WINDOW + 6,
        "room spills into the next window"
    );
    assert!(v.contains(&(2 * w - 1)) && !v.contains(&150));
    let late = (u64::MAX, u64::MAX);
    assert!(
        belady_victims(lru(), next, |_| 10, 10, late).is_none(),
        "read latest: bypassed"
    );
}
