//! The device item tier's bookkeeping: a pinned entry is never evicted, Belady declines an item
//! read later than every candidate, LRU frees the oldest, pending skeletons are capped, and every
//! entry that leaves is queued for the consumer to free.

use super::read_cache_device_items::{DeviceItems, PENDING_CAP, Taken};
use super::read_cache_items::{Files, Value};
use super::read_cache_plan::{Plan, Policy};
use std::sync::Arc;

const IX: u128 = 3;

fn skel() -> Value {
    Arc::new(0u8)
}

fn no_files() -> Files {
    Arc::new(Vec::new())
}

fn admit(d: &mut DeviceItems, plan: &Plan, i: u32, tick: u64, policy: Policy) -> bool {
    d.offer((IX, i), skel(), no_files());
    d.admit((IX, i), 100, (tick, 0), 250, policy, plan, |_| false)
}

fn hole(d: &mut DeviceItems, i: u32, tick: u64) -> bool {
    matches!(d.take((IX, i), tick, 0), Taken::Hole(_))
}

#[test]
fn an_item_without_a_pending_skeleton_is_not_admitted() {
    let mut d = DeviceItems::default();
    assert!(!d.admit(
        (IX, 1),
        10,
        (1, 0),
        250,
        Policy::Lru,
        &Plan::default(),
        |_| false
    ));
    assert!(!d.contains((IX, 1)));
}

#[test]
fn lru_frees_the_oldest_and_queues_it() {
    let (mut d, plan) = (DeviceItems::default(), Plan::default());
    assert!(admit(&mut d, &plan, 1, 1, Policy::Lru));
    assert!(admit(&mut d, &plan, 2, 2, Policy::Lru));
    assert!(admit(&mut d, &plan, 3, 3, Policy::Lru));
    assert_eq!(d.bytes, 200);
    assert!(!d.contains((IX, 1)));
    assert_eq!(d.drain(), vec![(IX, 1)]);
    assert!(d.drain().is_empty());
}

#[test]
fn a_pinned_entry_is_never_evicted() {
    let (mut d, plan) = (DeviceItems::default(), Plan::default());
    assert!(admit(&mut d, &plan, 1, 1, Policy::Lru));
    assert!(admit(&mut d, &plan, 2, 2, Policy::Lru));
    assert!(hole(&mut d, 1, 3) && hole(&mut d, 2, 4));
    assert_eq!(d.pinned(), 2);
    assert!(!admit(&mut d, &plan, 3, 5, Policy::Lru));
    assert!(!admit(&mut d, &plan, 3, 5, Policy::Belady));
    assert_eq!(d.stats.declined, 2);
    d.release((IX, 1));
    assert!(admit(&mut d, &plan, 3, 6, Policy::Lru));
    assert!(d.contains((IX, 2)) && !d.contains((IX, 1)));
}

#[test]
fn belady_declines_an_item_read_after_every_candidate() {
    let (mut d, mut plan) = (DeviceItems::default(), Plan::default());
    // Read order 1 2 0 1 2 0 ...: when 0 arrives, 1 and 2 are read sooner.
    plan.schedule(IX, &[1, 2, 0, 1, 2, 0]);
    assert!(admit(&mut d, &plan, 1, 1, Policy::Belady));
    assert!(admit(&mut d, &plan, 2, 2, Policy::Belady));
    plan.advance(IX, 3);
    assert!(!admit(&mut d, &plan, 0, 3, Policy::Belady));
    assert!(d.contains((IX, 1)) && d.contains((IX, 2)));
}

#[test]
fn an_unconfirmed_entry_is_checked_and_a_stale_one_queued() {
    let (mut d, plan) = (DeviceItems::default(), Plan::default());
    assert!(admit(&mut d, &plan, 1, 1, Policy::Lru));
    assert!(matches!(d.take((IX, 1), 2, 1), Taken::Check(_)));
    d.stale((IX, 1));
    assert!(!d.contains((IX, 1)));
    assert_eq!(d.stats.stale, 1);
    assert_eq!(d.drain(), vec![(IX, 1)]);
}

#[test]
fn a_racy_item_and_an_oversize_item_are_not_admitted() {
    let (mut d, plan) = (DeviceItems::default(), Plan::default());
    d.offer((IX, 1), skel(), no_files());
    assert!(!d.admit((IX, 1), 10, (1, 0), 250, Policy::Lru, &plan, |_| true));
    assert_eq!(d.stats.racy, 1);
    d.offer((IX, 2), skel(), no_files());
    assert!(!d.admit((IX, 2), 251, (2, 0), 250, Policy::Lru, &plan, |_| false));
}

#[test]
fn pending_skeletons_are_capped() {
    let mut d = DeviceItems::default();
    for i in 0..(PENDING_CAP as u32 + 10) {
        d.offer((IX, i), skel(), no_files());
    }
    let plan = Plan::default();
    // The cap cleared the early offers; the latest is still pending.
    assert!(!d.admit((IX, 0), 10, (1, 0), 250, Policy::Lru, &plan, |_| false));
    let last = PENDING_CAP as u32 + 9;
    assert!(d.admit((IX, last), 10, (2, 0), 250, Policy::Lru, &plan, |_| false));
}
