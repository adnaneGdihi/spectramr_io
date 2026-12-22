//! The process cache of dart throws: one entry leaves at a time, and a fork never strands its
//! lock.

use super::super::super::core::scoped_par::tests::in_forked_child;
use super::*;
use std::sync::mpsc;
use std::time::Duration;

const PLANE: (usize, usize) = (24, 24);
const KNOBS: (f64, usize, f64) = (0.04, 2, 1.0);
const NEED: usize = 30;

fn drawn(index: u64) -> Vec<i64> {
    master(PLANE, KNOBS, NEED, &Stream::from_seed(3), index).unwrap()
}

fn is_kept(index: u64) -> bool {
    lock().iter().any(|(k, _)| k.6 == index)
}

/// In a child, whose cache no other test touches.
#[test]
fn a_full_cache_drops_only_its_least_recently_used_throw() {
    let status = in_forked_child(|| {
        lock().clear();
        let full = KEPT as u64;
        let first: Vec<_> = (0..full).map(drawn).collect();
        let again = drawn(0) == first[0];
        drawn(full);
        let len = lock().len();
        // Index 0 was read again, so 1 is the oldest.
        let kept = (0..=full).filter(|&i| is_kept(i)).count();
        let same = (0..full).all(|i| drawn(i) == first[i as usize]);
        again && len == KEPT && kept == KEPT && is_kept(0) && same
    });
    assert_eq!(status, 0);
}

#[test]
fn a_kept_throw_is_served_without_a_new_one() {
    let status = in_forked_child(|| {
        lock().clear();
        (0..=KEPT as u64).for_each(|i| drop(drawn(i)));
        let of = |i| {
            lock()
                .iter()
                .find(|(k, _)| k.6 == i)
                .map(|(_, t)| t.clone())
        };
        let (recent, oldest) = (of(KEPT as u64 - 1), of(0));
        drawn(KEPT as u64 - 1);
        let after = of(KEPT as u64 - 1);
        let same = recent.zip(after).is_some_and(|(a, b)| Arc::ptr_eq(&a, &b));
        same && oldest.is_none()
    });
    assert_eq!(status, 0, "a recent throw was drawn again");
}

/// Without the fork handlers the child waits for a thread it does not have, until SIGALRM.
#[test]
fn a_child_forked_while_the_cache_lock_is_held_can_draw() {
    let want = drawn(7); // the fork handlers are registered
    let (held_tx, held_rx) = mpsc::channel();
    let holder = std::thread::spawn(move || {
        let g = lock();
        held_tx.send(()).unwrap();
        std::thread::sleep(Duration::from_millis(200));
        drop(g);
    });
    held_rx.recv().unwrap();
    let status = in_forked_child(|| drawn(7) == want && drawn(8).len() == NEED);
    holder.join().unwrap();
    assert_eq!(status, 0);
}
