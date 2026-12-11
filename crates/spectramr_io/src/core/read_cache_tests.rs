//! The LRU's accounting on a private `Inner`, and the process-wide configure rule.

use super::read_cache::configure;
use super::read_cache_plan::Policy;
use super::read_cache_store::{BlockKey, FileId, Inner};
use std::path::Path;
use std::sync::Arc;

fn id(ino: u64) -> FileId {
    FileId {
        dev: 1,
        ino,
        size: 10,
        mtime_ns: 0,
        ctime_ns: 0,
    }
}

fn chunk(file: u64, addr: u64) -> BlockKey {
    BlockKey::H5Chunk(id(file), Arc::from("/kspace"), addr)
}

fn block(n: usize, v: u8) -> Arc<Vec<u8>> {
    Arc::new(vec![v; n])
}

#[test]
fn budget_of_two_and_a_half_blocks_evicts_the_least_recent() {
    let mut i = Inner::new();
    for a in 0..3 {
        i.insert(chunk(1, a), block(100, a as u8), 250, Policy::Lru, None);
    }
    assert_eq!((i.stats.inserts, i.stats.evictions), (3, 1));
    assert!(i.bytes <= 250);
    assert!(
        i.touch(&chunk(1, 0)).is_none(),
        "the oldest block went first"
    );
    // A touch makes a block recent: inserting another now evicts block 2, not block 1.
    assert!(i.touch(&chunk(1, 1)).is_some());
    i.insert(chunk(1, 3), block(100, 3), 250, Policy::Lru, None);
    assert!(i.touch(&chunk(1, 1)).is_some() && i.touch(&chunk(1, 2)).is_none());
}

#[test]
fn a_block_over_budget_is_counted_and_not_kept() {
    let mut i = Inner::new();
    i.insert(chunk(1, 0), block(300, 0), 250, Policy::Lru, None);
    assert_eq!((i.stats.oversize, i.stats.inserts, i.bytes), (1, 0, 0));
}

#[test]
fn the_first_insert_of_a_key_wins() {
    let mut i = Inner::new();
    i.insert(chunk(1, 0), block(10, 1), 100, Policy::Lru, None);
    i.insert(chunk(1, 0), block(10, 2), 100, Policy::Lru, None);
    assert_eq!(i.touch(&chunk(1, 0)).unwrap()[0], 1);
    assert_eq!((i.stats.inserts, i.bytes), (1, 10));
}

#[test]
fn a_new_version_of_a_path_drops_the_old_blocks() {
    let mut i = Inner::new();
    let p = Path::new("/data/a.h5");
    i.note_path(p, id(1));
    i.insert(chunk(1, 0), block(10, 1), 100, Policy::Lru, None);
    i.insert(
        BlockKey::Inflated(id(7)),
        block(10, 1),
        100,
        Policy::Lru,
        None,
    );
    i.note_path(p, id(2));
    assert!(i.touch(&chunk(1, 0)).is_none());
    assert_eq!(
        (i.bytes, i.order.len()),
        (10, 1),
        "other files keep their blocks"
    );
}

#[test]
fn a_forked_child_never_serves_the_parents_blocks() {
    use super::read_cache::{decoded, lookup};
    let key = chunk(u64::MAX - 1, 0);
    decoded(key.clone(), &|| Ok(0), || Ok(vec![7; 16])).unwrap();
    assert!(
        lookup(&key, &|| Ok(0)).is_some(),
        "the parent keeps its block"
    );
    // SAFETY: the child only takes the cache lock (released by the atfork child handler) and
    // leaves through `_exit`, so it runs no destructor or test-harness code.
    let pid = unsafe { libc::fork() };
    assert!(pid >= 0, "fork failed");
    if pid == 0 {
        let reused = lookup(&key, &|| Ok(0)).is_some();
        // SAFETY: `_exit` has no precondition.
        unsafe { libc::_exit(i32::from(reused)) };
    }
    let mut status = 0;
    // SAFETY: `pid` is this process's child and `status` is a valid out pointer.
    assert_eq!(unsafe { libc::waitpid(pid, &mut status, 0) }, pid);
    assert!(libc::WIFEXITED(status), "the child did not exit");
    assert_eq!(
        libc::WEXITSTATUS(status),
        0,
        "the child served a block its parent cached"
    );
}

#[test]
fn configure_keeps_the_first_value_and_refuses_a_change() {
    configure(1 << 20).unwrap();
    configure(1 << 20).unwrap();
    assert!(configure(2 << 20).is_err());
    assert!(configure(u64::MAX).is_err());
}
