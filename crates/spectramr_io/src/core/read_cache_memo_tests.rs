//! The memo slot: hit and miss, LRU eviction under its budget, one value for concurrent builders,
//! a type clash raising, and a forked child starting empty.

use super::read_cache::{MemoKey, invalidate, memo, memo_get, memo_stats};
use super::read_cache_memo::Memos;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};

fn key(name: &str) -> MemoKey {
    MemoKey::DicomSeries(PathBuf::from(format!("/memo-test/{name}")), 1)
}

#[test]
fn a_second_call_is_a_hit_and_builds_nothing() {
    let builds = AtomicUsize::new(0);
    let get = || {
        memo(key("hit"), 100, || {
            builds.fetch_add(1, Ordering::SeqCst);
            Ok(vec![7u32; 3])
        })
        .unwrap()
    };
    let (a, b) = (get(), get());
    assert!(Arc::ptr_eq(&a, &b));
    assert_eq!(builds.load(Ordering::SeqCst), 1);
    let (s, resident, budget) = memo_stats();
    assert!(s.hits >= 1 && s.inserts >= 1 && resident >= 100 && budget > 0);
}

#[test]
fn a_build_error_is_returned_and_nothing_is_kept() {
    let r: super::error::Result<Arc<u8>> = memo(key("err"), 1, || {
        Err(super::error::Error::Value("no".into()))
    });
    assert!(r.is_err());
    let again = memo(key("err"), 1, || Ok(5u8)).unwrap();
    assert_eq!(*again, 5);
}

#[test]
fn a_key_holding_another_type_raises() {
    memo(key("typed"), 8, || Ok(1u64)).unwrap();
    assert!(memo(key("typed"), 8, || Ok(String::new())).is_err());
}

#[test]
fn invalidating_the_path_drops_its_memo() {
    let builds = AtomicUsize::new(0);
    let get = || {
        memo(key("inval"), 8, || {
            builds.fetch_add(1, Ordering::SeqCst);
            Ok(0u8)
        })
        .unwrap()
    };
    get();
    invalidate(&PathBuf::from("/memo-test/inval"));
    get();
    assert_eq!(builds.load(Ordering::SeqCst), 2);
}

#[test]
fn concurrent_builders_of_one_key_get_one_value() {
    let gate = Arc::new(Barrier::new(4));
    let got: Vec<Arc<Vec<u8>>> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..4)
            .map(|t| {
                let gate = gate.clone();
                s.spawn(move || {
                    memo(key("race"), 64, || {
                        gate.wait(); // every thread misses and builds
                        Ok(vec![t as u8; 4])
                    })
                    .unwrap()
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert!(got.iter().all(|g| Arc::ptr_eq(g, &got[0])));
}

#[test]
fn the_least_recently_used_memo_makes_room() {
    let mut m = Memos::default();
    let v = |x: u8| -> Arc<dyn std::any::Any + Send + Sync> { Arc::new(x) };
    for (t, name) in ["a", "b", "c"].iter().enumerate() {
        m.put(key(name), v(t as u8), 100, t as u64 + 1, 250);
    }
    assert_eq!((m.len(), m.bytes, m.stats.evictions), (2, 200, 1));
    assert!(m.get(&key("a"), 9).is_none(), "the oldest went first");
    assert!(m.get(&key("b"), 10).is_some());
    m.put(key("d"), v(3), 100, 11, 250);
    assert!(
        m.get(&key("c"), 12).is_none(),
        "b was used since, so c goes"
    );
    let kept = m.put(key("e"), v(4), 251, 13, 250);
    assert_eq!(*kept.downcast::<u8>().unwrap(), 4);
    assert_eq!(m.stats.oversize, 1);
}

#[cfg(unix)]
#[test]
fn a_forked_child_starts_with_no_memo() {
    memo(key("fork"), 8, || Ok(1u8)).unwrap();
    // SAFETY: the child only takes the cache lock (released by the atfork handlers) and exits.
    let pid = unsafe { libc::fork() };
    assert!(pid >= 0);
    if pid == 0 {
        let rebuilt = AtomicUsize::new(0);
        let _ = memo(key("fork"), 8, || {
            rebuilt.fetch_add(1, Ordering::SeqCst);
            Ok(1u8)
        });
        let empty_before = memo_stats().0.hits == 0;
        let code = if rebuilt.load(Ordering::SeqCst) == 1 && empty_before {
            0
        } else {
            1
        };
        // SAFETY: `_exit` skips the test harness's destructors in the child.
        unsafe { libc::_exit(code) };
    }
    let mut status = 0;
    // SAFETY: waiting on the child just forked.
    unsafe { libc::waitpid(pid, &mut status, 0) };
    assert!(
        libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 0,
        "{status}"
    );
    assert!(Memos::default().is_empty());
}

#[test]
fn memo_get_never_builds() {
    let k = key("get");
    assert!(memo_get::<u8>(&k).is_none());
    memo(k.clone(), 8, || Ok(3u8)).unwrap();
    assert_eq!(memo_get::<u8>(&k).as_deref(), Some(&3));
    assert!(memo_get::<u16>(&k).is_none(), "another type is a miss");
}

#[test]
fn a_new_listing_stamp_is_a_new_key() {
    let p = PathBuf::from("/memo-test/stamp");
    memo(MemoKey::DicomSeries(p.clone(), 1), 8, || Ok(1u8)).unwrap();
    let fresh = memo(MemoKey::DicomSeries(p, 2), 8, || Ok(2u8)).unwrap();
    assert_eq!(*fresh, 2);
}

#[test]
fn a_memo_of_a_source_changed_within_the_racy_window_is_not_kept() {
    use super::read_cache::{FileId, is_racy};
    let dir = std::env::temp_dir().join(format!("memo-racy-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let id = FileId::stat(&dir).unwrap();
    assert!(is_racy(&id), "a directory made just now is racy");
    let before = memo_stats().0.racy;
    for k in [MemoKey::DicomSeries(dir.clone(), 1), MemoKey::GzIndex(id)] {
        assert_eq!(
            *memo(k.clone(), 8, || Ok(5u8)).unwrap(),
            5,
            "the value is still returned"
        );
        assert!(memo_get::<u8>(&k).is_none(), "and not kept");
    }
    assert_eq!(memo_stats().0.racy, before + 2);
    std::fs::remove_dir_all(&dir).unwrap();
}
