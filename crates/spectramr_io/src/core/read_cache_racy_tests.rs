//! The racy-window rule of the block tier (`read_cache_racy`, `read_cache_blocks`).

use super::read_cache::{BlockKey, FileId, RACY_NS, decoded, fingerprint, is_racy, lookup, stats};
use std::io::Write;

fn now_ns() -> i128 {
    let d = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH);
    d.unwrap().as_nanos() as i128
}

fn id(ino: u64, changed_ns: i128) -> FileId {
    FileId {
        dev: 3,
        ino,
        size: 10,
        mtime_ns: changed_ns,
        ctime_ns: changed_ns,
    }
}

#[test]
fn a_file_is_racy_only_within_the_window_of_its_last_change() {
    let now = now_ns();
    assert!(is_racy(&id(1, now)));
    assert!(!is_racy(&id(1, now - RACY_NS - 1_000_000_000)));
}

#[test]
fn a_racy_block_is_served_only_while_its_source_bytes_are_unchanged() {
    let key = BlockKey::Inflated(id(u64::MAX - 77, now_ns()));
    decoded(key.clone(), &|| Ok(1), || Ok(vec![1; 16])).unwrap();
    assert!(
        lookup(&key, &|| Ok(1)).is_some(),
        "same source bytes: a hit"
    );
    let stale = stats().stale;
    assert!(
        lookup(&key, &|| Ok(2)).is_none(),
        "rewritten in the same tick: re-read"
    );
    assert_eq!(stats().stale, stale + 1);
    assert!(
        lookup(&key, &|| Ok(2)).is_none(),
        "the stale block was dropped"
    );
    assert_eq!(decoded(key, &|| Ok(2), || Ok(vec![2; 16])).unwrap()[0], 2);
}

#[test]
fn a_block_of_an_old_file_never_reads_its_source_on_a_hit() {
    let key = BlockKey::Inflated(id(u64::MAX - 78, 1));
    decoded(key.clone(), &|| panic!("not racy: no fingerprint"), || {
        Ok(vec![3; 16])
    })
    .unwrap();
    assert!(lookup(&key, &|| panic!("not racy: no fingerprint")).is_some());
}

#[test]
fn the_fingerprint_covers_the_range_and_sees_a_same_size_rewrite() {
    let p = std::env::temp_dir().join(format!("racy-fp-{}", std::process::id()));
    std::fs::File::create(&p)
        .unwrap()
        .write_all(&[1u8; 64])
        .unwrap();
    let f = std::fs::File::open(&p).unwrap();
    let a = fingerprint(&f, 8, 32).unwrap();
    assert_eq!(a, fingerprint(&f, 8, 32).unwrap());
    assert_ne!(
        a,
        fingerprint(&f, 8, 31).unwrap(),
        "the length is part of it"
    );
    std::fs::OpenOptions::new()
        .write(true)
        .open(&p)
        .unwrap()
        .write_all(&[2u8; 64])
        .unwrap();
    assert_ne!(a, fingerprint(&f, 8, 32).unwrap());
    std::fs::remove_file(&p).unwrap();
}
