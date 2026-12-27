//! The redirect table: a copy serves once registered, a bad copy or a changed source does not, the
//! source's identity holds across the switch, and no reader opens a file around it.

use super::dtype::{DType, as_bytes};
use super::hdf5_open;
use super::hdf5_writer::{Dataset, Storage, write};
use super::read_cache_store::FileId;
use super::scoped_par::tests::in_forked_child;
use super::staged::{self, open, register, source_id, stats};
use super::strided::View;
use std::io::Read;
use std::path::{Path, PathBuf};

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("spectramr_staged_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Set the mtime of `p` to an hour ago: a file [`staged::identity`] accepts is never as new as a test's.
fn age(p: &Path) {
    let then = std::time::SystemTime::now() - std::time::Duration::from_secs(3600);
    set_modified(p, then);
}

fn set_modified(p: &Path, t: std::time::SystemTime) {
    let f = std::fs::File::options().write(true).open(p).unwrap();
    f.set_modified(t).unwrap();
}

/// `src` and a copy of it with the source's mtime, as the stager leaves one. The copy's first byte
/// differs, so a test sees which file was read.
fn pair(d: &Path, name: &str) -> (PathBuf, PathBuf, FileId) {
    let (s, c) = (d.join(name), d.join(format!("copy_{name}")));
    std::fs::write(&s, b"source").unwrap();
    std::fs::write(&c, b"Copied").unwrap();
    age(&s);
    set_modified(&c, std::fs::metadata(&s).unwrap().modified().unwrap());
    let id = FileId::stat(&s).unwrap();
    (s, c, id)
}

fn first(p: &Path) -> u8 {
    let mut b = [0];
    open(p).unwrap().read_exact(&mut b).unwrap();
    b[0]
}

#[test]
fn a_registered_copy_serves_the_next_open_under_the_sources_identity() {
    let d = dir("serve");
    let (s, c, id) = pair(&d, "a");
    assert_eq!(first(&s), b's');
    register(&s, &c, id).unwrap();
    assert_eq!(first(&s), b'C');
    assert_eq!(FileId::of(&open(&s).unwrap()).unwrap(), id);
    assert_eq!(staged::read(&s).unwrap(), b"Copied");
    std::fs::remove_dir_all(d).unwrap();
}

#[test]
fn a_vanished_or_replaced_copy_falls_back_to_the_source_and_is_counted() {
    let d = dir("vanish");
    let before = stats().vanished;
    for how in ["gone", "replaced"] {
        let (s, c, id) = pair(&d, how);
        register(&s, &c, id).unwrap();
        std::fs::remove_file(&c).unwrap();
        if how == "replaced" {
            std::fs::write(&c, b"Copiez").unwrap();
        }
        assert_eq!(first(&s), b's', "{how}");
        assert!(!staged::has(&s), "{how}");
    }
    assert!(stats().vanished >= before + 2);
    std::fs::remove_dir_all(d).unwrap();
}

#[test]
fn a_source_changed_after_its_copy_is_read_itself() {
    let d = dir("stale");
    let (s, c, id) = pair(&d, "a");
    register(&s, &c, id).unwrap();
    std::fs::write(&s, b"tuesday").unwrap();
    let before = stats().stale;
    assert_eq!(first(&s), b't');
    assert!(stats().stale > before && !staged::has(&s));
    std::fs::remove_dir_all(d).unwrap();
}

#[test]
fn a_source_changed_during_the_copy_and_a_short_copy_are_refused() {
    let d = dir("refuse");
    let (s, c, id) = pair(&d, "a");
    std::fs::write(&c, b"Cop").unwrap();
    assert!(
        register(&s, &c, id)
            .unwrap_err()
            .to_string()
            .contains("3 of the 6 bytes")
    );
    std::fs::write(&s, b"longer than before").unwrap();
    assert!(
        register(&s, &c, id)
            .unwrap_err()
            .to_string()
            .contains("changed while")
    );
    assert!(!staged::has(&s));
    std::fs::remove_dir_all(d).unwrap();
}

#[test]
fn a_file_changed_just_now_has_no_identity_to_copy_under() {
    let d = dir("racy");
    let (s, _, id) = pair(&d, "a");
    let err = staged::identity(&s).unwrap_err().to_string();
    assert!(err.contains("changed less than 2 s ago"), "{err}");
    std::thread::sleep(std::time::Duration::from_millis(2100));
    assert_eq!(staged::identity(&s).unwrap(), id);
    std::fs::remove_dir_all(d).unwrap();
}

/// A rewrite that keeps inode, size and mtime, at once after the identity was taken or the copy was
/// registered: the ctime alone tells, because `identity` waited out the clock tick.
#[test]
fn a_same_size_rewrite_with_its_mtime_put_back_is_seen() {
    let d = dir("same");
    let made = [pair(&d, "during"), pair(&d, "after")];
    std::thread::sleep(std::time::Duration::from_millis(2100));
    let rewrite = |s: &Path| {
        let m = std::fs::metadata(s).unwrap().modified().unwrap();
        std::fs::write(s, b"SOURCE").unwrap();
        set_modified(s, m);
    };
    let (s, c, _) = &made[0];
    let id = staged::identity(s).unwrap();
    rewrite(s);
    let err = register(s, c, id).unwrap_err().to_string();
    assert!(err.contains("changed while"), "{err}");
    let (s, c, _) = &made[1];
    register(s, c, staged::identity(s).unwrap()).unwrap();
    rewrite(s);
    assert_eq!(first(s), b'S');
    assert!(!staged::has(s));
    std::fs::remove_dir_all(d).unwrap();
}

#[test]
fn another_file_on_a_dead_copys_inode_keeps_its_own_identity() {
    let d = dir("inode");
    let (s, c, id) = pair(&d, "a");
    register(&s, &c, id).unwrap();
    let mut other = FileId::stat(&c).unwrap();
    assert_eq!(source_id(other), id);
    other.mtime_ns += 1;
    assert_eq!(source_id(other), other);
    std::fs::remove_dir_all(d).unwrap();
}

#[test]
fn an_open_hdf5_handle_moves_to_the_copy_and_keeps_its_identity() {
    let d = dir("h5");
    let (s, c) = (d.join("a.h5"), d.join("b.h5"));
    let v: Vec<f32> = (0..12).map(|i| i as f32).collect();
    let view = View::contiguous(as_bytes(&v), vec![3, 4], 4).unwrap();
    let ds = Dataset {
        name: "x",
        view: &view,
        dtype: DType::F32,
        big: false,
        storage: Storage::Contiguous,
    };
    write(std::fs::File::create(&s).unwrap(), &[ds], &[], 1).unwrap();
    let id = FileId::stat(&s).unwrap();
    let p = s.to_str().unwrap();
    let old = hdf5_open::open(p).unwrap();
    assert!(!old.staged && old.id == id);
    std::fs::copy(&s, &c).unwrap();
    register(&s, &c, id).unwrap();
    let new = hdf5_open::open(p).unwrap();
    assert!(new.staged && new.id == id);
    assert!(
        std::sync::Arc::ptr_eq(&new, &hdf5_open::open(p).unwrap()),
        "kept"
    );
    std::fs::remove_dir_all(d).unwrap();
}

#[test]
fn every_open_is_counted_as_a_copy_or_a_source() {
    let d = dir("count");
    let (s, c, id) = pair(&d, "a");
    let at = stats();
    first(&s);
    assert!(stats().source > at.source);
    register(&s, &c, id).unwrap();
    first(&s);
    assert!(stats().served > at.served);
    std::fs::remove_dir_all(d).unwrap();
}

/// Forks while another thread registers copies without pause: no child inherits the table's lock
/// held, and each one reads through the table and registers.
#[test]
fn a_child_forked_while_a_copy_registers_reads_and_registers() {
    let d = dir("fork");
    let (s, c, id) = pair(&d, "a");
    let (s2, c2, id2) = pair(&d, "b");
    register(&s, &c, id).unwrap();
    let stop = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                register(&s, &c, id).unwrap();
            }
        });
        for k in 0..50 {
            let status = in_forked_child(|| {
                first(&s) == b'C' && register(&s2, &c2, id2).is_ok() && first(&s2) == b'C'
            });
            assert_eq!(status, 0, "fork {k}");
        }
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
    });
    assert!(!staged::has(&s2), "the child's entry stays in the child");
    std::fs::remove_dir_all(d).unwrap();
}

/// The lines of `src` that open a file for reading other than through the table.
fn around(src: &str) -> Vec<&str> {
    src.lines()
        .map(str::trim)
        .filter(|l| !l.starts_with("//"))
        .filter(|l| l.contains("File::open(") || l.contains("fs::read("))
        .collect()
}

#[test]
fn every_reader_opens_through_the_table() {
    let here = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut bad = Vec::new();
    let mut todo = vec![here.join("core"), here.join("datasets"), here.join("py")];
    while let Some(d) = todo.pop() {
        for e in std::fs::read_dir(d).unwrap() {
            let p = e.unwrap().path();
            let name = p.file_name().unwrap().to_string_lossy().into_owned();
            if name.contains("test") || name == "staged.rs" {
                continue;
            }
            if p.is_dir() {
                todo.push(p);
            } else if name.ends_with(".rs") {
                let text = std::fs::read_to_string(&p).unwrap();
                // A `#[cfg(test)]` module closes a file; its fixtures open what they like.
                let text = text.split("#[cfg(test)]\nmod tests {").next().unwrap();
                bad.extend(around(text).iter().map(|l| format!("{}: {l}", p.display())));
            }
        }
    }
    assert!(
        bad.is_empty(),
        "open with staged::open instead:\n{}",
        bad.join("\n")
    );
}

#[test]
fn the_scan_sees_each_shape_of_a_direct_open() {
    for l in [
        "let f = File::open(p)?;",
        "std::fs::File::open(&p)",
        "let b = fs::read(p)?;",
    ] {
        assert_eq!(around(l).len(), 1, "{l}");
    }
    assert!(around("// File::open(p)\nstaged::open(p)").is_empty());
}
