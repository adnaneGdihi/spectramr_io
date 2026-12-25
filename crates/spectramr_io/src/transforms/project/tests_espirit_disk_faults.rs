//! The disk layer of the ESPIRiT map cache under damage and contention: a file that is not exactly
//! the maps is estimated again and replaced, and a directory that stops taking writes costs no maps.

use super::super::super::core::dtype::DType;
use super::espirit_disk::{Disk, FORMAT, HEADER};
use super::tests_espirit_disk::{SHAPE, counts, disk_only, files, kspace, run, scratch, stage};
use std::fs;
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
use std::path::Path;

#[test]
fn a_damaged_file_is_estimated_again_and_replaced() {
    let dir = scratch("damage");
    let k = || kspace(5, DType::C64, SHAPE);
    let want = run(&stage(Some(disk_only(&dir))), k(), "a");
    let path = files(&dir).remove(0);
    let good = fs::read(&path).unwrap();
    let flip = |at: usize| {
        let mut b = good.clone();
        b[at] ^= 1;
        b
    };
    let mut version = good.clone();
    version[8..12].copy_from_slice(&(FORMAT + 1).to_le_bytes());
    let longer = [&good[..], &[0]].concat();
    let cases = [
        ("empty", Vec::new()),
        ("short header", good[..HEADER - 1].to_vec()),
        ("short payload", good[..good.len() - 1].to_vec()),
        ("trailing byte", longer),
        ("magic", flip(0)),
        ("version", version),
        ("dtype", flip(12)),
        ("digest", flip(24)),
        ("shape", flip(56)),
        ("checksum", flip(HEADER - 1)),
        ("first payload byte", flip(HEADER)),
        ("last payload byte", flip(good.len() - 1)),
    ];
    for (what, bytes) in cases {
        fs::write(&path, bytes).unwrap();
        let c = disk_only(&dir);
        assert!(run(&stage(Some(c.clone())), k(), "a") == want, "{what}");
        assert_eq!(counts(&c), [0, 1, 1, 1, 0], "{what}");
        assert!(fs::read(&path).unwrap() == good, "{what}: not replaced");
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn threads_on_one_key_agree_and_leave_one_whole_file() {
    let dir = scratch("threads");
    let k = || kspace(5, DType::C64, SHAPE);
    let want = run(&stage(None), k(), "a");
    let c = disk_only(&dir);
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| {
                (0..8).for_each(|_| assert!(run(&stage(Some(c.clone())), k(), "a") == want))
            });
        }
    });
    let [hits, misses, rejected, writes, failed] = counts(&c);
    assert_eq!((hits + misses, rejected, failed), (32, 0, 0));
    assert_eq!(writes, misses);
    assert_eq!(files(&dir).len(), 1, "no temp file is left");
    fs::remove_dir_all(dir).unwrap();
}

#[cfg(unix)]
#[test]
fn an_unusable_directory_raises_when_the_cache_is_built() {
    assert!(Disk::new(Path::new("maps")).is_err(), "relative");
    let dir = scratch("unusable");
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("file"), b"x").unwrap();
    assert!(
        Disk::new(&dir.join("file").join("maps")).is_err(),
        "under a file"
    );
    fs::set_permissions(&dir, fs::Permissions::from_mode(0o500)).unwrap();
    let denied = Disk::new(&dir).err().map(|e| e.to_string());
    fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).unwrap();
    assert!(denied.is_some_and(|m| m.contains("cache_dir")), "read-only");
    fs::remove_dir_all(dir).unwrap();
}

#[cfg(unix)]
#[test]
fn a_write_that_fails_later_keeps_the_maps_and_stops_writing() {
    let dir = scratch("full");
    let c = disk_only(&dir);
    fs::set_permissions(&dir, fs::Permissions::from_mode(0o500)).unwrap();
    let got = run(&stage(Some(c.clone())), kspace(5, DType::C64, SHAPE), "a");
    assert_eq!(counts(&c), [0, 1, 0, 0, 1]);
    fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).unwrap();
    assert!(got == run(&stage(Some(c.clone())), kspace(5, DType::C64, SHAPE), "a"));
    // Writable again, yet the first failure stands: a full disk is not retried every slice.
    assert_eq!(counts(&c), [0, 2, 0, 0, 1]);
    assert!(c.disk.as_ref().unwrap().write_error.get().is_some());
    assert!(files(&dir).is_empty());
    fs::remove_dir_all(dir).unwrap();
}
