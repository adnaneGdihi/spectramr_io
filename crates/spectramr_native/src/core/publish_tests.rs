use super::*;
use std::io::Write;

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("spectramr_publish_{name}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    d
}

#[test]
fn suffix_split_follows_splitext_and_keeps_nii_gz() {
    assert_eq!(split_suffix("a.nii.gz"), ("a", ".nii.gz"));
    assert_eq!(split_suffix("a.tar.gz"), ("a", ".tar.gz"));
    assert_eq!(split_suffix("a.gz"), ("a", ".gz"));
    assert_eq!(split_suffix("a.b.npy"), ("a.b", ".npy"));
    assert_eq!(split_suffix(".hidden"), (".hidden", ""));
    assert_eq!(split_suffix("..x"), ("..x", ""));
    assert_eq!(split_suffix("plain"), ("plain", ""));
}

#[test]
fn publish_creates_the_parent_and_leaves_only_the_target() {
    let dir = scratch("ok");
    let path = dir.join("sub").join("v.nii.gz");
    publish(&path, |w| put(w, b"abc", "x")).unwrap();
    assert_eq!(fs::read(&path).unwrap(), b"abc");
    let names: Vec<_> = fs::read_dir(path.parent().unwrap()).unwrap().collect();
    assert_eq!(names.len(), 1);
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn a_failed_write_removes_the_temp_and_keeps_the_old_file() {
    let dir = scratch("fail");
    let path = dir.join("v.npy");
    publish(&path, |w| put(w, b"old", "x")).unwrap();
    let e = publish(&path, |w| {
        w.write_all(&[7u8; 3 * BUF]).unwrap();
        Err(Error::Value("planted".into()))
    });
    assert!(matches!(e, Err(Error::Value(m)) if m == "planted"));
    assert_eq!(fs::read(&path).unwrap(), b"old");
    assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn temp_names_are_unique_hidden_siblings() {
    let p = Path::new("/x/y/vol.nii.gz");
    let (a, b) = (temp_sibling(p).unwrap(), temp_sibling(p).unwrap());
    assert_ne!(a, b);
    let name = a.file_name().unwrap().to_str().unwrap();
    assert!(
        name.starts_with(".vol.") && name.ends_with(".nii.gz"),
        "{name}"
    );
    assert_eq!(a.parent(), p.parent());
}

#[test]
fn in_place_truncates_the_given_path_and_creates_no_parent_or_temp() {
    let dir = scratch("inplace");
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join("v.png");
    fs::write(&path, [9u8; 64]).unwrap();
    write_to(&path, Sink::InPlace, |w| put(w, b"abc", "x")).unwrap();
    assert_eq!(fs::read(&path).unwrap(), b"abc");
    assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
    let e = write_to(&dir.join("missing").join("v.png"), Sink::InPlace, |w| {
        put(w, b"a", "x")
    });
    assert!(matches!(e, Err(Error::Io(_))));
    assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn a_panicking_encoder_leaves_no_temp() {
    let dir = scratch("panic");
    let path = dir.join("v.h5");
    let r = std::panic::catch_unwind(|| {
        publish(&path, |w| {
            w.write_all(&[1u8; 3 * BUF]).unwrap();
            panic!("planted");
        })
    });
    assert!(r.is_err());
    assert_eq!(fs::read_dir(&dir).unwrap().count(), 0);
    fs::remove_dir_all(dir).unwrap();
}
