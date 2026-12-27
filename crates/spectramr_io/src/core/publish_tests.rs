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

#[test]
fn a_pair_whose_data_fails_keeps_the_old_head() {
    let dir = scratch("pair");
    let (hdr, img) = (dir.join("v.hdr"), dir.join("v.img"));
    publish(&hdr, |w| put(w, b"old", "x")).unwrap();
    let new = |w: &mut BufWriter<File>| put(w, b"new", "x");
    let e = publish_pair((&hdr, new), (&img, |_| Err(Error::Value("planted".into()))));
    assert!(matches!(e, Err(Error::Value(m)) if m == "planted"));
    // A data target the rename cannot replace: the head is still not published.
    fs::create_dir(&img).unwrap();
    assert!(matches!(
        publish_pair((&hdr, new), (&img, new)),
        Err(Error::Io(_))
    ));
    assert_eq!(fs::read(&hdr).unwrap(), b"old");
    assert_eq!(fs::read_dir(&dir).unwrap().count(), 2);
    fs::remove_dir(&img).unwrap();
    publish_pair((&hdr, new), (&img, new)).unwrap();
    assert_eq!(
        (fs::read(&hdr).unwrap(), fs::read(&img).unwrap()),
        (b"new".to_vec(), b"new".to_vec())
    );
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn a_folder_is_published_whole_or_not_at_all() {
    let dir = scratch("dir");
    let path = dir.join("series");
    let fill = |t: &Path| fs::write(t.join("a"), b"abc").map_err(write_err("a"));
    let e = publish_dir(&path, |t| {
        fill(t)?;
        Err::<(), _>(Error::Value("planted".into()))
    });
    assert!(e.unwrap_err().to_string().contains("planted"));
    assert_eq!(fs::read_dir(&dir).unwrap().count(), 0);
    publish_dir(&path, fill).unwrap();
    assert_eq!(fs::read(path.join("a")).unwrap(), b"abc");
    assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
    fs::remove_dir_all(dir).unwrap();
}
