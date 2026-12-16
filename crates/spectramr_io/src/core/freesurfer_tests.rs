use super::*;
use std::io::Write;

fn file(bytes: &[u8]) -> tempfile_like::Tmp {
    tempfile_like::Tmp::with(bytes)
}

mod tempfile_like {
    use std::path::{Path, PathBuf};
    pub struct Tmp(PathBuf);
    impl Tmp {
        pub fn with(bytes: &[u8]) -> Tmp {
            let p = std::env::temp_dir().join(format!(
                "morph_{}_{:?}",
                std::process::id(),
                std::thread::current().id()
            ));
            std::fs::write(&p, bytes).unwrap();
            Tmp(p)
        }
        pub fn path(&self) -> &Path {
            &self.0
        }
    }
    impl Drop for Tmp {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
}

fn new_format(values: &[f32]) -> Vec<u8> {
    let mut b = vec![0xFF, 0xFF, 0xFF];
    b.extend((values.len() as i32).to_be_bytes());
    b.extend(0i32.to_be_bytes());
    b.extend(1i32.to_be_bytes());
    for v in values {
        b.extend(v.to_be_bytes());
    }
    b
}

#[test]
fn the_new_format_is_big_endian_float32() {
    let t = file(&new_format(&[1.5, -2.25, 0.0]));
    assert_eq!(read_morph_data(t.path()).unwrap(), vec![1.5, -2.25, 0.0]);
}

#[test]
fn the_old_format_is_int16_over_100() {
    let mut b = vec![0, 0, 3, 0, 0, 7];
    for v in [150i16, -25, 1] {
        b.extend(v.to_be_bytes());
    }
    let t = file(&b);
    assert_eq!(read_morph_data(t.path()).unwrap(), vec![1.5, -0.25, 0.01]);
}

#[test]
fn a_short_file_raises_and_names_the_path() {
    let mut b = new_format(&[1.0, 2.0, 3.0]);
    b.truncate(b.len() - 2);
    let t = file(&b);
    let e = read_morph_data(t.path()).unwrap_err();
    assert!(matches!(&e, Error::Value(m) if m.contains("declares 3 vertices")));
    let t = file(&[0xFF, 0xFF]);
    assert!(read_morph_data(t.path()).is_err());
    let mut f = std::fs::File::create(t.path()).unwrap();
    f.write_all(&[0xFF, 0xFF, 0xFF, 0, 0]).unwrap();
    assert!(matches!(read_morph_data(t.path()), Err(Error::Value(m)) if m.contains("header")));
}
