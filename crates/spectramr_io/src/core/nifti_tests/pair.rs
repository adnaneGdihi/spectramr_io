use super::super::super::nifti_pair::{open_path, read_header, resolve};
use super::*;
use libdeflater::{CompressionLvl, Compressor};
use std::path::{Path, PathBuf};

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("nifti_pair_{tag}_{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn gzip(b: &[u8]) -> Vec<u8> {
    let mut c = Compressor::new(CompressionLvl::new(1).unwrap());
    let mut z = vec![0u8; c.gzip_compress_bound(b.len())];
    let n = c.gzip_compress(b, &mut z).unwrap();
    z.truncate(n);
    z
}

/// The 348-byte `ni1` header of a 3x4 int16 pair whose voxels start `offset` bytes into the `.img`.
fn hdr(be: bool, offset: f32) -> Vec<u8> {
    let mut h = header1(&[3, 4], 4, be, |h, be| set_f32(h, 108, offset, be));
    h.truncate(348);
    h[344..348].copy_from_slice(b"ni1\0");
    h
}

fn voxels(be: bool) -> (Vec<u8>, Vec<u8>) {
    let v: Vec<i16> = (-6..6).collect();
    let stored = v
        .iter()
        .flat_map(|x| if be { x.to_be_bytes() } else { x.to_le_bytes() });
    (
        stored.collect(),
        v.iter().flat_map(|x| x.to_ne_bytes()).collect(),
    )
}

fn read(p: &Path, sel: Select) -> Result<Vec<u8>> {
    let o = open_path(p, &sel.into())?.expect("a pair name");
    let mut out = vec![0u8; o.n_elems * 2];
    o.fill(&mut out)?;
    Ok(out)
}

#[test]
fn names_follow_nibabels_extension_rules() {
    let d = dir("names");
    for f in [
        "a.hdr", "a.img", "B.HDR", "B.IMG", "c.hdr.gz", "c.img.gz", "m.Hdr", "m.img", "v.nii",
    ] {
        std::fs::write(d.join(f), b"").unwrap();
    }
    let pair = |f: &str| resolve(&d.join(f), false).unwrap().map(|n| (n.hdr, n.img));
    assert_eq!(pair("a.img"), Some((d.join("a.hdr"), d.join("a.img"))));
    assert_eq!(pair("B.IMG"), Some((d.join("B.HDR"), d.join("B.IMG"))));
    assert_eq!(
        pair("c.hdr.gz"),
        Some((d.join("c.hdr.gz"), d.join("c.img.gz")))
    );
    // A mixed-case extension gets the lower-case partner, as `types_filenames` does.
    assert_eq!(pair("m.Hdr"), Some((d.join("m.Hdr"), d.join("m.img"))));
    assert_eq!(pair("v.nii"), None);
    std::fs::write(d.join("z.hdr"), b"").unwrap();
    assert!(matches!(resolve(&d.join("z.hdr"), false), Err(Error::Io(m)) if m.contains("z.img")));
    assert!(resolve(&d.join("z.hdr"), true).unwrap().is_some());
    assert!(
        matches!(resolve(&d.join("z.hdr.bz2"), false), Err(Error::Value(m)) if m.contains("gzip"))
    );
}

#[test]
fn a_pair_reads_in_both_byte_orders_gzipped_or_not_at_any_vox_offset() {
    let d = dir("read");
    for be in [false, true] {
        let (stored, native) = voxels(be);
        for (offset, pad) in [(0.0f32, 0usize), (16.0, 16)] {
            let img = [vec![9u8; pad], stored.clone()].concat();
            for gz in [false, true] {
                let tag = format!("{be}{offset}{gz}");
                let (h, i, ext) = (hdr(be, offset), img.clone(), if gz { ".gz" } else { "" });
                let hp = d.join(format!("{tag}.hdr{ext}"));
                let ip = d.join(format!("{tag}.img{ext}"));
                let (hb, ib) = if gz { (gzip(&h), gzip(&i)) } else { (h, i) };
                std::fs::write(&hp, hb).unwrap();
                std::fs::write(&ip, ib).unwrap();
                for p in [&hp, &ip] {
                    assert_eq!(read(p, Select::All).unwrap(), native, "{p:?}");
                    assert_eq!(read(p, Select::Last(2)).unwrap(), native[12..18]);
                }
                assert_eq!(
                    read_header(&resolve(&hp, false).unwrap().unwrap())
                        .unwrap()
                        .0
                        .dims,
                    [3, 4]
                );
            }
        }
    }
}

#[test]
fn a_planted_wrong_byte_order_or_swapped_sibling_does_not_read_as_the_truth() {
    let d = dir("planted");
    let (stored, native) = voxels(false);
    std::fs::write(d.join("a.hdr"), hdr(true, 0.0)).unwrap(); // header says big-endian
    std::fs::write(d.join("a.img"), &stored).unwrap(); // voxels are little-endian
    assert_ne!(read(&d.join("a.hdr"), Select::All).unwrap(), native);
    std::fs::write(d.join("b.hdr"), &stored).unwrap(); // image bytes where the header belongs
    std::fs::write(d.join("b.img"), hdr(false, 0.0)).unwrap();
    assert!(read(&d.join("b.img"), Select::All).is_err());
}

#[test]
fn pair_errors_name_what_is_wrong() {
    let d = dir("errors");
    let (stored, _) = voxels(false);
    std::fs::write(d.join("s.hdr"), hdr(false, 0.0)).unwrap();
    std::fs::write(d.join("s.img"), &stored[..stored.len() - 1]).unwrap();
    let e = read(&d.join("s.hdr"), Select::All).unwrap_err().to_string();
    assert!(e.contains("truncated"), "{e}");
    let mut single = hdr(false, 0.0);
    single[344..348].copy_from_slice(b"n+1\0");
    std::fs::write(d.join("n.hdr"), &single).unwrap();
    std::fs::write(d.join("n.img"), &stored).unwrap();
    let e = read(&d.join("n.img"), Select::All).unwrap_err().to_string();
    assert!(e.contains("n.hdr") && e.contains("pair header"), "{e}");
    let mut pair_magic = header1(&[3, 4], 4, false, |_, _| ());
    pair_magic[344..348].copy_from_slice(b"ni1\0");
    std::fs::write(d.join("p.nii"), &pair_magic).unwrap();
    let e = open_path_single(&d.join("p.nii")).to_string();
    assert!(e.contains("pairs"), "{e}");
}

fn open_path_single(p: &Path) -> Error {
    super::open_path(p, Select::All).err().expect("must raise")
}
