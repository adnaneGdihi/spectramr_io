//! `domain_mix` planted: a list of k-space and image-only fastMRI files is refused at build under
//! `refuse` (absent or given) and served per file under `per_file`; a one-domain list is unchanged.

use super::super::super::core::dtype::{DType, as_bytes};
use super::super::super::core::error::Result;
use super::super::super::core::hdf5_writer::{Dataset, Storage, write};
use super::super::super::core::strided::View;
use super::super::super::sample::Meta;
use super::super::family::{Family, Missing, parse};
use super::super::index::Entry;
use super::{DomainMix, FileDomain, check};
use num_complex::Complex;
use std::path::PathBuf;

const SHAPE: [usize; 3] = [2, 4, 4];

fn dir() -> PathBuf {
    let d = std::env::temp_dir().join(format!("spectramr_domain_mix_{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A fastMRI file holding `kspace` (complex) or only `reconstruction_rss` (float).
fn file(name: &str, kspace: bool) -> String {
    let p = dir().join(name);
    let n: usize = SHAPE.iter().product();
    let k: Vec<Complex<f32>> = (0..n).map(|i| Complex::new(i as f32, 1.0)).collect();
    let r: Vec<f32> = (0..n).map(|i| i as f32).collect();
    let (bytes, size, dtype, key) = if kspace {
        (as_bytes(&k), 8, DType::C64, "kspace")
    } else {
        (as_bytes(&r), 4, DType::F32, "reconstruction_rss")
    };
    let v = View::contiguous(bytes, SHAPE.to_vec(), size).unwrap();
    let d = Dataset {
        name: key,
        view: &v,
        dtype,
        big: false,
        storage: Storage::Contiguous,
    };
    write(std::fs::File::create(&p).unwrap(), &[d], &[], 1).unwrap();
    p.to_string_lossy().into_owned()
}

fn family(mix: Option<&str>) -> Result<Box<dyn Family>> {
    let s = |v: &str| Meta::Str(v.into());
    let mut all = vec![
        ("precision".to_owned(), s("single")),
        ("compute".to_owned(), Meta::None),
        ("head.CoilCombineTransform.method".to_owned(), s("none")),
        (
            "head.CoilCombineTransform.pairing".to_owned(),
            s("slice_interleave"),
        ),
    ];
    if let Some(m) = mix {
        all.push(("domain_mix".to_owned(), s(m)));
    }
    parse("universal_fastmri_h5", &all)
}

/// Each file's slices 0 and 1, built and derived under `mix`.
fn build(
    mix: Option<&str>,
    files: &[&str],
) -> (Box<dyn Family>, Vec<Entry>, std::result::Result<(), String>) {
    let f = family(mix).unwrap();
    let mut entries: Vec<Entry> = files
        .iter()
        .flat_map(|p| (0..2).map(|s| Entry::new((*p).to_owned(), Some(s))))
        .collect();
    let r = f.derive(&mut entries).map_err(|e| e.to_string());
    (f, entries, r)
}

#[test]
fn a_mixed_list_is_refused_by_name_with_counts_and_examples() {
    let k = file("mix_k.h5", true);
    let k2 = file("mix_k2.h5", true);
    let i = file("mix_i.h5", false);
    for mix in [None, Some("refuse")] {
        let (_, _, r) = build(mix, &[&k, &i, &k2]);
        let text = r.unwrap_err();
        assert!(text.contains("mixes domains"), "{text}");
        assert!(
            text.contains(&format!("2 file(s) hold `kspace` (e.g. {k})")),
            "{text}"
        );
        assert!(
            text.contains("1 hold only reconstruction_rss/_esc"),
            "{text}"
        );
        assert!(text.contains(&format!("(e.g. {i})")), "{text}");
        assert!(text.contains("data.domain.file_mix: per_file"), "{text}");
    }
}

#[test]
fn a_mixed_list_is_served_per_file_under_per_file() {
    let k = file("pf_k.h5", true);
    let i = file("pf_i.h5", false);
    let (f, entries, r) = build(Some("per_file"), &[&k, &i]);
    r.unwrap();
    let key = Err(Missing::Scope);
    let kspace = f.item(0, &entries[0], &key).unwrap();
    let image = f.item(2, &entries[2], &key).unwrap();
    assert!(kspace.subject.contains("kspace") && !kspace.subject.contains("image"));
    assert!(image.subject.contains("image"));
}

#[test]
fn a_one_domain_list_is_unchanged_by_the_option() {
    let k = file("one_k.h5", true);
    let k2 = file("one_k2.h5", true);
    let i = file("one_i.h5", false);
    let i2 = file("one_i2.h5", false);
    for files in [[&k, &k2], [&i, &i2]] {
        let (_, refused, r) = build(None, &[files[0], files[1]]);
        r.unwrap();
        let (_, served, r) = build(Some("per_file"), &[files[0], files[1]]);
        r.unwrap();
        assert_eq!(refused, served);
    }
}

#[test]
fn an_unknown_mix_raises_and_lists_the_names() {
    let e = family(Some("both")).err().unwrap().to_string();
    assert!(
        e.contains("domain_mix \"both\": one of 'refuse', 'per_file'"),
        "{e}"
    );
    assert_eq!(DomainMix::parse("per_file").unwrap(), DomainMix::PerFile);
}

#[test]
fn a_file_of_neither_domain_takes_no_side_and_repeats_count_once() {
    let files = [
        ("a", Some(FileDomain::KSpace)),
        ("a", Some(FileDomain::KSpace)),
        ("b", None),
    ];
    check(DomainMix::Refuse, &files).unwrap();
    let mixed = [
        ("a", Some(FileDomain::KSpace)),
        ("a", Some(FileDomain::KSpace)),
        ("c", Some(FileDomain::Image)),
    ];
    let e = check(DomainMix::Refuse, &mixed).unwrap_err().to_string();
    assert!(e.contains("1 file(s) hold `kspace`"), "{e}");
    check(DomainMix::PerFile, &mixed).unwrap();
}
